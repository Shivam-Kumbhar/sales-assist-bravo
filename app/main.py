import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage
from langsmith import traceable
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.agent import ProductionAgent
from app.cache import ResponseCache
from app.config import get_settings
from app.models import (
    ChatRequest,
    ChatResponse,
    CoverageResponse,
    HealthResponse,
)
from app.models import MetricResponse as MetricsResponse
from app.monitoring import MetricsCollector, RequestTimer, get_logger
from app.security import SecurityPipeline

logger = get_logger(__name__)


# === lifespan -- the statup and shutdown events for the FastAPI app ===
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize all components on startup, clean up on shutdown.
    This is the modern FastAPI pattern (replaces @app.on_event).
    """
    global security, cache, metrics, agent

    load_dotenv()
    settings = get_settings()

    logger.info(
        "Starting production API...",
        extra={
            "extra_data": {
                "environment": settings.app_env,
                "primary_model": settings.primary_model,
                "tracing_enabled": settings.langchain_tracing_v2,
            }
        },
    )

    # Initialize components
    security = SecurityPipeline()
    cache = ResponseCache(ttl_seconds=settings.cache_ttl_seconds)
    metrics = MetricsCollector()
    agent = ProductionAgent()
    app.state.histories = ResponseCache(ttl_seconds=settings.cache_ttl_seconds)
    app.state.thread_locks = [asyncio.Lock() for _ in range(64)]

    logger.info("All components initialized. Ready to serve requests.")

    yield  # App is running

    # Shutdown
    logger.info("Shutting down...", extra={"extra_data": metrics.summary})


# === rate limiting ===
limiter = Limiter(key_func=get_remote_address, default_limits=[get_settings().rate_limit])


# === FastAPI App ===
app = FastAPI(
    title="Bravo Capital Document Copilot",
    description="Bravo Capital's filing research copilot with security and observability.",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.get("/health", response_model=HealthResponse)
@limiter.limit(get_settings().rate_limit)
@traceable(name="health_endpoint", process_inputs=lambda inputs: {})
async def health(request: Request) -> HealthResponse:
    """Report API liveness after startup."""
    return HealthResponse(environment=get_settings().app_env, version=app.version)


@app.get("/coverage", response_model=CoverageResponse)
@limiter.limit(get_settings().rate_limit)
@traceable(name="coverage_endpoint", process_inputs=lambda inputs: {})
async def coverage(request: Request) -> CoverageResponse:
    """Return currently published companies, fiscal years, and forms in the database."""
    return await agent.get_coverage()


@app.get("/cache/stats")
@limiter.limit(get_settings().rate_limit)
@traceable(name="cache_stats_endpoint", process_inputs=lambda inputs: {})
async def cache_stats(request: Request) -> dict[str, int | str]:
    """Return response cache lookup counts, hit rate, and live entry count."""
    return cache.stats


@app.get("/metrics", response_model=MetricsResponse)
@limiter.limit(get_settings().rate_limit)
@traceable(name="metrics_endpoint", process_inputs=lambda inputs: {})
async def get_metrics(request: Request) -> dict[str, object]:
    """Return the current process's chat request metrics."""
    return metrics.get_metrics()


# === creating the chat endpoint ===
@app.post("/chat", response_model=ChatResponse)
@limiter.limit(get_settings().rate_limit)
@traceable(name="chat_endpoint", process_inputs=lambda inputs: {})
async def chat(request: Request, body: ChatRequest):
    """
    Main chat endpoint.

    Flow:
    1. Security check (injection + PII masking)
    2. Cache lookup
    3. LangGraph agent invoke (if cache miss)
    4. Output validation
    5. Cache store
    6. Return response
    """

    thread_id = body.thread_id or str(uuid4())
    # The shared default accepts standalone prompts. Explicit IDs carry conversation history.
    if thread_id == "default":
        return await _chat(request, body, thread_id)
    lock = request.app.state.thread_locks[hash(thread_id) % len(request.app.state.thread_locks)]
    async with lock:
        return await _chat(request, body, thread_id)


async def _chat(request: Request, body: ChatRequest, thread_id: str):
    with RequestTimer() as timer:
        security_notes = []

        # ---- Step 1: Security Check ----
        is_allowed, cleaned_message, notes = security.check_input(body.message)
        security_notes.extend(notes)

        if not is_allowed:
            logger.warning(
                "Request blocked by security",
                extra={
                    "extra_data": {
                        "reason": notes,
                        "thread_id": thread_id,
                    }
                },
            )

            metrics.record_request(latency_ms=timer.elapsed_ms, error=True)

            raise HTTPException(status_code=400, detail="Your message was blocked by our security filters.")

        # ---- Step 2: Cache Lookup ----
        histories = request.app.state.histories
        history = []
        if thread_id != "default":
            history = histories.get("history", context=thread_id) or []
        context = json.dumps([thread_id, history])
        cached_response = cache.get(cleaned_message, context=context)

        if cached_response is not None:
            response_text, model_used, cached_citations, web_sources = cached_response
            metrics.record_request(latency_ms=timer.elapsed_ms, cache_hit=True)

            logger.info(
                "Cache hit",
                extra={
                    "extra_data": {
                        "thread_id": thread_id,
                    }
                },
            )

            if thread_id != "default":
                histories.set("history", (history + [(cleaned_message, response_text)])[-20:], context=thread_id)
            return ChatResponse(
                citations=cached_citations,
                web_sources=web_sources,
                response=response_text,
                thread_id=thread_id,
                model_used=model_used,
                cached=True,
                processing_time_ms=round(timer.elapsed_ms),
            )

        # ---- Step 3: Invoke LangGraph Agent ----
        try:
            messages = []
            for question, answer in history:
                messages.extend([HumanMessage(content=question), AIMessage(content=answer)])
            messages.append(HumanMessage(content=cleaned_message))
            result = await agent.ainvoke(messages)

        except Exception as e:  # noqa: BLE001 - preserve the HTTP error boundary for agent failures.
            logger.error(
                "Agent invocation failed",
                extra={
                    "extra_data": {
                        "thread_id": thread_id,
                        "error": type(e).__name__,
                    }
                },
            )

            metrics.record_request(latency_ms=timer.elapsed_ms, error=True)

            raise HTTPException(status_code=500, detail="An error occurred while processing your request.")

        if result.get("error"):
            logger.warning(
                "Chat request failed",
                extra={"extra_data": {"thread_id": thread_id, "error": result["error"]}},
            )
            metrics.record_request(latency_ms=timer.elapsed_ms, error=True)
            raise HTTPException(status_code=502, detail=result["response"])
        response_text = result["response"]
        model_used = result["model_used"]
        citations = result.get("citations", [])
        web_sources = result.get("web_sources", [])

        # ---- Step 4: Output Validation ----
        validated_response, output_warnings = security.check_output(response_text)
        security_notes.extend(output_warnings)

        # ---- Step 5: Cache Store ----
        cache.set(cleaned_message, (validated_response, model_used, citations, web_sources), context=context)
        if thread_id != "default":
            histories.set("history", (history + [(cleaned_message, validated_response)])[-20:], context=thread_id)

    # ---- Step 6: Log & Record Metrics ----
    input_tokens = int(len(cleaned_message.split()) * 1.3)
    output_tokens = int(len(validated_response.split()) * 1.3)

    metrics.record_request(
        latency_ms=timer.elapsed_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_hit=False,
    )

    if security_notes:
        logger.info(
            "Security notes",
            extra={
                "extra_data": {
                    "notes": security_notes,
                    "thread_id": thread_id,
                }
            },
        )

    logger.info(
        "Request completed",
        extra={
            "extra_data": {
                "thread_id": thread_id,
                "model_used": model_used,
                "latency_ms": round(timer.elapsed_ms, 2),
            }
        },
    )

    return ChatResponse(
        citations=citations,
        web_sources=web_sources,
        response=validated_response,
        thread_id=thread_id,
        model_used=model_used,
        cached=False,
        processing_time_ms=round(timer.elapsed_ms),
    )


_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=_FRONTEND_DIST, html=True), name="frontend")
