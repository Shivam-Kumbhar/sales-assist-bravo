"""Grounded LangGraph research agent with query planning, hybrid retrieval, analysis, and citation verification."""

from __future__ import annotations

import asyncio
import inspect
import re
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from typing import Annotated, Any
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langsmith import traceable
from openai import (
    AuthenticationError,
    BadRequestError,
    OpenAIError,
    PermissionDeniedError,
)
from sqlalchemy.ext.asyncio import AsyncSession
from typing_extensions import TypedDict

from app import planner
from app.analysis import (
    AnalysisGap,
    AnalysisPlan,
    Figure,
    calculate,
    edgar_figures,
    product_sales,
    sales_mix,
)
from app.config import get_settings
from app.database.citations import CitationError, resolve_citations, validate_citation
from app.database.session import session as default_session
from app.models import Citation, CoverageResponse, ResolvedCitation, WebSource
from app.monitoring import get_logger
from app.planner import parse_json_object as _parse_json_object
from app.retrieval.filters import (
    CoverageGap,
    RetrievalFilters,
    extract_filters_from_query,
    merge_coverage_gaps,
    resolve_company_alias,
)
from app.retrieval.search import (
    HybridRetriever,
    RetrievalResult,
    RetrievedPassage,
    fetch_published_coverage,
    interleave_passages,
)

logger = get_logger(__name__)

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_request_db: ContextVar[AsyncSession | None] = ContextVar("_request_db", default=None)

class AgentState(TypedDict, total=False):
    """State for the bounded grounded RAG and analysis graph."""

    messages: Annotated[list[BaseMessage], add_messages]
    route: str
    filters: RetrievalFilters | None
    queries: list[RetrievalFilters]
    retrieval: RetrievalResult | None
    analysis_context: str
    analysis_note: str
    product_hits: list[RetrievedPassage]
    raw_output: str
    response: str
    citations: list[ResolvedCitation]
    web_sources: list[WebSource]
    error: str | None
    retryable: bool
    retry_count: int
    model_used: str


def _with_coverage(answer: str, gaps: CoverageGap) -> str:
    if gaps.warnings:
        return f"{answer}\n\nCoverage notes: {' '.join(gaps.warnings)}"
    return answer


def _not_found_result(retrieval: RetrievalResult) -> dict[str, Any]:
    return {
        "retrieval": retrieval,
        "response": _with_coverage("Sorry, my database doesn't have information matching that request.", retrieval.gaps),
        "citations": [],
        "error": None,
        "model_used": "coverage-guard",
    }


def _missing_evidence(state: AgentState, retrieval: RetrievalResult) -> dict[str, Any]:
    if not (summary := state.get("analysis_context")):
        return _not_found_result(retrieval)
    details = " ".join(retrieval.gaps.warnings)
    note = "Local filing passages were unavailable for additional context."
    return {
        "retrieval": retrieval,
        "response": f"{summary}\n\nCoverage notes: {note} {details}".rstrip(),
        "error": None,
        "retryable": False,
    }


def _column_context(hit: RetrievedPassage) -> str:
    """Bind a split statement row to its own page's explicit year header."""
    headers = {
        match[0]
        for neighbor in hit.neighbors
        if neighbor.pdf_page == hit.pdf_page and neighbor.document_id == hit.document_id
        for match in re.finditer(r"Years? Ended [^\n]*?20\d\d(?:\s+20\d\d)+", neighbor.content, re.IGNORECASE)
    }
    if len(headers) != 1:
        return ""
    years = re.findall(r"20\d\d", headers.pop())
    if len(set(years)) != len(years) or int(years[0]) != hit.fiscal_year:
        return ""
    return " | columns left to right: " + ", ".join(f"{i}=FY{year}" for i, year in enumerate(years, 1))


def _format_evidence_block(
    hits: tuple[RetrievedPassage, ...],
    gaps: CoverageGap,
    *,
    analysis_context: str = "",
    analysis_note: str = "",
) -> str:
    parts: list[str] = []
    if analysis_context:
        parts.append("VERIFIED COMPUTATION is supplied separately. Only answer the filing question.")
    if analysis_note:
        parts.append(f"ANALYSIS NOTE:\n{analysis_note}")
    if gaps.warnings:
        parts.append("COVERAGE GAPS:\n" + "\n".join(f"- {w}" for w in gaps.warnings))
    for idx, hit in enumerate(hits, start=1):
        meta = f"{hit.company} ({hit.ticker}) | {hit.form_type} FY{hit.fiscal_year} {hit.fiscal_period} | pdf_page={hit.pdf_page}"
        if hit.printed_page_label:
            meta += f" | printed_page={hit.printed_page_label}"
        if hit.section:
            meta += f" | section={hit.section}"
        block = f"[{idx}] {meta}{_column_context(hit)}\nCONTENT:\n{hit.content}"
        parts.append(block)
    return "\n\n".join(parts)


async def _resolve_hits(
    entries: Sequence[tuple[RetrievedPassage, str, str]],
) -> list[ResolvedCitation]:
    claims = [
        Citation(
            passage_id=hit.passage_id, document_id=hit.document_id,
            document_version=hit.document_version, pdf_page=hit.pdf_page,
            printed_page_label=hit.printed_page_label, citation_label=label, excerpt=excerpt,
        )
        for hit, label, excerpt in entries
    ]
    if (db := _request_db.get()) is not None:
        return await resolve_citations(db, claims)
    return [
        validate_citation(claim, {
            "id": hit.passage_id, "content": hit.content, "document_id": hit.document_id,
            "document_version": hit.document_version, "pdf_page": hit.pdf_page,
            "printed_page_label": hit.printed_page_label, "company": hit.company,
            "form_type": hit.form_type, "fiscal_year": hit.fiscal_year,
        })
        for claim, (hit, _, _) in zip(claims, entries, strict=True)
    ]


def _claim_evidence(item: Any, hits: Sequence[RetrievedPassage]) -> tuple[RetrievedPassage, str, str]:
    if not isinstance(item, dict):
        raise CitationError("Malformed citation claim")
    index = item.get("passage_index")
    if type(index) is not int or not 1 <= index <= len(hits):
        raise CitationError("Invalid passage index")
    hit = hits[index - 1]
    label = f"[{index}]"
    if item.get("citation_label", label) != label:
        raise CitationError("Citation label does not match passage index")
    # The server supplies the verbatim, page-bound passage. If a model also
    # supplies an excerpt it must independently pass the substring check.
    excerpt = item.get("excerpt", hit.content)
    if not isinstance(excerpt, str) or not excerpt.strip():
        raise CitationError("Missing citation excerpt")
    return hit, label, excerpt


def _merge_retrieval_results(
    results: Sequence[RetrievalResult],
    queries: Sequence[RetrievalFilters],
    *,
    top_k: int = 12,
) -> RetrievalResult:
    return RetrievalResult(
        filters=queries[0],
        hits=tuple(interleave_passages([r.hits for r in results], top_k=top_k)),
        gaps=merge_coverage_gaps([r.gaps for r in results]),
    )


class ProductionAgent:
    """Bounded LangGraph agent: planner -> [analysis] -> [retrieve -> generate_cited -> verify_citations]."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever | None = None,
        session_factory: Callable[[], AbstractAsyncContextManager[AsyncSession]] | None = None,
    ) -> None:
        settings = get_settings()
        api_key = settings.openai_api_key.get_secret_value().strip()
        hostname = urlsplit(settings.base_url).hostname
        if not api_key:
            if hostname not in _LOCAL_HOSTS:
                raise ValueError("Set OPENAI_API_KEY for a remote model endpoint.")
            api_key = "lm-studio"
        options: dict[str, Any] = {
            "base_url": settings.base_url,
            "timeout": 45,
            "api_key": api_key,
            "max_retries": settings.max_retries,
        }
        if hostname == "integrate.api.nvidia.com":
            options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        self.primary_llm = ChatOpenAI(model=settings.primary_model, **options)
        self.fallback_llm = self.primary_llm
        if settings.fallback_model and settings.fallback_model != settings.primary_model:
            self.fallback_llm = ChatOpenAI(model=settings.fallback_model, **options)
        self.analysis_llm = ChatOpenAI(model=settings.analysis_model, temperature=0, **options)
        self.sec_user_agent = settings.sec_user_agent
        self.fallback_enabled = bool(settings.fallback_model)
        self._retriever = retriever or HybridRetriever()
        self._session_factory = session_factory or default_session
        self._coverage: CoverageResponse | None = None
        self._coverage_until = 0.0
        self._coverage_lock = asyncio.Lock()
        self.graph = self._build_graph()

    def _session(self) -> AbstractAsyncContextManager[AsyncSession]:
        """Borrow the caller's session or open one for this lookup."""
        db = _request_db.get()
        return nullcontext(db) if db is not None else self._session_factory()

    async def get_coverage(self) -> CoverageResponse:
        """Inspect published filings currently available in the database."""
        try:
            if (db := _request_db.get()) is not None:
                return await fetch_published_coverage(db)
            async with self._coverage_lock:
                if self._coverage and time.monotonic() < self._coverage_until:
                    return self._coverage
                async with self._session() as db:
                    coverage = await fetch_published_coverage(db)
                if coverage.available and coverage.total_filings:
                    self._coverage = coverage
                    self._coverage_until = time.monotonic() + 30
                return coverage
        except Exception as exc:  # noqa: BLE001 - degrade cleanly when DB is unreachable
            db_host = urlsplit(get_settings().database_url.get_secret_value()).hostname
            logger.warning(
                "Failed to load filing coverage",
                extra={"extra_data": {"error": type(exc).__name__, "db_host": db_host}},
            )
            return CoverageResponse(
                available=False,
                summary="Database filing coverage is currently unavailable.",
            )

    def _available_pairs(self) -> set[tuple[str, int, str]] | None:
        if _request_db.get() is None and self._coverage and time.monotonic() < self._coverage_until:
            return self._coverage.available_pairs
        return None

    async def _search(self, filters: RetrievalFilters) -> RetrievalResult:
        async with self._session() as db:
            return await self._retriever.retrieve(
                db, filters.query, filters=filters, available_pairs=self._available_pairs(),
                top_k=12 if len(filters.companies) > 1 else 8,
            )

    async def _search_many(self, queries: Sequence[RetrievalFilters]) -> RetrievalResult:
        if len(queries) == 1:
            return await self._search(queries[0])
        if inspect.iscoroutinefunction(getattr(type(self._retriever), "retrieve_many", None)):
            async with self._session() as db:
                return await self._retriever.retrieve_many(db, queries, available_pairs=self._available_pairs())
        results = [await self._search(q) for q in queries]
        return _merge_retrieval_results(results, queries)

    async def _product_figures(
        self, plan: AnalysisPlan
    ) -> tuple[list[Figure], list[tuple[RetrievedPassage, str]]]:
        assert plan.product
        figures: list[Figure] = []
        evidence: list[tuple[RetrievedPassage, str]] = []
        seen_keys: dict[tuple[UUID, str], str] = {}
        for ticker in plan.tickers:
            query = f"{ticker} {plan.product} net sales by category"
            filters = RetrievalFilters(
                query=query,
                companies=(resolve_company_alias(ticker),),
                fiscal_years=(plan.report_year,) if plan.report_year else tuple(plan.years),
                form_types=("10-K",),
            )
            result = await self._search(filters)
            for year in plan.years:
                matches: dict[Any, tuple[RetrievedPassage, str]] = {}
                for hit in result.hits:
                    if hit.ticker != ticker:
                        continue
                    if sale := product_sales(hit.content, plan.product, year):
                        value, row = sale
                        matches[value] = (hit, row)
                if len(matches) != 1:
                    raise AnalysisGap(
                        f"I couldn’t verify a unique {ticker} FY{year} {plan.product} sales figure."
                    )
                value, (hit, row) = matches.popitem()
                key = (hit.passage_id, row)
                if key not in seen_keys:
                    seen_keys[key] = f"[{len(seen_keys) + 1}]"
                    evidence.append((hit, row))
                figures.append(Figure(ticker, year, value, seen_keys[key]))
        return figures, evidence

    async def _select_forecast_method(
        self, question: str, metric: str, inputs: str, requested_method: str | None
    ) -> str:
        if requested_method in {"linear", "compound"}:
            return requested_method
        prompt = [
            SystemMessage(content=planner.METHOD_PROMPT),
            HumanMessage(content=f"{question}\n{metric}\n{inputs}"),
        ]
        analysis_name = getattr(self.analysis_llm, "model_name", None)
        has_backup = bool(analysis_name and analysis_name != self.primary_llm.model_name)
        try:
            # Bound the entire specialist call including provider retries.
            async with asyncio.timeout(10):
                choice = await self.analysis_llm.ainvoke(prompt)
            if method := planner.extract_method_choice(planner.reply_text(choice)):
                return method
        except (OpenAIError, TimeoutError):
            if not has_backup:
                raise
        if has_backup:
            backup = await self.primary_llm.ainvoke(prompt, temperature=0)
            if method := planner.extract_method_choice(planner.reply_text(backup)):
                return method
        raise AnalysisGap("The forecast model did not select a supported method.")

    async def _parse_filters(self, state: AgentState) -> dict[str, Any]:
        latest = state["messages"][-1].text
        if planner.OUT_OF_SCOPE_RE.search(latest):
            return {
                "route": "out_of_scope",
                "response": planner.OUT_OF_SCOPE_REPLY,
                "citations": [],
                "web_sources": [],
                "error": None,
                "model_used": "policy-guard",
            }

        base = extract_filters_from_query(latest)
        coverage = await self.get_coverage()
        is_general_fallback = bool(planner.GENERAL_FALLBACK_RE.search(latest))
        planner_llm = self.primary_llm if planner.is_complex_query(latest, base) else self.fallback_llm
        router_prompt = planner.ROUTER_SYSTEM_PROMPT.format(coverage_summary=coverage.summary)
        history_text = "\n".join(f"{m.type}: {m.text}" for m in state["messages"][-5:])

        try:
            reply = await planner_llm.ainvoke(
                [SystemMessage(content=router_prompt), HumanMessage(content=history_text)],
                temperature=0,
            )
        except Exception as exc:  # noqa: BLE001 - fall back to deterministic routing/filters
            logger.warning(
                "Fast router call failed",
                extra={"extra_data": {"error": type(exc).__name__, "llm_host": urlsplit(get_settings().base_url).hostname}},
            )
            if is_general_fallback:
                return planner.general_result(planner.default_general_reply(coverage), latest, coverage, "assistant-fallback")
            return {"route": "hybrid" if planner.is_hybrid(latest) else "filing", "filters": base, "queries": [base]}

        return self._interpret_route(
            planner.reply_text(reply), latest, base, coverage, planner_llm, is_general_fallback,
            len(state["messages"]) == 1,
        )

    @staticmethod
    def _interpret_route(
        text: str, latest: str, base: RetrievalFilters, coverage: CoverageResponse,
        planner_llm: ChatOpenAI, is_general_fallback: bool, single_turn: bool,
    ) -> dict[str, Any]:
        try:
            parsed = _parse_json_object(text)
        except (ValueError, TypeError):
            if is_general_fallback and text:
                return planner.general_result(text, latest, coverage, planner_llm.model_name)
            return {"route": "hybrid" if planner.is_hybrid(latest) else "filing", "filters": base, "queries": [base]}

        raw_route = str(parsed.get("route", "")).strip().lower()
        route = raw_route if raw_route in planner.VALID_ROUTES else "filing"
        if route in {"filing", "analysis", "hybrid"}:
            if planner.is_hybrid(latest):
                route = "hybrid"
            elif route == "hybrid" and planner.FILING_METRIC_RE.search(latest) and not planner.HYBRID_FORECAST_RE.search(latest):
                route = "filing"
        if route == "general":
            answer = str(parsed.get("reply") or "").strip() or planner.default_general_reply(coverage)
            return planner.general_result(answer, latest, coverage, planner_llm.model_name)

        if route == "out_of_scope":
            refusal = str(parsed.get("reply") or "").strip() or planner.OUT_OF_SCOPE_REPLY
            if not re.search(r"out[\s-]+of[\s-]+scope", refusal, re.IGNORECASE):
                refusal = f"{refusal} (Out of scope for Bravo Capital Document Copilot.)"
            return {
                "route": "out_of_scope",
                "response": refusal,
                "citations": [],
                "web_sources": [],
                "error": None,
                "model_used": planner_llm.model_name,
            }

        return planner.normalize_queries(parsed, base, route, latest, single_turn)

    @staticmethod
    def _analysis_input(
        state: AgentState, history: list[BaseMessage], calculation: str, is_hybrid: bool,
    ) -> str:
        if len(history) <= 1:
            return calculation
        # Prior assistant prose can make the planner imitate an answer.
        prior = [m.text for m in history[:-1] if isinstance(m, HumanMessage)]
        filters = state.get("filters")
        resolved = filters.query if filters and not is_hybrid else ""
        return (
            f"Prior user questions: {prior}\nResolved intent: {resolved}\n"
            f"Plan the latest request only: {calculation}"
        )

    async def _analyze(self, state: AgentState) -> dict[str, Any]:
        history = state["messages"][-5:]
        is_hybrid = state.get("route") == "hybrid"
        stage = "plan_request"
        try:
            question = history[-1].text
            calculation, narrative = planner.split_question(question) if is_hybrid else (question, "")
            plan_input = self._analysis_input(state, history, calculation, is_hybrid)
            reply = await self.primary_llm.ainvoke(
                [SystemMessage(content=planner.PLAN_PROMPT), HumanMessage(content=plan_input)],
                temperature=0,
            )
            stage = "plan_json"
            parsed = _parse_json_object(planner.reply_text(reply))
            if parsed.get("unsupported"):
                if is_hybrid or str(parsed.get("reason") or "").strip().lower() == "needs_filing":
                    return {"route": "filing", "error": None}
                raise AnalysisGap(
                    "Please specify one annual metric and two years or companies. "
                    "For a next-year forecast, give at least three historical years."
                )
            stage = "plan_validation"
            plan = planner.validate_plan(parsed, calculation, is_hybrid)
            if plan is None:
                return {"route": "filing", "error": None}
            product_evidence: list[tuple[RetrievedPassage, str]] = []
            sources: list[WebSource] = []
            if plan.product:
                stage = "filing_lookup"
                figures, product_evidence = await self._product_figures(plan)
            else:
                stage = "sec_lookup"
                figures, sources = await edgar_figures(plan, self.sec_user_agent)

            metric = f"{plan.product} sales" if plan.product else plan.metric.replace("_", " ")
            inputs = "\n".join(f.describe() for f in figures)
            method: str = plan.operation
            if method == "forecast":
                stage = "method_request"
                requested = planner.extract_method_choice(calculation) or plan.method
                method = await self._select_forecast_method(history[-1].text, metric, inputs, requested)

            stage = "calculation"
            result = calculate(figures, method)
            heading = metric if plan.product else metric.capitalize()
            summary = f"{heading}\n{inputs}\n{result}"

            citations = await _resolve_hits([
                (hit, f"[{idx}]", row)
                for idx, (hit, row) in enumerate(product_evidence, start=1)
            ])
            if is_hybrid:
                queries = state.get("queries", [])
                if plan.operation == "forecast" and not extract_filters_from_query(narrative).fiscal_years:
                    queries = [replace(q, fiscal_years=tuple(plan.years)) for q in queries]
                return {
                    "queries": queries,
                    "analysis_context": summary,
                    "model_used": self.primary_llm.model_name,
                    "product_hits": [hit for hit, _ in product_evidence],
                    "citations": citations,
                    "web_sources": sources,
                }

            return {
                "response": summary,
                "citations": citations,
                "web_sources": sources,
                "model_used": self.primary_llm.model_name,
            }
        except AnalysisGap as exc:
            if stage == "filing_lookup":
                return {"route": "filing", "error": None}
            if is_hybrid:
                return {"analysis_note": str(exc)}
            return {"response": str(exc), "model_used": "analysis"}
        except (ValueError, KeyError, TypeError, TimeoutError, httpx.HTTPError, OpenAIError) as exc:
            reason = type(exc).__name__
            if stage in {"plan_json", "method_request"} and isinstance(exc, ValueError):
                reason = "missing_json_object"
            logger.warning("Analysis failed: stage=%s reason=%s", stage, reason)
            return {
                "response": "I couldn’t verify the calculation. Please retry with a metric and fiscal years.",
                "error": "Analysis unavailable",
            }

    async def _retrieve(self, state: AgentState) -> dict[str, Any]:
        latest = state["messages"][-1].text
        queries = state.get("queries") or [state.get("filters") or extract_filters_from_query(latest)]
        # The retriever reports all requested periods and searches only published slices.
        result = await self._search_many(queries)
        product_hits = list(state.get("product_hits") or [])
        if product_hits:
            seen_ids = {hit.passage_id for hit in product_hits}
            combined = [*product_hits, *(h for h in result.hits if h.passage_id not in seen_ids)]
            result = RetrievalResult(filters=result.filters, hits=tuple(combined), gaps=result.gaps)

        if not result.hits:
            return _missing_evidence(state, result)
        if (
            state.get("route") == "filing"
            and re.search(r"\b(?:revenue|sales|product) mix\b", latest, re.IGNORECASE)
            and not planner.QUALITATIVE_CUE_RE.search(latest)
        ):
            scope = extract_filters_from_query(latest)
            years = [
                y for y in scope.fiscal_years
                if (scope.companies[0], y) not in result.gaps.missing_periods
            ] if len(scope.companies) == 1 else []
            if len(years) >= 2:
                for hit in result.hits:
                    if hit.company == scope.companies[0] and (answer := sales_mix(hit.content, years)):
                        return {
                            "retrieval": result, "response": _with_coverage(answer, result.gaps),
                            "citations": await _resolve_hits([(hit, "[1]", hit.content)]),
                            "model_used": "sales-mix",
                        }
        return {"retrieval": result}

    async def _run_generation(self, state: AgentState, llm: ChatOpenAI, retry_count: int) -> dict[str, Any]:
        retrieval = state["retrieval"]
        assert retrieval is not None
        evidence_text = _format_evidence_block(
            retrieval.evidence(),
            retrieval.gaps,
            analysis_context=state.get("analysis_context") or "",
            analysis_note=state.get("analysis_note") or "",
        )
        prior = state["messages"][:-1]
        latest = state["messages"][-1].text
        if state.get("analysis_context"):
            latest = planner.split_question(latest)[1] or latest
        err = state.get("error") or ""
        hint = (
            f"\n\nPREVIOUS ATTEMPT ERROR:\n{err}\n"
            "Cite [N] in the answer and return one {\"passage_index\": N} per cited passage."
            if retry_count and err.startswith("Citation verification failed")
            else ""
        )
        prompt = f"QUESTION:\n{latest}{hint}\n\n{evidence_text}"
        try:
            reply = await llm.ainvoke(
                [SystemMessage(content=planner.GROUNDED_SYSTEM_PROMPT), *prior[-4:], HumanMessage(content=prompt)],
                temperature=0,
            )
            return {
                "raw_output": planner.reply_text(reply),
                "error": None,
                "retryable": False,
                "retry_count": retry_count,
                "model_used": llm.model_name,
            }
        except OpenAIError as exc:
            return {
                "error": "The model request failed.",
                "retryable": not isinstance(exc, (AuthenticationError, PermissionDeniedError, BadRequestError)),
                "retry_count": retry_count,
                "model_used": "" if retry_count else state.get("model_used", ""),
            }

    async def _generate_cited(self, state: AgentState) -> dict[str, Any]:
        return await self._run_generation(state, self.primary_llm, 0)

    async def _try_fallback(self, state: AgentState) -> dict[str, Any]:
        return await self._run_generation(state, self.fallback_llm, 1)

    async def _verify_citations(self, state: AgentState) -> dict[str, Any]:
        retrieval = state["retrieval"]
        assert retrieval is not None
        web_sources = list(state.get("web_sources") or [])
        try:
            payload = _parse_json_object(state["raw_output"])
            raw_claims = payload.get("claims") or []
            if payload.get("found") is False and not raw_claims:
                return _missing_evidence(state, retrieval)
            answer = str(payload.get("answer", "")).strip()
            if not answer or not isinstance(raw_claims, list) or not raw_claims:
                raise CitationError("Grounded response must include answer and at least one citation")

            evidence = retrieval.evidence()
            entries = [_claim_evidence(item, evidence) for item in raw_claims]
            labels = {label for _, label, _ in entries}
            cited = set(re.findall(r"\[\d+\]", answer))
            if not cited or cited - labels:
                raise CitationError("Every inline citation must reference verified evidence")
            if any(not 1 <= int(i) <= len(web_sources) for i in re.findall(r"\[SEC (\d+)\]", answer)):
                raise CitationError("Unknown SEC citation")
            verified = await _resolve_hits(list(dict.fromkeys(entries)))
            if summary := state.get("analysis_context"):
                answer = f"{summary}\n\n{answer}"
                verified = [*state.get("citations", []), *verified]
            if note := state.get("analysis_note"):
                answer = f"{note}\n\n{answer}"
            return {
                "response": _with_coverage(answer, retrieval.gaps),
                "citations": verified,
                "web_sources": web_sources,
                "error": None,
                "retryable": False,
            }
        except (KeyError, TypeError, ValueError) as exc:
            return {
                "error": f"Citation verification failed: {exc}",
                "retryable": state.get("retry_count", 0) == 0,
            }

    @staticmethod
    def _handle_error(_state: AgentState) -> dict[str, Any]:
        return {
            "response": "I'm sorry, I'm having trouble processing your request right now. Please try again in a moment.",
            "citations": [],
            "model_used": "",
        }

    @staticmethod
    def _route_after_filters(state: AgentState) -> str:
        route = state.get("route")
        if route in {"general", "out_of_scope"}:
            return route
        if route in {"analysis", "hybrid"}:
            return "analysis"
        return "filing"

    @staticmethod
    def _route_after_analysis(state: AgentState) -> str:
        if state.get("error"):
            return "done"
        return "retrieve" if state.get("route") in {"hybrid", "filing"} else "done"

    @staticmethod
    def _route_after_retrieve(state: AgentState) -> str:
        retrieval = state.get("retrieval")
        return "generate" if retrieval and retrieval.hits and not state.get("response") else "empty"

    def _route_after_generate(self, state: AgentState) -> str:
        if state.get("error") is None:
            return "verify"
        return "fallback" if state.get("retryable") and self.fallback_enabled else "error"

    def _route_after_verify(self, state: AgentState) -> str:
        if state.get("error") is None:
            return "done"
        if state.get("retryable") and self.fallback_enabled and state.get("retry_count", 0) == 0:
            return "fallback"
        return "error"

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("parse_filters", self._parse_filters)
        graph.add_node("analysis", self._analyze)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("generate_cited", self._generate_cited)
        graph.add_node("fallback", self._try_fallback)
        graph.add_node("verify_citations", self._verify_citations)
        graph.add_node("error", self._handle_error)

        graph.add_edge(START, "parse_filters")
        graph.add_conditional_edges(
            "parse_filters",
            self._route_after_filters,
            {"general": END, "out_of_scope": END, "filing": "retrieve", "analysis": "analysis"},
        )
        graph.add_conditional_edges(
            "analysis",
            self._route_after_analysis,
            {"retrieve": "retrieve", "done": END},
        )
        graph.add_conditional_edges(
            "retrieve", self._route_after_retrieve, {"empty": END, "generate": "generate_cited"}
        )
        graph.add_conditional_edges(
            "generate_cited",
            self._route_after_generate,
            {"verify": "verify_citations", "fallback": "fallback", "error": "error"},
        )
        graph.add_conditional_edges(
            "fallback",
            self._route_after_generate,
            {"verify": "verify_citations", "fallback": "error", "error": "error"},
        )
        graph.add_conditional_edges(
            "verify_citations",
            self._route_after_verify,
            {"done": END, "fallback": "fallback", "error": "error"},
        )
        graph.add_edge("error", END)
        return graph.compile()

    @traceable(name="production_agent_invoke")
    async def ainvoke(
        self, message: str | list[BaseMessage], *, db: AsyncSession | None = None
    ) -> dict[str, Any]:
        """Run routed grounded RAG and financial analysis asynchronously."""
        messages = (
            [HumanMessage(content=message)]
            if isinstance(message, str)
            else [item.model_copy() for item in message]
        )
        if not messages:
            raise ValueError("At least one message is required.")

        token = _request_db.set(db)
        try:
            return await self.graph.ainvoke(
                {
                    "messages": messages,
                    "route": "filing",
                    "filters": None,
                    "queries": [],
                    "retrieval": None,
                    "analysis_context": "",
                    "analysis_note": "",
                    "product_hits": [],
                    "web_sources": [],
                    "raw_output": "",
                    "response": "",
                    "citations": [],
                    "error": None,
                    "retryable": False,
                    "retry_count": 0,
                    "model_used": "",
                }
            )
        finally:
            _request_db.reset(token)

    def invoke(self, message: str | list[BaseMessage]) -> dict[str, Any]:
        """Synchronous convenience wrapper around ainvoke."""
        return asyncio.run(self.ainvoke(message))
