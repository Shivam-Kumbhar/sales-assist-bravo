"""Grounded LangGraph research agent with routing, hybrid retrieval, and citation verification."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from contextvars import ContextVar
from typing import Annotated, Any
from urllib.parse import urlsplit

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

from app.analysis import (
    AnalysisGap,
    AnalysisPlan,
    Figure,
    calculate,
    edgar_figures,
    product_sales,
)
from app.config import get_settings
from app.database.citations import CitationError, resolve_citation, validate_citation
from app.database.session import session as default_session
from app.models import Citation, CoverageResponse, ResolvedCitation, WebSource
from app.monitoring import get_logger
from app.retrieval.filters import (
    CoverageGap,
    RetrievalFilters,
    extract_filters_from_query,
    normalize_form_types,
    resolve_company_alias,
)
from app.retrieval.search import (
    HybridRetriever,
    RetrievalResult,
    RetrievedPassage,
    fetch_published_coverage,
)

logger = get_logger(__name__)

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_request_db: ContextVar[AsyncSession | None] = ContextVar("_request_db", default=None)

_OUT_OF_SCOPE_RE = re.compile(
    r"\b(?:should\s+i\s+(?:buy|sell|invest|hold)|stock\s+pick|price\s+target|"
    r"trading\s+advice|investment\s+advice)\b",
    re.IGNORECASE,
)
_THANKS_ONLY_RE = re.compile(
    r"^\s*(?:thanks?(?:\s+you)?|ty|bye|goodbye)[!.\s]*$",
    re.IGNORECASE,
)
_GENERAL_FALLBACK_RE = re.compile(
    r"(?:\b(?:what\s+(?:filings?|companies|years?|documents?|data|can\s+(?:you|u)\s+do|are\s+(?:you|u))|"
    r"which\s+(?:filings?|companies|years?|documents?)|"
    r"do\s+you\s+(?:have|cover)\s+(?:any\s+)?(?:filings?|companies|years?|documents?|data|10-?ks?|10-?qs?)|"
    r"available\s+(?:filings?|documents?|companies|years?)|coverage|in\s+(?:the|your)\s+(?:database|corpus)|"
    r"who\s+are\s+(?:you|u)|how\s+(?:do\s+i|to)\s+use|help|thanks?|thank\s+you)\b|"
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))\b)",
    re.IGNORECASE,
)
_OUT_OF_SCOPE_REPLY = (
    "Stock recommendations, trading advice, and general web/news requests are out of scope "
    "for Bravo Capital Document Copilot. Ask about disclosures, financial metrics, or risk factors "
    "from our indexed SEC 10-K/10-Q filings."
)
_ROUTER_SYSTEM_PROMPT = (
    "You route user messages for Bravo Capital's SEC Filing Copilot (10-K/10-Q filings only).\n"
    "Database coverage: {coverage_summary}\n\n"
    "Classify the latest message into one route and return ONLY JSON:\n"
    '- "general": greetings, thanks, help/how-to questions, or questions asking what filings, companies, years, or forms are available. '
    'Put a concise natural-language reply in "reply", stating the database coverage above when greeted, asked for help, or asked about coverage.\n'
    '- "out_of_scope": stock picks, buy/sell/hold/trading/investment advice, price targets, portfolio advice, live stock prices, general web/news requests, or off-topic non-SEC tasks. '
    'Put a brief polite refusal noting it is out of scope in "reply".\n'
    '- "analysis": numerical comparisons, growth, differences, CAGR or next-year forecasts of annual '
    'company revenue, product sales, profits or cash flows. Include SEC web lookups for these calculations. '
    'Use this route even when the issuer is missing from local coverage.\n'
    '- "filing": any other question about a company, SEC filing, financial metric, risk factor, MD&A, or segment (including follow-ups), '
    "even if that company or year is absent from coverage above. "
    'Resolve pronouns from history into "query", "companies", "fiscal_years" (ints), "form_types", "sections", and leave "reply" empty.\n'
    'Schema: {{"route": "general"|"out_of_scope"|"filing"|"analysis", "reply": str, "query": str, '
    '"companies": [str], "fiscal_years": [int], "form_types": [str], "sections": [str]}}'
)
_PLAN_PROMPT = """Plan the latest annual SEC calculation using conversation context. Only JSON:
{"metric":"revenue","tickers":["AAPL"],"years":[2021,2022],"operation":"compare","product":null,"report_year":null}
Use US stock tickers. Metric: revenue, net_income, operating_income, gross_profit or operating_cash_flow.
For product revenue put just the product row label (e.g. iPhone) in product. For company totals use null.
report_year is only for an explicitly required source 10-K. Years are the actual figures requested.
Compare two years for one company or two companies for one year, baseline first. List each ticker and year only once. Use cagr for compound
annual growth. For forecast include every consecutive historical year, excluding the projected year.
A forecast for FY2024 using Apple's FY2021 through FY2023 is valid even if 2024 is already past.
Return {"operation":"forecast","metric":"revenue","tickers":["AAPL"],"years":[2021,2022,2023]} for it.
Return {"unsupported":true} for missing inputs, other metrics, quarterly data, projections more than one year ahead,
stock prices, advice or unsupported methods. Never substitute company totals for segment data."""
_GROUNDED_SYSTEM_PROMPT = (
    "You are Bravo Capital's internal SEC filing copilot.\n"
    "Rules:\n"
    "1. Use ONLY the numbered filing passages below. Never invent facts, numbers, dates, or quotes.\n"
    "2. Cite every factual claim using the exact 1-based passage number [N] and provide a short verbatim "
    "substring excerpt copied character-for-character from a single contiguous line in CONTENT (never skip columns, words, or add ellipses).\n"
    "3. For YoY deltas or margins, state the exact inputs, units, and cited periods.\n"
    "4. Explicitly note any missing companies, years, or excluded forms (e.g. 8-Ks), and answer only supported parts.\n"
    "5. Refuse stock recommendations, investment advice, and general web/news requests.\n"
    '6. If the passages contain no information answering the question, return {"found": false, "answer": "", "claims": []}.\n'
    'Return ONLY valid JSON: {"found": true, "answer": str, "claims": [{"citation_label": "[1]", "passage_index": 1, "excerpt": "..."}]}'
)


class AgentState(TypedDict):
    """State for the bounded grounded RAG graph."""

    messages: Annotated[list[BaseMessage], add_messages]
    route: str
    filters: RetrievalFilters | None
    retrieval: RetrievalResult | None
    raw_output: str
    response: str
    citations: list[ResolvedCitation]
    web_sources: list[WebSource]
    error: str | None
    retryable: bool
    retry_count: int
    model_used: str


_IGNORED_STRINGS = frozenset({"", "none", "null", "n/a", "na"})


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    cleaned = cleaned.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    decoder = json.JSONDecoder()
    idx = cleaned.find("{")
    while idx >= 0:
        try:
            data, _ = decoder.raw_decode(cleaned, idx)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
        idx = cleaned.find("{", idx + 1)
    raise ValueError("Model output did not contain a JSON object")


def _coerce_years(raw: Any, fallback: tuple[int, ...]) -> tuple[int, ...]:
    items = [raw] if isinstance(raw, (int, str)) and not isinstance(raw, bool) else raw
    if not isinstance(items, list) or not items:
        return fallback
    years: list[int] = []
    for item in items:
        if isinstance(item, int) and not isinstance(item, bool) and 2000 <= item <= 2100:
            years.append(item)
        elif isinstance(item, str) and (match := re.search(r"\b(20\d{2})\b", item)):
            years.append(int(match.group(1)))
    return tuple(dict.fromkeys(years)) or fallback


def _coerce_str_tuple(raw: Any, fallback: tuple[str, ...]) -> tuple[str, ...]:
    items = [raw] if isinstance(raw, str) else raw
    if not isinstance(items, list) or not items:
        return fallback
    vals = tuple(
        dict.fromkeys(
            item.strip()
            for item in items
            if isinstance(item, str) and item.strip().lower() not in _IGNORED_STRINGS
        )
    )
    return vals or fallback


def _default_general_reply(coverage: CoverageResponse) -> str:
    intro = (
        "Hi! I'm Bravo Capital's SEC Filing Copilot. Ask me about 10-K or 10-Q financials, "
        "revenue mix, or risk factors."
    )
    return f"{intro} {coverage.summary}"


def _has_full_coverage(answer: str, coverage: CoverageResponse) -> bool:
    lower = answer.lower()
    if not coverage.companies:
        return "no published" in lower
    return all(
        c.company.lower() in lower
        and all(str(y) in lower for y in c.years)
        and all(f.lower() in lower for f in c.forms)
        for c in coverage.companies
    )


def _general_result(
    answer: str,
    latest: str,
    coverage: CoverageResponse,
    model_used: str,
) -> dict[str, Any]:
    if coverage.available and not _THANKS_ONLY_RE.match(latest) and not _has_full_coverage(answer, coverage):
        answer = f"{answer}\n\n{coverage.summary}"
    return {
        "route": "general",
        "response": answer,
        "citations": [],
        "error": None,
        "model_used": model_used,
    }


def _not_found_result(retrieval: RetrievalResult) -> dict[str, Any]:
    notes = list(retrieval.gaps.warnings)
    detail = f" ({' '.join(notes)})" if notes else ""
    return {
        "retrieval": retrieval,
        "response": f"Sorry, my database doesn't have information matching that request.{detail}",
        "citations": [],
        "error": None,
        "model_used": "coverage-guard",
    }


def _format_evidence_block(hits: tuple[RetrievedPassage, ...], gaps: CoverageGap) -> str:
    parts: list[str] = []
    if gaps.warnings:
        parts.append("COVERAGE GAPS:\n" + "\n".join(f"- {w}" for w in gaps.warnings))
    for idx, hit in enumerate(hits, start=1):
        meta = f"{hit.company} ({hit.ticker}) | {hit.form_type} FY{hit.fiscal_year} {hit.fiscal_period} | pdf_page={hit.pdf_page}"
        if hit.printed_page_label:
            meta += f" | printed_page={hit.printed_page_label}"
        if hit.section:
            meta += f" | section={hit.section}"
        block = f"[{idx}] {meta}\nCONTENT:\n{hit.content}"
        if hit.neighbors:
            block += "\nNEIGHBOR CONTEXT (background only; do not quote as excerpt unless in CONTENT):\n" + "\n---\n".join(
                hit.neighbors
            )
        parts.append(block)
    return "\n\n".join(parts)


async def _resolve_hit(hit: RetrievedPassage, label: str, excerpt: str) -> ResolvedCitation:
    claim = Citation(
        passage_id=hit.passage_id,
        document_id=hit.document_id,
        document_version=hit.document_version,
        pdf_page=hit.pdf_page,
        printed_page_label=hit.printed_page_label,
        citation_label=label,
        excerpt=excerpt,
    )
    active_db = _request_db.get()
    if active_db is not None:
        resolved = await resolve_citation(active_db, claim)
    else:
        evidence = {
            "id": hit.passage_id,
            "content": hit.content,
            "document_id": hit.document_id,
            "document_version": hit.document_version,
            "pdf_page": hit.pdf_page,
            "printed_page_label": hit.printed_page_label,
            "company": hit.company,
            "form_type": hit.form_type,
            "fiscal_year": hit.fiscal_year,
        }
        resolved = validate_citation(claim, evidence)
    return resolved


class ProductionAgent:
    """Bounded LangGraph agent: parse_filters -> retrieve -> generate_cited -> verify_citations."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever | None = None,
        session_factory: Callable[[], AsyncSession] | None = None,
    ) -> None:
        settings = get_settings()
        api_key = settings.openai_api_key.get_secret_value().strip()
        if not api_key:
            if urlsplit(settings.base_url).hostname not in _LOCAL_HOSTS:
                raise ValueError("Set OPENAI_API_KEY for a remote model endpoint.")
            api_key = "lm-studio"
        options: dict[str, Any] = {
            "base_url": settings.base_url,
            "timeout": 45,
            "api_key": api_key,
            "max_retries": settings.max_retries,
        }
        if urlsplit(settings.base_url).hostname == "integrate.api.nvidia.com":
            options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        self.primary_llm = ChatOpenAI(model=settings.primary_model, **options)
        self.fallback_llm = self.primary_llm
        if settings.fallback_model and settings.fallback_model != settings.primary_model:
            self.fallback_llm = ChatOpenAI(model=settings.fallback_model, **options)
        self.fast_llm = self.fallback_llm
        self.analysis_llm = ChatOpenAI(model=settings.analysis_model, temperature=0, **options)
        self.sec_user_agent = settings.sec_user_agent
        self.fallback_enabled = bool(settings.fallback_model)
        self.max_retries = settings.max_retries
        self._retriever = retriever or HybridRetriever()
        self._session_factory = session_factory or default_session
        self.graph = self._build_graph()

    async def get_coverage(self) -> CoverageResponse:
        """Inspect published filings currently available in the database."""
        try:
            active_db = _request_db.get()
            if active_db is not None:
                return await fetch_published_coverage(active_db)
            async with self._session_factory() as db:
                return await fetch_published_coverage(db)
        except Exception as exc:  # noqa: BLE001 - degrade cleanly when DB is unreachable
            logger.warning(
                "Failed to load filing coverage",
                extra={"extra_data": {"error": type(exc).__name__}},
            )
            return CoverageResponse(
                available=False,
                summary="Database filing coverage is currently unavailable.",
            )

    async def _product_figures(
        self, plan: AnalysisPlan
    ) -> tuple[list[Figure], list[ResolvedCitation]]:
        assert plan.product
        figures, citations = [], []
        for ticker in plan.tickers:
            query = f"{ticker} {plan.product} net sales by category"
            filters = RetrievalFilters(
                query=query,
                companies=(resolve_company_alias(ticker),),
                fiscal_years=(plan.report_year,)
                if plan.report_year
                else tuple(plan.years),
                form_types=("10-K",),
            )
            result = await self._search(filters)
            for year in plan.years:
                matches = {}
                for hit in result.hits:
                    if hit.ticker != ticker:
                        continue
                    sale = product_sales(hit.content, plan.product, year)
                    if sale:
                        value, row = sale
                        matches[value] = (hit, row)
                if len(matches) != 1:
                    raise AnalysisGap(
                        f"I couldn’t verify a unique {ticker} FY{year} {plan.product} sales figure."
                    )
                value, (hit, row) = matches.popitem()
                label = next(
                    (
                        c.citation_label
                        for c in citations
                        if c.passage_id == hit.passage_id and c.excerpt == row
                    ),
                    None,
                )
                if label is None:
                    label = f"[{len(citations) + 1}]"
                    citations.append(await _resolve_hit(hit, label, row))
                figures.append(Figure(ticker, year, value, label))
        return figures, citations

    async def _search(self, filters: RetrievalFilters) -> RetrievalResult:
        db = _request_db.get()
        if db is not None:
            return await self._retriever.retrieve(db, filters.query, filters=filters)
        async with self._session_factory() as session:
            return await self._retriever.retrieve(
                session, filters.query, filters=filters
            )

    async def _explain_projection(self, details: str) -> str:
        try:
            summary = await self.primary_llm.ainvoke(
                [
                    SystemMessage(
                        content="Briefly explain the assumption behind this projection in one sentence. "
                        "Omit amounts, dates, direction, causes and advice."
                    ),
                    HumanMessage(content=details),
                ],
                temperature=0,
            )
        except OpenAIError:
            return details
        sentence = summary.text.strip()
        if not sentence or len(sentence) > 240 or re.search(r"[0-9<>]", sentence):
            return details
        return f"{sentence}\n\n{details}"

    async def _analyze(self, state: AgentState) -> dict[str, Any]:
        history = state["messages"][-5:]
        try:
            reply = await self.primary_llm.ainvoke(
                [SystemMessage(content=_PLAN_PROMPT), *history], temperature=0
            )
            parsed = _parse_json_object(reply.text)
            if parsed.get("unsupported"):
                raise AnalysisGap(
                    "Please specify one annual metric and two years or companies. "
                    "For a next-year forecast, give at least three historical years."
                )
            plan = AnalysisPlan.model_validate(parsed)
            citations, sources = [], []
            if plan.product:
                figures, citations = await self._product_figures(plan)
            else:
                figures, sources = await edgar_figures(plan, self.sec_user_agent)

            metric = (
                f"{plan.product} sales"
                if plan.product
                else plan.metric.replace("_", " ")
            )
            inputs = "\n".join(f.describe() for f in figures)
            method = plan.operation
            if method == "forecast":
                choice = await self.analysis_llm.ainvoke(
                    [
                        SystemMessage(
                            content="Choose a one-year projection for the supplied series. "
                            'Return only JSON {"method":"linear"} for average annual dollar change '
                            'or {"method":"compound"} for compound growth on positive values. '
                            "Respect an explicitly requested method. Otherwise use linear when any value "
                            "is nonpositive or the trend reverses, and compound for steady positive growth."
                        ),
                        HumanMessage(content=f"{history[-1].text}\n{metric}\n{inputs}"),
                    ]
                )
                method = _parse_json_object(choice.text).get("method")
                if method not in ("linear", "compound"):
                    raise AnalysisGap(
                        "The forecast model did not select a supported method."
                    )
            result = calculate(figures, method)
            details = (
                f"{metric if plan.product else metric.capitalize()}\n{inputs}\n{result}"
            )
            if plan.operation == "forecast":
                details = await self._explain_projection(details)
            return {
                "response": details,
                "citations": citations,
                "web_sources": sources,
                "model_used": self.primary_llm.model_name,
            }
        except AnalysisGap as exc:
            return {"response": str(exc), "model_used": "analysis"}
        except (ValueError, KeyError, TypeError, httpx.HTTPError, OpenAIError) as exc:
            logger.warning("Analysis failed: %s", type(exc).__name__)
            return {
                "response": "I couldn’t verify the calculation. Please retry with a metric and fiscal years.",
                "error": "Analysis unavailable",
            }

    def _build_graph(self):
        async def parse_filters(state: AgentState) -> dict[str, Any]:
            latest = state["messages"][-1].text
            if _OUT_OF_SCOPE_RE.search(latest):
                return {
                    "route": "out_of_scope",
                    "response": _OUT_OF_SCOPE_REPLY,
                    "citations": [],
                    "error": None,
                    "model_used": "policy-guard",
                }

            base = extract_filters_from_query(latest)
            coverage = await self.get_coverage()
            is_general_fallback = bool(_GENERAL_FALLBACK_RE.search(latest))
            router_prompt = _ROUTER_SYSTEM_PROMPT.format(coverage_summary=coverage.summary)
            history_text = "\n".join(f"{m.type}: {m.text}" for m in state["messages"][-5:])

            try:
                reply = await self.fast_llm.ainvoke(
                    [SystemMessage(content=router_prompt), HumanMessage(content=history_text)]
                )
            except Exception as exc:  # noqa: BLE001 - fall back to deterministic routing/filters
                logger.warning(
                    "Fast router call failed",
                    extra={"extra_data": {"error": type(exc).__name__}},
                )
                if is_general_fallback:
                    return {
                        "route": "general",
                        "response": _default_general_reply(coverage),
                        "citations": [],
                        "error": None,
                        "model_used": "assistant-fallback",
                    }
                return {"route": "filing", "filters": base}

            text = reply.text.strip()
            try:
                parsed = _parse_json_object(text)
            except (ValueError, TypeError, json.JSONDecodeError):
                if is_general_fallback and text:
                    return _general_result(text, latest, coverage, self.fast_llm.model_name)
                return {"route": "filing", "filters": base}

            route = str(parsed.get("route", "")).strip().lower()
            if route == "analysis":
                return {"route": "analysis"}
            if route == "general":
                answer = str(parsed.get("reply") or "").strip() or _default_general_reply(coverage)
                return _general_result(answer, latest, coverage, self.fast_llm.model_name)

            if route == "out_of_scope":
                refusal = str(parsed.get("reply") or "").strip() or _OUT_OF_SCOPE_REPLY
                if not re.search(r"out[\s-]+of[\s-]+scope", refusal, re.IGNORECASE):
                    refusal = f"{refusal} (Out of scope for Bravo Capital Document Copilot.)"
                return {
                    "route": "out_of_scope",
                    "response": refusal,
                    "citations": [],
                    "error": None,
                    "model_used": self.fast_llm.model_name,
                }

            raw_query = parsed.get("query")
            clean_query = raw_query.strip() if isinstance(raw_query, str) and raw_query.strip() else base.query
            query_filters = extract_filters_from_query(clean_query)
            companies = tuple(
                dict.fromkeys(
                    resolve_company_alias(c)
                    for c in _coerce_str_tuple(
                        parsed.get("companies"),
                        base.companies or query_filters.companies,
                    )
                )
            )
            return {
                "route": "filing",
                "filters": RetrievalFilters(
                    query=clean_query,
                    companies=companies,
                    fiscal_years=_coerce_years(
                        parsed.get("fiscal_years"),
                        base.fiscal_years or query_filters.fiscal_years,
                    ),
                    form_types=normalize_form_types(
                        _coerce_str_tuple(
                            parsed.get("form_types"),
                            base.form_types or query_filters.form_types,
                        )
                    ),
                    sections=_coerce_str_tuple(
                        parsed.get("sections"),
                        base.sections or query_filters.sections,
                    ),
                ),
            }

        async def retrieve(state: AgentState) -> dict[str, Any]:
            filters = state["filters"] or extract_filters_from_query(state["messages"][-1].text)
            result = await self._search(filters)
            if not result.hits:
                return _not_found_result(result)
            return {"retrieval": result}

        async def _run_generation(state: AgentState, llm: ChatOpenAI, retry_count: int) -> dict[str, Any]:
            retrieval = state["retrieval"]
            assert retrieval is not None
            evidence_text = _format_evidence_block(retrieval.hits, retrieval.gaps)
            prior = state["messages"][:-1]
            latest = state["messages"][-1].text
            err = state.get("error") or ""
            hint = (
                f"\n\nPREVIOUS ATTEMPT ERROR:\n{err}\n"
                "Fix this by returning valid JSON with an exact contiguous line from CONTENT."
                if retry_count and err.startswith("Citation verification failed")
                else ""
            )
            prompt = f"QUESTION:\n{latest}{hint}\n\n{evidence_text}"
            try:
                reply = await llm.ainvoke(
                    [SystemMessage(content=_GROUNDED_SYSTEM_PROMPT), *prior[-4:], HumanMessage(content=prompt)]
                )
                return {
                    "raw_output": reply.text,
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

        async def generate_cited(state: AgentState) -> dict[str, Any]:
            return await _run_generation(state, self.primary_llm, 0)

        async def try_fallback(state: AgentState) -> dict[str, Any]:
            return await _run_generation(state, self.fallback_llm, 1)

        async def verify_citations(state: AgentState) -> dict[str, Any]:
            retrieval = state["retrieval"]
            assert retrieval is not None
            try:
                payload = _parse_json_object(state["raw_output"])
                raw_claims = payload.get("claims") or []
                if payload.get("found") is False and not raw_claims:
                    return {**_not_found_result(retrieval), "error": None, "retryable": False}
                answer = str(payload.get("answer", "")).strip()
                if not answer or not isinstance(raw_claims, list) or not raw_claims:
                    raise CitationError("Grounded response must include answer and at least one citation")

                verified: list[ResolvedCitation] = []
                for item in raw_claims:
                    if not isinstance(item, dict) or isinstance(item.get("passage_index"), bool):
                        raise CitationError("Malformed citation claim entry")
                    if not isinstance(item.get("excerpt"), str):
                        raise CitationError("Citation excerpt must be a string")
                    idx = int(item["passage_index"]) - 1
                    if idx < 0 or idx >= len(retrieval.hits):
                        raise CitationError("Citation references out-of-range passage index")
                    hit = retrieval.hits[idx]
                    label = str(item.get("citation_label") or f"[{idx + 1}]")
                    verified.append(await _resolve_hit(hit, label, item["excerpt"]))

                if retrieval.gaps.warnings:
                    gap_note = "Coverage notes: " + " ".join(retrieval.gaps.warnings)
                    if gap_note not in answer:
                        answer = f"{answer}\n\n{gap_note}"
                return {"response": answer, "citations": verified, "error": None, "retryable": False}
            except (CitationError, KeyError, TypeError, ValueError) as exc:
                return {
                    "error": f"Citation verification failed: {exc}",
                    "retryable": state["retry_count"] == 0,
                }

        def handle_error(state: AgentState) -> dict[str, Any]:
            return {
                "response": "I'm sorry, I'm having trouble processing your request right now. Please try again in a moment.",
                "citations": [],
                "model_used": "",
            }

        def route_after_filters(state: AgentState) -> str:
            route = state.get("route")
            return route if route in {"general", "out_of_scope", "analysis"} else "filing"

        def route_after_retrieve(state: AgentState) -> str:
            retrieval = state.get("retrieval")
            return "generate" if retrieval and retrieval.hits else "empty"

        def route_after_generate(state: AgentState) -> str:
            if state.get("error") is None:
                return "verify"
            return "fallback" if state.get("retryable") and self.fallback_enabled else "error"

        def route_after_verify(state: AgentState) -> str:
            if state.get("error") is None:
                return "done"
            if state.get("retryable") and self.fallback_enabled and state.get("retry_count", 0) == 0:
                return "fallback"
            return "error"

        graph = StateGraph(AgentState)
        graph.add_node("parse_filters", parse_filters)
        graph.add_node("analysis", self._analyze)
        graph.add_edge("analysis", END)
        graph.add_node("retrieve", retrieve)
        graph.add_node("generate_cited", generate_cited)
        graph.add_node("fallback", try_fallback)
        graph.add_node("verify_citations", verify_citations)
        graph.add_node("error", handle_error)

        graph.add_edge(START, "parse_filters")
        graph.add_conditional_edges(
            "parse_filters",
            route_after_filters,
            {"general": END, "out_of_scope": END, "filing": "retrieve", "analysis": "analysis"},
        )
        graph.add_conditional_edges(
            "retrieve", route_after_retrieve, {"empty": END, "generate": "generate_cited"}
        )
        graph.add_conditional_edges(
            "generate_cited",
            route_after_generate,
            {"verify": "verify_citations", "fallback": "fallback", "error": "error"},
        )
        graph.add_conditional_edges(
            "fallback",
            route_after_generate,
            {"verify": "verify_citations", "fallback": "error", "error": "error"},
        )
        graph.add_conditional_edges(
            "verify_citations",
            route_after_verify,
            {"done": END, "fallback": "fallback", "error": "error"},
        )
        graph.add_edge("error", END)
        return graph.compile()

    @traceable(name="production_agent_invoke")
    async def ainvoke(
        self, message: str | list[BaseMessage], *, db: AsyncSession | None = None
    ) -> dict[str, Any]:
        """Run routed grounded RAG asynchronously and return verified response and citations."""
        messages = (
            [HumanMessage(content=message)]
            if isinstance(message, str)
            else [item.model_copy() for item in message]
        )
        if not messages:
            raise ValueError("At least one message is required.")

        token = _request_db.set(db)
        try:
            result = await self.graph.ainvoke(
                {
                    "messages": messages,
                    "route": "filing",
                    "filters": None,
                    "retrieval": None,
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

        return {
            **result,
            "response": result["response"],
            "citations": result.get("citations", []),
            "model_used": result.get("model_used", "unknown"),
            "error": result.get("error"),
        }

    def invoke(self, message: str | list[BaseMessage]) -> dict[str, Any]:
        """Synchronous convenience wrapper around ainvoke."""
        return asyncio.run(self.ainvoke(message))
