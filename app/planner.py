"""Pure routing, prompt templates, and model output parsing."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from pydantic import ValidationError

from app.analysis import AnalysisGap, AnalysisPlan, normalize_forecast_method
from app.models import CoverageResponse
from app.retrieval.filters import (
    RetrievalFilters,
    extract_filters_from_query,
    normalize_form_types,
    resolve_company_alias,
)

OUT_OF_SCOPE_RE = re.compile(
    r"\b(?:should\s+i\s+(?:buy|sell|invest|hold)|stock\s+pick|price\s+target|"
    r"trading\s+advice|investment\s+advice)\b",
    re.IGNORECASE,
)
THANKS_ONLY_RE = re.compile(
    r"^\s*(?:thanks?(?:\s+you)?|ty|bye|goodbye)[!.\s]*$",
    re.IGNORECASE,
)
GENERAL_FALLBACK_RE = re.compile(
    r"(?:\b(?:what\s+(?:filings?|companies|years?|documents?|data|can\s+(?:you|u)\s+do|are\s+(?:you|u))|"
    r"which\s+(?:filings?|companies|years?|documents?)|"
    r"do\s+you\s+(?:have|cover)\s+(?:any\s+)?(?:filings?|companies|years?|documents?|data|10-?ks?|10-?qs?)|"
    r"(?:list|show|what\s+are(?:\s+the)?)\s+available\s+(?:filings?|documents?|companies|years?)|"
    r"which\s+.{0,30}\bare\s+available|coverage|in\s+(?:the|your)\s+(?:database|corpus)|"
    r"who\s+are\s+(?:you|u)|how\s+(?:do\s+i|to)\s+use|help|thanks?|thank\s+you)\b|"
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))\b)",
    re.IGNORECASE,
)
_METHOD_FALLBACK_RE = re.compile(r"\b(linear|compound|cagr|exponential)\b", re.IGNORECASE)
HYBRID_FORECAST_RE = re.compile(
    r"\b(?:forecast|project(?:ion|ed|ing)?|cagr|compound\s+(?:annual\s+)?growth)\b",
    re.IGNORECASE,
)
_COMPARISON_RE = re.compile(r"\b(?:compar(?:e|ing|ison)|versus|vs|difference|percent(?:age)? change)\b", re.IGNORECASE)
_ANNUAL_METRIC_RE = re.compile(r"\b(?:revenues?|net sales|net income|operating income|gross profit|operating cash flow)\b", re.IGNORECASE)
FILING_METRIC_RE = re.compile(r"\b(?:segments?|margins?|mix|capex|capital expenditures|purchase commitments|AWS)\b", re.IGNORECASE)
QUALITATIVE_CUE_RE = re.compile(
    r"\b(?:explain|summarize|drivers?|drove|why|risks?|strategy|commentary|disclos(?:ed|ures?)|in\s+(?:its|the)\s+filings?)\b",
    re.IGNORECASE,
)
OUT_OF_SCOPE_REPLY = (
    "Stock recommendations, trading advice, and general web/news requests are out of scope "
    "for Bravo Capital Document Copilot. Ask about disclosures, financial metrics, or risk factors "
    "from our indexed SEC 10-K/10-Q filings."
)
ROUTER_SYSTEM_PROMPT = (
    "You plan and route questions for Bravo Capital's SEC Filing Copilot.\n"
    "Local database coverage: {coverage_summary}\n"
    "Note: Live SEC EDGAR XBRL lookups are ALSO available for annual financials of any public US company "
    "(even companies/years absent from local coverage, such as Tesla, Amazon, Alphabet, or NVIDIA).\n\n"
    "Classify the latest message into one route and return ONLY valid JSON. "
    "Omit reply except for general and out_of_scope. Never invent years or sections. "
    "Use short topical search phrases. For hybrid, search ONLY the qualitative parts. "
    "Capex, margins and product mix belong to filing even with explanations.\n"
    '- "general": greetings, thanks, help/how-to questions, or questions asking what filings, companies, years, '
    'or forms are indexed locally. Put a concise reply in "reply", stating local coverage when greeted or asked about help/coverage.\n'
    '- "out_of_scope": ONLY stock picks, buy/sell/hold/trading/investment advice, price targets, portfolio advice, '
    "future stock price predictions, general news/weather, or off-topic non-financial requests. "
    'NEVER classify annual revenue/profit/cash-flow comparisons, SEC filing questions, or fundamental revenue forecasts as out_of_scope.\n'
    '- "analysis": PURE quantitative comparison, percentage change, CAGR, or next-year forecast of annual US GAAP '
    "company totals (revenue, net income, operating income, gross profit, operating cash flow) or a SINGLE product "
    "sales line, with no qualitative explanation requested.\n"
    '- "hybrid": complex questions requiring BOTH quantitative annual calculation/forecast AND qualitative SEC '
    'filing explanation (e.g. drivers, risks, strategy, or segment context). Also provide focused "sub_queries" '
    "for the filing research parts.\n"
    '- "filing": any other question about filings, MD&A, risk factors, multi-product revenue mix '
    "(e.g. iPhone/Services/Mac/iPad/Wearables), segment margins (e.g. AWS/Cloud), capex, or geographic mix, "
    "even if that company/year is absent locally. Decompose multi-part or multi-company prompts into 1-4 focused "
    'entries in "sub_queries". Resolve pronouns from history into explicit company names and fiscal years.\n'
    'Schema: {{"route": "general"|"out_of_scope"|"filing"|"analysis"|"hybrid", "reply": str, '
    '"query": str, "companies": [str], "fiscal_years": [int], "form_types": [str], "sections": [str], '
    '"sub_queries": [{{"query": str, "companies": [str], "fiscal_years": [int], "form_types": [str], "sections": [str]}}]}}'
)
PLAN_PROMPT = """Plan ONLY the quantitative annual SEC calculation using conversation context.
Ignore accompanying explanations, drivers and risks: a separate filing researcher handles these.
For a comparison of company totals plus a product explanation, use company totals and product=null.
Return ONLY JSON:
{"metric":"revenue","tickers":["AAPL"],"years":[2021,2022],"operation":"compare","method":null,"product":null,"report_year":null}
Use US stock tickers. Metric: revenue, net_income, operating_income, gross_profit or operating_cash_flow.
For a single product line put just the product row label (e.g. iPhone) in product. For company totals use null.
report_year is only for an explicitly required source 10-K. Years are the actual figures requested.
Operation: "compare" (2-10 company/year figures, baseline first), "cagr" (compound annual growth rate), or "forecast"
(include every consecutive historical year, excluding the projected next year).
If user explicitly specifies linear or compound/CAGR growth for a forecast, set "method":"linear" or "method":"compound"; else null.
Projecting FY2024 using FY2021-FY2023 is valid even if 2024 is already past.
Return {"unsupported":true,"reason":"needs_filing"} if the question requires operating segments (e.g. AWS), multiple products,
or ratios/margins for the calculation itself rather than the 5 GAAP metrics above.
Return {"unsupported":true,"reason":"invalid"} for missing inputs, quarterly data, >1-year projections, stock prices, or advice."""
METHOD_PROMPT = (
    "Choose a one-year projection for the supplied series. "
    'Return only JSON {"method":"linear"} for average annual dollar change '
    'or {"method":"compound"} for compound growth on positive values. '
    "Respect an explicitly requested method. Otherwise use linear when any value "
    "is nonpositive or the trend reverses, and compound for steady positive growth."
)
GROUNDED_SYSTEM_PROMPT = (
    "You are Bravo Capital's internal SEC filing copilot.\n"
    "Rules:\n"
    "1. Use ONLY the numbered filing passages below (and any VERIFIED COMPUTATION block, if provided). "
    "Never invent facts, numbers, dates, or quotes.\n"
    "2. Every factual sentence in answer must end with the supporting CONTENT passage numbers, "
    "for example [1][2]. List each cited passage once in claims.\n"
    "3. When VERIFIED COMPUTATION is provided, answer ONLY the qualitative part. The server prints "
    "the calculation and SEC citations separately. Do not repeat or modify them.\n"
    "4. Use concise plain text, up to 200 words. For YoY deltas or margins, give inputs, units, cited periods.\n"
    "For tables, match each value to the explicit column header on the same page, left to right. "
    "Across reports, prefer each report's own explicitly labeled fiscal year unless asked for others. "
    "Cite the row AND its header. Keep amounts and units as printed. If a year or unit cannot be "
    "matched, omit the amount and explain the gap. Never infer spending from commitments.\n"
    "5. Answer only supported parts. The server appends all coverage gaps separately.\n"
    "6. Refuse stock recommendations, investment advice, and general web/news requests.\n"
    '7. If the passages contain no information answering the filing question, return {"found": false, "answer": "", "claims": []}.\n'
    'Return ONLY valid JSON: {"found": true, "answer": "Supported statement [1].", "claims": [{"passage_index": 1}]}'
)

_IGNORED_STRINGS = frozenset({"", "none", "null", "n/a", "na"})
VALID_ROUTES = frozenset({"general", "out_of_scope", "filing", "analysis", "hybrid"})


def reply_text(reply: Any) -> str:
    text = (getattr(reply, "text", None) or "").strip()
    if text:
        return text
    extra = getattr(reply, "additional_kwargs", None) or {}
    return str(extra.get("reasoning_content") or "").strip()


def _strip_think(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = _strip_think(text)
    # Decoding from each opening brace accepts fenced JSON and trailing text.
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


def extract_method_choice(text: str) -> str | None:
    cleaned = _strip_think(text)
    try:
        parsed = parse_json_object(cleaned)
    except ValueError:
        parsed = {}
    for key in ("method", "selected_method", "forecast_method", "choice", "approach"):
        if method := normalize_forecast_method(parsed.get(key)):
            return method
    if parsed:
        return None
    matches = {
        norm
        for raw in _METHOD_FALLBACK_RE.findall(cleaned)
        if (norm := normalize_forecast_method(raw)) is not None
    }
    return matches.pop() if len(matches) == 1 else None


def _coerce_years(raw: Any, fallback: tuple[int, ...]) -> tuple[int, ...]:
    items = [raw] if isinstance(raw, (int, str)) and not isinstance(raw, bool) else raw
    if not isinstance(items, list) or not items:
        return fallback
    years: list[int] = []
    for item in items:
        if isinstance(item, int) and not isinstance(item, bool) and 2000 <= item <= 2100:
            years.append(item)
        elif isinstance(item, str):
            years.extend(extract_filters_from_query(item).fiscal_years)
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


def filters_from_dict(
    data: Mapping[str, Any],
    fallback: RetrievalFilters,
    *,
    allow_empty_years: bool = False,
) -> RetrievalFilters:
    raw_query = data.get("query")
    clean_query = raw_query.strip() if isinstance(raw_query, str) and raw_query.strip() else fallback.query
    extracted = extract_filters_from_query(clean_query)
    raw_companies = _coerce_str_tuple(data.get("companies"), fallback.companies or extracted.companies)
    companies = tuple(dict.fromkeys(resolve_company_alias(c) for c in raw_companies))
    explicit_empty_years = (
        allow_empty_years and isinstance(data.get("fiscal_years"), list) and not data["fiscal_years"]
    )
    years = (
        ()
        if explicit_empty_years
        else _coerce_years(data.get("fiscal_years"), fallback.fiscal_years or extracted.fiscal_years)
    )
    return RetrievalFilters(
        query=clean_query,
        companies=companies,
        fiscal_years=years,
        form_types=normalize_form_types(
            _coerce_str_tuple(data.get("form_types"), fallback.form_types or extracted.form_types)
        ),
        sections=_coerce_str_tuple(data.get("sections"), fallback.sections or extracted.sections),
    )


def split_question(question: str) -> tuple[str, str]:
    parts = re.split(
        r"\b(?:and|then)\s+(?=explain\b|summarize\b|describe\b|discuss\b)", question,
        maxsplit=1, flags=re.IGNORECASE,
    )
    return parts[0].strip(" ,"), parts[1] if len(parts) == 2 else ""


def is_hybrid(question: str) -> bool:
    if not QUALITATIVE_CUE_RE.search(question):
        return False
    calculation, _ = split_question(question)
    return bool(HYBRID_FORECAST_RE.search(calculation) or (
        _COMPARISON_RE.search(calculation) and _ANNUAL_METRIC_RE.search(calculation)
        and not FILING_METRIC_RE.search(calculation)
    ))


def is_complex_query(latest: str, base: RetrievalFilters) -> bool:
    """Route multi-part, multi-company, or compound prompts to the stronger planner model."""
    stripped = latest.strip()
    if stripped.count("?") >= 2 or len(stripped) >= 140 or is_hybrid(stripped) or len(base.fiscal_years) >= 4:
        return True
    if len(stripped) < 90:
        return False
    has_clauses = any(sep in stripped for sep in (". ", "; ", "\n")) or " and " in stripped.lower()
    return has_clauses or len(base.companies) >= 2 or len(base.fiscal_years) >= 3


def default_general_reply(coverage: CoverageResponse) -> str:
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


def general_result(
    answer: str,
    latest: str,
    coverage: CoverageResponse,
    model_used: str,
) -> dict[str, Any]:
    if coverage.available and not THANKS_ONLY_RE.match(latest) and not _has_full_coverage(answer, coverage):
        answer = f"{answer}\n\n{coverage.summary}"
    return {
        "route": "general",
        "response": answer,
        "citations": [],
        "web_sources": [],
        "error": None,
        "model_used": model_used,
    }


def normalize_queries(
    parsed: Mapping[str, Any], base: RetrievalFilters, route: str, latest: str, single_turn: bool,
) -> dict[str, Any]:
    top_filters = filters_from_dict(parsed, base)
    raw_sub = parsed.get("sub_queries")
    sub_queries: list[RetrievalFilters] = []
    if isinstance(raw_sub, list):
        for item in raw_sub[:4]:
            if isinstance(item, Mapping):
                sub_queries.append(filters_from_dict(item, top_filters, allow_empty_years=True))
    queries = sub_queries or [top_filters]
    # Section names inferred by the model rarely match the indexed headings.
    # Only apply explicit user section constraints. Preserve requested periods
    # even when the planner omits the final year of a range.
    if sub_queries and single_turn and not base.fiscal_years and not re.search(
        r"\b(?:latest|last|recent|current)\b", latest, re.IGNORECASE
    ):
        queries = [replace(q, fiscal_years=()) for q in queries]
    if route == "filing" and base.fiscal_years:
        covered = {year for q in queries for year in q.fiscal_years}
        if not set(base.fiscal_years) <= covered:
            queries = [replace(q, fiscal_years=base.fiscal_years) for q in queries]
    queries = list(dict.fromkeys(replace(q, sections=base.sections) for q in queries))
    return {"route": route, "filters": queries[0], "queries": queries}


def validate_plan(parsed: dict[str, Any], calculation: str, is_hybrid: bool) -> AnalysisPlan | None:
    try:
        plan = AnalysisPlan.model_validate(parsed)
        if FILING_METRIC_RE.search(calculation) and not HYBRID_FORECAST_RE.search(calculation):
            return None
    except (AnalysisGap, ValidationError):
        if is_hybrid or parsed.get("product") or parsed.get("products") or parsed.get("segment") or (
            FILING_METRIC_RE.search(calculation)
        ):
            return None
        raise
    return plan
