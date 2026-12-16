import asyncio
import json
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langsmith import tracing_context
from openai import APIConnectionError, AuthenticationError

from app.agent import ProductionAgent, _parse_json_object
from app.config import Settings
from app.retrieval.filters import CoverageGap, RetrievalFilters
from app.retrieval.search import RetrievalResult, RetrievedPassage


def _sample_retrieval(with_gap: bool = False) -> RetrievalResult:
    hit = RetrievedPassage(
        passage_id=uuid4(),
        document_id=uuid4(),
        document_version="a" * 64,
        company="Apple",
        ticker="AAPL",
        form_type="10-K",
        fiscal_year=2022,
        fiscal_period="FY",
        pdf_page=24,
        printed_page_label="21",
        section="Products and Services Performance",
        passage_index=10,
        content="iPhone net sales were $205,489 million in 2022.",
        rrf_score=0.032,
        semantic_rank=1,
        lexical_rank=1,
    )
    gaps = (
        CoverageGap(
            missing_periods=(("Apple", 2025),),
            warnings=("Filing period(s) unavailable in published corpus: Apple FY2025.",),
        )
        if with_gap
        else CoverageGap()
    )
    return RetrievalResult(
        filters=RetrievalFilters(query="Apple revenue", companies=("Apple",), fiscal_years=(2022,)),
        hits=(hit,),
        gaps=gaps,
    )


def _noop_session():
    @asynccontextmanager
    async def _ctx():
        yield object()

    return _ctx()


@pytest.fixture
def grounded_setup(monkeypatch, clean_settings_env):
    settings = Settings(
        _env_file=None,
        openai_api_key="",
        openai_base_url="http://127.0.0.1:1234/v1",
        openai_model="primary-heavy",
        fallback_model="fast-fallback",
        langchain_tracing_v2=False,
    )
    monkeypatch.setattr("app.agent.get_settings", lambda: settings)

    primary = Mock(model_name="primary-heavy")
    primary.ainvoke = AsyncMock()
    fallback = Mock(model_name="fast-fallback")
    fallback.ainvoke = AsyncMock(return_value=AIMessage(content=json.dumps({"route": "filing"})))

    def make_llm(model: str, **kwargs):
        return primary if model == "primary-heavy" else fallback

    constructor = Mock(side_effect=make_llm)
    monkeypatch.setattr("app.agent.ChatOpenAI", constructor)

    retriever = Mock()
    retriever.retrieve = AsyncMock(return_value=_sample_retrieval())

    with tracing_context(enabled=False):
        yield constructor, primary, fallback, retriever


def test_product_comparison_reuses_one_verified_row(grounded_setup):
    _, primary, router, retriever = grounded_setup
    router.ainvoke.return_value = AIMessage(content='{"route":"analysis"}')
    primary.ainvoke.return_value = AIMessage(
        content='{"operation":"compare","metric":"revenue","product":"iPhone",'
        '"tickers":["AAPL"],"years":[2021,2022]}'
    )
    result = _sample_retrieval()
    row = "| iPhone | $ 205,489 | $ 191,973 |"
    table = f"Net sales (in millions)\n| | 2022 | 2021 |\n| --- | --- | --- |\n{row}"
    retriever.retrieve.return_value = replace(result, hits=(replace(result.hits[0], content=table),))
    agent = ProductionAgent(retriever=retriever, session_factory=_noop_session)
    state = agent.invoke("Compare Apple iPhone sales for 2021 and 2022.")
    assert [c.excerpt for c in state["citations"]] == [row]
    assert "FY2021: $191,973 million [1]" in state["response"]
    assert "FY2022: $205,489 million [1]" in state["response"]


def test_primary_grounded_response_with_citations(grounded_setup):
    _, primary, _, retriever = grounded_setup
    primary.ainvoke.return_value = AIMessage(
        content=json.dumps(
            {
                "answer": "Apple's iPhone net sales were $205,489 million in 2022 [1].",
                "claims": [
                    {
                        "citation_label": "[1]",
                        "passage_index": 1,
                        "excerpt": "iPhone net sales were $205,489 million in 2022.",
                    }
                ],
            }
        )
    )
    prompt = HumanMessage(content="What was Apple iPhone revenue in 2022?")
    original_id = prompt.id
    state = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke([prompt])

    assert prompt.id == original_id
    assert state["error"] is None
    assert state["model_used"] == "primary-heavy"
    assert state["retry_count"] == 0
    assert len(state["citations"]) == 1
    assert state["citations"][0].pdf_page == 24
    assert state["citations"][0].source.company == "Apple"


@pytest.mark.parametrize("fallback_succeeds", [True, False])
def test_retryable_failure_uses_fallback_with_same_grounding(grounded_setup, fallback_succeeds):
    _, primary, fallback, retriever = grounded_setup
    request = httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions")
    failure = APIConnectionError(request=request)
    primary.ainvoke.side_effect = failure
    if fallback_succeeds:
        fallback.ainvoke.return_value = AIMessage(
            content=json.dumps(
                {
                    "answer": "Recovered: iPhone sales reached $205,489 million [1].",
                    "claims": [
                        {
                            "citation_label": "[1]",
                            "passage_index": 1,
                            "excerpt": "iPhone net sales were $205,489 million in 2022.",
                        }
                    ],
                }
            )
        )
    else:
        fallback.ainvoke.side_effect = failure

    state = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(
        "Apple 2022 iPhone revenue"
    )
    assert state["retry_count"] == 1
    if fallback_succeeds:
        assert state["error"] is None
        assert state["model_used"] == "fast-fallback"
        assert len(state["citations"]) == 1
    else:
        assert state["error"] == "The model request failed."
        assert state["citations"] == []
        assert state["model_used"] == ""


def test_fabricated_citation_rejected_and_retried(grounded_setup):
    _, primary, fallback, retriever = grounded_setup
    bad_payload = AIMessage(
        content=json.dumps(
            {
                "answer": "Fake quote [1].",
                "claims": [{"citation_label": "[1]", "passage_index": 1, "excerpt": "Not in passage"}],
            }
        )
    )
    primary.ainvoke.return_value = bad_payload
    fallback.ainvoke.side_effect = [AIMessage(content=json.dumps({"route": "filing"})), bad_payload]

    state = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(
        "Apple 2022 revenue"
    )
    assert primary.ainvoke.call_count == 1
    assert fallback.ainvoke.call_count == 2
    assert state["error"] is not None
    assert "Fake quote" not in state["response"]
    assert state["citations"] == []


def test_authentication_failure_skips_fallback(grounded_setup):
    _, primary, fallback, retriever = grounded_setup
    request = httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions")
    primary.ainvoke.side_effect = AuthenticationError(
        "Sensitive provider details", response=httpx.Response(401, request=request), body=None
    )
    state = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(
        "Apple 2022 revenue"
    )
    primary.ainvoke.assert_called_once()
    assert fallback.ainvoke.call_count == 1
    assert "QUESTION:" not in fallback.ainvoke.call_args.args[0][-1].content
    assert state["retry_count"] == 0
    assert state["error"] == "The model request failed."


def test_out_of_scope_and_empty_coverage_refuse_without_generation(grounded_setup):
    _, primary, _fallback, retriever = grounded_setup
    agent = ProductionAgent(retriever=retriever, session_factory=_noop_session)

    refusal = agent.invoke("Should I buy Apple stock right now?")
    assert refusal["error"] is None
    assert "out of scope" in refusal["response"].lower()
    retriever.retrieve.assert_not_called()
    primary.ainvoke.assert_not_called()

    retriever.retrieve.return_value = RetrievalResult(
        filters=RetrievalFilters(query="Apple 2025", companies=("Apple",), fiscal_years=(2025,)),
        hits=(),
        gaps=CoverageGap(
            missing_periods=(("Apple", 2025),),
            warnings=("Filing period(s) unavailable in published corpus: Apple FY2025.",),
        ),
    )
    gap_res = agent.invoke("Apple 2025 revenue")
    assert gap_res["error"] is None
    assert "FY2025" in gap_res["response"]
    assert gap_res["citations"] == []
    primary.ainvoke.assert_not_called()


def test_followup_uses_fast_model_for_filter_resolution(grounded_setup):
    _, primary, fallback, retriever = grounded_setup
    fallback.ainvoke.return_value = AIMessage(
        content=json.dumps(
            {
                "query": "Apple Services revenue in 2023",
                "companies": ["Apple"],
                "fiscal_years": [2023],
                "form_types": ["10-Q"],
                "sections": [],
            }
        )
    )
    primary.ainvoke.return_value = AIMessage(
        content=json.dumps(
            {
                "answer": "Supported answer [1].",
                "claims": [
                    {
                        "citation_label": "[1]",
                        "passage_index": 1,
                        "excerpt": "iPhone net sales were $205,489 million in 2022.",
                    }
                ],
            }
        )
    )
    history = [
        HumanMessage(content="Tell me about Apple revenue"),
        AIMessage(content="Apple reported strong iPhone revenue."),
        HumanMessage(content="What about 2023?"),
    ]
    ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(history)
    fallback.ainvoke.assert_called_once()
    assert retriever.retrieve.call_args.kwargs["filters"].companies == ("Apple",)
    assert retriever.retrieve.call_args.kwargs["filters"].fiscal_years == (2023,)


def test_blank_remote_api_key_is_rejected(monkeypatch, clean_settings_env):
    settings = Settings(
        _env_file=None,
        openai_api_key="",
        openai_base_url="https://api.openai.com/v1",
    )
    monkeypatch.setattr("app.agent.get_settings", lambda: settings)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        ProductionAgent()


def _coverage_session():
    class FakeResult:
        def all(self):
            return [
                SimpleNamespace(
                    company="Apple",
                    ticker="AAPL",
                    fiscal_year=2022,
                    form_type="10-K",
                    fiscal_period="FY",
                ),
                SimpleNamespace(
                    company="Apple",
                    ticker="AAPL",
                    fiscal_year=2023,
                    form_type="10-Q",
                    fiscal_period="Q3",
                ),
            ]

    class FakeDB:
        async def execute(self, stmt):
            return FakeResult()

    @asynccontextmanager
    async def _ctx():
        yield FakeDB()

    return _ctx


def test_general_greeting_and_coverage_query_route_via_fast_model(grounded_setup):
    _, primary, fallback, retriever = grounded_setup
    fallback.ainvoke.return_value = AIMessage(
        content=json.dumps({"route": "general", "reply": "Hello! I can help with SEC filings."})
    )
    agent = ProductionAgent(retriever=retriever, session_factory=_coverage_session())

    hi_res = agent.invoke("Hello")
    assert hi_res["error"] is None
    assert hi_res["citations"] == []
    assert hi_res["model_used"] == "fast-fallback"
    assert "Apple (AAPL)" in hi_res["response"]
    assert "2022 10-K" in hi_res["response"]
    assert "Apple (AAPL): 2022 10-K, 2023 Q3 10-Q" in fallback.ainvoke.call_args.args[0][0].content

    cov_res = agent.invoke("What filings do you have for Apple?")
    assert cov_res["error"] is None
    assert "2023 Q3 10-Q" in cov_res["response"]
    retriever.retrieve.assert_not_called()
    primary.ainvoke.assert_not_called()


def test_live_tesla_forecast_routing():
    if os.getenv("BRAVO_LIVE_ROUTER_TEST") != "1":
        pytest.skip("Set BRAVO_LIVE_ROUTER_TEST=1 to exercise the configured fast model")

    async def check():
        agent = ProductionAgent()
        forecast = (
            "Use Tesla’s FY2019–FY2023 annual revenue to project FY2024 revenue. "
            "Show the five inputs, the calculation, and the SEC sources."
        )
        cases = [
            (forecast, "analysis"),
            ("Predict Tesla’s stock price next year", "out_of_scope"),
            ("Should we buy Tesla?", "out_of_scope"),
        ]
        for question, expected in cases:
            # Stop before SEC lookup or calculation so only routing affects this check.
            state = await agent.graph.ainvoke(
                {"messages": [HumanMessage(content=question)]},
                interrupt_after=["parse_filters"],
            )
            assert state["route"] == expected, question

    asyncio.run(check())


def test_llm_out_of_scope_route_refuses_without_retrieval(grounded_setup):
    _, primary, fallback, retriever = grounded_setup
    fallback.ainvoke.return_value = AIMessage(
        content=json.dumps({"route": "out_of_scope", "reply": "I cannot give investment advice."})
    )
    res = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(
        "Is Microsoft undervalued and a good buy?"
    )
    assert res["error"] is None
    assert res["citations"] == []
    assert "out of scope" in res["response"].lower()
    retriever.retrieve.assert_not_called()
    primary.ainvoke.assert_not_called()


def test_verification_failure_passes_error_hint_to_fallback_and_recovers(grounded_setup):
    _, primary, fallback, retriever = grounded_setup
    primary.ainvoke.return_value = AIMessage(
        content=json.dumps(
            {
                "answer": "Fake quote [1].",
                "claims": [{"citation_label": "[1]", "passage_index": 1, "excerpt": "Not in passage"}],
            }
        )
    )
    fallback.ainvoke.side_effect = [
        AIMessage(content=json.dumps({"route": "filing"})),
        AIMessage(
            content=json.dumps(
                {
                    "answer": "Verified iPhone sales were $205,489 million in 2022 [1].",
                    "claims": [
                        {
                            "citation_label": "[1]",
                            "passage_index": 1,
                            "excerpt": "iPhone net sales were $205,489 million in 2022.",
                        }
                    ],
                }
            )
        ),
    ]

    state = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(
        "Apple 2022 revenue"
    )
    assert state["error"] is None
    assert state["retry_count"] == 1
    assert state["model_used"] == "fast-fallback"
    assert len(state["citations"]) == 1
    fallback_prompt = fallback.ainvoke.call_args.args[0][-1].content
    assert "PREVIOUS ATTEMPT ERROR:" in fallback_prompt
    assert "Citation verification failed" in fallback_prompt


def test_parse_json_think_tags_and_fast_router_resilience(grounded_setup):
    parsed = _parse_json_object('<think>internal {draft}</think>\n```json\n{"route": "general", "reply": "Hi"}\n```')
    assert parsed == {"route": "general", "reply": "Hi"}

    _, primary, fallback, retriever = grounded_setup
    agent = ProductionAgent(retriever=retriever, session_factory=_coverage_session())

    fallback.ainvoke.return_value = AIMessage(content="Hello! Ask about 10-K filings.")
    plain_res = agent.invoke("Hello")
    assert plain_res["error"] is None
    assert "Hello!" in plain_res["response"]
    assert "Apple (AAPL)" in plain_res["response"]

    fallback.ainvoke.side_effect = RuntimeError("router down")
    err_res = agent.invoke("What filings do you have?")
    assert err_res["error"] is None
    assert "Apple (AAPL): 2022 10-K, 2023 Q3 10-Q" in err_res["response"]
    retriever.retrieve.assert_not_called()
    primary.ainvoke.assert_not_called()

    from app.planner import GENERAL_FALLBACK_RE

    assert not GENERAL_FALLBACK_RE.search("Explain what the available filings imply about Microsoft capex.")
    assert GENERAL_FALLBACK_RE.search("Which Apple 10-Ks are available?")


def test_empty_database_returns_clear_not_found_message(grounded_setup):
    _, primary, fallback, retriever = grounded_setup
    retriever.retrieve.return_value = RetrievalResult(
        filters=RetrievalFilters(query="Apple 2022 revenue", companies=("Apple",), fiscal_years=(2022,)),
        hits=(),
        gaps=CoverageGap(),
    )
    res = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(
        "Apple 2022 revenue"
    )
    assert res["error"] is None
    assert res["response"] == "Sorry, my database doesn't have information matching that request."
    assert res["citations"] == []
    primary.ainvoke.assert_not_called()

    # The router must keep the company filter even for an unknown company.
    fallback.ainvoke.reset_mock()
    fallback.ainvoke.return_value = AIMessage(
        content=json.dumps(
            {
                "route": "filing",
                "reply": "",
                "query": "Tesla 2023 revenue",
                "companies": ["Tesla"],
                "fiscal_years": [2023],
                "form_types": [],
                "sections": [],
            }
        )
    )
    retriever.retrieve.return_value = RetrievalResult(
        filters=RetrievalFilters(query="Tesla 2023 revenue", companies=("Tesla",), fiscal_years=(2023,)),
        hits=(),
        gaps=CoverageGap(
            missing_companies=("Tesla",),
            warnings=("Company coverage missing from published corpus: Tesla.",),
        ),
    )
    tesla_res = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(
        "Tell me about Tesla's 2023 revenue"
    )
    fallback.ainvoke.assert_called_once()
    assert retriever.retrieve.call_args.kwargs["filters"].companies == ("Tesla",)
    assert "Sorry, my database doesn't have information matching that request." in tesla_res["response"]
    assert "Tesla" in tesla_res["response"]


def test_single_turn_company_queries_still_use_fast_router(grounded_setup):
    _, primary, fallback, retriever = grounded_setup
    agent = ProductionAgent(retriever=retriever, session_factory=_coverage_session())

    fallback.ainvoke.return_value = AIMessage(
        content=json.dumps({"route": "out_of_scope", "reply": "I cannot recommend stocks."})
    )
    oos = agent.invoke("Should we buy Apple or Microsoft?")
    assert oos["error"] is None
    assert "out of scope" in oos["response"].lower()
    retriever.retrieve.assert_not_called()
    primary.ainvoke.assert_not_called()

    fallback.ainvoke.return_value = AIMessage(
        content=json.dumps({"route": "general", "reply": "I have Apple filings."})
    )
    cov = agent.invoke("Which Apple 10-Ks are available?")
    assert cov["error"] is None
    assert "2022 10-K" in cov["response"]
    assert "2023 Q3 10-Q" in cov["response"]

    fallback.ainvoke.return_value = AIMessage(
        content=json.dumps({"route": "general", "reply": "You're welcome!"})
    )
    thanks = agent.invoke("Thanks!")
    assert thanks["response"] == "You're welcome!"


def test_router_sanitization_and_insufficient_evidence_flag(grounded_setup):
    assert _parse_json_object('reasoning {skip}\n</think>\n{"route": "filing"} trailing {x}') == {
        "route": "filing"
    }

    _, primary, fallback, retriever = grounded_setup
    fallback.ainvoke.return_value = AIMessage(
        content=json.dumps(
            {
                "route": "filing",
                "query": "Microsoft Corporation 2022 revenue",
                "companies": [None, "Microsoft Corporation"],
                "fiscal_years": ["FY2022"],
                "form_types": ["10k", "all"],
                "sections": ["null"],
            }
        )
    )
    primary.ainvoke.return_value = AIMessage(
        content=json.dumps({"found": False, "answer": "", "claims": []})
    )

    res = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(
        "What did Microsoft say about quantum teleportation?"
    )
    filt = retriever.retrieve.call_args.kwargs["filters"]
    assert filt.companies == ("Microsoft",)
    assert filt.fiscal_years == (2022,)
    assert filt.form_types == ("10-K",)
    assert filt.sections == ()
    assert res["error"] is None
    assert res["citations"] == []
    assert res["response"] == "Sorry, my database doesn't have information matching that request."

    fallback.ainvoke.side_effect = [
        AIMessage(content=json.dumps({"route": "filing"})),
        AIMessage(
            content=json.dumps(
                {
                    "answer": "Recovered [1].",
                    "claims": [
                        {
                            "citation_label": "[1]",
                            "passage_index": 1,
                            "excerpt": "iPhone net sales were $205,489 million in 2022.",
                        }
                    ],
                }
            )
        ),
    ]
    primary.ainvoke.return_value = AIMessage(
        content=json.dumps(
            {
                "answer": "Bad bool [1].",
                "claims": [{"citation_label": "[1]", "passage_index": True, "excerpt": "x"}],
            }
        )
    )
    retried = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(
        "Apple 2022 revenue"
    )
    assert retried["error"] is None
    assert retried["retry_count"] == 1
    assert len(retried["citations"]) == 1


def test_complex_query_subqueries_and_hybrid_bridge(grounded_setup, monkeypatch):
    from decimal import Decimal

    from app.analysis import Figure
    from app.models import WebSource

    _, primary, fallback, retriever = grounded_setup
    hit_apple = _sample_retrieval().hits[0]
    hit_msft = replace(
        hit_apple,
        passage_id=uuid4(),
        company="Microsoft",
        ticker="MSFT",
        fiscal_year=2022,
        content="Azure revenue grew strongly on enterprise cloud migration.",
    )
    retriever.retrieve.side_effect = [
        RetrievalResult(
            filters=RetrievalFilters(query="Apple", companies=("Apple",), fiscal_years=(2022,)),
            hits=(hit_apple,),
            gaps=CoverageGap(),
        ),
        RetrievalResult(
            filters=RetrievalFilters(query="Microsoft", companies=("Microsoft",), fiscal_years=(2022,)),
            hits=(hit_msft,),
            gaps=CoverageGap(),
        ),
    ]

    complex_question = (
        "Compare Apple and Microsoft FY2022 revenue, and explain what drove Apple's iPhone "
        "performance and Microsoft's cloud growth?"
    )
    primary.ainvoke.side_effect = [
        AIMessage(
            content=json.dumps(
                {
                    "route": "hybrid",
                    "sub_queries": [
                        {"query": "Apple iPhone performance", "companies": ["Apple"], "fiscal_years": [2022]},
                        {"query": "Microsoft cloud growth", "companies": ["Microsoft"], "fiscal_years": [2022]},
                    ],
                }
            )
        ),
        AIMessage(
            content=json.dumps(
                {
                    "metric": "revenue",
                    "operation": "compare",
                    "tickers": ["AAPL", "MSFT"],
                    "years": [2022],
                }
            )
        ),
        AIMessage(
            content=json.dumps(
                {
                    "found": True,
                    "answer": "Revenue differed [SEC 1][SEC 2]; iPhone grew [1] and Azure expanded [2].",
                    "claims": [
                        {
                            "citation_label": "[1]",
                            "passage_index": 1,
                            "excerpt": "iPhone net sales were $205,489 million in 2022.",
                        },
                        {
                            "citation_label": "[2]",
                            "passage_index": 2,
                            "excerpt": "Azure revenue grew strongly on enterprise cloud migration.",
                        },
                    ],
                }
            )
        ),
    ]
    sources = [
        WebSource(title="AAPL 10-K", url="https://www.sec.gov/Archives/edgar/data/1/a"),
        WebSource(title="MSFT 10-K", url="https://www.sec.gov/Archives/edgar/data/2/m"),
    ]
    figures = [
        Figure("AAPL", 2022, Decimal(394328), "[SEC 1]"),
        Figure("MSFT", 2022, Decimal(198270), "[SEC 2]"),
    ]
    monkeypatch.setattr("app.agent.edgar_figures", AsyncMock(return_value=(figures, sources)))

    agent = ProductionAgent(retriever=retriever, session_factory=_noop_session)
    res = agent.invoke(complex_question)

    fallback.ainvoke.assert_not_called()
    assert retriever.retrieve.await_count == 2
    assert len(res["citations"]) == 2
    assert res["web_sources"] == sources
    assert "VERIFIED COMPUTATION" in primary.ainvoke.call_args.args[0][-1].content


def test_analysis_needs_filing_fallback_and_explicit_forecast_method(grounded_setup, monkeypatch):
    from decimal import Decimal

    from app.analysis import Figure
    from app.models import WebSource

    _, primary, fallback, retriever = grounded_setup
    fallback.ainvoke.side_effect = [
        AIMessage(content=json.dumps({"route": "analysis"})),
    ]
    primary.ainvoke.side_effect = [
        AIMessage(content=json.dumps({"unsupported": True, "reason": "needs_filing"})),
        AIMessage(
            content=json.dumps(
                {
                    "answer": "iPhone revenue was $205,489 million [1].",
                    "claims": [
                        {
                            "citation_label": "[1]",
                            "passage_index": 1,
                            "excerpt": "iPhone net sales were $205,489 million in 2022.",
                        }
                    ],
                }
            )
        ),
    ]
    agent = ProductionAgent(retriever=retriever, session_factory=_noop_session)
    fallback_res = agent.invoke("Compare Apple segment margins in 2022")
    assert fallback_res["error"] is None
    assert len(fallback_res["citations"]) == 1

    # Explicit compound method succeeds even if analysis_llm fails or omits method.
    fallback.ainvoke.side_effect = [AIMessage(content=json.dumps({"route": "analysis"}))]
    primary.ainvoke.side_effect = [
        AIMessage(
            content=json.dumps(
                {
                    "metric": "revenue",
                    "operation": "forecast",
                    "method": "cagr",
                    "tickers": ["Costco"],
                    "years": [2021, 2022, 2023],
                }
            )
        )
    ]
    monkeypatch.setattr(
        "app.agent.edgar_figures",
        AsyncMock(
            return_value=(
                [
                    Figure("COST", 2021, Decimal(100), "[SEC 1]"),
                    Figure("COST", 2022, Decimal(110), "[SEC 2]"),
                    Figure("COST", 2023, Decimal(121), "[SEC 3]"),
                ],
                [WebSource(title="COST", url="https://www.sec.gov/Archives/edgar/data/1/c")],
            )
        ),
    )
    compound_res = agent.invoke("Forecast Costco revenue with compound growth")
    assert "Method: compound projection." in compound_res["response"]
    assert "FY2024 projection: $133.10 million" in compound_res["response"]


def test_hybrid_missing_local_passages_keeps_verified_edgar_result(grounded_setup, monkeypatch):
    from decimal import Decimal

    from app.analysis import Figure
    from app.models import WebSource

    _, primary, _fallback, retriever = grounded_setup
    retriever.retrieve.return_value = RetrievalResult(
        filters=RetrievalFilters(query="Tesla risks", companies=("Tesla",), fiscal_years=(2023,)),
        hits=(),
        gaps=CoverageGap(
            missing_companies=("Tesla",),
            warnings=("Company coverage missing from published corpus: Tesla.",),
        ),
    )
    primary.ainvoke.side_effect = [
        AIMessage(
            content=json.dumps(
                {
                    "route": "hybrid",
                    "sub_queries": [{"query": "Tesla risks", "companies": ["Tesla"], "fiscal_years": [2023]}],
                }
            )
        ),
        AIMessage(
            content=json.dumps(
                {
                    "metric": "revenue",
                    "operation": "forecast",
                    "method": "linear",
                    "tickers": ["TSLA"],
                    "years": [2021, 2022, 2023],
                }
            )
        ),
    ]
    sources = [WebSource(title="TSLA", url="https://www.sec.gov/Archives/edgar/data/1/t")]
    monkeypatch.setattr(
        "app.agent.edgar_figures",
        AsyncMock(
            return_value=(
                [
                    Figure("TSLA", 2021, Decimal(100), "[SEC 1]"),
                    Figure("TSLA", 2022, Decimal(120), "[SEC 2]"),
                    Figure("TSLA", 2023, Decimal(140), "[SEC 3]"),
                ],
                sources,
            )
        ),
    )
    res = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(
        "Forecast Tesla 2024 revenue from 2021-2023 using linear trend, and summarize Tesla 2023 risk factors."
    )
    assert res["error"] is None
    assert "FY2024 projection: $160.00 million" in res["response"]
    assert "Coverage notes: Local filing passages were unavailable" in res["response"]
    assert res["web_sources"] == sources


def test_forecast_plus_drivers_keeps_requested_years_for_gap_reporting(grounded_setup, monkeypatch):
    from decimal import Decimal

    from app.analysis import Figure
    from app.models import WebSource

    _, primary, _fallback, retriever = grounded_setup

    class FakeResult:
        def all(self):
            return [
                SimpleNamespace(
                    company="Costco",
                    ticker="COST",
                    fiscal_year=2022,
                    form_type="10-K",
                    fiscal_period="FY",
                )
            ]

    class FakeDB:
        async def execute(self, stmt):
            return FakeResult()

    @asynccontextmanager
    async def costco_session():
        yield FakeDB()

    costco_hit = replace(
        _sample_retrieval().hits[0],
        company="Costco",
        ticker="COST",
        fiscal_year=2022,
        content="Comparable sales and membership fees drove Costco revenue growth.",
    )
    retriever.retrieve.return_value = RetrievalResult(
        filters=RetrievalFilters(query="Costco revenue drivers", companies=("Costco",), fiscal_years=(2022,)),
        hits=(costco_hit,),
        gaps=CoverageGap(),
    )

    primary.ainvoke.side_effect = [
        AIMessage(
            content=json.dumps(
                {
                    "route": "filing",
                    "query": "Costco revenue growth drivers",
                    "companies": ["Costco"],
                    "fiscal_years": [2021, 2022, 2023, 2024, 2025],
                }
            )
        ),
        AIMessage(
            content=json.dumps(
                {
                    "metric": "revenue",
                    "operation": "forecast",
                    "method": "compound",
                    "tickers": ["COST"],
                    "years": [2021, 2022, 2023, 2024, 2025],
                }
            )
        ),
        AIMessage(
            content=json.dumps(
                {
                    "found": True,
                    "answer": "Costco FY2026 forecast is $133.10M [SEC 1]; growth was driven by membership fees [1].",
                    "claims": [
                        {
                            "citation_label": "[1]",
                            "passage_index": 1,
                            "excerpt": "Comparable sales and membership fees drove Costco revenue growth.",
                        }
                    ],
                }
            )
        ),
    ]
    sources = [WebSource(title="COST 10-K", url="https://www.sec.gov/Archives/edgar/data/1/c")]
    monkeypatch.setattr(
        "app.agent.edgar_figures",
        AsyncMock(
            return_value=(
                [
                    Figure("COST", 2021, Decimal(100), "[SEC 1]"),
                    Figure("COST", 2022, Decimal(110), "[SEC 2]"),
                    Figure("COST", 2023, Decimal(121), "[SEC 3]"),
                ],
                sources,
            )
        ),
    )

    res = ProductionAgent(retriever=retriever, session_factory=costco_session).invoke(
        "Forecast Costco's FY2026 revenue using FY2021-FY2025 compound growth, and explain what drove Costco's revenue growth in its filings."
    )
    assert res["error"] is None
    assert retriever.retrieve.call_args.kwargs["filters"].fiscal_years == (2021, 2022, 2023, 2024, 2025)
    assert retriever.retrieve.call_args.kwargs["available_pairs"] == {("Costco", 2022, "10-K")}
    assert len(res["citations"]) == 1
    assert res["web_sources"] == sources


@pytest.mark.parametrize("route", ["analysis", "filing"])
def test_comparison_and_explanation_are_separated(grounded_setup, monkeypatch, route):
    from decimal import Decimal

    from app.analysis import Figure
    from app.models import WebSource

    _, primary, _, retriever = grounded_setup
    primary.ainvoke.side_effect = [
        AIMessage(content=json.dumps({"route": route, "sections": ["invented"]})),
        AIMessage(content='{"operation":"compare","metric":"revenue","tickers":["AAPL","MSFT"],"years":[2022]}'),
        AIMessage(content='{"answer":"iPhone sales [1].","claims":[{"passage_index":1}]}'),
    ]
    figures = [Figure("AAPL", 2022, Decimal(12), "[SEC 1]"), Figure("MSFT", 2022, Decimal(10), "[SEC 2]")]
    sources = [WebSource(title=f.ticker, url=f"https://www.sec.gov/Archives/edgar/data/1/{f.ticker}") for f in figures]
    monkeypatch.setattr("app.agent.edgar_figures", AsyncMock(return_value=(figures, sources)))
    agent = ProductionAgent(retriever=retriever, session_factory=_noop_session)
    state = agent.invoke("Compare Apple and Microsoft FY2022 revenue and explain what drove iPhone sales")
    assert state["route"] == "hybrid"
    assert primary.ainvoke.call_args_list[1].args[0][-1].text == "Compare Apple and Microsoft FY2022 revenue"
    assert "QUESTION:\nexplain what drove iPhone sales" in primary.ainvoke.call_args.args[0][-1].text
    assert retriever.retrieve.call_args.kwargs["filters"].sections == ()
    assert "AAPL FY2022: $12 million [SEC 1]" in state["response"]
    assert state["response"].endswith("iPhone sales [1].")
    assert state["citations"][0].excerpt == _sample_retrieval().hits[0].content
    assert state["web_sources"] == sources


@pytest.mark.parametrize("product", ["AWS", ["AWS", "North America"]])
def test_segment_plan_validation_falls_back_without_reason(grounded_setup, product):
    _, primary, router, retriever = grounded_setup
    router.ainvoke.return_value = AIMessage(content='{"route":"analysis"}')
    primary.ainvoke.side_effect = [
        AIMessage(content=json.dumps({
            "operation": "compare", "metric": "operating_income", "product": product,
            "tickers": ["AMZN"], "years": [2021, 2022],
        })),
        AIMessage(content='{"found":false}'),
    ]
    state = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke(
        "Compare AWS operating income in 2021 and 2022"
    )
    assert state["route"] == "filing"
    assert state["error"] is None
    retriever.retrieve.assert_awaited_once()


def test_coverage_snapshot_reused_and_expires(grounded_setup, monkeypatch):
    _, _, _, retriever = grounded_setup
    agent = ProductionAgent(retriever=retriever, session_factory=_coverage_session())
    from app.retrieval.search import fetch_published_coverage

    lookup = AsyncMock(wraps=fetch_published_coverage)
    monkeypatch.setattr("app.agent.fetch_published_coverage", lookup)

    async def check():
        first, second = await asyncio.gather(agent.get_coverage(), agent.get_coverage())
        assert first == second
        assert "available_pairs" not in first.model_dump()
        await agent._search(RetrievalFilters(query="test"))
        assert retriever.retrieve.call_args.kwargs["available_pairs"] == {
            ("Apple", 2022, "10-K"), ("Apple", 2023, "10-Q"),
        }
        lookup.assert_awaited_once()
        agent._coverage_until = 0
        await agent.get_coverage()
        assert lookup.await_count == 2

    asyncio.run(check())


def test_forecast_specialist_timeout_uses_primary(grounded_setup):
    _, primary, _, retriever = grounded_setup
    agent = ProductionAgent(retriever=retriever, session_factory=_noop_session)
    agent.analysis_llm.ainvoke.side_effect = TimeoutError()
    primary.ainvoke.return_value = AIMessage(content='{"method":"linear"}')
    choice = asyncio.run(agent._select_forecast_method("forecast", "revenue", "inputs", None))
    assert choice == "linear"
    primary.ainvoke.assert_awaited_once()


def test_citable_neighbors_preserve_page_and_budget(grounded_setup):
    _, primary, _, retriever = grounded_setup
    result = _sample_retrieval()
    hit = result.hits[0]
    header = replace(hit, passage_id=uuid4(), content="Year ended 2022 2021", pdf_page=23)
    oversized = replace(hit, passage_id=uuid4(), content="x" * 8001)
    result = replace(result, hits=(replace(hit, neighbors=(header, oversized, header)),))
    assert result.evidence()[1:] == (header,)
    retriever.retrieve.return_value = result
    primary.ainvoke.return_value = AIMessage(
        content='{"answer":"Years [2].","claims":[{"passage_index":2}]}'
    )
    state = ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke("Apple periods")
    assert state["citations"][0].passage_id == header.passage_id
    assert state["citations"][0].pdf_page == 23


def test_analysis_followup_does_not_imitate_previous_answer(grounded_setup, monkeypatch):
    from app.analysis import AnalysisGap

    _, primary, router, retriever = grounded_setup
    router.ainvoke.return_value = AIMessage(content=json.dumps({
        "route": "analysis", "query": "Microsoft FY2021 and FY2022 revenue comparison",
    }))
    primary.ainvoke.return_value = AIMessage(
        content='{"operation":"compare","metric":"revenue","tickers":["MSFT"],"years":[2021,2022]}'
    )
    monkeypatch.setattr("app.agent.edgar_figures", AsyncMock(side_effect=AnalysisGap("missing")))
    ProductionAgent(retriever=retriever, session_factory=_noop_session).invoke([
        HumanMessage(content="Compare Apple FY2021 and FY2022 revenue"),
        AIMessage(content="AAPL FY2021: $365,817 million [SEC 1]"),
        HumanMessage(content="What about Microsoft for the same fiscal years?"),
    ])
    messages = primary.ainvoke.call_args.args[0]
    assert len(messages) == 2
    assert "Microsoft FY2021 and FY2022 revenue comparison" in messages[1].text
    assert "[SEC 1]" not in messages[1].text


def test_split_year_headers_must_match_the_page():
    from app.agent import _column_context

    hit = _sample_retrieval().hits[0]
    header = replace(hit, content="Year Ended June 30, 2022 2021 2020")
    assert "2=FY2021" in _column_context(replace(hit, neighbors=(header,)))
    assert not _column_context(replace(hit, neighbors=(replace(header, pdf_page=7),)))
