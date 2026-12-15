import json
from contextlib import asynccontextmanager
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

    # Unknown company with a year still goes through fast_llm so the company filter isn't dropped.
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
