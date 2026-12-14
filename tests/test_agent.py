from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langsmith import tracing_context
from openai import APIConnectionError, AuthenticationError

from app.agent import ProductionAgent
from app.config import Settings


@pytest.fixture
def model_client(monkeypatch):
    settings = Settings(
        _env_file=None,
        openai_api_key="",
        openai_base_url="http://127.0.0.1:1234/v1",
        openai_model="local",
        fallback_model="local",
        langchain_tracing_v2=False,
    )
    monkeypatch.setattr("app.agent.get_settings", lambda: settings)
    constructor = Mock()
    constructor.return_value.model_name = "local"
    monkeypatch.setattr("app.agent.ChatOpenAI", constructor)
    with tracing_context(enabled=False):
        yield constructor


def test_primary_response(model_client):
    model_client.return_value.invoke.return_value = AIMessage(content="Hello")
    prompt = HumanMessage(content="Hi")
    original_id = prompt.id
    state = ProductionAgent().invoke([prompt])

    assert [message.content for message in state["messages"]] == ["Hi", "Hello"]
    assert prompt.id == original_id
    assert state["error"] is None
    assert state["model_used"] == "local"
    assert state["retry_count"] == 0


@pytest.mark.parametrize("fallback_succeeds", [True, False])
def test_same_model_fallback(model_client, fallback_succeeds):
    request = httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions")
    failure = APIConnectionError(request=request)
    result = AIMessage(content="Recovered") if fallback_succeeds else failure
    model_client.return_value.invoke.side_effect = [failure, result]

    state = ProductionAgent().invoke("Hi")

    assert model_client.call_count == 1
    assert model_client.call_args.kwargs["api_key"] == "lm-studio"
    assert model_client.return_value.invoke.call_count == 2
    assert state["retry_count"] == 1
    if fallback_succeeds:
        assert state["messages"][-1].content == "Recovered"
        assert state["error"] is None
        assert state["model_used"] == "local"
    else:
        assert len(state["messages"]) == 1
        assert state["error"] == "The model request failed."
        assert state["model_used"] == ""


def test_authentication_failure_skips_fallback(model_client):
    request = httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions")
    model_client.return_value.invoke.side_effect = AuthenticationError(
        "Sensitive provider details", response=httpx.Response(401, request=request), body=None,
    )
    state = ProductionAgent().invoke("Hi")
    model_client.return_value.invoke.assert_called_once()
    assert state["retry_count"] == 0
    assert state["error"] == "The model request failed."


def test_blank_remote_api_key_is_rejected(monkeypatch):
    settings = Settings(
        _env_file=None,
        openai_api_key="",
        openai_base_url="https://api.openai.com/v1",
    )
    monkeypatch.setattr("app.agent.get_settings", lambda: settings)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        ProductionAgent()
