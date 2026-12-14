import pytest
from pydantic import ValidationError

from app.models import ChatRequest, ChatResponse


@pytest.mark.parametrize("message", ["x", "x" * 100])
def test_chat_request_accepts_short_messages(message: str) -> None:
    request = ChatRequest(message=message)

    assert request.message == message
    assert request.thread_id == "default"


def test_chat_request_accepts_4000_characters() -> None:
    request = ChatRequest(message="x" * 4000)

    assert len(request.message) == 4000


@pytest.mark.parametrize("message", ["", "x" * 4001])
def test_chat_request_rejects_message_outside_length_bounds(message: str) -> None:
    with pytest.raises(ValidationError):
        ChatRequest(message=message)


def test_chat_request_accepts_conversation_thread_id() -> None:
    request = ChatRequest(message="Continue our conversation", thread_id="thread-123")

    assert request.thread_id == "thread-123"


def test_chat_response_includes_processing_metadata() -> None:
    response = ChatResponse(
        response="Hello!",
        thread_id="thread-123",
        model_used="qwen/qwen3-1.7b",
        cached=False,
        processing_time_ms=125,
    )

    assert response.model_used == "qwen/qwen3-1.7b"
    assert response.cached is False
    assert response.processing_time_ms == 125
    assert response.timestamp.utcoffset().total_seconds() == 0


def test_chat_response_rejects_negative_processing_time() -> None:
    with pytest.raises(ValidationError):
        ChatResponse(
            response="Hello!",
            thread_id="thread-123",
            model_used="qwen/qwen3-1.7b",
            cached=False,
            processing_time_ms=-1,
        )


def test_blank_chat_fields():
    with pytest.raises(ValidationError):
        ChatRequest(message="  ")
    with pytest.raises(ValidationError):
        ChatRequest(message="hello", thread_id=" ")
    assert ChatRequest(message="hello", thread_id=None).thread_id is None
