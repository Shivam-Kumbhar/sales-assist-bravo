from typing import Annotated
from urllib.parse import urlsplit

from langchain_core.messages import BaseMessage, HumanMessage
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
from typing_extensions import TypedDict

from app.config import get_settings


class AgentState(TypedDict):
    """
    State for the production agent.
    Uses Annotated with add_messages reducer for message accumulation.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    error: str | None
    retry_count: int
    retryable: bool
    response: str
    model_used: str


class ProductionAgent:
    """
    A production-ready langgraph agent with
     -- retry and fallback model support.
     -- graceful error handling and logging.
     -- langsmith tracing support."""

    def __init__(self):
        settings = get_settings()
        api_key = settings.openai_api_key.get_secret_value().strip()
        if not api_key:
            if urlsplit(settings.base_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
                raise ValueError("Set OPENAI_API_KEY for a remote model endpoint.")
            api_key = "lm-studio"
        options = {
            "base_url": settings.base_url,
            "timeout": 30,
            "api_key": api_key,
            "max_retries": settings.max_retries,
        }
        self.primary_llm = ChatOpenAI(model=settings.primary_model, **options)
        self.fallback_llm = self.primary_llm
        if settings.fallback_model and settings.fallback_model != settings.primary_model:
            self.fallback_llm = ChatOpenAI(model=settings.fallback_model, **options)
        self.fallback_enabled = bool(settings.fallback_model)
        self.max_retries = settings.max_retries
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build the LangGraph state machine."""

        def process_message(state: AgentState) -> dict:
            """Try to process the message with the primary model."""
            try:
                response = self.primary_llm.invoke(state["messages"])

                return {
                    "messages": [response],
                    "error": None,
                    "model_used": self.primary_llm.model_name,
                }

            except OpenAIError as e:
                return {
                    "error": "The model request failed.",
                    "retryable": not isinstance(e, (AuthenticationError, PermissionDeniedError, BadRequestError)),
                }

        def try_fallback(state: AgentState) -> dict:
            """Fallback to secondary model."""
            try:
                response = self.fallback_llm.invoke(state["messages"])

                return {
                    "messages": [response],
                    "error": None,
                    "model_used": self.fallback_llm.model_name,
                    "retry_count": 1,
                }

            except OpenAIError:
                return {
                    "error": "The model request failed.",
                    "retry_count": 1,
                    "model_used": "",
                }

        def handle_error(state: AgentState) -> dict:
            """Return a graceful error message."""
            return {
                "response": "I'm sorry, I'm having trouble processing your request right now. Please try again in a moment.",
                "model_used": "",
            }

        def route_after_process(state: AgentState) -> str:
            """Decide what to do after primary model attempt."""

            if state.get("error") is None:
                return "done"

            elif state["retryable"] and self.fallback_enabled:
                return "fallback"

            else:
                return "error"

        def route_after_fallback(state: AgentState) -> str:
            """Decide what to do after fallback attempt."""

            if state.get("error") is None:
                return "done"

            else:
                return "error"

        # Build the graph
        graph = StateGraph(AgentState)

        # Register nodes
        graph.add_node("process", process_message)
        graph.add_node("fallback", try_fallback)
        graph.add_node("error", handle_error)

        # Set entry point
        graph.add_edge(START, "process")

        # Conditional routing after primary model
        graph.add_conditional_edges(
            "process",
            route_after_process,
            {
                "done": END,
                "fallback": "fallback",
                "error": "error",
            },
        )

        # Conditional routing after fallback model
        graph.add_conditional_edges(
            "fallback",
            route_after_fallback,
            {
                "done": END,
                "error": "error",
            },
        )

        graph.add_edge("error", END)

        return graph.compile()

    @traceable(name="production_agent_invoke")
    def invoke(self, message: str | list[BaseMessage]) -> dict:
        """
        Invoke the agent with a user message.
        Returns: {"response": str, "model_used": str, "error": str | None}
        """

        messages = ([HumanMessage(content=message)] if isinstance(message, str)
                    else [item.model_copy() for item in message])
        if not messages:
            raise ValueError("At least one message is required.")
        result = self.graph.invoke(
            {
                "messages": messages,
                "error": None,
                "retry_count": 0,
                "model_used": "",
            }
        )

        return {
            **result,
            "response": result["response"] if result.get("error") else result["messages"][-1].text,
            "model_used": result.get("model_used", "unknown"),
            "error": result.get("error"),
        }
