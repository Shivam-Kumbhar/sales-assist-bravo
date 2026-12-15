"""
pydantic models for input validation and response structuring
"""

from datetime import UTC, datetime
from uuid import UUID

from pydantic import BaseModel, Field, NonNegativeInt, field_validator


class ChatRequest(BaseModel):
    """Request payload for sending a message to the chat agent."""

    message: str = Field(
        min_length=1,
        max_length=4000,
        description="Message text to send to the agent. Must contain 1 to 4,000 characters.",
    )
    thread_id: str | None = Field(
        default="default",
        description=(
            "Conversation thread identifier. Provide an existing ID to continue "
            "that conversation. Omission uses the default thread. Pass null for a new one."
        ),
    )

    @field_validator("message", "thread_id")
    @classmethod
    def reject_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Must contain non-whitespace characters")
        return value


class Citation(BaseModel):
    passage_id: UUID
    document_id: UUID
    document_version: str = Field(pattern=r"^[0-9a-f]{64}$")
    pdf_page: int = Field(ge=1)
    printed_page_label: str | None = None
    citation_label: str = Field(min_length=1)
    excerpt: str = Field(min_length=1)

    @field_validator("citation_label", "excerpt")
    @classmethod
    def reject_blank_fields(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Must contain non-whitespace characters")
        return value


class Source(BaseModel):
    company: str
    form_type: str
    fiscal_year: int


class ResolvedCitation(Citation):
    citation_id: UUID | None = None
    source: Source


class WebSource(BaseModel):
    title: str
    url: str = Field(pattern=r"^https://www\.sec\.gov/Archives/edgar/data/")


class ChatResponse(BaseModel):
    """Response payload from the chat agent."""

    citations: list[ResolvedCitation] = Field(default_factory=list)
    web_sources: list[WebSource] = Field(default_factory=list)
    response: str = Field(description="The agent's response to the user's message.")
    thread_id: str = Field(description="The conversation thread identifier for this interaction.")
    model_used: str = Field(description="Identifier of the model that generated the response.")
    cached: bool = Field(description="Whether the response was served from cache.")
    processing_time_ms: int = Field(
        ge=0,
        description="Time taken to process the request, in milliseconds.",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC date and time when this response was created.",
    )


class HealthResponse(BaseModel):
    """Response payload for health check endpoint."""

    status: str = "healthy"
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC date and time when this health check response was created.",
    )
    environment: str
    version: str = "1.0.0"
    checks: dict = Field(default_factory=dict)


class MetricResponse(BaseModel):
    """metrics about the endpoint response"""

    total_requests: NonNegativeInt
    total_errors: NonNegativeInt
    error_rate: float = Field(ge=0, le=1, description="Fraction of requests that failed.")
    avg_latency_ms: float = Field(ge=0, allow_inf_nan=False)
    cache_hit_rate: str
    total_input_tokens: NonNegativeInt
    total_output_tokens: NonNegativeInt
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC date and time when this metrics response was created.",
    )


class ErrorResponse(BaseModel):
    """standard error response model for the API"""

    error: str
    details: str | None = None
    request_id: str | None = None


class CompanyCoverage(BaseModel):
    company: str
    ticker: str
    years: list[int]
    forms: list[str]
    filings: list[str]


class CoverageResponse(BaseModel):
    available: bool = True
    total_filings: NonNegativeInt = 0
    companies: list[CompanyCoverage] = Field(default_factory=list)
    summary: str
