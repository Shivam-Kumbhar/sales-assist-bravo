"""Structured logging and per-process request metrics."""

import json
import logging
import math
import time
from datetime import UTC, datetime
from threading import Lock

from app.config import get_settings
from app.models import MetricResponse


class JSONFormatter(logging.Formatter):
    """Format log records as JSON, reserving standard fields."""

    def format(self, record: logging.LogRecord) -> str:
        fields = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
        }
        if record.exc_info:
            fields["exception"] = self.formatException(record.exc_info)

        extra = getattr(record, "extra_data", None)
        if isinstance(extra, dict):
            try:
                return json.dumps(extra | fields, default=str, allow_nan=False)
            except (ValueError, TypeError, RecursionError):
                # Keep the log message even if metadata is circular or malformed.
                pass
        return json.dumps(fields)


def get_logger(name: str = "production-api") -> logging.Logger:
    """Create a structured JSON logger."""
    logger = logging.getLogger(name)
    logger.setLevel(get_settings().log_level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger


class RequestTimer:
    """Measure elapsed milliseconds, including while a request is in progress."""

    def __enter__(self):
        self.started = time.perf_counter()
        self.finished = None
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.finished = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        end = self.finished if self.finished is not None else time.perf_counter()
        return (end - self.started) * 1000


class MetricsCollector:
    """Aggregate request metrics across threads in this process."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._requests_total = 0
        self._errors_total = 0
        self._avg_latency_ms = 0.0
        self._tokens_input = 0
        self._tokens_output = 0
        self._cache_hits = 0

    def record_request(
        self,
        latency_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        error: bool = False,
        cache_hit: bool = False,
    ) -> None:
        """Record one completed request, including failures and cache hits."""
        if type(latency_ms) not in (int, float) or not math.isfinite(latency_ms) or latency_ms < 0:
            raise ValueError("Latency must be finite and non-negative")
        if any(type(count) is not int or count < 0 for count in (input_tokens, output_tokens)):
            raise ValueError("Token counts must be non-negative integers")
        if not isinstance(error, bool) or not isinstance(cache_hit, bool):
            raise TypeError("error and cache_hit must be booleans")

        with self._lock:
            self._requests_total += 1
            self._errors_total += error
            self._avg_latency_ms += (latency_ms - self._avg_latency_ms) / self._requests_total
            self._tokens_input += input_tokens
            self._tokens_output += output_tokens
            self._cache_hits += cache_hit

    def get_metrics(self) -> dict[str, object]:
        """Return a snapshot with error rate as a fraction and hit rate as a percentage."""
        with self._lock:
            total = self._requests_total
            hit_rate = self._cache_hits / total if total else 0.0
            return MetricResponse(
                total_requests=total,
                total_errors=self._errors_total,
                error_rate=self._errors_total / total if total else 0.0,
                avg_latency_ms=self._avg_latency_ms,
                cache_hit_rate=f"{hit_rate:.1%}",
                total_input_tokens=self._tokens_input,
                total_output_tokens=self._tokens_output,
            ).model_dump()

    @property
    def summary(self) -> dict[str, object]:
        return self.get_metrics()
