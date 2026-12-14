import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.models import MetricResponse
from app.monitoring import JSONFormatter, MetricsCollector, get_logger


def test_request_metrics():
    collector = MetricsCollector()
    empty = MetricResponse(**collector.get_metrics())
    assert empty.total_requests == empty.error_rate == empty.avg_latency_ms == 0
    assert empty.cache_hit_rate == "0.0%"

    collector.record_request(10, cache_hit=True)
    collector.record_request(30, input_tokens=12, output_tokens=3, error=True)
    result = MetricResponse(**collector.get_metrics())
    assert result.total_requests == 2
    assert result.total_errors == 1
    assert result.error_rate == 0.5
    assert result.avg_latency_ms == 20
    assert result.cache_hit_rate == "50.0%"
    assert result.total_input_tokens == 12
    assert result.total_output_tokens == 3


@pytest.mark.parametrize("values", [
    {"latency_ms": float("nan")}, {"latency_ms": -1}, {"input_tokens": -1},
    {"output_tokens": 0.5},
])
def test_invalid_request_does_not_change_metrics(values):
    collector = MetricsCollector()
    with pytest.raises(ValueError):
        collector.record_request(**({"latency_ms": 10} | values))
    assert collector.get_metrics()["total_requests"] == 0


def test_invalid_boolean_metric_type_raises_type_error():
    collector = MetricsCollector()

    with pytest.raises(TypeError):
        collector.record_request(latency_ms=10, cache_hit=2)

    assert collector.get_metrics()["total_requests"] == 0


def test_concurrent_requests():
    collector = MetricsCollector()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(collector.record_request, range(100)))
    metrics = collector.get_metrics()
    assert metrics["total_requests"] == 100
    assert metrics["avg_latency_ms"] == pytest.approx(49.5)


def test_log_fields(monkeypatch, capsys):
    settings = Settings(log_level="debug", _env_file=None)
    monkeypatch.setattr("app.monitoring.get_settings", lambda: settings)
    logger = get_logger("test.monitoring")
    try:
        now = datetime.now(UTC)
        logger.debug("hello", extra={"extra_data": {"message": "override", "when": now}})
        fields = json.loads(capsys.readouterr().err)
        assert fields["level"] == "DEBUG"
        assert fields["message"] == "hello"
        assert fields["when"] == str(now)
    finally:
        logger.handlers.clear()


def test_circular_metadata():
    record = logging.makeLogRecord({"msg": "hello"})
    record.extra_data = {}
    record.extra_data["cycle"] = record.extra_data
    assert json.loads(JSONFormatter().format(record))["message"] == "hello"


def test_invalid_log_level():
    with pytest.raises(ValidationError):
        Settings(log_level="unknown", _env_file=None)
