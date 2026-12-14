from unittest.mock import patch

import pytest

from app.cache import ResponseCache


def test_case_sensitive_query_and_stats():
    cache = ResponseCache()
    cache.set(" MAX_SIZE ", "constant")
    assert cache.get("MAX_SIZE") == "constant"
    assert cache.get("max_size") is None
    assert cache.stats == {
        "hits": 1, "misses": 1, "hit_rate": "50.0%", "cached_entries": 1
    }


def test_retrieval_scope_and_citations():
    cache = ResponseCache[tuple[str, str]]()
    answer = ("Friday", "syllabus.pdf")
    cache.set("Deadline?", answer, collection="IT", revision="1", context="lab")
    assert cache.get("Deadline?", collection="IT", revision="1", context="lab") == answer
    assert cache.get("Deadline?", collection="CS", revision="1", context="lab") is None
    assert cache.get("Deadline?", collection="IT", revision="2", context="lab") is None
    assert cache.get("Deadline?", collection="IT", revision="1", context="exam") is None


def test_expiry_and_replacement():
    with patch("app.cache.time.monotonic", return_value=0) as clock:
        cache = ResponseCache(ttl_seconds=10)
        cache.set("a", "old")
        cache.set("b", "other")
        clock.return_value = 5
        cache.set("a", "new")
        clock.return_value = 10
        assert cache.stats["cached_entries"] == 1
        assert cache.get("a") == "new"
        clock.return_value = 15
        assert cache.get("a") is None


def test_capacity_evicts_oldest_write():
    cache = ResponseCache(max_entries=2)
    for key in ("a", "b", "c"):
        cache.set(key, key)
    assert cache.get("a") is None
    assert cache.stats["cached_entries"] == 2


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_limits(value):
    with pytest.raises(ValueError):
        ResponseCache(ttl_seconds=value)
    with pytest.raises(ValueError):
        ResponseCache(max_entries=value)


def test_cached_citations_are_isolated():
    cache = ResponseCache[dict[str, list[str]]]()
    answer = {"sources": ["a.pdf"]}
    cache.set("question", answer)
    answer["sources"].clear()
    result = cache.get("question")
    assert result == {"sources": ["a.pdf"]}
    result["sources"].append("b.pdf")
    assert cache.get("question") == {"sources": ["a.pdf"]}


def test_none_is_reserved_for_cache_misses():
    with pytest.raises(ValueError):
        ResponseCache().set("question", None)
