"""Bounded, in-memory cache for RAG responses."""

import hashlib
import json
import math
import time
from collections import OrderedDict
from copy import deepcopy
from threading import Lock


class ResponseCache[T]:
    """Cache responses by query and retrieval context, evicting oldest writes first.

    For a single fixed corpus, get(query) and set(query, response) suffice.
    Otherwise supply the same collection, revision and context on both calls.
    Include any relevant filters, user scope and history version in context.
    Responses are copied on write and read to isolate mutable citations.
    """

    def __init__(self, ttl_seconds: int = 300, max_entries: int = 256):
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        if type(max_entries) is not int or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")

        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._cache: OrderedDict[str, tuple[float, T]] = OrderedDict()
        self._lock = Lock()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _make_key(query: str, collection: str, revision: str, context: str) -> str:
        parts = (query.strip(), collection, revision, context)
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def _expire(self, now: float) -> None:
        # A fixed TTL means entries expire in write order.
        while self._cache:
            expires_at, _ = next(iter(self._cache.values()))
            if expires_at > now:
                break
            self._cache.popitem(last=False)

    def get(
        self, query: str, *, collection: str = "", revision: str = "", context: str = ""
    ) -> T | None:
        """Return the cached response or None on a miss."""
        key = self._make_key(query, collection, revision, context)
        with self._lock:
            self._expire(time.monotonic())
            entry = self._cache.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._hits += 1
        return deepcopy(entry[1])

    def set(
        self,
        query: str,
        response: T,
        *,
        collection: str = "",
        revision: str = "",
        context: str = "",
    ) -> None:
        """Store a response and restart its TTL on replacement."""
        if response is None:
            raise ValueError("None is reserved for cache misses")
        snapshot = deepcopy(response)
        key = self._make_key(query, collection, revision, context)
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            self._cache[key] = (now + self._ttl, snapshot)
            self._cache.move_to_end(key)
            if len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)

    @property
    def stats(self) -> dict[str, int | str]:
        """Report lifetime lookups and the current number of live entries."""
        with self._lock:
            self._expire(time.monotonic())
            total = self._hits + self._misses
            hit_rate = self._hits / total if total else 0.0
            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": f"{hit_rate:.1%}",
                "cached_entries": len(self._cache),
            }
