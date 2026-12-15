"""Async OpenAI-compatible batch embedding client for ingestion and query retrieval."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Self
from urllib.parse import urlsplit

from openai import (
    APIConnectionError,
    APIStatusError,
    AsyncOpenAI,
    BadRequestError,
    RateLimitError,
)

from app.config import Settings, get_settings

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_VALID_INPUT_TYPES = frozenset({"passage", "query"})


class BatchEmbedder:
    """Embed passage or query text batches with dimension validation and retry support."""

    def __init__(self, settings: Settings | None = None) -> None:
        cfg = settings or get_settings()
        host = urlsplit(cfg.embedding_base_url).hostname
        api_key = cfg.embedding_api_key.get_secret_value().strip()
        if not api_key:
            if host not in _LOCAL_HOSTS:
                raise ValueError("Set EMBEDDING_API_KEY for a remote embedding endpoint.")
            api_key = "lm-studio"

        self.model = cfg.embedding_model
        self.dimensions = cfg.embedding_dimensions
        self.max_retries = cfg.max_retries
        self._use_nvidia_extras = host == "integrate.api.nvidia.com"
        self._client = AsyncOpenAI(
            base_url=cfg.embedding_base_url,
            api_key=api_key,
            max_retries=0,
            timeout=60.0,
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.close()

    async def _embed_batch(self, batch: list[str], *, input_type: str) -> list[list[float]]:
        kwargs: dict[str, object] = {
            "model": self.model,
            "input": batch,
            "dimensions": self.dimensions,
        }
        if self._use_nvidia_extras:
            kwargs["extra_body"] = {"input_type": input_type, "truncate": "END"}

        attempt = 0
        while True:
            try:
                response = await self._client.embeddings.create(**kwargs)
                break
            except BadRequestError as exc:
                msg = str(exc).lower()
                if "extra_body" in kwargs and any(
                    k in msg for k in ("input_type", "truncate", "extra", "unexpected", "unknown")
                ):
                    kwargs.pop("extra_body")
                    self._use_nvidia_extras = False
                    continue
                if "dimensions" in kwargs and "dimensions" in msg:
                    kwargs.pop("dimensions")
                    continue
                raise
            except (RateLimitError, APIConnectionError, APIStatusError) as exc:
                if isinstance(exc, APIStatusError) and exc.status_code < 500 and exc.status_code != 429:
                    raise
                attempt += 1
                if attempt > self.max_retries:
                    raise
                await asyncio.sleep(min(2.0**attempt, 10.0))

        ordered = sorted(response.data, key=lambda item: item.index)
        vectors = [list(item.embedding) for item in ordered]
        if len(vectors) != len(batch):
            raise ValueError(f"Expected {len(batch)} embeddings, got {len(vectors)}")
        for idx, vec in enumerate(vectors):
            if len(vec) != self.dimensions:
                raise ValueError(
                    f"Embedding dimension mismatch at batch index {idx}: "
                    f"expected {self.dimensions}, got {len(vec)}"
                )
        return vectors

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        input_type: str = "passage",
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Embed texts in batches and return vectors matching configured dimensions."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if input_type not in _VALID_INPUT_TYPES:
            raise ValueError(f"input_type must be one of {sorted(_VALID_INPUT_TYPES)}")
        items = list(texts)
        if not items:
            return []
        if any(not text.strip() for text in items):
            raise ValueError("Embedding inputs must contain non-whitespace text")

        results: list[list[float]] = []
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            results.extend(await self._embed_batch(batch, input_type=input_type))
        return results
