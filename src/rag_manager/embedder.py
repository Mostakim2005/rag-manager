"""Bounded sequential Ollama client for multimodal text and image embeddings."""

from __future__ import annotations

import base64
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from rag_manager.auto_wake import ensure_ollama_running, is_auto_wake_enabled


class OllamaUnavailableError(RuntimeError):
    """Raised when Ollama is unreachable or the configured model is missing."""


@dataclass(slots=True)
class OllamaHealth:
    """Status snapshot for local Ollama service and embedding models."""

    reachable: bool
    url: str
    installed_models: list[str]
    primary_model: str
    primary_ready: bool
    fallback_model: str
    fallback_ready: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize health report into a JSON-safe dictionary."""
        return {
            "reachable": self.reachable,
            "url": self.url,
            "installed_models": self.installed_models,
            "primary_model": self.primary_model,
            "primary_ready": self.primary_ready,
            "fallback_model": self.fallback_model,
            "fallback_ready": self.fallback_ready,
            "error": self.error,
        }


class OllamaMultimodalClient:
    """Sequential / bounded client for Ollama /api/embed to prevent RAM thrashing."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "embeddinggemma-2:440m",
        fallback_model: str = "",
        num_thread: int = 6,
        delay_ms: int = 25,
        image_delay_ms: int = 0,
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
        wake_callback: Callable[[], bool] | None = None,
        auto_wake: bool | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.fallback_model = fallback_model
        self.num_thread = max(1, num_thread)
        self.delay_ms = max(0, delay_ms)
        self.image_delay_ms = max(0, image_delay_ms)
        self._lock = threading.Lock()
        self._owns_client = client is None
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout_seconds)
        if wake_callback is not None:
            self._wake_callback: Callable[[], bool] | None = wake_callback
        elif client is None and (auto_wake if auto_wake is not None else is_auto_wake_enabled()):
            self._wake_callback = lambda: ensure_ollama_running(self.base_url)
        else:
            self._wake_callback = None
        self._last_wake_attempt = 0.0
        self._wake_cooldown_seconds = 30.0

    def close(self) -> None:
        """Close the underlying HTTPX client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OllamaMultimodalClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def health(self) -> OllamaHealth:
        """Check whether Ollama is listening and whether embedding models are available."""
        try:
            resp = self._client.get("/api/tags", timeout=httpx.Timeout(2.0, connect=0.3))
            resp.raise_for_status()
            payload = resp.json()
            models = [
                str(m.get("name", ""))
                for m in payload.get("models", [])
                if isinstance(m, dict) and m.get("name")
            ]
            return OllamaHealth(
                reachable=True,
                url=self.base_url,
                installed_models=models,
                primary_model=self.model,
                primary_ready=self.model in models,
                fallback_model=self.fallback_model,
                fallback_ready=bool(self.fallback_model and self.fallback_model in models),
            )
        except httpx.HTTPError as exc:
            return OllamaHealth(
                reachable=False,
                url=self.base_url,
                installed_models=[],
                primary_model=self.model,
                primary_ready=False,
                fallback_model=self.fallback_model,
                fallback_ready=False,
                error=str(exc),
            )

    def _post_embed_many(self, payload: dict[str, Any]) -> list[list[float]]:
        req_payload = {
            **payload,
            "options": {"num_thread": self.num_thread},
        }
        with self._lock:
            try:
                resp = self._client.post("/api/embed", json=req_payload)
                resp.raise_for_status()
            except (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.ReadError,
                httpx.WriteError,
                httpx.RemoteProtocolError,
            ) as exc:
                # Retry once immediately on stale keep-alive socket resets (WinError 10054).
                if isinstance(exc, (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError)):
                    try:
                        resp = self._client.post("/api/embed", json=req_payload)
                        resp.raise_for_status()
                    except (httpx.ConnectError, httpx.ConnectTimeout) as conn_exc:
                        exc = conn_exc
                    except httpx.HTTPError as retry_exc:
                        raise OllamaUnavailableError(
                            f"Ollama embed request failed: {retry_exc}"
                        ) from retry_exc
                    else:
                        data = resp.json()
                        embeddings = data.get("embeddings")
                        if not isinstance(embeddings, list) or not embeddings:
                            raise OllamaUnavailableError(
                                f"Ollama returned no embeddings for model {self.model}"
                            ) from None
                        return [
                            [float(x) for x in item]
                            for item in embeddings
                            if isinstance(item, list)
                        ]

                now = time.monotonic()
                cooldown_elapsed = (
                    self._last_wake_attempt == 0.0
                    or now - self._last_wake_attempt >= self._wake_cooldown_seconds
                )
                can_wake = self._wake_callback is not None and cooldown_elapsed
                if not can_wake or self._wake_callback is None:
                    raise OllamaUnavailableError(f"Ollama embed request failed: {exc}") from exc
                self._last_wake_attempt = now
                if not self._wake_callback():
                    raise OllamaUnavailableError(f"Ollama embed request failed: {exc}") from exc
                try:
                    resp = self._client.post("/api/embed", json=req_payload)
                    resp.raise_for_status()
                except httpx.HTTPError as retry_exc:
                    raise OllamaUnavailableError(
                        f"Ollama embed request failed after auto-wake: {retry_exc}"
                    ) from retry_exc
            except httpx.HTTPError as exc:
                raise OllamaUnavailableError(f"Ollama embed request failed: {exc}") from exc

        data = resp.json()
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or not embeddings:
            raise OllamaUnavailableError(f"Ollama returned no embeddings for model {self.model}")
        result: list[list[float]] = []
        for item in embeddings:
            if not isinstance(item, list):
                raise OllamaUnavailableError("Malformed embedding vector from Ollama")
            result.append([float(x) for x in item])
        return result

    def _post_embed(self, payload: dict[str, Any]) -> list[float]:
        return self._post_embed_many(payload)[0]

    def embed_text(self, text: str, *, is_query: bool = False) -> list[float]:
        """Embed a text chunk or query string."""
        cleaned = " ".join(text.split()) or "empty"
        prompt = f"query: {cleaned}" if is_query else cleaned
        return self._post_embed({"model": self.model, "input": prompt})

    def embed_texts(
        self,
        texts: list[str],
        *,
        batch_size: int = 4,
        delay_ms: int | None = None,
    ) -> list[list[float]]:
        """Embed text chunks sequentially in bounded small batches with gentle CPU cooldown."""
        if not texts:
            return []
        pause_ms = self.delay_ms if delay_ms is None else max(0, delay_ms)
        vectors: list[list[float]] = []
        step = max(batch_size, 1)
        for start in range(0, len(texts), step):
            if start > 0 and pause_ms > 0:
                time.sleep(pause_ms / 1000.0)
            batch = [" ".join(t.split()) or "empty" for t in texts[start : start + step]]
            vecs = self._post_embed_many({"model": self.model, "input": batch})
            if len(vecs) != len(batch):
                raise OllamaUnavailableError(
                    f"Ollama returned {len(vecs)} embeddings for batch of {len(batch)}"
                )
            vectors.extend(vecs)
        return vectors

    def embed_image(
        self,
        image_bytes: bytes,
        caption_text: str = "",
        *,
        delay_ms: int | None = None,
    ) -> list[float]:
        """Embed a PNG/JPEG image (optionally paired with short caption text) via CLIP projector."""
        pause_ms = self.image_delay_ms if delay_ms is None else max(0, delay_ms)
        if pause_ms > 0:
            time.sleep(pause_ms / 1000.0)
        b64 = base64.b64encode(image_bytes).decode("ascii")
        structured_input: dict[str, str] = {"image": b64}
        cleaned_caption = " ".join(caption_text.split())
        if cleaned_caption:
            structured_input["text"] = cleaned_caption
        return self._post_embed({"model": self.model, "input": structured_input})
