"""Stage 2 lightweight Cross-Encoder & Contextual Reranker (zero heavy ML deps)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

import httpx

from rag_manager.config import RagConfig
from rag_manager.db import SearchHit

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Reranker(Protocol):
    """Protocol implemented by HTTP cross-encoders and offline contextual rerankers."""

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int,
    ) -> list[SearchHit]: ...


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class LexicalContextualReranker:
    """Zero-dependency offline contextual reranker boosting phrase, term, and title matches."""

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int,
    ) -> list[SearchHit]:
        if not hits:
            return []
        q_clean = query.strip().lower()
        q_tokens = _tokenize(q_clean)
        if not q_tokens:
            return list(hits[:top_k])

        scored: list[tuple[float, int, SearchHit]] = []
        for idx, hit in enumerate(hits):
            body_low = hit.text_content.lower()
            meta_low = f"{hit.title} {hit.chapter or ''}".lower()
            body_tokens = _tokenize(body_low)
            meta_tokens = _tokenize(meta_low)

            coverage = len(q_tokens & body_tokens) / len(q_tokens)
            meta_coverage = len(q_tokens & meta_tokens) / len(q_tokens)
            phrase_bonus = 0.25 if len(q_clean) >= 4 and q_clean in body_low else 0.0
            new_score = hit.rrf_score + (0.35 * coverage) + (0.15 * meta_coverage) + phrase_bonus
            scored.append((new_score, idx, replace(hit, rrf_score=round(new_score, 6))))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:top_k]]


class HttpCrossEncoderReranker:
    """Calls an OpenAI/Cohere/Jina/TEI-compatible /rerank HTTP endpoint with safe fallback."""

    def __init__(
        self,
        *,
        url: str,
        model: str,
        api_key: str = "",
        timeout: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._client = client

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int,
    ) -> list[SearchHit]:
        if not hits:
            return []
        if not self.url:
            return list(hits[:top_k])

        documents = [f"{h.title} ({h.chapter or 'Section'}): {h.text_content}" for h in hits]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": min(top_k, len(hits)),
        }

        own_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            resp = client.post(self.url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            if not isinstance(results, list) or not results:
                return list(hits[:top_k])

            ranked: list[tuple[float, SearchHit]] = []
            seen: set[int] = set()
            for item in results:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                score = item.get("relevance_score", item.get("score"))
                if (
                    isinstance(idx, int)
                    and 0 <= idx < len(hits)
                    and idx not in seen
                    and isinstance(score, (int, float))
                ):
                    seen.add(idx)
                    ranked.append(
                        (float(score), replace(hits[idx], rrf_score=round(float(score), 6)))
                    )
            if not ranked:
                return list(hits[:top_k])
            ranked.sort(key=lambda pair: pair[0], reverse=True)
            return [pair[1] for pair in ranked[:top_k]]
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            return list(hits[:top_k])
        finally:
            if own_client:
                client.close()


def create_reranker(config: RagConfig) -> Reranker | None:
    """Instantiate the configured Stage 2 reranker, returning None if misconfigured."""
    if config.reranker_mode == "http":
        if not config.reranker_url:
            return LexicalContextualReranker()
        return HttpCrossEncoderReranker(
            url=config.reranker_url,
            model=config.reranker_model,
            api_key=config.reranker_api_key,
        )
    return LexicalContextualReranker()
