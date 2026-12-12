"""Incremental content-hashed ingestion pipeline for books and Pentagram artifacts."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_manager.config import get_thermal_profile
from rag_manager.connectors.books import RenderImageMode, compute_file_sha256, extract_book
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient


@dataclass(slots=True)
class IngestResult:
    """Structured result emitted after ingesting or skipping a book."""

    status: str
    artifact_id: str | None
    xref_id: str
    title: str
    author: str
    file_path: str
    content_hash: str
    text_chunks: int
    image_chunks: int
    total_chunks: int
    embedding_model: str
    thermal_profile: str = "cool"
    elapsed_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize ingestion result into a JSON-safe dictionary."""
        return {
            "status": self.status,
            "artifact_id": self.artifact_id,
            "xref_id": self.xref_id,
            "title": self.title,
            "author": self.author,
            "file_path": self.file_path,
            "content_hash": self.content_hash,
            "text_chunks": self.text_chunks,
            "image_chunks": self.image_chunks,
            "total_chunks": self.total_chunks,
            "embedding_model": self.embedding_model,
            "thermal_profile": self.thermal_profile,
            "elapsed_seconds": (
                round(self.elapsed_seconds, 2) if self.elapsed_seconds is not None else None
            ),
        }


class IngestCancelledError(RuntimeError):
    """Raised when an active ingestion job is cancelled by the user."""


def _wait_if_paused_or_cancelled(
    pause_event: threading.Event | None,
    cancel_event: threading.Event | None,
) -> None:
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise IngestCancelledError("Ingestion cancelled by user")
        if pause_event is None or not pause_event.is_set():
            return
        time.sleep(0.15)


def ingest_book_file(
    path: Path,
    *,
    store: IndexStore,
    embedder: OllamaMultimodalClient,
    cache_dir: Path,
    render_images: RenderImageMode = "auto",
    max_image_pages: int | None = None,
    max_pages: int | None = None,
    profile: str | None = None,
    batch_size: int | None = None,
    delay_ms: int | None = None,
    image_delay_ms: int | None = None,
    force: bool = False,
    backfill_images: bool = False,
    ocr_scanned: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
    pause_event: threading.Event | None = None,
    cancel_event: threading.Event | None = None,
) -> IngestResult:
    """Ingest a PDF or EPUB book into SQLite WAL if new or changed."""
    t0 = time.perf_counter()
    prof = get_thermal_profile(profile) if profile is not None else None
    resolved_profile = prof.name if prof is not None else "custom"
    resolved_batch = batch_size if batch_size is not None else (prof.batch_size if prof else 4)
    resolved_delay = delay_ms if delay_ms is not None else (prof.delay_ms if prof else None)
    resolved_img_delay = (
        image_delay_ms if image_delay_ms is not None else (prof.image_delay_ms if prof else None)
    )

    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Book file not found: {resolved}")

    content_hash = compute_file_sha256(resolved)
    source_uri = resolved.as_uri()
    if not force and not backfill_images:
        existing_hash = store.get_artifact_hash(source_uri)
        if existing_hash == content_hash:
            stats = store.stats()
            matched = next(
                (b for b in stats["books"] if b["file_path"] == str(resolved)),
                None,
            )
            return IngestResult(
                status="skipped_unchanged",
                artifact_id=None,
                xref_id=str(matched["xref_id"]) if matched else "",
                title=str(matched["title"]) if matched else resolved.stem,
                author=str(matched["author"]) if matched else "Unknown",
                file_path=str(resolved),
                content_hash=content_hash,
                text_chunks=0,
                image_chunks=0,
                total_chunks=int(matched["chunk_count"]) if matched else 0,
                embedding_model=embedder.model,
                thermal_profile=resolved_profile,
                elapsed_seconds=time.perf_counter() - t0,
            )

    payload = extract_book(
        resolved,
        cache_dir=cache_dir,
        content_hash=content_hash,
        render_images=render_images,
        max_image_pages=max_image_pages,
        max_pages=max_pages,
        ocr_scanned=ocr_scanned,
    )
    st = resolved.stat()
    payload.metadata["file_size"] = st.st_size
    payload.metadata["file_mtime_ns"] = st.st_mtime_ns

    total = len(payload.chunks)
    vec_by_idx: dict[int, list[float]] = {}
    if backfill_images and not force:
        cached_vecs = store.get_cached_chunk_vectors(
            source_uri,
            content_hash=content_hash,
            embedding_model=embedder.model,
        )
        for i, chunk in enumerate(payload.chunks):
            key = (chunk.modality, chunk.page_number, chunk.text_content)
            if key in cached_vecs:
                vec_by_idx[i] = cached_vecs[key]
        if len(vec_by_idx) == total and len(cached_vecs) == total:
            return IngestResult(
                status="skipped_unchanged",
                artifact_id=None,
                xref_id=payload.xref_id,
                title=payload.title,
                author=payload.author,
                file_path=str(resolved),
                content_hash=content_hash,
                text_chunks=0,
                image_chunks=0,
                total_chunks=total,
                embedding_model=embedder.model,
                thermal_profile=resolved_profile,
                elapsed_seconds=time.perf_counter() - t0,
            )

    embeddings: list[list[float]] = []
    text_indices = [
        i
        for i, c in enumerate(payload.chunks)
        if i not in vec_by_idx and not (c.modality == "page_image" and c.image_path)
    ]
    image_indices = [
        i
        for i, c in enumerate(payload.chunks)
        if i not in vec_by_idx and c.modality == "page_image" and c.image_path
    ]
    reused_count = len(vec_by_idx)

    # Embed text chunks sequentially in bounded small batches with gentle cooldown.
    step = max(resolved_batch, 1)
    pause_ms = embedder.delay_ms if resolved_delay is None else max(0, resolved_delay)
    for pos in range(0, len(text_indices), step):
        _wait_if_paused_or_cancelled(pause_event, cancel_event)
        if pos > 0 and pause_ms > 0:
            time.sleep(pause_ms / 1000.0)
            _wait_if_paused_or_cancelled(pause_event, cancel_event)
        group = text_indices[pos : pos + step]
        if progress_cb is not None:
            progress_cb(min(reused_count + pos + len(group), total), total, "text")
        vecs = embedder.embed_texts(
            [payload.chunks[idx].text_content for idx in group],
            batch_size=step,
            delay_ms=0,
        )
        for idx, vec in zip(group, vecs, strict=True):
            vec_by_idx[idx] = vec

    base_done = reused_count + len(text_indices)
    for offset, idx in enumerate(image_indices, start=1):
        _wait_if_paused_or_cancelled(pause_event, cancel_event)
        chunk = payload.chunks[idx]
        if progress_cb is not None:
            progress_cb(min(base_done + offset, total), total, "page_image")
        assert chunk.image_path is not None
        vec_by_idx[idx] = embedder.embed_image(
            chunk.image_path.read_bytes(),
            caption_text=chunk.embed_prompt or chunk.text_content,
            delay_ms=resolved_img_delay,
        )

    embeddings = [vec_by_idx[i] for i in range(total)]

    artifact_id = store.upsert_artifact(
        payload,
        embeddings=embeddings,
        embedding_model=embedder.model,
    )
    text_count = sum(1 for c in payload.chunks if c.modality == "text")
    image_count = sum(1 for c in payload.chunks if c.modality == "page_image")
    return IngestResult(
        status="indexed",
        artifact_id=artifact_id,
        xref_id=payload.xref_id,
        title=payload.title,
        author=payload.author,
        file_path=str(resolved),
        content_hash=content_hash,
        text_chunks=text_count,
        image_chunks=image_count,
        total_chunks=total,
        embedding_model=embedder.model,
        thermal_profile=resolved_profile,
        elapsed_seconds=time.perf_counter() - t0,
    )
