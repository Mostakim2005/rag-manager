"""Incremental content-hashed ingestion pipeline for books and Pentagram artifacts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
        }


def ingest_book_file(
    path: Path,
    *,
    store: IndexStore,
    embedder: OllamaMultimodalClient,
    cache_dir: Path,
    render_images: RenderImageMode = "auto",
    max_image_pages: int | None = 20,
    max_pages: int | None = None,
    force: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> IngestResult:
    """Ingest a PDF or EPUB book into SQLite WAL if new or changed."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Book file not found: {resolved}")

    content_hash = compute_file_sha256(resolved)
    source_uri = resolved.as_uri()
    if not force:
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
            )

    payload = extract_book(
        resolved,
        cache_dir=cache_dir,
        content_hash=content_hash,
        render_images=render_images,
        max_image_pages=max_image_pages,
        max_pages=max_pages,
    )

    embeddings: list[list[float]] = []
    total = len(payload.chunks)
    for idx, chunk in enumerate(payload.chunks, start=1):
        if progress_cb is not None:
            progress_cb(idx, total, chunk.modality)
        if chunk.modality == "page_image" and chunk.image_path is not None:
            vec = embedder.embed_image(
                chunk.image_path.read_bytes(),
                caption_text=chunk.embed_prompt or chunk.text_content,
            )
        else:
            vec = embedder.embed_text(chunk.text_content, is_query=False)
        embeddings.append(vec)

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
    )
