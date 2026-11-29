"""Agent-ready Typer CLI for RAG Manager (--json on stdout, diagnostics on stderr)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from rag_manager.config import RagConfig
from rag_manager.connectors.books import RenderImageMode
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient, OllamaUnavailableError
from rag_manager.ingest.pipeline import ingest_book_file

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_INVALID_INPUT = 2
EXIT_DEPENDENCY_OFFLINE = 3

app = typer.Typer(
    name="rag-manager",
    help="Central multimodal RAG CLI for the 5-App Learning Pentagram.",
    no_args_is_help=True,
)


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _build_deps(db_path: Path | None) -> tuple[RagConfig, IndexStore, OllamaMultimodalClient]:
    cfg = RagConfig.from_environment()
    resolved_db = db_path or cfg.db_path
    store = IndexStore(resolved_db)
    embedder = OllamaMultimodalClient(
        base_url=cfg.ollama_url,
        model=cfg.primary_embedding_model,
        fallback_model=cfg.fallback_embedding_model,
    )
    return cfg, store, embedder


@app.command()
def health(
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Check SQLite index status and local Ollama embedding model readiness."""
    cfg, store, embedder = _build_deps(db_path)
    try:
        ollama = embedder.health()
        db_stats = store.stats()
        ok = ollama.reachable and (ollama.primary_ready or ollama.fallback_ready)
        payload = {
            "ok": ok,
            "ollama": ollama.to_dict(),
            "database": db_stats,
            "books_root": str(cfg.books_root) if cfg.books_root else None,
        }
        _emit(payload, as_json=json_output)
        raise typer.Exit(code=EXIT_OK if ok else EXIT_DEPENDENCY_OFFLINE)
    finally:
        embedder.close()


@app.command("ingest-book")
def ingest_book(
    book_path: Annotated[Path, typer.Argument(help="Path to a .pdf or .epub book.")],
    render_images: Annotated[
        RenderImageMode,
        typer.Option("--images", help="PDF page image mode: auto, all, or none."),
    ] = "auto",
    max_image_pages: Annotated[
        int,
        typer.Option("--max-image-pages", help="Max PDF page images in auto mode (0 = unlimited)."),
    ] = 20,
    max_pages: Annotated[
        int | None,
        typer.Option("--max-pages", help="Optional cap on PDF pages to process."),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-index even if SHA-256 matches.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Extract, chunk, embed, and store a book in SQLite WAL + FTS5."""
    if not book_path.is_file():
        _emit({"ok": False, "error": f"File not found: {book_path}"}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT)

    cfg, store, embedder = _build_deps(db_path)
    try:
        health_info = embedder.health()
        if not health_info.reachable:
            _emit(
                {"ok": False, "error": f"Ollama offline at {cfg.ollama_url}"},
                as_json=json_output,
            )
            raise typer.Exit(code=EXIT_DEPENDENCY_OFFLINE)

        def _log_progress(idx: int, total: int, modality: str) -> None:
            if idx == 1 or idx == total or idx % 20 == 0:
                sys.stderr.write(f"[ingest] {idx}/{total} ({modality})\n")
                sys.stderr.flush()

        result = ingest_book_file(
            book_path,
            store=store,
            embedder=embedder,
            cache_dir=cfg.cache_dir,
            render_images=render_images,
            max_image_pages=None if max_image_pages <= 0 else max_image_pages,
            max_pages=max_pages,
            force=force,
            progress_cb=_log_progress,
        )
        _emit({"ok": True, "result": result.to_dict()}, as_json=json_output)
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    except OllamaUnavailableError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_DEPENDENCY_OFFLINE) from exc
    except Exception as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_RUNTIME_ERROR) from exc
    finally:
        embedder.close()


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Natural-language or keyword search query.")],
    top_k: Annotated[int, typer.Option("--top-k", help="Number of results to return.")] = 5,
    title: Annotated[str | None, typer.Option("--title", help="Filter by book title.")] = None,
    modality: Annotated[str | None, typer.Option("--modality", help="text or page_image.")] = None,
    fts_only: Annotated[
        bool,
        typer.Option("--fts-only", help="Skip Ollama query embedding and run FTS5 only."),
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Hybrid search across indexed books using SQLite FTS5 + vector cosine RRF."""
    if not query.strip():
        _emit({"ok": False, "error": "Query cannot be empty"}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT)

    _, store, embedder = _build_deps(db_path)
    try:
        q_vec: list[float] | None = None
        vector_mode = "hybrid_rrf"
        if not fts_only:
            try:
                q_vec = embedder.embed_text(query, is_query=True)
            except OllamaUnavailableError as exc:
                sys.stderr.write(f"[search] Ollama unavailable, falling back to FTS5: {exc}\n")
                vector_mode = "fts5_fallback"
        else:
            vector_mode = "fts5_only"

        hits = store.hybrid_search_rrf(
            query,
            q_vec,
            top_k=top_k,
            title_filter=title,
            modality=modality,
        )
        _emit(
            {
                "ok": True,
                "mode": vector_mode,
                "query": query,
                "count": len(hits),
                "hits": [h.to_dict() for h in hits],
            },
            as_json=json_output,
        )
    finally:
        embedder.close()


@app.command()
def stats(
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Show indexed artifact and chunk statistics from SQLite."""
    _, store, embedder = _build_deps(db_path)
    try:
        _emit({"ok": True, "database": store.stats()}, as_json=json_output)
    finally:
        embedder.close()


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
