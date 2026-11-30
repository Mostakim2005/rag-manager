"""Agent-ready Typer CLI for RAG Manager (--json on stdout, diagnostics on stderr)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer

from rag_manager.config import RagConfig, load_ecosystem_secrets
from rag_manager.connectors.anki import AnkiUnavailableError
from rag_manager.connectors.books import RenderImageMode
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient, OllamaUnavailableError
from rag_manager.ingest.pipeline import ingest_book_file
from rag_manager.server import DEFAULT_HOST, DEFAULT_PORT, LOOPBACK_HOSTS, run_server
from rag_manager.service import RagService
from rag_manager.transcribe import TranscriptionUnavailableError
from rag_manager.xref import SourceApp

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_INVALID_INPUT = 2
EXIT_DEPENDENCY_OFFLINE = 3

app = typer.Typer(
    name="rag-manager",
    help="Central multimodal RAG CLI & loopback server for the 5-App Learning Pentagram.",
    no_args_is_help=True,
)


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _build_service(db_path: Path | None) -> RagService:
    cfg = RagConfig.from_environment()
    resolved_db = db_path or cfg.db_path
    return RagService(
        cfg,
        store=IndexStore(resolved_db),
        embedder=OllamaMultimodalClient(
            base_url=cfg.ollama_url,
            model=cfg.primary_embedding_model,
            fallback_model=cfg.fallback_embedding_model,
            num_thread=cfg.embed_num_thread,
            delay_ms=cfg.embed_delay_ms,
            image_delay_ms=cfg.embed_image_delay_ms,
        ),
    )


def _try_forward_ingest_to_running_server(
    *,
    book_path: Path,
    render_images: RenderImageMode,
    max_image_pages: int,
    max_pages: int | None,
    profile: str | None,
    force: bool,
) -> dict[str, Any] | None:
    """Forward writes to :27130 when online so SQLite keeps one writer (Trap 2)."""
    token = load_ecosystem_secrets().get("ragManager", "")
    if not token:
        return None
    base_url = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
    try:
        health_resp = httpx.get(f"{base_url}/health", timeout=1.0)
        if health_resp.status_code != 200:
            return None
        payload: dict[str, Any] = {
            "file_path": str(book_path.resolve()),
            "render_images": render_images,
            "max_image_pages": max_image_pages,
            "force": force,
        }
        if max_pages is not None:
            payload["max_pages"] = max_pages
        if profile is not None:
            payload["profile"] = profile
        resp = httpx.post(
            f"{base_url}/v1/ingest/book",
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
            timeout=600.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict):
                return data
    except httpx.HTTPError:
        return None
    return None


@app.command()
def serve(
    host: Annotated[
        str, typer.Option("--host", help="Loopback host (127.0.0.1 only).")
    ] = DEFAULT_HOST,
    port: Annotated[int, typer.Option("--port", help="Loopback port.")] = DEFAULT_PORT,
) -> None:
    """Run the authenticated FastAPI + Streamable /mcp loopback server."""
    if host not in LOOPBACK_HOSTS:
        sys.stderr.write(f"Refusing non-loopback host '{host}' (Trap 1)\n")
        raise typer.Exit(code=EXIT_INVALID_INPUT)
    run_server(host=host, port=port)


@app.command()
def health(
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Check SQLite index status and local Ollama embedding model readiness."""
    svc = _build_service(db_path)
    try:
        payload = svc.health()
        _emit(payload, as_json=json_output)
        raise typer.Exit(code=EXIT_OK if payload["ok"] else EXIT_DEPENDENCY_OFFLINE)
    finally:
        svc.close()


@app.command("ingest-book")
def ingest_book(
    book_path: Annotated[Path, typer.Argument(help="Path to a .pdf or .epub book.")],
    render_images: Annotated[
        RenderImageMode,
        typer.Option("--images", help="PDF page image mode: auto, all, or none."),
    ] = "auto",
    max_image_pages: Annotated[
        int,
        typer.Option("--max-image-pages", help="Max images/pages per book (0 = unlimited)."),
    ] = 0,
    max_pages: Annotated[
        int | None,
        typer.Option("--max-pages", help="Optional cap on PDF pages to process."),
    ] = None,
    profile: Annotated[
        str | None,
        typer.Option("--profile", help="Thermal profile: cool (default) or balanced."),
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

    if db_path is None:
        forwarded = _try_forward_ingest_to_running_server(
            book_path=book_path,
            render_images=render_images,
            max_image_pages=max_image_pages,
            max_pages=max_pages,
            profile=profile,
            force=force,
        )
        if forwarded is not None:
            sys.stderr.write("[ingest] forwarded via running server :27130\n")
            _emit(forwarded, as_json=json_output)
            return

    svc = _build_service(db_path)
    try:
        health_info = svc.embedder.health()
        if not health_info.reachable:
            _emit(
                {"ok": False, "error": f"Ollama offline at {svc.config.ollama_url}"},
                as_json=json_output,
            )
            raise typer.Exit(code=EXIT_DEPENDENCY_OFFLINE)

        def _log_progress(idx: int, total: int, modality: str) -> None:
            if idx == 1 or idx == total or idx % 20 == 0:
                sys.stderr.write(f"[ingest] {idx}/{total} ({modality})\n")
                sys.stderr.flush()

        result = ingest_book_file(
            book_path,
            store=svc.store,
            embedder=svc.embedder,
            cache_dir=svc.config.cache_dir,
            render_images=render_images,
            max_image_pages=None if max_image_pages <= 0 else max_image_pages,
            max_pages=max_pages,
            profile=profile or svc.config.thermal_profile,
            batch_size=None if profile else svc.config.embed_batch_size,
            delay_ms=None if profile else svc.embedder.delay_ms,
            image_delay_ms=None if profile else svc.embedder.image_delay_ms,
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
        svc.close()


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

    svc = _build_service(db_path)
    try:
        payload = svc.search(
            query,
            top_k=top_k,
            title=title,
            modality=modality,
            fts_only=fts_only,
        )
        _emit(payload, as_json=json_output)
    finally:
        svc.close()


@app.command()
def stats(
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Show indexed artifact and chunk statistics from SQLite."""
    svc = _build_service(db_path)
    try:
        _emit(svc.stats(), as_json=json_output)
    finally:
        svc.close()


@app.command()
def profiles(
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
) -> None:
    """List available thermal pacing profiles (cool default and balanced)."""
    svc = _build_service(None)
    try:
        _emit(svc.profiles(), as_json=json_output)
    finally:
        svc.close()


@app.command("resolve-xref")
def resolve_xref(
    xref_id: Annotated[str, typer.Argument(help="Canonical xref_id to inspect.")],
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Resolve indexed artifacts and cross-reference edges for an xref_id."""
    svc = _build_service(db_path)
    try:
        _emit(svc.resolve_xref(xref_id), as_json=json_output)
    finally:
        svc.close()


@app.command("export-note")
def export_note(
    book_xref_id: Annotated[str, typer.Argument(help="Book xref_id to link from Obsidian.")],
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Allow overwriting.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Create a new xref_id-linked reading hub note in Obsidian Nihon vault."""
    svc = _build_service(db_path)
    try:
        res = svc.export_obsidian_reading_note(book_xref_id, overwrite=overwrite)
        _emit(res, as_json=json_output)
    except (ValueError, FileExistsError) as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    except Exception as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_RUNTIME_ERROR) from exc
    finally:
        svc.close()


@app.command("ingest-event")
def ingest_event(
    file_path: Annotated[Path, typer.Argument(help="Artifact file path to index or remove.")],
    source_app: Annotated[
        SourceApp,
        typer.Option("--source-app", help="Canonical owner app slug."),
    ] = "obsidian",
    event_type: Annotated[
        str,
        typer.Option("--event-type", help="created, updated, or deleted."),
    ] = "updated",
    xref_id: Annotated[
        str | None, typer.Option("--xref-id", help="Optional xref_id override.")
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Re-index unchanged artifact.")] = False,
    fts_only: Annotated[bool, typer.Option("--fts-only", help="Skip Ollama embeddings.")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Preview without writing SQLite.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Ingest a Pentagram artifact (.md, .canvas, .mmd, .drawio, .gaussboard, .srt/.vtt)."""
    svc = _build_service(db_path)
    try:
        res = svc.ingest_event(
            source_app=source_app,
            file_path=file_path,
            xref_id=xref_id,
            event_type=event_type,
            force=force,
            fts_only=fts_only,
            dry_run=dry_run,
        )
        _emit(res, as_json=json_output)
    except (FileNotFoundError, ValueError) as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    except (OllamaUnavailableError, TranscriptionUnavailableError) as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_DEPENDENCY_OFFLINE) from exc
    except Exception as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_RUNTIME_ERROR) from exc
    finally:
        svc.close()


@app.command("sync-vault")
def sync_vault(
    vault: Annotated[
        Path | None, typer.Option("--vault", help="Override Obsidian vault path.")
    ] = None,
    limit: Annotated[int | None, typer.Option("--limit", help="Max vault files to scan.")] = None,
    force: Annotated[bool, typer.Option("--force", help="Re-index unchanged vault files.")] = False,
    fts_only: Annotated[bool, typer.Option("--fts-only", help="Skip Ollama embeddings.")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Preview scan without writing.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Incrementally index supported files across the Obsidian Nihon vault (read-only)."""
    svc = _build_service(db_path)
    try:
        res = svc.sync_vault(
            vault_path=vault,
            limit=limit,
            force=force,
            fts_only=fts_only,
            dry_run=dry_run,
        )
        _emit(res, as_json=json_output)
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
        svc.close()


@app.command()
def transcribe(
    media_path: Annotated[Path, typer.Argument(help="Audio or video file to transcribe.")],
    source_app: Annotated[
        SourceApp,
        typer.Option("--source-app", help="Canonical owner app slug."),
    ] = "gaussboard",
    language: Annotated[
        str | None, typer.Option("--language", help="Optional ISO-639-1 code.")
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Re-index unchanged media.")] = False,
    fts_only: Annotated[bool, typer.Option("--fts-only", help="Skip Ollama embeddings.")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Preview without calling Groq.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Transcribe lecture audio/video via Groq Whisper v3 and index timestamped chunks."""
    svc = _build_service(db_path)
    try:
        res = svc.ingest_media(
            media_path,
            source_app=source_app,
            language=language,
            force=force,
            fts_only=fts_only,
            dry_run=dry_run,
        )
        _emit(res, as_json=json_output)
    except (FileNotFoundError, ValueError) as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    except (OllamaUnavailableError, TranscriptionUnavailableError) as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_DEPENDENCY_OFFLINE) from exc
    except Exception as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_RUNTIME_ERROR) from exc
    finally:
        svc.close()


@app.command("ingest-anki")
def ingest_anki(
    query: Annotated[str, typer.Option("--query", help="Anki browser query.")] = "deck:*",
    limit: Annotated[int | None, typer.Option("--limit", help="Max notes to index.")] = None,
    force: Annotated[bool, typer.Option("--force", help="Re-index unchanged notes.")] = False,
    fts_only: Annotated[bool, typer.Option("--fts-only", help="Skip Ollama embeddings.")] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Preview without writing SQLite.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Pull and index Anki Desktop notes via AnkiConnect (:8765)."""
    svc = _build_service(db_path)
    try:
        res = svc.ingest_anki(
            query=query,
            limit=limit,
            force=force,
            fts_only=fts_only,
            dry_run=dry_run,
        )
        _emit(res, as_json=json_output)
    except AnkiUnavailableError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_DEPENDENCY_OFFLINE) from exc
    except Exception as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_RUNTIME_ERROR) from exc
    finally:
        svc.close()


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
