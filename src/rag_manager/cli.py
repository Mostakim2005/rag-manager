"""Agent-ready Typer CLI for RAG Manager (--json on stdout, diagnostics on stderr)."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer

from rag_manager.benchmark import DEFAULT_STUDY_QUERIES, render_benchmark, run_reranker_benchmark
from rag_manager.config import RagConfig, load_ecosystem_secrets
from rag_manager.connectors.anki import AnkiUnavailableError
from rag_manager.connectors.books import RenderImageMode
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient, OllamaUnavailableError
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
graph_app = typer.Typer(name="graph", help="LightRAG-style concept graph operations.")
app.add_typer(graph_app, name="graph")
islamic_app = typer.Typer(
    name="islamic",
    help=(
        "Curated Islamic dataset downloader, importer, offline FTS5/lexicon lookup, and MCP bundle."
    ),
)
app.add_typer(islamic_app, name="islamic")
kiwix_app = typer.Typer(
    name="kiwix",
    help="On-demand Kiwix .zim STEM/reference lookup and downloader (zero vector bloat).",
)
app.add_typer(kiwix_app, name="kiwix")


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _benchmark_progress(done: int, total: int, query: str) -> None:
    """Emit the live ASCII progress bar required for multi-item terminal runs."""
    filled = "#" * done
    remaining = "-" * (total - done)
    sys.stderr.write(f"[{filled}{remaining}] {done}/{total} ({done * 100 // total}%) | {query}\n")


def _build_service(db_path: Path | None, config: RagConfig | None = None) -> RagService:
    cfg = config or RagConfig.from_environment()
    resolved_db = db_path or cfg.db_path
    return RagService(
        cfg,
        store=IndexStore(
            resolved_db,
            vector_backend=cfg.vector_backend,
            vector_ssd_threshold_chunks=cfg.vector_ssd_threshold_chunks,
        ),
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
    backfill_images: bool = False,
    ocr_scanned: bool = False,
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
            "backfill_images": backfill_images,
            "ocr_scanned": ocr_scanned,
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
    backfill_images: Annotated[
        bool,
        typer.Option(
            "--backfill-images",
            help="Reuse cached text vectors and embed only new page_image chunks.",
        ),
    ] = False,
    ocr_scanned: Annotated[
        bool,
        typer.Option(
            "--ocr-scanned",
            help="Opt-in LiteParse (lit.exe) OCR pass for scanned/no-text PDFs.",
        ),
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
            backfill_images=backfill_images,
            ocr_scanned=ocr_scanned,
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

        result = svc.ingest_book(
            book_path,
            render_images=render_images,
            max_image_pages=None if max_image_pages <= 0 else max_image_pages,
            max_pages=max_pages,
            profile=profile,
            force=force,
            backfill_images=backfill_images,
            ocr_scanned=ocr_scanned,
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
    cluster: Annotated[
        str | None,
        typer.Option(
            "--cluster",
            help=(
                "Filter by topic cluster: academic, cognition, general, islamic, "
                "comma-list, or all."
            ),
        ),
    ] = None,
    domain: Annotated[
        str | None,
        typer.Option("--domain", help="Filter by catalog domain (e.g. Physics, Politics)."),
    ] = None,
    fts_only: Annotated[
        bool,
        typer.Option("--fts-only", help="Skip Ollama query embedding and run FTS5 only."),
    ] = False,
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help="hybrid (default), graph, associative, summary (semantic/keyword alias).",
        ),
    ] = "hybrid",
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
            cluster=cluster,
            domain=domain,
            fts_only=fts_only,
            mode=mode,
        )
        _emit(payload, as_json=json_output)
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    finally:
        svc.close()


@app.command("cluster-backfill")
def cluster_backfill(
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Preview updates without writing.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Backfill domain, subfolder, and cluster columns across already-indexed artifacts."""
    svc = _build_service(db_path)
    try:
        payload = svc.backfill_clusters(dry_run=dry_run)
        _emit(payload, as_json=json_output)
    finally:
        svc.close()


@app.command("benchmark-reranker")
def benchmark_reranker(
    query: Annotated[
        list[str] | None,
        typer.Option("--query", help="Study query (repeatable); defaults to 5 subject queries."),
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", help="Results shown per query.")] = 3,
    mode: Annotated[
        str | None, typer.Option("--mode", help="local_lexical or http (env default).")
    ] = None,
    url: Annotated[
        str | None, typer.Option("--url", help="HTTP /rerank endpoint for http mode.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="Cross-encoder model name.")] = None,
    top_n: Annotated[
        int | None, typer.Option("--top-n", help="Reranker candidate pool size.")
    ] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Benchmark Stage 2 reranking against baseline RRF (offline FTS5-only)."""
    base = RagConfig.from_environment()
    resolved_mode = (mode or base.reranker_mode).strip().lower()
    if resolved_mode not in ("local_lexical", "http"):
        message = f"Unknown reranker mode '{resolved_mode}' (expected: local_lexical, http)"
        _emit({"ok": False, "error": message}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT)
    resolved_url = (url if url is not None else base.reranker_url).strip().rstrip("/")
    if resolved_mode == "http" and not resolved_url:
        message = "HTTP mode requires --url or RAG_MANAGER_RERANKER_URL"
        _emit({"ok": False, "error": message}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT)
    if top_k < 1:
        _emit({"ok": False, "error": "--top-k must be >= 1"}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT)

    cfg = replace(
        base,
        reranker_enabled=True,
        reranker_mode=resolved_mode,  # type: ignore[arg-type]
        reranker_url=resolved_url,
        reranker_model=(model or base.reranker_model).strip(),
        reranker_top_n=max(top_k, top_n if top_n is not None else base.reranker_top_n),
    )
    svc = _build_service(db_path, cfg)
    try:
        report = run_reranker_benchmark(
            svc,
            query or DEFAULT_STUDY_QUERIES,
            top_k=top_k,
            progress_cb=None if json_output else _benchmark_progress,
        )
        if json_output:
            _emit(report, as_json=True)
        else:
            sys.stdout.write(render_benchmark(report) + "\n")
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
    """Ingest a Pentagram artifact (.md, .canvas, .mmd, .drawio, .svg, .gaussboard, .srt/.vtt)."""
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


@graph_app.command("extract")
def graph_extract(
    passes: Annotated[
        str,
        typer.Option("--pass", help="Comma-separated passes: structural, llm."),
    ] = "structural",
    use_llm: Annotated[
        bool, typer.Option("--llm", help="Also run the opt-in cloud LLM pass.")
    ] = False,
    title: Annotated[
        str | None, typer.Option("--title", help="Limit to matching book title.")
    ] = None,
    xref_id: Annotated[str | None, typer.Option("--xref-id", help="Limit to one xref_id.")] = None,
    artifact_id: Annotated[
        str | None, typer.Option("--artifact-id", help="Limit to one artifact_id.")
    ] = None,
    limit: Annotated[int | None, typer.Option("--limit", help="Max chunks to scan.")] = None,
    batch_size: Annotated[
        int | None, typer.Option("--batch-size", help="Write batch size.")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-extract chunks even with a matching hash.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Extract concepts from chunks already embedded in SQLite (resumable by hash)."""
    selected = [p.strip() for p in passes.split(",") if p.strip()]
    svc = _build_service(db_path)
    try:
        progress_cb: Callable[[int, int, str], None] | None = None
        if not json_output:

            def _progress(done: int, total: int, chunk_id: str) -> None:
                width = 24
                filled = int(width * done / total) if total else width
                bar = "#" * filled + "-" * (width - filled)
                pct = (100 * done // total) if total else 100
                sys.stderr.write(f"\r[{bar}] {done}/{total} ({pct}%) | {chunk_id}")
                sys.stderr.flush()

            progress_cb = _progress
        payload = svc.extract_graph(
            passes=selected or ["structural"],
            title=title,
            xref_id=xref_id,
            artifact_id=artifact_id,
            limit=limit,
            force=force,
            batch_size=batch_size,
            use_llm=use_llm,
            progress_cb=progress_cb,
        )
        if not json_output:
            sys.stderr.write("\n")
        _emit(payload, as_json=json_output)
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    except Exception as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_RUNTIME_ERROR) from exc
    finally:
        svc.close()


@graph_app.command("summarize")
def graph_summarize(
    title: Annotated[
        str | None, typer.Option("--title", help="Limit to matching book title.")
    ] = None,
    artifact_id: Annotated[
        str | None, typer.Option("--artifact-id", help="Limit to one artifact_id.")
    ] = None,
    limit: Annotated[int | None, typer.Option("--limit", help="Max chunks to scan.")] = None,
    max_sections: Annotated[
        int | None, typer.Option("--max-sections", help="Max section summaries to build.")
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Re-summarize existing nodes.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Build RAPTOR Section -> Book -> Concept summaries via the cloud LLM."""
    svc = _build_service(db_path)
    try:
        progress_cb: Callable[[int, int, str], None] | None = None
        if not json_output:

            def _progress(done: int, total: int, label: str) -> None:
                width = 24
                filled = int(width * done / total) if total else width
                bar = "#" * filled + "-" * (width - filled)
                pct = (100 * done // total) if total else 100
                sys.stderr.write(f"\r[{bar}] {done}/{total} ({pct}%) | {label}")
                sys.stderr.flush()

            progress_cb = _progress
        payload = svc.summarize_graph(
            title=title,
            artifact_id=artifact_id,
            limit=limit,
            max_sections=max_sections,
            force=force,
            progress_cb=progress_cb,
        )
        if not json_output:
            sys.stderr.write("\n")
        _emit(payload, as_json=json_output)
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    except Exception as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_RUNTIME_ERROR) from exc
    finally:
        svc.close()


@graph_app.command("stats")
def graph_stats(
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Show concept/edge/mention counts and the non-secret cloud LLM endpoint status."""
    svc = _build_service(db_path)
    try:
        _emit(svc.graph_stats(), as_json=json_output)
    finally:
        svc.close()


@app.command("kg-status")
def kg_status(
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Show Summary-First KG coverage, CLIProxyAPI models, and Server Manager health."""
    from rag_manager.kg_pipeline import KgPipelineManager

    svc = _build_service(db_path)
    try:
        data = KgPipelineManager(svc).status(include_probes=True)
    finally:
        svc.close()

    if json_output:
        typer.echo(json.dumps(data, ensure_ascii=False))
    else:
        cov = data["coverage"]
        proxy = data.get("cli_proxy", {})
        sm = data.get("server_manager", {})
        typer.echo(
            f"Books w/ RAPTOR: {cov['books_with_raptor']}/{cov['books_total']} "
            f"(L0={cov['summary_nodes_l0']}, L1={cov['summary_nodes_l1']}) | "
            f"Concepts={cov['concepts']} Edges={cov['concept_edges']} "
            f"OntologySummaries={cov['ontology_summaries_done']}"
        )
        typer.echo(
            f"CLIProxyAPI ({proxy.get('base_url')}): "
            f"{'online' if proxy.get('reachable') else 'offline'} "
            f"({len(proxy.get('models', []))} models)"
        )
        typer.echo(
            f"Server Manager ({sm.get('url')}): {'online' if sm.get('reachable') else 'offline'}"
        )


@app.command("kg-verify")
def kg_verify(
    stage: Annotated[
        str, typer.Option("--stage", help="Stage to sample: raptor or summary_ontology.")
    ] = "raptor",
    sample: Annotated[int, typer.Option("--sample", min=1, max=25, help="Sample size.")] = 5,
    json_output: Annotated[bool, typer.Option("--json", help="Emit single-line JSON.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Inspect a random sample of RAPTOR summaries or Learning-Ontology edges."""
    from rag_manager.kg_pipeline import KgPipelineManager

    if stage not in ("raptor", "summary_ontology"):
        typer.echo("Error: --stage must be 'raptor' or 'summary_ontology'", err=True)
        raise typer.Exit(code=2)
    svc = _build_service(db_path)
    try:
        data = KgPipelineManager(svc).verify_sample(
            "raptor" if stage == "raptor" else "summary_ontology",
            sample_size=sample,
        )
    finally:
        svc.close()

    if json_output:
        typer.echo(json.dumps(data, ensure_ascii=False))
    else:
        typer.echo(json.dumps(data, indent=2, ensure_ascii=False))


@app.command("kg-wizard")
def kg_wizard(
    title: Annotated[
        str | None, typer.Option("--title", help="Optional book title filter.")
    ] = None,
    limit: Annotated[int | None, typer.Option("--limit", help="Optional chunk/node cap.")] = None,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
) -> None:
    """Interactive Summary-First KG wizard with pause/resume & verification gates."""
    from rag_manager.graph import STRUCTURAL_PASS
    from rag_manager.kg_pipeline import KgPipelineManager

    svc = _build_service(db_path)
    try:
        mgr = KgPipelineManager(svc)
        st = mgr.status(include_probes=True)
        cov = st["coverage"]
        models = st.get("cli_proxy", {}).get("models") or [svc.config.llm_model]
        typer.echo(
            f"KG Coverage: {cov['books_with_raptor']}/{cov['books_total']} books w/ RAPTOR | "
            f"Concepts={cov['concepts']} Edges={cov['concept_edges']}"
        )
        typer.echo(f"Available CLIProxyAPI models ({len(models)}): {', '.join(models[:10])}")

        raptor_model = typer.prompt("RAPTOR model (budget ~30-35 IQ)", default=st["raptor_model"])
        onto_model = typer.prompt("Ontology model (smart ~55-65+ IQ)", default=st["ontology_model"])
        svc.config.llm_raptor_model = raptor_model.strip()
        svc.config.llm_ontology_model = onto_model.strip()

        def _bar(done: int, total: int, item: str) -> None:
            pct = int(100 * done / total) if total else 0
            filled = int(20 * done / total) if total else 0
            typer.echo(
                f"\r[{'#' * filled}{'-' * (20 - filled)}] {done}/{total} ({pct}%) | {item[:40]}",
                nl=False,
            )

        typer.echo("\n[Stage 1] Running zero-LLM structural pass...")
        s1 = svc.extract_graph(passes=[STRUCTURAL_PASS], title=title, limit=limit)
        typer.echo(f"Stage 1 done: extracted={s1['extracted']} skipped={s1['skipped']}")

        typer.echo(f"\n[Stage 3] Running RAPTOR summaries ({svc.config.llm_raptor_model})...")
        s3 = svc.summarize_graph(title=title, limit=limit, progress_cb=_bar)
        typer.echo(
            f"\nStage 3 done: written={s3['summaries_written']} "
            f"skipped={s3['skipped']} errors={len(s3['errors'])}"
        )

        sample3 = mgr.verify_sample("raptor", sample_size=5)
        typer.echo("\n--- Stage 3 Verification Sample ---")
        typer.echo(json.dumps(sample3, indent=2, ensure_ascii=False))

        if typer.confirm("Approve Stage 3 and run Stage 4 (Summary-First Learning-Ontology)?"):
            typer.echo(f"\n[Stage 4] Running Ontology ({svc.config.llm_ontology_model})...")
            s4 = svc.extract_summary_ontology(title=title, limit=limit, progress_cb=_bar)
            typer.echo(
                f"\nStage 4 done: extracted={s4['extracted']} "
                f"edges_written={s4['edges_written']} filtered={s4['edges_filtered']}"
            )
            sample4 = mgr.verify_sample("summary_ontology", sample_size=5)
            typer.echo("\n--- Stage 4 Verification Sample ---")
            typer.echo(json.dumps(sample4, indent=2, ensure_ascii=False))
    finally:
        svc.close()


@islamic_app.command("packs")
def islamic_packs(
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """List curated and download-only Islamic dataset packs."""
    from rag_manager.islamic.catalog import describe_islamic_packs

    _emit({"ok": True, "packs": describe_islamic_packs()}, as_json=json_output)


@islamic_app.command("download")
def islamic_download(
    packs: Annotated[
        str | None,
        typer.Option(
            "--packs",
            help=(
                "Comma-separated packs (quran, tafsir, hadith_core, hadith_full, "
                "lexicons, dua_seerah, starter_packs)."
            ),
        ),
    ] = None,
    languages: Annotated[
        str,
        typer.Option("--languages", help="Comma-separated languages (ar,en,bn)."),
    ] = "ar,en,bn",
    dest_root: Annotated[
        Path | None,
        typer.Option("--dest", help=r"Datasets directory (default: E:\Books\Islam\_datasets)."),
    ] = None,
    tafsir_editions: Annotated[
        str | None,
        typer.Option("--tafsir-editions", help="Optional comma-separated tafsir slugs."),
    ] = None,
    turath_ids: Annotated[
        str | None,
        typer.Option("--turath-ids", help="Optional comma-separated Turath book IDs."),
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Re-download existing files.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Download selected Islamic datasets into a separate datasets directory."""
    from rag_manager.islamic.downloader import download_islamic_packs

    pack_list = [p.strip() for p in packs.split(",") if p.strip()] if packs else None
    lang_list = [lg.strip() for lg in languages.split(",") if lg.strip()] or ["ar", "en", "bn"]
    ed_list = (
        [e.strip() for e in tafsir_editions.split(",") if e.strip()] if tafsir_editions else None
    )
    t_ids: list[int] = []
    if turath_ids:
        for raw_id in turath_ids.split(","):
            if raw_id.strip().isdigit():
                t_ids.append(int(raw_id.strip()))

    def _diag(msg: str) -> None:
        sys.stderr.write(f"[islamic-download] {msg}\n")

    try:
        res = download_islamic_packs(
            dest_root=dest_root,
            packs=pack_list,
            languages=lang_list,
            tafsir_editions=ed_list,
            turath_book_ids=t_ids,
            force=force,
            progress_cb=None if json_output else _diag,
        )
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    _emit({"ok": True, **res}, as_json=json_output)


@islamic_app.command("ingest")
def islamic_ingest(
    include: Annotated[
        str,
        typer.Option(
            "--include",
            help="Comma-separated curated scopes ONLY: quran,tafsir,hadith_core.",
        ),
    ] = "quran,tafsir,hadith_core",
    dest_root: Annotated[
        Path | None,
        typer.Option("--dest", help=r"Datasets directory (default: E:\Books\Islam\_datasets)."),
    ] = None,
    tafsir_editions: Annotated[
        str | None,
        typer.Option("--tafsir-editions", help="Optional comma-separated tafsir folder slugs."),
    ] = None,
    ayahs_per_chunk: Annotated[
        int,
        typer.Option("--ayahs-per-chunk", min=1, max=20, help="Quran ayahs grouped per chunk."),
    ] = 5,
    profile: Annotated[
        str, typer.Option("--profile", help="Thermal profile: cool or balanced.")
    ] = "cool",
    force: Annotated[bool, typer.Option("--force", help="Re-embed unchanged datasets.")] = False,
    db_path: Annotated[Path | None, typer.Option("--db", help="Override SQLite DB path.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Embed ONLY curated Quran, key Tafsir, and core Hadith into cluster='islamic'."""
    from rag_manager.islamic.importer import ingest_curated_islamic

    svc = _build_service(db_path)
    try:
        inc_tuple = tuple(p.strip() for p in include.split(",") if p.strip())
        ed_list = (
            [e.strip() for e in tafsir_editions.split(",") if e.strip()]
            if tafsir_editions
            else None
        )

        def _ingest_prog(done: int, total: int, label: str) -> None:
            pct = int(100 * done / total) if total else 0
            sys.stderr.write(f"[islamic-ingest] {done}/{total} ({pct}%) | {label}\n")
            sys.stderr.flush()

        res = ingest_curated_islamic(
            store=svc.store,
            embedder=svc.embedder,
            datasets_root=dest_root,
            include=inc_tuple,
            tafsir_editions=ed_list,
            ayahs_per_chunk=ayahs_per_chunk,
            profile=profile,
            force=force,
            progress_cb=_ingest_prog,
        )
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    except OllamaUnavailableError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_DEPENDENCY_OFFLINE) from exc
    finally:
        svc.close()
    _emit(res, as_json=json_output)


@islamic_app.command("lookup")
def islamic_lookup_cmd(
    query: Annotated[str, typer.Argument(help="Search text, Arabic root, or topic.")],
    scope: Annotated[
        str,
        typer.Option("--scope", help="Scope: all, hadith, tafsir, lexicon, dua, seerah, starter."),
    ] = "all",
    lang: Annotated[
        str | None, typer.Option("--lang", help="Optional language filter: ar, en, bn.")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", min=1, max=50)] = 10,
    dest_root: Annotated[
        Path | None,
        typer.Option("--dest", help=r"Datasets directory (default: E:\Books\Islam\_datasets)."),
    ] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Query download-only Islamic SQLite FTS5 & JSON packs without touching rag_manager.sqlite3."""
    from rag_manager.islamic.lookup import islamic_lookup

    try:
        res = islamic_lookup(query, scope=scope, lang=lang, limit=limit, datasets_root=dest_root)
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    _emit({"ok": True, **res}, as_json=json_output)


@islamic_app.command("mcp-config")
def islamic_mcp_config(
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional file path to write UTF-8 no-BOM MCP JSON config."),
    ] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Emit ready-to-wire Zero-Build Islamic MCP Bundle configuration."""
    from rag_manager.islamic.catalog import build_external_mcp_bundle

    secrets = load_ecosystem_secrets()
    token = secrets.get("ragManager") or "<RAG_MANAGER_BEARER_TOKEN>"
    bundle = build_external_mcp_bundle(rag_manager_token=token)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _emit(bundle, as_json=json_output)


@islamic_app.command("remote-search")
def islamic_remote_search_cmd(
    query: Annotated[str, typer.Argument(help="Query for Turath/Shamela, HadeethEnc, IslamHouse.")],
    source: Annotated[
        str,
        typer.Option("--source", help="Remote source: all, turath, hadeethenc, islamhouse."),
    ] = "all",
    lang: Annotated[
        str, typer.Option("--lang", help="Language code for HadeethEnc/IslamHouse: ar, en, bn.")
    ] = "en",
    limit: Annotated[int, typer.Option("--limit", min=1, max=30)] = 10,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Search live Turath, HadeethEnc, and IslamHouse APIs without local DB storage."""
    from rag_manager.islamic.lookup import remote_islamic_search

    try:
        res = remote_islamic_search(query, source=source, lang=lang, limit=limit)
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    _emit({"ok": True, **res}, as_json=json_output)


@kiwix_app.command("packs")
def kiwix_packs(
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """List curated STEM Kiwix .zim packs."""
    from rag_manager.kiwix import KIWIX_PACKS

    _emit({"ok": True, "packs": KIWIX_PACKS}, as_json=json_output)


@kiwix_app.command("list")
def kiwix_list(
    kiwix_dir: Annotated[Path | None, typer.Option("--dir", help="Kiwix .zim folder.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """List local .zim archives."""
    from rag_manager.kiwix import list_local_zims, resolve_kiwix_dir

    archives = list_local_zims(kiwix_dir=kiwix_dir)
    _emit(
        {
            "ok": True,
            "kiwix_dir": str(resolve_kiwix_dir(kiwix_dir)),
            "count": len(archives),
            "archives": archives,
        },
        as_json=json_output,
    )


@kiwix_app.command("download")
def kiwix_download(
    pack_id: Annotated[str, typer.Argument(help="Pack ID (see `rag-manager kiwix packs`).")],
    kiwix_dir: Annotated[Path | None, typer.Option("--dir", help="Kiwix .zim folder.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Download a curated STEM Kiwix .zim archive atomically."""
    from rag_manager.kiwix import download_kiwix_pack

    try:
        res = download_kiwix_pack(pack_id, kiwix_dir=kiwix_dir)
    except (ValueError, RuntimeError) as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    _emit({"ok": True, **res}, as_json=json_output)


@kiwix_app.command("search")
def kiwix_search_cmd(
    query: Annotated[str, typer.Argument(help="Search query across local .zim archives.")],
    archive: Annotated[
        str | None, typer.Option("--archive", help="Filename substring filter.")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", min=1, max=30)] = 8,
    kiwix_dir: Annotated[Path | None, typer.Option("--dir", help="Kiwix .zim folder.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Search local Kiwix .zim archives on demand."""
    from rag_manager.kiwix import search_zims

    try:
        res = search_zims(query, archive_filter=archive, limit=limit, kiwix_dir=kiwix_dir)
    except ValueError as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    _emit({"ok": True, **res}, as_json=json_output)


@kiwix_app.command("read")
def kiwix_read_cmd(
    archive_name: Annotated[str, typer.Argument(help="Bare .zim filename.")],
    entry_path: Annotated[str, typer.Argument(help="Article path inside the .zim archive.")],
    max_chars: Annotated[int, typer.Option("--max-chars", min=200, max=100000)] = 12000,
    kiwix_dir: Annotated[Path | None, typer.Option("--dir", help="Kiwix .zim folder.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Read an article from a local Kiwix .zim archive as clean text."""
    from rag_manager.kiwix import read_zim_article

    try:
        res = read_zim_article(archive_name, entry_path, max_chars=max_chars, kiwix_dir=kiwix_dir)
    except (ValueError, FileNotFoundError) as exc:
        _emit({"ok": False, "error": str(exc)}, as_json=json_output)
        raise typer.Exit(code=EXIT_INVALID_INPUT) from exc
    _emit({"ok": True, **res}, as_json=json_output)


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
