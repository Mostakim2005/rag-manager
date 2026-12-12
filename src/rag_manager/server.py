"""Authenticated loopback FastAPI + Streamable /mcp + Web UI server (:27130)."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import mimetypes
import os
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

from rag_manager.auto_wake import (
    get_idle_timeout_seconds,
    is_auto_wake_enabled,
    stop_service_via_server_manager,
)
from rag_manager.catalog import BookCatalogService
from rag_manager.config import load_ecosystem_secrets
from rag_manager.connectors.anki import AnkiUnavailableError
from rag_manager.connectors.books import RenderImageMode
from rag_manager.embedder import OllamaUnavailableError
from rag_manager.jobs import IngestJobManager, get_power_plan_status, set_power_plan
from rag_manager.kg_pipeline import KgPipelineManager, KgStageName
from rag_manager.mcp_server import create_mcp_server
from rag_manager.service import RagService
from rag_manager.transcribe import TranscriptionUnavailableError
from rag_manager.xref import SourceApp

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 27130
STATIC_DIR = Path(__file__).resolve().parent / "webui" / "static"


def is_allowed_host(host_header: str | None, expected_port: int | None = None) -> bool:
    """Validate Host header against loopback names and expected port (DNS-rebinding guard)."""
    if not host_header:
        return False
    raw = host_header.strip().lower()
    if raw.startswith("[::1]"):
        rest = raw[5:]
        if not rest:
            return True
        if rest.startswith(":") and rest[1:].isdigit():
            return expected_port is None or int(rest[1:]) == expected_port
        return False

    if ":" in raw:
        host_part, port_part = raw.rsplit(":", 1)
        if not port_part.isdigit():
            return False
        if expected_port is not None and int(port_part) != expected_port:
            return False
    else:
        host_part = raw

    return host_part in ("127.0.0.1", "localhost")


def is_allowed_origin(
    origin_header: str | None,
    *,
    expected_port: int | None,
    strict_no_origin: bool,
) -> bool:
    """Reject browser Origin headers everywhere except exact same-origin Web UI routes."""
    if not origin_header:
        return True
    if strict_no_origin:
        return False
    raw = origin_header.strip().lower().rstrip("/")
    allowed_bases = ["http://127.0.0.1", "http://localhost", "http://[::1]"]
    if expected_port is not None:
        return raw in {f"{base}:{expected_port}" for base in allowed_bases}
    return any(raw == base or raw.startswith(f"{base}:") for base in allowed_bases)


def _extract_token(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    local_tok = request.headers.get("x-local-token", "")
    if local_tok.strip():
        return local_tok.strip()
    path = request.url.path
    if (
        path.startswith("/v1/assets/page-image/")
        or path == "/v1/assets/book-cover"
        or path == "/v1/jobs/stream"
    ):
        return str(request.query_params.get("token", "")).strip()
    return ""


def _resolve_confined(root: Path, rel_path: str) -> Path | None:
    try:
        base = root.resolve()
        target = (base / rel_path.lstrip("/\\")).resolve()
        target.relative_to(base)
        return target
    except Exception:
        return None


def _shared_m3_dir() -> Path | None:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        return None
    cand = Path(local_app_data) / "SharedLibraries" / "m3-tokens"
    return cand if cand.is_dir() else None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    title: str | None = None
    modality: str | None = None
    cluster: str | None = None
    domain: str | None = None
    fts_only: bool = False
    mode: str = "hybrid"
    rerank: bool | None = None
    collection: str | None = None  # DeepTutor compat: maps valid cluster names if cluster omitted


class GraphExtractRequest(BaseModel):
    passes: list[str] = Field(default_factory=lambda: ["structural"])
    title: str | None = None
    xref_id: str | None = None
    artifact_id: str | None = None
    limit: int | None = Field(default=None, ge=1)
    force: bool = False
    batch_size: int | None = Field(default=None, ge=1, le=512)
    use_llm: bool = False


class GraphSummarizeRequest(BaseModel):
    artifact_id: str | None = None
    title: str | None = None
    limit: int | None = Field(default=None, ge=1)
    force: bool = False
    max_sections: int | None = Field(default=None, ge=1, le=500)


class IngestBookRequest(BaseModel):
    file_path: str = Field(..., min_length=1)
    render_images: RenderImageMode = "auto"
    max_image_pages: int = Field(default=0, ge=0)
    max_pages: int | None = Field(default=None, ge=1)
    profile: str | None = None
    force: bool = False
    backfill_images: bool = False
    ocr_scanned: bool = False


class IngestEventRequest(BaseModel):
    source_app: SourceApp = "obsidian"
    file_path: str = Field(..., min_length=1)
    xref_id: str | None = None
    event_type: str = "updated"
    force: bool = False
    fts_only: bool = False
    dry_run: bool = False


class IngestAnkiRequest(BaseModel):
    query: str = "deck:*"
    limit: int | None = Field(default=None, ge=1)
    force: bool = False
    fts_only: bool = False
    dry_run: bool = False


class SyncVaultRequest(BaseModel):
    vault_path: str | None = None
    limit: int | None = Field(default=None, ge=1)
    force: bool = False
    fts_only: bool = False
    dry_run: bool = False


class IngestMediaRequest(BaseModel):
    file_path: str = Field(..., min_length=1)
    source_app: SourceApp = "gaussboard"
    xref_id: str | None = None
    language: str | None = None
    force: bool = False
    fts_only: bool = False
    dry_run: bool = False


class EnqueueJobsRequest(BaseModel):
    file_paths: list[str] = Field(..., min_length=1, max_length=100)
    profile: str = "cool"
    render_images: RenderImageMode = "auto"
    max_image_pages: int = Field(default=0, ge=0)
    force: bool = False
    backfill_images: bool = False
    ocr_scanned: bool = False


class PowerPlanRequest(BaseModel):
    preset: str = Field(..., min_length=1)


class KgStartRequest(BaseModel):
    stage: KgStageName = "auto"
    artifact_id: str | None = None
    section_titles: list[str] | None = None
    summary_ids: list[str] | None = None
    title: str | None = None
    limit: int | None = Field(default=None, ge=1, le=50000)
    raptor_model: str | None = None
    ontology_model: str | None = None
    raptor_effort: str | None = None
    ontology_effort: str | None = None
    raptor_route: str | None = None
    ontology_route: str | None = None
    harness_cmd: str | None = None
    force: bool = False
    auto_pause_for_verify: bool = True


class KgPromptRequest(BaseModel):
    stage: Literal["raptor", "summary_ontology"] = "raptor"
    artifact_id: str = Field(..., min_length=1)
    section_titles: list[str] | None = None
    summary_ids: list[str] | None = None


def create_app(
    service: RagService | None = None,
    *,
    api_token: str | None = None,
    expected_port: int | None = DEFAULT_PORT,
    idle_timeout_seconds: float | None = None,
    on_idle_shutdown: Callable[[], None] | None = None,
) -> FastAPI:
    """Build hardened loopback FastAPI app with REST routes, Web UI, and /mcp mount."""
    svc = service or RagService()
    resolved_token = (
        api_token if api_token is not None else load_ecosystem_secrets().get("ragManager", "")
    )
    ui_token = secrets.token_urlsafe(32)
    catalog_svc = BookCatalogService(
        svc.config.books_root,
        svc.store,
        database_manager_dir=svc.config.database_manager_dir,
    )
    job_manager = IngestJobManager(svc)
    kg_mgr = KgPipelineManager(svc)
    resolved_idle = (
        max(0.0, float(idle_timeout_seconds))
        if idle_timeout_seconds is not None
        else get_idle_timeout_seconds()
    )
    last_activity = time.monotonic()

    def _has_active_work() -> bool:
        ingest_st = job_manager.status()
        if ingest_st.get("active") is not None or bool(ingest_st.get("queued")):
            return True
        kg_st = kg_mgr.status(include_probes=False)
        return kg_st.get("state") == "running"

    mcp_server = create_mcp_server(svc)
    mcp_app = mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async def _idle_watchdog() -> None:
            poll = min(15.0, max(0.05, resolved_idle / 4.0))
            while True:
                await asyncio.sleep(poll)
                if time.monotonic() - last_activity < resolved_idle:
                    continue
                if _has_active_work():
                    continue
                if on_idle_shutdown is not None:
                    await asyncio.to_thread(on_idle_shutdown)
                return

        watchdog_task: asyncio.Task[None] | None = None
        async with mcp_server.session_manager.run():
            if resolved_idle > 0 and on_idle_shutdown is not None:
                watchdog_task = asyncio.create_task(_idle_watchdog())
            try:
                yield
            finally:
                if watchdog_task is not None and not watchdog_task.done():
                    watchdog_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await watchdog_task
        job_manager.stop()
        if service is None:
            svc.close()

    app = FastAPI(
        title="RAG Manager",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def verify_loopback_request(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        nonlocal last_activity
        path = request.url.path
        if not is_allowed_host(request.headers.get("host"), expected_port=expected_port):
            return JSONResponse(
                status_code=403,
                content={"ok": False, "error": "Invalid Host header (DNS-rebinding guard)"},
            )

        strict_no_origin = path == "/mcp" or path == "/v1/ingest/event"
        if not is_allowed_origin(
            request.headers.get("origin"),
            expected_port=expected_port,
            strict_no_origin=strict_no_origin,
        ):
            return JSONResponse(
                status_code=403,
                content={"ok": False, "error": "Browser Origin headers are rejected"},
            )

        is_public_ui = request.method == "GET" and (
            path == "/"
            or path == "/health"
            or path.startswith("/static/")
            or path.startswith("/shared-libs/m3-tokens/")
        )
        if is_public_ui:
            if path == "/":
                last_activity = time.monotonic()
            return await call_next(request)

        presented = _extract_token(request)
        if not presented:
            return JSONResponse(
                status_code=401,
                content={"ok": False, "error": "Unauthorized: valid Bearer token required"},
            )

        matched_persistent = bool(resolved_token and hmac.compare_digest(presented, resolved_token))
        matched_ui = hmac.compare_digest(presented, ui_token) and not path.startswith("/mcp")
        if not (matched_persistent or matched_ui):
            return JSONResponse(
                status_code=401,
                content={"ok": False, "error": "Unauthorized: valid Bearer token required"},
            )

        if path != "/health" and not path.startswith(("/static/", "/shared-libs/")):
            last_activity = time.monotonic()

        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def get_index() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="Web UI assets missing")
        html = index_file.read_text(encoding="utf-8").replace("__RAG_UI_TOKEN__", ui_token)
        return HTMLResponse(
            content=html,
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/static/{asset_path:path}")
    def get_static_asset(asset_path: str) -> Response:
        target = _resolve_confined(STATIC_DIR, asset_path)
        if target is None or not target.is_file():
            raise HTTPException(status_code=404, detail="Static asset not found")
        media_type, _ = mimetypes.guess_type(str(target))
        return FileResponse(
            target,
            media_type=media_type or "application/octet-stream",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/shared-libs/m3-tokens/{asset_path:path}")
    def get_shared_m3(asset_path: str) -> Response:
        m3_dir = _shared_m3_dir()
        if m3_dir is None:
            raise HTTPException(status_code=404, detail="Shared M3 tokens unavailable")
        target = _resolve_confined(m3_dir, asset_path)
        if target is None or not target.is_file():
            raise HTTPException(status_code=404, detail="Asset not found")
        media_type, _ = mimetypes.guess_type(str(target))
        return FileResponse(target, media_type=media_type or "text/css")

    @app.get("/health")
    def get_health() -> dict[str, Any]:
        info = svc.health()
        info["db_size_bytes"] = svc.store.db_size_bytes()
        info["power_plan"] = get_power_plan_status()
        return info

    @app.get("/v1/stats")
    def get_stats() -> dict[str, Any]:
        res = svc.stats()
        res["db_size_bytes"] = svc.store.db_size_bytes()
        return res

    @app.get("/v1/profiles")
    def get_profiles() -> dict[str, Any]:
        return svc.profiles()

    @app.get("/v1/catalog")
    def get_catalog(
        q: Annotated[str, Query()] = "",
        domain: Annotated[str, Query()] = "",
        cluster: Annotated[str, Query()] = "",
        format: Annotated[str, Query()] = "ALL",
        status: Annotated[str, Query()] = "all",
        limit: Annotated[int, Query(ge=1, le=250)] = 80,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        return catalog_svc.query(
            q=q,
            domain=domain,
            cluster=cluster,
            fmt=format,
            status=status,
            limit=limit,
            offset=offset,
        )

    @app.get("/v1/jobs")
    def get_jobs() -> dict[str, Any]:
        return job_manager.status()

    @app.get("/v1/jobs/stream")
    async def stream_jobs(request: Request) -> StreamingResponse:
        """Push live queue progress via SSE (~0.45s while active, sleeping when idle)."""

        async def event_generator() -> AsyncIterator[str]:
            last_seq = -1
            last_emit = 0.0
            idle_ticks = 0
            while not job_manager._stop_worker.is_set():
                if await request.is_disconnected():
                    break
                cur_seq, snap = await anyio.to_thread.run_sync(
                    job_manager.wait_for_update, last_seq, 1.5
                )
                if await request.is_disconnected() or job_manager._stop_worker.is_set():
                    break
                if cur_seq != last_seq:
                    now = time.monotonic()
                    remaining = 0.45 - (now - last_emit)
                    if last_emit > 0 and remaining > 0:
                        await asyncio.sleep(remaining)
                        cur_seq = job_manager.current_seq()
                        snap = job_manager.status()
                    last_seq = cur_seq
                    last_emit = time.monotonic()
                    idle_ticks = 0
                    yield f"data: {json.dumps(snap, separators=(',', ':'))}\n\n"
                else:
                    idle_ticks += 1
                    if idle_ticks >= 6:
                        idle_ticks = 0
                        yield ": keepalive\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/v1/jobs/enqueue")
    def post_enqueue_jobs(body: EnqueueJobsRequest) -> dict[str, Any]:
        try:
            jobs = job_manager.enqueue(
                [Path(p) for p in body.file_paths],
                profile=body.profile,
                render_images=body.render_images,
                max_image_pages=None if body.max_image_pages <= 0 else body.max_image_pages,
                force=body.force,
                backfill_images=body.backfill_images,
                ocr_scanned=body.ocr_scanned,
            )
            return {"ok": True, "enqueued": jobs, **job_manager.status()}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/jobs/pause")
    def post_pause_jobs() -> dict[str, Any]:
        return job_manager.pause()

    @app.post("/v1/jobs/resume")
    def post_resume_jobs() -> dict[str, Any]:
        return job_manager.resume()

    @app.post("/v1/jobs/cancel")
    def post_cancel_job() -> dict[str, Any]:
        return job_manager.cancel_current()

    @app.post("/v1/jobs/clear")
    def post_clear_jobs() -> dict[str, Any]:
        return job_manager.clear_queue()

    @app.get("/v1/system/power-plan")
    def get_system_power_plan() -> dict[str, Any]:
        return {"ok": True, **get_power_plan_status()}

    @app.post("/v1/system/power-plan")
    def post_system_power_plan(body: PowerPlanRequest) -> dict[str, Any]:
        try:
            return {"ok": True, **set_power_plan(body.preset)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/v1/search")
    @app.post("/retrieve")
    def post_search(body: SearchRequest) -> dict[str, Any]:
        resolved_cluster = body.cluster
        if resolved_cluster is None and body.collection:
            from rag_manager.clusters import parse_cluster_filter

            try:
                if parse_cluster_filter(body.collection) is not None:
                    resolved_cluster = body.collection
            except ValueError:
                resolved_cluster = None
        try:
            return svc.search(
                body.query,
                top_k=body.top_k,
                title=body.title,
                modality=body.modality,
                cluster=resolved_cluster,
                domain=body.domain,
                fts_only=body.fts_only,
                mode=body.mode,
                rerank=body.rerank,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/graph/stats")
    def get_graph_stats() -> dict[str, Any]:
        return svc.graph_stats()

    @app.post("/v1/graph/extract")
    def post_graph_extract(body: GraphExtractRequest) -> dict[str, Any]:
        try:
            return svc.extract_graph(
                passes=body.passes,
                title=body.title,
                xref_id=body.xref_id,
                artifact_id=body.artifact_id,
                limit=body.limit,
                force=body.force,
                batch_size=body.batch_size,
                use_llm=body.use_llm,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/graph/summarize")
    def post_graph_summarize(body: GraphSummarizeRequest) -> dict[str, Any]:
        try:
            return svc.summarize_graph(
                artifact_id=body.artifact_id,
                title=body.title,
                limit=body.limit,
                force=body.force,
                max_sections=body.max_sections,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/graph/summaries")
    def get_graph_summaries(
        artifact_id: Annotated[str | None, Query()] = None,
        level: Annotated[int | None, Query(ge=0, le=2)] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ) -> dict[str, Any]:
        nodes = svc.store.get_summary_nodes(artifact_id=artifact_id, level=level, limit=limit)
        return {"ok": True, "count": len(nodes), "summaries": nodes}

    @app.get("/v1/kg/status")
    def get_kg_status(
        include_probes: Annotated[bool, Query()] = True,
    ) -> dict[str, Any]:
        return kg_mgr.status(include_probes=include_probes)

    @app.get("/v1/kg/verify")
    def get_kg_verify(
        stage: Annotated[Literal["raptor", "summary_ontology"], Query()] = "raptor",
        sample_size: Annotated[int, Query(ge=1, le=25)] = 5,
    ) -> dict[str, Any]:
        return kg_mgr.verify_sample(stage, sample_size=sample_size)

    @app.get("/v1/kg/books")
    def get_kg_books() -> dict[str, Any]:
        books = kg_mgr.list_books()
        return {"ok": True, "count": len(books), "books": books}

    @app.get("/v1/kg/sections")
    def get_kg_sections(
        artifact_id: Annotated[str, Query(min_length=1)],
    ) -> dict[str, Any]:
        return kg_mgr.list_sections(artifact_id)

    @app.post("/v1/kg/prompt")
    def post_kg_prompt(body: KgPromptRequest) -> dict[str, Any]:
        try:
            return kg_mgr.build_prompt(
                stage=body.stage,
                artifact_id=body.artifact_id,
                section_titles=body.section_titles,
                summary_ids=body.summary_ids,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/kg/start")
    def post_kg_start(body: KgStartRequest) -> dict[str, Any]:
        return kg_mgr.start(
            body.stage,
            artifact_id=body.artifact_id,
            section_titles=body.section_titles,
            summary_ids=body.summary_ids,
            title=body.title,
            limit=body.limit,
            raptor_model=body.raptor_model,
            ontology_model=body.ontology_model,
            raptor_effort=body.raptor_effort,
            ontology_effort=body.ontology_effort,
            raptor_route=body.raptor_route,
            ontology_route=body.ontology_route,
            harness_cmd=body.harness_cmd,
            force=body.force,
            auto_pause_for_verify=body.auto_pause_for_verify,
        )

    @app.post("/v1/kg/pause")
    def post_kg_pause() -> dict[str, Any]:
        return kg_mgr.pause()

    @app.post("/v1/kg/resume")
    def post_kg_resume() -> dict[str, Any]:
        return kg_mgr.resume()

    @app.post("/v1/kg/cancel")
    def post_kg_cancel() -> dict[str, Any]:
        return kg_mgr.cancel()

    @app.post("/v1/kg/approve")
    def post_kg_approve() -> dict[str, Any]:
        return kg_mgr.approve()

    @app.post("/v1/ingest/book")
    def post_ingest_book(body: IngestBookRequest) -> dict[str, Any]:
        try:
            result = svc.ingest_book(
                Path(body.file_path),
                render_images=body.render_images,
                max_image_pages=None if body.max_image_pages <= 0 else body.max_image_pages,
                max_pages=body.max_pages,
                profile=body.profile,
                force=body.force,
                backfill_images=body.backfill_images,
                ocr_scanned=body.ocr_scanned,
            )
            return {"ok": True, "result": result.to_dict()}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OllamaUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/v1/ingest/event")
    def post_ingest_event(body: IngestEventRequest) -> dict[str, Any]:
        try:
            return svc.ingest_event(
                source_app=body.source_app,
                file_path=Path(body.file_path),
                xref_id=body.xref_id,
                event_type=body.event_type,
                force=body.force,
                fts_only=body.fts_only,
                dry_run=body.dry_run,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (OllamaUnavailableError, TranscriptionUnavailableError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/v1/ingest/anki")
    def post_ingest_anki(body: IngestAnkiRequest) -> dict[str, Any]:
        try:
            return svc.ingest_anki(
                query=body.query,
                limit=body.limit,
                force=body.force,
                fts_only=body.fts_only,
                dry_run=body.dry_run,
            )
        except AnkiUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/v1/sync/vault")
    def post_sync_vault(body: SyncVaultRequest) -> dict[str, Any]:
        try:
            return svc.sync_vault(
                vault_path=Path(body.vault_path) if body.vault_path else None,
                limit=body.limit,
                force=body.force,
                fts_only=body.fts_only,
                dry_run=body.dry_run,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/ingest/media")
    def post_ingest_media(body: IngestMediaRequest) -> dict[str, Any]:
        try:
            return svc.ingest_media(
                Path(body.file_path),
                source_app=body.source_app,
                xref_id=body.xref_id,
                language=body.language,
                force=body.force,
                fts_only=body.fts_only,
                dry_run=body.dry_run,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (OllamaUnavailableError, TranscriptionUnavailableError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/v1/xref/{xref_id}")
    def get_xref(xref_id: str) -> dict[str, Any]:
        return svc.resolve_xref(xref_id)

    @app.post("/v1/xref/{xref_id}/export-note")
    def post_export_note(xref_id: str, overwrite: bool = False) -> dict[str, Any]:
        try:
            return svc.export_obsidian_reading_note(xref_id, overwrite=overwrite)
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/assets/book-cover")
    def get_book_cover_asset(path: Annotated[str, Query(min_length=1)]) -> Response:
        res = catalog_svc.get_book_cover(path)
        if res is None:
            raise HTTPException(status_code=404, detail="Book cover not found")
        blob, media_type = res
        return Response(
            content=blob,
            media_type=media_type,
            headers={"Cache-Control": "private, max-age=86400"},
        )

    @app.get("/v1/assets/page-image/{chunk_id}")
    def get_page_image(chunk_id: str) -> FileResponse:
        img_path = svc.store.get_chunk_image_path(chunk_id)
        if img_path is None or not img_path.is_file():
            raise HTTPException(status_code=404, detail="Cached page image not found")
        cache_root = svc.config.cache_dir.resolve()
        try:
            rel = str(img_path.resolve().relative_to(cache_root))
        except ValueError as exc:
            raise HTTPException(
                status_code=403, detail="Image path outside cache directory"
            ) from exc
        resolved = _resolve_confined(cache_root, rel)
        if resolved is None or not resolved.is_file():
            raise HTTPException(status_code=403, detail="Image path outside cache directory")
        return FileResponse(resolved, media_type="image/png")

    app.mount("/", mcp_app)
    return app


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    """Start Uvicorn strictly on a loopback address with idle auto-sleep."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"Refusing non-loopback bind host '{host}' (Trap 1)")
    svc = RagService()
    server_holder: dict[str, uvicorn.Server] = {}

    def _on_idle_shutdown() -> None:
        if is_auto_wake_enabled():
            stop_service_via_server_manager(
                "reg-ollama",
                server_manager_url=svc.config.server_manager_url,
            )
        srv = server_holder.get("server")
        if srv is not None:
            srv.should_exit = True

    app = create_app(svc, expected_port=port, on_idle_shutdown=_on_idle_shutdown)
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="info"))
    server_holder["server"] = server
    try:
        server.run()
    finally:
        svc.close()
