"""Authenticated loopback FastAPI + Streamable /mcp server for RAG Manager (:27130)."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

from rag_manager.config import load_ecosystem_secrets
from rag_manager.connectors.books import RenderImageMode
from rag_manager.embedder import OllamaUnavailableError
from rag_manager.mcp_server import create_mcp_server
from rag_manager.service import RagService
from rag_manager.xref import SourceApp

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 27130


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


def _extract_token(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    local_tok = request.headers.get("x-local-token", "")
    return local_tok.strip()


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    title: str | None = None
    modality: str | None = None
    fts_only: bool = False


class IngestBookRequest(BaseModel):
    file_path: str = Field(..., min_length=1)
    render_images: RenderImageMode = "auto"
    max_image_pages: int = Field(default=20, ge=0)
    max_pages: int | None = Field(default=None, ge=1)
    profile: str | None = None
    force: bool = False


class IngestEventRequest(BaseModel):
    source_app: SourceApp = "obsidian"
    file_path: str = Field(..., min_length=1)
    xref_id: str | None = None
    event_type: str = "updated"
    force: bool = False


def create_app(
    service: RagService | None = None,
    *,
    api_token: str | None = None,
    expected_port: int | None = DEFAULT_PORT,
) -> FastAPI:
    """Build hardened loopback FastAPI app with REST routes and Streamable /mcp mount."""
    svc = service or RagService()
    resolved_token = (
        api_token if api_token is not None else load_ecosystem_secrets().get("ragManager", "")
    )
    mcp_server = create_mcp_server(svc)
    mcp_app = mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with mcp_server.session_manager.run():
            yield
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
        # Trap 1: Reject browser Origin headers and non-loopback Host headers unconditionally.
        if "origin" in request.headers:
            return JSONResponse(
                status_code=403,
                content={"ok": False, "error": "Browser Origin headers are rejected"},
            )
        if not is_allowed_host(request.headers.get("host"), expected_port=expected_port):
            return JSONResponse(
                status_code=403,
                content={"ok": False, "error": "Invalid Host header (DNS-rebinding guard)"},
            )

        if request.method == "GET" and request.url.path == "/health":
            return await call_next(request)

        if not resolved_token:
            return JSONResponse(
                status_code=503,
                content={
                    "ok": False,
                    "error": "ragManager token missing in ecosystem-secrets.json",
                },
            )

        presented = _extract_token(request)
        if not presented or not hmac.compare_digest(presented, resolved_token):
            return JSONResponse(
                status_code=401,
                content={"ok": False, "error": "Unauthorized: valid Bearer token required"},
            )

        return await call_next(request)

    @app.get("/health")
    def get_health() -> dict[str, Any]:
        return svc.health()

    @app.get("/v1/stats")
    def get_stats() -> dict[str, Any]:
        return svc.stats()

    @app.get("/v1/profiles")
    def get_profiles() -> dict[str, Any]:
        return svc.profiles()

    @app.post("/v1/search")
    def post_search(body: SearchRequest) -> dict[str, Any]:
        try:
            return svc.search(
                body.query,
                top_k=body.top_k,
                title=body.title,
                modality=body.modality,
                fts_only=body.fts_only,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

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
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OllamaUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/v1/xref/{xref_id}")
    def get_xref(xref_id: str) -> dict[str, Any]:
        return svc.resolve_xref(xref_id)

    app.mount("/", mcp_app)
    return app


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    """Start Uvicorn strictly on a loopback address."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"Refusing non-loopback bind host '{host}' (Trap 1)")
    app = create_app(expected_port=port)
    uvicorn.run(app, host=host, port=port, log_level="info")
