"""Streamable HTTP MCP server exposing RAG Manager tools to DeepTutor and agents."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer, ResourceSecurity

from rag_manager.connectors.books import RenderImageMode
from rag_manager.service import RagService


def create_mcp_server(service: RagService) -> MCPServer:
    """Construct and wire an MCPServer backed by RagService."""
    mcp = MCPServer(
        name="rag-manager",
        title="RAG Manager (Learning Pentagram)",
        instructions=(
            "Central multimodal RAG, SQLite FTS5 + embeddinggemma-2 hybrid search, "
            "and xref_id lookup across Alexandria Books and the 5-App Learning Pentagram."
        ),
        resource_security=ResourceSecurity(
            reject_path_traversal=True,
            reject_absolute_paths=False,
            reject_null_bytes=True,
        ),
    )

    @mcp.tool(name="rag_health", description="Check RAG Manager SQLite DB and Ollama status.")
    def rag_health() -> dict[str, Any]:
        return service.health()

    @mcp.tool(name="rag_stats", description="List indexed books/artifacts and chunk counts.")
    def rag_stats() -> dict[str, Any]:
        return service.stats()

    @mcp.tool(
        name="rag_search",
        description="Run hybrid FTS5 + multimodal vector RRF search across books and notes.",
    )
    def rag_search(
        query: str,
        top_k: int = 5,
        title: str | None = None,
        modality: str | None = None,
        fts_only: bool = False,
    ) -> dict[str, Any]:
        return service.search(
            query,
            top_k=top_k,
            title=title,
            modality=modality,
            fts_only=fts_only,
        )

    @mcp.tool(
        name="rag_ingest_book",
        description="Extract, chunk, and embed a PDF or EPUB book into SQLite WAL.",
    )
    def rag_ingest_book(
        file_path: str,
        render_images: RenderImageMode = "auto",
        max_image_pages: int = 20,
        profile: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        result = service.ingest_book(
            Path(file_path),
            render_images=render_images,
            max_image_pages=None if max_image_pages <= 0 else max_image_pages,
            profile=profile,
            force=force,
        )
        return {"ok": True, "result": result.to_dict()}

    @mcp.tool(
        name="rag_resolve_xref",
        description="Resolve canonical artifact metadata and cross-app edges for an xref_id.",
    )
    def rag_resolve_xref(xref_id: str) -> dict[str, Any]:
        return service.resolve_xref(xref_id)

    return mcp
