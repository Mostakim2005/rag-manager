"""Streamable HTTP MCP server exposing RAG Manager tools to DeepTutor and agents."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer, ResourceSecurity

from rag_manager.connectors.books import RenderImageMode
from rag_manager.service import RagService
from rag_manager.xref import SourceApp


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
        description=(
            "Search books/notes: mode hybrid | graph | associative (HippoRAG PPR) | "
            "summary (RAPTOR), scoped by cluster (academic | cognition | general | islamic | all) "
            "or domain, with FTS5 + vector RRF grounding and xref provenance."
        ),
    )
    def rag_search(
        query: str,
        top_k: int = 5,
        title: str | None = None,
        modality: str | None = None,
        cluster: str | None = None,
        domain: str | None = None,
        fts_only: bool = False,
        mode: str = "hybrid",
    ) -> dict[str, Any]:
        return service.search(
            query,
            top_k=top_k,
            title=title,
            modality=modality,
            cluster=cluster,
            domain=domain,
            fts_only=fts_only,
            mode=mode,
        )

    @mcp.tool(
        name="rag_graph_extract",
        description=(
            "Extract a LightRAG-style concept graph from chunks already in SQLite "
            "(zero-LLM structural pass; opt-in cloud LLM pass, resumable by chunk hash)."
        ),
    )
    def rag_graph_extract(
        passes: str = "structural",
        title: str | None = None,
        xref_id: str | None = None,
        limit: int | None = None,
        force: bool = False,
        use_llm: bool = False,
    ) -> dict[str, Any]:
        selected = [p.strip() for p in passes.split(",") if p.strip()]
        return service.extract_graph(
            passes=selected or ["structural"],
            title=title,
            xref_id=xref_id,
            limit=limit,
            force=force,
            use_llm=use_llm,
        )

    @mcp.tool(
        name="rag_graph_summarize",
        description="Build optional RAPTOR Section -> Book -> Concept summary nodes via cloud LLM.",
    )
    def rag_graph_summarize(
        artifact_id: str | None = None,
        title: str | None = None,
        limit: int | None = None,
        max_sections: int | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        return service.summarize_graph(
            artifact_id=artifact_id,
            title=title,
            limit=limit,
            max_sections=max_sections,
            force=force,
        )

    @mcp.tool(
        name="rag_graph_stats",
        description="Count concepts, edges, mentions, summaries, and chunks (no secret values).",
    )
    def rag_graph_stats() -> dict[str, Any]:
        return service.graph_stats()

    @mcp.tool(
        name="rag_ingest_book",
        description="Extract, chunk, and embed a PDF or EPUB book into SQLite WAL.",
    )
    def rag_ingest_book(
        file_path: str,
        render_images: RenderImageMode = "auto",
        max_image_pages: int = 0,
        profile: str | None = None,
        force: bool = False,
        backfill_images: bool = False,
        ocr_scanned: bool = False,
    ) -> dict[str, Any]:
        result = service.ingest_book(
            Path(file_path),
            render_images=render_images,
            max_image_pages=None if max_image_pages <= 0 else max_image_pages,
            profile=profile,
            force=force,
            backfill_images=backfill_images,
            ocr_scanned=ocr_scanned,
        )
        return {"ok": True, "result": result.to_dict()}

    @mcp.tool(
        name="rag_resolve_xref",
        description="Resolve canonical artifact metadata and cross-app edges for an xref_id.",
    )
    def rag_resolve_xref(xref_id: str) -> dict[str, Any]:
        return service.resolve_xref(xref_id)

    @mcp.tool(
        name="rag_ingest_event",
        description=(
            "Handle a live Pentagram artifact event (.md, .canvas, .mmd, .drawio, .svg, "
            ".gaussboard, .srt/.vtt, or audio/video) without clobbering canonical files."
        ),
    )
    def rag_ingest_event(
        source_app: SourceApp,
        file_path: str,
        xref_id: str | None = None,
        event_type: str = "updated",
        force: bool = False,
        fts_only: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return service.ingest_event(
            source_app=source_app,
            file_path=Path(file_path),
            xref_id=xref_id,
            event_type=event_type,
            force=force,
            fts_only=fts_only,
            dry_run=dry_run,
        )

    @mcp.tool(
        name="rag_export_note",
        description="Create a new xref_id-linked reading hub Markdown note in Obsidian Nihon.",
    )
    def rag_export_note(book_xref_id: str, overwrite: bool = False) -> dict[str, Any]:
        return service.export_obsidian_reading_note(book_xref_id, overwrite=overwrite)

    @mcp.tool(
        name="rag_sync_vault",
        description="Incrementally scan and index supported files in the Obsidian vault.",
    )
    def rag_sync_vault(
        vault_path: str | None = None,
        limit: int | None = None,
        force: bool = False,
        fts_only: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return service.sync_vault(
            vault_path=Path(vault_path) if vault_path else None,
            limit=limit,
            force=force,
            fts_only=fts_only,
            dry_run=dry_run,
        )

    @mcp.tool(
        name="rag_ingest_anki",
        description="Pull and index Anki Desktop notes via AnkiConnect (:8765).",
    )
    def rag_ingest_anki(
        query: str = "deck:*",
        limit: int | None = None,
        force: bool = False,
        fts_only: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return service.ingest_anki(
            query=query,
            limit=limit,
            force=force,
            fts_only=fts_only,
            dry_run=dry_run,
        )

    @mcp.tool(
        name="rag_islamic_lookup",
        description=(
            "Search offline Islamic reference datasets under E:\\Books\\Islam\\_datasets "
            "(Kutub al-Sittah SQLite FTS5, Ibn Kathir EN/BN Tafsir, Hans Wehr/Lane/Arramooz "
            "lexicons, Hisn al-Muslim, Seerah, and Fiqh/Politics packs) without DB vector bloat."
        ),
    )
    def rag_islamic_lookup(
        query: str,
        scope: str = "all",
        lang: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        from rag_manager.islamic.lookup import islamic_lookup

        return islamic_lookup(query, scope=scope, lang=lang, limit=limit)

    @mcp.tool(
        name="rag_islamic_remote_search",
        description=(
            "Query live external Islamic APIs (Turath/Shamela classical library, HadeethEnc, "
            "IslamHouse) without storing massive corpora locally."
        ),
    )
    def rag_islamic_remote_search(
        query: str,
        source: str = "all",
        lang: str = "en",
        limit: int = 10,
    ) -> dict[str, Any]:
        from rag_manager.islamic.lookup import remote_islamic_search

        return remote_islamic_search(query, source=source, lang=lang, limit=limit)

    @mcp.tool(
        name="rag_kiwix_search",
        description=(
            "Search local Kiwix .zim archives (Wikipedia STEM, Stack Exchange) on demand "
            "without embedding into rag_manager.sqlite3."
        ),
    )
    def rag_kiwix_search(
        query: str,
        archive_filter: str | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        from rag_manager.kiwix import search_zims

        return search_zims(query, archive_filter=archive_filter, limit=limit)

    @mcp.tool(
        name="rag_kiwix_read",
        description="Read a specific article from a local Kiwix .zim archive as clean text.",
    )
    def rag_kiwix_read(
        archive_name: str,
        entry_path: str,
        max_chars: int = 12000,
    ) -> dict[str, Any]:
        from rag_manager.kiwix import read_zim_article

        return read_zim_article(archive_name, entry_path, max_chars=max_chars)

    return mcp
