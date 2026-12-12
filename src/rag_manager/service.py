"""Shared headless service layer used by CLI, REST API, and Streamable MCP server."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_manager import __version__
from rag_manager.clusters import parse_cluster_filter, parse_domain_filter
from rag_manager.config import THERMAL_PROFILES, RagConfig
from rag_manager.connectors.anki import (
    AnkiConnectClient,
    extract_anki_note_artifact,
)
from rag_manager.connectors.books import RenderImageMode
from rag_manager.connectors.notes import extract_text_artifact
from rag_manager.connectors.pentagram import (
    extract_canvas_artifact,
    extract_drawio_artifact,
    extract_frontmatter_edges,
    extract_gaussboard_artifact,
    extract_subtitle_artifact,
    extract_svg_artifact,
)
from rag_manager.db import IndexStore
from rag_manager.embedder import OllamaMultimodalClient, OllamaUnavailableError
from rag_manager.graph import (
    LLM_PASS,
    STRUCTURAL_PASS,
    ConceptGraphExtractor,
    ExtractorConfig,
    SummarizerConfig,
    create_llm_client,
    extract_summary_ontology,
    personalized_pagerank,
    summarize_raptor,
)
from rag_manager.ingest.pipeline import IngestResult, ingest_book_file
from rag_manager.reranker import create_reranker
from rag_manager.transcribe import SUPPORTED_MEDIA_EXTENSIONS, transcribe_media_file
from rag_manager.xref import ArtifactPayload, SourceApp, slugify

SEARCH_MODES = ("hybrid", "graph", "associative", "summary", "semantic", "keyword")
GRAPH_PASSES = (STRUCTURAL_PASS, LLM_PASS)


class RagService:
    """Single-writer coordinator wrapping IndexStore, Ollama, and Pentagram connectors."""

    def __init__(
        self,
        config: RagConfig | None = None,
        *,
        store: IndexStore | None = None,
        embedder: OllamaMultimodalClient | None = None,
    ) -> None:
        self.config = config or RagConfig.from_environment()
        self.store = store or IndexStore(
            self.config.db_path,
            vector_backend=self.config.vector_backend,
            vector_ssd_threshold_chunks=self.config.vector_ssd_threshold_chunks,
        )
        self.embedder = embedder or OllamaMultimodalClient(
            base_url=self.config.ollama_url,
            model=self.config.primary_embedding_model,
            fallback_model=self.config.fallback_embedding_model,
            num_thread=self.config.embed_num_thread,
            delay_ms=self.config.embed_delay_ms,
            image_delay_ms=self.config.embed_image_delay_ms,
        )
        self._write_lock = threading.Lock()

    def close(self) -> None:
        """Release underlying HTTP client resources."""
        self.embedder.close()

    def health(self) -> dict[str, Any]:
        """Return Ollama + SQLite WAL index health snapshot."""
        ollama = self.embedder.health()
        db_stats = self.store.stats()
        ok = ollama.reachable and (ollama.primary_ready or ollama.fallback_ready)
        return {
            "ok": ok,
            "service": "rag-manager",
            "version": __version__,
            "ollama": ollama.to_dict(),
            "database": db_stats,
            "vector_backend": self.store.vector_backend_status(),
            "llm": self.config.llm_status(),
            "books_root": str(self.config.books_root) if self.config.books_root else None,
            "obsidian_vault": (
                str(self.config.obsidian_vault_path) if self.config.obsidian_vault_path else None
            ),
        }

    def stats(self) -> dict[str, Any]:
        """Return indexed artifacts, chunks, and modality counts."""
        return {"ok": True, "database": self.store.stats()}

    def backfill_clusters(self, *, dry_run: bool = False) -> dict[str, Any]:
        """Backfill domain, subfolder, and cluster columns across indexed artifacts."""
        with self._write_lock:
            return self.store.backfill_artifact_clusters(
                books_root=self.config.books_root, dry_run=dry_run
            )

    def profiles(self) -> dict[str, Any]:
        """List available thermal pacing profiles and active default."""
        return {
            "ok": True,
            "default_profile": self.config.thermal_profile,
            "profiles": {name: prof.to_dict() for name, prof in THERMAL_PROFILES.items()},
        }

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        title: str | None = None,
        modality: str | None = None,
        cluster: str | None = None,
        domain: str | None = None,
        fts_only: bool = False,
        mode: str = "hybrid",
        rerank: bool | None = None,
    ) -> dict[str, Any]:
        """Run FTS5/vector RRF search fused with graph, associative, or summary context.

        ``hybrid`` keeps the original ranking and adds graph/PPR enrichment; ``graph``
        restricts candidates to concept-grounded chunks; ``associative`` uses HippoRAG
        Personalized PageRank; ``summary`` ranks RAPTOR summary nodes. ``semantic`` and
        ``keyword`` remain as legacy vector-only/FTS-only aliases. Optional ``cluster``
        (``academic``, ``cognition``, ``general``, comma-separated, or ``all``) and
        ``domain`` filter results cleanly across vectors, FTS5, and concept graph paths.
        """
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query cannot be empty")
        requested = mode.strip().lower()
        if requested not in SEARCH_MODES:
            raise ValueError(f"Unknown search mode '{mode}' (expected: {', '.join(SEARCH_MODES)})")
        allowed_clusters = parse_cluster_filter(cluster)
        allowed_domains = parse_domain_filter(domain)
        effective = "keyword" if (fts_only and requested == "hybrid") else requested

        q_vec: list[float] | None = None
        include_vector = effective not in ("keyword",) and not fts_only
        if include_vector:
            try:
                q_vec = self.embedder.embed_text(cleaned, is_query=True)
            except OllamaUnavailableError:
                q_vec = None
                include_vector = False
        include_fts = effective != "semantic" or fts_only
        if not include_vector and effective in ("semantic",):
            include_fts = True

        result_mode = {
            "hybrid": "hybrid_rrf",
            "graph": "graph_rrf",
            "associative": "associative_ppr",
            "summary": "summary_raptor",
            "semantic": "vector_only",
            "keyword": "fts5_only",
        }[effective]
        if not include_vector and effective not in ("hybrid", "keyword"):
            result_mode = f"{effective}_fts_fallback"
        elif not include_vector and effective == "hybrid":
            result_mode = "fts5_fallback"

        graph = None
        associative: list[dict[str, Any]] = []
        summaries: list[dict[str, Any]] = []
        chunk_filter: list[str] | None = None
        if effective in ("graph", "associative", "summary"):
            graph = self.store.graph_context(
                cleaned,
                max_hops=2 if effective == "associative" else 1,
                clusters=allowed_clusters,
                domains=allowed_domains,
            )
        if effective == "graph":
            chunk_filter = list(graph.chunk_ids) if graph else []
        elif effective == "associative":
            names, edges = self.store.concept_graph_data(
                clusters=allowed_clusters,
                domains=allowed_domains,
            )
            seeds = self.store.concept_seed_ids(
                cleaned,
                limit=8,
                clusters=allowed_clusters,
                domains=allowed_domains,
            )
            associative = personalized_pagerank(names, edges, seeds, top_k=max(top_k, 8))
            chunk_filter = self.store.chunk_ids_for_concepts(
                [item["concept_id"] for item in associative],
                clusters=allowed_clusters,
                domains=allowed_domains,
            )
        elif effective == "summary":
            summaries = self.store.summary_context(
                cleaned,
                q_vec,
                top_k=top_k,
                clusters=allowed_clusters,
                domains=allowed_domains,
            )
            chunk_filter = self.store.chunk_ids_for_artifacts(
                {item["artifact_id"] for item in summaries}
            )

        use_reranker = self.config.reranker_enabled if rerank is None else rerank
        candidate_k = max(top_k, self.config.reranker_top_n) if use_reranker else top_k
        hits = self.store.hybrid_search_rrf(
            cleaned,
            q_vec,
            top_k=candidate_k,
            title_filter=title,
            modality=modality,
            chunk_id_filter=chunk_filter,
            clusters=allowed_clusters,
            domains=allowed_domains,
            include_fts=include_fts,
            include_vector=include_vector,
        )
        reranked = False
        if use_reranker and hits:
            reranker = create_reranker(self.config)
            if reranker is not None:
                hits = reranker.rerank(cleaned, hits, top_k=top_k)
                reranked = True
            else:
                hits = hits[:top_k]
        else:
            hits = hits[:top_k]
        payload: dict[str, Any] = {
            "ok": True,
            "mode": result_mode,
            "query": cleaned,
            "cluster": ",".join(allowed_clusters) if allowed_clusters else "all",
            "domain": domain,
            "count": len(hits),
            "reranked": reranked,
            "hits": [h.to_dict() for h in hits],
        }
        if graph is not None:
            payload["graph_context"] = graph.to_dict()
        if associative:
            payload["associative_concepts"] = associative
        if summaries:
            payload["summaries"] = summaries
        if effective == "hybrid":
            enrichment = self.store.graph_context(
                cleaned,
                max_concepts=12,
                max_hops=1,
                max_chunks=50,
                clusters=allowed_clusters,
                domains=allowed_domains,
            )
            if enrichment:
                payload["graph_context"] = enrichment.to_dict()
            names, edges = self.store.concept_graph_data(
                clusters=allowed_clusters,
                domains=allowed_domains,
            )
            payload["associative_concepts"] = personalized_pagerank(
                names,
                edges,
                self.store.concept_seed_ids(
                    cleaned,
                    limit=6,
                    clusters=allowed_clusters,
                    domains=allowed_domains,
                ),
                top_k=5,
            )
        return payload

    def extract_graph(
        self,
        *,
        passes: Sequence[str] = GRAPH_PASSES,
        title: str | None = None,
        xref_id: str | None = None,
        artifact_id: str | None = None,
        limit: int | None = None,
        force: bool = False,
        batch_size: int | None = None,
        use_llm: bool = False,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Extract concepts from already-embedded chunks under the single-writer lock."""
        selected = list(passes)
        if use_llm and LLM_PASS not in selected:
            selected.append(LLM_PASS)
        llm_client = (
            create_llm_client(self.config, model_override=self.config.llm_ontology_model or None)
            if LLM_PASS in selected
            else None
        )
        try:
            extractor = ConceptGraphExtractor(
                self.store,
                llm_client=llm_client,
                config=ExtractorConfig(
                    batch_size=max(1, int(batch_size or self.config.embed_batch_size * 8))
                ),
            )
            with self._write_lock:
                return extractor.extract(
                    passes=selected,
                    title=title,
                    xref_id=xref_id,
                    artifact_id=artifact_id,
                    limit=limit,
                    force=force,
                    progress_cb=progress_cb,
                )
        finally:
            if llm_client is not None:
                llm_client.close()

    def summarize_graph(
        self,
        *,
        artifact_id: str | None = None,
        title: str | None = None,
        limit: int | None = None,
        force: bool = False,
        max_sections: int | None = None,
        section_filter: Sequence[str] | None = None,
        model_override: str | None = None,
        effort_override: str | None = None,
        route_override: str | None = None,
        harness_cmd_override: str | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Build RAPTOR Section -> Book -> Concept summary nodes via cloud LLM or harness CLI."""
        llm_client = create_llm_client(
            self.config,
            model_override=model_override or self.config.llm_raptor_model or None,
            effort_override=effort_override or self.config.llm_raptor_effort,
            route_override=route_override or self.config.llm_raptor_route,
            harness_cmd_override=harness_cmd_override,
        )
        try:
            config = (
                SummarizerConfig(max_sections=max(1, max_sections))
                if max_sections
                else SummarizerConfig()
            )
            with self._write_lock:
                return summarize_raptor(
                    self.store,
                    llm_client,
                    artifact_id=artifact_id,
                    title=title,
                    limit=limit,
                    force=force,
                    config=config,
                    section_filter=section_filter,
                    progress_cb=progress_cb,
                )
        finally:
            llm_client.close()

    def extract_summary_ontology(
        self,
        *,
        artifact_id: str | None = None,
        title: str | None = None,
        level: int | None = 0,
        limit: int | None = None,
        force: bool = False,
        batch_size: int = 16,
        strict_relations: bool = True,
        summary_ids: Sequence[str] | None = None,
        model_override: str | None = None,
        effort_override: str | None = None,
        route_override: str | None = None,
        harness_cmd_override: str | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Extract strict Learning-Ontology edges from RAPTOR summary nodes (Summary-First KG)."""
        llm_client = create_llm_client(
            self.config,
            model_override=model_override or self.config.llm_ontology_model or None,
            effort_override=effort_override or self.config.llm_ontology_effort,
            route_override=route_override or self.config.llm_ontology_route,
            harness_cmd_override=harness_cmd_override,
        )
        try:
            with self._write_lock:
                return extract_summary_ontology(
                    self.store,
                    llm_client,
                    artifact_id=artifact_id,
                    title=title,
                    level=level,
                    limit=limit,
                    force=force,
                    batch_size=batch_size,
                    strict_relations=strict_relations,
                    summary_ids=summary_ids,
                    progress_cb=progress_cb,
                )
        finally:
            llm_client.close()

    def graph_stats(self) -> dict[str, Any]:
        """Return concept-graph counts and the non-secret cloud LLM endpoint status."""
        return {
            "ok": True,
            "graph": self.store.graph_stats(),
            "llm": self.config.llm_status(),
        }

    def ingest_book(
        self,
        file_path: Path,
        *,
        render_images: RenderImageMode = "auto",
        max_image_pages: int | None = None,
        max_pages: int | None = None,
        profile: str | None = None,
        force: bool = False,
        backfill_images: bool = False,
        ocr_scanned: bool = False,
        progress_cb: Callable[[int, int, str], None] | None = None,
        pause_event: threading.Event | None = None,
        cancel_event: threading.Event | None = None,
    ) -> IngestResult:
        """Ingest or skip a PDF/EPUB book under the single-writer lock."""
        with self._write_lock:
            if profile is not None:
                result = ingest_book_file(
                    file_path,
                    store=self.store,
                    embedder=self.embedder,
                    cache_dir=self.config.cache_dir,
                    render_images=render_images,
                    max_image_pages=max_image_pages,
                    max_pages=max_pages,
                    profile=profile,
                    force=force,
                    backfill_images=backfill_images,
                    ocr_scanned=ocr_scanned,
                    progress_cb=progress_cb,
                    pause_event=pause_event,
                    cancel_event=cancel_event,
                )
            else:
                result = ingest_book_file(
                    file_path,
                    store=self.store,
                    embedder=self.embedder,
                    cache_dir=self.config.cache_dir,
                    render_images=render_images,
                    max_image_pages=max_image_pages,
                    max_pages=max_pages,
                    profile=self.config.thermal_profile,
                    batch_size=self.config.embed_batch_size,
                    delay_ms=self.embedder.delay_ms,
                    image_delay_ms=self.embedder.image_delay_ms,
                    force=force,
                    backfill_images=backfill_images,
                    ocr_scanned=ocr_scanned,
                    progress_cb=progress_cb,
                    pause_event=pause_event,
                    cancel_event=cancel_event,
                )
            if result.status == "indexed" and result.artifact_id:
                ConceptGraphExtractor(self.store).extract(
                    passes=[STRUCTURAL_PASS],
                    artifact_id=result.artifact_id,
                )
            return result

    def _extract_event_payload(
        self,
        resolved: Path,
        *,
        source_app: SourceApp,
        xref_id: str | None = None,
    ) -> ArtifactPayload:
        suffix = resolved.suffix.lower()
        vault_root = self.config.obsidian_vault_path
        vault_name = vault_root.name if vault_root is not None else "Nihon"
        if suffix in (".md", ".markdown", ".mmd", ".mermaid", ".txt"):
            return extract_text_artifact(
                resolved,
                source_app=source_app,
                vault_root=vault_root,
                vault_name=vault_name,
                xref_override=xref_id,
            )
        if suffix == ".canvas":
            return extract_canvas_artifact(
                resolved,
                vault_root=vault_root,
                vault_name=vault_name,
                xref_override=xref_id,
            )
        if suffix == ".drawio":
            return extract_drawio_artifact(resolved, xref_override=xref_id)
        if suffix == ".svg":
            svg_source: SourceApp = "mermaid-manager" if source_app == "obsidian" else source_app
            return extract_svg_artifact(resolved, source_app=svg_source, xref_override=xref_id)
        if suffix == ".gaussboard":
            return extract_gaussboard_artifact(resolved, xref_override=xref_id)
        if suffix in (".srt", ".vtt"):
            return extract_subtitle_artifact(
                resolved,
                source_app=source_app,
                xref_override=xref_id,
            )
        raise ValueError(f"Unsupported event artifact extension: {resolved.suffix}")

    def _index_payload(
        self,
        payload: ArtifactPayload,
        *,
        force: bool = False,
        fts_only: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if dry_run:
            return {
                "ok": True,
                "status": "dry_run",
                "xref_id": payload.xref_id,
                "source_app": payload.source_app,
                "source_uri": payload.source_uri,
                "chunks": len(payload.chunks),
            }
        with self._write_lock:
            if (
                not force
                and self.store.get_artifact_hash(payload.source_uri) == payload.content_hash
            ):
                return {
                    "ok": True,
                    "status": "skipped_unchanged",
                    "xref_id": payload.xref_id,
                    "source_uri": payload.source_uri,
                }
            if fts_only:
                embeddings: list[list[float]] = [[] for _ in payload.chunks]
                model_used = ""
            else:
                embeddings = [
                    self.embedder.embed_text(chunk.text_content, is_query=False)
                    for chunk in payload.chunks
                ]
                model_used = self.embedder.model
            artifact_id = self.store.upsert_artifact(
                payload,
                embeddings=embeddings,
                embedding_model=model_used,
            )
            linked_edges = 0
            fm = payload.metadata.get("frontmatter", {})
            if isinstance(fm, dict):
                for target_xref, relation in extract_frontmatter_edges(fm):
                    self.store.upsert_xref_edge(
                        payload.xref_id,
                        target_xref,
                        relation,
                        payload.source_app,
                    )
                    linked_edges += 1
        ConceptGraphExtractor(self.store).extract(
            passes=[STRUCTURAL_PASS],
            artifact_id=artifact_id,
        )
        return {
            "ok": True,
            "status": "indexed",
            "artifact_id": artifact_id,
            "xref_id": payload.xref_id,
            "source_uri": payload.source_uri,
            "chunks": len(payload.chunks),
            "linked_edges": linked_edges,
        }

    def ingest_event(
        self,
        *,
        source_app: SourceApp,
        file_path: Path,
        xref_id: str | None = None,
        event_type: str = "updated",
        force: bool = False,
        fts_only: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Handle live canonical-owner change events from Pentagram apps."""
        resolved = file_path.resolve()
        if event_type == "deleted":
            if dry_run:
                return {"ok": True, "status": "dry_run_delete", "path": str(resolved)}
            with self._write_lock:
                removed = self.store.delete_artifact_by_source(
                    resolved.as_uri(),
                    file_path=resolved,
                )
            return {
                "ok": True,
                "status": "deleted" if removed else "not_found",
                "path": str(resolved),
            }

        if not resolved.is_file():
            raise FileNotFoundError(f"Artifact file not found: {resolved}")

        suffix = resolved.suffix.lower()
        if suffix in (".pdf", ".epub"):
            if dry_run:
                return {"ok": True, "status": "dry_run", "path": str(resolved), "kind": "book"}
            res = self.ingest_book(resolved, force=force)
            return {"ok": True, "result": res.to_dict()}

        if suffix in SUPPORTED_MEDIA_EXTENSIONS:
            return self.ingest_media(
                resolved,
                source_app=source_app,
                xref_id=xref_id,
                force=force,
                fts_only=fts_only,
                dry_run=dry_run,
            )

        payload = self._extract_event_payload(
            resolved,
            source_app=source_app,
            xref_id=xref_id,
        )
        return self._index_payload(payload, force=force, fts_only=fts_only, dry_run=dry_run)

    def sync_vault(
        self,
        *,
        vault_path: Path | None = None,
        limit: int | None = None,
        force: bool = False,
        fts_only: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Incrementally index supported Pentagram files in the Obsidian vault (read-only)."""
        root = vault_path or self.config.obsidian_vault_path
        if root is None or not root.is_dir():
            raise ValueError(f"Obsidian vault directory not found: {root}")

        skip_dirs = {".obsidian", ".trash", ".git", "node_modules", "__pycache__"}
        supported = {
            ".md",
            ".markdown",
            ".canvas",
            ".mmd",
            ".mermaid",
            ".drawio",
            ".svg",
            ".srt",
            ".vtt",
        }
        candidates: list[Path] = []
        for path in sorted(root.rglob("*")):
            if any(part in skip_dirs for part in path.parts):
                continue
            if path.is_file() and path.suffix.lower() in supported:
                candidates.append(path)
                if limit is not None and limit > 0 and len(candidates) >= limit:
                    break

        indexed = 0
        skipped = 0
        errors = 0
        for item in candidates:
            src: SourceApp = (
                "mermaid-manager"
                if item.suffix.lower() in {".mmd", ".mermaid", ".drawio", ".svg"}
                else "obsidian"
            )
            try:
                res = self.ingest_event(
                    source_app=src,
                    file_path=item,
                    force=force,
                    fts_only=fts_only,
                    dry_run=dry_run,
                )
                if res.get("status") == "indexed":
                    indexed += 1
                elif res.get("status") == "skipped_unchanged":
                    skipped += 1
            except Exception:
                errors += 1

        return {
            "ok": True,
            "vault_path": str(root),
            "scanned": len(candidates),
            "indexed": indexed,
            "skipped": skipped,
            "errors": errors,
            "dry_run": dry_run,
        }

    def ingest_media(
        self,
        media_path: Path,
        *,
        source_app: SourceApp = "gaussboard",
        xref_id: str | None = None,
        language: str | None = None,
        api_key: str | None = None,
        force: bool = False,
        fts_only: bool = False,
        dry_run: bool = False,
        http_client: Any | None = None,
    ) -> dict[str, Any]:
        """Transcribe audio/video via Groq Whisper v3 and index timestamped chunks."""
        resolved = media_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Media file not found: {resolved}")
        if resolved.suffix.lower() not in SUPPORTED_MEDIA_EXTENSIONS:
            raise ValueError(f"Unsupported media extension: {resolved.suffix}")
        if dry_run:
            return {
                "ok": True,
                "status": "dry_run",
                "file_path": str(resolved),
                "size_bytes": resolved.stat().st_size,
            }
        payload = transcribe_media_file(
            resolved,
            api_key=api_key,
            source_app=source_app,
            xref_override=xref_id,
            language=language,
            client=http_client,
        )
        return self._index_payload(payload, force=force, fts_only=fts_only, dry_run=False)

    def resolve_xref(self, xref_id: str) -> dict[str, Any]:
        """Resolve canonical artifact metadata and linked cross-references."""
        return {"ok": True, **self.store.resolve_xref(xref_id)}

    def export_obsidian_reading_note(
        self,
        book_xref_id: str,
        *,
        vault_path: Path | None = None,
        subfolder: str = "Studies/Reading Notes",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Create a brand-new xref_id-linked reading hub note in Obsidian Nihon vault."""
        target_vault = vault_path or self.config.obsidian_vault_path
        if target_vault is None:
            raise ValueError("Obsidian vaultPath is not configured in ecosystem-registry.json")

        resolved_info = self.store.resolve_xref(book_xref_id)
        artifacts = resolved_info.get("artifacts", [])
        if not artifacts:
            raise ValueError(f"No indexed artifact found for xref_id '{book_xref_id}'")
        book = artifacts[0]
        title = str(book["title"])
        author = str(book["author"])
        source_uri = str(book["source_uri"])
        file_path = str(book["file_path"])
        safe_md_uri = source_uri.replace("(", "%28").replace(")", "%29")

        note_dir = target_vault / subfolder
        note_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = "".join(ch for ch in title if ch not in r'<>:"/\|?*').strip() or "Reading Hub"
        note_path = note_dir / f"{safe_stem} - Reading Hub.md"
        if note_path.exists() and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing Obsidian note (Trap 3): {note_path}"
            )

        note_xref_id = f"xref_note_{slugify(safe_stem, max_len=36)}"
        now_iso = datetime.now(UTC).astimezone().isoformat(timespec="seconds")
        rel_vault_path = note_path.relative_to(target_vault).as_posix()
        obsidian_uri = (
            f"obsidian://open?vault={target_vault.name}&file={rel_vault_path.replace(' ', '%20')}"
        )

        # Pull a few representative chunks for the reading overview
        search_res = self.search(title, top_k=5, title=title, fts_only=True)
        sample_pages = sorted(
            {int(h["page_number"]) for h in search_res["hits"] if h.get("page_number") is not None}
        )
        pages_line = ", ".join(str(p) for p in sample_pages) if sample_pages else "1+"

        md_lines = [
            "---",
            f'title: "{title} — Reading Hub"',
            f"date: {datetime.now().strftime('%Y-%m-%d')}",
            f"updated_at: {now_iso}",
            f'xref_id: "{note_xref_id}"',
            "source_app: obsidian",
            f'source_uri: "{obsidian_uri}"',
            f'book_xref_id: "{book_xref_id}"',
            f'book_uri: "{source_uri}"',
            "tags: [reading-hub, rag-manager, alexandria]",
            "---",
            "",
            f"# {title} — Reading Hub",
            "",
            f"* **Author:** {author}",
            f"* **Canonical Book File:** [{Path(file_path).name}]({safe_md_uri})",
            f"* **Book `xref_id`:** `{book_xref_id}`",
            f"* **Indexed Chunks:** `{book.get('chunk_count', 0)}` (Sample pages: {pages_line})",
            "",
            "## Study Questions & Key Concepts",
            "",
            (
                f"Query this book via `RAG Manager` (`http://127.0.0.1:27130` or "
                f'`rag-manager search --title "{title}"`):'
            ),
            "",
            "```bash",
            f'uv run rag-manager search "core concepts" --title "{title}" --json',
            "```",
            "",
            "<!-- xref:block:notes -->",
            "## Personal Reading Notes",
            "",
            (
                "- *(Add your own Obsidian notes, GaussBoard `gaussboard://` links, "
                "and Anki card IDs here.)*"
            ),
            "",
        ]
        note_path.write_text("\n".join(md_lines), encoding="utf-8")

        event_res = self.ingest_event(
            source_app="obsidian",
            file_path=note_path,
            xref_id=note_xref_id,
            event_type="created",
            force=True,
        )
        return {
            "ok": True,
            "note_path": str(note_path),
            "note_xref_id": note_xref_id,
            "book_xref_id": book_xref_id,
            "obsidian_uri": obsidian_uri,
            "indexed": event_res,
        }

    def ingest_anki(
        self,
        *,
        query: str = "deck:*",
        limit: int | None = None,
        force: bool = False,
        fts_only: bool = False,
        dry_run: bool = False,
        anki_client: AnkiConnectClient | None = None,
    ) -> dict[str, Any]:
        """Pull Anki notes via AnkiConnect (:8765), index chunks, and link xref edges."""
        client = anki_client or AnkiConnectClient(base_url=self.config.anki_connect_url)
        note_ids = client.find_notes(query)
        if limit is not None and limit > 0:
            note_ids = note_ids[:limit]
        if dry_run:
            return {
                "ok": True,
                "status": "dry_run",
                "query": query,
                "total_notes": len(note_ids),
            }

        indexed = 0
        skipped = 0
        linked_edges = 0
        batch_size = 50
        for start in range(0, len(note_ids), batch_size):
            batch = client.notes_info(note_ids[start : start + batch_size])
            for note_info in batch:
                if "noteId" not in note_info:
                    continue
                payload = extract_anki_note_artifact(note_info)
                with self._write_lock:
                    if (
                        not force
                        and self.store.get_artifact_hash(payload.source_uri) == payload.content_hash
                    ):
                        skipped += 1
                        continue
                    embeddings: list[list[float]] = [[] for _ in payload.chunks]
                    model_used = ""
                    if not fts_only:
                        try:
                            embeddings = [
                                self.embedder.embed_text(chunk.text_content, is_query=False)
                                for chunk in payload.chunks
                            ]
                            model_used = self.embedder.model
                        except OllamaUnavailableError:
                            embeddings = [[] for _ in payload.chunks]
                            model_used = ""
                    self.store.upsert_artifact(
                        payload,
                        embeddings=embeddings,
                        embedding_model=model_used,
                    )
                    linked_xref = str(payload.metadata.get("linked_xref_id") or "").strip()
                    if linked_xref:
                        self.store.upsert_xref_edge(
                            payload.xref_id,
                            linked_xref,
                            "card_for_note",
                            "anki",
                        )
                        linked_edges += 1
                    indexed += 1

        return {
            "ok": True,
            "query": query,
            "total_notes": len(note_ids),
            "indexed": indexed,
            "skipped": skipped,
            "linked_edges": linked_edges,
        }
