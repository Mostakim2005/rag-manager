"""Shared headless KG pipeline controller for Web UI, REST API, and interactive CLI."""

from __future__ import annotations

import hashlib
import random
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import httpx

from rag_manager.graph import (
    LEARNING_RELATIONS,
    STRUCTURAL_PASS,
    _group_chunks_for_raptor,
    build_harness_prompt,
    detect_local_harnesses,
    is_mojibake_text,
)
from rag_manager.service import RagService

KgStageName = Literal["structural", "raptor", "summary_ontology", "auto"]
KgPipelineState = Literal[
    "idle", "running", "paused", "awaiting_verify", "completed", "failed", "cancelled"
]


class _KgCancelledError(RuntimeError):
    """Raised when the user cancels an active KG pipeline stage."""


class KgPipelineManager:
    """Thread-safe resumable KG pipeline runner with pause/resume and verification gates."""

    def __init__(self, service: RagService) -> None:
        self.service = service
        self._lock = threading.Lock()
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None

        self._state: KgPipelineState = "idle"
        self._stage: str = "idle"
        self._done: int = 0
        self._total: int = 0
        self._current_item: str = ""
        self._raptor_model: str = service.config.llm_raptor_model or service.config.llm_model
        self._ontology_model: str = service.config.llm_ontology_model or service.config.llm_model
        self._raptor_effort: str = service.config.llm_raptor_effort
        self._ontology_effort: str = service.config.llm_ontology_effort
        self._raptor_route: str = service.config.llm_raptor_route
        self._ontology_route: str = service.config.llm_ontology_route
        self._harness_cmd: str = service.config.harness_cmd
        self._pending_artifact_id: str | None = None
        self._pending_section_titles: list[str] | None = None
        self._pending_summary_ids: list[str] | None = None
        self._pending_title: str | None = None
        self._pending_limit: int | None = None
        self._pending_force: bool = False
        self._last_result: dict[str, Any] | None = None
        self._error: str | None = None
        self._updated_at: str = datetime.now(UTC).isoformat()

    def _touch(self) -> None:
        self._updated_at = datetime.now(UTC).isoformat()

    def _check_pause_or_cancel(self) -> None:
        while True:
            if self._cancel_event.is_set():
                raise _KgCancelledError("KG pipeline cancelled by user")
            if not self._pause_event.is_set():
                return
            with self._lock:
                if self._state == "running":
                    self._state = "paused"
                    self._touch()
            time.sleep(0.2)

    def list_proxy_models(self) -> dict[str, Any]:
        """Query CLIProxyAPI /v1/models (resolved from ecosystem-registry.json)."""
        base = self.service.config.llm_base_url.rstrip("/")
        url = f"{base}/models"
        headers: dict[str, str] = {}
        if self.service.config.llm_api_key:
            headers["Authorization"] = f"Bearer {self.service.config.llm_api_key}"
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(url, headers=headers)
                resp.raise_for_status()
                payload = resp.json()
            raw = payload.get("data", []) if isinstance(payload, dict) else []
            models = sorted(
                {str(item["id"]) for item in raw if isinstance(item, dict) and item.get("id")}
            )
            return {"reachable": True, "base_url": base, "models": models, "error": None}
        except Exception as exc:
            return {
                "reachable": False,
                "base_url": base,
                "models": [self.service.config.llm_model],
                "error": type(exc).__name__,
            }

    def server_manager_health(self) -> dict[str, Any]:
        """Probe Server Manager loopback URL (non-fatal)."""
        url = self.service.config.server_manager_url.rstrip("/")
        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(url)
                return {"reachable": resp.status_code < 500, "url": url}
        except Exception:
            return {"reachable": False, "url": url}

    def coverage_stats(self) -> dict[str, int]:
        """Read-only SQLite coverage counts across books, RAPTOR summaries, and ontology."""
        store = self.service.store
        if not store.db_path.exists():
            return {
                "books_total": 0,
                "books_with_raptor": 0,
                "summary_nodes_l0": 0,
                "summary_nodes_l1": 0,
                "concepts": 0,
                "concept_edges": 0,
                "ontology_summaries_done": 0,
            }
        with store.connect(read_only=True) as conn:
            books_total = int(
                conn.execute(
                    "SELECT COUNT(*) FROM artifacts WHERE source_app = 'books'"
                ).fetchone()[0]
            )
            has_sum = store._has_table(conn, "summary_nodes")
            books_raptor = (
                int(
                    conn.execute(
                        "SELECT COUNT(DISTINCT artifact_id) FROM summary_nodes"
                    ).fetchone()[0]
                )
                if has_sum
                else 0
            )
            l0 = (
                int(
                    conn.execute("SELECT COUNT(*) FROM summary_nodes WHERE level = 0").fetchone()[0]
                )
                if has_sum
                else 0
            )
            l1 = (
                int(
                    conn.execute("SELECT COUNT(*) FROM summary_nodes WHERE level = 1").fetchone()[0]
                )
                if has_sum
                else 0
            )
            has_con = store._has_table(conn, "concepts")
            concepts = (
                int(conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]) if has_con else 0
            )
            edges = (
                int(conn.execute("SELECT COUNT(*) FROM concept_edges").fetchone()[0])
                if store._has_table(conn, "concept_edges")
                else 0
            )
            onto_done = (
                int(
                    conn.execute(
                        "SELECT COUNT(*) FROM summary_extraction_state "
                        "WHERE pass_name = 'summary_ontology'"
                    ).fetchone()[0]
                )
                if store._has_table(conn, "summary_extraction_state")
                else 0
            )
            return {
                "books_total": books_total,
                "books_with_raptor": books_raptor,
                "summary_nodes_l0": l0,
                "summary_nodes_l1": l1,
                "concepts": concepts,
                "concept_edges": edges,
                "ontology_summaries_done": onto_done,
            }

    def status(self, *, include_probes: bool = True) -> dict[str, Any]:
        """Return full KG pipeline status snapshot + coverage + ecosystem probes."""
        with self._lock:
            snap: dict[str, Any] = {
                "ok": True,
                "state": self._state,
                "stage": self._stage,
                "done": self._done,
                "total": self._total,
                "current_item": self._current_item,
                "raptor_model": self._raptor_model,
                "ontology_model": self._ontology_model,
                "raptor_effort": self._raptor_effort,
                "ontology_effort": self._ontology_effort,
                "raptor_route": self._raptor_route,
                "ontology_route": self._ontology_route,
                "harness_cmd": self._harness_cmd,
                "last_result": self._last_result,
                "error": self._error,
                "updated_at": self._updated_at,
            }
        snap["coverage"] = self.coverage_stats()
        if include_probes:
            snap["cli_proxy"] = self.list_proxy_models()
            snap["server_manager"] = self.server_manager_health()
            snap["detected_harnesses"] = detect_local_harnesses()
        return snap

    def list_books(self) -> list[dict[str, Any]]:
        """List embedded books with their RAPTOR & Ontology completion counts."""
        store = self.service.store
        if not store.db_path.exists():
            return []
        with store.connect(read_only=True) as conn:
            has_sum = store._has_table(conn, "summary_nodes")
            has_st = store._has_table(conn, "summary_extraction_state")
            has_ces = store._has_table(conn, "concept_extraction_state")
            has_cluster_col = store._has_column(conn, "artifacts", "cluster")
            scope_cols = ", a.domain, a.cluster" if has_cluster_col else ""
            rows = conn.execute(
                f"""
                SELECT a.artifact_id, a.title{scope_cols},
                       SUM(CASE WHEN c.modality = 'text' THEN 1 ELSE 0 END) AS text_chunks
                FROM artifacts a
                LEFT JOIN chunks c ON c.artifact_id = a.artifact_id
                WHERE a.source_app = 'books'
                GROUP BY a.artifact_id
                ORDER BY a.title COLLATE NOCASE
                """
            ).fetchall()
            struct_arts: set[str] = set()
            if has_ces:
                for r in conn.execute(
                    """
                    SELECT DISTINCT c.artifact_id
                    FROM chunks c
                    JOIN concept_extraction_state s ON s.chunk_id = c.chunk_id
                    WHERE s.pass_name = 'structural'
                    """
                ).fetchall():
                    struct_arts.add(str(r["artifact_id"]))
            raptor_by_art: dict[str, int] = {}
            onto_by_art: dict[str, int] = {}
            if has_sum:
                for r in conn.execute(
                    "SELECT artifact_id, COUNT(*) AS cnt FROM summary_nodes "
                    "WHERE level = 0 GROUP BY artifact_id"
                ).fetchall():
                    raptor_by_art[str(r["artifact_id"])] = int(r["cnt"])
            if has_sum and has_st:
                for r in conn.execute(
                    """
                    SELECT s.artifact_id, COUNT(*) AS cnt
                    FROM summary_nodes s
                    JOIN summary_extraction_state st ON st.summary_id = s.summary_id
                    WHERE st.pass_name = 'summary_ontology'
                    GROUP BY s.artifact_id
                    """
                ).fetchall():
                    onto_by_art[str(r["artifact_id"])] = int(r["cnt"])
            sample_by_art: dict[str, list[str]] = {}
            for r in conn.execute(
                "SELECT artifact_id, text_content FROM chunks "
                "WHERE modality = 'text' AND chunk_index >= 15 AND chunk_index < 45"
            ).fetchall():
                sample_by_art.setdefault(str(r["artifact_id"]), []).append(str(r["text_content"]))
            for r in conn.execute(
                "SELECT artifact_id, text_content FROM chunks "
                "WHERE modality = 'text' AND chunk_index < 15"
            ).fetchall():
                aid_key = str(r["artifact_id"])
                if aid_key not in sample_by_art:
                    sample_by_art.setdefault(aid_key, []).append(str(r["text_content"]))
            out: list[dict[str, Any]] = []
            for r in rows:
                aid = str(r["artifact_id"])
                txt = int(r["text_chunks"] or 0)
                s0 = txt > 0
                s1 = aid in struct_arts
                raptor_n = raptor_by_art.get(aid, 0)
                onto_n = onto_by_art.get(aid, 0)
                s3 = raptor_n > 0
                s4 = onto_n > 0
                if not s0:
                    text_quality = "no_text"
                elif is_mojibake_text(" ".join(sample_by_art.get(aid, []))):
                    text_quality = "mojibake"
                else:
                    text_quality = "ok"
                if text_quality == "mojibake":
                    nxt = "needs_reextract_mojibake"
                elif text_quality == "no_text":
                    nxt = "needs_ocr_no_text"
                elif not s1:
                    nxt = "stage_1_structural"
                elif not s3:
                    nxt = "stage_3_raptor"
                elif not s4:
                    nxt = "stage_4_ontology"
                else:
                    nxt = "complete"
                out.append(
                    {
                        "artifact_id": aid,
                        "title": str(r["title"]),
                        "domain": str(r["domain"]) if has_cluster_col else "",
                        "cluster": str(r["cluster"]) if has_cluster_col else "general",
                        "text_chunks": txt,
                        "text_quality": text_quality,
                        "raptor_nodes": raptor_n,
                        "ontology_done": onto_n,
                        "stages": {
                            "s0_embedded": s0,
                            "s1_structural": s1,
                            "s2_reranker_ready": s0 and text_quality == "ok",
                            "s3_raptor": s3,
                            "s4_ontology": s4,
                            "s5_hipporag_ready": s1 or s4,
                        },
                        "next_stage": nxt,
                    }
                )
            return out

    def list_sections(self, artifact_id: str) -> dict[str, Any]:
        """List a book's RAPTOR section windows and existing summary_nodes for surgical picking."""
        store = self.service.store
        chunks = store.iter_graph_chunks(artifact_id=artifact_id, include_embeddings=False)
        existing_sums = store.get_summary_node_ids()
        onto_done = store.get_summary_extracted_hashes("summary_ontology")
        sections = _group_chunks_for_raptor(chunks, max_sections_per_book=80) if chunks else []
        section_rows = []
        for (aid, sec_title), items in sections:
            sec_id = f"sum_{hashlib.sha256(f'{aid}|{sec_title}'.encode()).hexdigest()[:16]}"
            section_rows.append(
                {
                    "section_title": sec_title,
                    "summary_id": sec_id,
                    "chunks": len(items),
                    "summarized": sec_id in existing_sums,
                    "ontologized": sec_id in onto_done,
                }
            )
        return {
            "ok": True,
            "artifact_id": artifact_id,
            "title": chunks[0].title if chunks else artifact_id,
            "sections": section_rows,
        }

    def build_prompt(
        self,
        *,
        stage: Literal["raptor", "summary_ontology"],
        artifact_id: str,
        section_titles: Sequence[str] | None = None,
        summary_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Generate a ready-to-paste prompt for an external agent harness."""
        return build_harness_prompt(
            self.service.store,
            stage=stage,
            artifact_id=artifact_id,
            section_titles=section_titles,
            summary_ids=summary_ids,
        )

    def verify_sample(
        self,
        stage: Literal["raptor", "summary_ontology"] = "raptor",
        *,
        sample_size: int = 5,
    ) -> dict[str, Any]:
        """Return a random sample and health metrics for interactive verification gates."""
        store = self.service.store
        k = max(1, min(sample_size, 25))
        if not store.db_path.exists():
            return {"ok": True, "stage": stage, "samples": [], "health": {}}

        with store.connect(read_only=True) as conn:
            if stage == "raptor":
                if not store._has_table(conn, "summary_nodes"):
                    return {"ok": True, "stage": stage, "samples": [], "health": {}}
                cols = {
                    str(r[1]) for r in conn.execute("PRAGMA table_info(summary_nodes)").fetchall()
                }
                model_sel = "s.model_name" if "model_name" in cols else "'' AS model_name"
                effort_sel = "s.effort" if "effort" in cols else "'' AS effort"
                rows = conn.execute(
                    f"""
                    SELECT s.summary_id, s.level, COALESCE(a.title, s.artifact_id) AS book_title,
                           s.title AS section_title, s.summary_text,
                           CASE WHEN s.embedding_blob IS NOT NULL THEN 1 ELSE 0 END AS has_emb,
                           {model_sel}, {effort_sel}
                    FROM summary_nodes s
                    LEFT JOIN artifacts a ON a.artifact_id = s.artifact_id
                    """
                ).fetchall()
                short_cnt = sum(1 for r in rows if len(str(r["summary_text"]).strip()) < 40)
                missing_emb = sum(1 for r in rows if not int(r["has_emb"]))
                picked = random.sample(rows, min(k, len(rows))) if rows else []
                return {
                    "ok": True,
                    "stage": "raptor",
                    "health": {
                        "total_nodes": len(rows),
                        "short_count": short_cnt,
                        "missing_embedding_count": missing_emb,
                    },
                    "samples": [
                        {
                            "summary_id": str(r["summary_id"]),
                            "level": int(r["level"]),
                            "book_title": str(r["book_title"]),
                            "section_title": str(r["section_title"]),
                            "model_name": str(r["model_name"] or ""),
                            "effort": str(r["effort"] or ""),
                            "snippet": str(r["summary_text"]).replace("\n", " ")[:320],
                            "chars": len(str(r["summary_text"])),
                            "has_embedding": bool(r["has_emb"]),
                        }
                        for r in picked
                    ],
                }

            # summary_ontology verification
            if not store._has_table(conn, "concept_edges"):
                return {"ok": True, "stage": stage, "samples": [], "health": {}}
            rows = conn.execute(
                """
                SELECT c1.name AS src, e.relation, c2.name AS dst, e.weight
                FROM concept_edges e
                JOIN concepts c1 ON c1.concept_id = e.from_concept_id
                JOIN concepts c2 ON c2.concept_id = e.to_concept_id
                WHERE e.relation NOT IN ('contains_section', 'card_front', 'wikilink')
                """
            ).fetchall()
            valid_set = set(LEARNING_RELATIONS)
            valid_cnt = sum(1 for r in rows if str(r["relation"]).upper() in valid_set)
            pct = round((100.0 * valid_cnt / len(rows)), 1) if rows else 0.0
            picked = random.sample(rows, min(k * 2, len(rows))) if rows else []
            return {
                "ok": True,
                "stage": "summary_ontology",
                "health": {
                    "total_non_structural_edges": len(rows),
                    "valid_ontology_edges": valid_cnt,
                    "valid_ontology_pct": pct,
                },
                "samples": [
                    {
                        "source": str(r["src"]),
                        "relation": str(r["relation"]),
                        "target": str(r["dst"]),
                        "weight": float(r["weight"]),
                        "valid": str(r["relation"]).upper() in valid_set,
                    }
                    for r in picked
                ],
            }

    def start(
        self,
        stage: KgStageName = "auto",
        *,
        artifact_id: str | None = None,
        section_titles: Sequence[str] | None = None,
        summary_ids: Sequence[str] | None = None,
        title: str | None = None,
        limit: int | None = None,
        raptor_model: str | None = None,
        ontology_model: str | None = None,
        raptor_effort: str | None = None,
        ontology_effort: str | None = None,
        raptor_route: str | None = None,
        ontology_route: str | None = None,
        harness_cmd: str | None = None,
        force: bool = False,
        auto_pause_for_verify: bool = True,
    ) -> dict[str, Any]:
        """Launch a KG pipeline stage in a background worker thread."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return {
                    "ok": False,
                    "error": "KG pipeline is already running",
                    "state": self._state,
                }
            if stage == "summary_ontology" and artifact_id:
                existing_l0 = self.service.store.iter_summary_nodes(
                    artifact_id=artifact_id, level=0, limit=1
                )
                if not existing_l0:
                    return {
                        "ok": False,
                        "error": (
                            "Stage 4 (Learning-Ontology) requires Stage 3 (RAPTOR) "
                            "first for this book."
                        ),
                        "state": self._state,
                    }
            if raptor_model:
                self._raptor_model = raptor_model.strip()
                self.service.config.llm_raptor_model = self._raptor_model
            if ontology_model:
                self._ontology_model = ontology_model.strip()
                self.service.config.llm_ontology_model = self._ontology_model
            if raptor_effort:
                self._raptor_effort = raptor_effort.strip().lower()
            if ontology_effort:
                self._ontology_effort = ontology_effort.strip().lower()
            if raptor_route:
                self._raptor_route = raptor_route.strip().lower()
            if ontology_route:
                self._ontology_route = ontology_route.strip().lower()
            if harness_cmd is not None and harness_cmd.strip():
                self._harness_cmd = harness_cmd.strip()
            self._pending_artifact_id = artifact_id
            self._pending_section_titles = list(section_titles) if section_titles else None
            self._pending_summary_ids = list(summary_ids) if summary_ids else None
            self._pending_title = title
            self._pending_limit = limit
            self._pending_force = force
            self._pause_event.clear()
            self._cancel_event.clear()
            self._state = "running"
            self._stage = stage
            self._done = 0
            self._total = 0
            self._current_item = ""
            self._error = None
            self._touch()

            self._worker = threading.Thread(
                target=self._run_worker,
                args=(stage, title, limit, force, auto_pause_for_verify),
                daemon=True,
            )
            self._worker.start()
        return self.status(include_probes=False)

    def _on_progress(self, done: int, total: int, item: str) -> None:
        self._check_pause_or_cancel()
        with self._lock:
            if self._state == "paused":
                self._state = "running"
            self._done = done
            self._total = total
            self._current_item = item
            self._touch()

    def _run_worker(
        self,
        stage: KgStageName,
        title: str | None,
        limit: int | None,
        force: bool,
        auto_pause_for_verify: bool,
    ) -> None:
        try:
            result: dict[str, Any] = {}
            if stage in ("structural", "auto"):
                with self._lock:
                    self._stage = "structural"
                    self._touch()
                result["structural"] = self.service.extract_graph(
                    passes=[STRUCTURAL_PASS],
                    title=title,
                    limit=limit,
                    force=force,
                    progress_cb=self._on_progress,
                )
                self._check_pause_or_cancel()

            if stage in ("raptor", "auto"):
                with self._lock:
                    self._stage = "raptor"
                    self._done = 0
                    self._total = 0
                    self._touch()
                result["raptor"] = self.service.summarize_graph(
                    artifact_id=self._pending_artifact_id,
                    title=title,
                    limit=limit,
                    force=force,
                    section_filter=self._pending_section_titles,
                    model_override=self._raptor_model,
                    effort_override=self._raptor_effort,
                    route_override=self._raptor_route,
                    harness_cmd_override=self._harness_cmd or None,
                    progress_cb=self._on_progress,
                )
                if stage == "auto" and auto_pause_for_verify:
                    with self._lock:
                        self._last_result = result
                        self._state = "awaiting_verify"
                        self._stage = "raptor"
                        self._touch()
                    return

            if stage == "summary_ontology" or (stage == "auto" and not auto_pause_for_verify):
                with self._lock:
                    self._stage = "summary_ontology"
                    self._done = 0
                    self._total = 0
                    self._touch()
                result["summary_ontology"] = self.service.extract_summary_ontology(
                    artifact_id=self._pending_artifact_id,
                    title=title,
                    limit=limit,
                    force=force,
                    summary_ids=self._pending_summary_ids,
                    model_override=self._ontology_model,
                    effort_override=self._ontology_effort,
                    route_override=self._ontology_route,
                    harness_cmd_override=self._harness_cmd or None,
                    progress_cb=self._on_progress,
                )

            with self._lock:
                self._last_result = result
                self._state = "completed"
                self._touch()
        except _KgCancelledError:
            with self._lock:
                self._state = "cancelled"
                self._touch()
        except Exception as exc:
            with self._lock:
                self._state = "failed"
                self._error = str(exc)[:300]
                self._touch()

    def pause(self) -> dict[str, Any]:
        self._pause_event.set()
        with self._lock:
            if self._state == "running":
                self._state = "paused"
                self._touch()
        return self.status(include_probes=False)

    def resume(self) -> dict[str, Any]:
        self._pause_event.clear()
        with self._lock:
            if self._state == "paused":
                self._state = "running"
                self._touch()
        return self.status(include_probes=False)

    def cancel(self) -> dict[str, Any]:
        self._cancel_event.set()
        self._pause_event.clear()
        return self.status(include_probes=False)

    def approve(self) -> dict[str, Any]:
        """Approve the Stage 3 RAPTOR verification gate and launch Stage 4 ontology."""
        with self._lock:
            if self._state != "awaiting_verify":
                return {
                    "ok": False,
                    "error": f"Cannot approve in state '{self._state}'",
                    "state": self._state,
                }
            title = self._pending_title
            limit = self._pending_limit
            force = self._pending_force
        return self.start(
            "summary_ontology",
            title=title,
            limit=limit,
            raptor_model=self._raptor_model,
            ontology_model=self._ontology_model,
            force=force,
            auto_pause_for_verify=False,
        )
