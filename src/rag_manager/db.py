"""Single-writer SQLite WAL store combining FTS5 lexical search, vectors, and RRF."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import unicodedata
import uuid
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from rag_manager.clusters import infer_artifact_classification
from rag_manager.config import VectorBackendMode
from rag_manager.xref import (
    ArtifactPayload,
    make_deeptutor_xref_id,
    normalize_deeptutor_uri,
    parse_deeptutor_uri,
    resolve_deeptutor_reference,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    xref_id TEXT NOT NULL,
    source_app TEXT NOT NULL,
    source_uri TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    file_path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    domain TEXT NOT NULL DEFAULT '',
    subfolder TEXT NOT NULL DEFAULT '',
    cluster TEXT NOT NULL DEFAULT 'general',
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_artifacts_xref ON artifacts(xref_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_cluster ON artifacts(cluster);
CREATE INDEX IF NOT EXISTS idx_artifacts_domain ON artifacts(domain);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    modality TEXT NOT NULL,
    page_number INTEGER,
    chapter TEXT,
    text_content TEXT NOT NULL,
    image_path TEXT,
    embedding_model TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    embedding_blob BLOB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_artifact ON chunks(artifact_id);
CREATE INDEX IF NOT EXISTS idx_chunks_modality ON chunks(modality);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    artifact_id UNINDEXED,
    title,
    chapter,
    text_content,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS xref_edges (
    from_xref_id TEXT NOT NULL,
    to_xref_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    source_app TEXT NOT NULL,
    PRIMARY KEY (from_xref_id, to_xref_id, relation)
);

-- LightRAG-style concept layer (Tier 3). Artifact-level links stay in xref_edges.
CREATE TABLE IF NOT EXISTS concepts (
    concept_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    type TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    embedding_blob BLOB
);

CREATE INDEX IF NOT EXISTS idx_concepts_name ON concepts(name);

CREATE TABLE IF NOT EXISTS concept_edges (
    from_concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
    to_concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
    relation TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    source_chunk_id TEXT,
    PRIMARY KEY (from_concept_id, to_concept_id, relation)
);

CREATE INDEX IF NOT EXISTS idx_concept_edges_from ON concept_edges(from_concept_id);
CREATE INDEX IF NOT EXISTS idx_concept_edges_to ON concept_edges(to_concept_id);

CREATE TABLE IF NOT EXISTS concept_mentions (
    concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id) ON DELETE CASCADE,
    xref_id TEXT NOT NULL,
    PRIMARY KEY (concept_id, chunk_id)
);

CREATE INDEX IF NOT EXISTS idx_concept_mentions_chunk ON concept_mentions(chunk_id);
CREATE INDEX IF NOT EXISTS idx_concept_mentions_artifact ON concept_mentions(artifact_id);
CREATE INDEX IF NOT EXISTS idx_concept_mentions_xref ON concept_mentions(xref_id);

-- Resumability ledger: a chunk is re-extracted only when its SHA-256 changes.
CREATE TABLE IF NOT EXISTS concept_extraction_state (
    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    pass_name TEXT NOT NULL,
    extracted_at TEXT NOT NULL,
    PRIMARY KEY (chunk_id, pass_name)
);

-- Optional RAPTOR bottom-up tree: Section -> Chapter -> Concept summaries.
CREATE TABLE IF NOT EXISTS summary_nodes (
    summary_id TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id) ON DELETE CASCADE,
    level INTEGER NOT NULL,
    parent_id TEXT REFERENCES summary_nodes(summary_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    summary_text TEXT NOT NULL,
    embedding_blob BLOB
);

CREATE INDEX IF NOT EXISTS idx_summary_nodes_artifact ON summary_nodes(artifact_id, level);
CREATE INDEX IF NOT EXISTS idx_summary_nodes_parent ON summary_nodes(parent_id);

-- Resumability ledger for Summary-First ontology passes over summary_nodes.
CREATE TABLE IF NOT EXISTS summary_extraction_state (
    summary_id TEXT NOT NULL REFERENCES summary_nodes(summary_id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    pass_name TEXT NOT NULL,
    extracted_at TEXT NOT NULL,
    PRIMARY KEY (summary_id, pass_name)
);
"""


def _normalize_vector(vec: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def _is_fts_token_char(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", "-") or unicodedata.category(ch).startswith("M")


def _sanitize_fts_query(query: str) -> str:
    """Turn arbitrary natural-language input into a safe FTS5 OR query."""
    tokens = [
        "".join(ch for ch in part if _is_fts_token_char(ch)) for part in query.strip().split()
    ]
    clean = [f'"{tok}"' for tok in tokens if len(tok) >= 2]
    if not clean:
        clean = [f'"{tok}"' for tok in tokens if tok]
    return " OR ".join(clean)


@dataclass(slots=True)
class SearchHit:
    """Single ranked search result returned by hybrid RRF search."""

    chunk_id: str
    artifact_id: str
    xref_id: str
    title: str
    author: str
    source_app: str
    source_uri: str
    file_path: str
    modality: str
    page_number: int | None
    chapter: str | None
    text_content: str
    image_path: str | None
    rrf_score: float
    fts_rank: int | None
    vector_rank: int | None
    cosine_similarity: float | None
    domain: str = ""
    cluster: str = "general"

    def to_dict(self) -> dict[str, Any]:
        """Serialize hit into JSON-safe dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "artifact_id": self.artifact_id,
            "xref_id": self.xref_id,
            "title": self.title,
            "author": self.author,
            "source_app": self.source_app,
            "source_uri": self.source_uri,
            "file_path": self.file_path,
            "domain": self.domain,
            "cluster": self.cluster,
            "modality": self.modality,
            "page_number": self.page_number,
            "chapter": self.chapter,
            "text_content": self.text_content,
            # Consumer aliases: DeepTutor's RagManagerPipeline reads text/source/uri/score.
            "text": self.text_content,
            "content": self.text_content,
            "source": self.title,
            "uri": self.source_uri,
            "score": round(self.rrf_score, 6),
            "image_path": self.image_path,
            "rrf_score": round(self.rrf_score, 6),
            "fts_rank": self.fts_rank,
            "vector_rank": self.vector_rank,
            "cosine_similarity": (
                round(self.cosine_similarity, 6) if self.cosine_similarity is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class GraphChunk:
    """An already-embedded text chunk fed to the concept extractor (never re-reads source files)."""

    chunk_id: str
    artifact_id: str
    xref_id: str
    title: str
    chapter: str | None
    text_content: str
    content_hash: str
    embedding: list[float] | None = None


@dataclass(frozen=True, slots=True)
class ConceptRecord:
    """Write payload for one concept row."""

    concept_id: str
    name: str
    type: str
    summary: str = ""
    embedding_blob: bytes | None = None


@dataclass(frozen=True, slots=True)
class ConceptEdgeRecord:
    """Write payload for one directed concept relation."""

    from_concept_id: str
    to_concept_id: str
    relation: str
    weight: float = 1.0
    source_chunk_id: str | None = None


@dataclass(frozen=True, slots=True)
class ConceptMentionRecord:
    """Write payload grounding a concept in a chunk, artifact, and xref_id."""

    concept_id: str
    chunk_id: str
    artifact_id: str
    xref_id: str


@dataclass(frozen=True, slots=True)
class ExtractionStateRecord:
    """Resumability marker: chunk_id + SHA-256 already handled by one pass."""

    chunk_id: str
    content_hash: str
    pass_name: str
    model_name: str = ""
    effort: str = ""


@dataclass(frozen=True, slots=True)
class SummaryNodeRecord:
    """RAPTOR summary node with an optional embeddinggemma-2 vector."""

    summary_id: str
    artifact_id: str
    level: int
    title: str
    summary_text: str
    parent_id: str | None = None
    embedding_blob: bytes | None = None
    model_name: str = ""
    effort: str = ""


@dataclass(slots=True)
class GraphContext:
    """Concept seeds, expanded neighborhood, and grounded evidence chunk ids."""

    concepts: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    chunk_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize graph context into a JSON-safe dictionary."""
        return {
            "concepts": self.concepts,
            "edges": self.edges,
            "chunk_ids": self.chunk_ids,
        }

    def __bool__(self) -> bool:
        return bool(self.concepts or self.chunk_ids)


class IndexStore:
    """Single-writer SQLite WAL index for multimodal RAG chunks and xref links."""

    _SSD_STREAM_BATCH_ROWS = 4096

    def __init__(
        self,
        db_path: Path,
        *,
        vector_backend: VectorBackendMode = "auto",
        vector_ssd_threshold_chunks: int = 50_000,
    ) -> None:
        self.db_path = db_path
        self.vector_backend: VectorBackendMode = (
            vector_backend if vector_backend in ("ram", "ssd", "auto") else "auto"
        )
        self.vector_ssd_threshold_chunks = max(1, int(vector_ssd_threshold_chunks))
        self._cache_lock = threading.RLock()
        self._cache_epoch = 0
        self._cache_stamp: tuple[int, int, int, int] | None = None
        self._vector_cache: dict[
            int,
            tuple[
                tuple[str, ...],
                tuple[str, ...],
                tuple[str, ...],
                tuple[str, ...],
                tuple[str, ...],
                np.ndarray,
            ],
        ] = {}
        self._ssd_meta_cache: dict[
            int,
            tuple[
                tuple[str, ...],
                tuple[str, ...],
                tuple[str, ...],
                tuple[str, ...],
                tuple[str, ...],
                Path,
                int,
            ],
        ] = {}

    def _file_stamp(self) -> tuple[int, int, int, int]:
        db_st = self.db_path.stat()
        wal = Path(f"{self.db_path}-wal")
        if wal.exists():
            wal_st = wal.stat()
            return (self._cache_epoch, db_st.st_mtime_ns, wal_st.st_mtime_ns, wal_st.st_size)
        return (self._cache_epoch, db_st.st_mtime_ns, 0, 0)

    def invalidate_vector_cache(self) -> None:
        """Clear cached float32 RAM matrices and float16 SSD slab metadata after writes."""
        with self._cache_lock:
            self._cache_epoch += 1
            self._cache_stamp = None
            self._vector_cache.clear()
            self._ssd_meta_cache.clear()

    def vector_backend_status(self) -> dict[str, Any]:
        """Return configured and effective Tier 2 vector backend status."""
        chunk_count = 0
        if self.db_path.exists():
            with self.connect(read_only=True) as conn:
                if self._has_table(conn, "chunks"):
                    row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
                    chunk_count = int(row[0]) if row is not None else 0
        effective: Literal["ram", "ssd"]
        if self.vector_backend == "ram":
            effective = "ram"
        elif self.vector_backend == "ssd":
            effective = "ssd"
        else:
            effective = "ssd" if chunk_count > self.vector_ssd_threshold_chunks else "ram"
        return {
            "configured": self.vector_backend,
            "effective": effective,
            "ssd_threshold_chunks": self.vector_ssd_threshold_chunks,
            "chunk_count": chunk_count,
        }

    def connect(self, read_only: bool = False) -> sqlite3.Connection:
        """Open SQLite connection enforcing WAL, busy_timeout=5000, and optional ?mode=ro."""
        if read_only:
            uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=5.0)
            conn.execute("PRAGMA busy_timeout=5000;")
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=5.0)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        """Create/migrate tables idempotently so older DBs gain new columns first."""
        if self._has_table(conn, "artifacts"):
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(artifacts)").fetchall()}
            if "domain" not in cols:
                conn.execute("ALTER TABLE artifacts ADD COLUMN domain TEXT NOT NULL DEFAULT ''")
            if "subfolder" not in cols:
                conn.execute("ALTER TABLE artifacts ADD COLUMN subfolder TEXT NOT NULL DEFAULT ''")
            if "cluster" not in cols:
                conn.execute(
                    "ALTER TABLE artifacts ADD COLUMN cluster TEXT NOT NULL DEFAULT 'general'"
                )
        conn.executescript(_SCHEMA_SQL)

    def init_schema(self) -> None:
        """Create tables and FTS5 index if not already present."""
        with self.connect(read_only=False) as conn:
            self._ensure_schema(conn)

    @staticmethod
    def _has_table(conn: sqlite3.Connection, name: str) -> bool:
        row = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?", (name,)
        ).fetchone()
        return int(row[0]) > 0

    @staticmethod
    def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
        return any(
            str(r["name"]) == column for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
        )

    @staticmethod
    def _artifact_scope_sql(
        alias: str,
        *,
        clusters: Collection[str] | None = None,
        domains: Collection[str] | None = None,
    ) -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if clusters:
            clist = list(clusters)
            placeholders = ",".join("?" for _ in clist)
            clauses.append(f"{alias}.cluster IN ({placeholders})")
            params.extend(clist)
        if domains:
            dlist = [d.strip().lower() for d in domains if d.strip()]
            if dlist:
                clauses.append(
                    "(" + " OR ".join(f"LOWER({alias}.domain) LIKE ?" for _ in dlist) + ")"
                )
                params.extend(f"%{d}%" for d in dlist)
        return clauses, params

    @staticmethod
    def _graph_tables_ready(conn: sqlite3.Connection) -> bool:
        """Tolerate pre-upgrade databases that predate the concept graph tables."""
        return IndexStore._has_table(conn, "concepts")

    @staticmethod
    def _delete_artifact_concept_edges(conn: sqlite3.Connection, artifact_id: str) -> None:
        """Delete concept_edges sourced from chunks or summary_nodes of ``artifact_id``."""
        conn.execute(
            """
            DELETE FROM concept_edges
            WHERE source_chunk_id IN (
                SELECT chunk_id FROM chunks WHERE artifact_id = ?
                UNION ALL
                SELECT summary_id FROM summary_nodes WHERE artifact_id = ?
            )
            """,
            (artifact_id, artifact_id),
        )

    @staticmethod
    def _prune_orphan_concepts(conn: sqlite3.Connection) -> None:
        """Remove concepts left with neither a chunk mention nor a surviving edge."""
        conn.execute(
            """
            DELETE FROM concepts
            WHERE NOT EXISTS (
                SELECT 1 FROM concept_mentions m WHERE m.concept_id = concepts.concept_id
            )
              AND NOT EXISTS (
                SELECT 1 FROM concept_edges ef WHERE ef.from_concept_id = concepts.concept_id
            )
              AND NOT EXISTS (
                SELECT 1 FROM concept_edges et WHERE et.to_concept_id = concepts.concept_id
            )
            """
        )

    def get_artifact_hash(self, source_uri: str) -> str | None:
        """Return stored SHA-256 hash for source_uri, or None if not indexed."""
        if not self.db_path.exists():
            return None
        with self.connect(read_only=True) as conn:
            row = conn.execute(
                "SELECT content_hash FROM artifacts WHERE source_uri = ?",
                (source_uri,),
            ).fetchone()
            return str(row["content_hash"]) if row is not None else None

    def get_cached_chunk_vectors(
        self,
        source_uri: str,
        *,
        content_hash: str,
        embedding_model: str,
    ) -> dict[tuple[str, int | None, str], list[float]]:
        """Return stored vectors for unchanged chunks matching content_hash and model."""
        if not self.db_path.exists():
            return {}
        with self.connect(read_only=True) as conn:
            rows = conn.execute(
                """
                SELECT c.modality, c.page_number, c.text_content, c.embedding_blob
                FROM chunks c
                JOIN artifacts a ON a.artifact_id = c.artifact_id
                WHERE a.source_uri = ? AND a.content_hash = ? AND c.embedding_model = ?
                """,
                (source_uri, content_hash, embedding_model),
            ).fetchall()
            cached: dict[tuple[str, int | None, str], list[float]] = {}
            for row in rows:
                vec = [float(x) for x in np.frombuffer(row["embedding_blob"], dtype=np.float32)]
                key = (
                    str(row["modality"]),
                    int(row["page_number"]) if row["page_number"] is not None else None,
                    str(row["text_content"]),
                )
                cached[key] = vec
            return cached

    def upsert_artifact(
        self,
        artifact: ArtifactPayload,
        embeddings: list[list[float]],
        embedding_model: str,
    ) -> str:
        """Atomically replace artifact chunks + FTS rows + vectors in one WAL transaction."""
        if len(artifact.chunks) != len(embeddings):
            raise ValueError("chunks and embeddings lengths must match")

        now = datetime.now(UTC).isoformat()
        domain, subfolder, cluster = infer_artifact_classification(
            file_path=artifact.file_path,
            source_app=artifact.source_app,
            title=artifact.title,
            xref_id=artifact.xref_id,
            metadata=artifact.metadata,
        )
        stored_meta = dict(artifact.metadata)
        stored_meta.setdefault("domain", domain)
        if subfolder:
            stored_meta.setdefault("subfolder", subfolder)
        stored_meta.setdefault("cluster", cluster)

        with self.connect(read_only=False) as conn:
            self._ensure_schema(conn)
            existing = conn.execute(
                "SELECT artifact_id FROM artifacts WHERE source_uri = ?",
                (artifact.source_uri,),
            ).fetchone()
            artifact_id = (
                str(existing["artifact_id"]) if existing else f"art_{uuid.uuid4().hex[:12]}"
            )

            self._delete_artifact_concept_edges(conn, artifact_id)
            conn.execute("DELETE FROM chunks_fts WHERE artifact_id = ?", (artifact_id,))
            conn.execute("DELETE FROM chunks WHERE artifact_id = ?", (artifact_id,))
            conn.execute("DELETE FROM summary_nodes WHERE artifact_id = ?", (artifact_id,))
            self._prune_orphan_concepts(conn)
            conn.execute(
                """
                INSERT INTO artifacts (
                    artifact_id, xref_id, source_app, source_uri, title, author,
                    file_path, content_hash, metadata_json, domain, subfolder, cluster, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_uri) DO UPDATE SET
                    xref_id = excluded.xref_id,
                    source_app = excluded.source_app,
                    title = excluded.title,
                    author = excluded.author,
                    file_path = excluded.file_path,
                    content_hash = excluded.content_hash,
                    metadata_json = excluded.metadata_json,
                    domain = excluded.domain,
                    subfolder = excluded.subfolder,
                    cluster = excluded.cluster,
                    updated_at = excluded.updated_at
                """,
                (
                    artifact_id,
                    artifact.xref_id,
                    artifact.source_app,
                    artifact.source_uri,
                    artifact.title,
                    artifact.author,
                    str(artifact.file_path),
                    artifact.content_hash,
                    json.dumps(stored_meta, ensure_ascii=False, default=str),
                    domain,
                    subfolder,
                    cluster,
                    now,
                ),
            )

            for chunk, raw_vec in zip(artifact.chunks, embeddings, strict=True):
                vec = _normalize_vector(raw_vec)
                chunk_id = f"{artifact_id}_c{chunk.chunk_index:05d}"
                conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, artifact_id, chunk_index, modality, page_number,
                        chapter, text_content, image_path, embedding_model,
                        embedding_dim, embedding_blob, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        artifact_id,
                        chunk.chunk_index,
                        chunk.modality,
                        chunk.page_number,
                        chunk.chapter,
                        chunk.text_content,
                        str(chunk.image_path) if chunk.image_path else None,
                        embedding_model,
                        int(vec.shape[0]),
                        vec.tobytes(),
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, artifact_id, title, chapter, text_content)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        artifact_id,
                        artifact.title,
                        chunk.chapter or "",
                        chunk.text_content,
                    ),
                )
            conn.commit()
        self.invalidate_vector_cache()
        return artifact_id

    def hybrid_search_rrf(
        self,
        query_text: str,
        query_embedding: list[float] | None,
        *,
        top_k: int = 5,
        title_filter: str | None = None,
        modality: str | None = None,
        rrf_k: int = 60,
        chunk_id_filter: Collection[str] | None = None,
        clusters: Collection[str] | None = None,
        domains: Collection[str] | None = None,
        include_fts: bool = True,
        include_vector: bool = True,
    ) -> list[SearchHit]:
        """Rank chunks using SQLite FTS5 BM25 + vector cosine similarity via RRF.

        ``chunk_id_filter`` restricts candidates to concept-grounded chunks (graph mode);
        ``clusters`` / ``domains`` isolate search to topic groupings while keeping cross-links
        available when omitted; ``include_fts``/``include_vector`` select search backends.
        """
        if not self.db_path.exists():
            return []
        if chunk_id_filter is not None and not chunk_id_filter:
            return []

        allowed_ids = set(chunk_id_filter) if chunk_id_filter is not None else None
        allowed_clusters = {c.lower() for c in clusters} if clusters else None
        domain_needles = tuple(d.strip().lower() for d in domains if d.strip()) if domains else ()

        with self.connect(read_only=True) as conn:
            has_cluster_col = self._has_column(conn, "artifacts", "cluster")
            fts_ranks: dict[str, int] = {}
            fts_query = _sanitize_fts_query(query_text)
            if fts_query and include_fts:
                sql_fts = """
                    SELECT f.chunk_id
                    FROM chunks_fts f
                    JOIN chunks c ON c.chunk_id = f.chunk_id
                    JOIN artifacts a ON a.artifact_id = c.artifact_id
                    WHERE chunks_fts MATCH ?
                """
                params_fts: list[Any] = [fts_query]
                if title_filter:
                    sql_fts += " AND LOWER(a.title) LIKE ?"
                    params_fts.append(f"%{title_filter.lower()}%")
                if modality:
                    sql_fts += " AND c.modality = ?"
                    params_fts.append(modality)
                if has_cluster_col and (allowed_clusters or domain_needles):
                    scope_clauses, scope_params = self._artifact_scope_sql(
                        "a", clusters=allowed_clusters, domains=domain_needles
                    )
                    for clause in scope_clauses:
                        sql_fts += f" AND {clause}"
                    params_fts.extend(scope_params)
                if allowed_ids is not None:
                    sql_fts += f" AND c.chunk_id IN ({','.join('?' for _ in allowed_ids)})"
                    params_fts.extend(sorted(allowed_ids))
                sql_fts += " ORDER BY bm25(chunks_fts) LIMIT ?"
                params_fts.append(max(top_k * 8, 40))
                for rank_idx, row in enumerate(conn.execute(sql_fts, params_fts), start=1):
                    fts_ranks[str(row["chunk_id"])] = rank_idx

            vec_ranks: dict[str, int] = {}
            cosine_scores: dict[str, float] = {}
            if query_embedding is not None and len(query_embedding) > 0 and include_vector:
                q_vec = _normalize_vector(query_embedding)
                q_dim = int(q_vec.shape[0])
                vec_limit = max(top_k * 8, 40)
                backend = self._resolve_vector_backend(conn, q_dim)
                if backend == "ssd":
                    slab_entry = self._ensure_ssd_slab(conn, q_dim)
                    if slab_entry is not None:
                        (
                            chunk_ids,
                            modalities,
                            titles_lower,
                            row_clusters,
                            domains_lower,
                            slab_path,
                            row_count,
                        ) = slab_entry
                        mask = self._build_vector_mask(
                            chunk_ids=chunk_ids,
                            modalities=modalities,
                            titles_lower=titles_lower,
                            row_clusters=row_clusters,
                            domains_lower=domains_lower,
                            title_filter=title_filter,
                            modality=modality,
                            allowed_clusters=allowed_clusters,
                            domain_needles=domain_needles,
                            allowed_ids=allowed_ids,
                        )
                        if bool(np.any(mask)):
                            active_idx = np.flatnonzero(mask)
                            sims = self._stream_mmap_cosine(
                                slab_path,
                                row_count=row_count,
                                embedding_dim=q_dim,
                                active_idx=active_idx,
                                q_vec=q_vec,
                            )
                            order = np.argsort(-sims)
                            for rank_idx, local_idx in enumerate(order[:vec_limit], start=1):
                                orig_idx = int(active_idx[int(local_idx)])
                                cid = chunk_ids[orig_idx]
                                vec_ranks[cid] = rank_idx
                                cosine_scores[cid] = float(sims[int(local_idx)])
                else:
                    cached = self._get_or_load_vector_matrix(conn, q_dim)
                    if cached is not None:
                        chunk_ids, modalities, titles_lower, row_clusters, domains_lower, matrix = (
                            cached
                        )
                        mask = self._build_vector_mask(
                            chunk_ids=chunk_ids,
                            modalities=modalities,
                            titles_lower=titles_lower,
                            row_clusters=row_clusters,
                            domains_lower=domains_lower,
                            title_filter=title_filter,
                            modality=modality,
                            allowed_clusters=allowed_clusters,
                            domain_needles=domain_needles,
                            allowed_ids=allowed_ids,
                        )
                        if bool(np.any(mask)):
                            active_idx = np.flatnonzero(mask)
                            sims = matrix[active_idx] @ q_vec
                            order = np.argsort(-sims)
                            for rank_idx, local_idx in enumerate(order[:vec_limit], start=1):
                                orig_idx = int(active_idx[int(local_idx)])
                                cid = chunk_ids[orig_idx]
                                vec_ranks[cid] = rank_idx
                                cosine_scores[cid] = float(sims[int(local_idx)])

            candidate_ids = set(fts_ranks) | set(vec_ranks)
            if not candidate_ids:
                return []

            scored: list[tuple[float, str]] = []
            for cid in candidate_ids:
                score = 0.0
                if cid in fts_ranks:
                    score += 1.0 / (rrf_k + fts_ranks[cid])
                if cid in vec_ranks:
                    score += 1.0 / (rrf_k + vec_ranks[cid])
                scored.append((score, cid))
            scored.sort(key=lambda item: item[0], reverse=True)
            top_pairs = scored[:top_k]

            placeholders = ",".join("?" for _ in top_pairs)
            scope_cols = ", a.domain, a.cluster" if has_cluster_col else ""
            detail_rows = conn.execute(
                f"""
                SELECT
                    c.chunk_id, c.artifact_id, c.modality, c.page_number, c.chapter,
                    c.text_content, c.image_path,
                    a.xref_id, a.title, a.author, a.source_app,
                    a.source_uri, a.file_path{scope_cols}
                FROM chunks c
                JOIN artifacts a ON a.artifact_id = c.artifact_id
                WHERE c.chunk_id IN ({placeholders})
                """,
                [cid for _, cid in top_pairs],
            ).fetchall()
            by_id = {str(r["chunk_id"]): r for r in detail_rows}

            hits: list[SearchHit] = []
            for rrf_score, cid in top_pairs:
                row = by_id.get(cid)
                if row is None:
                    continue
                hits.append(
                    SearchHit(
                        chunk_id=cid,
                        artifact_id=str(row["artifact_id"]),
                        xref_id=str(row["xref_id"]),
                        title=str(row["title"]),
                        author=str(row["author"]),
                        source_app=str(row["source_app"]),
                        source_uri=str(row["source_uri"]),
                        file_path=str(row["file_path"]),
                        domain=str(row["domain"]) if has_cluster_col else "",
                        cluster=str(row["cluster"]) if has_cluster_col else "general",
                        modality=str(row["modality"]),
                        page_number=(
                            int(row["page_number"]) if row["page_number"] is not None else None
                        ),
                        chapter=str(row["chapter"]) if row["chapter"] is not None else None,
                        text_content=str(row["text_content"]),
                        image_path=(
                            str(row["image_path"]) if row["image_path"] is not None else None
                        ),
                        rrf_score=rrf_score,
                        fts_rank=fts_ranks.get(cid),
                        vector_rank=vec_ranks.get(cid),
                        cosine_similarity=cosine_scores.get(cid),
                    )
                )
            return hits

    def stats(self) -> dict[str, Any]:
        """Return summary counts of indexed artifacts and chunks."""
        if not self.db_path.exists():
            return {
                "db_exists": False,
                "db_path": str(self.db_path),
                "artifacts": 0,
                "chunks": 0,
                "modalities": {},
                "clusters": {},
                "books": [],
                "graph": self.graph_stats(),
            }
        with self.connect(read_only=True) as conn:
            has_cluster_col = self._has_column(conn, "artifacts", "cluster")
            art_count = int(conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0])
            chunk_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            mod_rows = conn.execute(
                "SELECT modality, COUNT(*) AS cnt FROM chunks GROUP BY modality"
            ).fetchall()
            cluster_rows = (
                conn.execute(
                    "SELECT cluster, COUNT(*) AS cnt FROM artifacts GROUP BY cluster"
                ).fetchall()
                if has_cluster_col
                else []
            )
            extra_cols = ", a.domain, a.subfolder, a.cluster" if has_cluster_col else ""
            book_rows = conn.execute(
                f"""
                SELECT
                    a.title, a.author, a.xref_id, a.source_app, a.source_uri,
                    a.file_path{extra_cols}, COUNT(c.chunk_id) AS chunk_count
                FROM artifacts a
                LEFT JOIN chunks c ON c.artifact_id = a.artifact_id
                GROUP BY a.artifact_id
                ORDER BY a.updated_at DESC
                """
            ).fetchall()
            return {
                "db_exists": True,
                "db_path": str(self.db_path),
                "artifacts": art_count,
                "chunks": chunk_count,
                "modalities": {str(r["modality"]): int(r["cnt"]) for r in mod_rows},
                "clusters": {str(r["cluster"]): int(r["cnt"]) for r in cluster_rows},
                "books": [
                    {
                        "title": str(r["title"]),
                        "author": str(r["author"]),
                        "xref_id": str(r["xref_id"]),
                        "source_app": str(r["source_app"]),
                        "source_uri": str(r["source_uri"]),
                        "file_path": str(r["file_path"]),
                        "domain": str(r["domain"]) if has_cluster_col else "",
                        "subfolder": str(r["subfolder"]) if has_cluster_col else "",
                        "cluster": str(r["cluster"]) if has_cluster_col else "general",
                        "chunk_count": int(r["chunk_count"]),
                    }
                    for r in book_rows
                ],
                "graph": self.graph_stats(),
            }

    def delete_artifact_by_source(
        self,
        source_uri: str,
        *,
        file_path: Path | None = None,
    ) -> bool:
        """Delete an artifact and its FTS5/vector chunks atomically by URI or file path."""
        if not self.db_path.exists():
            return False
        with self.connect(read_only=False) as conn:
            self._ensure_schema(conn)
            if file_path is not None:
                row = conn.execute(
                    """
                    SELECT artifact_id FROM artifacts
                    WHERE source_uri = ? OR LOWER(file_path) = LOWER(?)
                    """,
                    (source_uri, str(file_path)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT artifact_id FROM artifacts WHERE source_uri = ?",
                    (source_uri,),
                ).fetchone()
            if row is None:
                return False
            artifact_id = str(row["artifact_id"])
            self._delete_artifact_concept_edges(conn, artifact_id)
            conn.execute("DELETE FROM chunks_fts WHERE artifact_id = ?", (artifact_id,))
            conn.execute("DELETE FROM chunks WHERE artifact_id = ?", (artifact_id,))
            conn.execute("DELETE FROM artifacts WHERE artifact_id = ?", (artifact_id,))
            self._prune_orphan_concepts(conn)
            conn.commit()
        self.invalidate_vector_cache()
        return True

    @staticmethod
    def _build_vector_mask(
        *,
        chunk_ids: tuple[str, ...],
        modalities: tuple[str, ...],
        titles_lower: tuple[str, ...],
        row_clusters: tuple[str, ...],
        domains_lower: tuple[str, ...],
        title_filter: str | None,
        modality: str | None,
        allowed_clusters: set[str] | None,
        domain_needles: tuple[str, ...],
        allowed_ids: set[str] | None,
    ) -> np.ndarray:
        mask = np.ones(len(chunk_ids), dtype=bool)
        if title_filter:
            needle = title_filter.lower()
            mask &= np.array([needle in t for t in titles_lower], dtype=bool)
        if modality:
            mask &= np.array([m == modality for m in modalities], dtype=bool)
        if allowed_clusters is not None:
            mask &= np.array([c in allowed_clusters for c in row_clusters], dtype=bool)
        if domain_needles:
            mask &= np.array(
                [any(d in dl for d in domain_needles) for dl in domains_lower],
                dtype=bool,
            )
        if allowed_ids is not None:
            mask &= np.array([cid in allowed_ids for cid in chunk_ids], dtype=bool)
        return mask

    def _slab_paths(self, embedding_dim: int) -> tuple[Path, Path]:
        stem = self.db_path.stem
        base_dir = self.db_path.parent
        return (
            base_dir / f"{stem}.vectors_{embedding_dim}.f16",
            base_dir / f"{stem}.vectors_{embedding_dim}.meta.json",
        )

    def _resolve_vector_backend(
        self,
        conn: sqlite3.Connection,
        embedding_dim: int,
    ) -> Literal["ram", "ssd"]:
        if self.vector_backend == "ram":
            return "ram"
        if self.vector_backend == "ssd":
            return "ssd"
        row = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE embedding_dim = ?",
            (embedding_dim,),
        ).fetchone()
        count = int(row[0]) if row is not None else 0
        return "ssd" if count > self.vector_ssd_threshold_chunks else "ram"

    @staticmethod
    def _close_memmap(mm: np.memmap[Any, Any]) -> None:
        raw_mmap = getattr(mm, "_mmap", None)
        if raw_mmap is not None:
            raw_mmap.close()

    def _stream_mmap_cosine(
        self,
        slab_path: Path,
        *,
        row_count: int,
        embedding_dim: int,
        active_idx: np.ndarray,
        q_vec: np.ndarray,
    ) -> np.ndarray:
        """Compute cosine similarities over a float16 memmap slab in bounded RAM chunks."""
        sims = np.empty(len(active_idx), dtype=np.float32)
        mm: np.memmap[Any, Any] = np.memmap(
            slab_path,
            dtype=np.float16,
            mode="r",
            shape=(row_count, embedding_dim),
        )
        try:
            batch = self._SSD_STREAM_BATCH_ROWS
            for start in range(0, len(active_idx), batch):
                end = min(start + batch, len(active_idx))
                idx_slice = active_idx[start:end]
                block = np.asarray(mm[idx_slice], dtype=np.float32)
                sims[start:end] = block @ q_vec
        finally:
            self._close_memmap(mm)
            del mm
        return sims

    def _ensure_ssd_slab(
        self,
        conn: sqlite3.Connection,
        embedding_dim: int,
    ) -> (
        tuple[
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            Path,
            int,
        ]
        | None
    ):
        """Materialize or reuse a float16 mmap slab + metadata sidecar for SSD vector search."""
        with self._cache_lock:
            stamp = self._file_stamp()
            if self._cache_stamp != stamp:
                self._vector_cache.clear()
                self._ssd_meta_cache.clear()
                self._cache_stamp = stamp
            if embedding_dim in self._ssd_meta_cache:
                cached = self._ssd_meta_cache[embedding_dim]
                if cached[5].is_file():
                    return cached

            slab_path, meta_path = self._slab_paths(embedding_dim)
            db_stamp = [stamp[1], stamp[2], stamp[3]]

            if slab_path.is_file() and meta_path.is_file():
                try:
                    sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
                    row_count = int(sidecar.get("row_count", 0))
                    expected_bytes = row_count * embedding_dim * 2
                    if (
                        isinstance(sidecar, dict)
                        and sidecar.get("db_stamp") == db_stamp
                        and sidecar.get("embedding_dim") == embedding_dim
                        and row_count > 0
                        and slab_path.stat().st_size == expected_bytes
                    ):
                        entry = (
                            tuple(str(x) for x in sidecar["chunk_ids"]),
                            tuple(str(x) for x in sidecar["modalities"]),
                            tuple(str(x) for x in sidecar["titles_lower"]),
                            tuple(str(x) for x in sidecar["row_clusters"]),
                            tuple(str(x) for x in sidecar["domains_lower"]),
                            slab_path,
                            row_count,
                        )
                        self._ssd_meta_cache[embedding_dim] = entry
                        return entry
                except Exception:
                    pass

            count_row = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE embedding_dim = ?",
                (embedding_dim,),
            ).fetchone()
            total_rows = int(count_row[0]) if count_row is not None else 0
            if total_rows <= 0:
                return None

            has_cluster_col = self._has_column(conn, "artifacts", "cluster")
            scope_cols = (
                ", a.cluster AS cluster_val, LOWER(a.domain) AS domain_lower"
                if has_cluster_col
                else ", 'general' AS cluster_val, '' AS domain_lower"
            )
            cursor = conn.execute(
                f"""
                SELECT c.chunk_id, c.modality, LOWER(a.title) AS title_lower{scope_cols},
                       c.embedding_blob
                FROM chunks c
                JOIN artifacts a ON a.artifact_id = c.artifact_id
                WHERE c.embedding_dim = ?
                """,
                (embedding_dim,),
            )

            chunk_ids_l: list[str] = []
            modalities_l: list[str] = []
            titles_l: list[str] = []
            clusters_l: list[str] = []
            domains_l: list[str] = []

            slab_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_slab = slab_path.with_suffix(".f16.tmp")
            tmp_meta = meta_path.with_suffix(".json.tmp")
            mm: np.memmap[Any, Any] = np.memmap(
                tmp_slab,
                dtype=np.float16,
                mode="w+",
                shape=(total_rows, embedding_dim),
            )
            offset = 0
            try:
                while True:
                    batch = cursor.fetchmany(2048)
                    if not batch:
                        break
                    vecs = np.vstack(
                        [np.frombuffer(r["embedding_blob"], dtype=np.float32) for r in batch]
                    )
                    end = offset + len(batch)
                    mm[offset:end] = vecs.astype(np.float16)
                    offset = end
                    for r in batch:
                        chunk_ids_l.append(str(r["chunk_id"]))
                        modalities_l.append(str(r["modality"]))
                        titles_l.append(str(r["title_lower"]))
                        clusters_l.append(str(r["cluster_val"] or "general").lower())
                        domains_l.append(str(r["domain_lower"] or ""))
                mm.flush()
            finally:
                self._close_memmap(mm)
                del mm

            if offset == 0:
                tmp_slab.unlink(missing_ok=True)
                return None

            os.replace(tmp_slab, slab_path)
            sidecar_payload = {
                "db_stamp": db_stamp,
                "embedding_dim": embedding_dim,
                "row_count": offset,
                "chunk_ids": chunk_ids_l,
                "modalities": modalities_l,
                "titles_lower": titles_l,
                "row_clusters": clusters_l,
                "domains_lower": domains_l,
            }
            tmp_meta.write_text(
                json.dumps(sidecar_payload, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(tmp_meta, meta_path)

            entry = (
                tuple(chunk_ids_l),
                tuple(modalities_l),
                tuple(titles_l),
                tuple(clusters_l),
                tuple(domains_l),
                slab_path,
                offset,
            )
            self._ssd_meta_cache[embedding_dim] = entry
            return entry

    def _get_or_load_vector_matrix(
        self,
        conn: sqlite3.Connection,
        embedding_dim: int,
    ) -> (
        tuple[
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            np.ndarray,
        ]
        | None
    ):
        """Return cached normalized float32 matrix in RAM, reloading if DB changed."""
        with self._cache_lock:
            stamp = self._file_stamp()
            if self._cache_stamp != stamp:
                self._vector_cache.clear()
                self._ssd_meta_cache.clear()
                self._cache_stamp = stamp
            if embedding_dim in self._vector_cache:
                return self._vector_cache[embedding_dim]

            has_cluster_col = self._has_column(conn, "artifacts", "cluster")
            scope_cols = (
                ", a.cluster AS cluster_val, LOWER(a.domain) AS domain_lower"
                if has_cluster_col
                else ", 'general' AS cluster_val, '' AS domain_lower"
            )
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.modality, LOWER(a.title) AS title_lower{scope_cols},
                       c.embedding_blob
                FROM chunks c
                JOIN artifacts a ON a.artifact_id = c.artifact_id
                WHERE c.embedding_dim = ?
                """,
                (embedding_dim,),
            ).fetchall()
            if not rows:
                return None

            chunk_ids = tuple(str(r["chunk_id"]) for r in rows)
            modalities = tuple(str(r["modality"]) for r in rows)
            titles_lower = tuple(str(r["title_lower"]) for r in rows)
            row_clusters = tuple(str(r["cluster_val"] or "general").lower() for r in rows)
            domains_lower = tuple(str(r["domain_lower"] or "") for r in rows)
            matrix = np.vstack([np.frombuffer(r["embedding_blob"], dtype=np.float32) for r in rows])
            entry = (chunk_ids, modalities, titles_lower, row_clusters, domains_lower, matrix)
            self._vector_cache[embedding_dim] = entry
            return entry

    def backfill_artifact_clusters(
        self,
        *,
        books_root: Path | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Populate domain, subfolder, and cluster columns for existing artifacts."""
        if not self.db_path.exists():
            return {"ok": True, "scanned": 0, "updated": 0, "clusters": {}, "dry_run": dry_run}
        with self.connect(read_only=False) as conn:
            self._ensure_schema(conn)
            rows = conn.execute(
                """
                SELECT artifact_id, xref_id, source_app, title, file_path, metadata_json,
                       domain, subfolder, cluster
                FROM artifacts
                """
            ).fetchall()
            updates: list[tuple[str, str, str, str, str]] = []
            cluster_counts: dict[str, int] = {}
            for r in rows:
                meta = json.loads(str(r["metadata_json"])) if r["metadata_json"] else {}
                if not isinstance(meta, dict):
                    meta = {}
                dom, sub, clus = infer_artifact_classification(
                    file_path=Path(str(r["file_path"])),
                    source_app=str(r["source_app"]),
                    title=str(r["title"]),
                    xref_id=str(r["xref_id"]),
                    books_root=books_root,
                    metadata=meta,
                )
                cluster_counts[clus] = cluster_counts.get(clus, 0) + 1
                changed = (
                    str(r["domain"]) != dom
                    or str(r["subfolder"]) != sub
                    or str(r["cluster"]) != clus
                    or meta.get("domain") != dom
                    or meta.get("cluster") != clus
                )
                if changed:
                    new_meta = dict(meta)
                    new_meta["domain"] = dom
                    if sub:
                        new_meta["subfolder"] = sub
                    new_meta["cluster"] = clus
                    updates.append(
                        (
                            dom,
                            sub,
                            clus,
                            json.dumps(new_meta, ensure_ascii=False, default=str),
                            str(r["artifact_id"]),
                        )
                    )
            if updates and not dry_run:
                conn.executemany(
                    """
                    UPDATE artifacts
                    SET domain = ?, subfolder = ?, cluster = ?, metadata_json = ?
                    WHERE artifact_id = ?
                    """,
                    updates,
                )
                conn.commit()
        if updates and not dry_run:
            self.invalidate_vector_cache()
        return {
            "ok": True,
            "scanned": len(rows),
            "updated": len(updates),
            "clusters": cluster_counts,
            "dry_run": dry_run,
        }

    def db_size_bytes(self) -> int:
        """Return combined on-disk byte footprint of sqlite3, -wal, and -shm files."""
        total = 0
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{self.db_path}{suffix}")
            if p.is_file():
                total += p.stat().st_size
        return total

    def get_chunk_image_path(self, chunk_id: str) -> Path | None:
        """Look up the cached PNG path for a page_image chunk_id."""
        if not self.db_path.exists():
            return None
        with self.connect(read_only=True) as conn:
            row = conn.execute(
                "SELECT image_path FROM chunks WHERE chunk_id = ? AND modality = 'page_image'",
                (chunk_id,),
            ).fetchone()
            if row is None or not row["image_path"]:
                return None
            return Path(str(row["image_path"]))

    def get_indexed_books_by_path(self) -> dict[str, dict[str, Any]]:
        """Return indexed artifacts keyed by lowercased file_path for catalog status join."""
        if not self.db_path.exists():
            return {}
        with self.connect(read_only=True) as conn:
            rows = conn.execute(
                """
                SELECT
                    a.artifact_id, a.xref_id, a.source_app, a.title, a.author,
                    a.file_path, a.content_hash, a.metadata_json, a.updated_at,
                    COUNT(c.chunk_id) AS chunk_count
                FROM artifacts a
                LEFT JOIN chunks c ON c.artifact_id = a.artifact_id
                GROUP BY a.artifact_id
                """
            ).fetchall()
            out: dict[str, dict[str, Any]] = {}
            for r in rows:
                meta = json.loads(str(r["metadata_json"])) if r["metadata_json"] else {}
                key = str(r["file_path"]).lower()
                out[key] = {
                    "artifact_id": str(r["artifact_id"]),
                    "xref_id": str(r["xref_id"]),
                    "source_app": str(r["source_app"]),
                    "title": str(r["title"]),
                    "author": str(r["author"]),
                    "file_path": str(r["file_path"]),
                    "content_hash": str(r["content_hash"]),
                    "updated_at": str(r["updated_at"]),
                    "chunk_count": int(r["chunk_count"]),
                    "metadata": meta if isinstance(meta, dict) else {},
                }
            return out

    def upsert_xref_edge(
        self,
        from_xref_id: str,
        to_xref_id: str,
        relation: str,
        source_app: str,
    ) -> None:
        """Insert or update a directed cross-reference edge inside SQLite WAL."""
        with self.connect(read_only=False) as conn:
            self._ensure_schema(conn)
            conn.execute(
                """
                INSERT INTO xref_edges (from_xref_id, to_xref_id, relation, source_app)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(from_xref_id, to_xref_id, relation) DO UPDATE SET
                    source_app = excluded.source_app
                """,
                (from_xref_id, to_xref_id, relation, source_app),
            )
            conn.commit()

    def resolve_xref(self, xref_id: str) -> dict[str, Any]:
        """Resolve all artifacts matching xref_id (or deeptutor:// URI) plus xref_edges."""
        raw_ref = xref_id.strip()
        dt_ref: dict[str, str] | None = None
        lookup_xref = raw_ref
        lookup_uri: str | None = None
        if parse_deeptutor_uri(raw_ref) is not None:
            lookup_uri = normalize_deeptutor_uri(raw_ref)
            lookup_xref = make_deeptutor_xref_id(lookup_uri)
            dt_ref = resolve_deeptutor_reference(lookup_uri)

        if not self.db_path.exists():
            out: dict[str, Any] = {"xref_id": lookup_xref, "artifacts": [], "edges": []}
            if dt_ref is not None:
                out["deeptutor"] = dt_ref
            return out

        with self.connect(read_only=True) as conn:
            if lookup_uri is not None:
                art_rows = conn.execute(
                    """
                    SELECT
                        a.artifact_id, a.xref_id, a.source_app, a.source_uri,
                        a.title, a.author, a.file_path, a.metadata_json, a.updated_at,
                        COUNT(c.chunk_id) AS chunk_count
                    FROM artifacts a
                    LEFT JOIN chunks c ON c.artifact_id = a.artifact_id
                    WHERE a.xref_id = ? OR a.source_uri = ?
                    GROUP BY a.artifact_id
                    """,
                    (lookup_xref, lookup_uri),
                ).fetchall()
            else:
                art_rows = conn.execute(
                    """
                    SELECT
                        a.artifact_id, a.xref_id, a.source_app, a.source_uri,
                        a.title, a.author, a.file_path, a.metadata_json, a.updated_at,
                        COUNT(c.chunk_id) AS chunk_count
                    FROM artifacts a
                    LEFT JOIN chunks c ON c.artifact_id = a.artifact_id
                    WHERE a.xref_id = ?
                    GROUP BY a.artifact_id
                    """,
                    (lookup_xref,),
                ).fetchall()
            edge_rows = conn.execute(
                """
                SELECT from_xref_id, to_xref_id, relation, source_app
                FROM xref_edges
                WHERE from_xref_id = ? OR to_xref_id = ?
                """,
                (lookup_xref, lookup_xref),
            ).fetchall()
            result: dict[str, Any] = {
                "xref_id": lookup_xref,
                "artifacts": [
                    {
                        "artifact_id": str(r["artifact_id"]),
                        "xref_id": str(r["xref_id"]),
                        "source_app": str(r["source_app"]),
                        "source_uri": str(r["source_uri"]),
                        "title": str(r["title"]),
                        "author": str(r["author"]),
                        "file_path": str(r["file_path"]),
                        "metadata": json.loads(str(r["metadata_json"])),
                        "updated_at": str(r["updated_at"]),
                        "chunk_count": int(r["chunk_count"]),
                    }
                    for r in art_rows
                ],
                "edges": [
                    {
                        "from_xref_id": str(e["from_xref_id"]),
                        "to_xref_id": str(e["to_xref_id"]),
                        "relation": str(e["relation"]),
                        "source_app": str(e["source_app"]),
                    }
                    for e in edge_rows
                ],
            }
            if dt_ref is not None:
                result["deeptutor"] = dt_ref
            return result

    # ---- LightRAG-style concept graph -------------------------------------------------

    def iter_graph_chunks(
        self,
        *,
        title: str | None = None,
        xref_id: str | None = None,
        artifact_id: str | None = None,
        limit: int | None = None,
        include_embeddings: bool = False,
    ) -> list[GraphChunk]:
        """Return already-embedded text chunks; no source file is ever opened here."""
        if not self.db_path.exists():
            return []
        vector_col = ", c.embedding_blob" if include_embeddings else ""
        sql = f"""
            SELECT c.chunk_id, c.artifact_id, a.xref_id, a.title, c.chapter,
                   c.text_content, a.content_hash{vector_col}
            FROM chunks c
            JOIN artifacts a ON a.artifact_id = c.artifact_id
            WHERE c.modality = 'text'
        """
        params: list[Any] = []
        if title:
            sql += " AND LOWER(a.title) LIKE ?"
            params.append(f"%{title.lower()}%")
        if xref_id:
            sql += " AND a.xref_id = ?"
            params.append(xref_id)
        if artifact_id:
            sql += " AND c.artifact_id = ?"
            params.append(artifact_id)
        sql += " ORDER BY c.artifact_id, c.chunk_index"
        if limit is not None and limit > 0:
            sql += " LIMIT ?"
            params.append(limit)
        with self.connect(read_only=True) as conn:
            return [
                GraphChunk(
                    chunk_id=str(r["chunk_id"]),
                    artifact_id=str(r["artifact_id"]),
                    xref_id=str(r["xref_id"]),
                    title=str(r["title"]),
                    chapter=str(r["chapter"]) if r["chapter"] else None,
                    text_content=str(r["text_content"]),
                    content_hash=str(r["content_hash"]),
                    embedding=(
                        [float(x) for x in np.frombuffer(r["embedding_blob"], dtype=np.float32)]
                        if include_embeddings and r["embedding_blob"]
                        else None
                    ),
                )
                for r in conn.execute(sql, params)
            ]

    def get_extracted_hashes(self, pass_name: str) -> dict[str, str]:
        """Return chunk_id -> content_hash already handled by one extraction pass."""
        if not self.db_path.exists():
            return {}
        with self.connect(read_only=True) as conn:
            if not self._graph_tables_ready(conn):
                return {}
            return {
                str(r["chunk_id"]): str(r["content_hash"])
                for r in conn.execute(
                    "SELECT chunk_id, content_hash FROM concept_extraction_state "
                    "WHERE pass_name = ?",
                    (pass_name,),
                )
            }

    def apply_graph_extraction(
        self,
        concepts: Collection[ConceptRecord],
        edges: Collection[ConceptEdgeRecord],
        mentions: Collection[ConceptMentionRecord],
        states: Collection[ExtractionStateRecord],
    ) -> None:
        """Commit one batch of concepts/edges/mentions/state rows in a single WAL transaction."""
        now = datetime.now(UTC).isoformat()
        with self.connect(read_only=False) as conn:
            self._ensure_schema(conn)
            if concepts:
                conn.executemany(
                    """
                    INSERT INTO concepts (concept_id, name, type, summary, embedding_blob)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(concept_id) DO UPDATE SET
                        name = excluded.name,
                        type = excluded.type,
                        summary = CASE
                            WHEN concepts.summary = '' THEN excluded.summary
                            ELSE concepts.summary
                        END,
                        embedding_blob = COALESCE(concepts.embedding_blob, excluded.embedding_blob)
                    """,
                    [(c.concept_id, c.name, c.type, c.summary, c.embedding_blob) for c in concepts],
                )
            if edges:
                conn.executemany(
                    """
                    INSERT INTO concept_edges
                        (from_concept_id, to_concept_id, relation, weight, source_chunk_id)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(from_concept_id, to_concept_id, relation) DO UPDATE SET
                        weight = excluded.weight,
                        source_chunk_id = COALESCE(concept_edges.source_chunk_id,
                                                  excluded.source_chunk_id)
                    """,
                    [
                        (
                            e.from_concept_id,
                            e.to_concept_id,
                            e.relation,
                            e.weight,
                            e.source_chunk_id,
                        )
                        for e in edges
                    ],
                )
            if mentions:
                conn.executemany(
                    """
                    INSERT INTO concept_mentions (concept_id, chunk_id, artifact_id, xref_id)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(concept_id, chunk_id) DO UPDATE SET
                        artifact_id = excluded.artifact_id,
                        xref_id = excluded.xref_id
                    """,
                    [(m.concept_id, m.chunk_id, m.artifact_id, m.xref_id) for m in mentions],
                )
            if states:
                conn.executemany(
                    """
                    INSERT INTO concept_extraction_state
                        (chunk_id, content_hash, pass_name, extracted_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(chunk_id, pass_name) DO UPDATE SET
                        content_hash = excluded.content_hash,
                        extracted_at = excluded.extracted_at
                    """,
                    [(s.chunk_id, s.content_hash, s.pass_name, now) for s in states],
                )
            conn.commit()

    def graph_context(
        self,
        query_text: str,
        *,
        max_concepts: int = 40,
        max_hops: int = 2,
        max_chunks: int = 200,
        clusters: Collection[str] | None = None,
        domains: Collection[str] | None = None,
    ) -> GraphContext:
        """Match query concepts, expand a bounded neighborhood, and return grounded chunks."""
        empty = GraphContext(concepts=[], edges=[], chunk_ids=[])
        if not self.db_path.exists():
            return empty
        words = re.findall(r"[^\W_]+", query_text.lower(), flags=re.UNICODE)
        tokens = [t for t in words if len(t) >= 2][:8]
        if not tokens:
            return empty

        with self.connect(read_only=True) as conn:
            if not self._graph_tables_ready(conn):
                return empty
            has_cluster_col = self._has_column(conn, "artifacts", "cluster")
            scope_clauses, scope_params = (
                self._artifact_scope_sql("a", clusters=clusters, domains=domains)
                if has_cluster_col
                else ([], [])
            )
            where = " OR ".join(["(LOWER(c.name) LIKE ? OR LOWER(c.summary) LIKE ?)"] * len(tokens))
            params: list[Any] = []
            for token in tokens:
                params.extend([f"%{token}%", f"%{token}%"])
            if scope_clauses:
                scope_sql = " AND ".join(scope_clauses)
                seed_sql = (
                    f"SELECT DISTINCT c.concept_id FROM concepts c "
                    f"JOIN concept_mentions m ON m.concept_id = c.concept_id "
                    f"JOIN artifacts a ON a.artifact_id = m.artifact_id "
                    f"WHERE ({where}) AND {scope_sql} ORDER BY c.name LIMIT ?"
                )
                params.extend(scope_params)
            else:
                seed_sql = (
                    f"SELECT c.concept_id FROM concepts c WHERE {where} ORDER BY c.name LIMIT ?"
                )
            params.append(max_concepts)
            seed_rows = conn.execute(seed_sql, params).fetchall()
            collected = {str(r["concept_id"]) for r in seed_rows}
            if not collected:
                return empty

            allowed_concept_ids: set[str] | None = None
            if scope_clauses:
                scope_sql = " AND ".join(scope_clauses)
                allowed_concept_ids = {
                    str(r["concept_id"])
                    for r in conn.execute(
                        f"SELECT DISTINCT m.concept_id FROM concept_mentions m "
                        f"JOIN artifacts a ON a.artifact_id = m.artifact_id WHERE {scope_sql}",
                        scope_params,
                    ).fetchall()
                }

            frontier = list(collected)[:20]
            for _ in range(max(0, max_hops)):
                if not frontier:
                    break
                placeholders = ",".join("?" for _ in frontier)
                neighbor_rows = conn.execute(
                    f"""
                    SELECT from_concept_id, to_concept_id FROM concept_edges
                    WHERE from_concept_id IN ({placeholders})
                       OR to_concept_id IN ({placeholders})
                    LIMIT 200
                    """,
                    [*frontier, *frontier],
                ).fetchall()
                next_frontier: list[str] = []
                for row in neighbor_rows:
                    for cid in (str(row["from_concept_id"]), str(row["to_concept_id"])):
                        if allowed_concept_ids is not None and cid not in allowed_concept_ids:
                            continue
                        if cid not in collected:
                            collected.add(cid)
                            if len(collected) >= max_concepts:
                                break
                            next_frontier.append(cid)
                frontier = next_frontier[:20]
                if len(collected) >= max_concepts:
                    break

            ids = sorted(collected)
            id_placeholders = ",".join("?" for _ in ids)
            concept_rows = conn.execute(
                f"""
                SELECT concept_id, name, type, summary FROM concepts
                WHERE concept_id IN ({id_placeholders}) ORDER BY name
                """,
                ids,
            ).fetchall()
            concepts = [
                {
                    "concept_id": str(r["concept_id"]),
                    "name": str(r["name"]),
                    "type": str(r["type"]),
                    "summary": str(r["summary"]),
                }
                for r in concept_rows
            ]

            edge_rows = conn.execute(
                f"""
                SELECT e.from_concept_id, e.to_concept_id, e.relation, e.weight,
                       f.name AS from_name, t.name AS to_name
                FROM concept_edges e
                JOIN concepts f ON f.concept_id = e.from_concept_id
                JOIN concepts t ON t.concept_id = e.to_concept_id
                WHERE (e.from_concept_id IN ({id_placeholders})
                   OR e.to_concept_id IN ({id_placeholders}))
                ORDER BY e.weight DESC LIMIT 80
                """,
                [*ids, *ids],
            ).fetchall()
            edges = [
                {
                    "from_concept_id": str(r["from_concept_id"]),
                    "to_concept_id": str(r["to_concept_id"]),
                    "from_name": str(r["from_name"]),
                    "to_name": str(r["to_name"]),
                    "relation": str(r["relation"]),
                    "weight": float(r["weight"]),
                }
                for r in edge_rows
                if allowed_concept_ids is None
                or (
                    str(r["from_concept_id"]) in allowed_concept_ids
                    and str(r["to_concept_id"]) in allowed_concept_ids
                )
            ]

            if scope_clauses:
                scope_sql = " AND ".join(scope_clauses)
                chunk_rows = conn.execute(
                    f"""
                    SELECT DISTINCT m.chunk_id FROM concept_mentions m
                    JOIN artifacts a ON a.artifact_id = m.artifact_id
                    WHERE m.concept_id IN ({id_placeholders}) AND {scope_sql}
                    ORDER BY m.chunk_id LIMIT ?
                    """,
                    [*ids, *scope_params, max_chunks],
                ).fetchall()
            else:
                chunk_rows = conn.execute(
                    f"""
                    SELECT DISTINCT chunk_id FROM concept_mentions
                    WHERE concept_id IN ({id_placeholders}) ORDER BY chunk_id LIMIT ?
                    """,
                    [*ids, max_chunks],
                ).fetchall()
            return GraphContext(
                concepts=concepts,
                edges=edges,
                chunk_ids=[str(r["chunk_id"]) for r in chunk_rows],
            )

    def graph_stats(self) -> dict[str, int]:
        """Return concept graph row counts for health/stats surfaces."""
        if not self.db_path.exists():
            return {
                "concepts": 0,
                "concept_edges": 0,
                "concept_mentions": 0,
                "extracted_chunks": 0,
                "summary_nodes": 0,
            }
        with self.connect(read_only=True) as conn:
            if not self._graph_tables_ready(conn):
                return {
                    "concepts": 0,
                    "concept_edges": 0,
                    "concept_mentions": 0,
                    "extracted_chunks": 0,
                    "summary_nodes": 0,
                }
            counts = {}
            for table in (
                "concepts",
                "concept_edges",
                "concept_mentions",
                "concept_extraction_state",
            ):
                counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            summary_nodes = (
                int(conn.execute("SELECT COUNT(*) FROM summary_nodes").fetchone()[0])
                if self._has_table(conn, "summary_nodes")
                else 0
            )
            return {
                "concepts": counts["concepts"],
                "concept_edges": counts["concept_edges"],
                "concept_mentions": counts["concept_mentions"],
                "extracted_chunks": counts["concept_extraction_state"],
                "summary_nodes": summary_nodes,
            }

    # ---- RAPTOR summaries + HippoRAG graph data ---------------------------------------

    def get_summary_node_ids(self) -> set[str]:
        """Return already-summarized node ids so RAPTOR runs are resumable."""
        if not self.db_path.exists():
            return set()
        with self.connect(read_only=True) as conn:
            if not self._has_table(conn, "summary_nodes"):
                return set()
            return {
                str(r["summary_id"]) for r in conn.execute("SELECT summary_id FROM summary_nodes")
            }

    def get_summary_extracted_hashes(self, pass_name: str) -> dict[str, str]:
        """Return {summary_id: content_hash} already processed by a summary pass."""
        if not self.db_path.exists():
            return {}
        with self.connect(read_only=True) as conn:
            if not self._has_table(conn, "summary_extraction_state"):
                return {}
            rows = conn.execute(
                "SELECT summary_id, content_hash FROM summary_extraction_state WHERE pass_name = ?",
                (pass_name,),
            ).fetchall()
            return {str(r["summary_id"]): str(r["content_hash"]) for r in rows}

    def _ensure_provenance_columns(self, conn: sqlite3.Connection) -> None:
        """Idempotently add model_name and effort columns for KG model provenance."""
        for table in ("summary_nodes", "summary_extraction_state"):
            if not self._has_table(conn, table):
                continue
            cols = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if "model_name" not in cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN model_name TEXT NOT NULL DEFAULT ''")
            if "effort" not in cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN effort TEXT NOT NULL DEFAULT ''")

    def record_summary_extraction_state(self, states: Collection[ExtractionStateRecord]) -> None:
        """Persist resumable state rows for Summary-First ontology passes."""
        if not states:
            return
        now = datetime.now(UTC).isoformat()
        with self.connect(read_only=False) as conn:
            self._ensure_schema(conn)
            self._ensure_provenance_columns(conn)
            conn.executemany(
                """
                INSERT INTO summary_extraction_state
                    (summary_id, content_hash, pass_name, extracted_at, model_name, effort)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(summary_id, pass_name) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    extracted_at = excluded.extracted_at,
                    model_name = excluded.model_name,
                    effort = excluded.effort
                """,
                [
                    (s.chunk_id, s.content_hash, s.pass_name, now, s.model_name, s.effort)
                    for s in states
                ],
            )

    def iter_summary_nodes(
        self,
        *,
        artifact_id: str | None = None,
        title: str | None = None,
        level: int | None = 0,
        limit: int | None = None,
    ) -> list[SummaryNodeRecord]:
        """Read RAPTOR summary nodes for Summary-First ontology extraction."""
        if not self.db_path.exists():
            return []
        with self.connect(read_only=True) as conn:
            if not self._has_table(conn, "summary_nodes"):
                return []
            clauses: list[str] = []
            params: list[Any] = []
            if artifact_id:
                clauses.append("s.artifact_id = ?")
                params.append(artifact_id)
            if title:
                clauses.append("LOWER(a.title) LIKE LOWER(?)")
                params.append(f"%{title.strip()}%")
            if level is not None:
                clauses.append("s.level = ?")
                params.append(int(level))
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            limit_sql = ""
            if limit is not None and limit > 0:
                limit_sql = "LIMIT ?"
                params.append(int(limit))
            rows = conn.execute(
                f"""
                SELECT s.summary_id, s.artifact_id, s.level, s.parent_id,
                       s.title, s.summary_text, s.embedding_blob
                FROM summary_nodes s
                LEFT JOIN artifacts a ON a.artifact_id = s.artifact_id
                {where}
                ORDER BY s.artifact_id, s.level, s.summary_id
                {limit_sql}
                """,
                params,
            ).fetchall()
            return [
                SummaryNodeRecord(
                    summary_id=str(r["summary_id"]),
                    artifact_id=str(r["artifact_id"]),
                    level=int(r["level"]),
                    parent_id=str(r["parent_id"]) if r["parent_id"] is not None else None,
                    title=str(r["title"]),
                    summary_text=str(r["summary_text"]),
                    embedding_blob=bytes(r["embedding_blob"])
                    if r["embedding_blob"] is not None
                    else None,
                )
                for r in rows
            ]

    def upsert_summary_nodes(self, nodes: Collection[SummaryNodeRecord]) -> None:
        """Commit a batch of RAPTOR summary nodes in one WAL transaction."""
        if not nodes:
            return
        with self.connect(read_only=False) as conn:
            self._ensure_schema(conn)
            self._ensure_provenance_columns(conn)
            conn.executemany(
                """
                INSERT INTO summary_nodes
                    (summary_id, artifact_id, level, parent_id, title, summary_text,
                     embedding_blob, model_name, effort)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(summary_id) DO UPDATE SET
                    level = excluded.level,
                    parent_id = excluded.parent_id,
                    title = excluded.title,
                    summary_text = excluded.summary_text,
                    embedding_blob = COALESCE(summary_nodes.embedding_blob,
                                              excluded.embedding_blob),
                    model_name = excluded.model_name,
                    effort = excluded.effort
                """,
                [
                    (
                        n.summary_id,
                        n.artifact_id,
                        n.level,
                        n.parent_id,
                        n.title,
                        n.summary_text,
                        n.embedding_blob,
                        n.model_name,
                        n.effort,
                    )
                    # Parents (higher levels) must exist before children reference them.
                    for n in sorted(nodes, key=lambda node: node.level, reverse=True)
                ],
            )
            conn.commit()

    def get_summary_nodes(
        self,
        *,
        artifact_id: str | None = None,
        level: int | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return RAPTOR summary nodes with xref provenance and decoded vectors."""
        if not self.db_path.exists():
            return []
        with self.connect(read_only=True) as conn:
            if not self._has_table(conn, "summary_nodes"):
                return []
            sql = """
                SELECT s.summary_id, s.artifact_id, s.level, s.parent_id, s.title,
                       s.summary_text, s.embedding_blob, a.xref_id, a.title AS artifact_title
                FROM summary_nodes s
                JOIN artifacts a ON a.artifact_id = s.artifact_id
                WHERE 1 = 1
            """
            params: list[Any] = []
            if artifact_id:
                sql += " AND s.artifact_id = ?"
                params.append(artifact_id)
            if level is not None:
                sql += " AND s.level = ?"
                params.append(level)
            sql += " ORDER BY s.level, s.title LIMIT ?"
            params.append(limit)
            return [
                {
                    "summary_id": str(r["summary_id"]),
                    "artifact_id": str(r["artifact_id"]),
                    "level": int(r["level"]),
                    "parent_id": str(r["parent_id"]) if r["parent_id"] else None,
                    "title": str(r["title"]),
                    "summary_text": str(r["summary_text"]),
                    "xref_id": str(r["xref_id"]),
                    "artifact_title": str(r["artifact_title"]),
                    "embedding": (
                        [float(x) for x in np.frombuffer(r["embedding_blob"], dtype=np.float32)]
                        if r["embedding_blob"]
                        else None
                    ),
                }
                for r in conn.execute(sql, params)
            ]

    def summary_context(
        self,
        query_text: str,
        query_embedding: list[float] | None = None,
        *,
        top_k: int = 5,
        clusters: Collection[str] | None = None,
        domains: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Rank RAPTOR summaries by lexical overlap plus optional embeddinggemma cosine."""
        if not self.db_path.exists():
            return []
        words = re.findall(r"[^\W_]+", query_text.lower(), flags=re.UNICODE)
        tokens = [t for t in words if len(t) >= 2][:8]
        if not tokens:
            return []
        with self.connect(read_only=True) as conn:
            if not self._has_table(conn, "summary_nodes"):
                return []
            has_cluster_col = self._has_column(conn, "artifacts", "cluster")
            scope_clauses, scope_params = (
                self._artifact_scope_sql("a", clusters=clusters, domains=domains)
                if has_cluster_col
                else ([], [])
            )
            where = " OR ".join(
                ["(LOWER(s.title) LIKE ? OR LOWER(s.summary_text) LIKE ?)"] * len(tokens)
            )
            params: list[Any] = []
            for token in tokens:
                params.extend([f"%{token}%", f"%{token}%"])
            scope_sql = f" AND {' AND '.join(scope_clauses)}" if scope_clauses else ""
            params.extend(scope_params)
            params.append(60)
            rows = conn.execute(
                f"""
                SELECT s.summary_id, s.artifact_id, s.level, s.parent_id, s.title,
                       s.summary_text, s.embedding_blob, a.xref_id
                FROM summary_nodes s
                JOIN artifacts a ON a.artifact_id = s.artifact_id
                WHERE ({where}){scope_sql} LIMIT ?
                """,
                params,
            ).fetchall()
            q_vec = _normalize_vector(query_embedding) if query_embedding else None
            scored: list[tuple[float, dict[str, Any]]] = []
            for row in rows:
                haystack = f"{row['title']} {row['summary_text']}".lower()
                overlap = sum(1.0 for token in tokens if token in haystack) / len(tokens)
                cosine = 0.0
                if q_vec is not None and row["embedding_blob"]:
                    vec = np.frombuffer(row["embedding_blob"], dtype=np.float32)
                    if vec.shape == q_vec.shape:
                        cosine = float(vec @ q_vec)
                score = overlap + max(0.0, cosine)
                scored.append(
                    (
                        score,
                        {
                            "summary_id": str(row["summary_id"]),
                            "artifact_id": str(row["artifact_id"]),
                            "level": int(row["level"]),
                            "parent_id": str(row["parent_id"]) if row["parent_id"] else None,
                            "title": str(row["title"]),
                            "summary_text": str(row["summary_text"]),
                            "xref_id": str(row["xref_id"]),
                            "score": round(score, 6),
                        },
                    )
                )
            scored.sort(key=lambda item: item[0], reverse=True)
            return [payload for _, payload in scored[:top_k]]

    def concept_graph_data(
        self,
        *,
        clusters: Collection[str] | None = None,
        domains: Collection[str] | None = None,
    ) -> tuple[dict[str, str], list[tuple[str, str, float]]]:
        """Return concept names and weighted edges for NetworkX Personalized PageRank."""
        if not self.db_path.exists():
            return {}, []
        with self.connect(read_only=True) as conn:
            if not self._graph_tables_ready(conn):
                return {}, []
            has_cluster_col = self._has_column(conn, "artifacts", "cluster")
            scope_clauses, scope_params = (
                self._artifact_scope_sql("a", clusters=clusters, domains=domains)
                if has_cluster_col
                else ([], [])
            )
            if scope_clauses:
                scope_sql = " AND ".join(scope_clauses)
                names = {
                    str(r["concept_id"]): str(r["name"])
                    for r in conn.execute(
                        f"""
                        SELECT DISTINCT c.concept_id, c.name
                        FROM concepts c
                        JOIN concept_mentions m ON m.concept_id = c.concept_id
                        JOIN artifacts a ON a.artifact_id = m.artifact_id
                        WHERE {scope_sql}
                        """,
                        scope_params,
                    )
                }
            else:
                names = {
                    str(r["concept_id"]): str(r["name"])
                    for r in conn.execute("SELECT concept_id, name FROM concepts")
                }
            edges = [
                (
                    str(r["from_concept_id"]),
                    str(r["to_concept_id"]),
                    float(r["weight"]),
                )
                for r in conn.execute(
                    "SELECT from_concept_id, to_concept_id, weight FROM concept_edges"
                )
                if str(r["from_concept_id"]) in names and str(r["to_concept_id"]) in names
            ]
            return names, edges

    def concept_artifact_rows(self, concept_id: str) -> list[tuple[str, str]]:
        """Return (artifact_id, title) pairs mentioning a concept, most-mentioned first."""
        if not self.db_path.exists():
            return []
        with self.connect(read_only=True) as conn:
            if not self._graph_tables_ready(conn):
                return []
            rows = conn.execute(
                """
                SELECT a.artifact_id, a.title, COUNT(*) AS cnt
                FROM concept_mentions m
                JOIN artifacts a ON a.artifact_id = m.artifact_id
                WHERE m.concept_id = ?
                GROUP BY a.artifact_id
                ORDER BY cnt DESC, a.title LIMIT 12
                """,
                (concept_id,),
            ).fetchall()
            return [(str(r["artifact_id"]), str(r["title"])) for r in rows]

    def top_concept_ids(self, limit: int = 12) -> list[str]:
        """Return the most-mentioned concept ids for concept-level RAPTOR nodes."""
        if not self.db_path.exists():
            return []
        with self.connect(read_only=True) as conn:
            if not self._graph_tables_ready(conn):
                return []
            rows = conn.execute(
                """
                SELECT c.concept_id FROM concepts c
                LEFT JOIN concept_mentions m ON m.concept_id = c.concept_id
                GROUP BY c.concept_id ORDER BY COUNT(m.chunk_id) DESC, c.name LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [str(r["concept_id"]) for r in rows]

    def chunk_ids_for_concepts(
        self,
        concept_ids: Collection[str],
        *,
        limit: int = 200,
        clusters: Collection[str] | None = None,
        domains: Collection[str] | None = None,
    ) -> list[str]:
        """Return grounded chunk ids for a set of concepts (associative retrieval)."""
        ids = list(concept_ids)
        if not ids or not self.db_path.exists() or len(ids) > 900:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self.connect(read_only=True) as conn:
            if not self._graph_tables_ready(conn):
                return []
            has_cluster_col = self._has_column(conn, "artifacts", "cluster")
            scope_clauses, scope_params = (
                self._artifact_scope_sql("a", clusters=clusters, domains=domains)
                if has_cluster_col
                else ([], [])
            )
            if scope_clauses:
                scope_sql = " AND ".join(scope_clauses)
                rows = conn.execute(
                    f"""
                    SELECT DISTINCT m.chunk_id FROM concept_mentions m
                    JOIN artifacts a ON a.artifact_id = m.artifact_id
                    WHERE m.concept_id IN ({placeholders}) AND {scope_sql}
                    ORDER BY m.chunk_id LIMIT ?
                    """,
                    [*ids, *scope_params, limit],
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT DISTINCT chunk_id FROM concept_mentions
                    WHERE concept_id IN ({placeholders}) ORDER BY chunk_id LIMIT ?
                    """,
                    [*ids, limit],
                ).fetchall()
            return [str(r["chunk_id"]) for r in rows]

    def chunk_ids_for_artifacts(
        self, artifact_ids: Collection[str], *, limit: int = 200
    ) -> list[str]:
        """Return chunk ids inside a set of artifacts (summary-mode retrieval)."""
        ids = list(artifact_ids)
        if not ids or not self.db_path.exists() or len(ids) > 900:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self.connect(read_only=True) as conn:
            rows = conn.execute(
                f"""
                SELECT chunk_id FROM chunks WHERE artifact_id IN ({placeholders})
                ORDER BY chunk_id LIMIT ?
                """,
                [*ids, limit],
            ).fetchall()
            return [str(r["chunk_id"]) for r in rows]

    def concept_seed_ids(
        self,
        query_text: str,
        *,
        limit: int = 12,
        clusters: Collection[str] | None = None,
        domains: Collection[str] | None = None,
    ) -> list[str]:
        """Return concept ids whose name/summary matches the query, mention-count first."""
        if not self.db_path.exists():
            return []
        words = re.findall(r"[^\W_]+", query_text.lower(), flags=re.UNICODE)
        tokens = [t for t in words if len(t) >= 2][:8]
        if not tokens:
            return []
        with self.connect(read_only=True) as conn:
            if not self._graph_tables_ready(conn):
                return []
            has_cluster_col = self._has_column(conn, "artifacts", "cluster")
            scope_clauses, scope_params = (
                self._artifact_scope_sql("a", clusters=clusters, domains=domains)
                if has_cluster_col
                else ([], [])
            )
            where = " OR ".join(["(LOWER(c.name) LIKE ? OR LOWER(c.summary) LIKE ?)"] * len(tokens))
            params: list[Any] = []
            for token in tokens:
                params.extend([f"%{token}%", f"%{token}%"])
            if scope_clauses:
                scope_sql = " AND ".join(scope_clauses)
                params.extend(scope_params)
                params.append(limit)
                rows = conn.execute(
                    f"""
                    SELECT c.concept_id FROM concepts c
                    JOIN concept_mentions m ON m.concept_id = c.concept_id
                    JOIN artifacts a ON a.artifact_id = m.artifact_id
                    WHERE ({where}) AND {scope_sql}
                    GROUP BY c.concept_id
                    ORDER BY COUNT(m.chunk_id) DESC, c.name LIMIT ?
                    """,
                    params,
                ).fetchall()
            else:
                params.append(limit)
                rows = conn.execute(
                    f"""
                    SELECT c.concept_id FROM concepts c
                    LEFT JOIN concept_mentions m ON m.concept_id = c.concept_id
                    WHERE {where}
                    GROUP BY c.concept_id
                    ORDER BY COUNT(m.chunk_id) DESC, c.name LIMIT ?
                    """,
                    params,
                ).fetchall()
            return [str(r["concept_id"]) for r in rows]
