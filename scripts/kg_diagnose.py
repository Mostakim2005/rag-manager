"""Read-only diagnostic report generator for RAG Manager Stages 0, 3, and 4.

Inspects SQLite WAL data (strictly read-only) for embedding/text anomalies (Stage 0),
RAPTOR summary anomalies (Stage 3), and Learning-Ontology schema/density anomalies
(Stage 4), then writes a compact Markdown report to ``%USERPROFILE%\\Downloads\\``.

Usage:
  uv run python scripts/kg_diagnose.py
  uv run python scripts/kg_diagnose.py --stage summary_ontology --artifact-id art_f53b83f5d775
  uv run python scripts/kg_diagnose.py --stage embedding --note "Found garbled PDF glyphs" --json
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_manager.clusters import parse_cluster_filter
from rag_manager.config import RagConfig
from rag_manager.graph import LEARNING_RELATIONS
from rag_manager.kg_pipeline import KgPipelineManager
from rag_manager.service import RagService

ALLOWED_CONCEPT_TYPES = frozenset({"entity", "concept", "theme", "method", "skill"})
WEIGHT_MIN = 0.70
WEIGHT_MAX = 1.00
_MD_NOISE_RE = re.compile(r"(^|\n)\s{0,3}#{1,6}\s|```")


def _default_report_path() -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return Path.home() / "Downloads" / f"rag-manager-kg-diagnostic-{stamp}.md"


def _sanitize_snippet(text: str, limit: int = 120) -> str:
    collapsed = " ".join(text.split())
    return (collapsed[:limit] + "...") if len(collapsed) > limit else collapsed


def _diagnose_stage0(
    conn: sqlite3.Connection,
    books: list[dict[str, Any]],
    artifact_id: str | None,
) -> dict[str, Any]:
    scoped = [b for b in books if artifact_id is None or b["artifact_id"] == artifact_id]
    no_text = [
        {"artifact_id": b["artifact_id"], "title": b["title"]}
        for b in scoped
        if b["text_quality"] == "no_text"
    ]
    mojibake: list[dict[str, Any]] = []
    for b in scoped:
        if b["text_quality"] != "mojibake":
            continue
        row = (
            conn.execute(
                "SELECT text_content FROM chunks WHERE artifact_id = ? AND modality = 'text' "
                "ORDER BY chunk_index LIMIT 1 OFFSET 15",
                (b["artifact_id"],),
            ).fetchone()
            or conn.execute(
                "SELECT text_content FROM chunks WHERE artifact_id = ? AND modality = 'text' "
                "ORDER BY chunk_index LIMIT 1",
                (b["artifact_id"],),
            ).fetchone()
        )
        snippet = _sanitize_snippet(str(row["text_content"])) if row else ""
        mojibake.append(
            {
                "artifact_id": b["artifact_id"],
                "title": b["title"],
                "text_chunks": b["text_chunks"],
                "snippet": snippet,
            }
        )

    where_art = "WHERE artifact_id = ?" if artifact_id else ""
    params: tuple[Any, ...] = (artifact_id,) if artifact_id else ()
    bad_blobs = conn.execute(
        f"""
        SELECT artifact_id, COUNT(*) AS cnt
        FROM chunks
        {where_art}
        {"AND" if where_art else "WHERE"} (
            embedding_blob IS NULL
            OR LENGTH(embedding_blob) = 0
            OR embedding_dim <= 0
            OR LENGTH(embedding_blob) != embedding_dim * 4
            OR TRIM(embedding_model) = ''
        )
        GROUP BY artifact_id
        ORDER BY cnt DESC
        LIMIT 15
        """,
        params,
    ).fetchall()
    dim_models = conn.execute(
        f"""
        SELECT embedding_model, embedding_dim, COUNT(*) AS cnt
        FROM chunks
        {where_art}
        GROUP BY embedding_model, embedding_dim
        ORDER BY cnt DESC
        """,
        params,
    ).fetchall()
    cluster_counts = Counter(str(b.get("cluster") or "general") for b in scoped)
    domain_counts = Counter(str(b.get("domain") or "Unknown") for b in scoped if b.get("domain"))
    return {
        "books_scanned": len(scoped),
        "clusters": dict(cluster_counts),
        "top_domains": [{"domain": k, "books": v} for k, v in domain_counts.most_common(12)],
        "no_text_books": no_text,
        "mojibake_books": mojibake,
        "bad_embedding_chunks": [dict(r) for r in bad_blobs],
        "embedding_models": [dict(r) for r in dim_models],
    }


def _diagnose_stage3(
    conn: sqlite3.Connection,
    books: list[dict[str, Any]],
    artifact_id: str | None,
) -> dict[str, Any]:
    scoped = [b for b in books if artifact_id is None or b["artifact_id"] == artifact_id]
    pending_clean = [
        {"artifact_id": b["artifact_id"], "title": b["title"], "text_chunks": b["text_chunks"]}
        for b in scoped
        if b["text_quality"] == "ok" and b["raptor_nodes"] == 0
    ]

    where_art = "WHERE s.artifact_id = ?" if artifact_id else ""
    params: tuple[Any, ...] = (artifact_id,) if artifact_id else ()
    nodes = conn.execute(
        f"""
        SELECT s.summary_id, s.artifact_id, s.level, s.title, s.summary_text,
               LENGTH(COALESCE(s.embedding_blob, X'')) AS blob_len,
               COALESCE(s.model_name, '') AS model_name,
               COALESCE(s.effort, '') AS effort
        FROM summary_nodes s
        {where_art}
        """,
        params,
    ).fetchall()

    l0_by_art: Counter[str] = Counter()
    l1_by_art: Counter[str] = Counter()
    missing_emb: list[str] = []
    short_summaries: list[dict[str, Any]] = []
    markdown_leak: list[str] = []
    missing_prov: list[str] = []
    prov_counts: Counter[tuple[str, str]] = Counter()

    for n in nodes:
        aid = str(n["artifact_id"])
        lvl = int(n["level"])
        if lvl == 0:
            l0_by_art[aid] += 1
        elif lvl == 1:
            l1_by_art[aid] += 1
        if int(n["blob_len"]) == 0:
            missing_emb.append(str(n["summary_id"]))
        text = str(n["summary_text"] or "")
        if len(text.strip()) < 80:
            short_summaries.append({"summary_id": n["summary_id"], "chars": len(text.strip())})
        if _MD_NOISE_RE.search(text):
            markdown_leak.append(str(n["summary_id"]))
        m_name = str(n["model_name"]).strip()
        eff = str(n["effort"]).strip()
        if not m_name or not eff:
            missing_prov.append(str(n["summary_id"]))
        prov_counts[(m_name or "<unset>", eff or "<unset>")] += 1

    l0_without_l1 = [aid for aid, cnt in l0_by_art.items() if cnt > 0 and l1_by_art[aid] == 0]
    l1_without_l0 = [aid for aid, cnt in l1_by_art.items() if cnt > 0 and l0_by_art[aid] == 0]
    return {
        "total_summary_nodes": len(nodes),
        "clean_books_missing_raptor": pending_clean[:15],
        "clean_books_missing_raptor_count": len(pending_clean),
        "l0_without_l1": l0_without_l1,
        "l1_without_l0": l1_without_l0,
        "missing_embedding_count": len(missing_emb),
        "missing_embedding_sample": missing_emb[:10],
        "short_summary_count": len(short_summaries),
        "short_summary_sample": short_summaries[:10],
        "markdown_leak_count": len(markdown_leak),
        "markdown_leak_sample": markdown_leak[:10],
        "missing_provenance_count": len(missing_prov),
        "provenance_breakdown": [
            {"model_name": k[0], "effort": k[1], "nodes": v} for k, v in prov_counts.most_common()
        ],
    }


def _diagnose_stage4(
    conn: sqlite3.Connection,
    books: list[dict[str, Any]],
    artifact_id: str | None,
) -> dict[str, Any]:
    scoped = [b for b in books if artifact_id is None or b["artifact_id"] == artifact_id]
    partial_books = [
        {
            "artifact_id": b["artifact_id"],
            "title": b["title"],
            "ontology_done": b["ontology_done"],
            "raptor_nodes": b["raptor_nodes"],
        }
        for b in scoped
        if 0 < b["ontology_done"] < b["raptor_nodes"]
    ]

    allowed_rels = set(LEARNING_RELATIONS)
    if artifact_id:
        sids = [
            str(r[0])
            for r in conn.execute(
                "SELECT summary_id FROM summary_nodes WHERE artifact_id = ?", (artifact_id,)
            )
        ]
        if sids:
            marks = ",".join("?" * len(sids))
            edges = conn.execute(
                f"""
                SELECT e.from_concept_id, e.to_concept_id, e.relation, e.weight, e.source_chunk_id,
                       c1.name AS src_name, c1.type AS src_type,
                       c2.name AS dst_name, c2.type AS dst_type
                FROM concept_edges e
                JOIN concepts c1 ON c1.concept_id = e.from_concept_id
                JOIN concepts c2 ON c2.concept_id = e.to_concept_id
                WHERE e.source_chunk_id IN ({marks})
                """,
                sids,
            ).fetchall()
        else:
            edges = []
    else:
        edges = conn.execute(
            """
            SELECT e.from_concept_id, e.to_concept_id, e.relation, e.weight, e.source_chunk_id,
                   c1.name AS src_name, c1.type AS src_type,
                   c2.name AS dst_name, c2.type AS dst_type
            FROM concept_edges e
            JOIN concepts c1 ON c1.concept_id = e.from_concept_id
            JOIN concepts c2 ON c2.concept_id = e.to_concept_id
            WHERE e.source_chunk_id LIKE 'sum_%'
               OR e.source_chunk_id LIKE 'raptor:%'
               OR e.source_chunk_id IS NULL
            """
        ).fetchall()

    null_src_edges = [dict(r) for r in edges if not r["source_chunk_id"]]
    bad_rels = [
        {
            "src": r["src_name"],
            "relation": r["relation"],
            "dst": r["dst_name"],
            "source_chunk_id": r["source_chunk_id"],
        }
        for r in edges
        if str(r["relation"]) not in allowed_rels
    ]
    bad_weights = [
        {
            "src": r["src_name"],
            "relation": r["relation"],
            "dst": r["dst_name"],
            "weight": float(r["weight"]),
        }
        for r in edges
        if not WEIGHT_MIN <= float(r["weight"]) <= WEIGHT_MAX
    ]

    bad_type_rows = conn.execute(
        f"""
        SELECT c.type, COUNT(*) AS cnt
        FROM concepts c
        WHERE LOWER(c.type) NOT IN ({",".join("?" * len(ALLOWED_CONCEPT_TYPES))})
          AND EXISTS (
              SELECT 1 FROM concept_edges e
              WHERE (e.from_concept_id = c.concept_id OR e.to_concept_id = c.concept_id)
                AND (
                    e.source_chunk_id LIKE 'sum_%'
                    OR e.source_chunk_id LIKE 'raptor:%'
                    OR e.source_chunk_id IS NULL
                )
          )
        GROUP BY c.type
        ORDER BY cnt DESC
        """,
        tuple(sorted(ALLOWED_CONCEPT_TYPES)),
    ).fetchall()

    # Per-book density + weight calibration for completed Stage 4 books
    book_stats: list[dict[str, Any]] = []
    for b in scoped:
        if b["ontology_done"] <= 0:
            continue
        aid = b["artifact_id"]
        sids = [
            str(r[0])
            for r in conn.execute(
                "SELECT summary_id FROM summary_nodes WHERE artifact_id = ? AND level = 0", (aid,)
            )
        ]
        if not sids:
            continue
        marks = ",".join("?" * len(sids))
        b_edges = conn.execute(
            f"SELECT weight, source_chunk_id FROM concept_edges WHERE source_chunk_id IN ({marks})",
            sids,
        ).fetchall()
        edge_cnt = len(b_edges)
        flat_one = sum(1 for r in b_edges if abs(float(r["weight"]) - 1.0) < 1e-6)
        density = edge_cnt / max(1, len(sids))
        book_stats.append(
            {
                "artifact_id": aid,
                "title": b["title"],
                "l0": len(sids),
                "ontology_done": b["ontology_done"],
                "edges": edge_cnt,
                "edges_per_l0": round(density, 2),
                "pct_weight_1_0": round(100.0 * flat_one / max(1, edge_cnt), 1),
            }
        )

    prov_rows = conn.execute(
        """
        SELECT model_name, effort, COUNT(*) AS summaries
        FROM summary_extraction_state
        WHERE pass_name = 'summary_ontology'
        GROUP BY model_name, effort
        ORDER BY summaries DESC
        """
    ).fetchall()

    return {
        "partial_books": partial_books,
        "edges_inspected": len(edges),
        "null_source_chunk_id_count": len(null_src_edges),
        "null_source_chunk_id_sample": [
            {
                "src": r["src_name"],
                "relation": r["relation"],
                "dst": r["dst_name"],
            }
            for r in null_src_edges[:10]
        ],
        "invalid_relation_count": len(bad_rels),
        "invalid_relation_sample": bad_rels[:10],
        "out_of_range_weight_count": len(bad_weights),
        "out_of_range_weight_sample": bad_weights[:10],
        "invalid_concept_types_global": [dict(r) for r in bad_type_rows],
        "book_density": book_stats,
        "provenance_breakdown": [dict(r) for r in prov_rows],
    }


def _render_markdown(
    report: dict[str, Any],
    *,
    db_path: Path,
    stage: str,
    cluster: str | None,
    artifact_id: str | None,
    note: str | None,
) -> str:
    lines: list[str] = [
        "# RAG Manager KG Diagnostic Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at']}`",
        f"- **Database:** `{db_path}` ({report['db_size_mb']} MB)",
        (
            f"- **Scope:** stage=`{stage}`, cluster=`{cluster or 'all'}`, "
            f"artifact_id=`{artifact_id or 'ALL'}`"
        ),
    ]
    if note:
        lines.append(f"- **Agent Note:** {note}")
    lines.extend(["", "## Summary Status", ""])

    if "stage0" in report:
        s0 = report["stage0"]
        lines.extend(
            [
                "### Stage 0 (Text & Embeddings)",
                f"- Books scanned: `{s0['books_scanned']}` | "
                f"`no_text`: `{len(s0['no_text_books'])}` | "
                f"`mojibake`: `{len(s0['mojibake_books'])}` | "
                f"Bad embedding chunks: `{len(s0['bad_embedding_chunks'])}`",
                f"- Clusters: `{s0.get('clusters', {})}`",
                f"- Embedding models: `{s0['embedding_models']}`",
            ]
        )
        if s0["mojibake_books"]:
            lines.append("- Mojibake books:")
            for item in s0["mojibake_books"][:10]:
                lines.append(
                    f"  - `{item['artifact_id']}` ({item['title']}, "
                    f"{item['text_chunks']} chunks): `{item['snippet']}`"
                )
        if s0["no_text_books"]:
            lines.append("- No-text books (needs OCR):")
            for item in s0["no_text_books"][:10]:
                lines.append(f"  - `{item['artifact_id']}` ({item['title']})")
        if s0["bad_embedding_chunks"]:
            lines.append(f"- Bad embedding blobs: `{s0['bad_embedding_chunks']}`")
        lines.append("")

    if "stage3" in report:
        s3 = report["stage3"]
        lines.extend(
            [
                "### Stage 3 (RAPTOR Summaries)",
                (
                    f"- Total nodes: `{s3['total_summary_nodes']}` | "
                    f"Clean books missing RAPTOR: `{s3['clean_books_missing_raptor_count']}`"
                ),
                (
                    f"- L0 without L1: `{s3['l0_without_l1']}` | "
                    f"L1 without L0: `{s3['l1_without_l0']}`"
                ),
                (
                    f"- Missing embeddings: `{s3['missing_embedding_count']}` | "
                    f"Short (<80 chars): `{s3['short_summary_count']}` | "
                    f"Markdown leakage: `{s3['markdown_leak_count']}` | "
                    f"Missing provenance: `{s3['missing_provenance_count']}`"
                ),
                f"- Provenance: `{s3['provenance_breakdown']}`",
                "",
            ]
        )

    if "stage4" in report:
        s4 = report["stage4"]
        lines.extend(
            [
                "### Stage 4 (Summary-Ontology)",
                (
                    f"- Edges inspected: `{s4['edges_inspected']}` | "
                    f"`source_chunk_id IS NULL`: `{s4['null_source_chunk_id_count']}` | "
                    f"Invalid relations: `{s4['invalid_relation_count']}` | "
                    f"Out-of-range weights: `{s4['out_of_range_weight_count']}`"
                ),
                f"- Invalid global concept types: `{s4['invalid_concept_types_global']}`",
                f"- Partial Stage 4 books: `{s4['partial_books']}`",
                f"- Provenance: `{s4['provenance_breakdown']}`",
            ]
        )
        if s4["book_density"]:
            lines.extend(
                [
                    "",
                    "| artifact_id | Book | L0 | Edges | Edges/L0 | % Weight=1.0 |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for b in s4["book_density"]:
                lines.append(
                    f"| `{b['artifact_id']}` | {b['title'][:45]} | {b['l0']} | "
                    f"{b['edges']} | {b['edges_per_l0']} | {b['pct_weight_1_0']}% |"
                )
        lines.append("")

    bench_tail = report.get("bench_tail", [])
    if bench_tail:
        lines.extend(["## Recent `data/kg_model_bench.jsonl` Entries", "```json"])
        lines.extend(bench_tail)
        lines.extend(["```", ""])

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose RAG Manager Stage 0/3/4 health.")
    parser.add_argument(
        "--stage",
        choices=("all", "embedding", "raptor", "summary_ontology"),
        default="all",
    )
    parser.add_argument(
        "--cluster",
        default="",
        help="Optional topic cluster filter: academic, cognition, general, or comma list.",
    )
    parser.add_argument("--artifact-id", default=None)
    parser.add_argument("--note", default=None, help="Optional anomaly note from the active model.")
    parser.add_argument("--out", default=None, help="Override Markdown report output path.")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    allowed_clusters = parse_cluster_filter(args.cluster or None)
    svc = RagService(RagConfig.from_environment())
    mgr = KgPipelineManager(svc)
    books = mgr.list_books()
    if allowed_clusters is not None:
        allowed_set = set(allowed_clusters)
        books = [b for b in books if str(b.get("cluster") or "general").lower() in allowed_set]
    db_path = svc.store.db_path
    db_size_mb = round(db_path.stat().st_size / (1024 * 1024), 2) if db_path.exists() else 0.0

    report: dict[str, Any] = {
        "ok": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "db_size_mb": db_size_mb,
    }
    with svc.store.connect(read_only=True) as conn:
        if args.stage in ("all", "embedding"):
            report["stage0"] = _diagnose_stage0(conn, books, args.artifact_id)
        if args.stage in ("all", "raptor"):
            report["stage3"] = _diagnose_stage3(conn, books, args.artifact_id)
        if args.stage in ("all", "summary_ontology"):
            report["stage4"] = _diagnose_stage4(conn, books, args.artifact_id)

    bench_path = Path("data/kg_model_bench.jsonl")
    if bench_path.exists():
        report["bench_tail"] = bench_path.read_text(encoding="utf-8").splitlines()[-5:]

    out_path = Path(args.out) if args.out else _default_report_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        _render_markdown(
            report,
            db_path=db_path,
            stage=args.stage,
            cluster=args.cluster or None,
            artifact_id=args.artifact_id,
            note=args.note,
        ),
        encoding="utf-8",
    )
    svc.close()

    if args.as_json:
        print(json.dumps({"ok": True, "report_path": str(out_path), **report}, ensure_ascii=False))
    else:
        print(f"Diagnostic report written to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
