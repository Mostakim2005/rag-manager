"""Reproducible Stage 2 reranker benchmark over the local study index.

Compares baseline RRF ordering with the configured Stage 2 reranker using the
real ``RagService.search`` path. All runs are FTS-only by design so the
benchmark stays fully offline (no Ollama / cloud LLM required).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from rag_manager.service import RagService

DEFAULT_STUDY_QUERIES: tuple[str, ...] = (
    "Ohm's law and Kirchhoff's voltage law",
    "Gauss law electric flux",
    "mitosis vs meiosis",
    "working memory cognitive load",
    "opportunity cost in economics",
)

ProgressCB = Callable[[int, int, str], None]


def _brief(hit: dict[str, Any]) -> dict[str, Any]:
    """Keep benchmark output compact but traceable back to an indexed chunk."""
    snippet = " ".join(str(hit.get("text_content") or "").split())
    return {
        "chunk_id": hit.get("chunk_id"),
        "title": hit.get("title"),
        "page": hit.get("page_number"),
        "score": hit.get("rrf_score"),
        "snippet": snippet[:180],
    }


def run_reranker_benchmark(
    service: RagService,
    queries: Sequence[str] = DEFAULT_STUDY_QUERIES,
    *,
    top_k: int = 3,
    progress_cb: ProgressCB | None = None,
) -> dict[str, Any]:
    """Run baseline RRF vs Stage 2 reranking for each query (FTS-only/offline).

    ``rerank=False`` yields the unmodified RRF top-k; ``rerank=True`` widens the
    candidate pool to ``reranker_top_n`` and reranks it back down to top-k using
    the configured reranker (``local_lexical`` or ``http``).
    """
    selected = [q.strip() for q in queries if q.strip()]
    if not selected:
        raise ValueError("At least one benchmark query is required")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    rows: list[dict[str, Any]] = []
    total = len(selected)
    for idx, query in enumerate(selected, start=1):
        if progress_cb is not None:
            progress_cb(idx, total, query)
        before = service.search(query, top_k=top_k, fts_only=True, rerank=False)
        after = service.search(query, top_k=top_k, fts_only=True, rerank=True)
        before_hits = [_brief(hit) for hit in before["hits"]]
        after_hits = [_brief(hit) for hit in after["hits"]]
        before_ids = [hit["chunk_id"] for hit in before_hits]
        after_ids = [hit["chunk_id"] for hit in after_hits]
        rows.append(
            {
                "query": query,
                "mode": before["mode"],
                "candidate_pool": max(top_k, service.config.reranker_top_n)
                if service.config.reranker_enabled
                else top_k,
                "reranked": bool(after["reranked"]),
                "before": before_hits,
                "after": after_hits,
                "slots_changed": sum(a != b for a, b in zip(after_ids, before_ids, strict=False)),
                "top1_changed": bool(before_ids and after_ids and before_ids[0] != after_ids[0]),
            }
        )

    return {
        "ok": True,
        "reranker": service.config.reranker_status(),
        "fts_only": True,
        "top_k": top_k,
        "queries_run": total,
        "slots_changed_total": sum(row["slots_changed"] for row in rows),
        "top1_changed_total": sum(int(row["top1_changed"]) for row in rows),
        "rows": rows,
    }


def render_benchmark(
    report: dict[str, Any],
    *,
    progress_cb: ProgressCB | None = None,
) -> str:
    """Render a benchmark report as a compact, human-readable before/after table."""
    lines: list[str] = []
    reranker = report["reranker"]
    lines.append(
        f"Stage 2 benchmark | mode={reranker['mode']} enabled={reranker['enabled']} "
        f"top_n={reranker['top_n']} | offline FTS5-only | top-{report['top_k']} shown"
    )
    lines.append("")
    for row in report["rows"]:
        lines.append(f"QUERY: {row['query']!r}")
        for label in ("before", "after"):
            heading = "BEFORE (baseline RRF)" if label == "before" else "AFTER (Stage 2 rerank)"
            lines.append(f"  {heading}:")
            hits = row[label]
            if not hits:
                lines.append("    (no hits)")
                continue
            for rank, hit in enumerate(hits, start=1):
                page = f"p.{hit['page']}" if hit.get("page") is not None else "p.?"
                lines.append(
                    f"    {rank}. [{hit['score']:.6f}] {hit['title']} ({page}) {hit['chunk_id']}"
                )
                lines.append(f"       {hit['snippet']}")
        lines.append(
            f"  CHANGED: {row['slots_changed']}/{len(row['after'])} slots "
            f"| top-1 changed: {row['top1_changed']} | candidates: {row['candidate_pool']}"
        )
        lines.append("")
    lines.append(
        f"TOTAL: {report['slots_changed_total']} slots reordered across "
        f"{report['queries_run']} queries | top-1 changed in "
        f"{report['top1_changed_total']} queries"
    )
    return "\n".join(lines)
