"""Resumable Stage 0 -> Stage 1 -> Stage 2 sequential batch runner with KG handoff.

Reads a JSON manifest produced by ``scripts/select_books.py --out <manifest.json>``,
checks Ollama health first, skips any already-embedded books, embeds sequentially via
``rag-manager ingest-book --images none --profile cool`` (Stage 0 embedding + automatic
Stage 1 structural concept extraction, forwarding to :27130 if running), then runs
Stage 2 verification sequentially (``s2_reranker_ready`` check + live offline Stage 2
reranker smoke benchmark + ``kg_diagnose.py --stage embedding`` on anomalies), logs
progress to ``data/embed_batch_log.jsonl``, and prints Stage 3 / Stage 4 next steps.

Usage:
  uv run python scripts/embed_batch.py --manifest data/book_batch.json
  uv run python scripts/embed_batch.py --manifest data/book_batch.json --limit 5 --profile cool
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_manager.benchmark import DEFAULT_STUDY_QUERIES, run_reranker_benchmark
from rag_manager.config import RagConfig
from rag_manager.kg_pipeline import KgPipelineManager
from rag_manager.service import RagService


def _progress_bar(done: int, total: int, width: int = 10) -> str:
    filled = int(round(width * done / max(1, total)))
    return "#" * filled + "-" * (width - filled)


def _derive_stage2_queries(titles: list[str], max_queries: int = 3) -> list[str]:
    queries: list[str] = []
    for title in titles:
        words = [w for w in title.replace(":", " ").replace("-", " ").split() if len(w) > 1]
        if words:
            queries.append(" ".join(words[:5]))
        if len(queries) >= max_queries:
            break
    if not queries:
        return list(DEFAULT_STUDY_QUERIES[:max_queries])
    return queries


def _run_stage2_package_check(
    *,
    batch_artifact_ids: set[str],
    batch_titles: list[str],
    failed_count: int,
    as_json: bool,
) -> dict[str, Any]:
    """Verify Stage 0-2 readiness and run a live Stage 2 reranker smoke benchmark."""
    svc = RagService(RagConfig.from_environment())
    try:
        stages = KgPipelineManager(svc).list_books()
        title_set = {t.strip().lower() for t in batch_titles if t.strip()}
        matched = [
            row
            for row in stages
            if row["artifact_id"] in batch_artifact_ids
            or (not batch_artifact_ids and str(row["title"]).strip().lower() in title_set)
        ]
        s0_n = sum(1 for row in matched if row["stages"]["s0_embedded"])
        s1_n = sum(1 for row in matched if row["stages"]["s1_structural"])
        s2_n = sum(1 for row in matched if row["stages"]["s2_reranker_ready"])
        anomalies = [
            {
                "artifact_id": row["artifact_id"],
                "title": row["title"],
                "text_quality": row["text_quality"],
            }
            for row in matched
            if row["text_quality"] != "ok"
        ]
        reranker_cfg = svc.config.reranker_status()
        queries = _derive_stage2_queries(batch_titles)
        bench = run_reranker_benchmark(svc, queries=queries, top_k=3)
        reranked_hits = sum(1 for row in bench["rows"] if row["reranked"])
    finally:
        svc.close()

    diagnose_report: str | None = None
    if anomalies or failed_count > 0:
        diag_proc = subprocess.run(
            [
                sys.executable,
                "scripts/kg_diagnose.py",
                "--stage",
                "embedding",
                "--note",
                f"Stage 0-2 batch check: anomalies={len(anomalies)}, failed={failed_count}",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if diag_proc.stdout.strip():
            try:
                diag_json = json.loads(diag_proc.stdout.strip().splitlines()[-1])
                diagnose_report = diag_json.get("report_path")
            except json.JSONDecodeError:
                diagnose_report = None

    stage2_ok = (len(anomalies) == 0) and bool(bench.get("ok"))
    result = {
        "ok": stage2_ok,
        "books_checked": len(matched),
        "stage_0_embedded": s0_n,
        "stage_1_structural": s1_n,
        "stage_2_reranker_ready": s2_n,
        "anomalies": anomalies,
        "reranker": reranker_cfg,
        "benchmark": {
            "queries_run": bench["queries_run"],
            "reranked_queries": reranked_hits,
            "slots_changed_total": bench["slots_changed_total"],
            "top1_changed_total": bench["top1_changed_total"],
        },
        "diagnose_report": diagnose_report,
    }
    if not as_json:
        print(
            f"\nStage 0-2 package check: checked={len(matched)}, "
            f"S0={s0_n}, S1={s1_n}, S2_ready={s2_n}, anomalies={len(anomalies)}"
        )
        print(
            f"Stage 2 reranker: enabled={reranker_cfg['enabled']}, "
            f"mode={reranker_cfg['mode']}, top_n={reranker_cfg['top_n']}, "
            f"benchmark={reranked_hits}/{bench['queries_run']} reranked "
            f"(slots_changed={bench['slots_changed_total']}, "
            f"top1_changed={bench['top1_changed_total']})"
        )
        if not reranker_cfg["enabled"]:
            print(
                "Note: RAG_MANAGER_RERANKER_ENABLED is false in this shell; "
                "set RAG_MANAGER_RERANKER_ENABLED=true so search() enables Stage 2 by default."
            )
        if diagnose_report:
            print(f"Diagnostic report saved: {diagnose_report}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Embed shortlisted books sequentially through Stage 0 -> Stage 1 -> Stage 2."
    )
    parser.add_argument("--manifest", required=True, help="JSON manifest from select_books.py.")
    parser.add_argument("--profile", choices=("cool", "balanced"), default="cool")
    parser.add_argument("--images", choices=("none", "auto", "all"), default="none")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for this session.")
    parser.add_argument(
        "--skip-stage2",
        action="store_true",
        help="Skip the post-batch Stage 2 reranker verification and smoke benchmark.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(json.dumps({"ok": False, "error": f"Manifest not found: {manifest_path}"}))
        return 2

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidates: list[dict[str, Any]] = list(payload.get("selected") or [])
    if args.limit > 0:
        candidates = candidates[: args.limit]

    svc = RagService(RagConfig.from_environment())
    try:
        indexed_by_path = svc.store.get_indexed_books_by_path()
        has_pending = any(
            str(item.get("file_path") or "").lower() not in indexed_by_path for item in candidates
        )
        if has_pending:
            health = svc.embedder.health()
            if not health.reachable:
                msg = f"Ollama offline at {svc.config.ollama_url}; start Ollama first."
                print(json.dumps({"ok": False, "error": msg}))
                return 3
    finally:
        svc.close()

    total = len(candidates)
    done = skipped = failed = 0
    cluster_counts: dict[str, int] = {}
    results: list[dict[str, Any]] = []
    batch_artifact_ids: set[str] = set()
    batch_titles: list[str] = []
    aborted_ollama = False
    log_path = Path("data/embed_batch_log.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(candidates, 1):
        fp = str(item.get("file_path") or "")
        title = str(item.get("title") or Path(fp).stem)
        domain = str(item.get("domain") or "")
        cluster = str(item.get("cluster") or "")
        tag = f"{cluster}:{domain}" if (cluster and domain) else (cluster or domain)
        existing = indexed_by_path.get(fp.lower())
        if existing is not None:
            skipped += 1
            if existing.get("artifact_id"):
                batch_artifact_ids.add(str(existing["artifact_id"]))
            batch_titles.append(title)
            if not args.as_json:
                prefix = f" [{tag}]" if tag else ""
                print(
                    f"[{_progress_bar(idx, total)}] {idx}/{total}{prefix} | "
                    f"SKIP (already indexed): {title}"
                )
            continue

        cmd = [
            sys.executable,
            "-m",
            "rag_manager.cli",
            "ingest-book",
            fp,
            "--images",
            args.images,
            "--profile",
            args.profile,
            "--json",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        entry: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "title": title,
            "domain": domain,
            "cluster": cluster,
            "file_path": fp,
            "profile": args.profile,
            "images": args.images,
            "returncode": proc.returncode,
        }
        try:
            parsed = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
        except json.JSONDecodeError:
            parsed = {"raw_stdout": proc.stdout[-400:], "raw_stderr": proc.stderr[-400:]}
        entry["response"] = parsed

        if proc.returncode == 0 and parsed.get("ok"):
            done += 1
            if cluster:
                cluster_counts[cluster] = cluster_counts.get(cluster, 0) + 1
            res_obj = parsed.get("result", {})
            if res_obj.get("artifact_id"):
                batch_artifact_ids.add(str(res_obj["artifact_id"]))
            batch_titles.append(title)
            chunks_n = res_obj.get("total_chunks")
            if chunks_n is None:
                chunks_n = res_obj.get("chunk_count")
            if not args.as_json:
                prefix = f" [{tag}]" if tag else ""
                print(
                    f"[{_progress_bar(idx, total)}] {idx}/{total}{prefix} | {title} "
                    f"(status={res_obj.get('status')}, chunks={chunks_n}, S0+S1 ok)"
                )
        else:
            failed += 1
            err_msg = parsed.get("error") or proc.stderr[-160:]
            if not args.as_json:
                print(f"[{_progress_bar(idx, total)}] {idx}/{total} | FAILED: {title} ({err_msg})")

        with log_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        results.append(entry)

        # Abort cleanly if Ollama went offline instead of failing every remaining book.
        if proc.returncode == 3 or "Ollama" in str(parsed.get("error", "")):
            probe = RagService(RagConfig.from_environment())
            try:
                ollama_up = probe.embedder.health().reachable
            finally:
                probe.close()
            if not ollama_up:
                aborted_ollama = True
                if not args.as_json:
                    print("Ollama went offline mid-batch; stopping cleanly so you can resume.")
                break

    stage_0_2: dict[str, Any] | None = None
    if not args.skip_stage2 and (batch_artifact_ids or batch_titles) and not aborted_ollama:
        stage_0_2 = _run_stage2_package_check(
            batch_artifact_ids=batch_artifact_ids,
            batch_titles=batch_titles,
            failed_count=failed,
            as_json=args.as_json,
        )

    all_ok = failed == 0 and not aborted_ollama and (stage_0_2 is None or bool(stage_0_2["ok"]))
    summary = {
        "ok": all_ok,
        "manifest": str(manifest_path),
        "total": total,
        "embedded_now": done,
        "skipped_existing": skipped,
        "failed": failed,
        "clusters_embedded": cluster_counts,
        "stage_0_2_package": stage_0_2,
        "next_steps": [
            "uv run rag-manager kg-status --json",
            'uv run rag-manager search "<query>" --cluster academic --fts-only --json',
            "Stage 3 (RAPTOR): use docs/modules/kg-harness-prompts.md (STAGE='raptor') "
            "or uv run python cache/kg_harness.py list",
            "Stage 4 (Ontology): use docs/modules/kg-harness-prompts.md (STAGE='summary_ontology') "
            "+ data/_kg4_commit.py",
        ],
    }
    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(
            f"\nBatch finished: embedded={done}, skipped={skipped}, failed={failed}. "
            f"Log: {log_path}"
        )
        if failed > 0 and stage_0_2 is None:
            print("Anomaly detected -> run: uv run python scripts/kg_diagnose.py --stage embedding")
        print("Next KG steps:")
        for step in summary["next_steps"]:
            print(f"  - {step}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
