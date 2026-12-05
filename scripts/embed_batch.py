"""Resumable Stage 0 -> Stage 1 batch embedding runner with KG handoff.

Reads a JSON manifest produced by ``scripts/select_books.py --out <manifest.json>``,
checks Ollama health first, skips any already-embedded books, embeds sequentially via
``rag-manager ingest-book --images none --profile cool`` (which automatically triggers
Stage 1 structural extraction and forwards to :27130 if running), logs progress to
``data/embed_batch_log.jsonl``, and prints the exact Stage 3 / Stage 4 next steps.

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

from rag_manager.config import RagConfig
from rag_manager.service import RagService


def _progress_bar(done: int, total: int, width: int = 10) -> str:
    filled = int(round(width * done / max(1, total)))
    return "#" * filled + "-" * (width - filled)


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed shortlisted books for Stage 0 -> Stage 1.")
    parser.add_argument("--manifest", required=True, help="JSON manifest from select_books.py.")
    parser.add_argument("--profile", choices=("cool", "balanced"), default="cool")
    parser.add_argument("--images", choices=("none", "auto", "all"), default="none")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for this session.")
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
        health = svc.embedder.health()
        if not health.reachable:
            msg = f"Ollama offline at {svc.config.ollama_url}; start Ollama first."
            print(json.dumps({"ok": False, "error": msg}))
            return 3
        indexed_by_path = svc.store.get_indexed_books_by_path()
    finally:
        svc.close()

    total = len(candidates)
    done = skipped = failed = 0
    cluster_counts: dict[str, int] = {}
    results: list[dict[str, Any]] = []
    log_path = Path("data/embed_batch_log.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(candidates, 1):
        fp = str(item.get("file_path") or "")
        title = str(item.get("title") or Path(fp).stem)
        domain = str(item.get("domain") or "")
        cluster = str(item.get("cluster") or "")
        tag = f"{cluster}:{domain}" if (cluster and domain) else (cluster or domain)
        if fp.lower() in indexed_by_path:
            skipped += 1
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
            chunks_n = res_obj.get("total_chunks")
            if chunks_n is None:
                chunks_n = res_obj.get("chunk_count")
            if not args.as_json:
                prefix = f" [{tag}]" if tag else ""
                print(
                    f"[{_progress_bar(idx, total)}] {idx}/{total}{prefix} | {title} "
                    f"(status={res_obj.get('status')}, chunks={chunks_n})"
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
                if not args.as_json:
                    print("Ollama went offline mid-batch; stopping cleanly so you can resume.")
                break

    summary = {
        "ok": failed == 0,
        "manifest": str(manifest_path),
        "total": total,
        "embedded_now": done,
        "skipped_existing": skipped,
        "failed": failed,
        "clusters_embedded": cluster_counts,
        "next_steps": [
            "uv run python scripts/kg_diagnose.py --stage embedding",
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
        if failed > 0:
            print("Anomaly detected -> run: uv run python scripts/kg_diagnose.py --stage embedding")
        print("Next KG steps:")
        for step in summary["next_steps"][1:]:
            print(f"  - {step}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
