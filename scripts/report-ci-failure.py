#!/usr/bin/env python3
"""Shared patch-ready CI failure report generator for GitHub Actions and local-ci.ps1.

Zero third-party dependencies (Python 3 standard library only).
"""

import argparse
import datetime
import json
import os
import pathlib
import re
import subprocess
import sys


def run_cmd(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.stdout.strip()


def resolve_repo_title(fallback_slug: str) -> str:
    agents_md = pathlib.Path("AGENTS.md")
    if agents_md.is_file():
        for line in agents_md.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^\s*[-*]\s+\*\*Project Name:\*\*\s*(.+)$", line)
            if m:
                raw_val = re.sub(r"\s*\(`[^`]+`\)\s*$", "", m.group(1)).strip().strip("`")
                if raw_val and not raw_val.startswith("["):
                    return raw_val
    if (
        "-" not in fallback_slug
        and "_" not in fallback_slug
        and len(fallback_slug) > 1
        and any(c.isupper() for c in fallback_slug[1:])
    ):
        return fallback_slug
    parts = [w for w in re.split(r"[-_\s]+", fallback_slug) if w]
    titled = [
        w if any(c.isupper() for c in w[1:]) else (w[0].upper() + w[1:]) for w in parts
    ]
    return " ".join(titled) if titled else fallback_slug


def build_github_report() -> pathlib.Path:
    repo_slug = os.environ.get("GITHUB_REPOSITORY", "unknown/repo").split("/")[-1]
    repo_title = resolve_repo_title(repo_slug)
    report_dir = pathlib.Path(".ci-report")
    report_dir.mkdir(exist_ok=True)
    report_path = report_dir / f"{repo_title} - CI Failure Report.md"

    branch = os.environ.get("GITHUB_REF_NAME", "unknown")
    sha = os.environ.get("GITHUB_SHA", "unknown")
    short_sha = sha[:8]
    run_url = (
        f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/"
        f"{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
    )
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    commit_msg = run_cmd(["git", "log", "-1", "--pretty=%s"])
    diff_stat = run_cmd(["git", "show", "--stat", "--no-color", "--format=", "HEAD"])
    diff_patch = run_cmd(["git", "show", "--no-color", "--format=", "HEAD"])
    if len(diff_patch) > 12000:
        diff_patch = diff_patch[:12000] + "\n... [diff truncated; inspect full commit in repo] ..."

    stage_catalog = [
        ("01-install", "01 Install Dependencies"),
        ("02-format-lint", "02 Format & Lint"),
        ("03-typecheck", "03 Static Type Check"),
        ("04-unit-tests", "04 Unit Tests"),
        ("05-integration-tests", "05 Integration Tests"),
        ("06-e2e-ui-tests", "06 E2E & UI Tests"),
        ("07-security-scan", "07 Security & Secret Scan"),
        ("08-build-smoke", "08 Build & Smoke Test"),
        ("09-structure-docs", "09 Structure, UTF-8 & Hygiene"),
    ]

    log_dir = pathlib.Path(".ci-logs")
    known_keys = {key for key, _ in stage_catalog}
    if log_dir.is_dir():
        discovered = sorted(p.stem for p in log_dir.glob("*.status"))
        extra_keys = [k for k in discovered if k not in known_keys]
        if extra_keys and not any((log_dir / f"{k}.status").is_file() for k in known_keys):
            stage_catalog = [(k, k.replace("-", " ").title()) for k in discovered]
        else:
            for k in extra_keys:
                stage_catalog.append((k, k.replace("-", " ").title()))

    ledger_rows = []
    failed_logs = []
    failed_names = []

    for key, label in stage_catalog:
        status_file = log_dir / f"{key}.status"
        log_file = log_dir / f"{key}.log"
        log_body = (
            log_file.read_text(encoding="utf-8", errors="replace").strip()
            if log_file.is_file()
            else ""
        )
        if not status_file.is_file():
            status = "NOT RUN"
        else:
            raw_status = status_file.read_text(encoding="utf-8", errors="replace").strip()
            if raw_status == "PASSED" and log_body.startswith("[SKIP] Replace with"):
                status = "SKIPPED (unconfigured)"
            else:
                status = raw_status
        ledger_rows.append(f"| {label} | `{status}` |")
        if status == "FAILED":
            failed_names.append(label)
            if len(log_body) > 12000:
                log_body = "... [earlier output truncated] ...\n" + log_body[-12000:]
            failed_logs.append((label, f"{key}.log", log_body or "(no output captured)"))

    failed_summary = ", ".join(failed_names) if failed_names else "Pre-stage setup / runner step"

    sections = [
        f"# {repo_title} - CI Failure Report",
        "",
        "## Metadata",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **Repository** | `{os.environ.get('GITHUB_REPOSITORY', '')}` (`{repo_title}`) |",
        f"| **Branch / Ref** | `{branch}` |",
        f"| **Commit** | `{short_sha}` (`{sha}`) — {commit_msg} |",
        f"| **Job** | `{os.environ.get('GITHUB_JOB', 'verify')}` |",
        f"| **Failed Stage(s)** | `{failed_summary}` |",
        f"| **Workflow Run** | {run_url} |",
        f"| **Generated** | {timestamp} |",
        "",
        "## Stage Ledger",
        "| Stage | Status |",
        "| :--- | :--- |",
        *ledger_rows,
        "",
        "## Failing Stage Output",
    ]

    if not failed_logs:
        sections.append("_Failure occurred outside tracked stages; inspect the Workflow Run URL above._")
    else:
        for label, fname, body in failed_logs:
            sections.extend([f"### {label} (`{fname}`)", "```text", body, "```", ""])

    sections.extend([
        "## Triggering Commit Summary (`git show --stat`)",
        "```text",
        diff_stat or "(no diff stat available)",
        "```",
        "",
        "## Triggering Commit Diff Excerpt",
        "```diff",
        diff_patch or "(no diff available)",
        "```",
        "",
        "## Git-Patch Handoff Checklist",
        "- Identify exact failing file paths and symbols (`path/to/file.ext :: symbolName`) from the failing stage output above.",
        "- Verify root cause against the triggering commit diff and live repository files.",
        "- Generate minimal, verified `.patch` file(s) (`git apply --check`) targeting the exact failing symbols.",
    ])

    report_text = "\n".join(sections) + "\n"
    report_path.write_text(report_text, encoding="utf-8")

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write(report_text)

    return report_path


def build_local_report(results_json: pathlib.Path, output_dir: pathlib.Path) -> pathlib.Path:
    payload = json.loads(results_json.read_text(encoding="utf-8"))
    repo_title = payload.get("repoTitle") or resolve_repo_title(pathlib.Path(".").resolve().name)
    results = payload.get("results", [])
    failed = payload.get("failedStage") or {}

    branch = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]) or "unknown"
    sha = run_cmd(["git", "rev-parse", "HEAD"]) or "unknown"
    short_sha = sha[:8]

    diff_heading = "Uncommitted & Staged Changes (`git diff HEAD`)"
    diff_stat = run_cmd(["git", "diff", "HEAD", "--stat", "--no-color"])
    diff_patch = run_cmd(["git", "diff", "HEAD", "--no-color"])
    if not diff_stat:
        diff_heading = "Latest Commit (`git show HEAD`)"
        diff_stat = run_cmd(["git", "show", "--stat", "--no-color", "--format=", "HEAD"])
        diff_patch = run_cmd(["git", "show", "--no-color", "--format=", "HEAD"])
    if len(diff_patch) > 12000:
        diff_patch = diff_patch[:12000] + "\n... [diff truncated] ..."

    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{repo_title} - Local CI Failure Report.md"

    ledger_rows = [
        f"| {r.get('Stage', '')} | {r.get('Status', '')} | `{r.get('Command', '')}` |"
        for r in results
    ]

    sections = [
        f"# {repo_title} - Local CI Failure Report",
        "",
        "## Metadata",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **Repository** | `{repo_title}` (Top-Secret Local-Only) |",
        f"| **Branch** | `{branch}` |",
        f"| **Commit** | `{short_sha}` (`{sha}`) |",
        f"| **Failed Stage** | `{failed.get('Stage', 'unknown')}` - `{failed.get('Command', '')}` |",
        f"| **Generated** | {timestamp} |",
        "",
        "## Stage Ledger",
        "| Stage | Status | Command |",
        "| :--- | :--- | :--- |",
        *ledger_rows,
        "",
        "## Failing Stage Output",
        "```text",
        failed.get("Output") or "(no output captured)",
        "```",
        "",
        f"## {diff_heading} Summary",
        "```text",
        diff_stat or "(no diff available)",
        "```",
        "",
        f"## {diff_heading} Excerpt",
        "```diff",
        diff_patch or "(no diff available)",
        "```",
        "",
        "## Git-Patch Handoff Checklist",
        "- Identify exact failing file paths and symbols (`path/to/file.ext :: symbolName`) from the output above.",
        "- Generate minimal, verified `.patch` file(s) (`git apply --check`) targeting the exact failing symbols.",
    ]

    report_path.write_text("\n".join(sections) + "\n", encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate patch-ready CI failure report.")
    parser.add_argument("--mode", choices=["github", "local"], default="github")
    parser.add_argument("--results-json", type=pathlib.Path)
    parser.add_argument("--output-dir", type=pathlib.Path)
    args = parser.parse_args()

    if args.mode == "local":
        if not args.results_json or not args.results_json.is_file():
            print("[ERROR] --results-json is required in local mode.", file=sys.stderr)
            return 1
        out_dir = args.output_dir or (pathlib.Path.home() / "Downloads")
        report_path = build_local_report(args.results_json, out_dir)
    else:
        report_path = build_github_report()

    print(f"Generated CI failure report: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
