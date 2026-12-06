#!/usr/bin/env python3
"""Shared repository hygiene, UTF-8 no-BOM, JSON, and optional symbol-anchor validator.

Called identically by GitHub Actions (.github/workflows/ci.yml) and local-ci.ps1.
Zero third-party dependencies (Python 3 standard library only).
"""

import json
import pathlib
import re
import subprocess
import sys


def iter_non_fenced_lines(md_file: pathlib.Path):
    in_fence = False
    lines = md_file.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            yield idx, line


def resolve_repo_root() -> pathlib.Path:
    script_parent = pathlib.Path(__file__).resolve().parent.parent
    if (script_parent / ".git").exists() or (script_parent / "AGENTS.md").is_file():
        return script_parent
    return pathlib.Path(".").resolve()


def main() -> int:
    root = resolve_repo_root()
    errors = []

    tracked_proc = subprocess.run(
        ["git", "ls-files"], cwd=str(root), capture_output=True, text=True, check=False
    )
    tracked = tracked_proc.stdout.splitlines() if tracked_proc.returncode == 0 else []

    disposable_re = re.compile(
        r" - (Local )?CI Failure Report| - (Code|Security|UIUX) Audit| Preview\.html$", re.IGNORECASE
    )
    text_exts = {".json", ".md", ".yml", ".yaml", ".ps1", ".toml", ".py"}

    for rel in tracked:
        p = root / rel
        if not p.is_file():
            continue
        if rel.startswith((".ci-logs/", ".ci-report/")) or (
            p.suffix.lower() in {".md", ".html", ".htm"} and disposable_re.search(p.name)
        ):
            errors.append(f"Disposable report, preview HTML, or CI artifact committed to git: {rel}")
        if p.name.upper() == "HANDOVER.MD" or (
            p.name.upper().startswith("TEMP_") and p.suffix.lower() == ".md"
        ):
            errors.append(
                f"Temporary/ephemeral doc committed to git ({rel}) — fold durable facts into canonical docs/ and delete it before committing"
            )
        if rel.startswith("docs/") and p.suffix.lower() in {".html", ".htm"}:
            errors.append(f"HTML file inside docs/ (save disposable previews to Downloads\\): {rel}")
        if p.suffix.lower() in text_exts:
            raw = p.read_bytes()
            if raw.startswith(b"\xef\xbb\xbf"):
                errors.append(f"UTF-8 BOM detected (must be UTF-8 without BOM): {rel}")
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                errors.append(f"Invalid UTF-8 encoding in {rel}: {exc}")
                continue
            if p.suffix.lower() == ".json" and decoded.strip():
                try:
                    json.loads(decoded)
                except Exception as exc:
                    errors.append(f"Invalid JSON in {rel}: {exc}")

    colon_anchor_re = re.compile(
        r"`([^`\n]+?\.[A-Za-z0-9_+-]+)\s*::\s*([A-Za-z_][A-Za-z0-9_.:$]*)`"
        r"|`([^`\n]+?\.[A-Za-z0-9_+-]+)`\s*::\s*`([A-Za-z_][A-Za-z0-9_.:$]*)`"
    )
    placeholder_prefixes = ("src/path/", "path/to/", "tests/feature.test.", "fileA", "fileB")

    docs_dir = root / "docs"
    doc_files = sorted(docs_dir.rglob("*.md")) if docs_dir.is_dir() else []
    scan_targets = list(doc_files)
    if (root / "AGENTS.md").is_file():
        scan_targets.append(root / "AGENTS.md")

    file_cache = {}
    checked_anchors = 0

    def check_anchor(src_rel: str, line_no: int, target_rel: str, symbol_expr: str):
        nonlocal checked_anchors
        norm = target_rel.strip().replace("\\", "/")
        if norm.startswith(placeholder_prefixes) or any(ch in norm for ch in "<>[]*%$"):
            return
        checked_anchors += 1
        target_path = root / norm
        if not target_path.is_file():
            errors.append(f"{src_rel}:{line_no} anchor file not found: {norm}")
            return
        if norm not in file_cache:
            file_cache[norm] = target_path.read_text(encoding="utf-8", errors="replace")
        body = file_cache[norm]
        for part in [p for p in re.split(r"(?:\.|::)+", symbol_expr.strip()) if p]:
            if part not in body:
                errors.append(
                    f"{src_rel}:{line_no} anchor symbol '{part}' (from '{symbol_expr}') not found in {norm}"
                )

    for md_path in scan_targets:
        rel = md_path.relative_to(root).as_posix()
        for idx, line in iter_non_fenced_lines(md_path):
            for cm in colon_anchor_re.finditer(line):
                f_path = cm.group(1) or cm.group(3)
                sym = cm.group(2) or cm.group(4)
                check_anchor(rel, idx + 1, f_path, sym)

    # Validate script references inside docs/RUNBOOK.md when a milestone runbook exists
    runbook_path = root / "docs" / "RUNBOOK.md"
    if runbook_path.is_file():
        bat_re = re.compile(r"`\.\\([A-Za-z0-9_.-]+\.(?:bat|ps1))`")
        py_script_re = re.compile(r"\bpython(?:3)?\s+(?:\.\\|\./)?(scripts/[A-Za-z0-9_.-]+\.py)\b")
        for idx, line in iter_non_fenced_lines(runbook_path):
            if any(marker in line for marker in ("[e.g.,", "[path/", "<")):
                continue
            for m in bat_re.finditer(line):
                rel_script = m.group(1)
                if not (root / rel_script).is_file():
                    errors.append(f"docs/RUNBOOK.md:{idx + 1} references '.\\{rel_script}', file not found")
            for m in py_script_re.finditer(line):
                rel_py = m.group(1)
                if not (root / rel_py).is_file():
                    errors.append(f"docs/RUNBOOK.md:{idx + 1} references '{rel_py}', file not found")

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(
        f"Repository hygiene, UTF-8 no-BOM, JSON, and symbol-anchor ({checked_anchors} checked) checks passed."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
