# Project Operating Instructions (`AGENTS.md`)
> Inherits universal operating rules, tool routing, security boundaries, and delivery workflow from global `AGENTS.md`. Do not duplicate those rules here.

## 1. Run & Recover
- **Health & Diagnostics:** `.\doctor.bat` (or `.\doctor.bat --json`, `.\doctor.bat --smoke`)
- **Full Runbook & CLI Guide:** `docs/RUNBOOK.md`
- **CLI health check:** `uv run rag-manager health --json`
- **Start / stop persistent service:** `server-manager start|stop reg-ragmanager` (`127.0.0.1:27130`, `/mcp`). Never use `IsDaemon=true` for persistent servers.
- **Run tests:** `uv run pytest -q`
- **Smoke check:** `python scripts/validate-repo.py` and `uv run ruff check src tests`.
- **Doc Impact Check:** `python "%USERPROFILE%\.agent-framework\skills\repo-sync\scripts\doc_graph.py" impact --git-diff .`

## 2. Repository Identity & Stack
- **Project Name:** RAG Manager
- **Verification Mode:** `GitHub-First (Remote Target: https://github.com/Mostakim2005/rag-manager)`
- **Runtime / Stack:** Python 3.12+ (`uv`), FastAPI + Uvicorn (loopback HTTP + Streamable `/mcp`), Typer (`--json` CLI), SQLite WAL (FTS5 + vector cosine / RRF).
- **Target OS / Output:** Windows x64 (`uv run rag-manager`, registered in `%USERPROFILE%\.local\bin` and `ecosystem-registry.json`).
- **Shared Libraries & Local Ports:** Service at `127.0.0.1:27130` (`/mcp`). Contracts: `@contract :: rag-and-decisions`, `@contract :: topology-and-ports`, `@contract :: discovery-and-security` (`@pc-manager/contracts/rag-and-decisions.md`); registry `%USERPROFILE%\.local\share\ecosystem-registry.json`; secrets `%USERPROFILE%\.local\share\ecosystem-secrets.json`. Dependencies: Ollama `:11434` (`embeddinggemma-2:440m`), Obsidian Agent Manager `:27125`, Obsidian Local REST API `:27124`, AnkiConnect `:8765`, DeepTutor `:8001`, CLIProxyAPI `:8317`, `ffmpeg`/`ffprobe`, Groq Whisper v3.
- **Integrates With:** `DeepTutor` (`:8001`), `Obsidian Agent Manager` (`:27125`), `GaussBoard`, `Mermaid Manager`, `AnkiConnect` (`:8765`), `Anki Pentagram Bridge` (`:8766`), `Ollama` (`:11434`), `@contract :: pentagram-interop` (`@pc-manager/initiatives/pentagram-rag-completion.md`)

## 3. Verification & Build Commands
*(Mirrored in `.github/workflows/ci.yml`.)*
- **Format & Lint:** `uv run ruff check src tests && uv run ruff format --check src tests`
- **Static Type Check:** `uv run mypy src tests`
- **Unit & Integration Tests:** `uv run pytest -q`
- **Security Scan:** `uv run pip-audit`
- **Smoke Test:** `uv run rag-manager health --json`
- **Structure & Doc Parity:** `python scripts/validate-repo.py`.

## 4. Repository Layout
- `.github/workflows/` — `ci.yml` (uv setup, ruff, mypy, pytest, `validate-repo.py`).
- `src/rag_manager/` — `config.py`, `db.py`, `embedder.py`, `xref.py`, `service.py`, `transcribe.py`, `graph.py`, `reranker.py`, `clusters.py`, `benchmark.py`, `ingest/`, `connectors/`, `server.py`, `mcp_server.py`, `cli.py`.
- `tests/` — Pytest unit and integration tests with offline fixture mocks.
- `scripts/` — `doctor.py`, `embed_batch.py`, `kg_diagnose.py`, `select_books.py`, `validate-repo.py`, `report-ci-failure.py` (shared helpers excluded from ruff).
- `docs/` — Plain Markdown documentation (`PRODUCT.md`, `ARCHITECTURE.md`, `DECISIONS_AND_TRAPS.md`, `RUNBOOK.md`, `modules/implementation-plan.md`, `modules/book-selection-criteria.md`, `modules/kg-harness-prompts.md`).
- `preview/` — On-demand interactive HTML previews only.

## 5. Critical Trap Warnings
*(Full rationale and code anchors live in `docs/DECISIONS_AND_TRAPS.md`.)*
- **Loopback Binding & Origin Guard:** Never bind HTTP/MCP to `0.0.0.0` or allow browser `Origin` headers.
- **SQLite WAL Single Writer Only:** Never open a second writer to the index DB or omit WAL/`busy_timeout` pragmas.
- **Canonical Owner No Silent Clobber:** Never silently overwrite files owned by Obsidian, GaussBoard, Mermaid Manager, or Anki.
- **UTF8 No BOM & Secret Hygiene:** Never write JSON/YAML/config files with UTF-8 BOM or commit `ecosystem-secrets.json` / `GROQ_API_KEY`.
- **Ollama Memory & Model Thrashing:** Match `OLLAMA_NUM_THREAD=6` to `RAG_MANAGER_OLLAMA_NUM_THREAD`, `MAX_LOADED_MODELS=1`, `cool` default batch=4 / 25 ms / 0 ms img or `balanced` batch=8 / 0 ms, `<4 GHz` power plan.

<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **rag-manager** (1521 symbols, 3330 relationships, 134 execution flows).

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only` from the project root — it auto-selects an available runner. No `.gitnexus/run.cjs` yet? Bootstrap with `npx`, `bunx`, or `pnpm dlx` — e.g. `bunx gitnexus@latest analyze` (npm 11 npx crash; #1939).

## Always Do

- **MUST run impact before editing.** Use `impact({target: "symbolName", direction: "upstream"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers, processes, and risk. Never substitute grep for graph analysis.
- **MUST analyze graph changes before committing.** Use `detect_changes({scope: "all"})` (MCP) or `node .gitnexus/run.cjs detect-changes --scope all --repo .` (CLI fallback). `partial: true` or `truncated: true` is not a clean check — a zero means unseen, not unaffected; re-run it. For regression review: `detect_changes({scope: "compare", base_ref: "main"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "main" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. Compare File/symbol: MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** An empty caller set is not evidence the symbol is unused — it can also mean the callers are not resolvable by the index (plain-object property access, dynamic dispatch, cross-language calls). `impact` pairs `UNKNOWN` with a `riskNote` saying so. Confirm with a text search before treating the symbol as safe to change or delete; do not proceed on the strength of a zero.
- **MUST use `query({search_query: "concept"})` for concepts/flows, `context({name: "symbolName"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- For security review, `explain({target: "fileOrSymbol"})` lists taint findings (source→sink flows; needs `analyze --pdg`).

## Never Do

- NEVER edit a function, class, or method before MCP/CLI impact analysis.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear — it means the walk could not answer, which is the one verdict that requires confirming by other means.
- NEVER rename symbols with find-and-replace — use `rename` which understands the call graph.
- NEVER commit before MCP/CLI graph change analysis.

## Resources

| Resource | Use for |
| --- | --- |
| `gitnexus://repo/rag-manager/context` | Codebase overview, check index freshness |
| `gitnexus://repo/rag-manager/clusters` | All functional areas |
| `gitnexus://repo/rag-manager/processes` | All execution flows |
| `gitnexus://repo/rag-manager/process/{name}` | Step-by-step execution trace |

## CLI

| Task | Read this skill file |
| --- | --- |
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->
