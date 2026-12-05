# Operations Runbook & CLI Guide (`RUNBOOK.md`)
Milestone operations guide for `RAG Manager` (`rag-manager`) so humans and low-quota models can operate, search, ingest, diagnose, and recover the central Pentagram RAG hub deterministically. *(Deferred features live in [implementation-plan.md](modules/implementation-plan.md).)*

## 1. Quickstart Commands
* **Start Persistent Service:** `server-manager start reg-ragmanager`
* **Stop Persistent Service:** `server-manager stop reg-ragmanager`
* **Health Check (Human):** `.\doctor.bat`
* **Health Check (JSON):** `.\doctor.bat --json`
* **Smoke Test:** `.\doctor.bat --smoke`
* **CLI Health Check:** `uv run rag-manager health --json`
* **Save Diagnostic Report:** `.\doctor.bat --report`
* **Safe Cache/Lock Recovery:** Stop `reg-ragmanager` (`server-manager stop reg-ragmanager`) so SQLite WAL closes cleanly before offline writes, then run `.\doctor.bat`.

## 2. CLI Navigation Guide

| Command | Purpose | Key Flags | Example |
| :--- | :--- | :--- | :--- |
| `rag-manager serve` | Start FastAPI + `/mcp` on `127.0.0.1:27130` | `--host`, `--port` | `uv run rag-manager serve` |
| `rag-manager health` | Check DB, Ollama, LLM, and book counts | `--json` | `uv run rag-manager health --json` |
| `rag-manager search` | Hybrid/graph/associative/summary search | `--cluster`, `--domain`, `--mode`, `--fts-only`, `--json` | `uv run rag-manager search "thevenin" --cluster academic --json` |
| `rag-manager ingest-book` | Ingest clean EPUB/PDF into SQLite + vectors | `--images`, `--profile`, `--backfill-images`, `--json` | `uv run rag-manager ingest-book book.epub --images none --profile cool --json` |
| `rag-manager ingest-event` | Index a single Pentagram file event | `--source-app`, `--xref-id`, `--fts-only`, `--json` | `uv run rag-manager ingest-event note.md --source-app obsidian --json` |
| `rag-manager sync-vault` | Incremental read-only Obsidian vault sync | `--limit`, `--fts-only`, `--dry-run`, `--json` | `uv run rag-manager sync-vault --dry-run --json` |
| `rag-manager ingest-anki` | Pull & link Anki notes via `:8765` | `--query`, `--dry-run`, `--json` | `uv run rag-manager ingest-anki --dry-run --json` |
| `rag-manager kg-status` | Inspect RAPTOR + Learning-Ontology coverage | `--json` | `uv run rag-manager kg-status --json` |
| `rag-manager stats` | Show artifact, chunk, and cluster totals | `--json` | `uv run rag-manager stats --json` |

## 3. Targeted Test & Smoke Matrix

| Feature / Area | Targeted Unit or Integration Test | 1-Line Smoke Check |
| :--- | :--- | :--- |
| Books ingestion & hybrid search | `uv run pytest tests/test_books_rag.py -q` | `uv run rag-manager health --json` |
| Loopback REST & `/mcp` security | `uv run pytest tests/test_server_mcp.py -q` | `.\doctor.bat --smoke` |
| Web UI, SSE queue & covers | `uv run pytest tests/test_webui_catalog_jobs.py -q` | `python scripts/validate-repo.py` |
| Concept graph, PPR & reranker | `uv run pytest tests/test_concept_graph.py tests/test_stage2_rerank_benchmark.py -q` | `uv run rag-manager benchmark-reranker --mode local_lexical --top-k 3 --top-n 40` |
| 3-cluster isolation & Pentagram sync | `uv run pytest tests/test_clusters.py tests/test_pentagram_ecosystem.py tests/test_anki_connector.py -q` | `uv run pytest -q` |

## 4. Diagnostics & State Locations
* **Diagnostic Report:** `.\doctor.bat --report` writes `%USERPROFILE%\Downloads\RAG Manager - Diagnostic Report.md`.
* **SQLite WAL Store:** `data/rag_manager.sqlite3` (single writer only — stop `:27130` before direct Python writes, or read with `?mode=ro`).
* **Registry & Secrets (Outside Git):** `%USERPROFILE%\.local\share\ecosystem-registry.json`, `%USERPROFILE%\.local\share\ecosystem-secrets.json`.

## 5. Common Failures & Exact Fixes

| Symptom / Error | Likely Cause | Exact Fix |
| :--- | :--- | :--- |
| `:27130` unreachable (`connection refused`) | `RAG Manager` service is stopped | Run `server-manager start reg-ragmanager` and poll `http://127.0.0.1:27130/health` |
| `OllamaUnavailableError` / timeout | Local `Ollama` (`:11434`) is stopped | Run `server-manager start reg-ollama` or pass `--fts-only` for lexical runs |
| `SQLITE_BUSY` database locked | Concurrent write while `:27130` is running | Run `server-manager stop reg-ragmanager` before offline batch scripts (`embed_batch.py`, `kg_harness.py`) |
| `403` on `/mcp` or `/v1/ingest/event` | Missing Bearer token or browser `Origin` header | Read `tokens.ragManager` from `%USERPROFILE%\.local\share\ecosystem-secrets.json` and omit `Origin` |
