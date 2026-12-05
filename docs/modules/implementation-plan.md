# Phased Implementation Plan & Roadmap (`docs/modules/implementation-plan.md`)
> Authoritative milestone ledger and pending implementation queue for `RAG Manager` (`rag-manager`), aligned with `@contract :: rag-and-decisions`, `@contract :: pentagram-interop`, and `@pc-manager/initiatives/pentagram-rag-completion.md`.

## 1. Completed Milestones (Implemented & Verified)
* **Multimodal SQLite Hybrid Search & Alexandria Connector:** SQLite WAL FTS5 + Ollama `embeddinggemma-2:440m` in-memory `float32` cosine matrix (`src/rag_manager/db.py :: IndexStore.hybrid_search_rrf`, `src/rag_manager/ingest/pipeline.py :: ingest_book_file`), EPUB figure dedup, 4-gate PDF visual render filter, and cached vector reuse during `backfill_images=True`.
* **Loopback REST, `/mcp`, Web UI & JSON CLI:** FastAPI + Streamable `/mcp` on `127.0.0.1:27130`, Bearer/Origin/Host hardening (`src/rag_manager/server.py :: verify_loopback_request`), sequential SSE job queue + `Database Manager` cover join (`src/rag_manager/catalog.py :: BookCatalogService`), and Typer `--json` CLI (`src/rag_manager/cli.py :: app`).
* **3-Cluster Isolation & Stage 2 Reranking:** `academic` / `cognition` / `general` isolation (`src/rag_manager/clusters.py :: classify_book_cluster`) plus top-40 `local_lexical` and HTTP cross-encoder reranker (`src/rag_manager/reranker.py :: create_reranker`) and offline benchmark (`src/rag_manager/benchmark.py :: run_reranker_benchmark`).
* **Centralized Concept Graph (Tier 1 + Tier 3):** Zero-LLM structural extraction (`src/rag_manager/graph.py :: extract_structural`), resumable RAPTOR summaries (`:: summarize_raptor`), Learning-Ontology 6-relation extraction (`:: extract_summary_ontology`), and NetworkX Personalized PageRank (`:: personalized_pagerank`) serving `hybrid` / `graph` / `associative` / `summary` modes over REST `/retrieve` and `/mcp`.
* **Pentagram Connectors & Media Pipeline:** Obsidian `.md`/`.canvas`, Mermaid `.mmd`/`.drawio`, GaussBoard `.gaussboard`, AnkiConnect `:8765`, and Groq Whisper v3 (`src/rag_manager/transcribe.py :: transcribe_media_file`).

---

## 2. Pending & Deferred Implementation Queue

### Queue 1 — Switchable RAM And SSD Vector Backend (Tier 2 Scaling) *(Deferred / Next)*
* **Goal:** Make `RAG Manager`'s vector retrieval backend switchable/auto-tiered between the existing in-memory `float32` RAM matrix and an SSD-backed vector path (`sqlite-vec`, memory-mapped `float16`/`int8` slabs, or SQLite-filtered per-book/subject slices) so hundreds to thousands of 1,000-page books never exhaust 16 GB RAM.
* **Target Files:**
  * `src/rag_manager/config.py :: RagConfig` — add vector backend tier setting (`ram` | `ssd` | `auto` + chunk-count threshold).
  * `src/rag_manager/db.py :: IndexStore._get_or_load_vector_matrix`, `:: IndexStore.hybrid_search_rrf` — add SSD-backed / mmap `float16` or `sqlite-vec` query path keeping identical normalized scoring and `cluster`/`domain` masks.
* **Invariant:** Preserve single-file SQLite WAL (`PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;`) and `<50 ms` RAM query latency on active study shelves.
* **Verification Gate:** Unit/benchmark tests comparing recall and latency between `ram` and `ssd` backends under simulated multi-book scale, plus `uv run pytest -q`.

### Queue 2 — Scanned-Only PDF OCR / Image Pass *(Deferred)*
* **Goal:** Dedicated opt-in OCR / rendered-page pass for scanned-only (`no_text`) PDFs skipped during Stage 0 text-only-first ingestion, reusing `liteparse` / Tesseract or `backfill_images=True` without blocking text-layer book batches.
* **Target Files:**
  * `src/rag_manager/connectors/books.py :: extract_pdf_book`
  * `src/rag_manager/ingest/pipeline.py :: ingest_book_file`
  * `scripts/select_books.py` (optional `--include-scanned` / dedicated batch mode)

## 3. Verification Checklist
* `uv run ruff check src tests && uv run ruff format --check src tests`
* `uv run mypy src tests`
* `uv run pytest -q`
* `uv run rag-manager health --json`
* `python scripts/validate-repo.py`
