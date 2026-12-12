# Architectural Decisions, Pivots & Landmines (`DECISIONS_AND_TRAPS.md`)
> Records locked architectural choices for `RAG Manager` (`rag-manager`), including why Python `uv` beat a split Go+Python stack and critical rules for SQLite WAL, UTF-8 no-BOM, and canonical file ownership.

## 1. Architectural Decisions & Pivot History

### Python UV Over Dual Go Python
Chose a single Python 3.12+ (`uv`) stack over a split Go + Python architecture so multimodal PDF/image, Groq Whisper, MCP, and SQLite ingestion share one schema and one CI loop.
* **Decision Maker:** Agent - Approved By Human (Lima 1)
* **Original User Intention:** Avoid multi-language interference while keeping the codebase fast and reliable for AI coding agents to maintain.
* **Options Considered:**
  * **Option A (Rejected — Dual Go + Python):** Run Go `:27130` HTTP/SQLite server calling Python subprocesses for PDF page rendering, Whisper audio chunking, and embeddings. Rejected because every metadata, chunk, or `xref_id` change forces synchronized edits across two type systems, two test suites, and an IPC protocol — increasing AI maintenance drift when actual query latency (`<10 ms` SQLite FTS5) is dwarfed by Ollama/Groq network I/O anyway.
  * **Option B (Chosen — Python `uv` Single Runtime):** FastAPI + SQLite WAL FTS5 + `pypdfium2`/Pillow + Groq SDK + `mcp` + Typer `--json` CLI in one `uv`-managed repo, matching `DeepTutor`, `Nihon Subtitles Manager`, and `cli-hub`.
* **Plain-English Summary of Pivot:** One Python `uv` codebase lets AI agents edit, type-check, and test ingestion, embeddings, HTTP/MCP, and CLI commands together in one place with zero cross-language schema mismatch.
* **Visual Pivot Map (What Failed vs. What Works):**

```mermaid
flowchart LR
    %% Color Definitions (Obsidian & GitHub compatible)
    classDef failedNode fill:#b91c1c,stroke:#7f1d1d,color:#ffffff
    classDef activeNode fill:#15803d,stroke:#14532d,color:#ffffff

    subgraph Failed["Split Go + Python (Rejected)"]
        A1[Change xref/chunk schema]:::failedNode -->|sync 2 languages + IPC| A2[Double CI & schema drift risk]:::failedNode
    end

    subgraph Active["Single Python uv Stack (Chosen)"]
        B1[Change Python dataclass/Pydantic]:::activeNode -->|one pytest + mypy pass| B2[HTTP, MCP, CLI & Ingest stay in sync]:::activeNode
    end

    subgraph Legend["Legend (Color Guide)"]
        L1[Red = Rejected Two-Runtime Overhead]:::failedNode
        L2[Green = Active Single-Runtime Stack]:::activeNode
    end
```

* **Code Anchors (Grep Targets):**
  * `AGENTS.md` -> `Runtime / Language`
  * `.github/workflows/ci.yml` -> `Set up uv and Python`

### Standalone RAG Manager Over DeepTutor Subpackage
Built `RAG Manager` (`rag-manager` on `:27130`) as a dedicated standalone repo instead of embedding it inside `DeepTutor` or dropping shared RAG altogether.
* **Decision Maker:** Human
* **Original User Intention:** Prevent duplicate knowledge copies and stale sync between Obsidian, GaussBoard, Mermaid Manager, DeepTutor, and Anki, while keeping agent context focused in separate repos.
* **Options Considered:**
  * **Option A (Rejected):** Reuse DeepTutor's internal `LlamaIndex`/`LightRAG` KBs as the only index (creates copy/sync drift from GaussBoard/Mermaid/Anki and ties search availability to DeepTutor's 1.2M-LOC repo).
  * **Option B (Chosen):** Standalone `RAG Manager` repo (`C:\Users\kazir\Documents\Agentic Harness\RAG Manager`) acting as the single zero-duplication index at the center of the 5-app Pentagram.
* **Code Anchors:**
  * `@contract :: topology-and-ports` (`@pc-manager/contracts/topology-and-ports.md`)

### Canonical Owner Plus Xref Live Reindex
Enforced one canonical owner per artifact linked via `xref_id` and URIs, triggering live `RAG Manager` re-indexing instead of silent two-way file overwrites.
* **Decision Maker:** Human (Mike 2)
* **Original User Intention:** Updating an item in one Pentagram app must keep the others current without two apps overwriting user edits blindly.
* **Options Considered:**
  * **Option A (Rejected):** Unconstrained automatic two-way file overwrites across apps.
  * **Option B (Chosen):** Canonical owner writes its own artifact -> notifies `RAG Manager` (`POST /v1/ingest/event` or watcher) -> cross-references and search indexes refresh immediately, while cross-app edits target only owned fields/markers (`frontmatterPatch`, `<!-- xref:block -->`, `anki_note_id`) or prompt before replacing human content.

### Shared Local Secrets And Bearer Auth
Standardized loopback auth on `%USERPROFILE%\.local\share\ecosystem-secrets.json` (`LOCAL_ECOSYSTEM_SECRETS`) with `Authorization: Bearer <token>` and optional `X-Local-Token` fallback.
* **Decision Maker:** Human (November 2)
* **Original User Intention:** Eliminate manual token copy-pasting between Pentagram apps without weakening localhost security.

### In Memory Vector Cache Over Vector DB Migration
Keep `float32` vector BLOBs inside single-file SQLite WAL and accelerate cosine queries with an in-memory normalized matrix cache invalidated automatically on write or delete.
* **Decision Maker:** Human (Bravo 1)
* **Original User Intention:** Avoid adding a second vector database daemon or migration complexity while keeping query latency instant across thousands of book and note chunks.
* **Code Anchors (Grep Targets):**
  * `src/rag_manager/config.py :: RagConfig`
  * `src/rag_manager/db.py :: _get_or_load_vector_matrix`
  * `src/rag_manager/db.py :: IndexStore._ensure_ssd_slab`
  * `src/rag_manager/db.py :: IndexStore._stream_mmap_cosine`
  * `src/rag_manager/db.py :: invalidate_vector_cache`

### Zero Build FastAPI Web UI For Future Electron
Serve a zero-build Vanilla HTML/CSS/JS control center directly from FastAPI (`127.0.0.1:27130/`) rather than spawning a heavy Node/React bundler, keeping future Electron wrapping trivial.
* **Decision Maker:** Human (Charlie 1)
* **Original User Intention:** Maintain an AI-friendly single Python codebase with instant browser launch now and effortless Electron framing later.
* **Code Anchors (Grep Targets):**
  * `src/rag_manager/webui/static/index.html :: power-plan-select`
  * `src/rag_manager/webui/static/app.js :: apiFetch`

### Reuse SQLite Joined With Alexandria Catalog
Derive embedded status and book covers dynamically by joining `E:\Books\catalogs\catalog_index.json`, `Database Manager`'s `local_library.json`, shared `E:\Books\catalogs\covers\` PDF thumbnails, and existing SQLite `artifacts` with zero second tracking database.
* **Decision Maker:** Human (Delta 1 & Charlie 1)
* **Original User Intention:** Guarantee zero stale catalog drift across `RAG Manager`, `Database Manager`, and `E:\Books` while displaying real book cover thumbnails cleanly.
* **Code Anchors (Grep Targets):**
  * `src/rag_manager/catalog.py :: BookCatalogService`
  * `src/rag_manager/catalog.py :: get_book_cover`
  * `src/rag_manager/db.py :: get_indexed_books_by_path`

### Stage 2 Reranking Enablement And Benchmark
Enable Stage 2 reranking at the user environment level with `RAG_MANAGER_RERANKER_ENABLED=true` / `RAG_MANAGER_RERANKER_TOP_N=40`, keep `local_lexical` as the zero-dependency offline default, and verify both modes with a repeatable FTS5-only CLI benchmark that shows top-3 before/after.
* **Decision Maker:** Human *(Stage 2 prompt; agent implementation)*
* **Original User Intention:** Benchmark offline contextual reranking against baseline RRF on five study queries first, then verify a live HTTP cross-encoder once an endpoint is supplied — without adding heavy local ML dependencies.
* **Chosen Strategy:**
  1. **Offline-first default:** `LexicalContextualReranker` boosts body term coverage, title/chapter coverage, and exact-phrase matches over the top-40 RRF candidate pool; it needs no Ollama, no cloud LLM, and no new dependency.
  2. **Pluggable HTTP path:** `HttpCrossEncoderReranker` posts OpenAI/Cohere/Jina/TEI-style `{"model","query","documents","top_n"}` to `RAG_MANAGER_RERANKER_URL` and falls back to the original RRF order on any error/timeout (never silently drops results).
  3. **One-command evidence:** `rag-manager benchmark-reranker` runs both paths through the real `RagService.search` code using `fts_only=True`, prints a live progress bar to `stderr`, and supports `--json` with exit codes `0`/`2`.
* **Known Trade-off:** The offline boost is additive with a fixed magnitude (`0.35*coverage + 0.15*meta_coverage + 0.25*phrase`), which is large relative to RRF scores (~0.016). It therefore behaves as a strong lexical reorder rather than a gentle nudge: it recovers a missed Kirchhoff passage but can promote TOC/answer-key chunks over explanatory ones (observed on `"opportunity cost in economics"`). The HTTP cross-encoder path is the intended remedy for that class of false positive.
* **Code Anchors:**
  * `src/rag_manager/reranker.py :: LexicalContextualReranker`, `:: HttpCrossEncoderReranker`, `:: create_reranker`
  * `src/rag_manager/benchmark.py :: run_reranker_benchmark`
  * `src/rag_manager/cli.py :: benchmark_reranker`
  * `src/rag_manager/service.py :: RagService.search`

### Centralized LightRAG Concept Graph And Switchable Vector Backend
Centralize a LightRAG + Learning-Ontology + HippoRAG (Personalized PageRank) + optional RAPTOR knowledge graph inside `RAG Manager`'s SQLite WAL DB (consumed by DeepTutor and MCP/CLI agents via `:27130`), pair it with Antigravity on-demand synthesis, and support switchable RAM vs. SSD (`sqlite-vec` / pre-filtered) vector search for 16 GB RAM CPU-only hardware.
* **Decision Maker:** Human *(planning recorded; implementation deferred)*
* **Original User Intention:** Build deep conceptual understanding, intuition, and prerequisite mastery across hundreds to thousands of 1,000-page books on a Ryzen 5 5600G + 16 GB RAM + SSD (no discrete GPU), keeping LLM token costs low (incremental per-book extraction with ~40+ AAII models) and avoiding duplicate indexes in DeepTutor.
* **Options Considered:**
  * **Rejected — Full Microsoft GraphRAG, Graphiti/Zep, or Local CPU LLM Extraction:** Microsoft GraphRAG requires expensive community re-summarization whenever new books are added; temporal graphs like Graphiti fit live chat rather than static textbooks; local CPU LLM extraction on a 5600G takes hours/days per book and violates `Ollama Memory And Model Thrashing`.
  * **Rejected — Separate Graph Index Only Inside DeepTutor:** Duplicates book chunks/embeddings and cuts off Obsidian, Anki, and coding agents from the concept graph.
  * **Chosen — 3-Tier Hybrid Architecture Inside `RAG Manager`:**
    1. **Tier 1 (All Books, 100% Local):** SQLite FTS5 + zero-LLM structural graph (book TOC, headings, Obsidian `[[wikilinks]]`, Anki fronts, `xref_edges`).
    2. **Tier 2 (Active Shelf, Switchable RAM/SSD Vectors):** Local `embeddinggemma-2:440m` embeddings with a configurable backend (`ram` NumPy matrix for small/active sets, or `ssd` via `sqlite-vec` / pre-filtered book slices / `float16` mmap once chunk count grows on 16 GB RAM).
    3. **Tier 3 (Deep Study Books — Summary-First KG + Reranker):**
       * **Cross-Encoder Reranker + Contextual Retrieval:** Rerank top-40 hybrid (`FTS5` + vector RRF) candidates using a lightweight cross-encoder (e.g., BGE-Reranker / Qwen3-Reranker) at **zero indexing token cost**.
       * **Summary-First Graph (LazyGraphRAG / HippoRAG 2 style):** Run **RAPTOR chapter summaries first** using a cheap ~30–35 IQ model (`summary_nodes`), then run **Learning-Ontology + LightRAG entity extraction & deduplication** (`PREREQUISITE_OF`, `DERIVED_FROM`, `ANALOGY_OF`, `CONTRASTS_WITH`, `SPECIAL_CASE_OF`, `APPLIES_TO`) on top of those ~1,500–2,000 chapter summaries using a stronger ~55–65+ IQ model (25×–40× lower token cost and far less front-matter noise than per-chunk extraction).
       * **HippoRAG Associative Recall:** Zero-LLM `NetworkX` Personalized PageRank over the resulting deduplicated graph at query time. Every stage is cached per content hash for pause/resume and verification checkpoints.
* **Implementation Status:** Agent Tier 1 + Tier 3 landed in `src/rag_manager/graph.py` (`concepts`, `concept_edges`, `concept_mentions`, `summary_nodes`, Learning-Ontology relations, NetworkX PPR, resumable RAPTOR, plus Stage 4 `extract_summary_ontology` with strict `LEARNING_RELATIONS` filtering and per-stage `RAG_MANAGER_RAPTOR_MODEL` / `RAG_MANAGER_ONTOLOGY_MODEL` routing); Tier 2 switchable RAM/SSD `float16` mmap vectors (`RAG_MANAGER_VECTOR_BACKEND=ram|ssd|auto`, `RAG_MANAGER_VECTOR_SSD_THRESHOLD`) landed in `src/rag_manager/config.py :: RagConfig` and `src/rag_manager/db.py :: IndexStore._ensure_ssd_slab`; Stage 2 pluggable `Reranker` (`LexicalContextualReranker` + `HttpCrossEncoderReranker`) landed in `src/rag_manager/reranker.py` & `src/rag_manager/service.py :: search`; reusable Direct-Harness prompts saved in `docs/modules/kg-harness-prompts.md`; DeepTutor stays pointer-only via `src/rag_manager/xref.py :: parse_deeptutor_uri` and sibling repo DeepTutor (`@deeptutor/docs/modules/implementation-plan.md`). No local Ollama LLM is ever used for extraction/summarization.

### Three Cluster Logical Isolation Over Physical Split
Isolate `academic`, `cognition`, and `general` topic groupings logically via indexed `artifacts.cluster` + `domain` columns and pre-search masks inside the single SQLite WAL DB instead of splitting into separate tables or databases.
* **Decision Maker:** Human
* **Original User Intention:** Prevent unrelated topics (such as `Politics`, `Money`/`Forex`, or `Fiction`) from polluting `Physics`/`Math`/`Electrical Engineering`/`Coding`/`English` queries while still preserving cross-domain links (such as `Thinking`/`Learning` frameworks bridging into STEM concepts).
* **Chosen Strategy:**
  1. **Three Topic Clusters (`src/rag_manager/clusters.py`):**
     * `academic`: `Physics`, `Mathematics`, `Electrical Engineering`, `Chemistry`, `Computer Science`, `English` (conceptual), `Health` (biology/health), `Admission`, `10 Minute School`, `General Knowledge/Earth and Environmental Science`, and STEM/computing VSI titles.
     * `cognition`: `Thinking`, `Learning`, `iCanStudy`, `Human Behaviour & Interaction`, `Improving Myself`, and logic/philosophy/psychology VSI titles.
     * `general`: `Politics`, `Money`, `Business`, `Islam`, `General Knowledge`, `Metapedia`, `Bangla`, `Fiction`, `Miscellaneous`, `MoonReader`, and remaining humanities VSI titles (Pentagram notes infer `academic`/`cognition`/`general` from frontmatter & path hints).
  2. **Unified Store + Scoped Query Masks:** Store `domain`, `subfolder`, and `cluster` on `artifacts` with SQL indexes (`idx_artifacts_cluster`, `idx_artifacts_domain`). All search modes (`hybrid`, `graph`, `associative`, `summary`, `semantic`, `keyword`) accept `cluster` (`all` default, single cluster, or comma-separated list like `academic,cognition`) and `domain`, filtering FTS5 SQL, cached RAM vector masks, RAPTOR summaries, and HippoRAG Personalized PageRank subgraphs together.
* **Code Anchors:**
  * `src/rag_manager/clusters.py :: classify_book_cluster`, `:: infer_artifact_classification`, `:: parse_cluster_filter`
  * `src/rag_manager/db.py :: IndexStore.hybrid_search_rrf`, `:: IndexStore.backfill_artifact_clusters`
  * `src/rag_manager/service.py :: RagService.search`

### Text Only First And Skip Scanned PDFs
`[DECIDED BY: HUMAN]` Ingest proper text-layer PDFs and EPUBs with `--images none` first for fast local embedding, skip scanned-only PDFs for now, and backfill `page_image` chunks later via `backfill_images=True` without re-embedding text.
* **Chosen Strategy:**
  1. **Text-Only First (`--images none`):** Embed all text chunks first using `embeddinggemma-2:440m` so multi-book batches finish rapidly without CPU vision-encoding bottlenecks.
  2. **Skip Scanned-Only PDFs:** Pre-check PDFs for an embedded text layer before batch ingestion; skip image-only scanned PDFs until a dedicated OCR/image pass is scheduled.
  3. **Deferred Image Backfill:** Run `ingest_book_file(..., render_images="auto", backfill_images=True)` later on selected visual/diagram-heavy books; `store.get_cached_chunk_vectors(...)` reuses 100% of existing text embeddings and embeds only the newly rendered `page_image` chunks.
* **Protected Code Anchors:**
  * `src/rag_manager/ingest/pipeline.py :: ingest_book_file`
  * `src/rag_manager/connectors/books.py :: extract_pdf_book`, `:: _run_liteparse_ocr`
  * `src/rag_manager/config.py :: find_liteparse_binary`
  * `src/rag_manager/cli.py :: ingest_book`

### Four Cluster Isolation And Islamic Hybrid Dual Store
Added `islamic` as a dedicated 4th cluster alongside `academic`, `cognition`, and `general`, paired with a strict Dual-Store boundary (`E:\Books\Islam\_datasets\` for download-only SQLite FTS5/lexicons/JSON and external-model DBs; `rag_manager.sqlite3` strictly for `embeddinggemma-2:440m` embeddings of curated Quran, key Tafsir, and core Hadith).
* **Decision Maker:** Human
* **Original User Intention:** Isolate Quran, Tafsir, Hadith, Fiqh, and Arabic lexicons cleanly from `general` (`Politics`, `Money`, `Fiction`), cap local CPU vector embedding strictly to core texts (never full Kutub al-Sittah or Shamela), and never mix incompatible cloud/OpenAI embeddings into `rag_manager.sqlite3`.
* **Code Anchors:**
  * `src/rag_manager/clusters.py :: CLUSTER_NAMES`, `:: DOMAIN_TO_CLUSTER`
  * `src/rag_manager/islamic/catalog.py :: CORE_HADITH_ALLOWED_FILES`, `:: build_external_mcp_bundle`
  * `src/rag_manager/islamic/downloader.py :: download_islamic_packs`
  * `src/rag_manager/islamic/importer.py :: ingest_curated_islamic`
  * `src/rag_manager/islamic/lookup.py :: islamic_lookup`

---

## 2. Do-Not-Touch Engineering Landmines (Traps)

### Loopback Binding And Origin Guard
Never bind `RAG Manager` to `0.0.0.0`, allow external browser `Origin` headers, accept any `Origin` on `/mcp` or `/v1/ingest/event`, or accept ephemeral Web UI tokens on `/mcp`.
* **Strict Rule:** **NEVER** bind Uvicorn outside `127.0.0.1`, skip `Host` header validation, accept external `Origin` headers (`403`), accept any `Origin` on `/mcp` or `/v1/ingest/event`, or permit ephemeral `ui_token` on `/mcp` (persistent Bearer token only).
* **Why This Trap Exists (Plain English):** Localhost services without strict same-origin + `Host` + scope-isolated Bearer checks are vulnerable to cross-site requests and DNS rebinding from malicious browser tabs.
* **Protected Code Anchors:**
  * `src/rag_manager/server.py :: is_allowed_host`
  * `src/rag_manager/server.py :: is_allowed_origin`
  * `src/rag_manager/server.py :: verify_loopback_request`
  * `src/rag_manager/server.py :: run_server`

### SQLite WAL Single Writer Only
Only the `RAG Manager` service may write to its SQLite database; CLI reads or external tools must either call `:27130` or open with `?mode=ro`, and WAL + `busy_timeout=5000` must always be enabled.
* **Strict Rule:** **NEVER** write to the index `.sqlite3` file from background scripts or sibling apps directly while `RAG Manager` runs.
* **Why This Trap Exists (Plain English):** Multiple concurrent SQLite writers on Windows trigger `SQLITE_BUSY` corruption or lock errors across watchers, CLI commands, and FastAPI workers.
* **Protected Code Anchors:**
  * `src/rag_manager/db.py :: IndexStore`

### Canonical Owner No Silent Clobber
Never let `RAG Manager` or a sync script overwrite a canonical user-owned Markdown note, `.gaussboard` board, or `.drawio` diagram directly without targeting explicit owned markers or user confirmation.
* **Strict Rule:** **NEVER** overwrite full user files from ingestion/sync hooks; only update `RAG Manager`'s own SQLite index or explicitly app-owned markers (`frontmatterPatch` / `<!-- xref:block -->`).
* **Why This Trap Exists (Plain English):** Automatic two-way file rewriting between Obsidian, GaussBoard, and DeepTutor causes silent data loss if you edited the file in another window.
* **Protected Code Anchors:**
  * `src/rag_manager/xref.py :: extract_xref_metadata`
  * `src/rag_manager/service.py :: RagService`

### UTF8 No BOM And Secret Hygiene
Never write JSON/config/Mermaid files with a UTF-8 BOM and never log or commit `ecosystem-secrets.json` or `GROQ_API_KEY`.
* **Strict Rule:** **NEVER** write JSON with PowerShell 5.1 `Set-Content -Encoding UTF8` (always use `UTF8Encoding($false)`), and keep `ecosystem-secrets.json` strictly outside git repositories.
* **Why This Trap Exists (Plain English):** Downstream Electron JSON parsers (such as `Mermaid Manager` `electron-store`) and strict JSON loaders reject UTF-8 BOM bytes (`0xEF 0xBB 0xBF`).
* **Protected Code Anchors:**
  * `src/rag_manager/config.py :: load_ecosystem_secrets`

### Ollama Memory And Model Thrashing
Spread Ollama across 6 threads (`OLLAMA_NUM_THREAD=6`, leaving 50% headroom on 12-thread CPUs) paired with `<4 GHz` boost caps and named thermal profiles (`cool` ~55 °C default; `balanced` <65 °C) so Ryzen temperatures stay low and `embeddinggemma-2:440m` never reloads mid-run.
* **Strict Rule:** **NEVER** fire unbounded parallel `asyncio.gather` embedding batches at `127.0.0.1:11434`, and keep `RAG_MANAGER_OLLAMA_NUM_THREAD` matched to `OLLAMA_NUM_THREAD` (`6`) to avoid `1.36 s` runner reloads. Use `cool` (`batch=4`, `25 ms` / `0 ms`, `PROCFREQMAX=3850`) by default or `balanced` (`batch=8`, `0 ms` / `0 ms`, `PROCFREQMAX=3950`).
* **Why This Trap Exists (Plain English):** Pushing 2 boosted threads past `4.4 GHz` heat-soaks CPU cores to 80–85 °C, whereas spreading work across 6 cores under `<4 GHz` drops per-core voltage/temperature while running faster overall and leaving 50% CPU headroom.
* **Protected Code Anchors:**
  * `src/rag_manager/embedder.py :: OllamaMultimodalClient`
  * `src/rag_manager/config.py :: THERMAL_PROFILES`

### Concept Pruning Must Preserve Summary-Only Edges
Never prune `concepts` based solely on `concept_mentions`: Stage 4 (`extract_summary_ontology`) creates summary-only concepts linked via `concept_edges` (`source_chunk_id = summary_id`) without `concept_mentions` rows.
* **Strict Rule:** Always delete `concept_edges` belonging to the replaced/deleted `artifact_id` (`chunks` + `summary_nodes`) before deleting those rows, and only prune `concepts` with **neither** `concept_mentions` **nor** surviving `concept_edges`.
* **Why This Trap Exists (Plain English):** Pruning concepts missing from `concept_mentions` alone cascade-deletes all Stage 4 summary-only concepts and edges of unrelated books whenever any doc or note is re-ingested.
* **Protected Code Anchors:**
  * `src/rag_manager/db.py :: IndexStore._delete_artifact_concept_edges`
  * `src/rag_manager/db.py :: IndexStore._prune_orphan_concepts`
