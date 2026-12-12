# System Architecture & Visual Flows (`ARCHITECTURE.md`)
> Single living visual map of `RAG Manager` (`rag-manager`), explaining its Python `uv` multimodal stack, Pentagram connector boundaries, SQLite WAL FTS5+vector schema, and extension recipes.

## 1. High-Level Visual System Map
* **Plain-English Overview:** Five independent study apps keep ownership of their own files while pushing change events (`POST /v1/ingest/event`) or triggering on-demand sync (`sync-vault`, `ingest-anki`, `ingest-book`). `RAG Manager` chunks text, renders PDF/diagram images, extracts Mermaid/Draw.io `.svg` diagrams, runs opt-in `liteparse` OCR on scanned PDFs, transcribes lecture audio via Groq Whisper v3, embeds content with Ollama `embeddinggemma-2:440m`, and serves unified hybrid search + `xref_id` cross-links over `127.0.0.1:27130` (REST + `/mcp`) and `--json` CLI.

```mermaid
flowchart TB
    %% Color Definitions (Obsidian & GitHub compatible)
    classDef startNode fill:#1d4ed8,stroke:#1e3a8a,color:#ffffff
    classDef processNode fill:#0f766e,stroke:#115e59,color:#ffffff
    classDef outputNode fill:#15803d,stroke:#14532d,color:#ffffff
    classDef infraNode fill:#7c3aed,stroke:#4c1d95,color:#ffffff

    subgraph Sources["Canonical App Owners (Zero Source Duplication)"]
        OBS["Obsidian Nihon Vault<br/>.md / .canvas / Whiteboards/"]:::startNode
        GAUSS["GaussBoard<br/>.gaussboard / .srt / sidecars"]:::startNode
        MERM["Mermaid Manager<br/>.mmd / .drawio / .svg"]:::startNode
        ANKI["Anki Desktop<br/>AnkiConnect :8765"]:::startNode
        BOOKS["E:\\Books Archive<br/>PDFs / EPUBs / Media"]:::startNode
    end

    subgraph Hub["RAG Manager Core (Python uv — 127.0.0.1:27130)"]
        CONN[Connectors & Push Event Handlers]:::processNode
        ING[Chunker + PDF/SVG/OCR + Groq Whisper]:::processNode
        EMB[Ollama Embedder<br/>embeddinggemma-2:440m]:::infraNode
        DB[(SQLite WAL DB<br/>FTS5 + RAM/SSD Vectors + Xref Graph)]:::outputNode
        API[FastAPI REST + /mcp + Typer --json CLI]:::processNode
    end

    DT["DeepTutor (:8001) & Coding Agents"]:::startNode

    OBS -->|sync-vault / POST event| CONN
    GAUSS -->|POST /v1/ingest/event| CONN
    MERM -->|POST event / CLI hook| CONN
    ANKI -->|AnkiConnect on-demand sync| CONN
    BOOKS -->|incremental ingest-book| CONN

    CONN -->|raw docs, images, audio| ING
    ING -->|text & PNG frames| EMB
    EMB -->|768d embeddings + text| DB
    DB -->|RRF search + xref edges| API
    API <-->|REST / MCP / --json| DT
    API <-->|query + jump URIs| OBS
    API <-->|query + jump URIs| GAUSS

    subgraph Legend["Legend (Color Guide)"]
        L1["Blue = Canonical Source Apps & Consumers"]:::startNode
        L2[Teal = Connectors, Chunking & API Layer]:::processNode
        L3[Purple = Multimodal Embedding Model]:::infraNode
        L4[(Green = Single-Writer SQLite WAL Store)]:::outputNode
    end
```

## 2. Tech Stack & Why We Chose It

| Layer | Tool / Library | Plain-English Reason Why |
| :--- | :--- | :--- |
| Runtime & Packaging | Python 3.12+ (`uv`) | Single AI-maintainable language for multimodal PDF/image handling, Groq Whisper SDK, MCP SDK, and `cli-hub` parity (no Go↔Python IPC split). |
| HTTP & MCP Server | FastAPI + Uvicorn + `mcp` | Serves REST + Streamable HTTP `/mcp` cleanly on `127.0.0.1:27130` with Pydantic validation and Host/Origin checks. |
| CLI Surface | Typer (`--json`) | Matches `cli-anything-obsidian` and `cli-anything-drawio` CLI conventions (`stdout` JSON, `stderr` logs, exit codes `0`/`1`/`2`/`3`). |
| Storage & Search | SQLite WAL + FTS5 + switchable RAM/SSD vector slabs + 4-cluster isolation + Stage 2 reranker + Summary-First KG | Single-writer zero-server database storing `domain`, `subfolder`, and `cluster` (`academic` \| `cognition` \| `general` \| `islamic`) per artifact, combining exact keyword (`FTS5`) and switchable `ram` (`float32`) / `ssd` (`float16` `np.memmap` slab) cosine scoring via Reciprocal Rank Fusion (`RRF`), plus Summary-First KG (`RAPTOR` → `Learning-Ontology` + `LightRAG` → `HippoRAG` PPR) and an active top-40 Stage 2 reranker (`local_lexical` offline boost or HTTP cross-encoder). |
| Web UI Control Center | FastAPI + Vanilla HTML/CSS/JS | Zero-build loopback UI (`/`) reusing `%LOCALAPPDATA%\SharedLibraries\m3-tokens` design tokens and ephemeral `ui_token` auth, wrap-ready for a future Electron shell. |
| Multimodal Embeddings | Ollama `embeddinggemma-2:440m` (`:11434`) | Embeds both text chunks and rendered PDF/diagram/whiteboard images in one shared vector space (`embeddinggemma-2:270m` optional text fallback). |
| Audio Transcription | Groq Whisper v3 + `ffmpeg.exe` | Chunks long audio/video with `%USERPROFILE%\.local\bin\ffmpeg.exe` and transcribes fast via Groq LPU (`whisper-large-v3`). |

## 3. Core Subsystems & Visual Feature Flows

### Zero Context Discovery And Bearer Auth
Resolves sibling apps, ports, and toolchains from `ecosystem-registry.json`, injects ephemeral per-run `ui_token` for same-origin Web UI calls, and validates `Authorization: Bearer` tokens from `ecosystem-secrets.json` while blocking cross-origin browser requests and DNS rebinding.
* **Plain-English Walkthrough:** On startup, `config.py` reads `LOCAL_ECOSYSTEM_REGISTRY` (default `%USERPROFILE%\.local\share\ecosystem-registry.json`) and `LOCAL_ECOSYSTEM_SECRETS` (`%USERPROFILE%\.local\share\ecosystem-secrets.json`), caching service URLs and persistent tokens in memory while minting a volatile `ui_token` for the browser dashboard (`/`). Every HTTP/MCP request is checked for loopback-only `Host`, rejected if an external `Origin` header appears (or any `Origin` at all on `/mcp` and `/v1/ingest/event`), and verified in constant time against the persistent Bearer token or Web UI token (`/mcp` accepts persistent tokens only). Static assets and rendered page PNGs are path-confined with `_resolve_confined`.
* **Code Anchors:**
  * `src/rag_manager/config.py :: load_ecosystem_registry`
  * `src/rag_manager/config.py :: load_ecosystem_secrets`
  * `src/rag_manager/config.py :: RagConfig`
  * `src/rag_manager/server.py :: is_allowed_host`
  * `src/rag_manager/server.py :: is_allowed_origin`
  * `src/rag_manager/server.py :: _extract_token`
  * `src/rag_manager/server.py :: _resolve_confined`
  * `src/rag_manager/server.py :: verify_loopback_request`
  * `src/rag_manager/server.py :: create_app`

### Loopback Web UI And Queue
Joins `E:\Books\catalogs\catalog_index.json`, `Database Manager` pre-indexed EPUB cover offsets, shared `E:\Books\catalogs\covers\` PDF thumbnails, 4-cluster (`academic`/`cognition`/`general`/`islamic`) & domain metadata, and SQLite state; streams `~0.5 s` SSE queue progress; and controls Light/Dark themes and Windows power schemes from one FastAPI page.
* **Plain-English Walkthrough:** Opening `http://127.0.0.1:27130/` serves the zero-build Vanilla UI with `rag-ui-token` and dynamically updated `<meta name="color-scheme">` overriding `m3-tokens.css`. `BookCatalogService` joins `catalog_index.json` and `Database Manager/data/book/local_library.json` (read-only) against `IndexStore.get_indexed_books_by_path`, while `/v1/assets/book-cover` streams EPUB covers directly from `.epub` zips and lazily caches PDF Page-1 JPEGs under `E:\Books\catalogs\covers\`. `GET /v1/jobs/stream` uses a condition variable to push queue/chunk progress via SSE at `~0.45 s` intervals while active (zero idle polling, pausing when the browser tab is hidden) inside a full scrollable queue list.

```mermaid
flowchart LR
    %% Color Definitions (Obsidian & GitHub compatible)
    classDef startNode fill:#1d4ed8,stroke:#1e3a8a,color:#ffffff
    classDef processNode fill:#0f766e,stroke:#115e59,color:#ffffff
    classDef outputNode fill:#15803d,stroke:#14532d,color:#ffffff
    classDef infraNode fill:#7c3aed,stroke:#4c1d95,color:#ffffff

    UI([Browser Web UI / Future Electron]):::startNode -->|ui_token + EventSource SSE| API[FastAPI Routes + /v1/jobs/stream]:::processNode
    API -->|read-only JSON join & covers| CAT[BookCatalogService + DB Manager offsets]:::processNode
    API -->|enqueue / pause / cancel| QUEUE[IngestJobManager Single Worker]:::processNode
    API -->|cool / balanced / atlas| PWR[powercfg /setactive]:::infraNode
    CAT -->|PDF page 1 cache| COV[(E:\\Books\\catalogs\\covers)]:::outputNode
    CAT <-->|embedded paths & sizes| DB[(SQLite WAL + RAM Matrix Cache)]:::outputNode
    QUEUE -->|backfill reuse + Ollama 6-thread| DB

    subgraph Legend["Legend (Color Guide)"]
        L1([Blue = Web UI Surface]):::startNode
        L2[Teal = Catalog Join, Covers & Job Worker]:::processNode
        L3[Purple = Thermal Power Plan Control]:::infraNode
        L4[(Green = Shared Covers & SQLite Store)]:::outputNode
    end
```

* **Code Anchors:**
  * `src/rag_manager/catalog.py :: BookCatalogService`
  * `src/rag_manager/catalog.py :: get_book_cover`
  * `src/rag_manager/jobs.py :: IngestJobManager`
  * `src/rag_manager/jobs.py :: wait_for_update`
  * `src/rag_manager/jobs.py :: get_power_plan_status`
  * `src/rag_manager/jobs.py :: set_power_plan`
  * `src/rag_manager/server.py :: stream_jobs`
  * `src/rag_manager/server.py :: get_book_cover_asset`
  * `src/rag_manager/ingest/pipeline.py :: IngestCancelledError`
  * `src/rag_manager/connectors/books.py :: _select_pdf_visual_pages`, `:: _run_liteparse_ocr`, `:: extract_pdf_book`
  * `src/rag_manager/connectors/books.py :: extract_epub_book`
  * `src/rag_manager/db.py :: _get_or_load_vector_matrix`
  * `src/rag_manager/db.py :: IndexStore._ensure_ssd_slab`, `:: IndexStore._stream_mmap_cosine`
  * `src/rag_manager/db.py :: get_cached_chunk_vectors`
  * `src/rag_manager/db.py :: get_indexed_books_by_path`
  * `src/rag_manager/webui/static/index.html :: power-plan-select`
  * `src/rag_manager/webui/static/app.js :: renderQueueState`
  * `src/rag_manager/webui/static/app.js :: connectJobStream`

### Multimodal Ingest And Xref Sync
Ingests changed notes, diagrams, boards, PDFs, Anki cards, or lecture media incrementally by content hash, writes multimodal embeddings and `xref_id` edges into SQLite WAL, and exposes them instantly across the Pentagram.
* **Plain-English Walkthrough:** When an explicit sync or push event arrives (`POST /v1/ingest/event`, `rag-manager sync-vault`, or `rag-manager ingest-book`), the connector extracts canonical metadata (`xref_id`, `source_app`, `source_uri`, including normalized `deeptutor://` URIs and XXE-safe `.svg` / `.drawio` diagrams), classifies `domain`, `subfolder`, and `cluster` (`academic` | `cognition` | `general` | `islamic` via `src/rag_manager/clusters.py`), hashes the payload, and skips unchanged items. New or modified text chunks (plus opt-in `liteparse` OCR on scanned PDFs when `--ocr-scanned` is passed), rendered PDF/diagram PNG frames, or Groq Whisper transcript segments are embedded via Ollama `127.0.0.1:11434` (`embeddinggemma-2:440m`) and committed inside one SQLite WAL transaction alongside `xref_edges`.

```mermaid
flowchart LR
    %% Color Definitions (Obsidian & GitHub compatible)
    classDef startNode fill:#1d4ed8,stroke:#1e3a8a,color:#ffffff
    classDef processNode fill:#0f766e,stroke:#115e59,color:#ffffff
    classDef outputNode fill:#15803d,stroke:#14532d,color:#ffffff
    classDef trapNode fill:#b91c1c,stroke:#7f1d1d,color:#ffffff

    Ev([Trigger: File Change / API Event / CLI]):::startNode -->|extracts metadata + sha256| Hash{Changed?}:::processNode
    Hash -->|no| Skip([Skip: Already Fresh]):::outputNode
    Hash -->|yes| Prep[Normalize Text / Render PNG / Whisper Cue]:::processNode
    Prep -->|POST /api/embed| Emb[Ollama embeddinggemma-2:440m]:::processNode
    Emb -->|vectors + FTS5 + xref_id| DB[(SQLite WAL Single Writer)]:::outputNode
    Emb -.->|Ollama offline| Fallback[Store FTS5 + Queue Embedding Retry]:::trapNode

    subgraph Legend["Legend (Color Guide)"]
        L1([Blue = Trigger / No-Op Exit]):::startNode
        L2[Teal = Incremental Hash & Embedding]:::processNode
        L3[(Green = Committed Index State)]:::outputNode
        L4[Red = Offline Graceful Degradation]:::trapNode
    end
```

* **Code Anchors:**
  * `src/rag_manager/service.py :: RagService`
  * `src/rag_manager/ingest/pipeline.py :: ingest_book_file`
  * `src/rag_manager/connectors/books.py :: extract_book`
  * `src/rag_manager/connectors/books.py :: compute_file_sha256`
  * `src/rag_manager/connectors/notes.py :: extract_text_artifact`
  * `src/rag_manager/connectors/pentagram.py :: extract_canvas_artifact`
  * `src/rag_manager/connectors/pentagram.py :: extract_drawio_artifact`
  * `src/rag_manager/connectors/pentagram.py :: extract_svg_artifact`
  * `src/rag_manager/connectors/pentagram.py :: extract_gaussboard_artifact`
  * `src/rag_manager/connectors/pentagram.py :: extract_subtitle_artifact`
  * `src/rag_manager/connectors/pentagram.py :: extract_frontmatter_edges`
  * `src/rag_manager/connectors/anki.py :: extract_anki_note_artifact`
  * `src/rag_manager/transcribe.py :: transcribe_media_file`
  * `src/rag_manager/embedder.py :: OllamaMultimodalClient`
  * `src/rag_manager/auto_wake.py :: ensure_ollama_running`
  * `src/rag_manager/db.py :: IndexStore`
  * `src/rag_manager/xref.py :: make_book_xref_id`, `:: parse_deeptutor_uri`, `:: normalize_deeptutor_uri`, `:: make_deeptutor_xref_id`
  * `src/rag_manager/mcp_server.py :: create_mcp_server`
  * `src/rag_manager/cli.py :: app`

### Centralized Concept Graph And HippoRAG Retrieval
Incremental concept extraction over already-embedded SQLite chunks feeds Learning-Ontology edges, NetworkX Personalized PageRank associative recall, and optional RAPTOR `Section -> Book -> Concept` summaries into `hybrid|graph|associative|summary` retrieval shared by CLI, REST `/retrieve`, and `/mcp`.
* **Plain-English Walkthrough:** `ConceptGraphExtractor` reads only `artifacts` + `chunks` from the WAL DB, skips chunks whose `(chunk_id, content_hash, pass)` is already in `concept_extraction_state`, and commits bounded batches of concepts/edges/mentions. Every artifact stores inferred `domain`, `subfolder`, and `cluster` (`academic` | `cognition` | `general` | `islamic` via `src/rag_manager/clusters.py`), letting callers keep cross-domain bridges (`cluster="all"` or `"academic,cognition"` or `"islamic,general"`) or enforce strict cluster boundaries across FTS5, vector scoring, RAPTOR summaries, and HippoRAG Personalized PageRank (`cluster="academic"`). The zero-LLM structural pass handles headings/TOC/`[[wikilinks]]`/Anki fronts; the opt-in cloud LLM pass emits `PREREQUISITE_OF`/`DERIVED_FROM`/`ANALOGY_OF`/`CONTRASTS_WITH`/`SPECIAL_CASE_OF`/`APPLIES_TO` edges. Graph mode restricts RRF to grounded chunks; hybrid keeps its original ranking and attaches graph/PPR enrichment, so DeepTutor's `RagManagerPipeline` needs only `mode=` (and optional `cluster=`/`collection=`) to opt in.
* **Code Anchors:**
  * `src/rag_manager/clusters.py :: classify_book_cluster`, `:: infer_artifact_classification`, `:: parse_cluster_filter`
  * `src/rag_manager/db.py :: IndexStore`
  * `src/rag_manager/db.py :: IndexStore.graph_context`
  * `src/rag_manager/db.py :: IndexStore.summary_context`
  * `src/rag_manager/db.py :: IndexStore.concept_graph_data`
  * `src/rag_manager/graph.py :: ConceptGraphExtractor`
  * `src/rag_manager/graph.py :: extract_structural`
  * `src/rag_manager/graph.py :: personalized_pagerank`
  * `src/rag_manager/graph.py :: summarize_raptor`
  * `src/rag_manager/service.py :: RagService.search`
  * `src/rag_manager/service.py :: RagService.extract_graph`
  * `src/rag_manager/service.py :: RagService.summarize_graph`
  * `src/rag_manager/server.py :: create_app`
  * `src/rag_manager/cli.py :: graph_app`
  * `src/rag_manager/mcp_server.py :: create_mcp_server`

### Curated Islamic Datasets And Offline FTS5 Lookup
Downloads Arabic/English/Bengali Quran, Tafsir, Hadith, Arabic lexicons, Dua, Seerah, and selective Fiqh/Politics starter packs into `E:\Books\Islam\_datasets`, embeds only the curated core (`Quran` + key `Tafsir` + `40 Nawawi`/`Riyad as-Salihin`) under `cluster="islamic"`, and exposes read-only FTS5/dictionary lookup (`rag_islamic_lookup`) plus external MCP wiring.
* **Code Anchors:**
  * `src/rag_manager/islamic/catalog.py :: ISLAMIC_PACKS`, `:: build_external_mcp_bundle`
  * `src/rag_manager/islamic/downloader.py :: download_islamic_packs`
  * `src/rag_manager/islamic/importer.py :: ingest_curated_islamic`
  * `src/rag_manager/islamic/lookup.py :: islamic_lookup`, `:: remote_islamic_search`
  * `src/rag_manager/cli.py :: islamic_app`

### On-Demand Kiwix ZIM Reference
Queries local `.zim` archives under `E:\Books\_kiwix` using `libzim` full-text `Searcher` + `SuggestionSearcher` and `BeautifulSoup` text extraction without loading encyclopedia dumps into RAM or SQLite vectors.
* **Code Anchors:**
  * `src/rag_manager/kiwix.py :: search_zims`, `:: read_zim_article`, `:: download_kiwix_pack`
  * `src/rag_manager/cli.py :: kiwix_app`
  * `src/rag_manager/mcp_server.py :: create_mcp_server`

## 4. Recipes: How to Add New Things Safely
* **To add a new Pentagram source connector:**
  1. Implement the `SourceConnector` protocol in `src/rag_manager/connectors/<app>.py`, returning normalized `ArtifactPayload` + `xref_id` + canonical URI.
  2. Register its URI scheme or API target in `src/rag_manager/config.py :: load_ecosystem_registry` without hardcoding absolute user paths.
* **To add a new MCP tool or CLI subcommand:**
  1. Implement the pure service function in `src/rag_manager/service.py` first (headless core).
  2. Expose thin wrappers in `src/rag_manager/mcp_server.py`, `src/rag_manager/server.py`, and `src/rag_manager/cli.py` (with `--json` output and exit codes `0`/`1`/`2`/`3`).

## 5. Productizable Interop Standard & Ecosystem Contracts
* **Open Standards:** Exposes FastAPI REST (`/health`, `/v1/*`, `/retrieve`), Streamable HTTP `/mcp`, and Typer `--json` CLI with zero hardcoded personal paths (resolving peers and toolchains from `ecosystem-registry.json` and `ecosystem-secrets.json`).
* **Cross-Repo Contracts & Roadmap:** `@contract :: rag-and-decisions`, `@contract :: pentagram-interop`, `@contract :: discovery-and-security` (`@pc-manager/contracts/rag-and-decisions.md`, `@pc-manager/initiatives/pentagram-rag-completion.md`); detailed pipeline & deferred roadmap in [implementation-plan.md](modules/implementation-plan.md); per-stage model benchmarks in [kg-model-comparison.md](modules/kg-model-comparison.md).
