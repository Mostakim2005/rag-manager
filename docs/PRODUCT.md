# Product Intent & Feature Map (`PRODUCT.md`)
> **1-Line Summary:** Permanent source of truth for `RAG Manager` (`rag-manager`), the central multimodal search, cross-referencing (`xref_id`), and sync backbone connecting Obsidian, GaussBoard, Mermaid Manager, DeepTutor, and Anki.

## 1. Core Vision & User Experience Intent
* **What This App Does (Plain English):** `RAG Manager` is the central brain connecting your five study applications (**Obsidian `Nihon` vault**, **GaussBoard**, **Mermaid Manager**, **DeepTutor**, and **Anki Desktop**) plus your textbook library (`E:\Books`) and audio/video lectures. Instead of copying notes or PDFs into separate databases that drift out of sync, every app keeps ownership of its own files while `RAG Manager` indexes text, diagrams, PDF pages, handwritten board exports, flashcards, and Groq Whisper audio transcripts in one shared index and resolves cross-references (`xref_id`) across all five apps.
* **How It Must Feel to Use:** Instant local search (`<50 ms` FTS5 + vector hybrid), zero duplicate files, silent background/event-triggered re-indexing whenever you edit a note/board/diagram/deck, and scriptable CLI (`--json`) + MCP control for DeepTutor and coding agents.

## 2. Features & Planned Roadmap (`ECOSYSTEM_INTEGRATION_CONTRACT.md` v2.0.0)

### [FEATURE: Multimodal-SQLite-Hybrid-Search] | Aliases: fts5, vector search, rrf, embeddinggemma-2, 440m, text and image, vector cache, cluster filter, academic, cognition, general
> **1-Line Summary:** Indexes book text chunks and rendered PDF page images using SQLite WAL FTS5 + Ollama `embeddinggemma-2:440m` multimodal embeddings cached as an in-memory `float32` matrix, ranked via RRF with optional 3-cluster (`academic`, `cognition`, `general`) and `domain` isolation.
* **User Intention:** Search across textbook text and rendered diagram/circuit pages in `<50 ms` without duplicating source files out of `E:\Books` or migrating away from single-file SQLite WAL, while isolating strict study queries from unrelated domains unless cross-cluster recall is requested.
* **Links:** `[FLOW: Multimodal-Ingest-And-Xref-Sync]`, `[DECISION: Three-Cluster-Logical-Isolation-Over-Physical-Split]`, `[DECISION: In-Memory-Vector-Cache-Over-Vector-DB-Migration]`, `[TRAP: SQLite-WAL-Single-Writer-Only]`, `[TRAP: Ollama-Memory-And-Model-Thrashing]`
* **Verified By:** `tests/test_books_rag.py :: test_ingest_epub_incremental_and_hybrid_search`, `tests/test_books_rag.py :: test_ingest_pdf_renders_page_image`, `tests/test_webui_catalog_jobs.py :: test_vector_cache_populates_and_invalidates_on_write`, `tests/test_clusters.py :: test_cluster_isolation_across_hybrid_graph_associative_and_summary`

### [FEATURE: Agent-Ready-JSON-CLI] | Aliases: rag-manager cli, json output, cli-hub, typer, exit codes, cluster-backfill
> **1-Line Summary:** Exposes `serve`, `health`, `profiles`, `ingest-book` (`--profile cool|balanced`), `search` (`--cluster`, `--domain`, `--mode`), `cluster-backfill`, `stats`, `resolve-xref`, and `export-note` via `rag-manager <cmd> --json` on `stdout` with diagnostics on `stderr` and deterministic exit codes (`0`/`1`/`2`/`3`).
* **User Intention:** Let AI coding agents, PowerShell scripts, `Server Manager`, and `cli-hub` workflows drive book ingestion, hybrid search, and service supervision headlessly.
* **Links:** `[SUBSYSTEM: Zero-Context-Discovery-And-Bearer-Auth]`
* **Verified By:** `tests/test_books_rag.py :: test_cli_stats_and_fts_search_json`, `tests/test_books_rag.py :: test_thermal_profiles_and_per_call_override`

### [FEATURE: Alexandria-Books-Connector] | Aliases: alexandria books, pdf connector, epub connector, pypdfium2, epub figures, diagram detection
> **1-Line Summary:** Extracts text chunks, deduplicated EPUB chapter figures (`imgs` + surrounding captions), and 4-gate false-positive-filtered PDF visual renders from `E:\Books` incrementally by SHA-256 content hash, with optional `backfill_images` vector reuse.
* **User Intention:** Capture every genuine circuit diagram, equation graphic, chart, table, and scan across both PDFs and EPUBs while ignoring repeating borders, blank pages, and decorative publisher icons—and never re-embedding unchanged text during image upgrades.
* **Links:** `[FLOW: Multimodal-Ingest-And-Xref-Sync]`, `[TRAP: Canonical-Owner-No-Silent-Clobber]`
* **Verified By:** `tests/test_books_rag.py :: test_parse_filename_and_chunking`, `tests/test_books_rag.py :: test_ingest_pdf_renders_page_image`, `tests/test_webui_catalog_jobs.py :: test_epub_figure_extraction_dedup_and_backfill_reuses_text_vectors`, `tests/test_webui_catalog_jobs.py :: test_pdf_repeating_border_false_positive_filter`

### [FEATURE: Loopback-REST-And-MCP-Server] | Aliases: port 27130, mcp server, bearer auth, ecosystem-secrets, fastAPI
> **1-Line Summary:** Serves authenticated loopback HTTP REST (`/health`, `/v1/stats`, `/v1/catalog`, `/v1/jobs/*`, `/v1/search`, `/v1/ingest/book`, `/v1/ingest/event`, `/v1/xref/{xref_id}`, `/v1/system/power-plan`) and Streamable `/mcp` on `127.0.0.1:27130` with Host checks and Origin enforcement.
* **User Intention:** Let DeepTutor, Obsidian (`Obsidian Agent Manager`), GaussBoard, Mermaid Manager, coding agents, and the local Web UI query and trigger re-indexing safely over one standard local API.
* **Links:** `[SUBSYSTEM: Zero-Context-Discovery-And-Bearer-Auth]`, `[TRAP: Loopback-Binding-And-Origin-Guard]`, `[TRAP: SQLite-WAL-Single-Writer-Only]`
* **Verified By:** `tests/test_server_mcp.py :: test_server_auth_origin_host_and_rest_flow`, `tests/test_server_mcp.py :: test_mcp_streamable_http_tools_list_and_call`

### [FEATURE: Loopback-Web-UI-And-Job-Queue] | Aliases: web gui, web ui, book catalog, book covers, sse stream, job queue, power plan, diagram preview, electron-ready, cluster filter
> **1-Line Summary:** Zero-build FastAPI Vanilla HTML/CSS/JS control center at `http://127.0.0.1:27130/` featuring Light/Dark switching, `Database Manager`-linked book covers + lazy `E:\Books\catalogs\covers` PDF thumbnails, 3-cluster (`academic`/`cognition`/`general`) & domain filters across catalog + search, scrollable sequential Pause/Resume/Cancel embed queue (`~0.5 s` SSE push while active, idle/hidden pause), `0 = all` visual capture presets, hybrid search with diagram lightbox, power plan switcher, and Obsidian Reading Hub export.
* **User Intention:** Browse textbooks with covers, follow real-time chunk progress without wasting idle CPU, inspect extracted diagrams across PDFs and EPUBs, and toggle thermals cleanly from any browser tab.
* **Links:** `[SUBSYSTEM: Loopback-Web-UI-And-Queue]`, `[DECISION: Zero-Build-FastAPI-Web-UI-For-Future-Electron]`, `[DECISION: Reuse-SQLite-Joined-With-Alexandria-Catalog]`, `[TRAP: Loopback-Binding-And-Origin-Guard]`
* **Verified By:** `tests/test_webui_catalog_jobs.py :: test_catalog_join_tracks_embedded_unembedded_and_modified`, `tests/test_webui_catalog_jobs.py :: test_job_manager_enqueues_and_completes_sequentially`, `tests/test_webui_catalog_jobs.py :: test_webui_routes_ui_token_and_page_image_assets`, `tests/test_webui_catalog_jobs.py :: test_book_covers_reuse_database_manager_and_lazy_pdf_cache`, `tests/test_webui_catalog_jobs.py :: test_pipeline_honors_inter_batch_delay`

### [FEATURE: Pentagram-Cross-Reference-And-Live-Propagation] | Aliases: xref_id, canonical owner, deep links, sync propagation, pentagram, retrieve
> **1-Line Summary:** Tracks canonical ownership (`source_app`), Contract §4.2 `xref_id` edges (`book_xref_id`, `board_id`, `diagram_path`, `anki_note_ids`, `deeptutor_session_id`), `/retrieve` alias, MCP sync tools, and deep links (`obsidian://`, `gaussboard://`, `mermaid-manager://`, `deeptutor://`, `anki://`) without silent file clobbering.
* **User Intention:** Changing a board, diagram, note, or flashcard in one app immediately updates cross-references and search results across the entire Pentagram while never overwriting human edits without confirmation.
* **Links:** `[FLOW: Multimodal-Ingest-And-Xref-Sync]`, `[DECISION: Canonical-Owner-Plus-Xref-Live-Reindex]`, `[TRAP: Canonical-Owner-No-Silent-Clobber]`
* **Verified By:** `tests/test_pentagram_ecosystem.py :: test_frontmatter_edges_and_vault_sync`, `tests/test_pentagram_ecosystem.py :: test_http_retrieve_alias_and_mcp_tools`

### [FEATURE: Groq-Whisper-Audio-Transcript-Pipeline] | Aliases: groq whisper, whisper-large-v3, audio transcription, ffmpeg, srt, vtt
> **1-Line Summary:** Automatically chunks lecture audio/video via `ffmpeg.exe`, transcribes speech via Groq Whisper v3 (`whisper-large-v3`) through `rag-manager transcribe` and `POST /v1/ingest/media`, and indexes timestamped cues.
* **User Intention:** Search spoken explanations inside recorded lectures and jump straight to the matching video timestamp or GaussBoard ink replay timestamp.
* **Links:** `[FLOW: Multimodal-Ingest-And-Xref-Sync]`, `[TRAP: UTF8-No-BOM-And-Secret-Hygiene]`
* **Verified By:** `tests/test_pentagram_ecosystem.py :: test_groq_whisper_transcription_mocked_and_missing_key`

### [FEATURE: AnkiConnect-Connector] | Aliases: anki connector, ankiconnect, ingest-anki, anki cards
> **1-Line Summary:** Pulls and indexes Anki Desktop notes via AnkiConnect (`127.0.0.1:8765`) through `rag-manager ingest-anki` (`--dry-run`), `POST /v1/ingest/anki`, and MCP `rag_ingest_anki`, linking `PE_Meta.xrefId` cards to their parent Obsidian notes via `xref_edges`.
* **Links:** `[FLOW: Multimodal-Ingest-And-Xref-Sync]`, `[FEATURE: Pentagram-App-Connectors]`
* **Verified By:** `tests/test_anki_connector.py :: test_extract_anki_note_artifact_and_html_strip`, `tests/test_anki_connector.py :: test_service_ingest_anki_indexes_and_links_xref`, `tests/test_pentagram_ecosystem.py :: test_cli_ingest_event_and_anki_dry_run`

### [FEATURE: Pentagram-App-Connectors] | Aliases: obsidian connector, gaussboard connector, mermaid connector, deeptutor connector, canvas, drawio
> **1-Line Summary:** Read-only Pentagram adapters parsing Obsidian Markdown & `.canvas` (plus incremental `sync-vault`), Mermaid Manager `.mmd`/`.drawio`, GaussBoard `.gaussboard`, and `.srt`/`.vtt` transcripts while preserving canonical ownership.
* **User Intention:** Ingest each app's native format accurately while keeping every original file owned and edited only by its native app.
* **Links:** `[FLOW: Multimodal-Ingest-And-Xref-Sync]`, `[FEATURE: Pentagram-Cross-Reference-And-Live-Propagation]`, `[TRAP: Canonical-Owner-No-Silent-Clobber]`
* **Verified By:** `tests/test_pentagram_ecosystem.py :: test_pentagram_parsers_canvas_drawio_gaussboard_subtitles`, `tests/test_pentagram_ecosystem.py :: test_frontmatter_edges_and_vault_sync`, `tests/test_pentagram_ecosystem.py :: test_cli_ingest_event_and_anki_dry_run`

### [FEATURE: Stage-2-Contextual-Reranking] | Aliases: reranker, local_lexical, cross-encoder, http rerank, top-40, bge-reranker-v2-m3, benchmark-reranker
> **1-Line Summary:** Widens hybrid search to the top-40 RRF candidate pool and reranks it back to the requested top-k using either a zero-dependency offline `local_lexical` contextual boost (phrase/term/title coverage) or an HTTP cross-encoder at `/rerank`, enabled with `RAG_MANAGER_RERANKER_ENABLED=true` and tuned with `RAG_MANAGER_RERANKER_TOP_N=40`.
* **User Intention:** Improve study-query precision at zero indexing token cost, with an offline-first default that works when Ollama is down and a pluggable cross-encoder path for higher-quality relevance when an endpoint is available.
* **Links:** `[FEATURE: Multimodal-SQLite-Hybrid-Search]`, `[DECISION: Stage-2-Reranking-Enablement-And-Benchmark]`, `[TRAP: Ollama-Memory-And-Model-Thrashing]`
* **Verified By:** `tests/test_concept_graph.py :: test_reranker_lexical_http_and_service_search`, `tests/test_stage2_rerank_benchmark.py :: test_local_lexical_benchmark_shows_before_and_after`, `tests/test_stage2_rerank_benchmark.py :: test_live_http_cross_encoder_reranking`, `tests/test_stage2_rerank_benchmark.py :: test_http_failure_falls_back_to_baseline`
* **Benchmark:** `uv run rag-manager benchmark-reranker --mode local_lexical --top-k 3 --top-n 40` (offline FTS5-only, 5 study queries across EE / Physics / Biology / Thinking / Economics). For a live cross-encoder: `uv run rag-manager benchmark-reranker --mode http --url http://127.0.0.1:<port>/rerank --model BAAI/bge-reranker-v2-m3 --top-k 3 --top-n 40`.

## 3. Planned Roadmap & Wishlist

### [WISHLIST: Centralized-LightRAG-Concept-Graph] | Aliases: lightrag, hipporag, raptor, learning ontology, concept graph, knowledge graph, two-layer graph, concepts, concept_edges, pagerank, antigravity on demand
> **1-Line Summary:** Add a LightRAG-style incremental concept graph with Learning-Ontology edge types, HippoRAG Personalized PageRank associative recall, and optional RAPTOR hierarchical summary trees inside `RAG Manager`'s SQLite WAL database alongside existing artifact-level `xref_edges`, serving DeepTutor (`:8001`), Obsidian, Anki, and MCP/CLI agents over `:27130` without duplicating book indexes.
* **User Intention:** Build deep conceptual understanding and intuition across 1,000-page textbooks on a CPU-only Ryzen 5 5600G + 16 GB RAM machine—combining always-on zero-LLM local structural links (TOC, headings, `[[wikilinks]]`, Anki fronts), opt-in LightRAG extraction with learning-specific edges (`PREREQUISITE_OF`, `DERIVED_FROM`, `ANALOGY_OF`, `CONTRASTS_WITH`, `SPECIAL_CASE_OF`, `APPLIES_TO`), fast `NetworkX` Personalized PageRank (HippoRAG) multi-hop recall, optional RAPTOR zoom-in/zoom-out summary nodes, and Antigravity on-demand synthesis into Obsidian `Nihon`.
* **Links:** `[DECISION: Centralized-LightRAG-Concept-Graph-And-Switchable-Vector-Backend]`, `[FEATURE: Pentagram-Cross-Reference-And-Live-Propagation]`, `[TRAP: SQLite-WAL-Single-Writer-Only]`
* **Verified By:** `tests/test_concept_graph.py :: test_structural_pass_extracts_headings_toc_wikilinks_and_anki_fronts`, `tests/test_concept_graph.py :: test_extractor_resumes_by_hash_and_runs_both_passes`, `tests/test_concept_graph.py :: test_learning_ontology_relations_are_canonicalized`, `tests/test_concept_graph.py :: test_personalized_pagerank_ranks_seed_neighborhood`, `tests/test_concept_graph.py :: test_associative_and_summary_modes`, `tests/test_concept_graph.py :: test_raptor_summarization_is_resumable_with_mocked_llm`, `tests/test_concept_graph.py :: test_rest_retrieve_supports_associative_and_summary_modes`, `tests/test_concept_graph.py :: test_mcp_exposes_graph_tools`

### [WISHLIST: Switchable-RAM-And-SSD-Vector-Backend] | Aliases: sqlite-vec, ssd vector search, ram matrix, on-demand book filtering, tiered storage, 16gb ram
> **1-Line Summary:** Make `RAG Manager`'s vector retrieval backend switchable/auto-tiered between the existing in-memory `float32` RAM matrix and SSD-backed vector search (`sqlite-vec`, memory-mapped `float16`/`int8` slabs, or SQLite-filtered per-book/subject slices) so hundreds to thousands of 1,000-page books never exhaust 16 GB RAM.
* **User Intention:** Keep `<50 ms` RAM speed for active study shelves while letting large multi-hundred-book libraries stay fast and low-RAM on SSD without migrating away from single-file SQLite WAL.
* **Links:** `[DECISION: Centralized-LightRAG-Concept-Graph-And-Switchable-Vector-Backend]`, `[DECISION: In-Memory-Vector-Cache-Over-Vector-DB-Migration]`, `[FEATURE: Multimodal-SQLite-Hybrid-Search]`
