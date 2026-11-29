# Product Intent & Feature Map (`PRODUCT.md`)
> **1-Line Summary:** Permanent source of truth for `RAG Manager` (`rag-manager`), the central multimodal search, cross-referencing (`xref_id`), and sync backbone connecting Obsidian, GaussBoard, Mermaid Manager, DeepTutor, and Anki.

## 1. Core Vision & User Experience Intent
* **What This App Does (Plain English):** `RAG Manager` is the central brain connecting your five study applications (**Obsidian `Nihon` vault**, **GaussBoard**, **Mermaid Manager**, **DeepTutor**, and **Anki Desktop**) plus your textbook library (`E:\Books`) and audio/video lectures. Instead of copying notes or PDFs into separate databases that drift out of sync, every app keeps ownership of its own files while `RAG Manager` indexes text, diagrams, PDF pages, handwritten board exports, flashcards, and Groq Whisper audio transcripts in one shared index and resolves cross-references (`xref_id`) across all five apps.
* **How It Must Feel to Use:** Instant local search (`<50 ms` FTS5 + vector hybrid), zero duplicate files, silent background/event-triggered re-indexing whenever you edit a note/board/diagram/deck, and scriptable CLI (`--json`) + MCP control for DeepTutor and coding agents.

## 2. Features & Planned Roadmap (`ECOSYSTEM_INTEGRATION_CONTRACT.md` v2.0.0)

### [FEATURE: Multimodal-SQLite-Hybrid-Search] | Aliases: fts5, vector search, rrf, embeddinggemma-2, 440m, text and image
> **1-Line Summary:** Indexes book text chunks and rendered PDF page images using SQLite WAL FTS5 + Ollama `embeddinggemma-2:440m` multimodal embeddings ranked via Reciprocal Rank Fusion (RRF).
* **User Intention:** Search across textbook text and rendered diagram/circuit pages in one query without copying source files out of `E:\Books`.
* **Links:** `[FLOW: Multimodal-Ingest-And-Xref-Sync]`, `[TRAP: SQLite-WAL-Single-Writer-Only]`, `[TRAP: Ollama-Memory-And-Model-Thrashing]`
* **Verified By:** `tests/test_books_rag.py :: test_ingest_epub_incremental_and_hybrid_search`, `tests/test_books_rag.py :: test_ingest_pdf_renders_page_image`

### [FEATURE: Agent-Ready-JSON-CLI] | Aliases: rag-manager cli, json output, cli-hub, typer, exit codes
> **1-Line Summary:** Exposes `health`, `ingest-book`, `search`, and `stats` via `rag-manager <cmd> --json` on `stdout` with diagnostics on `stderr` and deterministic exit codes (`0`/`1`/`2`/`3`).
* **User Intention:** Let AI coding agents, PowerShell scripts, and `cli-hub` workflows drive book ingestion and hybrid search headlessly.
* **Links:** `[SUBSYSTEM: Zero-Context-Discovery-And-Bearer-Auth]`
* **Verified By:** `tests/test_books_rag.py :: test_cli_stats_and_fts_search_json`

### [FEATURE: Alexandria-Books-Connector] | Aliases: alexandria books, pdf connector, epub connector, pypdfium2
> **1-Line Summary:** Extracts text chunks and prioritized PNG page renders from `E:\Books` PDFs (`pypdfium2` + Pillow) and EPUBs (`zipfile` + BeautifulSoup) incrementally by SHA-256 content hash.
* **User Intention:** Index textbooks cleanly without duplicating files or re-embedding unchanged books.
* **Links:** `[FLOW: Multimodal-Ingest-And-Xref-Sync]`, `[TRAP: Canonical-Owner-No-Silent-Clobber]`
* **Verified By:** `tests/test_books_rag.py :: test_parse_filename_and_chunking`, `tests/test_books_rag.py :: test_ingest_pdf_renders_page_image`

### [WISHLIST: Pentagram-Cross-Reference-And-Live-Propagation] | Aliases: xref_id, canonical owner, deep links, sync propagation, pentagram
> **1-Line Summary:** Tracks canonical ownership (`source_app`), shared `xref_id` edges, and deep links (`obsidian://`, `gaussboard://`, `mermaid-manager://`, `deeptutor://`, `anki://`) so updates in one app refresh indexes and notify dependents without silent file clobbering.
* **User Intention:** Changing a board, diagram, note, or flashcard in one app immediately updates cross-references and search results across the entire Pentagram while never overwriting human edits without confirmation.
* **Target Integration Point:** `src/rag_manager/xref.py :: make_book_xref_id`, `POST /v1/ingest/event` (Alpha 1).

### [WISHLIST: Groq-Whisper-Audio-Transcript-Pipeline] | Aliases: groq whisper, whisper-large-v3, audio transcription, ffmpeg, srt, vtt
> **1-Line Summary:** Automatically chunks lecture audio/video via `ffmpeg.exe`, transcribes speech via Groq Whisper v3 (`whisper-large-v3`), and indexes timestamped cues linked to GaussBoard audio strokes and `Nihon` notes.
* **User Intention:** Search spoken explanations inside recorded lectures and jump straight to the matching video timestamp or GaussBoard ink replay timestamp.
* **Target Integration Point:** `src/rag_manager/transcribe.py` (planned).

### [WISHLIST: Loopback-REST-And-MCP-Server] | Aliases: port 27130, mcp server, bearer auth, ecosystem-secrets, fastAPI
> **1-Line Summary:** Serves authenticated loopback HTTP REST and Streamable `/mcp` on `127.0.0.1:27130` with DNS-rebinding Host checks, browser Origin rejection, and auto-discovery via `ecosystem-registry.json` and `ecosystem-secrets.json`.
* **User Intention:** Let DeepTutor, Obsidian (`Obsidian Agent Manager`), GaussBoard, Mermaid Manager, and coding agents query and trigger re-indexing safely over one standard local API.
* **Target Integration Point:** `src/rag_manager/server.py`, `src/rag_manager/mcp_server.py` (Alpha 1).

### [WISHLIST: Pentagram-App-Connectors] | Aliases: obsidian connector, gaussboard connector, mermaid connector, anki connector, deeptutor connector
> **1-Line Summary:** Dedicated source adapters reading `Nihon` vault notes (live `:27125` + disk fallback), GaussBoard `.gaussboard`/sidecars, Mermaid Manager `.mmd`/`.drawio`, AnkiConnect (`:8765`), and DeepTutor (`:8001`).
* **User Intention:** Ingest each app's native format accurately while keeping every original file owned and edited only by its native app.
* **Target Integration Point:** `src/rag_manager/connectors/` (`obsidian.py`, `gaussboard.py`, `mermaid.py`, `anki.py`, `deeptutor.py` — planned).
