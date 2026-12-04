# Book Selection Criteria & 6-Stage Pipeline Guide (`BOOK_SELECTION_CRITERIA.md`)
> **1-Line Summary:** Defines the Grade 10 to 1st-year university/engineering conceptual selection criteria, 3-cluster domain groupings (`academic`, `cognition`, `general`), text-layer quality filters, and operational split across Stages 0–5 for `RAG Manager`.

### [CRITERIA: Grade-10-To-First-Year-Conceptual-Rebuild] | Aliases: book selection, difficulty band, grade 10, first year university, engineering foundations, relearning
> **1-Line Summary:** Select books that rebuild broad conceptual mastery and structured thinking from Grade 10 (IGCSE/O-Level) through A-Level and 1st-year university/engineering—excluding elementary primers and 2nd-year+/graduate specialist texts.

* **Learner Context & Goal:** Rebuilding, retrieving, and reworking a broad conceptual knowledge base and analytical thinking habit after years away from formal study. Priority goes to books that build **intuition, mental models, core terminology, and foundational problem-solving** across STEM, computing, reasoning, human behaviour, and world/society literacy organized into three searchable clusters (`academic`, `cognition`, `general`).
* **Target Difficulty Band:**
  * **Lower Bound — Grade 10 (IGCSE / O-Level / High School):** Must assume at least secondary-school maturity. **Exclude** elementary/middle-school books (Grades 1–8, KS3, "for Kids", basic arithmetic).
  * **Sweet Spot — Grade 10 → Grade 12 (A-Level / Pre-University) → 1st-Year University / Introductory Engineering:** Self-teaching guides (*Demystified*, *Wiley Self-Teaching Guides*, *Schaum's Outlines*, *Head First*, *For Dummies*, *Cartoon/Manga Guides*, *MIT Press Essential Knowledge*, *A Very Short Introduction*), IGCSE/A-Level core textbooks, 1st-year undergraduate intros (e.g., calculus, linear algebra, introductory physics/chemistry/biology, digital logic, programming basics), and foundational critical/systems thinking classics.
  * **Upper Bound — Strictly ≤ 1st-Year University:** **Exclude** 2nd-year+ specialization, upper-division or graduate theory (e.g., advanced electrodynamics, upper-division quantum/solid-state physics, deep DSP/RF engineering, graduate ML math), and standalone formula sheets or scanned solution manuals without conceptual exposition.

### [FILTER: Technical-Text-Layer-And-Format-Gate] | Aliases: text_quality, mojibake, no_text, scanned pdf, epub, images none
> **1-Line Summary:** Only enqueue clean-text EPUBs or text-layer PDFs (`text_quality == "ok"`) with `--images none` first; skip scanned-only PDFs (`no_text`) and garbled-font PDFs/EPUBs (`mojibake`).

* **Format & Extraction Rules (`[DECISION: Text-Only-First-And-Skip-Scanned-PDFs]`):**
  1. **Clean Text Layer Required:** Verify sample body pages/chapters pass `is_mojibake_text(...) == False` and contain selectable text (`text_quality == "ok"`) before embedding. Known `mojibake` books (e.g., *Electricity Demystified*, *Electronics Demystified*, *SuperSimple Biology* EPUB) and `no_text` scanned PDFs are excluded from Stage 0 text-first batches.
  2. **Avoid Duplicate Formats:** When both `.epub` and `.pdf` exist for the same title and both have clean text, pick one canonical edition (preferring clean `.epub` for prose/self-teaching guides, or clean `.pdf` when layout/diagrams matter).
  3. **Thermal & Text-First Pacing:** Embed with `render_images="none"` (`--images none`) and `profile="cool"` (`OLLAMA_NUM_THREAD=6`) so multi-book batches finish cleanly on CPU without vision-encoding bottlenecks.

### [PIPELINE: Six-Stage-Automation-And-Human-Gates] | Aliases: stage 0, stage 1, stage 2, stage 3, stage 4, stage 5, hipporag, raptor, structural, reranker, image backfill
> **1-Line Summary:** Stage 0 triggers Stage 1 automatically and enables Stage 2; Stage 3 (RAPTOR) and Stage 4 (Learning-Ontology) are curated batch stages; Stage 5 (HippoRAG PPR) activates automatically; image backfill remains deferred.

| Stage | Name | Automation Status | Trigger / Mechanism | Code Anchor |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0** | Multimodal / Text Embedding (`s0_embedded`) | **Manual Batch Trigger** | Enqueue curated book list (`rag-manager ingest-book --images none --profile cool` or Web UI Queue) using Ollama `embeddinggemma-2:440m` while tagging `domain`, `subfolder`, and `cluster` (`academic` \| `cognition` \| `general`). | `src/rag_manager/ingest/pipeline.py :: ingest_book_file` |
| **Stage 1** | Structural Concept Pass (`s1_structural`) | **Automatic on Stage 0** | Runs immediately inside `RagService.ingest_book` whenever `status == "indexed"` (CLI, REST, and Web UI Queue all route here). Zero LLM cost. | `src/rag_manager/service.py :: RagService.ingest_book` |
| **Stage 2** | Top-40 Contextual Reranking (`s2_reranker_ready`) | **Automatic (Query-Time)** | Marked ready for every `s0_embedded` book with `text_quality == "ok"`. Enabled via `RAG_MANAGER_RERANKER_ENABLED=true` (`RAG_MANAGER_RERANKER_TOP_N=40`). | `src/rag_manager/reranker.py :: create_reranker` |
| **Stage 3** | RAPTOR Summaries (`s3_raptor`) | **Curated Harness / Batch** | L0 section summaries (capped at 80 sections, 24k chars/section) + L1 book summary via `docs/KG_HARNESS_PROMPTS.md`, `cache/kg_harness.py`, or `kg-wizard`. | `src/rag_manager/kg_pipeline.py :: KgPipelineManager` |
| **Stage 4** | Summary-First Learning-Ontology (`s4_ontology`) | **Curated Harness / Batch** | Extracts strict 6-relation edges (`PREREQUISITE_OF`, `DERIVED_FROM`, `ANALOGY_OF`, `CONTRASTS_WITH`, `SPECIAL_CASE_OF`, `APPLIES_TO`) from L0 summaries (`raptor_nodes > 0` gate). | `src/rag_manager/graph.py :: extract_summary_ontology` |
| **Stage 5** | HippoRAG Associative Recall (`s5_hipporag_ready`) | **Automatic (Query-Time)** | NetworkX Personalized PageRank runs automatically at query time (`mode="associative"` and enriched `mode="hybrid"`) whenever `s1` or `s4` edges exist; deepens automatically as Stage 4 grows. | `src/rag_manager/graph.py :: personalized_pagerank` |
| **Deferred** | Image Backfill & Manual Curation (`backfill_images`) | **Deferred (Time-Consuming)** | Backfill `page_image` chunks on diagram-heavy books via `backfill_images=True` (100% reuses cached text vectors) plus any manual OCR/curation. | `docs/DECISIONS_AND_TRAPS.md` -> `[DECISION: Text-Only-First-And-Skip-Scanned-PDFs]` |

### [FLOW: Non-Frontier-Book-Selection-And-Batch-Pipeline] | Aliases: select_books, embed_batch, non-frontier, automation, stage 0, stage 3, stage 4, cluster, academic, cognition, general
> **1-Line Summary:** Deterministic two-step CLI workflow (`scripts/select_books.py` -> `scripts/embed_batch.py`) with 3-cluster isolation (`academic`, `cognition`, `general`), non-STEM conceptual guards, and copy-paste direct-harness prompt for any non-frontier model.

* **3-Cluster Topic Grouping (`src/rag_manager/clusters.py`):**
  * **`academic`**: `Physics`, `Mathematics`, `Electrical Engineering`, `Chemistry`, `Computer Science`, `English` (conceptual/grammar), `Health` (`HSC`/`A Level Biology`), `Admission`, `10 Minute School`, `General Knowledge/Earth and Environmental Science`, and STEM/computing VSI titles.
  * **`cognition`**: `Thinking`, `Learning`, `iCanStudy`, `Human Behaviour & Interaction`, `Improving Myself`, and logic/philosophy/psychology VSI titles.
  * **`general`**: `Politics`, `Money` (excluding retail `Forex`/chart sheets by default), `Business`, `Islam`, `General Knowledge`, `Metapedia`, `Bangla`, `Fiction` / `Miscellaneous` / `MoonReader` (skipped from default tracks unless `--domain` is explicit), and humanities VSI titles.
* **Track Priority Order (when `--track all` is used):**
  1. `fast-epub` — Clean `.epub` primers in `A Very Short Introduction`, `Thinking`, `Learning`, `iCanStudy` (tiny files, fast CPU embedding, rich cross-book HippoRAG bridges).
  2. `cognition` — `Thinking`, `Learning`, `iCanStudy`, `Human Behaviour & Interaction`, `Improving Myself` EPUBs and clean conceptual PDFs.
  3. `foundations` — Grade 10 to 1st-year self-teaching series (*Demystified*, *Self-Teaching*, *Schaum*, *Head First*, *For Dummies*, *Cartoon/Manga Guide*, *No Bullshit Guide*, *Student's Guide*, *30-Second*), conceptual `English`, `Health`, and core `Basic` / `Algebra` / `Calculus` / `General Chemistry` / `Programming Basics` folders.
  4. `ee-physics` — `Electrical Engineering` (`Electronics`, `Electromagnetism`, `Power System`, `Circuits`, `Digital`) and `Physics` (`Comprehensive Physics`, `Basic Physics`).
  5. `ee-branches` — **2 beginner-level books per Electrical Engineering branch** (`--per-branch 2`, `--max-pages 800`), covering **Electrical Machines**, **Power System & Protection**, **Renewable Power**, **Communication Engineering & Signals/Systems**, **Digital / Power / Analog Electronics**, **Circuit Analysis**, **Control Systems**, **Measurement & Instrumentation**, **Electromagnetism**, and **Computer & Embedded Systems** (strictly excluding intermediate/advanced EE monographs & handbooks).
  6. `general` — Conceptual books across `Politics`, `Money` (non-Forex), `Business`, `Islam`, `General Knowledge`, and `Metapedia` (automatically drops `Forex`, `FX Chart Cheat Sheet`, `Retina English QB`, `English QBANK`, `Politics Articles,WebPDF`, `QnA , Fatwa PDFs`, and `Hamidur Rahman Commission Report` unless `--allow-noisy-subfolders` is set).
  7. `exam` — `A-Level` / `IGCSE` / `AP` / `IB` / `HSC` / `Admission` material, gated strictly:
     * Minimum `12` PDF pages and `>= 300` selectable chars/page across interior body samples.
     * Rejects `is_mojibake_text == True`, Private-Use/control chars `> 1.5%`, and legacy ANSI/SutonnyMJ Bangla (`latin1_ext > 6%` with zero Unicode Bangla `\u0980-\u09ff`).
     * Excludes `Question Bank`, `Test Paper`, `Suggestions`, `Syllabus`, `Prospectus`, `Shuchipotro`, `CourseList`, `Course Calendar`, `MCQ`, `Viva`, `Solution Manual`, and `Formula Sheet` unless `--allow-question-banks` is passed.
* **Global Hard Caps, Explicit `--domain` & Balanced Rounds:**
  * **Explicit `--domain` / `--cluster` Override:** Passing `--domain "Politics,Money"` or `--cluster cognition` never gets dropped by `track="all"`, and `--per-domain <N>` balances multi-domain batches cleanly.
  * **Strict EPUB-First Dedup:** Automatically drops `.pdf` whenever an `.epub` with the same normalized title exists in `E:\Books` or is already indexed in SQLite.
  * **Batch & Size Caps:** Default `--limit 15` (cap multi-domain rollouts at ~`10` books per round / `20` across 2 rounds), `--max-mb 50.0`, `--min-pages 12`, `--max-pages 650`.

#### Deterministic 4-Step Playbook (For Any Model / Harness)

```bash
# 1. Dry-run shortlist + strict text-layer pre-check (NO DB writes, NO Ollama needed)
uv run python scripts/select_books.py --track all --limit 10 --out data/book_batch.json

#    Optional track/cluster/domain-balanced runs:
#    uv run python scripts/select_books.py --domain "Thinking,Learning,A Very Short Introduction" --per-domain 4 --limit 10 --out data/book_batch_p1.json
#    uv run python scripts/select_books.py --domain "English,Improving Myself,Human Behaviour & Interaction,Business,Politics,Money,Islam" --per-domain 2 --limit 10 --out data/book_batch_p2.json
#    uv run python scripts/select_books.py --cluster cognition --limit 10 --out data/book_batch.json
#    uv run python scripts/select_books.py --track ee-branches --per-branch 2 --limit 24 --out data/book_batch.json
#    uv run python scripts/select_books.py --track exam --limit 10 --out data/book_batch.json

# 2. Check Ollama is online (127.0.0.1:11434) and verify Stage 0->1 runner
uv run rag-manager health --json
uv run python scripts/embed_batch.py --manifest data/book_batch.json --profile cool --images none

# 3. Verify embedding/text health (writes Downloads\ report ONLY if anomalies exist or requested)
uv run python scripts/kg_diagnose.py --stage embedding --json

# 4. Hand off to Stage 3 (RAPTOR) and Stage 4 (Learning-Ontology)
uv run rag-manager kg-status --json
uv run python cache/kg_harness.py list
```

#### Copy-Paste Direct-Harness Prompt (Stage 0 Selection + Embedding + KG Kickoff)

```text
=== CHANGE ONLY THIS BLOCK ===
TRACK = "all"            # "all" | "fast-epub" | "cognition" | "foundations" | "ee-physics" | "ee-branches" | "general" | "exam"
CLUSTER = ""             # Optional: "academic" | "cognition" | "general" | "academic,cognition"
DOMAIN = ""              # Optional comma-separated domain filter, e.g. "Thinking,Learning"
PER_DOMAIN = 0           # Optional per-domain cap (e.g. 2 or 4 when mixing multiple domains)
BATCH_SIZE = 10          # Keep <= 10-15 per round on CPU (e.g. 2 rounds x 10 = 20 books)
RUN_STAGE3_AFTER = False # Set True to also run Stage 3 RAPTOR via docs/KG_HARNESS_PROMPTS.md
=== END EDIT BLOCK ===

Work inside C:\Users\kazir\Documents\Agentic Harness\RAG Manager.
Follow docs/BOOK_SELECTION_CRITERIA.md strictly. Do NOT invent your own file list or call external LLM APIs for Stage 0.

1. Run `uv run rag-manager health --json` and verify `ollama.reachable` is true (if false, stop and tell the user to start Ollama via Server Manager).
2. Generate the pre-checked manifest (dry-run, read-only):
   `uv run python scripts/select_books.py --track <TRACK> --cluster "<CLUSTER>" --domain "<DOMAIN>" --per-domain <PER_DOMAIN> --limit <BATCH_SIZE> --out data/book_batch.json --json`
3. Inspect `selected` and `rejection_counts` in `data/book_batch.json`. If `selected_count == 0`, report the rejection reasons and stop.
4. Embed Stage 0 -> Stage 1 sequentially using thermal-safe defaults:
   `uv run python scripts/embed_batch.py --manifest data/book_batch.json --profile cool --images none`
   (This automatically skips already-indexed books, forwards via :27130 if running, or runs direct WAL-safe ingestion if stopped, and automatically runs Stage 1 structural extraction.)
5. If any book fails or has `mojibake` / `no_text`, run:
   `uv run python scripts/kg_diagnose.py --stage embedding --note "<summary of failure>"`
   which saves a diagnostic Markdown report to %USERPROFILE%\Downloads\.
6. Run `uv run rag-manager kg-status --json` and report: embedded count, skipped count, failed count, and any Downloads diagnostic path.
7. If `RUN_STAGE3_AFTER == True`, follow `docs/KG_HARNESS_PROMPTS.md` (`STAGE = "raptor"`) for the newly embedded books (ensuring :27130 is stopped first before writing RAPTOR/ontology directly to SQLite).
```
