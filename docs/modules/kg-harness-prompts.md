# Reusable Direct-Harness KG Prompts (`kg-harness-prompts.md`)

Use this prompt inside **any agent harness** (`deepseek-harness`, `opencode`, `freebuff`, `command-code`, `antigravity`, etc.) with **any active model** to generate **Stage 3 (RAPTOR)** summaries or **Stage 4 (Summary-First Learning-Ontology)** edges directly into `data/rag_manager.sqlite3` — with zero external API calls, automatic `slug-case` provenance (`harness:model` + `effort`), and per-book pause/resume safety.

---

## Continuous Book-by-Book Prompt (Edit Only the Top Block)

```text
=== CHANGE ONLY THIS BLOCK ===
STAGE = "summary_ontology"           # "raptor" (Stage 3) OR "summary_ontology" (Stage 4)
HARNESS = "freebuff"                 # slug-case: e.g. "deepseek-harness" | "opencode" | "freebuff" | "command-code" | "antigravity"
MODEL = "deepseek-v4.1-flash"        # slug-case model label
EFFORT = "high"                      # "none" | "low" | "medium" | "high"
CLUSTER = ""                         # Optional: "academic" | "cognition" | "general" | "academic,cognition" | "" (all)
BOOKS_PER_RUN = 1                    # Number of books to process in this session (e.g. 1, 5, 10, or 95)
MAX_SECTIONS = 80                    # Stage 3 only: uniform density (~6-8 small, ~15-25 medium, ~40-75 large)
=== END EDIT BLOCK ===

Work inside C:\Users\kazir\Documents\Agentic Harness\RAG Manager.
DO NOT call CLIProxyAPI, Ollama, or any external LLM API — YOU (the active model in this harness) generate the summaries or ontology yourself and write them directly into SQLite using RAG Manager's Python store.
Ensure RAG Manager (:27130) is stopped so you respect SQLite WAL single-writer safety.
Always store `model_name = f"{HARNESS}:{MODEL}"` in lowercase slug-case and `effort = EFFORT`.

Loop up to `BOOKS_PER_RUN` books, ONE BOOK AT A TIME (commit after EVERY book so progress is 100% resumable):
1. Query the next unprocessed book via `RagService(RagConfig.from_environment())` + `KgPipelineManager(svc).list_books()` (filtering to `CLUSTER` via `parse_cluster_filter(CLUSTER or None)` when non-empty):
   - If `STAGE == "raptor"`: pick the next book with `raptor_nodes == 0 and text_quality == "ok"` (preferring cluster order `academic` -> `cognition` -> `general` with `text_chunks >= 200` first, then remaining clean books; skip `"mojibake"` / `"no_text"`).
   - If `STAGE == "summary_ontology"`: pick the next book with `raptor_nodes > 0 and ontology_done == 0` (also respecting `CLUSTER` if set).
   - If none remain, stop the loop and report "All books complete!".
2. Load that book's inputs:
   - If `STAGE == "raptor"`: `_group_chunks_for_raptor(store.iter_graph_chunks(artifact_id=aid, include_embeddings=True), max_sections_per_book=MAX_SECTIONS)`.
   - If `STAGE == "summary_ontology"`: `store.iter_summary_nodes(artifact_id=aid, level=0)`.
3. Generate the output YOURSELF (no external API calls):
   - If `STAGE == "raptor"`: for each section (capped at 24,000 chars), write a crisp 4–6 sentence plain-text conceptual summary preserving key terms, definitions, formulas, and prerequisite ideas (no Markdown). Then write 1 consolidated Level-1 book summary.
   - If `STAGE == "summary_ontology"`: for each L0 summary `node`, extract ~3–6 canonical concepts and directed edges with these strict guardrails:
     * Concept `type` MUST be strictly one of `{"entity", "concept", "theme", "method", "skill"}` — NEVER invent custom types like `process`, `structure`, `theory`, `technique`, `disorder`, or `phenomenon`.
     * Reuse canonical concept names across summaries in the book (avoid duplicate synonyms like `Neuroplasticity` vs `Neural Plasticity`), give each a crisp 1-sentence `summary`, and include ZERO biographical, contributor, or publisher trivia.
     * Edge `relation` MUST be strictly one of the 6 `LEARNING_RELATIONS`:
       - `PREREQUISITE_OF`: understanding `source` is required BEFORE learning `target` (never use for biological causes, disease risk factors, or anatomical parts).
       - `DERIVED_FROM`: `target` follows logically or mathematically from `source` (check direction carefully).
       - `ANALOGY_OF`: `source` and `target` share structural/conceptual similarity.
       - `CONTRASTS_WITH`: `source` and `target` are importantly contrasted or opposed.
       - `SPECIAL_CASE_OF`: `source` is a narrower taxonomic subtype of `target` (never use for anatomical "part of").
       - `APPLIES_TO`: `source` (law, method, concept, tool) is applied to `target`.
     * Calibrate `weight` in `[0.70, 1.00]` (`0.95` core direct link, `0.85–0.90` standard link, `0.75–0.80` secondary link — do not emit flat `1.0` for everything).
     * ALWAYS set `source_chunk_id=node.summary_id` on every `ConceptEdgeRecord` (NEVER leave `source_chunk_id=None`).
4. Commit IMMEDIATELY after this book finishes:
   - If `STAGE == "raptor"`: `store.upsert_summary_nodes(records)` with `embedding_blob=_mean_embedding(...)`, `model_name=f"{HARNESS}:{MODEL}"`, `effort=EFFORT`.
   - If `STAGE == "summary_ontology"`: `store.apply_graph_extraction(concepts, edges, [], [])` + `store.record_summary_extraction_state([ExtractionStateRecord(node.summary_id, sha256(node.summary_text), "summary_ontology", model_name=f"{HARNESS}:{MODEL}", effort=EFFORT) for node in nodes])`.
   - Append 1 JSON line to `data/kg_model_bench.jsonl` (including `stage`, `harness`, `model`, `effort`, `book`, `artifact_id`, and counts + `input_chars`/`output_chars` for `summary_ontology` or `items_written`/`l0`/`l1` for `raptor`) and print a live ASCII progress line `[####------] X/BOOKS_PER_RUN | <book title> (written=N)`.
5. Immediately move to the next book until `BOOKS_PER_RUN` is reached, then run:
   - `uv run rag-manager kg-verify --stage <STAGE> --sample 5`
   - If `STAGE == "summary_ontology"`, also verify 0 invalid concept `type`s and 0 `source_chunk_id IS NULL` edges were written in this run.
6. Diagnostic escalation (ONLY if something looks broken — bad/mojibake Stage 0 text or embeddings, missing/corrupt Stage 3 RAPTOR summaries, or Stage 4 schema/density anomalies):
   - Run `uv run python scripts/kg_diagnose.py --stage <embedding|raptor|summary_ontology|all> --cluster "<CLUSTER>" --artifact-id <aid> --note "<brief description of what looked wrong>"`
   - This writes a compact read-only Markdown diagnostic report directly to `%USERPROFILE%\Downloads\rag-manager-kg-diagnostic-*.md` (never inside the repo) so you or another agent can inspect and fix the root cause.
```

---

## Tested Models

| `harness:model` | `effort` | Stage 3 (`raptor`) | Stage 4 (`summary_ontology`) |
| :--- | :--- | :--- | :--- |
| `freebuff:deepseek-v4.1-flash` | `high` | Pass | Pass (with strict schema/weight guardrails) |
| `opencode:hy-4-flash` | `high` | Pass | Not yet tested |
| `antigravity:gemini-4-hydrogen` | `medium` | — | Pass (3.62 edges/L0, 80% main component) |
| `antigravity:gemini-4-hydrogen` | `low` | Pass | Pass schema, **under-extracts** (~1.09 edges/L0; prefer `medium`) |

---

## Quick Verification & Diagnostic Commands

* **Shortlist & embed Stage 0→1 books first:** see [book-selection-criteria.md](book-selection-criteria.md) (`scripts/select_books.py` -> `scripts/embed_batch.py`)
* **Check KG coverage & CLIProxyAPI models:** `uv run rag-manager kg-status --json`
* **Verify 5 random Stage 3 RAPTOR summaries (with `model_name` & `effort`):** `uv run rag-manager kg-verify --stage raptor --sample 5`
* **Verify Stage 4 Learning-Ontology edges:** `uv run rag-manager kg-verify --stage summary_ontology --sample 5`
* **Generate Downloads diagnostic report (Stages 0 / 3 / 4):** `uv run python scripts/kg_diagnose.py --stage all --note "<reason>"`
