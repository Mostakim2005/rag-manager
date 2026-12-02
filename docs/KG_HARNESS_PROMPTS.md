# Reusable Direct-Harness KG Prompts (Stage 3 RAPTOR & Stage 4 Learning-Ontology)

Use this prompt inside **any agent harness** (`deepseek-harness`, `opencode`, `freebuff`, `command-code`, `antigravity`, etc.) with **any active model** to generate **Stage 3 (RAPTOR)** summaries or **Stage 4 (Summary-First Learning-Ontology)** edges directly into `data/rag_manager.sqlite3` — with zero external API calls, automatic `slug-case` provenance (`harness:model` + `effort`), and per-book pause/resume safety.

---

## Continuous Book-by-Book Prompt (Edit Only the Top Block)

```text
=== CHANGE ONLY THIS BLOCK ===
STAGE = "raptor"                     # "raptor" (Stage 3) OR "summary_ontology" (Stage 4)
HARNESS = "freebuff"         # slug-case: e.g. "deepseek-harness" | "opencode" | "freebuff" | "command-code" | "antigravity"
MODEL = "deepseek-v4.1-flash"        # slug-case model label
EFFORT = "high"                      # "none" | "low" | "medium" | "high"
BOOKS_PER_RUN = 5                    # Number of books to process in this session (e.g. 5, 10, or 95 for all)
MAX_SECTIONS = 80                    # uniform density (~6-8 small books, ~15-25 medium, ~40-75 large)
=== END EDIT BLOCK ===

Work inside C:\Users\kazir\Documents\Agentic Harness\RAG Manager.
DO NOT call CLIProxyAPI, Ollama, or any external LLM API — YOU (the active model in this harness) generate the summaries or ontology yourself and write them directly into SQLite using RAG Manager's Python store.
Ensure RAG Manager (:27130) is stopped so you respect SQLite WAL single-writer safety.
Always store `model_name = f"{HARNESS}:{MODEL}"` in lowercase slug-case.

Loop up to `BOOKS_PER_RUN` books, ONE BOOK AT A TIME (commit after EVERY book so progress is 100% resumable):
1. Query the next unprocessed book via `RagService(RagConfig.from_environment())` + `KgPipelineManager(svc).list_books()`:
   - For STAGE == "raptor": pick the next book with `raptor_nodes == 0 and text_quality == "ok"` (preferring STEM/EE/Physics/Math/CS/Biology books with `text_chunks >= 200` first, then all remaining clean books; automatically skip `"mojibake"` / `"no_text"` books).
   - For STAGE == "summary_ontology": pick the next book with `raptor_nodes > 0 and ontology_done == 0`.
   - If none remain, stop the loop and report "All books complete!".
2. Load that book's inputs:
   - STAGE == "raptor": `_group_chunks_for_raptor(store.iter_graph_chunks(artifact_id=aid, include_embeddings=True), max_sections_per_book=MAX_SECTIONS)`.
   - STAGE == "summary_ontology": `store.iter_summary_nodes(artifact_id=aid, level=0)`.
3. Generate the output YOURSELF (no external API calls):
   - STAGE == "raptor": for each section (capped at 24,000 chars), write a crisp 4–6 sentence plain-text conceptual summary preserving key terms, definitions, formulas, and prerequisite ideas (no Markdown). Then write 1 consolidated Level-1 book summary.
   - STAGE == "summary_ontology": for each L0 summary, extract canonical concepts + directed edges STRICTLY using only these 6 relations: `PREREQUISITE_OF`, `DERIVED_FROM`, `ANALOGY_OF`, `CONTRASTS_WITH`, `SPECIAL_CASE_OF`, `APPLIES_TO` (zero biographical/publisher trivia).
4. Commit IMMEDIATELY after this book finishes:
   - STAGE == "raptor": `store.upsert_summary_nodes(records)` with `embedding_blob=_mean_embedding(...)`, `model_name=f"{HARNESS}:{MODEL}"`, `effort=EFFORT`.
   - STAGE == "summary_ontology": `store.apply_graph_extraction(concepts, edges, [], [])` + `store.record_summary_extraction_state([ExtractionStateRecord(summary_id, sha256(summary_text), "summary_ontology", model_name=f"{HARNESS}:{MODEL}", effort=EFFORT), ...])`.
   - Append 1 JSON line to `data/kg_model_bench.jsonl` and print a live ASCII progress line `[####------] X/BOOKS_PER_RUN | <book title> (written=N)`.
5. Immediately move to the next book until `BOOKS_PER_RUN` is reached, then run `uv run rag-manager kg-verify --stage <STAGE> --sample 5` at the end.
```

---

## Quick Verification Commands

* **Check KG coverage & CLIProxyAPI models:** `uv run rag-manager kg-status --json`
* **Verify 5 random Stage 3 RAPTOR summaries (with `model_name` & `effort`):** `uv run rag-manager kg-verify --stage raptor --sample 5`
* **Verify Stage 4 Learning-Ontology edges:** `uv run rag-manager kg-verify --stage summary_ontology --sample 5`
