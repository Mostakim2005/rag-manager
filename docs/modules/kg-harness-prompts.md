# Reusable Direct-Harness KG Prompts (`kg-harness-prompts.md`)

Use this prompt inside **any agent harness** (`deepseek-harness`, `opencode`, `freebuff`, `command-code`, `antigravity`, etc.) with **any active model** to generate **Stage 3 (RAPTOR)** summaries or **Stage 4 (Summary-First Learning-Ontology)** edges directly into `data/rag_manager.sqlite3` — with zero external API calls, automatic `slug-case` provenance (`harness:model` + `effort`), and per-book pause/resume safety.

---

## Continuous Book-by-Book Prompt (Edit Only the Top Block)

```text
=== CHANGE ONLY THIS BLOCK ===
STAGE = "summary_ontology"           # "raptor" (Stage 3) OR "summary_ontology" (Stage 4)
HARNESS = "deepseek-harness"         # slug-case: e.g. "deepseek-harness" | "opencode" | "freebuff" | "command-code" | "antigravity"
MODEL = "subq-savant-1.4"            # slug-case model label
EFFORT = "high"                      # "none" | "low" | "medium" | "high" | "xhigh" | "max"
CLUSTER = ""                         # Optional: "academic" | "cognition" | "general" | "academic,cognition" | "" (all)
PROFILE = "auto"                     # "auto" (match model capability/AAII via scripts/select_kg_books.py) | "conceptual_dense" | "massive_or_drill" | "concise" | "all"
BOOKS_PER_RUN = 1                    # Number of books to process in this session (e.g. 1, 5, 10, or 95)
MAX_SECTIONS = 80                    # Stage 3 only: uniform density (~6-8 small, ~15-25 medium, ~40-75 large)
=== END EDIT BLOCK ===

Work inside C:\Users\kazir\Documents\Agentic Harness\RAG Manager.
DO NOT call CLIProxyAPI, Ollama, or any external LLM API — YOU (the active model in this harness) generate the summaries or ontology yourself and write them directly into SQLite using RAG Manager's Python store.
Ensure RAG Manager (:27130) is stopped so you respect SQLite WAL single-writer safety.
Always store `model_name = f"{HARNESS}:{MODEL}"` in lowercase slug-case and `effort = EFFORT`.

Loop up to `BOOKS_PER_RUN` books, ONE BOOK AT A TIME (commit after EVERY book so progress is 100% resumable):
1. Query the next unprocessed book matched to this model's capability and Database Manager AA Intelligence Index via `uv run python scripts/select_kg_books.py --stage <STAGE> --model "<HARNESS>:<MODEL>" --effort "<EFFORT>" --cluster "<CLUSTER>" --profile "<PROFILE>" --limit 1 --json` (or `select_next_kg_books(...)` from `scripts/select_kg_books.py :: select_next_kg_books`):
   - **Strict stop guard:** If `selected` is empty (either because the model's preferred `PROFILE` bucket is finished, its AA Intelligence Index is below the stage/profile floor, or its `min_effort`/`max_l0` quirk guard blocks it), **STOP IMMEDIATELY** and report the exact `message` (never silently force an unsuitable model onto mismatched books).
   - If `STAGE == "raptor"` and `PROFILE == "auto"`, it selects clean books (`text_quality == "ok"` and `raptor_nodes == 0`, prioritizing `academic` -> `cognition` -> `general` with `text_chunks >= 200`).
   - If `STAGE == "summary_ontology"` and `PROFILE == "auto"`, it routes using `scripts/kg_model_routing.json` + Database Manager AAII (`conceptual_dense`, `massive_or_drill`, `concise`, skipping `islamic_verse` unless `CLUSTER` includes `"islamic"`).
2. Load that book's inputs:
   - If `STAGE == "raptor"`: `_group_chunks_for_raptor(store.iter_graph_chunks(artifact_id=aid, include_embeddings=True), max_sections_per_book=MAX_SECTIONS)`.
   - If `STAGE == "summary_ontology"`: `store.iter_summary_nodes(artifact_id=aid, level=0)`.
3. Generate the output YOURSELF (no external API calls):
   - If `STAGE == "raptor"`: for each section (capped at 24,000 chars), write a crisp 4–6 sentence plain-text conceptual summary preserving key terms, definitions, legible equations/formulas (never guess garbled PDF math glyphs), and explicit prerequisite ideas when stated (no Markdown; ignore ads/promotional noise and summarize purely non-technical sections like catalogs or indexes concisely). Then write 1 consolidated Level-1 book summary.
   - If `STAGE == "summary_ontology"`: for each L0 summary `node`, extract ~3–6 canonical concepts and directed edges with these strict guardrails:
     * **Skip non-technical / promotional boilerplate:** If an L0 summary covers only company training catalogs, promotional brochures, copyright/front-matter, or navigational index pages with no substantive domain concepts, emit `concepts: []` and `edges: []` for that `summary_id` (still record its `summary_extraction_state` row so the book completes cleanly).
     * Concept `type` MUST be strictly one of `{"entity", "concept", "theme", "method", "skill"}` — NEVER invent custom types like `process`, `structure`, `theory`, `technique`, `disorder`, or `phenomenon`. Use `concept` (not `entity`) for mathematical/scientific abstractions like `Vector Field`, `Saddle Point`, `Critical Point`, or `Theorem`; reserve `entity` for concrete devices, organizations, people, places, or named systems.
     * **Reuse & cross-section bridging:** Reuse canonical concept names across summaries in the book (avoid duplicate synonyms like `Neuroplasticity` vs `Neural Plasticity`), give each a crisp 1-sentence `summary`, and include ZERO biographical, contributor, or publisher trivia. Whenever a later section introduces devices, methods, or subsystems that clearly belong to an earlier section's core concept (e.g., linking `Protective Relay` or `IED` back to `Electrical Protection`), reuse that earlier concept and emit the bridging edge so the book does not fragment into disconnected islands.
     * Edge `relation` MUST be strictly one of the 6 `LEARNING_RELATIONS`:
       - `PREREQUISITE_OF`: understanding `source` is strictly required BEFORE learning `target` (never use for parallel sibling topics, biological causes, disease risk factors, or anatomical parts; double-check exact direction, e.g. `Nyquist Sampling Theorem -> Digital Signal Processing`, not `Modulation`).
       - `DERIVED_FROM`: `target` follows logically or mathematically from `source` (check direction carefully; actively look for equation/law derivations).
       - `ANALOGY_OF`: `source` and `target` share structural/conceptual similarity.
       - `CONTRASTS_WITH`: `source` and `target` are importantly contrasted or opposed (look for explicit pairs like transient vs. permanent, synchronous vs. asynchronous, fuse vs. relay).
       - `SPECIAL_CASE_OF`: `source` is a narrower taxonomic subtype of `target` ONLY (never use for anatomical "part of", physical components, or disturbances/phenomena vs. quality metrics like `Harmonics` -> `Power Quality`).
       - `APPLIES_TO`: `source` (law, method, concept, tool) is applied to `target` — do not force `APPLIES_TO` as a catch-all when a `DERIVED_FROM`, `CONTRASTS_WITH`, `PREREQUISITE_OF`, or `SPECIAL_CASE_OF` relation fits better (especially on math/EE derivations and opposing pairs), and verify from text rather than misreading formula parameters (e.g., impedance in a decibel ratio formula does not mean `Decibel` applies to `Impedance`).
     * **No redundant 2-cycles:** Never emit a reverse edge on a concept pair already linked in the same book (e.g., do not emit `B -> PREREQUISITE_OF -> A` when `A -> SPECIAL_CASE_OF -> B` or `A -> APPLIES_TO -> B` already exists).
     * Calibrate `weight` in `[0.70, 1.00]` (`0.95` core direct link, `0.85–0.90` standard link, `0.75–0.80` secondary link — do not emit flat `1.0` for everything).
     * ALWAYS set `source_chunk_id=node.summary_id` on every `ConceptEdgeRecord` (NEVER leave `source_chunk_id=None`).
4. Commit IMMEDIATELY after this book finishes:
   - If `STAGE == "raptor"`: `store.upsert_summary_nodes(records)` with `embedding_blob=_mean_embedding(...)`, `model_name=f"{HARNESS}:{MODEL}"`, `effort=EFFORT`.
   - If `STAGE == "summary_ontology"`: `store.apply_graph_extraction(concepts, edges, [], [])` + `store.record_summary_extraction_state([ExtractionStateRecord(node.summary_id, sha256(node.summary_text), "summary_ontology", model_name=f"{HARNESS}:{MODEL}", effort=EFFORT) for node in nodes])`.
   - Append 1 JSON line to `data/kg_model_bench.jsonl` (including `stage`, `harness`, `model`, `effort`, `book`, `artifact_id`, and counts + `input_chars`/`output_chars` for `summary_ontology` or `items_written`/`l0`/`l1` for `raptor`) and print a live ASCII progress line `[####------] X/BOOKS_PER_RUN | <book title> (written=N)`.
5. Immediately move to the next book until `BOOKS_PER_RUN` is reached, then run:
   - `uv run rag-manager kg-verify --stage <STAGE> --sample 5`
   - If `STAGE == "summary_ontology"`, also verify `0` invalid concept `type`s, `0` `source_chunk_id IS NULL` edges, `0` reciprocal 2-cycle pairs, `0` promotional/catalog concepts, and strong connectivity (>=75% of the book's concepts in the largest connected component on multi-section technical books).
6. Diagnostic escalation (ONLY if something looks broken — bad/mojibake Stage 0 text or embeddings, missing/corrupt Stage 3 RAPTOR summaries, or Stage 4 schema/density anomalies):
   - Run `uv run python scripts/kg_diagnose.py --stage <embedding|raptor|summary_ontology|all> --cluster "<CLUSTER>" --artifact-id <aid> --note "<brief description of what looked wrong>"`
   - This writes a compact read-only Markdown diagnostic report directly to `%USERPROFILE%\Downloads\rag-manager-kg-diagnostic-*.md` (never inside the repo) so you or another agent can inspect and fix the root cause.
```

---

## Tested Models
*(Full per-stage empirical telemetry, SQLite quality audits, and Stage 0–5 routing live in [kg-model-comparison.md](kg-model-comparison.md).)*

| `harness:model` | `effort` | Stage 3 (`raptor`) | Stage 4 (`summary_ontology`) |
| :--- | :--- | :--- | :--- |
| `opencode:muse-ember-1.1` | `xhigh` | Pass (`n=1`, `1,245` med chars/L0, `0` leaks; rich numeric detail, verbose tail up to `2,880`) | **Recommended Primary** (`n=6`, `148` L0s, `3.36` edges/L0, **`100.0%` LCC on all 6/6 books**, `42.0%` reuse, `0` 2-cycles; watch `APPLIES_TO` overuse on STEM) |
| `deepseek-harness:subq-savant-1.4` | `high` | Pass (`n=104`, `595` med / `662` mean chars/L0, `0` markdown leaks) | Mixed by length (`n=21`, `176` L0s, `2.93` edges/L0, `87.3%` avg LCC; `100%` on small `1–8`-L0 books, fragments to `6.4%–64.3%` LCC on `9–26`-L0 books) |
| `freebuff:deepseek-v4.1-flash` | `high` | Pass (`n=18`, `854` med chars/L0; avoid `max` due to `5,457`-char tail) | Pass (`n=17`, `3.82` edges/L0 with strict schema/weight guardrails) |
| `opencode:hy-4-flash` | `high` | Pass (`n=163`, `640` med chars/L0, tightest bulk consistency) | Not yet tested |
| `antigravity:gemini-4-hydrogen` | `high` | — | Pass (`n=5`, `426` L0s, `1.77` edges/L0, `99.3%` avg LCC, `70.7%` reuse, `0` 2-cycles; lean density on `80+`-L0 STEM textbooks) |
| `antigravity:gemini-4-hydrogen` | `medium` | — | Mixed (`3.62` edges/L0 early single-book; `0.96` edges/L0 across `n=22` batch) |
| `antigravity:gemini-4-hydrogen` | `low` | Pass (`n=1`, `871` med chars/L0) | Pass schema, **under-extracts** (`1.27` edges/L0 across `n=2`; prefer `medium`+) |

---

## Quick Verification & Diagnostic Commands

* **Shortlist & embed Stage 0→1 books first:** see [book-selection-criteria.md](book-selection-criteria.md) (`scripts/select_books.py` -> `scripts/embed_batch.py`)
* **Check KG coverage & CLIProxyAPI models:** `uv run rag-manager kg-status --json`
* **Verify 5 random Stage 3 RAPTOR summaries (with `model_name` & `effort`):** `uv run rag-manager kg-verify --stage raptor --sample 5`
* **Verify Stage 4 Learning-Ontology edges:** `uv run rag-manager kg-verify --stage summary_ontology --sample 5`
* **Generate Downloads diagnostic report (Stages 0 / 3 / 4):** `uv run python scripts/kg_diagnose.py --stage all --note "<reason>"`
