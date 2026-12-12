# Pipeline Stage & Model Comparison (`docs/modules/kg-model-comparison.md`)
> Empirical comparison of models and engines across `RAG Manager` Stages 0–5, grounded in `data/rag_manager.sqlite3` (`7,443`+ RAPTOR summary nodes, `1,767` surviving Stage 4 ontology edges) and `data/kg_model_bench.jsonl` (`432` recorded benchmark runs).
> **Companion Prompt & Guardrails:** [kg-harness-prompts.md](kg-harness-prompts.md).

## 1. Stage-by-Stage Recommended Routing

| Stage | Purpose | Engine / Model Tier | Recommended Choice | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0** | PDF/EPUB text extraction & multimodal embedding | Local Ollama + Groq Whisper | `embeddinggemma-2:440m` + `whisper-large-v3` | `768d` shared text/image vectors (`src/rag_manager/embedder.py :: OllamaMultimodalClient`, `src/rag_manager/transcribe.py :: transcribe_media_file`). `embeddinggemma-2:270m` is an optional text fallback. |
| **Stage 1** | Structural graph (TOC, headings, wikilinks, Anki, `xref`) | Zero-LLM deterministic parser | `extract_structural` | Free and instant (`src/rag_manager/graph.py :: extract_structural`). |
| **Stage 2** | Top-40 RRF candidate reranking | Offline lexical or HTTP cross-encoder | `LexicalContextualReranker` (offline) / `HttpCrossEncoderReranker` (live endpoint) | Zero indexing token cost (`src/rag_manager/reranker.py :: LexicalContextualReranker`, `:: HttpCrossEncoderReranker`). |
| **Stage 3** | `raptor` (L0 section + L1 book plain-text summaries) | High-throughput or deep-detail in-harness LLM | `opencode:hy-4-flash` (`high`) or `deepseek-harness:subq-savant-1.4` (`high`) for bulk; `opencode:muse-ember-1.1` (`xhigh`) for dense detail | `muse-ember-1.1` (`xhigh`) produces the richest factual/numeric preservation (`1,245` median chars/L0), while `hy-4-flash` (`163` books) and `subq-savant-1.4` (`104` books) stay tightly inside the 4–6 sentence budget. |
| **Stage 4** | `summary_ontology` (6-relation Learning-Ontology graph) | Frontier / high-precision reasoning LLM | `opencode:muse-ember-1.1` (`xhigh`) for dense `3–4` edges/L0; `antigravity:gemini-4-hydrogen` (`high`) for lean high-reuse STEM graphs; `deepseek-harness:subq-savant-1.4` (`high`) for small `<=8`-L0 books | `muse-ember-1.1` hits `100.0%` LCC (`n=6`, `3.36` edges/L0) with higher `APPLIES_TO`; `gemini-4-hydrogen` (`high`) hits `99.3%` avg LCC on `80–88`-L0 STEM textbooks (`n=5`, `426` L0s) with `70.7%` reuse and `5.7%` `DERIVED_FROM` at leaner density (`1.77` edges/L0); `subq-savant-1.4` fragments to `6.4%–64.3%` LCC on `9–26`-L0 books. |
| **Stage 5** | `associative` / `graph` recall at query time | Zero-LLM graph traversal | `NetworkX` Personalized PageRank | Deterministic query-time spreading activation (`src/rag_manager/graph.py :: personalized_pagerank`). |

---

## 2. Stage 3 (`raptor`) Model Comparison

Metrics below are measured directly from `summary_nodes` in `data/rag_manager.sqlite3` (`306` unique books with RAPTOR nodes; `0` markdown leaks and `0` missing embeddings across all runs) cross-referenced with `data/kg_model_bench.jsonl`.

| `harness:model` | `effort` | Books (SQLite) | L0 Nodes | L0 Len Median / Mean (p10–p90) | Avg Sentences / L0 | L1 Mean Len | `<80` Char L0s | Assessment |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `opencode:muse-ember-1.1` | `xhigh` | 1 | 67 | `1,245` / `1,296` (`702–1,935`) | 5.7 | `1,920` | 0 | **Highest factual density & clean front-matter handling** (`Cover` 128 chars, `Title Page` 246 chars). Can overshoot ~1,500 chars on long sections (`max=2,880`; `Contents` TOC 1,007 chars). Tested on `n=1` (`Stock Market 101`). |
| `deepseek-harness:subq-savant-1.4` | `high` | 104 | 1,030 | `595` / `662` (`333–1,180`) | 4.4 | `745` | 16 | **Proven STEM workhorse.** Disciplined length, preserves formulas (`100 + 200x - 5x^2 = 0`), compresses `Cover` noise to 69-char placeholders (all 16 `<80`-char L0s are intentional `Cover` skips). |
| `opencode:hy-4-flash` | `high` | 163 | 4,733 | `640` / `636` (`365–859`) | 4.2 | `1,023` | 0 | **Most consistent bulk runner.** Tightest L0 length spread (`p10–p90` `365–859`) across 163 books (`165` bench runs) with zero markdown leakage. |
| `freebuff:deepseek-v4.1-flash` | `high` | 18 | 610 | `854` / `848` (`682–1,031`) | 5.1 | `1,449` | 0 | **Very well balanced.** Sits squarely in the 4–6 sentence / ~850-char target range with clean prose across 18 books. |
| `freebuff:deepseek-v4.1-flash` | `max` | 16 | 628 | `687` / `1,158` (`459–3,287`) | 4.9 | `2,400` | 0 | **Over-verbose tail (`max=5,457`).** High variance on worked-example math chapters (`College Algebra Demystified` reached `5,100` chars); prefer `high` over `max`. |
| `deepseek-harness:deepseek-v4.1-flash` | `high` | 1 | 23 | `1,215` / `1,216` (`1,047–1,463`) | 5.3 | `2,013` | 0 | **Pass (`n=1`).** Clean ~1,200-char summaries on `A students guide to waves`. |
| `antigravity:gemini-4-hydrogen` | `low` | 1 | 23 | `871` / `860` (`718–957`) | 3.9 | `1,414` | 0 | **Pass (`n=1`).** Crisp, concise summaries on `30-Second Brain` even at `low` effort. |
| `antigravity:gemini-4-neon` | `low` | 1 | 24 | `889` / `877` (`816–948`) | 5.5 | `1,571` | 0 | **Pass (`n=1`).** Clean conceptual density on `A Student's Guide to Maxwell's Equations`. |

### Stage 3 Verdict on `opencode:muse-ember-1.1` (`xhigh`)
* **Strengths:** Tested on `Stock Market 101` (`67` L0 + `1` L1), `muse-ember-1.1` produced clean plain text (`0` markdown leaks, `0` missing embeddings) with standout numeric, formula, and real-world example fidelity (e.g., exact PEG ratio arithmetic `200/40 = 5` vs `40/10 = 4`, Williams Act Schedule 13D `5%`/`10 days` thresholds, and multi-entity corporate cases). Front-matter pages (`Cover`, `Title Page`, `Copyright Page`) were kept brief and explicitly marked non-substantive where appropriate.
* **Caveats:** At `xhigh`, dense narrative sections expand up to `2,414–2,880` chars (roughly 2× `hy-4-flash` or `subq-savant-1.4` and ~50% longer than `deepseek-v4.1-flash` `high`), and the `Contents` table of contents ran `1,007` chars rather than a 1–2 sentence index notice. For 100+ book bulk Stage 3 runs, `hy-4-flash` (`high`), `subq-savant-1.4` (`high`), or `deepseek-v4.1-flash` (`high`) keep L0 chunks tighter for Stage 4 context budgets; `muse-ember-1.1` excels when maximum detail retention is desired on high-value study books (and has not yet been tested at `high` or on equation-heavy STEM PDFs).

---

## 3. Stage 4 (`summary_ontology`) Model Comparison

Stage 4 extracts canonical concepts (`entity`, `concept`, `theme`, `method`, `skill`) and directed `LEARNING_RELATIONS` edges (`PREREQUISITE_OF`, `DERIVED_FROM`, `ANALOGY_OF`, `CONTRASTS_WITH`, `SPECIAL_CASE_OF`, `APPLIES_TO`) from Stage 3 L0 summaries (`src/rag_manager/graph.py :: extract_summary_ontology`).

> [!NOTE]
> `data/kg_model_bench.jsonl` records `75` Stage 4 book runs across 6 model/effort configurations. Surviving SQLite `concept_edges` exist for `antigravity:gemini-4-hydrogen` (`high`, `5` books, `753` edges), `opencode:muse-ember-1.1` (`xhigh`, `6` books, `498` edges), and `deepseek-harness:subq-savant-1.4` (`high`, `21` books, `516` edges); earlier `gemini-4-hydrogen` (`low`/`medium`) and `deepseek-v4.1-flash` (`high`) edges were pruned prior to the fix documented in `DECISIONS_AND_TRAPS.md` (`src/rag_manager/db.py :: IndexStore._prune_orphan_concepts`).

### Bench Throughput & Extraction Density (`data/kg_model_bench.jsonl`)

| `harness:model` | `effort` | Books | L0s Processed | Concepts / L0 | Edges / L0 | `out_chars / in_chars` | SQLite Audit Available | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `opencode:muse-ember-1.1` | `xhigh` | 6 | 148 | `2.98` | `3.36` | `0.81` (`85,320 / 105,110`) | Yes (`498` edges) | **Recommended Primary (`n=6`, `100%` LCC, dense)** |
| `antigravity:gemini-4-hydrogen` | `high` | 5 | 426 | `1.15` | `1.78` (`1.77` SQLite) | `0.61` (`185,484 / 303,479`) | Yes (`753` edges) | **Pass (`n=5` large `80–88`-L0 STEM books, `99.3%` LCC, lean density)** |
| `deepseek-harness:subq-savant-1.4` | `high` | 21 | 176 | `3.11` | `2.93` | `1.31` (`185,504 / 141,696`) | Yes (`516` edges) | **Strong on small `<=8`-L0 books; fragments at `20+` L0s** |
| `freebuff:deepseek-v4.1-flash` | `high` | 17 | 237 | `4.52` | `3.82` | `1.07` (`230,194 / 215,212`) | No (pruned pre-fix) | **Pass (with strict guardrails)** |
| `antigravity:gemini-4-hydrogen` | `medium` | 22 | 764 | `0.80` | `0.96` | `0.24` (`138,261 / 569,635`) | No (pruned pre-fix) | **Sparse across batch** (early single-book sample hit `3.62` edges/L0, `80%` LCC, but 22-book batch averaged `0.96`) |
| `antigravity:gemini-4-hydrogen` | `low` | 2 | 26 | `1.42` | `1.27` | `0.23` (`7,201 / 31,006`) | No (pruned pre-fix) | **Under-extracts** (schema valid, too few edges) |
| `opencode:hy-4-flash` | `high` | — | — | — | — | — | — | **Not yet tested** |

### SQLite Graph Quality Head-to-Head (`gemini-4-hydrogen` vs. `muse-ember-1.1` vs. `subq-savant-1.4`)

| Quality Metric | `antigravity:gemini-4-hydrogen` (`high`, `n=5`) | `opencode:muse-ember-1.1` (`xhigh`, `n=6`) | `deepseek-harness:subq-savant-1.4` (`high`, `n=21`) | Target / Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Books / L0s (`skipped`) / Edges** | `5` / `426` (`25`) / `753` (`1.88`/substantive L0) | `6` / `148` (`12`) / `498` (`3.66`/substantive L0) | `21` / `176` (`28`) / `516` (`3.49`/substantive L0) | Consistent coverage + boilerplate skip |
| **Invalid Concept Types / Relations** | `0` / `0` | `0` / `0` | `0` / `0` | `0` (`entity`, `concept`, `theme`, `method`, `skill`) |
| **`source_chunk_id IS NULL` / Self-Loops** | `0` / `0` | `0` / `0` | `0` / `0` | `0` |
| **Reciprocal 2-Cycle Pairs** | `0` | `0` | `0` | `0` |
| **Weight Calibration (`avg`, range, distinct)** | `0.891`, `0.70–0.95`, `6` values (`0.0%` flat `1.0`) | `0.858`, `0.70–0.95`, `7` values (`0.0%` flat `1.0`) | `0.850`, `0.70–0.95`, `6` values (`0.0%` flat `1.0`) | `[0.70, 1.00]`, no flat `1.0`s |
| **Largest Connected Component (Avg LCC)** | `99.3%` (`100%` on 4/5 `80–88`-L0 books; `96.5%` on 1) | **`100.0%` on all `6/6` books** (up to `52` L0s) | `87.3%` avg (`100%` small; **`6.4%–64.3%`** on 4/5 `Dec 10` books) | `>= 75%` |
| **Cross-Section Concept Reuse (`>= 2` L0s)** | **`70.7%`** (`345/488`) | `42.0%` (`185/440`) | `26.3%` (`144/547`) | Reuse canonical names across sections |
| **Concept Types Used** | `concept` (335), `entity` (80), `method` (35), `skill` (20), `theme` (18) | `concept` (244), `entity` (110), `method` (61), `theme` (21), `skill` (4) | `concept` (423), `method` (77), `entity` (30), `skill` (13), `theme` (4) | Strictly in allowed set |
| **`APPLIES_TO` Share** | `38.2%` (`288/753`) | `56.4%` (`281/498`) | `35.7%` (`184/516`) | Avoid overusing `APPLIES_TO` as a catch-all |
| **`PREREQUISITE_OF` Share** | `34.4%` (`259/753`) | `22.9%` (`114/498`) | `27.3%` (`141/516`) | Strict learning prerequisite order |
| **`CONTRASTS_WITH` Share** | `9.4%` (`71/753`) | `6.6%` (`33/498`) | `17.8%` (`92/516`) | Capture explicit contrasts |
| **`SPECIAL_CASE_OF` / `DERIVED_FROM` / `ANALOGY_OF`** | `9.8%` (74) / `5.7%` (43) / `2.4%` (18) | `11.8%` (59) / `1.0%` (5) / `1.2%` (6) | `10.3%` (53) / `7.9%` (41) / `1.0%` (5) | Use all 6 relations accurately |

### Stage 4 Verdicts: `gemini-4-hydrogen` (`high`) vs. `muse-ember-1.1` (`xhigh`) vs. `subq-savant-1.4` (`high`)
* **`opencode:muse-ember-1.1` (`xhigh`) — Best Density + Connectivity Balance:** Across `6` books spanning STEM and survey titles (*AC and DC Circuit Basics*, *Advanced Calculus Demystified*, *Algebra I for Dummies*, *Accounting Demystified*, *30-Second Economics*, *A Short History of Nearly Everything*), `muse-ember-1.1` hit **`100.0%` LCC on every single book** at `3.36` edges/L0 (`3.66`/substantive L0) and `42.0%` cross-section reuse. Watch-outs: leaned heavily on `APPLIES_TO` on STEM (`75.4%` on *AC and DC Circuit Basics*, only `1.0%` `DERIVED_FROM` overall) and tagged math abstractions like `Saddle Point`, `Critical Point`, and `Vector Field` as `entity`.
* **`antigravity:gemini-4-hydrogen` (`high`) — Cleanest Canonical Backbone on Massive STEM Textbooks, Leaner Edge Density:** Tested on `5` large `80–88`-L0 `academic` textbooks (*Conceptual Physics 12e*, *Practical Electronics for Inventors 4e*, *Engineering Fundamentals*, *Introductory Chemistry 6e*, *How Things Work 6e*; `426` L0s total, `25` boilerplate skipped), `gemini-4-hydrogen` (`high`) achieved `0` schema/2-cycle/null/flat-weight errors, **`99.3%` avg LCC** (`100.0%` on 4/5 books, `96.5%` on *Conceptual Physics*), **`70.7%` cross-section concept reuse**, and balanced relations (`38.2%` `APPLIES_TO`, `34.4%` `PREREQUISITE_OF`, `9.4%` `CONTRASTS_WITH`, `5.7%` `DERIVED_FROM`). Trade-off: edge density per L0 was **leaner** (`1.77` SQLite edges/L0 overall; `2.79`/L0 on *Conceptual Physics*, `1.25–1.93`/L0 on Books 2–5) because it emitted `1–3` high-signal canonical edges per section rather than `3–6` on review/problem-set windows.
* **`deepseek-harness:subq-savant-1.4` (`high`) — Strong Semantic Nuance, Fragments at Scale:** On small `1–8` L0 books, `subq-savant-1.4` produced clean `100%` LCC graphs with rich `DERIVED_FROM` (`7.9%`) and `CONTRASTS_WITH` (`17.8%`) coverage. However, on `9–26` L0 books in the `Dec 10` batch it failed the `>=75%` connectivity gate on 4 of 5 titles (*50 Psychology Ideas*: `6.4%` LCC / `31` components; *50 Political Ideas*: `26.3%` LCC / `18` components; *A Mind for Numbers*: `56.8%` LCC / `3` components; *30-Second Politics*: `64.3%` LCC / `6` components) and ran much slower (~`33 min` for 5 books).

---

## 4. Plain-English Stage 4 Routing Guide (When to Choose Lean vs. Denser)

Think of Stage 4 as building a **concept road map** so Stage 5 (`associative` / Personalized PageRank) can walk from one idea to related ideas across a whole book:

* **When Lean (`antigravity:gemini-4-hydrogen` `high`, ~1.5–2 edges/L0, 70%+ concept reuse) Wins:**
  * **Massive `55–88`-L0 textbooks & manuals** (*Principles of Electronics*, *Electric Machines*, *Physics For Dummies*, *Power Plant Engineering*, *Starting an Online Business*): each chapter repeats core building blocks across dozens of sub-sections. A lean backbone keeps `100%` connectivity with clean canonical hubs and avoids drowning PageRank in repetitive micro-edges.
  * **Workbooks, Schaum's Outlines, & Exam Prep** (*Schaum's Outlines*, *English Grammar in Use*, *AP Physics 1 Premium*, *LessonBench Foundations*): worked-problem sections reuse the same formulas with new numbers, so lean extraction skips noise and keeps derivations (`PREREQUISITE_OF` / `DERIVED_FROM`) sharp.
* **When Denser (`opencode:muse-ember-1.1` `xhigh`, ~3.4–4.6 edges/L0, 100% LCC) Wins:**
  * **Idea-dense / Mental-Model / Cognition / Strategy Books (`16–54` L0s)** (*Atomic Habits*, *Deep Work*, *Dopamine Nation*, *Make It Stick*, *Peak*, *Cognitive Load Theory*, *Thinking in Systems*, *The Art of Thinking Clearly*, *How Not to Be Wrong*, *Game Theory 101*): every section introduces distinct frameworks and contrasts (`CONTRASTS_WITH`), where lean `1–2` edge extraction would leave sub-ideas unmapped.
  * **Medium Conceptual STEM & Business Primers (`16–53` L0s)** (*Organic Chemistry Demystified*, *Why Chemical Reactions Happen*, *Grokking Algorithms*, *How Computers Really Work*, *Power Electronics Basics*, *No Bullshit Guide to Linear Algebra*, *Economics Demystified*): dense enough to unpack mechanisms while staying `100%` connected.
* **When `deepseek-harness:subq-savant-1.4` (`high`) Wins:**
  * **Small `<= 15`-L0 primers & *Very Short Introductions*** (*Fractals VSI*, *Probability VSI*, *Waves VSI*, *MATLAB Demystified*): captures rich `DERIVED_FROM` and `CONTRASTS_WITH` edges without hitting the `20+`-L0 cross-section fragmentation seen on longer books.
* **Live Automatic Selector (`scripts/select_kg_books.py :: select_next_kg_books`):** Any harness running [kg-harness-prompts.md](kg-harness-prompts.md) automatically filters the pending queue by `(stage, harness:model, effort)` against `scripts/kg_model_routing.json` and **Database Manager's AA Intelligence Index** (`ai_explorer`):
  * **Profile AAII Floors:** `concise` (`<= 15` L0s) requires `>= 28.0` AA; `conceptual_dense` (`16–54` L0s, non-drill) requires `>= 32.0` AA; `massive_or_drill` (`>= 55` L0s or workbooks/Schaum's/exam prep) requires `>= 38.0` AA; Stage 3 `raptor` requires `>= 22.0` AA; unknown/future models with `>= 48.0` AA qualify for all non-Islamic buckets.
  * **Strict Bucket Stop & Quirk Guards:** When a model's preferred bucket runs empty — or if an effort/quirk check fails (e.g. `gemini-4-hydrogen` below `high`, `subq-savant-1.4` on `> 15` L0s, `hy-4-flash` on Stage 4) — the selector returns `selected = []` and stops cleanly rather than wasting tokens on mismatched books.
  * **Live Queue Snapshot:** The categorized list of all `276` pending embedded books (`79` `muse-ember-1.1`, `48` `gemini-4-hydrogen`, `35` `subq-savant-1.4`, `114` `islamic/Quran` deferred to `rag_islamic_lookup`) lives at `data/kg_work/stage4_routing_list.md`.

---

## 5. Verification & Diagnostic Anchors
* Benchmark ledger: `data/kg_model_bench.jsonl`
* SQLite read-only inspection & health check: `scripts/kg_diagnose.py :: _diagnose_stage3`, `:: _diagnose_stage4`
* Stage 4 schema & extraction runner: `src/rag_manager/graph.py :: LEARNING_RELATIONS`, `:: extract_summary_ontology`, `:: summarize_raptor`
* Reranker & embedder modules: `src/rag_manager/reranker.py :: create_reranker`, `src/rag_manager/embedder.py :: OllamaMultimodalClient`
