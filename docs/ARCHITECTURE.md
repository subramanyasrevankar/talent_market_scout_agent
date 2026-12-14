# Talent Market Scout Agent — Architecture

## a. Overview
The Talent Market Scout Agent turns a hiring request into an evidence-backed market brief (demand, compensation, skills, hiring outlook, and run notes). It separates responsibilities into three layers:
- **LLM layer** (`src/talent_scout/llm.py`): plans `adzuna_search` tool calls and phrases `MarketBrief` / `NarrativeSchema` prose.
- **Python layer** (`src/talent_scout/analysis.py`, `src/talent_scout/skills_taxonomy.py`, `src/talent_scout/brief.py`): computes every number, normalizes salaries, counts skills deterministically, and enforces prose-vs-stats validation.
- **Graph layer** (`src/talent_scout/graph.py`, `src/talent_scout/state.py`): orchestrates typed state, conditional routing, human-in-the-loop `interrupt()`/`Command(resume=...)` pauses, and bounded retries.

## b. Graph Diagram & Nodes
See [docs/graph.mmd](graph.mmd) for the generated Mermaid diagram (`python scripts/print_graph.py`).

| Node | Purpose | Reads | Writes | Calls LLM? |
| :--- | :--- | :--- | :--- | :--- |
| `intake` | Normalize role, load/save Store prefs | `role`, `location`, `details`, `user_id` | `role`, `original_role`, `details`, `assumptions`, `trace` | No |
| `clarify` | Detect vague role/location | `role`, `location` | `questions`, `trace` | No |
| `clarification` | `interrupt()` for 1–3 answers | `questions`, `clarification_attempts` | `answers`, `clarification_attempts`, `assumptions` | No |
| `planning` | Build `search_queries` & `target_postings` | `role`, `location`, `answers` | `search_queries`, `search_location`, `trace` | No |
| `approve_plan_pause` | Optional `--approve-plan` `interrupt()` | `search_queries`, `search_location`, `days` | `days`, `search_location`, `plan_rejected`, `assumptions` | No |
| `fetch` | Call `adzuna_search` via `bind_tools` | `search_queries`, `search_location`, `country` | `postings`, `raw_posting_count`, `deduplicated_posting_count` | Yes (tool planning) |
| `broaden` | Broaden query (max 2 retries) | `broaden_attempts`, `role`, `search_queries` | `search_queries`, `broaden_attempts`, `fetch_warnings` | No |
| `analyse` | Compute stats & deterministic skills (`<=200`) | `postings`, `country`, `details`, `role` | `computed_stats`, `fetch_warnings`, `trace` | Only if `<5` skills |
| `analyse_batch` | `Send` worker for `>200` postings | `batch_postings` | `batch_skill_counts` | No |
| `merge_batches` | Merge `batch_skill_counts` & stats | `postings`, `batch_skill_counts` | `computed_stats`, `trace` | No |
| `brief` | Generate `MarketBrief` or deterministic fallback | `computed_stats`, `fetch_warnings`, `questions`, `answers` | `brief`, `brief_source`, `trace` | Yes (skipped if 0 postings) |

## c. State Schema
Defined in `src/talent_scout/state.py` (`TalentScoutState`):
- `role`, `location`, `original_role`, `details`, `country`, `user_id`, `approve_plan`, `plan_rejected`
- `questions`, `answers`, `clarification_attempts`, `assumptions`
- `search_queries`, `search_location`, `date_range`, `target_postings`
- `postings` (deduped via `merge_postings` by `id`/`url` + content hash), `raw_posting_count`, `deduplicated_posting_count`, `broaden_attempts`, `fetch_warnings`
- `batch_skill_counts` (`Annotated[List[Dict[str, int]], operator.add]`), `computed_stats`, `brief`, `brief_source`, `trace`

## d. Routing Decisions
- `clarify_or_skip` (`src/talent_scout/graph.py`): routes to `clarification` if `questions` is non-empty, else `planning`.
- `plan_or_fetch` (`src/talent_scout/graph.py`): routes to `approve_plan_pause` if `approve_plan` is `True`, else `fetch`.
- `plan_approved_or_stop` (`src/talent_scout/graph.py`): routes to `END` if `plan_rejected` is `True`, else `fetch`.
- `enough_postings_or_broaden` (`src/talent_scout/graph.py`): routes to `broaden` if `len(postings) < MIN_POSTINGS` and `broaden_attempts < MAX_BROADEN_ATTEMPTS` (2); otherwise routes to `Send("analyse_batch", ...)` when `len(postings) > 200`, or `analyse` when `<= 200`.

## e. Human-in-the-Loop
`ask_clarification` (`src/talent_scout/graph.py`) calls `interrupt({"questions": questions})`. The CLI/UI resumes with `Command(resume={"answers": ...})` on the same `thread_id` backed by `MemorySaver()`. Vague answers (`_vague`) trigger one re-ask, then proceed with a stated assumption. `--approve-plan` enables `approve_plan_node`, which handles approvals, rejections (`stop`, `stop here`, `cancel`, `reject`), edits (`days=N`, `location=...`), and clarification on ambiguous replies.

## f. Tool Calling
`adzuna_search` (`src/talent_scout/tools/adzuna.py`) is decorated with `@tool` and bound via `bind_adzuna_tool` (`src/talent_scout/llm.py`). `fetch_postings` locks `country` and `location` in Python so the model cannot alter the requested market, and falls back to direct `adzuna_search.invoke(...)` if tool planning fails.

## g. Brief Data Flow
`postings` -> `merge_postings` (exact + near-duplicate dedupe) -> `compute_stats` (`analysis.py`) + `extract_skills_deterministic` (`skills_taxonomy.py`) -> `write_brief_placeholder` (`graph.py`) -> `MarketBrief` / `NarrativeSchema` (`llm.py`) -> prose-vs-stats validation -> JSON + `render_markdown` (`brief.py`).

## h. Failure Handling
| Failure | Where Handled | User-Facing Behavior |
| :--- | :--- | :--- |
| Adzuna 429 / 500 / timeout | `src/talent_scout/tools/adzuna.py` | Bounded exponential backoff, warning in `run_notes` |
| Adzuna 401 | `src/talent_scout/tools/adzuna.py` | Auth warning, skips LLM brief, uses `fallback_template` |
| Groq 429 | `src/talent_scout/llm.py` | Trailing-60s 6,500-TPM pacer + retry-after backoff (capped 20s) |
| Groq 400 / malformed JSON | `src/talent_scout/llm.py`, `graph.py` | No-retry on 400; `NarrativeSchema` fallback, then `fallback_template` |
| Zero postings | `src/talent_scout/graph.py` | `deterministic_empty_result` (skips LLM brief call) |
| Missing keys | `src/talent_scout/cli.py`, `app.py` | Friendly warning, never prints key values |

## i. Design Decisions & Trade-offs
- **StateGraph over plain loop**: explicit nodes, conditional edges, and checkpointed `interrupt()`/`Command(resume=...)`.
- **Python math over LLM math**: eliminates hallucinated medians, quartiles, and disclosure rates.
- **Deterministic skill taxonomy over LLM batching**: fits within Groq's 8,000 TPM free tier and guarantees reproducible counts.
- **`Send` fan-out for `>200` postings**: keeps `<=200` runs simple while parallelizing larger datasets.
- **Fixed FX rates**: deterministic and auditable (`1 INR = 0.01204819 USD`), though not live-market FX.

## j. Known Limitations
- Adzuna API descriptions may be truncated, undercounting skills.
- Broadening retries at most twice; niche locations may still return 0 postings.
- `MemorySaver` is in-process; cross-process preferences use `.talent_scout/prefs.json` via `store.py`.
- Free-tier Groq accounts have an 8,000 TPM limit.

## k. What I Would Build Next
- Persistent Postgres/SQLite checkpointer for multi-worker deployments.
- Live FX rate lookup with cached daily rates.
- Browser end-to-end Playwright tests for `app.py`.
