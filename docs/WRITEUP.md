# Talent Market Scout Agent - Technical Write-up

## Architecture

The implementation uses `StateGraph` with a typed `TalentScoutState`.  Intake fields are
written by the CLI, clarification fields by the interrupt node, search fields by planning,
postings by the fetch and dedupe reducer, statistics by analysis, and the Pydantic brief
by brief generation.  The state comments in `src/talent_scout/state.py` identify each
writer and reader.

The graph has a request-assessment node, a separate clarification pause node, search
planning, fetch, optional broaden, Python analysis, and brief generation. Two graph
conditional edges implement the required route choices: clear versus clarify, and enough
postings versus broaden.

Adzuna is an `@tool` and is bound to ChatGroq for tool planning. Python executes the
tool call and merges/deduplicates results. Analysis is intentionally below the LLM:
salary normalization and guards, median, middle-50 range, salary disclosure and
confidence, posting recency, demand counts, employer counts, and per-posting skill counts
(via a deterministic 300+ skill regex taxonomy) are code. Skill percentages are calculated
with their counts, then shared by the dashboard, JSON, and Markdown via one validated
`MarketBrief`. Every insight includes its evidence count and confidence explanation;
salary evidence counts only valid, non-predicted disclosures. A trailing-60s token pacer
in `llm.py` keeps Groq calls within the free-tier TPM budget, and each CLI/sample run uses
a unique `thread_id` to isolate `MemorySaver` state.

## Human-in-the-loop

Ambiguous role names such as “Engineer” and ambiguous broad locations such as “Texas”
produce 1-3 targeted questions.  The clarification node calls `interrupt(payload)`.
After the caller supplies `Command(resume={"answers": ...})`, execution resumes from the
same node on the same thread_id.  MemorySaver retains the previous state.

The code detects one vague answer and performs one additional clarification pause.  If
the second answer remains vague, it records an assumption and continues instead of
looping indefinitely.  Clear requests skip the pause.

## Failure modes

- **Zero-posting or location/country mismatch:** When a niche role or mismatched location/country (e.g., `"Quantum Firmware Engineer"` in `"Kumta"` with `--country in`) returns 0 postings after 2 broadened retries, the graph skips the LLM brief call entirely and returns a deterministic empty-result brief (`deterministic_empty_result`) with a run note to check spelling and `--country`, plus a placeholder outlook label.
- **Thin salary disclosure and predicted salaries:** Adzuna returns `salary_is_predicted` as string `"1"`/`"0"`, and many postings omit pay or report `min = 0`. `analysis.py` parses string/boolean predicted flags, excludes predicted salaries and `min <= 0` records, and labels salary confidence `Low` when fewer than 10 valid disclosures exist.
- **LLM rate limits (Groq 429) or schema errors (400):** `llm.py` enforces a trailing-60s token pacer (`TOKEN_BUDGET_TPM = 6500`), disables hidden retries (`max_retries=0`), caps retries, and falls back to a deterministic template brief (`write_brief_placeholder`) so the run completes without crashing.

## What's next

**Already implemented:** `approve_plan_pause` (plan approval/edit/stop gate), LangGraph `Send` fan-out (`analyse_batch` / `merge_batches` for > 200 postings), and `Store` (`src/talent_scout/store.py` for user preferences).

**Remaining improvements:**
- Swap `MemorySaver` for a persistent SQLite/Postgres LangGraph checkpointer so paused threads survive process restarts.
- Use live FX rates where a production exchange-rate feed is allowed, instead of fixed reference rates.
- Add end-to-end live-API integration tests for the `> 200 postings` `Send` fan-out path when higher API quotas are available.
