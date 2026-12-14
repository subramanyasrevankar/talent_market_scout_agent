# Talent Market Scout Agent — Technical Design Document

## 1. Project Overview

The **Talent Market Scout Agent** helps recruiters and Customer Success Managers (CSMs) turn a hiring request (for example, `"Engineer"` in `"Texas"` or `"Data Analyst"` in `"Bangalore"`) into an evidence-backed talent market brief. Instead of manually searching job boards and estimating pay or skill demand, the agent:

1. Clarifies ambiguous hiring requests through a human-in-the-loop pause.
2. Fetches live job postings using the Adzuna Jobs API.
3. Computes market demand, recency, normalized compensation, and per-posting skill frequencies deterministically in Python.
4. Generates a Pydantic-validated `MarketBrief` exported consistently as JSON, readable Markdown, and interactive Streamlit UI tabs.

---

## 2. Architecture

### Why LangGraph?
A multi-step recruiting scout cannot rely on a single prompt or an uncheckpointed script because it needs:
- **Stateful pausing and resuming** when a user request is ambiguous or when search-plan approval is requested.
- **Explicit conditional branching** (skip clarification vs. pause; broaden search vs. proceed; single-batch vs. parallel `Send` analysis).
- **Bounded retry loops** (at most two search-broadening retries so sparse queries do not loop forever).

LangGraph's `StateGraph` makes every node, state transition, pause point, and retry bound explicit and auditable.

### Graph Workflow Diagram

The compiled graph in `src/talent_scout/graph.py` (`build_graph()`) matches `docs/graph.mmd`:

```mermaid
flowchart TD
    START([__start__]) --> intake[intake]
    intake --> clarify[clarify]
    clarify -->|ambiguous| clarification[clarification]
    clarify -->|clear| planning[planning]
    clarification --> planning
    planning -->|--approve-plan| approve_plan_pause[approve_plan_pause]
    planning -->|default| fetch[fetch]
    approve_plan_pause -->|stop| END([__end__])
    approve_plan_pause -->|approve / edit| fetch
    fetch -->|under threshold & retries < 2| broaden[broaden]
    broaden --> fetch
    fetch -->|<= 200 postings| analyse[analyse]
    fetch -->|> 200 postings via Send| analyse_batch[analyse_batch]
    analyse_batch --> merge_batches[merge_batches]
    analyse --> brief[brief]
    merge_batches --> brief
    brief --> END
```

### Node-by-Node Responsibilities

| Node | Function (`src/talent_scout/graph.py`) | Responsibility |
|---|---|---|
| `intake` | `intake_request` | Normalizes whitespace, corrects close typos against `COMMON_ROLE_TITLES` (`normalize_role_title`), and loads/saves user preferences via `store.py` when `user_id` is supplied. |
| `clarify` | `clarify_request` | Checks whether `role` is in `AMBIGUOUS_ROLE_TERMS` (`{"engineer", "manager", "specialist", "developer"}`) or `location` is a broad state (`{"texas", "california"}`). Generates 1–3 targeted questions if ambiguous, or `[]` if clear. |
| `clarification` | `ask_clarification` | Calls `interrupt({"questions": questions})` to pause execution until the caller resumes via `Command(resume=...)`. Re-asks at most once if an answer is vague (`_vague`). |
| `planning` | `plan_search` | Resolves clarified role/location answers and prepares `search_queries`, `search_location`, `date_range`, and `target_postings` (`50`). |
| `approve_plan_pause` | `approve_plan_node` | Optional HITL gate enabled by `--approve-plan`. Pauses with `interrupt(plan_payload)` so the user can approve, edit, or stop the search before hitting the API. |
| `fetch` | `fetch_postings` | Uses ChatGroq bound with `bind_adzuna_tool` (`adzuna_search`) to plan tool arguments while locking `country` and `location` in Python; falls back to direct `adzuna_search.invoke(...)` if tool planning fails or hits 429. |
| `broaden` | `broaden_search` | Expands `search_queries` (base role, first keyword, or broader category) and increments `broaden_attempts` up to `MAX_BROADEN_ATTEMPTS = 2`. |
| `analyse` | `analyse_placeholder` | Runs `compute_stats()` (`analysis.py`) and deterministic skill extraction (`skills_taxonomy.py`) for `<= 200` postings. Calls `extract_skills` (LLM) only if fewer than 5 deterministic skills match. |
| `analyse_batch` | `analyse_batch` | Worker node invoked in parallel via LangGraph `Send` when `len(postings) > 200` (`BATCH_SIZE = 100`). |
| `merge_batches` | `merge_batches` | Combines `batch_skill_counts` and runs `compute_stats()` across the full posting list. |
| `brief` | `write_brief_placeholder` | Returns `deterministic_empty_result` when 0 postings exist; otherwise calls ChatGroq with structured output (`MarketBrief` / `NarrativeSchema`), validates prose numbers against `computed_stats`, and falls back to `fallback_brief()` on failure. |

### `TalentScoutState`, Reducers, `MemorySaver`, and Conditional Routing

- **Typed State (`src/talent_scout/state.py`):** `TalentScoutState` is a `TypedDict` holding every request field, clarification Q&A, search plan, fetched postings, computed statistics, trace logs, and the final brief. Storing all state on the graph (rather than inside local function variables) allows LangGraph to snapshot and resume seamlessly.
- **Reducers:**
  - `postings: Annotated[List[Dict[str, Any]], merge_postings]` deduplicates postings across initial fetches and broadening retries by Adzuna `id`/URL and a SHA-256 content hash (`title | company | location | salary_min | salary_max | first 300 description chars`).
  - `raw_posting_count: Annotated[int, operator.add]` and `batch_skill_counts: Annotated[List[Dict[str, int]], operator.add]` safely accumulate counts across retries and parallel `Send` batches.
- **Checkpointer (`MemorySaver`):** `build_graph()` compiles the graph with `MemorySaver()`, enabling `interrupt()` pauses to resume on the exact same `thread_id`. Each CLI (`cli.py`) and sample run (`scripts/generate_samples.py`) assigns a unique `thread_id` so separate runs never leak state.
- **Four Conditional Edges (`src/talent_scout/graph.py`):**
  1. `clarify_or_skip`: routes to `clarification` if `questions` is non-empty, else `planning`.
  2. `plan_or_fetch`: routes to `approve_plan_pause` if `approve_plan` is `True`, else `fetch`.
  3. `plan_approved_or_stop`: routes to `END` if `plan_rejected` is `True`, else `fetch`.
  4. `enough_postings_or_broaden`: routes to `broaden` if `len(postings) < MIN_POSTINGS` (`10`) and `broaden_attempts < MAX_BROADEN_ATTEMPTS` (`2`); otherwise routes to `Send("analyse_batch", ...)` if `len(postings) > 200`, or `analyse` if `<= 200`.

### Adzuna API Integration (`src/talent_scout/tools/adzuna.py`)
`adzuna_search` is decorated as a LangChain `@tool` and bound to ChatGroq via `bind_adzuna_tool()` (`src/talent_scout/llm.py`). It queries `https://api.adzuna.com/v1/api/jobs/{country}/search/{page}` for supported markets (`in`, `us`, `gb`, `fr`), clamping `results_per_page` to `1..50`. Python locks the requested `country` and `location` inside `fetch_postings` so the LLM cannot drift into the wrong country.

### Separation: LLM Tasks vs. Deterministic Python Analysis
- **What the LLM does:** Plans `adzuna_search` tool calls, proposes role-specific skill terms only when deterministic taxonomy matches `< 5` skills, and writes narrative summary/outlook phrasing (`NarrativeSchema` / `MarketBrief`).
- **What Python does (`analysis.py`, `skills_taxonomy.py`, `brief.py`):**
  - Deduplicates postings (`merge_postings`).
  - Excludes predicted salaries (`salary_is_predicted` as `"1"`, `1`, `True`), `min <= 0`, `min > max`, and annualized salaries outside `1,000–1,000,000 USD` (`ABSURD_ANNUAL_MIN_USD` / `ABSURD_ANNUAL_MAX_USD`).
  - Converts currencies using fixed reference rates (`USD_PER_CURRENCY`, e.g., `1 INR = 1/83 USD`) and computes medians and 25th–75th percentiles (`middle_50_low`, `middle_50_high`).
  - Counts skills once per posting using a 300+ skill regex taxonomy with canonical alias merging (`postgres` → `PostgreSQL`).
  - Computes rule-based confidence levels (`High` >= 30, `Medium` >= 10, `Low` < 10) separately for total postings and valid salary disclosures.
  - Labels thin salary recommendations (`1–9` disclosures) with `directional (N postings): ...`.
  - Validates LLM narrative prose against `computed_stats` and replaces mismatched sentences deterministically.

### Practical Execution Example
For `"Data Analyst"` in `"Bangalore"` (`--country in`):
`intake` normalizes inputs → `clarify` sees both role and city are specific (`questions=[]`) → `clarify_or_skip` routes directly to `planning` → `fetch` retrieves 50 postings via `adzuna_search` → `enough_postings_or_broaden` sees `50 >= 10` and `<= 200`, routing to `analyse` → `compute_stats` calculates median `9.0 lakh INR`, 21/49 disclosures (`43%`), and top skills (`SQL`, `Python`) → `brief` returns a validated `MarketBrief`.

---

## 3. Human-in-the-Loop (HITL)

### How Clarification Works
1. **Detection (`clarify_request`):** Checks if `role` is generic (`engineer`, `manager`, `specialist`, `developer`) or `location` is a broad state (`texas`, `california`). Generates 1–3 targeted questions.
2. **Pause (`ask_clarification`):** Calls `interrupt({"questions": questions})`. LangGraph suspends execution at `clarification` and checkpoints state in `MemorySaver` under the active `thread_id`.
3. **Resume:** The CLI (`cli.py`) or Streamlit UI (`app.py`) collects user answers and invokes the graph with `Command(resume={"answers": {"q1": ..., "q2": ...}})` using the exact same `thread_id` in `config={"configurable": {"thread_id": thread_id}}`.
4. **Vague-Answer Handling:** `_vague()` checks replies against non-specific phrases (e.g., `"anything"`, `"whatever"`, `"no no"`, `"n/a"`, `"not sure"`). If an answer is vague on the first attempt (`attempts == 0`), `ask_clarification` calls a second `interrupt(...)` asking the user to be specific **at most once**. If the reply remains vague, it records an explicit note in `assumptions` and proceeds to `planning`.

### How Plan Approval Works (`--approve-plan`)
When `approve_plan=True`, `plan_or_fetch` routes from `planning` to `approve_plan_pause` (`approve_plan_node`):
- Calls `interrupt(plan_payload)` displaying queries, location, date range, and target count.
- `_classify_plan_reply()` parses natural-language replies:
  - **Approve** (`approve`, `yes`, `proceed`, `continue`, `start searching`): proceeds to `fetch`.
  - **Reject** (`stop`, `stop here`, `cancel`, `reject`, `don't proceed`, `do not continue`): sets `plan_rejected=True`, and `plan_approved_or_stop` routes to `END` without calling the Adzuna API.
  - **Edit** (e.g., changing location or days): updates the plan and re-prompts for confirmation.
  - **Ambiguous reply**: calls `interrupt()` to ask for explicit clarification instead of auto-approving.

### Step-by-Step Walkthrough Example
1. User runs: `python -m talent_scout "Engineer" "Texas" --country us --verbose`
2. `intake` passes `"Engineer"` and `"Texas"` to `clarify`.
3. `clarify` emits two questions:
   - `q1`: *"Which specific type of engineer role do you mean?"*
   - `q2`: *"Which city or area in Texas should I focus on, or should I search the whole region?"*
4. Graph pauses at `clarification` (`interrupt()`).
5. If user enters `"no no"` for `q1`, `_vague()` detects it and re-asks once.
6. User enters `q1 = "Software engineer"`, `q2 = "Austin"`.
7. CLI sends `Command(resume={"answers": {"q1": "Software engineer", "q2": "Austin"}})` with the same `thread_id`.
8. `planning` updates `role="Software engineer"` and `location="Austin"`, then `fetch` → `analyse` → `brief` complete the run.

---

## 4. Failure Modes and Edge Cases

| Failure / Edge Case | What Can Go Wrong | How System Detects It | How System Handles It | What the User Sees | Code Evidence |
|---|---|---|---|---|---|
| **1. No job postings found** | Niche title or location/country mismatch returns 0 results. | `len(postings) == 0` after `MAX_BROADEN_ATTEMPTS` (2). | Skips LLM brief call completely; builds `deterministic_empty_result` brief with `0` counts and `null` salary stats. | Clear message stating 0 postings were found after 2 retries, plus a note to check spelling and `--country`. | `graph.py`: `write_brief_placeholder` |
| **2. Insufficient postings (< 10)** | Initial search yields too few postings for reliable stats. | `len(postings) < MIN_POSTINGS` (`10`) in `enough_postings_or_broaden`. | Routes to `broaden_search` up to 2 times; then proceeds with available postings and records exhaustion warning. | Brief with `Low` demand confidence and a run note stating broadening hit the 2-retry limit. | `graph.py`: `enough_postings_or_broaden`, `broaden_search` |
| **3. Adzuna API errors (429, 5xx, timeout, 401)** | Rate limits, upstream outages, timeouts, or bad credentials fail fetches. | HTTP status codes / `httpx.TimeoutException` in `adzuna_search`. | 429/5xx/timeouts retry up to 4 attempts with exponential backoff (capped at 8s) and return warnings; 401 raises `AdzunaAuthenticationError`, skips LLM brief, and uses `fallback_template`. | Actionable stderr warning (auth or network) without leaking keys, plus warning in Run Notes. | `adzuna.py`: `adzuna_search`; `cli.py`: `_report_degraded_run` |
| **4. Invalid / incomplete user input** | Blank role/location or bad country code. | CLI validation in `cli.py` (`parse_args` / `main`) and country check in `adzuna_search`. | Rejects empty role/location or unsupported countries (`choices=["in", "us", "gb", "fr"]`); normalizes whitespace and close role typos. | Clean validation error or recorded typo-correction note in `RunNotes`. | `cli.py`: `parse_args`; `graph.py`: `normalize_role_title` |
| **5. Vague clarification answers** | User replies `"anything"`, `"not sure"`, or `"no no"`. | `_vague()` in `graph.py`. | Re-asks **at most once** via a second `interrupt()`; if still vague, appends assumption to `assumptions` and continues. | One polite re-ask prompt; if still vague, stated assumption in `Run Notes`. | `graph.py`: `_vague`, `ask_clarification` |
| **6. Duplicate job postings** | Adzuna pagination or broadening returns identical/reposted jobs with different IDs. | Duplicate `id`/`redirect_url` or matching content hash in `merge_postings`. | State reducer deduplicates before storing in `postings`. | Accurate `deduplicated_posting_count` alongside `raw_posting_count`. | `state.py`: `merge_postings` |
| **7. Missing, predicted, or invalid salaries** | Adzuna omits pay, returns `salary_is_predicted="1"`, or sets `min=0` / `min > max`. | `analysis.py` parses `"1"`/`1`/`True` predicted flags and checks `min > 0`, `min <= max`, and USD bounds. | Excludes predicted/invalid rows; sets salary confidence `Low` when `< 10` valid disclosures and labels recommendation band `directional (N postings): ...`. | Honest disclosure rate (e.g., `4 of 50 (8%)`), `Low` salary confidence, and `directional` band qualifier. | `analysis.py`: `normalize_salary`, `compute_stats`; `brief.py`: `fallback_brief` |
| **8. Large datasets (> 200 postings)** | Sending > 200 full postings to an LLM overflows context windows and token limits. | `len(postings) > 200` in `enough_postings_or_broaden`. | Splits postings into chunks of `BATCH_SIZE = 100` using LangGraph `Send("analyse_batch", ...)` and merges via `merge_batches`. | Single merged skill table and brief without context-window overflow. *(Tested with 250 mocked postings in pytest.)* | `graph.py`: `enough_postings_or_broaden`, `analyse_batch`, `merge_batches` |
| **9. LLM failures / rate limits / invalid structured output** | Groq 429 TPM exhaustion, 400 `BadRequestError`, or invalid schema output. | Token pacer (`TOKEN_BUDGET_TPM = 6500`), `max_retries=0`, and exception handling in `llm.py` / `graph.py`. | Retries 429 once (honor `Retry-After` capped at 20s), never loops on 400, tries optional `FALLBACK_MODEL_NAME`, and falls back to `fallback_brief()`. | Complete deterministic brief with warning recorded in Run Notes. | `llm.py`: `_call_with_429_backoff`; `brief.py`: `fallback_brief` |
| **10. Unsupported stats / prose hallucination** | LLM narrative claims `"50 recent postings"` when only 36/50 are from the last 30 days. | Post-generation prose validation in `graph.py` / `brief.py`. | Compares narrative numbers and keywords against `computed_stats`; replaces mismatched prose with deterministic stat-backed sentences and overwrites numerical fields. | Guaranteed consistency across summary, insights, JSON, Markdown, and UI. | `graph.py`: `write_brief_placeholder`; `brief.py`: `apply_computed_evidence` |

---

## 5. What's Next

### Already Implemented (Beyond Minimum Bar)
- **Plan Approval Gate (`approve_plan_pause`):** Optional second HITL pause (`--approve-plan` / Streamlit toggle) supporting approve, edit, and stop.
- **Parallel Batch Fan-Out (`Send`):** `analyse_batch` and `merge_batches` for datasets exceeding 200 postings.
- **Cross-Run User Preferences (`Store`):** `src/talent_scout/store.py` persists currency and work-mode preferences per `user_id` across runs.
- **Interactive Web UI (`app.py`):** Streamlit app with live progress panel, pause/resume forms, and Brief/Evidence/Postings/Run Notes tabs.

### Proposed Future Improvements
1. **Persistent Checkpointer:** Replace in-process `MemorySaver` with a SQLite or PostgreSQL LangGraph checkpointer so paused threads survive server restarts and multi-worker deployments.
2. **Additional Job Data Providers:** Add secondary sources (e.g., Greenhouse/Lever public boards or SerpAPI/Indeed integrations) to reduce Adzuna description truncation and broaden coverage in niche regions.
3. **Live FX & Deeper Compensation Metadata:** Integrate cached daily FX rates instead of static reference multipliers (`USD_PER_CURRENCY`) and parse hourly/monthly pay tags more granularly when provider metadata is missing.
4. **Automated Brief Quality Evaluation:** Add an offline evaluation harness (golden datasets + automated fact-consistency scoring) in CI to benchmark prompt changes across roles and countries.
5. **Observability & Browser E2E Tests:** Add structured OpenTelemetry/LangSmith tracing for production monitoring and automated Playwright UI tests for `app.py`.

---

## 6. Conclusion

The Talent Market Scout Agent demonstrates practical, production-minded AI engineering: LangGraph manages explicit state, human-in-the-loop `interrupt()`/`Command(resume=...)` pauses, and bounded retries, while deterministic Python analysis and Pydantic schemas guarantee that every reported statistic is reproducible, transparent, and resilient to noisy job-board data and API limits.
