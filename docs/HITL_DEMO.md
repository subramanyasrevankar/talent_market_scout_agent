# Human-in-the-Loop (HITL) Demonstration

This document shows the two LangGraph `interrupt()` / `Command(resume=...)` workflows implemented in `src/talent_scout/graph.py`.

## A. Plan Approval (`--approve-plan`)

Run with `--approve-plan` to pause after `planning` and before `fetch`:

```powershell
python -m talent_scout "Data Analyst" "Bangalore" --country in --approve-plan --verbose
```

1. **Displayed plan** (`approve_plan_node` in `src/talent_scout/graph.py`):
   - Role, location, date range, target posting count, and search queries.
2. **Approve:**
   - Reply `approve` (or `yes`, `proceed`, `continue`, `start searching`).
   - Graph resumes on the same `thread_id` via `Command(resume=...)` and proceeds to `fetch`.
3. **Edit:**
   - Reply with a change request (e.g., `change the location to Hyderabad` or `date range 30 days`).
   - `approve_plan_node` updates the plan and interrupts again for confirmation.
4. **Reject / Stop:**
   - Reply `stop` (or `stop here`, `cancel`, `reject`, `don't proceed`, `do not continue`).
   - `plan_rejected` is set to `True` and `plan_approved_or_stop` routes directly to `END` without calling the Adzuna API.

## B. Clarification & Vague-Answer Recovery

Run an ambiguous query:

```powershell
python -m talent_scout "Engineer" "Texas" --country us --verbose
```

1. **First pause (`ask_clarification` in `src/talent_scout/graph.py`):**
   - `clarify_request` generates 1–3 targeted questions (e.g., specific type of engineer, city/area in Texas).
   - `interrupt({"questions": questions})` pauses the graph.
2. **Vague answer detection (`_vague`):**
   - If the user replies `"anything"` or `"no no"`, `_vague()` detects it and increments `clarification_attempts`.
   - The graph re-asks **at most once** (`second_result = interrupt(...)`).
3. **Recovery:**
   - If the second reply is specific (e.g., `"Software engineer"`, `"Austin"`), the graph resumes `planning` with those answers on the same `thread_id`.
   - If the second reply is still vague, the graph records an assumption in `assumptions` (visible in `RunNotes`) and proceeds to `planning` instead of looping indefinitely.
