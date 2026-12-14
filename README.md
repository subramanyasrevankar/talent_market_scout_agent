# Talent Market Scout Agent

This project implements Joveo's Talent Market Scout Agent in Python.  It uses a typed
LangGraph `StateGraph`, a human-in-the-loop interrupt, Groq tool calling, deterministic
market calculations, Pydantic-validated output, and the Adzuna jobs API.

## Table of Contents
- [Architecture](#architecture)
- [Setup](#setup)
- [Running](#running)
- [Design Notes](#interview-design-notes)
- [Architecture Docs](docs/ARCHITECTURE.md)

## Architecture

```mermaid
flowchart TD
    START([__start__]) --> intake[intake]
    intake --> clarify[clarify]
    clarify -->|ambiguous| clarification[clarification pause]
    clarify -->|clear| planning[planning]
    clarification --> planning
    planning -->|--approve-plan| approve_plan_pause[approve_plan_pause]
    planning -->|default| fetch[fetch]
    approve_plan_pause -->|stop| END([__end__])
    approve_plan_pause -->|approve / edit| fetch
    fetch -->|under threshold & retries < 2| broaden[broaden]
    broaden --> fetch
    fetch -->|<= 200 postings| analyse[analyse]
    fetch -->|> 200 postings Send| analyse_batch[analyse_batch]
    analyse_batch --> merge_batches[merge_batches]
    analyse --> brief[brief]
    merge_batches --> brief
    brief --> END
```

The first conditional edge skips clarification for clear requests and routes ambiguous
ones to a separate pause node.  The second continues after enough postings or after at
most two broadening retries. All postings are deduplicated by Adzuna id or a
title/company/location fallback.

## Setup

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m pip install -e .
```

Fill `.env` only locally:

- `GROQ_API_KEY`
- `MODEL_NAME` (defaults to `openai/gpt-oss-20b`)
- `SKILLS_MODEL_NAME` (defaults to `openai/gpt-oss-20b`; used for batched skill extraction)
- `FALLBACK_MODEL_NAME` (optional; set a distinct model to try once after primary brief-model 429 retries)
- `ADZUNA_APP_ID`
- `ADZUNA_APP_KEY`

The 20B model is the default primary because it produced validated structured sample
briefs while using a smaller model than the earlier 120B setting. This reduces the
chance that a single run exhausts Groq free-tier request or token limits. The skills
model defaults to the same `openai/gpt-oss-20b` model because live probes confirmed
both structured skill extraction and Adzuna tool calling. Sharing the model avoids a
second rate-limit bucket and keeps extraction behavior consistent. The fallback is
deliberately unset by default so the agent does not spend another request retrying the
same primary model.

## Run

```powershell
python -m talent_scout "Data Analyst" "Bangalore" --country in
python -m talent_scout "Engineer" "Texas" --country us
python -m talent_scout "Data Scientist" "London" --country gb --verbose
python -m talent_scout "Blacksmith" "Paris" --country fr
python -m talent_scout "Data Analyst" "Bangalore" --country in --details "remote USD"
python -m talent_scout "Nurse" "Chicago" --country us --verbose
python scripts/generate_samples.py
python -m pytest -q
```

The CLI accepts `in`, `us`, `gb`, and `fr`; it normalizes surrounding whitespace and
requires both a non-empty role and location. `--verbose` prints the graph trace. Every
completed run prints a per-node table of model calls and approximate token counts.
Missing credentials and provider/network failures are reported in plain language, while
any available fallback brief retains the underlying warning in its run notes. Likely
role typos are corrected only when they closely match a small built-in title list; that
correction is recorded in run notes and the original spelling is tried first.

Skill extraction is deterministic by default using a 300+ skill regex taxonomy (`skills_taxonomy.py`), counting each skill once per posting and merging aliases/case variants; an optional small LLM call runs only if fewer than 5 distinct skills match. The brief writer receives computed stats and up to 10 skill names, never posting text. A trailing-60s token pacer (`TOKEN_BUDGET_TPM = 6500`) sleeps before calls that would exceed the free-tier TPM budget, while Groq `Retry-After` or reset headers are honored as a safety net (capped at 20 seconds). Each CLI run and sample generation uses a unique `thread_id` so `MemorySaver` state never leaks across runs. Optional tool planning switches
directly to Adzuna after a 429; skill extraction and primary brief generation each retry
once before degrading. ChatGroq's own hidden retries are disabled so these bounds apply
to actual network calls. If a skill batch remains rate-limited, later extraction batches
are skipped to avoid spending more of the run's token budget. After the primary brief model's retry fails, a distinct
`FALLBACK_MODEL_NAME` gets one structured-output attempt if configured; otherwise the
deterministic template is used. Each CLI run prints an approximate per-node token table.

## Interview design notes

- **Why StateGraph:** a graph makes the pause and retry choices explicit and checkpointable.
- **Why interrupt/Command:** `interrupt()` suspends inside the clarification node, and
  `Command(resume=...)` resumes the same graph state and thread_id.
- **Why MemorySaver:** it gives development and tests a process-local thread checkpoint;
  production can swap in a persistent checkpointer.
- **Why tool binding:** `bind_tools([adzuna_search])` lets the model produce Adzuna tool
  arguments, while Python executes the bounded API call and dedupe.
- **Why Pydantic:** `with_structured_output(MarketBrief)` validates the brief boundary.
  Free text is never parsed from a JSON code fence.
- **Why deterministic analysis:** salary, percentile, count, disclosure, and skill merge
  code is auditable and cannot hallucinate a number.

Demand confidence is High at 30+ postings, Medium at 10-29, and Low below 10. Salary
confidence uses valid salary disclosures instead: High at 30+, Medium at 10-29, and Low
below 10, because a large posting set with few disclosed salaries is still weak pay
evidence. Every insight carries its confidence level, explanation, and supporting-posting
count. The thresholds are constants in `src/talent_scout/analysis.py`.

The validated `MarketBrief` is the shared source for the dashboard, downloaded JSON, and
Markdown report. Its `skills_analysis` rows contain the calculated skill name, posting
count, and percentage; report layers display those values without recalculating them.
Salary insights use only finite, non-predicted values that pass plausibility checks.
Missing posting currencies default to the market's local currency, and normalized salary
statistics are reported annually in the selected display currency.

Recency is computed from Adzuna's posting creation dates: the brief reports dated-posting
coverage, the number created in the last 30 days, and the newest posting's age. Invalid,
missing, and future dates are excluded from these recency figures.

The more-than-200 path is tested with 250 mocked postings and nine mocked skill-extraction
batches in pytest using the 30-posting maximum. It was not run live; doing so would spend
nine Groq extraction requests on a single analysis.

Salary values are annualized and converted using fixed reference rates stored as USD per
one unit of currency (not a live FX quote):

| Currency | Fixed rate |
|---|---:|
| USD | 1.00000000 USD per USD |
| INR | 0.01204819 USD per INR (the code uses 1/83) |
| GBP | 1.27000000 USD per GBP |
| EUR | 1.09000000 USD per EUR |
| CAD | 0.74000000 USD per CAD |
| AUD | 0.66000000 USD per AUD |

Each brief's run notes repeat the full fixed-rate list and state that salary amounts were
converted with fixed reference rates.

## Limitations

- Salary currency conversion uses fixed, clearly bounded reference rates and is suitable
  for an assessment, not payroll-grade FX.
- Adzuna may not expose every salary field or hourly-period metadata consistently.
- MemorySaver is in-process, so it is not durable across process restarts.
- Groq output quality and availability depend on provider quotas and model behavior;
  deterministic fallback is still possible when both configured brief models fail.
- The sample script waits 60 seconds between live runs and keeps output only when it has
  real Adzuna postings and a validated primary-model structured brief. A non-qualifying
  run removes only that sample's three generated output files and returns a failure code.

## Assessment Evidence

- **Architecture Diagram & Docs:** [docs/graph.mmd](docs/graph.mmd) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Technical Write-up:** [docs/WRITEUP.md](docs/WRITEUP.md)
- **Human-in-the-Loop Demo:** [docs/HITL_DEMO.md](docs/HITL_DEMO.md)
- **Sample Outputs:**
  - Clear query (`Data Analyst`, `Bangalore`): [brief.json](samples/run1_data_analyst_bangalore/brief.json), [brief.md](samples/run1_data_analyst_bangalore/brief.md)
  - Ambiguous query (`Engineer`, `Texas`): [brief.json](samples/run2_engineer_texas/brief.json), [brief.md](samples/run2_engineer_texas/brief.md), [questions.md](samples/run2_engineer_texas/questions.md)
- **Streamlit UI:** Run `streamlit run app.py` (see `app.py` for interactive input, HITL pause/resume, and brief/evidence/postings/run-notes tabs).
- **Test Suite:** `python -m pytest -q` (108 tests covering graph routing, HITL interrupts, salary/skill analysis, Store, `Send` fan-out, and thin-salary qualification).
