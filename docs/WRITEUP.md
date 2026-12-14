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

- **[PLACEHOLDER: my observed failure, evidence, cause.]**
- **[PLACEHOLDER: my observed failure, evidence, cause.]**
- **[PLACEHOLDER: my observed failure, evidence, cause.]**

## What's next

- Add a persistent LangGraph checkpointer.
- Add a persistent LangGraph Store for repeated currency/work-location preferences.
- Add a small approval/edit step after search planning.
- Add parallel batch skill extraction with LangGraph `Send`.
- Use provider exchange rates where a production FX source is allowed.
