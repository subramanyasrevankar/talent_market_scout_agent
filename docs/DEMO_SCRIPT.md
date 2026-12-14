# Demo Script (2-3 minutes)

## 0:00-0:30 - Product and graph

Open the README Mermaid graph.  Explain the two conditional routing decisions and show
`TalentScoutState` field comments.

## 0:30-1:00 - Interrupt and resume

Run `python -m talent_scout "Engineer" "Texas" --country us`.  Show the 1-3 questions,
answer specifically, and explain that `Command(resume=...)` resumes the same
`thread_id` through MemorySaver.

## 1:00-1:30 - Tool and analysis

Show the `@tool` in `tools/adzuna.py`, tool binding, and Python code in `analysis.py`.
Emphasize that the LLM does not calculate totals or median salary.

## 1:30-2:10 - Output and edge cases

Show one sample JSON and Markdown brief. Explain the Pydantic schema, the shared
`skills_analysis` counts and percentages, confidence reasons and supporting sample sizes,
the deterministic fallback brief, and run notes.

## 2:10-2:30 - Tests and closing

Run `python -m pytest -q` or show the pause-resume test.  Close with limitations and the
most important failure mode you observed during preparation, while keeping the write-up
honest.
