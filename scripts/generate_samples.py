"""Generate samples from live graph runs, retaining only validated structured briefs."""

from pathlib import Path
from datetime import datetime, timezone
import json
import logging
import sys
import time

from dotenv import load_dotenv
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from talent_scout.brief import render_markdown
from talent_scout.graph import build_graph
from talent_scout.schemas import MarketBrief
from talent_scout.tools.adzuna import log_credential_status


ROOT = Path(__file__).resolve().parents[1]


def initial(role: str, location: str, country: str) -> dict:
    """Create the initial typed-state values shared by CLI and samples."""
    return {
        "role": role,
        "location": location,
        "details": "",
        "country": country,
        "questions": [],
        "answers": {},
        "clarification_attempts": 0,
        "assumptions": [],
        "postings": [],
        "raw_posting_count": 0,
        "deduplicated_posting_count": 0,
        "broaden_attempts": 0,
        "fetch_warnings": [],
        "trace": [],
    }


def run_sample(folder: str, role: str, location: str, country: str, answers: dict | None) -> bool:
    """Invoke once; persist only a structured brief backed by live postings."""
    from talent_scout.llm import log_usage_summary, reset_usage_metrics

    reset_usage_metrics()
    app = build_graph()
    import uuid
    thread_id = f"{folder}-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke(initial(role, location, country), config)

    question_lines: list[str] = []
    if "__interrupt__" in result:
        for interrupt in result["__interrupt__"]:
            value = getattr(interrupt, "value", None)
            if isinstance(value, dict):
                for question in value.get("questions", []):
                    question_lines.append(question)
        if answers is None:
            answers = {"q1": "Please proceed with a stated assumption."}
        result = app.invoke(Command(resume={"answers": answers}), config)

    log_usage_summary()
    brief_data = result.get("brief")
    if not brief_data:
        raise RuntimeError("The graph did not produce a brief.")

    target = ROOT / "samples" / folder
    live_run = result.get("raw_posting_count", 0) > 0
    structured_run = result.get("brief_source") == "llm_structured"
    if not live_run or not structured_run:
        for filename in ("brief.json", "brief.md", "questions.md"):
            output = target / filename
            if output.exists():
                output.unlink()
        print(
            f"Not keeping {folder}: source={result.get('brief_source', 'unknown')}, "
            f"live_postings={result.get('raw_posting_count', 0)}, "
            f"analysed={result.get('computed_stats', {}).get('posting_count', 0)}."
        )
        for warning in result.get("fetch_warnings", []):
            print(f"Run note: {warning}")
        return False

    brief = MarketBrief.model_validate(brief_data)
    target.mkdir(parents=True, exist_ok=True)
    document = brief.model_dump()
    # Provenance describes the job data source; unrelated LLM warnings or a broadened
    # search do not turn successfully fetched live postings into fallback data.
    document["generated_with"] = "live APIs" if live_run else "fallback"
    document["run_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    (target / "brief.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    (target / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
    lines = ["# Clarifying Questions", ""]
    lines += [f"{index}. {question}" for index, question in enumerate(question_lines, start=1)]
    if question_lines:
        for index, (_key, answer) in enumerate((answers or {}).items(), start=1):
            lines.append(f"Answer {index}: {answer}")
    else:
        lines.append("No clarifying questions were needed.")
    (target / "questions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {folder}: source=llm_structured, live_postings={result.get('raw_posting_count', 0)}.")
    return True


def main() -> int:
    """Generate the two documented sample scenarios."""
    load_dotenv(override=True)
    log_credential_status()
    usage_logger = logging.getLogger("talent_scout.llm")
    usage_logger.setLevel(logging.INFO)
    if not usage_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        usage_logger.addHandler(handler)
        usage_logger.propagate = False
    results = [
        run_sample(
            "run1_data_analyst_bangalore",
            "Data Analyst",
            "Bangalore",
            "in",
            None,
        )
    ]
    time.sleep(60)
    results.append(
        run_sample(
            "run2_engineer_texas",
            "Engineer",
            "Texas",
            "us",
            {"q1": "Software engineer", "q2": "Austin, Texas"},
        )
    )
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
