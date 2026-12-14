"""Small command-line entry point for the Talent Market Scout."""

import argparse
import json
import logging
import os
import sys
import uuid
from typing import Dict

from dotenv import load_dotenv
from langgraph.types import Command

from .graph import build_graph
from .schemas import MarketBrief
from .brief import render_markdown
from .llm import log_usage_summary, reset_usage_metrics
from .tools.adzuna import log_credential_status


def parse_args() -> argparse.Namespace:
    """Parse a role, location, optional details, and country."""
    parser = argparse.ArgumentParser(description="Scout a talent market from live job postings")
    parser.add_argument("role", nargs="?", default="", help="Hiring role, for example 'Data Analyst'")
    parser.add_argument("location", nargs="?", default="", help="City, state, or region")
    parser.add_argument("--details", default="", help="Optional seniority, work mode, or currency")
    parser.add_argument("--country", choices=["in", "us", "gb", "fr"], default="in")
    parser.add_argument("--thread-id", default="cli-run")
    parser.add_argument("--verbose", action="store_true", help="Print the graph's node-by-node trace")
    parser.add_argument(
        "--user-id",
        default="",
        help="Optional user ID for cross-run preference memory.",
    )
    parser.add_argument(
        "--approve-plan",
        action="store_true",
        help="Pause after search planning to approve or edit the search plan.",
    )
    return parser.parse_args()


def _report_degraded_run(result: Dict, missing_credentials: list[str]) -> None:
    """Translate provider warnings into short, actionable messages without exposing secrets."""
    if missing_credentials:
        print(
            "Configuration warning: missing "
            + ", ".join(missing_credentials)
            + "; add them to .env. The agent will use fallback behavior where possible.",
            file=sys.stderr,
        )

    warnings = [str(warning) for warning in result.get("fetch_warnings", [])]
    if any("rejected credentials" in warning.lower() for warning in warnings):
        print(
            "Authentication warning: Adzuna rejected the configured credentials; check ADZUNA_APP_ID and ADZUNA_APP_KEY.",
            file=sys.stderr,
        )
    if any(
        "timed out" in warning.lower()
        or "request failed" in warning.lower()
        or "server error" in warning.lower()
        or "http 5" in warning.lower()
        or warning.lower().startswith("adzuna rate limit persisted")
        for warning in warnings
    ):
        print(
            "Network warning: job postings could not be fetched reliably; see the brief's run notes.",
            file=sys.stderr,
        )
    if any(
        "groq" in warning.lower()
        or "structured brief" in warning.lower()
        or "skill extraction" in warning.lower()
        or "llm tool planning" in warning.lower()
        for warning in warnings
    ):
        print(
            "AI warning: LLM analysis did not complete cleanly; the brief records any fallback or omitted analysis.",
            file=sys.stderr,
        )


def main() -> int:
    """Run an interview, resume any interrupt, and print counts, trace, and brief."""
    # Legacy Windows console encodings cannot represent every character from model prose.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    args = parse_args()
    role = args.role.strip()
    location = args.location.strip()
    if not role or not location:
        print(
            "Input error: provide both a non-empty role and location. "
            "Example: python -m talent_scout \"Data Analyst\" \"Bangalore\" --country in",
            file=sys.stderr,
        )
        return 2

    load_dotenv(override=False)
    log_credential_status()
    reset_usage_metrics()
    usage_logger = logging.getLogger("talent_scout.llm")
    usage_logger.setLevel(logging.INFO)
    if not usage_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        usage_logger.addHandler(handler)
        usage_logger.propagate = False
    missing_credentials = [
        name
        for name in ("GROQ_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY")
        if not os.getenv(name, "").strip()
    ]
    app = build_graph()
    config = {"configurable": {"thread_id": args.thread_id}}
    if args.verbose:
        print(f"[intake] role='{role}', location='{location}', country='{args.country}'")
    initial = {
        "role": role,
        "location": location,
        "details": args.details.strip(),
        "country": args.country,
        "user_id": args.user_id.strip(),
        "approve_plan": bool(args.approve_plan),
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

    result = app.invoke(initial, config)
    while "__interrupt__" in result:
        interrupts = result["__interrupt__"]
        questions = []
        message = ""
        if interrupts:
            value = getattr(interrupts[0], "value", None)
            if isinstance(value, dict) and value.get("type") == "plan_approval":
                print(f"[pause] awaiting plan approval on thread_id={args.thread_id}")
                print(
                    f"\nSearch plan: queries={value.get('search_queries')}, "
                    f"location={value.get('search_location')}, "
                    f"days={value.get('days')}, target_count={value.get('target_count')}"
                )
                try:
                    reply = input("Approve or edit (approve / days=N): ").strip() or "approve"
                except EOFError:
                    reply = "approve"
                print(f"[pause] resuming on the same thread_id={args.thread_id}")
                result = app.invoke(Command(resume=reply), config)
                continue
            if isinstance(value, dict):
                questions = value.get("questions", [])
                message = value.get("message", "")
        if args.verbose:
            print(f"[pause] awaiting clarification on thread_id={args.thread_id}")
        if message:
            print(f"\n{message}")
        elif questions:
            print("\nClarifying questions:")
        answers: Dict[str, str] = {}
        for index, question in enumerate(questions, start=1):
            try:
                answers[f"q{index}"] = input(f"{index}. {question}\n> ").strip()
            except EOFError:
                print(
                    "Clarification was interrupted before answers were provided. "
                    "Rerun the command in an interactive terminal.",
                    file=sys.stderr,
                )
                return 2
        if args.verbose:
            print(f"[pause] resuming on the same thread_id={args.thread_id}")
        result = app.invoke(Command(resume={"answers": answers}), config)

    log_usage_summary()
    _report_degraded_run(result, missing_credentials)
    brief_data = result.get("brief", {})
    print(f"Raw postings fetched: {result.get('raw_posting_count', 0)}")
    print(f"Postings after dedupe: {result.get('deduplicated_posting_count', len(result.get('postings', [])))}")
    print(f"Postings analysed: {result.get('computed_stats', {}).get('posting_count', 0)}")
    print(f"Brief source: {result.get('brief_source', 'unknown')}")
    if args.verbose:
        print("Node trace:")
        for event in result.get("trace", []):
            print(f"- {event}")
    print("First 5 postings (title, company, location, salary fields):")
    for posting in result.get("postings", [])[:5]:
        company = posting.get("company", {})
        location = posting.get("location", {})
        print(json.dumps({
            "title": posting.get("title"),
            "company": company.get("display_name") if isinstance(company, dict) else company,
            "location": location.get("display_name") if isinstance(location, dict) else location,
            "salary_min": posting.get("salary_min"),
            "salary_max": posting.get("salary_max"),
            "salary_currency": posting.get("salary_currency"),
            "salary_is_predicted": posting.get("salary_is_predicted"),
        }, ensure_ascii=False))
    if brief_data:
        print(json.dumps(brief_data, indent=2))
        print("\n" + render_markdown(MarketBrief.model_validate(brief_data)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
