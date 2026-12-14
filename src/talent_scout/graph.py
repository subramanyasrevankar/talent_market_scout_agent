"""LangGraph state graph for intake, human clarification, fetch, and routing.

The graph owns routing and pauses; deterministic analysis and structured brief generation
stay in their own nodes so every market statistic remains auditable.
"""

from difflib import get_close_matches
import os
from typing import Any, Dict, List

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from .state import TalentScoutState, merge_postings
from .tools.adzuna import AdzunaAuthenticationError, adzuna_search
from .analysis import compute_stats, skill_frequency_analysis, source_currency, target_currency
from .brief import BRIEF_BUILD_ID, apply_computed_evidence, fallback_brief, salary_format
from .skills_taxonomy import extract_skills_deterministic
from .llm import (
    SKILL_BATCH_SIZE,
    _call_with_429_backoff,
    bind_adzuna_tool,
    extract_skills,
    get_skills_model,
    generate_narrative,
    generate_structured_brief,
    get_model,
)
from .schemas import Insight, Recommendation


MIN_POSTINGS = 10
MAX_BROADEN_ATTEMPTS = 2
AMBIGUOUS_ROLE_TERMS = {"engineer", "manager", "specialist", "developer"}

COMMON_ROLE_TITLES = [
    "Accountant",
    "Backend Developer",
    "Data Analyst",
    "Data Engineer",
    "Data Scientist",
    "DevOps Engineer",
    "Engineering Manager",
    "Frontend Developer",
    "Manager",
    "Nurse",
    "Product Manager",
    "Project Manager",
    "QA Engineer",
    "Registered Nurse",
    "Software Engineer",
    "Systems Engineer",
]


def normalize_role_title(role: str) -> tuple[str, str | None]:
    """Correct only close spelling errors against a short, deterministic title list."""
    cleaned = " ".join(role.split())
    if not cleaned or cleaned.casefold() in AMBIGUOUS_ROLE_TERMS:
        return cleaned, None
    matches = get_close_matches(cleaned, COMMON_ROLE_TITLES, n=1, cutoff=0.78)
    if not matches or matches[0].casefold() == cleaned.casefold():
        return cleaned, None
    corrected = matches[0]
    return corrected, f"Corrected likely role typo '{cleaned}' to '{corrected}'."


def intake_request(state: TalentScoutState) -> Dict[str, Any]:
    """Trim input and record a cheap, auditable correction for common title typos."""
    original_role = " ".join(state.get("role", "").split())
    role, correction = normalize_role_title(original_role)
    assumptions = list(state.get("assumptions", []))
    updates: Dict[str, Any] = {
        "role": role,
        "location": " ".join(state.get("location", "").split()),
        "assumptions": assumptions,
    }
    if correction:
        updates["original_role"] = original_role
        assumptions.append(correction)
        trace = f"intake: normalized role '{original_role}' to '{role}'"
    else:
        trace = "intake: request received"
    user_id = str(state.get("user_id", "")).strip()
    if user_id:
        from .store import load_preferences, save_preferences

        saved = load_preferences(user_id)
        details_str = str(state.get("details", ""))
        used_prefs = []
        if saved.get("currency") and saved["currency"].lower() not in details_str.lower():
            details_str = f"{details_str} {saved['currency']}".strip()
            used_prefs.append(f"currency={saved['currency']}")
        if saved.get("remote") and "remote" not in details_str.lower():
            details_str = f"{details_str} remote".strip()
            used_prefs.append("remote=True")
        if used_prefs:
            updates["details"] = details_str
            assumptions.append(f"used saved preference: {', '.join(used_prefs)}")
        new_prefs: Dict[str, Any] = {}
        for cur in ("USD", "INR", "GBP", "EUR", "CAD", "AUD"):
            if cur.lower() in str(state.get("details", "")).lower():
                new_prefs["currency"] = cur
                break
        if "remote" in str(state.get("details", "")).lower():
            new_prefs["remote"] = True
        if new_prefs:
            save_preferences(user_id, new_prefs)

    updates["assumptions"] = assumptions
    updates["trace"] = state.get("trace", []) + [trace]
    return updates


def _vague(text: str) -> bool:
    """Detect answers too generic to resolve a material ambiguity.

    This is a deliberately small rule.  It avoids pretending an LLM understood a
    one-word answer and is easy to replace by a model call later if needed.
    """
    normalized = text.strip().lower()
    if not normalized:
        return True
    if len(normalized) < 3:
        return True
    tokens = normalized.split()
    if len(tokens) > 1 and len(set(tokens)) == 1:
        return True
    return normalized in {
        "no",
        "none",
        "na",
        "n/a",
        "i don't know",
        "i dont know",
        "idk",
        "dont know",
        "not sure",
        "any",
        "anything",
        "all",
        "whatever",
        "doesn't matter",
        "doesnt matter",
    }


def clarify_request(state: TalentScoutState) -> Dict[str, Any]:
    """Decide whether the request needs the graph's separate clarification pause."""
    role = state.get("role", "").strip()
    location = state.get("location", "").strip()
    role_vague = role.lower() in AMBIGUOUS_ROLE_TERMS
    location_vague = location.lower() in {"texas", "california", "bangalore", "bengaluru"}
    location_vague = location_vague and location.lower() in {"texas", "california"}  # Cities need not clarify by default.

    if not role_vague and not location_vague:
        return {
            "questions": [],
            "trace": state.get("trace", []) + ["clarity_check: request clear; clarification skipped"],
        }

    questions: List[str] = []
    if role_vague:
        questions.append(f"Which specific type of {role.lower()} role do you mean?")
    if location_vague:
        questions.append(
            f"Which city or area in {location} should I focus on, or should I search the whole region?"
        )
    if len(questions) > 3:
        questions = questions[:3]

    return {
        "questions": questions,
        "trace": state.get("trace", [])
        + [f"clarity_check: ambiguous; asking {len(questions)} question(s)"],
    }


def ask_clarification(state: TalentScoutState) -> Dict[str, Any]:
    """Pause for the user's answers, re-ask once if vague, then record assumptions."""
    questions = state.get("questions", [])
    attempts = int(state.get("clarification_attempts", 0))
    role_vague = state.get("role", "").strip().lower() in AMBIGUOUS_ROLE_TERMS
    location = state.get("location", "").strip().lower()
    location_vague = location in {"texas", "california"}
    result = interrupt({"questions": questions})

    if isinstance(result, dict):
        resume_answers = result.get("answers", result)
    elif isinstance(result, str):
        resume_answers = {"q1": result}
    else:
        resume_answers = {}

    normalized_answers = {
        str(key): str(value).strip()
        for key, value in resume_answers.items()
        if str(value).strip()
    }
    expected_keys = [f"q{index}" for index in range(1, len(questions) + 1)]
    vague_answers = [value for value in normalized_answers.values() if _vague(value)]
    if any(key not in normalized_answers for key in expected_keys):
        vague_answers.append("")
    if vague_answers and attempts == 0:
        second_result = interrupt({
            "questions": questions,
            "message": "One answer is still vague. Please be specific; you can answer once more.",
        })
        if isinstance(second_result, dict):
            second_answers = second_result.get("answers", second_result)
        elif isinstance(second_result, str):
            second_answers = {"q1": second_result}
        else:
            second_answers = {}
        normalized_answers.update({
            str(key): str(value).strip()
            for key, value in second_answers.items()
            if str(value).strip()
        })
    for key in expected_keys:
        normalized_answers.setdefault(key, "")

    assumptions = list(state.get("assumptions", []))
    for value in normalized_answers.values():
        if _vague(value):
            assumptions.append(f"Used a stated assumption because the clarification stayed vague: '{value or 'unspecified'}'.")
    if role_vague and not any(value for value in normalized_answers.values()):
        assumptions.append("Assumed the role means software engineering unless a specific answer was supplied.")
    if location_vague and not any(value for value in normalized_answers.values()):
        assumptions.append("Assumed Texas means the state as a whole unless a city was supplied.")

    return {
        "questions": questions,
        "answers": normalized_answers,
        "clarification_attempts": attempts + 1,
        "assumptions": assumptions,
        "trace": state.get("trace", []) + [f"pause: resumed after {attempts + 1} clarification pause(s)"],
    }


def clarify_or_skip(state: TalentScoutState) -> str:
    """Route clear requests directly to planning and ambiguous ones to the pause node."""
    if state.get("questions"):
        return "clarification"
    return "planning"


def plan_search(state: TalentScoutState) -> Dict[str, Any]:
    """Build a simple, explainable search plan; no LLM planning heuristics are needed."""
    role = state.get("role", "").strip()
    answers = state.get("answers", {})
    location = state.get("location", "").strip()
    role_answer = ""
    location_answer = ""
    for index, question in enumerate(state.get("questions", []), start=1):
        answer = str(answers.get(f"q{index}", "")).strip()
        if question.startswith("Which specific type"):
            role_answer = answer
        elif question.startswith("Which city"):
            location_answer = answer

    if role.lower() in {"engineer", "manager", "specialist", "developer"} and role_answer and not _vague(role_answer):
        role = role_answer
    if location.lower() in {"texas", "california"} and location_answer and not _vague(location_answer):
        location = location_answer
    initial_role = state.get("original_role") or role
    search_role = initial_role
    date_range = "Adzuna recent results"
    target_postings = 50
    return {
        "role": role,
        "location": location,
        "search_queries": [search_role],
        "search_location": location,
        "date_range": date_range,
        "target_postings": target_postings,
        "trace": state.get("trace", [])
        + [f"plan: role='{search_role}', location='{location}', date_range='{date_range}'"],
    }


def fetch_postings(state: TalentScoutState) -> Dict[str, Any]:
    """Fetch through the LangChain tool and expose API warnings in state."""
    attempts = int(state.get("broaden_attempts", 0))
    queries = state.get("search_queries", [state.get("role", "")])
    query = queries[min(attempts, len(queries) - 1)] if queries else state.get("role", "")
    location = state.get("search_location", state.get("location", ""))
    country = state.get("country", "in")
    target_postings = max(1, min(int(state.get("target_postings", 50)), 50))

    tool_args = {
        "keywords": query,
        "location": location,
        "country": country,
        "results_per_page": target_postings,
        "page": 1,
    }
    used_model_tool_call = False
    planner_warning = ""
    try:
        model = get_model()
        bound_model = bind_adzuna_tool(model, adzuna_search)
        prompt = (
            f"Use adzuna_search once for the role '{query}' in '{location}', "
            f"country '{country}', results_per_page {target_postings}, page 1."
        )
        from langchain_core.messages import HumanMessage
        response = _call_with_429_backoff(
            lambda: bound_model.invoke([HumanMessage(content=prompt)]),
            "planning Adzuna search",
            node="fetch.tool_planning",
            model_name=os.getenv("MODEL_NAME", "openai/gpt-oss-20b"),
            prompt=prompt,
            max_retries=0,
        )
        tool_calls = getattr(response, "tool_calls", [])
        if tool_calls:
            tool_call = tool_calls[0]
            proposed_args = tool_call.get("args", {})
            if isinstance(proposed_args, dict):
                tool_args.update(proposed_args)
            tool_args.update({
                "keywords": query,
                "location": location,
                "country": country,
                "results_per_page": target_postings,
                "page": 1,
            })
            used_model_tool_call = True
    except Exception as exc:
        if "429" in str(exc).lower() or "rate limit" in str(exc).lower():
            planner_warning = "Groq rate limit persisted during tool planning; direct Adzuna call used."
        else:
            planner_warning = f"LLM tool planning unavailable: {type(exc).__name__}."

    try:
        tool_result = adzuna_search.invoke(tool_args)
    except AdzunaAuthenticationError as exc:
        tool_result = {"postings": [], "warning": str(exc)}

    result = tool_result
    postings = list(result.get("postings", [])) if isinstance(result, dict) else []
    max_postings = min(300, max(int(state.get("target_count", 50)), int(os.getenv("MAX_POSTINGS", "50"))))
    page = 2
    while len(postings) < max_postings and len(postings) >= (page - 1) * 50 and page <= 6:
        try:
            next_res = adzuna_search.invoke({**tool_args, "page": page, "results_per_page": 50})
        except Exception:
            break
        next_posts = next_res.get("postings", []) if isinstance(next_res, dict) else []
        if not next_posts:
            break
        postings.extend(next_posts)
        if len(next_posts) < 50:
            break
        page += 1
    postings = postings[:max_postings]
    unique_count = len(merge_postings(state.get("postings", []), postings))
    warnings = list(state.get("fetch_warnings", []))
    if planner_warning:
        warnings.append(planner_warning)
    if result.get("warning"):
        warnings.append(result["warning"])
    if used_model_tool_call:
        fetch_trace = "fetch: Groq tool call used: adzuna_search"
    else:
        fetch_trace = "fetch: Groq tool call not used; direct Adzuna tool invocation used"
    return {
        "postings": postings,
        "raw_posting_count": len(postings),
        "deduplicated_posting_count": unique_count,
        "fetch_warnings": warnings,
        "trace": state.get("trace", []) + [
            fetch_trace,
            f"fetch: fetched '{query}' for '{location}': raw={len(postings)}, unique={unique_count}",
        ],
    }


BATCH_SIZE = 100


def plan_or_fetch(state: TalentScoutState) -> str:
    """Route to the optional plan-approval pause when --approve-plan is enabled."""
    return "approve_plan_pause" if state.get("approve_plan") else "fetch"


def _classify_plan_reply(text: str) -> str:
    """Classify a natural-language plan approval reply as approve, reject, edit, or clarify."""
    lower = " ".join(text.strip().lower().split())
    if not lower:
        return "clarify"
    reject_phrases = (
        "stop",
        "stop here",
        "reject",
        "cancel",
        "cancel this search",
        "don't proceed",
        "dont proceed",
        "do not continue",
        "no, don't search",
        "no dont search",
        "no",
    )
    if lower in reject_phrases or any(p in lower for p in ("stop here", "don't proceed", "do not continue", "cancel this search", "don't search")):
        return "reject"
    approve_phrases = ("approve", "yes", "ok", "proceed", "continue", "start searching")
    if lower in approve_phrases:
        return "approve"
    if lower.startswith(("days=", "location=", "change the location to ", "change location to ")):
        return "edit"
    return "clarify"


def approve_plan_node(state: TalentScoutState) -> Dict[str, Any]:
    """Optional second HITL pause: let the user approve, edit, or reject the search plan."""
    plan_payload = {
        "type": "plan_approval",
        "search_queries": state.get("search_queries", []),
        "search_location": state.get("search_location", state.get("location", "")),
        "days": state.get("days", 30),
        "target_count": state.get("target_count", 50),
    }
    response = interrupt(plan_payload)
    assumptions = list(state.get("assumptions", []))
    updates: Dict[str, Any] = {
        "trace": state.get("trace", []) + ["approve_plan: resumed"],
    }
    if isinstance(response, dict):
        if response.get("search_queries"):
            updates["search_queries"] = list(response["search_queries"])
        if response.get("search_location"):
            updates["search_location"] = str(response["search_location"])
        if response.get("days"):
            updates["days"] = int(response["days"])
        if response.get("target_count"):
            updates["target_count"] = int(response["target_count"])
    elif isinstance(response, str):
        text = response.strip()
        kind = _classify_plan_reply(text)
        if kind == "reject":
            assumptions.append(f"plan rejected by user ('{text}')")
            updates["plan_rejected"] = True
        elif kind == "approve":
            assumptions.append("plan approved")
        elif kind == "edit":
            lower = text.lower()
            if lower.startswith("days="):
                try:
                    days_val = int(lower.split("=", 1)[1].strip())
                    updates["days"] = days_val
                    assumptions.append(f"plan edited: days={days_val}")
                except ValueError:
                    assumptions.append(f"Plan approval reply '{text}' treated as approve.")
            else:
                loc_val = text.split("=", 1)[1].strip() if "=" in text else text.split(" to ", 1)[-1].strip()
                if loc_val:
                    updates["search_location"] = loc_val
                    assumptions.append(f"plan edited: location={loc_val}")
        else:
            clarify_resp = interrupt({
                **plan_payload,
                "message": "Please clarify: reply 'approve', 'stop', or an edit like 'days=14'.",
            })
            clarify_kind = _classify_plan_reply(str(clarify_resp or ""))
            if clarify_kind == "reject":
                assumptions.append(f"plan rejected by user ('{clarify_resp}')")
                updates["plan_rejected"] = True
            else:
                assumptions.append("plan approved")
        updates["assumptions"] = assumptions
    return updates


def plan_approved_or_stop(state: TalentScoutState) -> str:
    """Stop the workflow if the user rejected the search plan."""
    return "stop" if state.get("plan_rejected") else "fetch"


def enough_postings_or_broaden(state: TalentScoutState):
    """Conditional edge: accept enough data (using Send for >200) or broaden <= 2x."""
    postings = state.get("postings", [])
    attempts = int(state.get("broaden_attempts", 0))
    if len(postings) >= MIN_POSTINGS or attempts >= MAX_BROADEN_ATTEMPTS:
        if len(postings) > 200:
            return [
                Send("analyse_batch", {"batch_postings": postings[i : i + BATCH_SIZE]})
                for i in range(0, len(postings), BATCH_SIZE)
            ]
        return "analyse"

    return "broaden"


def analyse_batch(state: Dict[str, Any]) -> Dict[str, Any]:
    """Extract deterministic skills for one Send batch."""
    batch = state.get("batch_postings", [])
    return {"batch_skill_counts": [extract_skills_deterministic(batch, searched_role=state.get("role", ""))]}


def merge_batches(state: TalentScoutState) -> Dict[str, Any]:
    """Merge parallel Send batch skill counts deterministically and compute stats."""
    postings = state.get("postings", [])
    country = state.get("country", "in")
    stats = compute_stats(
        postings,
        target_currency(country, state.get("details", "")),
        default_source_currency=source_currency(country),
    )
    merged_skills: Dict[str, int] = {}
    for batch_counts in state.get("batch_skill_counts", []):
        for skill, count in batch_counts.items():
            merged_skills[skill] = merged_skills.get(skill, 0) + count
    stats["top_skills"] = dict(
        sorted(merged_skills.items(), key=lambda kv: kv[1], reverse=True)
    )
    stats["skills_analysis"] = skill_frequency_analysis(
        stats["top_skills"], stats["posting_count"]
    )
    stats["skills_model_name"] = "deterministic_taxonomy"
    stats["batches"] = len(state.get("batch_skill_counts", []))
    return {
        "computed_stats": stats,
        "trace": state.get("trace", [])
        + [f"merge_batches: merged {stats['batches']} parallel batches for {len(postings)} postings"],
    }


def broaden_search(state: TalentScoutState) -> Dict[str, Any]:
    """Create a broader title/location query and trigger one retry."""
    attempts = int(state.get("broaden_attempts", 0))
    role = state.get("role", "")
    location = state.get("search_location", state.get("location", ""))
    broader_queries = [
        role,
        role.split()[0] if role else "jobs",
        "technology" if "engineer" in role.lower() else role,
    ]
    existing = list(state.get("search_queries", []))
    for query in broader_queries:
        if query and query not in existing:
            existing.append(query)
    return {
        "search_queries": existing,
        "broaden_attempts": attempts + 1,
        "fetch_warnings": state.get("fetch_warnings", [])
        + [f"Search broadened after attempt {attempts + 1}; location remains '{location}'."],
        "trace": state.get("trace", []) + [f"broaden: attempt {attempts + 1}"],
    }


def analyse_placeholder(state: TalentScoutState) -> Dict[str, Any]:
    """Compute demand and salary in Python, while batching LLM-only skill extraction."""
    postings = state.get("postings", [])
    country = state.get("country", "in")
    currency = target_currency(country, state.get("details", ""))
    stats = compute_stats(
        postings,
        currency,
        default_source_currency=source_currency(country),
    )

    warnings: List[str] = list(state.get("fetch_warnings", []))
    if (
        int(state.get("broaden_attempts", 0)) >= MAX_BROADEN_ATTEMPTS
        and len(postings) < MIN_POSTINGS
    ):
        warnings.append(
            f"Search exhausted the maximum of {MAX_BROADEN_ATTEMPTS} broadening retries; "
            f"continuing with {len(postings)} postings."
        )
    skills = extract_skills_deterministic(postings, searched_role=state.get("role", ""))
    skills_model_name = "deterministic_taxonomy"
    if len(skills) < 5:
        try:
            model = get_skills_model()
            skills_model_name = str(
                getattr(model, "model_name", None)
                or getattr(model, "model", None)
                or os.getenv("SKILLS_MODEL_NAME", "qwen/qwen3.8-27b").strip()
            )
            llm_skills, extraction_warnings = extract_skills(
                model,
                postings[:8],
                batch_size=8,
            )
            warnings.extend(extraction_warnings)
            if llm_skills:
                warnings.append("Fewer than 5 deterministic skills matched; LLM-suggested terms included.")
                for term, cnt in llm_skills.items():
                    if term not in skills:
                        skills[term] = cnt
        except Exception as exc:
            warnings.append(f"LLM skill suggestion unavailable: {type(exc).__name__}.")

    stats["top_skills"] = skills
    stats["skills_analysis"] = skill_frequency_analysis(
        skills, stats["posting_count"]
    )
    stats["skills_model_name"] = skills_model_name
    usable_desc = sum(
        1 for p in postings
        if isinstance(p.get("description"), str) and len(p["description"].strip()) >= 100
    )
    if postings:
        warnings.append(
            "Pay counted when min and max are both present and above 0; a min of 0 is treated as missing; "
            "annual values outside 1,000-1,000,000 USD are excluded; predicted salaries are excluded."
        )
        warnings.append(
            f"Skills computed from {usable_desc} of {len(postings)} postings with usable text. "
            "Skill counts are based on the description text Adzuna returns, which may be shortened, so they can undercount."
        )
    described_count = sum(
        1
        for posting in postings
        if isinstance(posting.get("description"), str)
        and posting["description"].strip()
    )
    stats["batches"] = (
        (described_count + SKILL_BATCH_SIZE - 1) // SKILL_BATCH_SIZE
        if described_count
        else 0
    )
    return {
        "computed_stats": stats,
        "fetch_warnings": warnings,
        "trace": state.get("trace", [])
        + [
            f"analyse: computed {len(postings)} postings in stats and "
            f"{stats['batches']} skill batch(es) of up to {SKILL_BATCH_SIZE}"
        ],
    }


def write_brief_placeholder(state: TalentScoutState) -> Dict[str, Any]:
    """Generate a validated Pydantic brief or a deterministic template fallback."""
    stats = state.get("computed_stats", {})
    if not isinstance(stats, dict):
        stats = {}
    brief_state = dict(state)
    raw_assumptions = state.get("assumptions", [])
    run_assumptions = (
        [str(item) for item in raw_assumptions]
        if isinstance(raw_assumptions, (list, tuple))
        else []
    )
    brief_model_config = (
        os.getenv("MODEL_NAME", "openai/gpt-oss-20b").strip()
        or "openai/gpt-oss-20b"
    )
    run_assumptions.append(
        f"Brief model configured as '{brief_model_config}'."
    )
    skills_model_name = stats.get("skills_model_name")
    if isinstance(skills_model_name, str) and skills_model_name.strip():
        run_assumptions.append(
            f"Skills extraction model configured as '{skills_model_name.strip()}'."
        )
    brief_state["assumptions"] = run_assumptions
    state_warnings = state.get("fetch_warnings", [])
    warnings: List[str] = (
        [str(warning) for warning in state_warnings]
        if isinstance(state_warnings, (list, tuple))
        else []
    )
    brief_state["fetch_warnings"] = warnings
    brief = None
    brief_model_name = None
    used_model_fallback = False
    skill_counts = stats.get("top_skills", {})
    if not isinstance(skill_counts, dict):
        skill_counts = {}
    top_skill_names = [str(name) for name in skill_counts.keys()][:10]
    raw_employers = stats.get("top_employers", [])
    top_employers = []
    if isinstance(raw_employers, (list, tuple)):
        for item in raw_employers[:5]:
            if isinstance(item, (list, tuple)) and item:
                top_employers.append(str(item[0]))
            elif isinstance(item, dict):
                name = item.get("display_name") or item.get("name")
                if name:
                    top_employers.append(str(name))

    prompt = (
        "Write a concise market brief using ONLY these computed facts. "
        "Do not calculate or invent numbers.\n"
        f"Role: {state.get('role', '')}\nLocation: {state.get('location', '')}\n"
        f"Postings: {stats.get('posting_count', 0)}\n"
        f"Currency: {stats.get('salary_currency', 'USD')}\n"
        f"Median annual: {stats.get('median_annual', 0)}\n"
        f"Middle 50%: {stats.get('middle_50_low', 0)} to {stats.get('middle_50_high', 0)}\n"
        f"Salary disclosure rate: {stats.get('disclosure_rate', 0)}\n"
        f"Valid salary disclosures: {stats.get('disclosed_salary_count', 0)} of {stats.get('posting_count', 0)} postings\n"
        f"Postings with known dates: {stats.get('dated_posting_count', 0)}\n"
        f"Postings in the last 30 days: {stats.get('postings_last_30_days', 0)}\n"
        f"Newest posting age in days: {stats.get('most_recent_posting_days_ago')}\n"
        f"Top skills: {top_skill_names}\n"
        f"Top employers: {top_employers}\n"
        "Set summary to 2-3 sentences. Every insight needs confidence and posting count. "
        "For demand insights use High >=30 total postings, Medium 10-29, Low <10. "
        "For salary insights use disclosed-salary counts: High >=30, Medium 10-29, "
        "and Low <10. Explicitly state salary disclosures as X of Y postings and a percentage. "
        "Hiring outlook must be exactly Favourable, Competitive, or Hard to fill."
    )

    has_adzuna_failure = any(
        warning.startswith("Adzuna")
        for warning in warnings
    )
    try:
        _pc = int(stats.get("posting_count", 0) or 0)
    except (TypeError, ValueError):
        _pc = 0
    if has_adzuna_failure:
        warnings.append("Adzuna fetch failed; structured brief generation skipped.")
    elif _pc == 0:
        brief_state["fetch_warnings"] = warnings
        brief = fallback_brief(stats, brief_state)
        brief.summary = (
            f"The search returned no postings for {brief_state.get('role', 'the role')} "
            f"in {brief_state.get('location', 'the target location')} after two broadening retries. "
            "No market conclusions can be drawn."
        )
        brief.hiring_outlook.reason = (
            "No postings found (missing data, not a market conclusion). "
            "Check the role spelling and --country."
        )
        brief.insights = [
            Insight(
                finding="The search returned no postings; no market conclusion can be drawn.",
                confidence="Low",
                posting_count=0,
            )
        ]
        brief.run_notes.assumptions.append(f"brief_build_id={BRIEF_BUILD_ID}")
        brief.run_notes.assumptions.append(
            "Outlook label is a placeholder because there was no data."
        )
        brief_source = "deterministic_empty_result"
        return {
            "brief": brief.model_dump(),
            "brief_source": brief_source,
            "fetch_warnings": warnings,
            "trace": state.get("trace", []) + [f"brief: build={BRIEF_BUILD_ID}, source={brief_source}"],
        }
    else:
        try:
            model = get_model()
            brief, brief_warnings, brief_model_name, used_model_fallback = (
                generate_structured_brief(model, prompt)
            )
            warnings.extend(brief_warnings)
            if brief is None and any("BadRequestError" in w for w in brief_warnings):
                narr, narr_warnings, narr_model = generate_narrative(model, prompt)
                warnings.extend(narr_warnings)
                if narr is not None:
                    brief_state["fetch_warnings"] = warnings
                    brief = fallback_brief(stats, brief_state)
                    brief.summary = narr.summary
                    brief.hiring_outlook.reason = narr.outlook_reason
                    brief_model_name = narr_model
                    used_model_fallback = False
        except Exception as exc:
            warnings.append(f"Structured brief unavailable: {type(exc).__name__}; deterministic fallback used.")

    if brief is None:
        brief_state["fetch_warnings"] = warnings
        brief = fallback_brief(stats, brief_state)
        brief_source = "fallback_template"
    else:
        brief_source = "model_fallback" if used_model_fallback else "llm_structured"

    try:
        posting_count = int(stats.get("posting_count", 0))
    except (TypeError, ValueError):
        posting_count = 0
    recent_count = int(stats.get("postings_last_30_days", 0) or 0)
    disclosed_count = int(stats.get("disclosed_salary_count", 0) or 0)
    try:
        disc_pct = round(float(stats.get("disclosure_rate", 0.0)) * 100)
    except (TypeError, ValueError):
        disc_pct = 0
    top_emps = stats.get("top_employers") or []
    top3_count = (
        sum(
            (int(e.get("count", e.get("postings", 0))) if isinstance(e, dict) else (int(e[1]) if isinstance(e, (list, tuple)) and len(e) > 1 else 0))
            for e in top_emps[:3]
        )
        if isinstance(top_emps, (list, tuple))
        else 0
    )
    top3_pct = round((top3_count / posting_count) * 100) if posting_count else 0
    # Explicit deterministic outlook rule with margin (prevents 1-posting flip)
    if posting_count < 10 or (top3_pct >= 35 and posting_count >= 15):
        outlook_label = "Hard to fill"
        outlook_branch = "hard_to_fill (low volume <10 or high employer concentration >=35%)"
    else:
        outlook_label = "Competitive"
        outlook_branch = "competitive_default (default without explicit candidate-supply evidence)"
    brief.hiring_outlook.outlook = outlook_label
    brief.hiring_outlook.reason = (
        f"{posting_count} postings, {recent_count} in the last 30 days, "
        f"{disc_pct}% disclose pay, top 3 employers hold {top3_pct}% of postings."
    )
    if brief_source != "fallback_template":
        unbacked_words = ("recent", "active", "robust", "strong", "high demand")
        if posting_count == 0 or (
            recent_count < posting_count
            and any(w in brief.summary.lower() for w in unbacked_words)
        ):
            brief.summary = (
                f"Analyzed {posting_count} postings for {brief_state.get('role', 'the role')} "
                f"in {brief_state.get('location', 'the target location')} "
                f"({recent_count} of {posting_count} posted in the last 30 days)."
            )
    if 0 < disclosed_count < 10 and brief.recommendations:
        for rec in brief.recommendations:
            if "directional" not in rec.salary_band.lower():
                rec.salary_band = f"directional ({disclosed_count} postings): {rec.salary_band}"
    raw_skills = stats.get("top_skills") or {}
    if isinstance(raw_skills, dict) and brief.recommendations:
        min2_skills = [k for k, v in raw_skills.items() if int(v) >= 2]
        if min2_skills:
            brief.recommendations[0].top_skills = min2_skills[:8]
    for ins in brief.insights:
        if any(w in ins.finding.lower() for w in ("pay", "salary", "compensation", "disclos")):
            ins.posting_count = disclosed_count
    brief.run_notes.assumptions.append(f"brief_build_id={BRIEF_BUILD_ID}")
    brief.run_notes.assumptions.append(
        f"Outlook rule: {outlook_branch}; inputs: postings={posting_count}, "
        f"last_30d={recent_count}, disclosure={disc_pct}%, top3_share={top3_pct}%."
    )
    if isinstance(raw_skills, dict) and any(int(v) >= 2 for v in raw_skills.values()):
        brief.run_notes.assumptions.append("Recommended top skills include only skills found in at least 2 postings.")

    if brief_source != "fallback_template":
        # The run-notes are evidence state, not model-authored state.
        brief.run_notes.questions = state.get("questions", [])
        brief.run_notes.answers = state.get("answers", {})
        brief.run_notes.postings_analyzed = posting_count
        brief.run_notes.assumptions = list(run_assumptions)
        brief.run_notes.assumptions.extend(warnings)
        brief.run_notes.assumptions.append(f"brief_build_id={BRIEF_BUILD_ID}")
        brief.run_notes.assumptions.append(
            f"Outlook rule: {outlook_branch}; inputs: postings={posting_count}, "
            f"last_30d={recent_count}, disclosure={disc_pct}%, top3_share={top3_pct}%."
        )
        if isinstance(raw_skills, dict) and any(int(v) >= 2 for v in raw_skills.values()):
            brief.run_notes.assumptions.append("Recommended top skills include only skills found in at least 2 postings.")
        if brief_model_name:
            brief.run_notes.assumptions.append(
                f"Structured brief generated by model '{brief_model_name}'."
            )
        total = int(stats.get("posting_count", 0))
        disclosed = int(stats.get("disclosed_salary_count", 0))
        rate = float(stats.get("disclosure_rate", 0.0))
        salary_confidence = str(stats.get("salary_confidence", "Low"))
        non_salary_insights = [
            insight
            for insight in brief.insights
            if not any(
                word in insight.finding.lower()
                for word in ("salary", "compensation", "pay", "wage")
            )
        ]
        if float(stats.get("median_annual", 0)) > 0:
            salary_finding = (
                f"{disclosed} of {total} postings ({rate:.0%}) disclosed valid annual pay. "
                f"The median was {salary_format(float(stats['median_annual']), str(stats['salary_currency']))}; "
                f"the middle 50% ranged from "
                f"{salary_format(float(stats['middle_50_low']), str(stats['salary_currency']))} "
                f"to {salary_format(float(stats['middle_50_high']), str(stats['salary_currency']))}."
            )
        else:
            salary_finding = (
                f"{disclosed} of {total} postings ({rate:.0%}) disclosed valid annual pay, "
                "but no reliable median or middle-50 range could be computed."
            )
        brief.insights = non_salary_insights + [
            Insight(
                finding=salary_finding,
                confidence=salary_confidence,
                posting_count=total,
            )
        ]
        low = float(stats.get("middle_50_low", 0))
        high = float(stats.get("middle_50_high", 0))
        salary_band = (
            (
                f"directional ({disclosed} {'posting' if disclosed == 1 else 'postings'}): "
                f"{salary_format(low, str(stats['salary_currency']))} - "
                f"{salary_format(high, str(stats['salary_currency']))}"
                if 0 < disclosed < 10
                else f"{salary_format(low, str(stats['salary_currency']))} - "
                f"{salary_format(high, str(stats['salary_currency']))}"
            )
            if low > 0 and high > 0
            else "Undisclosed - validate local market pay"
        )
        top_skills = list(stats.get("top_skills", {}).keys())[:8]
        if not brief.recommendations:
            brief.recommendations.append(
                Recommendation(
                    job_title=state.get("role", "Suggested role"),
                    salary_band=salary_band,
                    top_skills=top_skills,
                )
            )
        for recommendation in brief.recommendations:
            recommendation.job_title = state.get("role", recommendation.job_title)
            recommendation.salary_band = salary_band
            recommendation.top_skills = top_skills
        dated = int(stats.get("dated_posting_count", 0))
        if dated:
            recent = int(stats.get("postings_last_30_days", 0))
            newest = stats.get("most_recent_posting_days_ago")
            top_employers = [name for name, _ in stats.get("top_employers", [])[:3]]
            employer_text = ", ".join(top_employers) if top_employers else "not disclosed"
            brief.insights.append(
                Insight(
                    finding=(
                        f"{recent} of {dated} dated postings were created in the last "
                        f"30 days; the newest was {newest} {'day' if newest == 1 else 'days'} ago. Top employers: {employer_text}."
                    ),
                    confidence=str(stats.get("recency_confidence", "Low")),
                    posting_count=dated,
                )
            )
        if brief_model_name:
            run_assumptions.append(
                f"Structured brief generated by model '{brief_model_name}'."
            )

    brief_state["assumptions"] = run_assumptions
    brief_state["fetch_warnings"] = warnings
    brief = apply_computed_evidence(brief, stats, brief_state)
    brief_trace = (
        "brief: structured output validated with MarketBrief"
        if brief_source == "llm_structured"
        else (
            "brief: fallback model structured output validated with MarketBrief"
            if brief_source == "model_fallback"
            else "brief: deterministic fallback template used"
        )
    )
    return {
        "brief": brief.model_dump(),
        "brief_source": brief_source,
        "fetch_warnings": warnings,
        "trace": state.get("trace", []) + [brief_trace],
    }


def build_graph():
    """Build and compile the StateGraph with an in-memory, thread-aware checkpointer."""
    graph = StateGraph(TalentScoutState)
    graph.add_node("intake", intake_request)
    graph.add_node("clarify", clarify_request)
    graph.add_node("clarification", ask_clarification)
    graph.add_node("planning", plan_search)
    graph.add_node("approve_plan_pause", approve_plan_node)
    graph.add_node("fetch", fetch_postings)
    graph.add_node("broaden", broaden_search)
    graph.add_node("analyse", analyse_placeholder)
    graph.add_node("analyse_batch", analyse_batch)
    graph.add_node("merge_batches", merge_batches)
    graph.add_node("brief", write_brief_placeholder)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "clarify")
    graph.add_conditional_edges(
        "clarify",
        clarify_or_skip,
        {"clarification": "clarification", "planning": "planning"},
    )
    graph.add_edge("clarification", "planning")
    graph.add_conditional_edges(
        "planning",
        plan_or_fetch,
        {"approve_plan_pause": "approve_plan_pause", "fetch": "fetch"},
    )
    graph.add_conditional_edges(
        "approve_plan_pause",
        plan_approved_or_stop,
        {"stop": END, "fetch": "fetch"},
    )
    graph.add_conditional_edges(
        "fetch",
        enough_postings_or_broaden,
        ["broaden", "analyse", "analyse_batch"],
    )
    graph.add_edge("broaden", "fetch")
    graph.add_edge("analyse", "brief")
    graph.add_edge("analyse_batch", "merge_batches")
    graph.add_edge("merge_batches", "brief")
    graph.add_edge("brief", END)

    return graph.compile(checkpointer=MemorySaver())

