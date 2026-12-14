"""Typed LangGraph state for the Talent Market Scout.

Every value below is a graph field, not a local variable hidden in a node.  That is
intentional: LangGraph can checkpoint the complete request and resume at the same point.
"""

import hashlib
import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


def merge_postings(existing: List[Dict[str, Any]], incoming: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Dedupe postings as state updates arrive.

    Reads a stable posting identifier (Adzuna ``id``) or a URL-derived fallback.  The
    merge is in code, not the model, because it must be deterministic and auditable.
    """
    by_key: Dict[str, Dict[str, Any]] = {}
    seen_content: set[tuple] = set()
    for posting in existing + incoming:
        key = str(posting.get("id") or posting.get("redirect_url") or "")
        if not key:
            key = (
                f"{posting.get('title', '')}|{posting.get('company', {}).get('display_name', '')}"
                f"|{posting.get('location', {}).get('display_name', '')}"
            )
        comp = posting.get("company")
        comp_name = comp.get("display_name", "") if isinstance(comp, dict) else str(comp or "")
        loc = posting.get("location")
        loc_name = loc.get("display_name", "") if isinstance(loc, dict) else str(loc or "")
        desc = " ".join(str(posting.get("description", "")).split())[:300]
        content_key = (
            str(posting.get("title", "")).strip().lower(),
            comp_name.strip().lower(),
            loc_name.strip().lower(),
            posting.get("salary_min"),
            posting.get("salary_max"),
            hashlib.sha256(desc.encode("utf-8", errors="ignore")).hexdigest()[:16],
        )
        if key in by_key or content_key in seen_content:
            continue
        seen_content.add(content_key)
        by_key[key] = posting
    return list(by_key.values())


class TalentScoutState(TypedDict, total=False):
    # Written by CLI and normalized by intake; read by clarification, planning, and brief generation.
    role: str
    # Written by intake and planning; read by clarification, fetch, and brief generation.
    location: str
    # Written by intake when a likely typo is corrected; read by planning for the first search attempt.
    original_role: str
    # Written by CLI; read by search planning and analysis for currency selection.
    details: str
    # Written by CLI; read by fetch and analysis for country-specific behavior.
    country: str
    # Written by request assessment; read by the router, pause node, planning, and final brief.
    questions: List[str]
    # Written by the pause node; read by planning and final brief generation.
    answers: Dict[str, str]
    # Written and read by the pause node to limit vague-answer re-asks to once.
    clarification_attempts: int
    # Written by clarification; read by final brief generation as run evidence.
    assumptions: List[str]
    # Written by parallel analyse_batch nodes (Send API) and merged by merge_batches.
    batch_skill_counts: Annotated[List[Dict[str, int]], operator.add]
    # Written by planning.  Read by fetch and broadening.
    search_queries: List[str]
    # Written by CLI (--approve-plan); when True, graph pauses after planning.
    approve_plan: bool
    # Set by approve_plan_node when the user rejects/cancels the search plan.
    plan_rejected: bool
    # Written by planning; read by fetch and broadening.
    search_location: str
    # Written by planning; read by planning's trace as the intended search recency.
    date_range: str
    # Written by planning; read by fetch to cap the per-page result count.
    target_postings: int
    # Written by fetch and merged by the reducer; read by routing and analysis.
    postings: Annotated[List[Dict[str, Any]], merge_postings]
    # Added by each fetch; read by CLI, audit output, and sample provenance.
    raw_posting_count: Annotated[int, operator.add]
    # Written by fetch after deterministic merge. Read by CLI and audit output.
    deduplicated_posting_count: int
    # Written by broadening; read by fetch, routing, and analysis.
    broaden_attempts: int
    # Written by fetch, broadening, and analysis; read by brief generation as run notes.
    fetch_warnings: List[str]
    # Written by analysis.  Read by brief generation.
    computed_stats: Dict[str, Any]
    # Written by brief generation.  Read by CLI/renderers.
    brief: Optional[Dict[str, Any]]
    # Written by brief generation. Read by CLI and sample provenance metadata.
    brief_source: str
    # Written by each relevant node.  Read by tests and explainability tooling.
    trace: List[str]

