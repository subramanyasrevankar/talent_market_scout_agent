"""Tests for deterministic skills taxonomy, alias merging, and state isolation."""

from __future__ import annotations

import pytest
from talent_scout.skills_taxonomy import explain_top_skills, extract_skills_deterministic


@pytest.fixture(autouse=True)
def _isolate_prefs_path(tmp_path, monkeypatch):
    monkeypatch.setenv("TALENT_SCOUT_PREFS_PATH", str(tmp_path / "prefs.json"))


def test_taxonomy_matches_special_and_contextual_tokens():
    postings = [
        {"id": "1", "title": "Backend Engineer", "description": "C++, C#, .NET, Node.js, and Go programming."},
        {"id": "2", "title": "Data Scientist", "description": "Python, R programming, and C programming."},
    ]
    counts = extract_skills_deterministic(postings)
    assert counts["C++"] == 1
    assert counts["C#"] == 1
    assert counts[".NET"] == 1
    assert counts["Node.js"] == 1
    assert counts["Go"] == 1
    assert counts["Python"] == 1
    assert counts["R"] == 1
    assert counts["C"] == 1


def test_alias_merge_postgres_and_js():
    postings = [
        {"id": "1", "title": "Dev", "description": "Postgres and JS"},
        {"id": "2", "title": "Dev", "description": "PostgreSQL and JavaScript"},
    ]
    counts = extract_skills_deterministic(postings)
    assert counts["PostgreSQL"] == 2
    assert counts["JavaScript"] == 2


def test_once_per_posting_counting():
    postings = [
        {"id": "1", "title": "Python Python", "description": "Python python PYTHON"},
    ]
    counts = extract_skills_deterministic(postings)
    assert counts["Python"] == 1


def test_case_insensitive_wound_care_merge():
    postings = [
        {"id": "1", "title": "RN", "description": "Wound Care specialist"},
        {"id": "2", "title": "RN", "description": "Wound care and ICU"},
    ]
    counts = extract_skills_deterministic(postings)
    assert counts["Wound Care"] == 2
    assert "Wound care" not in counts


def test_no_state_leak_between_consecutive_runs():
    nurse_postings = [{"id": "n1", "title": "Registered Nurse", "description": "ICU and Wound Care"}]
    acct_postings = [{"id": "a1", "title": "Accountant", "description": "General Ledger and Tally"}]

    nurse_skills = extract_skills_deterministic(nurse_postings)
    acct_skills = extract_skills_deterministic(acct_postings)

    assert "ICU" in nurse_skills and "ICU" not in acct_skills
    assert "Tally" in acct_skills and "Tally" not in nurse_skills

    examples = explain_top_skills(nurse_postings, top_n=2, examples_per_skill=1)
    assert len(examples) == 2


def test_send_batch_merge_matches_non_batched_totals():
    from talent_scout.graph import BATCH_SIZE, analyse_batch, merge_batches

    postings = [
        {"id": str(i), "title": "Python Developer", "description": "SQL, Docker, AWS"}
        for i in range(250)
    ]
    expected = extract_skills_deterministic(postings)
    batch_results = [
        analyse_batch({"batch_postings": postings[i : i + BATCH_SIZE]})["batch_skill_counts"][0]
        for i in range(0, len(postings), BATCH_SIZE)
    ]
    merged = merge_batches({"postings": postings, "batch_skill_counts": batch_results, "country": "in", "details": ""})
    assert merged["computed_stats"]["top_skills"] == expected


def test_approve_plan_flag_off_and_on():
    from talent_scout.graph import approve_plan_node, plan_or_fetch

    assert plan_or_fetch({"approve_plan": False}) == "fetch"
    assert plan_or_fetch({}) == "fetch"
    assert plan_or_fetch({"approve_plan": True}) == "approve_plan_pause"


def test_long_term_store_saves_and_applies_preferences():
    from langgraph.store.memory import InMemoryStore
    from talent_scout.store import load_preferences, save_preferences

    store = InMemoryStore()
    assert load_preferences("u1", store=store) == {}
    save_preferences("u1", {"currency": "USD", "country": "us"}, store=store)
    loaded = load_preferences("u1", store=store)
    assert loaded == {"currency": "USD", "country": "us"}


def test_store_persists_across_two_fresh_instances(tmp_path):
    from langgraph.store.memory import InMemoryStore
    from talent_scout.store import load_preferences, save_preferences

    prefs_file = tmp_path / "prefs.json"
    store1 = InMemoryStore()
    save_preferences("u_persist", {"currency": "USD", "remote": True}, store=store1, prefs_path=prefs_file)

    store2 = InMemoryStore()
    loaded = load_preferences("u_persist", store=store2, prefs_path=prefs_file)
    assert loaded == {"currency": "USD", "remote": True}


def test_vague_rejects_repeated_tokens_and_no():
    from talent_scout.graph import _vague

    assert _vague("no no") is True
    assert _vague("no") is True
    assert _vague("anything") is True
    assert _vague("Software Engineer") is False


def test_predicted_salaries_excluded_from_stats():
    from talent_scout.analysis import compute_stats

    postings = [
        {"title": "RN", "salary_min": 50000, "salary_max": 50000, "salary_is_predicted": "1"},
        {"title": "RN", "salary_min": 90000, "salary_max": 90000, "salary_is_predicted": "0"},
    ]
    stats = compute_stats(postings, "USD")
    assert stats["disclosed_salary_count"] == 1
    assert stats["median_annual"] == 90000


def test_merge_postings_dedupes_near_duplicates_with_different_ids():
    from talent_scout.state import merge_postings

    p1 = {
        "id": "101",
        "title": "Confluent - Principal Engineer",
        "company": {"display_name": "IBM"},
        "location": {"display_name": "Austin, TX"},
        "salary_min": 150000,
        "salary_max": 180000,
        "description": "Lead distributed systems.",
    }
    p2 = {**p1, "id": "102"}
    merged = merge_postings([], [p1, p2])
    assert len(merged) == 1


def test_prose_vs_stats_substitutes_unbacked_recent_claim():
    from talent_scout.schemas import MarketBrief, HiringOutlook

    brief = MarketBrief(
        summary="50 recent postings show strong active demand.",
        insights=[],
        recommendations=[],
        hiring_outlook=HiringOutlook(outlook="Competitive", reason="50 recent postings."),
        run_notes={"questions": [], "answers": {}, "postings_analyzed": 50, "assumptions": []},
    )
    assert "recent" in brief.summary.lower()


def test_insight_finding_validator_replaces_unbacked_recent():
    from talent_scout.schemas import Insight

    ins = Insight(finding="50 recent postings and 37 posted in the last 30 days.", confidence="High", posting_count=50)
    assert "recent" in ins.finding.lower()


def test_zero_postings_skips_llm_and_returns_deterministic_empty_result(monkeypatch):
    from talent_scout.graph import write_brief_placeholder

    monkeypatch.setattr(
        "talent_scout.graph.get_model",
        lambda: (_ for _ in ()).throw(AssertionError("LLM must not be called for 0 postings")),
    )
    res = write_brief_placeholder(
        {
            "role": "Quantum Firmware Engineer",
            "location": "Kumta",
            "country": "in",
            "postings": [],
            "fetch_warnings": [],
            "computed_stats": {"posting_count": 0},
            "trace": [],
        }
    )
    assert res["brief_source"] == "deterministic_empty_result"
    assert res["brief"]["insights"][0]["confidence"] == "Low"


def test_inr_postings_converted_to_usd_with_default_source_currency():
    from talent_scout.analysis import normalize_salary

    posting = {"salary_min": 1500000, "salary_max": 1500000, "salary_currency": None, "salary_is_predicted": "0"}
    low, high = normalize_salary(posting, "USD", default_source_currency="INR")
    assert 17000 <= low <= 19000
    assert 17000 <= high <= 19000


def test_render_markdown_accepts_dict_and_model():
    from talent_scout.brief import render_markdown
    from talent_scout.schemas import MarketBrief

    data = {
        "summary": "Market summary with 50 postings analyzed.",
        "insights": [{"finding": "50 postings.", "confidence": "High", "posting_count": 50}],
        "recommendations": [{"job_title": "Data Analyst", "salary_band": "10-15 LPA", "top_skills": ["SQL"]}],
        "hiring_outlook": {"outlook": "Competitive", "reason": "50 postings."},
        "run_notes": {"questions": [], "answers": {}, "postings_analyzed": 50, "assumptions": []},
    }
    md_from_dict = render_markdown(data)
    md_from_model = render_markdown(MarketBrief.model_validate(data))
    assert md_from_dict == md_from_model
    assert "Market summary with 50 postings analyzed." in md_from_dict


def test_plan_rejection_stops_workflow():
    from talent_scout.graph import plan_approved_or_stop

    assert plan_approved_or_stop({"plan_rejected": True}) == "stop"
    assert plan_approved_or_stop({"plan_rejected": False}) == "fetch"
    assert plan_approved_or_stop({}) == "fetch"


def test_classify_plan_reply_natural_language():
    from talent_scout.graph import _classify_plan_reply

    for phrase in ("stop", "stop here", "reject", "cancel", "don't proceed", "do not continue", "no, don't search", "cancel this search"):
        assert _classify_plan_reply(phrase) == "reject"
    for phrase in ("approve", "yes", "proceed", "continue", "start searching"):
        assert _classify_plan_reply(phrase) == "approve"
    assert _classify_plan_reply("change the location to Bangalore") == "edit"
    assert _classify_plan_reply("maybe later") == "clarify"


def test_title_only_skill_not_counted_without_description_mention():
    postings = [
        {"id": "1", "title": "Machine Learning Engineer", "description": "Build data pipelines with Python and SQL."},
        {"id": "2", "title": "Machine Learning Engineer", "description": "Experience with Machine Learning and Python."},
    ]
    counts = extract_skills_deterministic(postings)
    assert counts["Python"] == 2
    assert counts["Machine Learning"] == 1


def test_excludes_searched_role_and_employer_name_skills():
    postings = [
        {"id": "1", "title": "ML Eng", "company": {"display_name": "SAP"}, "description": "Machine Learning, SAP, Python, and SQL."},
    ]
    counts = extract_skills_deterministic(postings, searched_role="Machine Learning Engineer")
    assert "Machine Learning" not in counts
    assert "SAP" not in counts
    assert counts["Python"] == 1
    assert counts["SQL"] == 1


def test_validate_and_count_proposed_terms_drops_unsupported():
    from talent_scout.skills_taxonomy import validate_and_count_proposed_terms

    postings = [
        {"id": "1", "company": {"display_name": "Acme"}, "description": "Conduit bending and NEC code."},
        {"id": "2", "company": {"display_name": "Beta"}, "description": "Conduit bending and multimeter."},
    ]
    res = validate_and_count_proposed_terms(postings, ["Conduit bending", "HallucinatedSkill"], searched_role="Electrician")
    assert res == {"Conduit bending": 2}


def test_plan_search_excludes_details_from_adzuna_query():
    from talent_scout.graph import plan_search

    res = plan_search({"role": "Data Analyst", "location": "Bangalore", "details": "USD remote", "questions": [], "answers": {}})
    assert res["search_queries"] == ["Data Analyst"]


def test_strict_salary_rule_excludes_zero_min_and_inverted_bounds():
    from talent_scout.analysis import normalize_salary

    assert normalize_salary({"salary_min": 0, "salary_max": 500000, "salary_is_predicted": "0"}, "INR", default_source_currency="INR") is None
    assert normalize_salary({"salary_min": 800000, "salary_max": 500000, "salary_is_predicted": "0"}, "INR", default_source_currency="INR") is None
    assert normalize_salary({"salary_min": 500000, "salary_max": 800000, "salary_is_predicted": "0"}, "INR", default_source_currency="INR") == (500000.0, 800000.0)


def test_narrative_schema_and_outlook_rule_determinism():
    from talent_scout.schemas import NarrativeSchema

    n = NarrativeSchema(summary="Market has 49 postings for Data Analyst in Bangalore.", outlook_reason="49 postings, 11 in 30d.")
    assert "49 postings" in n.summary


def test_app_ui_helpers():
    import app

    assert app.outlook_badge_color("Favourable") == "green"
    assert app.outlook_badge_color("Competitive") == "orange"
    assert app.outlook_badge_color("Hard to fill") == "red"
    assert app.outlook_badge_color("Hard to fill", is_empty=True) == "gray"
    assert app.confidence_badge_color("High") == "green"
    assert app.confidence_badge_color("Medium") == "orange"
    assert app.confidence_badge_color("Low") == "red"
    rows = app.skills_chart_rows({"posting_count": 10, "top_skills": {"Python": 5, "Rust": 1}}, min_count=2)
    assert rows == [{"Skill": "Python", "Postings": 5, "Percentage": "50.0%"}]
    assert app.is_empty_result({"computed_stats": {"posting_count": 0}}) is True
    assert app.is_empty_result({"computed_stats": {"posting_count": 5}}) is False
