"""Tests for deterministic fallback and brief rendering."""

from talent_scout.analysis import skill_frequency_analysis
from talent_scout.brief import fallback_brief, render_markdown
from talent_scout.schemas import MarketBrief


def test_fallback_brief_has_required_shape():
    state = {
        "role": "Data Analyst",
        "location": "Bangalore",
        "questions": [],
        "answers": {},
        "assumptions": [],
        "broaden_attempts": 0,
        "fetch_warnings": [],
    }
    stats = {
        "posting_count": 0,
        "salary_currency": "USD",
        "median_annual": 0,
        "middle_50_low": 0,
        "middle_50_high": 0,
        "disclosure_rate": 0,
        "disclosed_salary_count": 0,
        "top_skills": {},
    }
    brief = fallback_brief(stats, state)
    assert brief.hiring_outlook.outlook == "Hard to fill"
    assert "Data Analyst" in brief.summary
    assert "## Hiring Outlook" in render_markdown(brief)
    assert any("fixed reference rates" in note for note in brief.run_notes.assumptions)


def test_json_and_markdown_share_validated_evidence_and_skill_frequencies():
    skill_counts = {"SQL": 25, "Python": 10}
    stats = {
        "posting_count": 49,
        "salary_currency": "INR",
        "median_annual": 1_500_000,
        "middle_50_low": 1_360_000,
        "middle_50_high": 1_580_000,
        "disclosure_rate": round(10 / 49, 4),
        "disclosed_salary_count": 10,
        "salary_confidence": "Medium",
        "salary_confidence_reason": "Medium confidence is based on 10 valid salary disclosures.",
        "confidence": "High",
        "confidence_reason": "High confidence is based on 49 total postings.",
        "recency_confidence": "Medium",
        "recency_confidence_reason": "Medium confidence is based on 20 dated postings.",
        "dated_posting_count": 20,
        "postings_last_30_days": 11,
        "most_recent_posting_days_ago": 0,
        "top_employers": [("Example Co", 8)],
        "top_skills": skill_counts,
        "skills_analysis": skill_frequency_analysis(skill_counts, 49),
    }
    state = {
        "role": "Data Analyst",
        "location": "Bangalore",
        "country": "in",
        "questions": [],
        "answers": {},
        "assumptions": [],
        "fetch_warnings": [],
    }

    brief = fallback_brief(stats, state)
    report_json = brief.model_dump()
    validated = MarketBrief.model_validate(report_json)
    json_schema = MarketBrief.model_json_schema(mode="serialization")
    markdown = render_markdown(validated)
    salary_insight = next(
        insight for insight in report_json["insights"]
        if "salary" in insight["finding"].lower() or "pay" in insight["finding"].lower()
    )

    assert report_json["market_demand"]["posting_count"] == 49
    assert report_json["salary_statistics"]["disclosed_salary_count"] == 10
    assert report_json["salary_statistics"]["disclosure_rate"] == round(10 / 49, 4)
    assert salary_insight["posting_count"] == 10
    assert salary_insight["supporting_posting_count"] == 10
    assert salary_insight["confidence_level"] == "Medium"
    assert salary_insight["confidence_reason"]
    assert report_json["skills_analysis"] == [
        {"skill_name": "SQL", "posting_count": 25, "percentage": 51.0},
        {"skill_name": "Python", "posting_count": 10, "percentage": 20.4},
    ]
    assert {
        "skill_name",
        "posting_count",
        "percentage",
    }.issubset(json_schema["$defs"]["SkillAnalysis"]["properties"])
    assert {
        "confidence_level",
        "confidence_reason",
        "supporting_posting_count",
    }.issubset(json_schema["$defs"]["Insight"]["properties"])
    assert "| SQL | 25 | 51.0% |" in markdown
    assert "| Python | 10 | 20.4% |" in markdown
    assert "**Favourable**" in markdown
    assert report_json["hiring_outlook"]["outlook"] == "Favourable"
    assert all(
        insight["confidence_reason"]
        and insight["confidence_level"]
        and insight["supporting_posting_count"] >= 0
        for insight in report_json["insights"]
    )
    assert len([sentence for sentence in brief.summary.split(". ") if sentence]) == 2
    assert "## Market Demand" in markdown
    assert "## Recent Hiring Activity" in markdown
    assert "## Salary Statistics" in markdown
    assert "## Recommendations" in markdown
    assert "## Limitations" in markdown
