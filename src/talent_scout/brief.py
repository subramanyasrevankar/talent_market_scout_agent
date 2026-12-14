"""Deterministic fallback brief and Markdown renderer."""

import math
from typing import Dict, List

from .analysis import fixed_fx_rate_note, skill_frequency_analysis, source_currency
from .schemas import (
    HiringOutlook,
    Insight,
    MarketBrief,
    MarketDemand,
    RecentHiringActivity,
    Recommendation,
    RunNotes,
    SalaryStatistics,
    SkillAnalysis,
)

BRIEF_BUILD_ID = "2026-12-13-r8"


def _safe_number(value: object, default: float = 0.0) -> float:
    """Convert optional computed values without letting malformed state break fallback."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _safe_count(value: object) -> int:
    """Return a non-negative integer for count-like fallback fields."""
    return max(0, int(_safe_number(value)))


def _safe_text_list(value: object) -> List[str]:
    """Normalize optional list-like run notes into strings."""
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        return []
    return [str(item).strip() for item in values if item is not None and str(item).strip()]


def salary_format(value: float, currency: str) -> str:
    """Format an annual salary band consistently in the output currency."""
    if value <= 0:
        return "Undisclosed"
    if currency == "INR":
        lakhs = value / 100_000
        return f"{lakhs:.1f} lakh INR per year"
    return f"{value:,.0f} {currency} per year"


def fallback_brief(stats: Dict, state: Dict) -> MarketBrief:
    """Build a usable brief even if computed state has missing or malformed fields."""
    stats = stats if isinstance(stats, dict) else {}
    state = state if isinstance(state, dict) else {}
    count = _safe_count(stats.get("posting_count"))
    if count >= 30:
        confidence = "High"
    elif count >= 10:
        confidence = "Medium"
    else:
        confidence = "Low"

    currency_value = stats.get("salary_currency")
    currency = currency_value.strip() if isinstance(currency_value, str) and currency_value.strip() else "USD"
    median = _safe_number(stats.get("median_annual"))
    low = _safe_number(stats.get("middle_50_low"))
    high = _safe_number(stats.get("middle_50_high"))
    low, high = min(low, high), max(low, high)
    disclosure = min(1.0, max(0.0, _safe_number(stats.get("disclosure_rate"))))
    disclosed_count = _safe_count(stats.get("disclosed_salary_count"))
    salary_confidence_value = stats.get("salary_confidence")
    salary_confidence = (
        salary_confidence_value
        if isinstance(salary_confidence_value, str)
        and salary_confidence_value in {"High", "Medium", "Low"}
        else "Low"
    )
    skill_values = stats.get("top_skills")
    if isinstance(skill_values, dict):
        top_skills = [str(skill).strip() for skill in skill_values.keys() if str(skill).strip()][:8]
        skill_counts = {
            str(skill): _safe_count(value)
            for skill, value in skill_values.items()
            if str(skill).strip()
        }
    elif isinstance(skill_values, (list, tuple)):
        top_skills = [str(skill).strip() for skill in skill_values if str(skill).strip()][:8]
        skill_counts = {}
    else:
        top_skills = []
        skill_counts = {}
    raw_skill_analysis = stats.get("skills_analysis")
    if isinstance(raw_skill_analysis, (list, tuple)):
        skills_analysis = [
            SkillAnalysis.model_validate(item)
            for item in raw_skill_analysis
        ]
    else:
        skills_analysis = [
            SkillAnalysis.model_validate(item)
            for item in skill_frequency_analysis(skill_counts, count)
        ]
    dated_count = _safe_count(stats.get("dated_posting_count"))
    recent_count = _safe_count(stats.get("postings_last_30_days"))
    newest_age_value = stats.get("most_recent_posting_days_ago")
    newest_age = (
        str(_safe_count(newest_age_value))
        if isinstance(newest_age_value, (int, float))
        else str(newest_age_value).strip()
        if isinstance(newest_age_value, str) and newest_age_value.strip()
        else "unknown"
    )
    employer_values = stats.get("top_employers")
    top_employers = []
    if isinstance(employer_values, (list, tuple)):
        for item in employer_values:
            if isinstance(item, (list, tuple)) and item:
                name = item[0]
            elif isinstance(item, dict):
                name = item.get("display_name") or item.get("name")
            elif isinstance(item, str):
                name = item
            else:
                continue
            if name is not None and str(name).strip():
                top_employers.append(str(name).strip())
            if len(top_employers) == 3:
                break
    role_value = state.get("role")
    role = role_value.strip() if isinstance(role_value, str) and role_value.strip() else "the role"
    location_value = state.get("location")
    location = (
        location_value.strip()
        if isinstance(location_value, str) and location_value.strip()
        else "the location"
    )
    if role != "the role" and len(role) < 2:
        role = "Suggested role"
    raw_warnings = state.get("fetch_warnings")
    warnings = _safe_text_list(raw_warnings)
    questions = _safe_text_list(state.get("questions"))
    assumptions = _safe_text_list(state.get("assumptions"))
    raw_answers = state.get("answers")
    answers = (
        {str(key): str(value) for key, value in raw_answers.items() if value is not None}
        if isinstance(raw_answers, dict)
        else {}
    )
    broaden_attempts = _safe_count(state.get("broaden_attempts"))
    recency_confidence_value = stats.get("recency_confidence")
    recency_confidence = (
        recency_confidence_value
        if isinstance(recency_confidence_value, str)
        and recency_confidence_value in {"High", "Medium", "Low"}
        else "Low"
    )

    if count == 0:
        outlook = "Hard to fill"
        reason = "No postings were available, so the local talent market cannot be assessed confidently."
    elif count < 10:
        outlook = "Hard to fill"
        reason = "Only thin evidence was available, increasing uncertainty about hiring supply."
    elif count >= 50:
        outlook = "Competitive"
        reason = "A substantial number of employers are recruiting, so profile and pay quality may determine results."
    else:
        outlook = "Favourable"
        reason = "The posting sample supports a broadly available pool and a competitive standard offer."

    failed_fetch = any(warning.startswith("Adzuna") for warning in warnings)
    if failed_fetch:
        summary = (
            f"The Adzuna search for {role} in {location} could not be completed, "
            f"so the {count} available postings are incomplete evidence. "
            "Treat all market and salary findings as provisional."
        )
    else:
        activity = (
            f"{recent_count} of {dated_count} dated postings were created in the last "
            f"30 days; the newest is {newest_age} {'day' if newest_age == 1 else 'days'} old"
            if dated_count
            else "no posting dates were available for recency analysis"
        )
        summary = (
            f"The search found {count} relevant postings for {role} in {location}; "
            f"{activity}. "
            f"Valid annual pay was disclosed by {disclosed_count} of {count} postings "
            f"({disclosure:.0%}); "
            + (
                f"the median is {salary_format(median, currency)}."
                if median > 0
                else "no reliable salary range could be computed."
            )
        )

    confidence_reason = str(
        stats.get(
            "confidence_reason",
            f"{confidence} confidence is based on {count} total postings "
            "(high requires 30; medium requires 10).",
        )
    )
    salary_confidence_reason = str(
        stats.get(
            "salary_confidence_reason",
            f"{salary_confidence} confidence is based on {disclosed_count} valid salary "
            "disclosures (high requires 30; medium requires 10).",
        )
    )
    recency_confidence_reason = str(
        stats.get(
            "recency_confidence_reason",
            f"{recency_confidence} confidence is based on {dated_count} dated postings "
            "(high requires 30; medium requires 10).",
        )
    )

    insights = [
        Insight(
            finding=(
                f"{count} postings were analysed for demand; top hiring employers are "
                f"{', '.join(top_employers) if top_employers else 'not disclosed'}."
            ),
            confidence=confidence,
            posting_count=count,
            confidence_reason=confidence_reason,
        ),
        Insight(
            finding=(
                f"{disclosed_count} of {count} postings ({disclosure:.0%}) disclosed "
                f"valid annual pay; the middle 50% ranges from "
                f"{salary_format(low, currency)} to {salary_format(high, currency)}."
                if low > 0 and high > 0
                else f"{disclosed_count} of {count} postings ({disclosure:.0%}) disclosed "
                "valid annual pay; no reliable salary range could be computed."
            ),
            confidence=salary_confidence,
            posting_count=disclosed_count,
            confidence_reason=salary_confidence_reason,
        ),
    ]
    if dated_count:
        insights.append(
            Insight(
                finding=(
                    f"{recent_count} of {dated_count} dated postings were created in the "
                    f"last 30 days; the newest was {newest_age} {'day' if newest_age == 1 else 'days'} ago."
                ),
                confidence=recency_confidence,
                posting_count=dated_count,
                confidence_reason=recency_confidence_reason,
            )
        )

    source_code = state.get("country", "in")
    source_code = source_code if isinstance(source_code, str) else "in"
    limitations = (
        "Salary statistics include only finite, non-predicted values within the plausibility bounds; "
        "reported values are annualized and converted to the display currency. "
        "A missing source period is treated as annual."
    )
    missing_currency_note = (
        f"Postings without a source currency use the {source_currency(source_code)} "
        "market currency; original currency and period fields remain unchanged in raw postings."
    )
    return MarketBrief(
        summary=summary,
        insights=insights,
        market_demand=MarketDemand(
            posting_count=count,
            top_employers=top_employers,
        ),
        recent_hiring_activity=RecentHiringActivity(
            dated_posting_count=dated_count,
            postings_last_30_days=recent_count,
            most_recent_posting_days_ago=(
                _safe_count(newest_age_value)
                if isinstance(newest_age_value, (int, float))
                else None
            ),
        ),
        salary_statistics=SalaryStatistics(
            salary_currency=currency,
            salary_period="annual",
            median_annual=median,
            middle_50_low=low,
            middle_50_high=high,
            disclosed_salary_count=disclosed_count,
            disclosure_rate=disclosure,
        ),
        skills_analysis=skills_analysis,
        recommendations=[
            Recommendation(
                job_title=role if role != "the role" else "Suggested role",
                salary_band=(
                    (
                        f"directional ({disclosed_count} {'posting' if disclosed_count == 1 else 'postings'}): "
                        f"{salary_format(low, currency)} - {salary_format(high, currency)}"
                        if 0 < disclosed_count < 10
                        else f"{salary_format(low, currency)} - {salary_format(high, currency)}"
                    )
                    if low > 0 and high > 0
                    else "Undisclosed - validate local market pay"
                ),
                top_skills=top_skills,
            )
        ],
        hiring_outlook=HiringOutlook(outlook=outlook, reason=reason),
        run_notes=RunNotes(
            questions=questions,
            answers=answers,
            postings_analyzed=count,
            assumptions=assumptions
            + ([f"Broadened search was used; current posting count is {count}."] if broaden_attempts else [])
            + [fixed_fx_rate_note()]
            + [limitations, missing_currency_note]
            + warnings,
        ),
    )


def apply_computed_evidence(
    brief: MarketBrief,
    stats: Dict,
    state: Dict,
) -> MarketBrief:
    """Replace model-authored evidence fields with the single deterministic result."""
    computed = fallback_brief(stats, state)
    brief.summary = computed.summary
    brief.insights = computed.insights
    brief.market_demand = computed.market_demand
    brief.recent_hiring_activity = computed.recent_hiring_activity
    brief.salary_statistics = computed.salary_statistics
    brief.skills_analysis = computed.skills_analysis
    if not brief.recommendations:
        brief.recommendations = computed.recommendations
    for recommendation in brief.recommendations:
        recommendation.job_title = computed.recommendations[0].job_title
        recommendation.salary_band = computed.recommendations[0].salary_band
        recommendation.top_skills = computed.recommendations[0].top_skills
    brief.run_notes = computed.run_notes
    return brief


def render_markdown(brief: MarketBrief | dict) -> str:
    """Render the validated Pydantic object (or dict) as readable Markdown."""
    if isinstance(brief, dict):
        brief = MarketBrief.model_validate(brief)
    lines = [
        "# Talent Market Brief",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Market Demand",
        f"- **Relevant postings:** {brief.market_demand.posting_count}",
        f"- **Top employers:** {', '.join(brief.market_demand.top_employers) if brief.market_demand.top_employers else 'Not disclosed'}",
        "",
        "## Recent Hiring Activity",
        f"- **Dated postings:** {brief.recent_hiring_activity.dated_posting_count}",
        f"- **Posted in the last 30 days:** {brief.recent_hiring_activity.postings_last_30_days}",
        f"- **Newest posting age:** {('No data' if brief.recent_hiring_activity.most_recent_posting_days_ago is None else str(brief.recent_hiring_activity.most_recent_posting_days_ago) + (' day' if brief.recent_hiring_activity.most_recent_posting_days_ago == 1 else ' days'))}",
        "",
        "## Salary Statistics",
        f"- **Valid salary disclosures:** {brief.salary_statistics.disclosed_salary_count} of {brief.market_demand.posting_count}",
        f"- **Disclosure rate:** {brief.salary_statistics.disclosure_rate:.0%}",
        f"- **Median:** {salary_format(brief.salary_statistics.median_annual, brief.salary_statistics.salary_currency)}",
        f"- **Middle 50%:** {salary_format(brief.salary_statistics.middle_50_low, brief.salary_statistics.salary_currency)} - {salary_format(brief.salary_statistics.middle_50_high, brief.salary_statistics.salary_currency)}",
        f"- **Normalized period:** {brief.salary_statistics.salary_period}",
        "",
        "## Skills Frequency",
        "| Skill | Posting count | Percentage |",
        "|---|---:|---:|",
    ]
    if brief.skills_analysis:
        lines.extend(
            f"| {skill.skill_name} | {skill.posting_count} | {skill.percentage:.1f}% |"
            for skill in brief.skills_analysis
        )
    else:
        lines.append("| No skills identified | 0 | 0.0% |")
    lines.extend([
        "",
        "## Insights",
    ])
    for insight in brief.insights:
        lines.append(
            f"- **{insight.confidence_level}** ({insight.supporting_posting_count} supporting postings): "
            f"{insight.finding} Confidence: {insight.confidence_reason}"
        )
    lines.extend(["", "## Recommendations"])
    for recommendation in brief.recommendations:
        skills = ", ".join(recommendation.top_skills) if recommendation.top_skills else "Not enough evidence"
        lines.extend([
            f"- **Job title:** {recommendation.job_title}",
            f"- **Salary band:** {recommendation.salary_band}",
            f"- **Top skills:** {skills}",
        ])
    lines.extend([
        "",
        "## Hiring Outlook",
        f"**{brief.hiring_outlook.outlook}** - {brief.hiring_outlook.reason}",
        "",
        "## Run Notes",
        f"- **Questions:** {', '.join(brief.run_notes.questions) if brief.run_notes.questions else 'None'}",
    ])
    for key, answer in brief.run_notes.answers.items():
        lines.append(f"- **{key}:** {answer}")
    lines.append(f"- **Postings analysed:** {brief.run_notes.postings_analyzed}")
    lines.append("")
    lines.append("## Limitations")
    for assumption in brief.run_notes.assumptions:
        lines.append(f"- {assumption}")
    return "\n".join(lines).rstrip() + "\n"

