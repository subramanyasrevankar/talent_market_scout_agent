"""Tests for plain-Python market calculations."""

from datetime import datetime, timedelta, timezone

from talent_scout.analysis import (
    canonical_skill,
    compute_stats,
    merge_skill_batches,
    normalize_salary,
    skill_frequency_analysis,
    target_currency,
)


def posting(minimum=100000, maximum=120000, currency="USD", predicted=False):
    return {
        "salary_min": minimum,
        "salary_max": maximum,
        "salary_currency": currency,
        "salary_is_predicted": predicted,
        "company": {"display_name": "Example Co"},
    }


def test_salary_guard_swaps_and_rejects_predicted():
    assert normalize_salary(posting(120000, 100000), "USD") is None
    assert normalize_salary(posting(predicted=True), "USD") is None
    assert normalize_salary(posting(minimum=1, maximum=2), "USD") is None


def test_salary_stats_and_disclosure_are_computed_in_python():
    postings = [posting(), posting(80000, 90000), posting(predicted=True)]
    stats = compute_stats(postings, "USD")
    assert stats["posting_count"] == 3
    assert stats["disclosed_salary_count"] == 2
    assert abs(stats["disclosure_rate"] - (2 / 3)) < 0.001
    assert stats["median_annual"] > 0


def test_salary_confidence_uses_disclosed_pay_not_total_postings():
    postings = [posting() for _ in range(9)]
    postings.extend(posting(predicted="1") for _ in range(41))

    stats = compute_stats(postings, "USD")

    assert stats["posting_count"] == 50
    assert stats["disclosed_salary_count"] == 9
    assert stats["confidence"] == "High"
    assert stats["salary_confidence"] == "Low"


def test_salary_evidence_count_and_disclosure_rate_use_only_valid_records():
    postings = [posting() for _ in range(10)]
    postings.extend({"salary_min": None, "salary_max": None} for _ in range(39))

    stats = compute_stats(postings, "USD")

    assert stats["posting_count"] == 49
    assert stats["disclosed_salary_count"] == 10
    assert stats["disclosure_rate"] == round(10 / 49, 4)
    assert stats["salary_confidence"] == "Medium"


def test_salary_normalization_uses_local_currency_and_keeps_raw_period():
    postings = [
        {
            "salary_min": 800_000,
            "salary_max": 1_000_000,
            "salary_currency": None,
            "salary_is_predicted": "0",
            "salary_period": "year",
        },
        {
            "salary_min": 1_200_000,
            "salary_max": 1_600_000,
            "salary_currency": None,
            "salary_is_predicted": "0",
            "salary_period": "year",
        },
    ]
    original = [row.copy() for row in postings]

    stats = compute_stats(
        postings,
        "USD",
        default_source_currency="INR",
    )

    assert stats["disclosed_salary_count"] == 2
    assert 0 < stats["median_annual"] < 50_000
    assert postings == original
    assert all(row["salary_period"] == "year" for row in postings)


def test_non_finite_and_unsupported_currency_salaries_are_rejected():
    assert normalize_salary(posting(float("nan"), 100_000), "USD") is None
    assert normalize_salary(posting(100_000, 120_000, currency="XYZ"), "USD") is None


def test_mixed_currency_and_monthly_salaries_normalize_to_annual_target_currency():
    postings = [
        {
            "salary_min": 100_000,
            "salary_max": 120_000,
            "salary_currency": "USD",
            "salary_period": "year",
            "salary_is_predicted": "0",
        },
        {
            "salary_min": 120_000,
            "salary_max": 130_000,
            "salary_currency": "INR",
            "salary_period": "month",
            "salary_is_predicted": "0",
        },
        {
            "salary_min": 150_000,
            "salary_max": 170_000,
            "salary_currency": "INR",
            "salary_period": "year",
            "salary_is_predicted": "1",
        },
    ]

    stats = compute_stats(postings, "INR")

    assert stats["salary_currency"] == "INR"
    assert stats["disclosed_salary_count"] == 2
    assert stats["median_annual"] == 5_315_000


def test_recency_counts_only_valid_non_future_created_dates():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    postings = [
        {"created": (now - timedelta(days=5)).isoformat()},
        {"created": (now - timedelta(days=40)).isoformat()},
        {"created": "not-a-date"},
        {"created": (now + timedelta(days=1)).isoformat()},
    ]

    stats = compute_stats(postings, "USD", now_utc=now)

    assert stats["dated_posting_count"] == 2
    assert stats["postings_last_30_days"] == 1
    assert stats["most_recent_posting_days_ago"] == 5


def test_postgres_variant_is_merged():
    assert canonical_skill("Postgres") == "PostgreSQL"
    assert canonical_skill("PostgreSQL") == "PostgreSQL"


def test_skills_are_counted_once_per_posting():
    postings = [
        {"title": "PostgreSQL Engineer", "description": "Postgres and SQL"},
        {"title": "Database Engineer", "description": "PostgreSQL"},
    ]
    counts = merge_skill_batches([["Postgres"], ["PostgreSQL"]], postings)
    assert counts["PostgreSQL"] == 2


def test_case_variants_of_unknown_skill_are_merged():
    postings = [
        {"title": "Nurse", "description": "Provide Wound Care and wound care."},
    ]

    counts = merge_skill_batches([["Wound Care"], ["Wound care"]], postings)

    assert counts == {"Wound Care": 1}


def test_skill_matching_does_not_count_substrings_in_other_skills():
    postings = [
        {"title": "", "description": "NoSQL and JavaScript"},
        {"title": "", "description": "SQL and Java"},
    ]

    counts = merge_skill_batches([["SQL", "Java"]], postings)

    assert counts == {"SQL": 1, "Java": 1}


def test_target_currency_follows_supported_country_and_explicit_hint():
    assert target_currency("gb") == "GBP"
    assert target_currency("fr") == "EUR"
    assert target_currency("gb", "remote USD") == "USD"


def test_generic_llm_terms_are_not_reported_as_skills():
    postings = [
        {"title": "Engineer", "description": "Python experience and strong team player"},
        {"title": "Engineer", "description": "Team experience using Python"},
    ]

    counts = merge_skill_batches([["experience", "team", "team player", "Python"]], postings)

    assert counts == {"Python": 2}


def test_skill_frequency_analysis_calculates_count_and_percentage_once():
    result = skill_frequency_analysis({"Python": 3, "SQL": 1}, 4)

    assert result == [
        {"skill_name": "Python", "posting_count": 3, "percentage": 75.0},
        {"skill_name": "SQL", "posting_count": 1, "percentage": 25.0},
    ]
