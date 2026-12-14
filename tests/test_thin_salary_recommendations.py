"""Regression tests for thin-salary recommendation qualification."""

import pytest

from talent_scout.analysis import compute_stats
from talent_scout.brief import fallback_brief, render_markdown


def _make_posting(idx: int, salary_min=None, salary_max=None, predicted="0"):
    p = {
        "id": str(idx),
        "title": "Software Engineer",
        "company": {"display_name": f"Co{idx % 5}"},
        "location": {"display_name": "Austin, TX"},
        "description": "Python SQL AWS",
        "created": "2026-12-01T00:00:00Z",
    }
    if salary_min is not None:
        p["salary_min"] = salary_min
    if salary_max is not None:
        p["salary_max"] = salary_max
    p["salary_is_predicted"] = predicted
    return p


@pytest.mark.parametrize("disclosed_n,expect_directional", [
    (0, False),
    (1, True),
    (4, True),
    (9, True),
    (10, False),
    (30, False),
])
def test_thin_salary_recommendation_qualification(disclosed_n, expect_directional):
    total = max(35, disclosed_n)
    postings = [
        _make_posting(i, 100000 + i * 1000, 120000 + i * 1000) if i < disclosed_n else _make_posting(i)
        for i in range(total)
    ]
    stats = compute_stats(postings, "USD")
    brief = fallback_brief(
        stats,
        {"role": "Software Engineer", "location": "Austin", "questions": [], "answers": {}, "assumptions": []},
    )
    band = brief.recommendations[0].salary_band
    md = render_markdown(brief)
    if disclosed_n == 0:
        assert "Undisclosed" in band
    elif expect_directional:
        assert "directional" in band.lower()
        assert f"{disclosed_n} " in band
        assert "directional" in md.lower()
    else:
        assert "directional" not in band.lower()
        assert "USD" in band


def test_missing_and_invalid_salaries_excluded():
    postings = [
        _make_posting(1, 0, 100000),          # min == 0 -> excluded
        _make_posting(2, 120000, 100000),     # min > max -> excluded
        _make_posting(3, 100000, 120000, "1"),  # predicted -> excluded
        _make_posting(4, 150000, 170000, "0"),  # valid
    ]
    stats = compute_stats(postings, "USD")
    assert stats["disclosed_salary_count"] == 1
    brief = fallback_brief(stats, {"role": "Software Engineer", "location": "Austin"})
    assert "directional (1 posting):" in brief.recommendations[0].salary_band
