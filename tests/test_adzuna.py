"""Tests for sanitized Adzuna HTTP error reporting."""

import httpx
import pytest

from talent_scout.tools import adzuna
from talent_scout.graph import write_brief_placeholder


def test_adzuna_reports_http_status_without_credentials(monkeypatch):
    class FakeClient:
        captured_params = {}

        def __init__(self, timeout):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def get(self, url, params):
            self.captured_params.update(params)
            request = httpx.Request("GET", url)
            return httpx.Response(
                401,
                json={
                    "exception": "AUTH_FAIL",
                    "display": "Authorisation failed",
                },
                request=request,
            )

    monkeypatch.setenv("ADZUNA_APP_ID", "  'test-app-id'  ")
    monkeypatch.setenv("ADZUNA_APP_KEY", '"test-app-key" ')
    monkeypatch.setattr(adzuna.httpx, "Client", FakeClient)

    with pytest.raises(adzuna.AdzunaAuthenticationError, match=adzuna.AUTH_ERROR):
        adzuna.adzuna_search.invoke({
            "keywords": "Data Analyst",
            "location": "Bangalore",
            "country": "in",
            "results_per_page": 5,
            "page": 1,
        })

    assert FakeClient.captured_params["app_id"] == "test-app-id"
    assert FakeClient.captured_params["app_key"] == "test-app-key"
    assert set(FakeClient.captured_params).issuperset({"app_id", "app_key"})


def test_401_message_is_preserved_in_fallback_run_notes():
    state = {
        "role": "Data Analyst",
        "location": "Bangalore",
        "country": "in",
        "details": "",
        "postings": [],
        "broaden_attempts": 0,
        "questions": [],
        "answers": {},
        "assumptions": [],
        "fetch_warnings": [adzuna.AUTH_ERROR],
        "computed_stats": {
            "posting_count": 0,
            "salary_currency": "INR",
            "median_annual": 0,
            "middle_50_low": 0,
            "middle_50_high": 0,
            "disclosure_rate": 0,
            "disclosed_salary_count": 0,
            "top_skills": {},
            "top_employers": [],
        },
    }

    result = write_brief_placeholder(state)

    assert result["brief_source"] == "fallback_template"
    assert adzuna.AUTH_ERROR in result["brief"]["run_notes"]["assumptions"]


def test_adzuna_429_retries_then_returns_a_clear_warning(monkeypatch):
    class RateLimitedClient:
        calls = 0

        def __init__(self, timeout):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def get(self, url, params):
            type(self).calls += 1
            return httpx.Response(429, request=httpx.Request("GET", url))

    monkeypatch.setenv("ADZUNA_APP_ID", "test-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-app-key")
    monkeypatch.setattr(adzuna.httpx, "Client", RateLimitedClient)
    sleeps = []
    monkeypatch.setattr(adzuna.time, "sleep", sleeps.append)

    result = adzuna.adzuna_search.invoke({
        "keywords": "Niche role",
        "location": "Small town",
        "country": "in",
        "results_per_page": 5,
        "page": 1,
    })

    assert result["postings"] == []
    assert "persisted after retries" in result["warning"]
    assert sleeps == [1, 2, 4]
    assert RateLimitedClient.calls == 4


def test_adzuna_timeout_retries_then_returns_a_clear_warning(monkeypatch):
    class TimeoutClient:
        calls = 0

        def __init__(self, timeout):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def get(self, url, params):
            type(self).calls += 1
            raise httpx.ReadTimeout("mocked timeout")

    monkeypatch.setenv("ADZUNA_APP_ID", "test-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-app-key")
    monkeypatch.setattr(adzuna.httpx, "Client", TimeoutClient)
    sleeps = []
    monkeypatch.setattr(adzuna.time, "sleep", sleeps.append)

    result = adzuna.adzuna_search.invoke({
        "keywords": "Data Analyst",
        "location": "Bangalore",
        "country": "in",
        "results_per_page": 5,
        "page": 1,
    })

    assert result["postings"] == []
    assert result["warning"] == "Adzuna timed out after retries."
    assert sleeps == [1, 2, 4]
    assert TimeoutClient.calls == 4


def test_adzuna_500_retries_then_returns_a_clear_warning(monkeypatch):
    class ServerErrorClient:
        calls = 0

        def __init__(self, timeout):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def get(self, url, params):
            type(self).calls += 1
            return httpx.Response(500, request=httpx.Request("GET", url))

    monkeypatch.setenv("ADZUNA_APP_ID", "test-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-app-key")
    monkeypatch.setattr(adzuna.httpx, "Client", ServerErrorClient)
    sleeps = []
    monkeypatch.setattr(adzuna.time, "sleep", sleeps.append)

    result = adzuna.adzuna_search.invoke({
        "keywords": "Niche role",
        "location": "Small town",
        "country": "fr",
        "results_per_page": 5,
        "page": 1,
    })

    assert result["postings"] == []
    assert result["warning"] == "Adzuna server error persisted (HTTP 500)."
    assert sleeps == [1, 2, 4]
    assert ServerErrorClient.calls == 4
    fallback = write_brief_placeholder(
        {
            "role": "Blacksmith",
            "location": "Paris",
            "country": "fr",
            "details": "",
            "questions": [],
            "answers": {},
            "assumptions": [],
            "broaden_attempts": 0,
            "fetch_warnings": [result["warning"]],
            "computed_stats": {
                "posting_count": 0,
                "salary_currency": "EUR",
                "median_annual": 0,
                "middle_50_low": 0,
                "middle_50_high": 0,
                "disclosure_rate": 0,
                "disclosed_salary_count": 0,
                "salary_confidence": "Low",
                "top_skills": {},
                "top_employers": [],
            },
        }
    )
    assert fallback["brief_source"] == "fallback_template"
    assert result["warning"] in fallback["brief"]["run_notes"]["assumptions"]


@pytest.mark.parametrize("country", ["gb", "fr"])
def test_adzuna_uses_requested_european_country_endpoint(monkeypatch, country):
    class CountryClient:
        requested_url = ""

        def __init__(self, timeout):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def get(self, url, params):
            type(self).requested_url = url
            return httpx.Response(
                200,
                json={"results": []},
                request=httpx.Request("GET", url),
            )

    monkeypatch.setenv("ADZUNA_APP_ID", "test-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-app-key")
    monkeypatch.setattr(adzuna.httpx, "Client", CountryClient)

    result = adzuna.adzuna_search.invoke({
        "keywords": "Data Scientist",
        "location": "London" if country == "gb" else "Paris",
        "country": country,
        "results_per_page": 5,
        "page": 1,
    })

    assert result == {"postings": [], "warning": ""}
    assert f"/{country}/search/1" in CountryClient.requested_url
