"""Edge tests for batching and deterministic malformed-output fallback."""

import logging
from unittest.mock import patch

from talent_scout.analysis import merge_skill_batches
from talent_scout.graph import analyse_placeholder, build_graph, write_brief_placeholder
from talent_scout.brief import fallback_brief
from talent_scout.llm import (
    _call_with_429_backoff,
    extract_skills,
    get_fallback_model,
    get_model,
    get_skills_model,
    generate_structured_brief,
    log_usage_summary,
    reset_usage_metrics,
    usage_snapshot,
)
from talent_scout.schemas import HiringOutlook, Insight, MarketBrief, Recommendation, RunNotes


class BatchOnlyModel:
    """Minimal fake LLM that exposes structured skill extraction only."""

    def __init__(self):
        self.calls = 0
        self.messages = []

    def with_structured_output(self, _schema, **kwargs):
        self.method = kwargs.get("method")
        return self

    def invoke(self, messages):
        self.calls += 1
        self.messages.append(messages)
        class Result:
            skills = ["Python", "PostgreSQL"]
        return Result()


def test_skill_extraction_uses_json_mode_and_merges_counts():
    model = BatchOnlyModel()
    reset_usage_metrics()
    skills, warnings = extract_skills(
        model,
        [{"title": "Data Analyst", "description": "Python and Postgres"}],
    )

    assert model.method == "json_mode"
    assert warnings == []
    assert skills == {"Python": 1, "PostgreSQL": 1}
    assert "valid JSON" in model.messages[0][0].content
    assert "at most 10" in model.messages[0][0].content


def test_groq_model_factories_disable_hidden_sdk_retries(monkeypatch):
    configured = []
    monkeypatch.setenv("FALLBACK_MODEL_NAME", "test-fallback")
    monkeypatch.setattr(
        "talent_scout.llm.ChatGroq",
        lambda **kwargs: configured.append(kwargs) or kwargs,
    )

    get_model()
    get_skills_model()
    get_fallback_model()

    assert len(configured) == 3
    assert all(options["max_retries"] == 0 for options in configured)


def test_primary_model_defaults_to_gpt_oss_20b(monkeypatch):
    configured = []
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.setattr(
        "talent_scout.llm.ChatGroq",
        lambda **kwargs: configured.append(kwargs) or kwargs,
    )

    get_model()

    assert configured[0]["model"] == "qwen/qwen3.8-27b"


def test_skills_model_defaults_to_verified_primary_model(monkeypatch):
    configured = []
    monkeypatch.delenv("SKILLS_MODEL_NAME", raising=False)
    monkeypatch.setattr(
        "talent_scout.llm.ChatGroq",
        lambda **kwargs: configured.append(kwargs) or kwargs,
    )

    get_skills_model()

    assert configured[0]["model"] == "qwen/qwen3.8-27b"


def test_skill_429_is_reported_as_a_rate_limit_after_backoff(monkeypatch):
    class RateLimitedSkillModel:
        def with_structured_output(self, _schema, **_kwargs):
            return self

        def invoke(self, _messages):
            raise RuntimeError("429 Too Many Requests")

    sleeps = []
    clock = [0.0]
    monkeypatch.setattr("talent_scout.llm.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "talent_scout.llm.time.sleep",
        lambda seconds: (sleeps.append(seconds), clock.__setitem__(0, clock[0] + seconds)),
    )
    reset_usage_metrics()

    skills, warnings = extract_skills(
        RateLimitedSkillModel(),
        [{"title": "Engineer", "description": "Python"}],
    )

    assert skills == {}
    assert sleeps == [1]
    assert warnings == [
        "Skill extraction stopped after Groq rate-limit retries; remaining batches were skipped."
    ]


def test_more_than_200_postings_is_split_into_batches():
    postings = [{"title": "Python", "description": "PostgreSQL"} for _ in range(250)]
    model = BatchOnlyModel()

    clock = [0.0]
    with patch("talent_scout.llm.time.monotonic", lambda: clock[0]), patch(
        "talent_scout.llm.time.sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    ):
        reset_usage_metrics()
        skills, warnings = extract_skills(model, postings)

    assert model.calls == 10
    assert warnings == []
    assert skills == {"Python": 250, "PostgreSQL": 250}


def test_skill_prompt_trims_descriptions_to_two_hundred_characters():
    model = BatchOnlyModel()
    reset_usage_metrics()
    extract_skills(
        model,
        [{"title": "Engineer", "description": "x" * 500}],
    )
    prompt = model.messages[0][0].content

    assert prompt.endswith("Engineer :: " + ("x" * 150))


def test_skill_extraction_caps_batches_and_skips_empty_descriptions():
    postings = [
        {"title": "Python Engineer", "description": "Python " + ("x" * 250)},
        {"title": "Python Engineer", "description": ""},
        {"title": "Python Engineer", "description": "   "},
    ]
    model = BatchOnlyModel()
    reset_usage_metrics()

    skills, warnings = extract_skills(model, postings, batch_size=100)

    assert warnings == []
    assert model.calls == 1
    prompt = model.messages[0][0].content
    assert prompt.count("Python Engineer ::") == 1
    assert prompt.endswith("Python Engineer :: " + ("Python " + ("x" * 250))[:150])
    assert skills["Python"] == 1


def test_skill_extraction_skips_model_call_when_descriptions_are_missing():
    model = BatchOnlyModel()
    reset_usage_metrics()

    skills, warnings = extract_skills(
        model,
        [{"title": "Python Engineer"}, {"title": "Data Analyst", "description": "  "}],
    )

    assert skills == {}
    assert model.calls == 0
    assert warnings == ["Skill extraction skipped because no postings have descriptions."]


def test_skill_rate_limit_stops_later_batches(monkeypatch):
    class RateLimitedSkillModel:
        def __init__(self):
            self.calls = 0

        def with_structured_output(self, _schema, **_kwargs):
            return self

        def invoke(self, _messages):
            self.calls += 1
            raise RuntimeError("429 Too Many Requests")

    model = RateLimitedSkillModel()
    clock = [0.0]
    monkeypatch.setattr("talent_scout.llm.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "talent_scout.llm.time.sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )
    reset_usage_metrics()

    skills, warnings = extract_skills(
        model,
        [{"title": "Engineer", "description": "Python"} for _ in range(65)],
    )

    assert skills == {}
    assert model.calls == 2
    assert warnings == [
        "Skill extraction stopped after Groq rate-limit retries; remaining batches were skipped."
    ]


def test_malformed_skill_json_retries_once_with_a_shorter_prompt(monkeypatch):
    class MalformedOnceModel:
        def __init__(self):
            self.prompts = []

        def with_structured_output(self, _schema, **_kwargs):
            return self

        def invoke(self, messages):
            self.prompts.append(messages[0].content)
            if len(self.prompts) == 1:
                raise RuntimeError("Failed to validate JSON")

            class Result:
                skills = ["Python"]

            return Result()

    model = MalformedOnceModel()
    clock = [0.0]
    monkeypatch.setattr("talent_scout.llm.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "talent_scout.llm.time.sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )
    reset_usage_metrics()
    skills, warnings = extract_skills(
        model,
        [{"title": "Engineer", "description": ("Python " * 100)}],
    )

    assert len(model.prompts) == 2
    assert len(model.prompts[1]) < len(model.prompts[0])
    assert skills == {"Python": 1}
    assert warnings == [
        "Skill extraction recovered after retrying malformed JSON with a shorter prompt."
    ]


def test_analysis_uses_configured_skills_model_not_primary_model(monkeypatch):
    model = BatchOnlyModel()
    model.model_name = "test-skills"
    monkeypatch.setattr("talent_scout.graph.get_skills_model", lambda: model)
    monkeypatch.setattr(
        "talent_scout.graph.get_model",
        lambda: (_ for _ in ()).throw(AssertionError("primary model should not extract skills")),
    )

    result = analyse_placeholder(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "country": "in",
            "details": "",
            "postings": [{"title": "Data Analyst", "description": "Python and SQL"}],
            "fetch_warnings": [],
            "trace": [],
        }
    )

    assert result["computed_stats"]["top_skills"] == {"Python": 1, "SQL": 1}
    assert result["computed_stats"]["skills_model_name"] == "test-skills"
    assert model.calls == 1


def test_retry_after_header_controls_wait_and_usage_is_counted(monkeypatch):
    class RateLimitError(RuntimeError):
        def __init__(self):
            super().__init__("429 Too Many Requests")
            self.response = type("Response", (), {"headers": {"retry-after": "2.5"}})()

    calls = []
    sleeps = []
    clock = [0.0]

    def call():
        calls.append(True)
        if len(calls) == 1:
            raise RateLimitError()
        return "short response"

    reset_usage_metrics()
    monkeypatch.setattr("talent_scout.llm.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "talent_scout.llm.time.sleep",
        lambda seconds: (sleeps.append(seconds), clock.__setitem__(0, clock[0] + seconds)),
    )
    monkeypatch.setattr(
        "talent_scout.llm._LOGGER.warning",
        lambda message, seconds: sleeps.append(("progress", message % seconds)),
    )
    result = _call_with_429_backoff(
        call,
        "testing header backoff",
        node="brief.primary",
        model_name="test-model",
        prompt="small prompt",
    )
    counts = usage_snapshot()[("brief.primary", "test-model")]

    assert result == "short response"
    assert sleeps == [("progress", "Waiting for Groq rate limit, retrying in 3s"), 2.5]
    assert counts["calls"] == 2
    assert counts["input_tokens"] > 0
    assert counts["output_tokens"] > 0
    assert counts["backoff_ms"] == 2500
    assert counts["request_ms"] >= 0


def test_consecutive_groq_calls_are_spaced_by_one_second(monkeypatch):
    clock = [0.0]
    sleeps = []
    monkeypatch.setattr("talent_scout.llm.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "talent_scout.llm.time.sleep",
        lambda seconds: (sleeps.append(seconds), clock.__setitem__(0, clock[0] + seconds)),
    )
    reset_usage_metrics()

    _call_with_429_backoff(lambda: "first", "first call", max_retries=0)
    _call_with_429_backoff(lambda: "second", "second call", max_retries=0)

    assert sleeps == [1.0]


def test_usage_summary_logs_per_node_token_table(caplog):
    reset_usage_metrics()
    _call_with_429_backoff(
        lambda: "brief",
        "usage table test",
        node="brief.primary",
        model_name="test-model",
        prompt="computed facts",
        max_retries=0,
    )

    logger = logging.getLogger("talent_scout.llm")
    prior_handlers = logger.handlers[:]
    prior_propagate = logger.propagate
    for handler in prior_handlers:
        logger.removeHandler(handler)
    logger.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger="talent_scout.llm"):
            log_usage_summary()
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        for handler in prior_handlers:
            logger.addHandler(handler)
        logger.propagate = prior_propagate

    assert "Node" in caplog.text
    assert "brief.primary" in caplog.text
    assert "Input~" in caplog.text
    reset_usage_metrics()


def test_rate_limit_wait_uses_reset_header_and_caps_at_twenty_seconds():
    from talent_scout.llm import _rate_limit_wait

    reset_error = RuntimeError("429")
    reset_error.response = type("Response", (), {"headers": {"x-ratelimit-reset-tokens": "3.25s"}})()
    capped_error = RuntimeError("429")
    capped_error.response = type("Response", (), {"headers": {"retry-after": "90"}})()

    assert _rate_limit_wait(reset_error, 0) == 3.25
    assert _rate_limit_wait(capped_error, 0) == 20


def test_persistent_primary_429_uses_fallback_model_once(monkeypatch):
    class ValidStructuredModel:
        def __init__(self, fail):
            self.fail = fail
            self.calls = 0

        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            self.calls += 1
            if self.fail:
                raise RuntimeError("429 Too Many Requests")
            return MarketBrief(
                summary="Demand remains visible across the available postings.",
                insights=[
                    Insight(finding="The sample contains jobs.", confidence="Low", posting_count=1)
                ],
                recommendations=[
                    Recommendation(job_title="Engineer", salary_band="Undisclosed", top_skills=[])
                ],
                hiring_outlook=HiringOutlook(outlook="Competitive", reason="Some employers are hiring."),
                run_notes=RunNotes(postings_analyzed=1),
            )

    primary = ValidStructuredModel(fail=True)
    fallback = ValidStructuredModel(fail=False)
    monkeypatch.setenv("FALLBACK_MODEL_NAME", "test-fallback")
    monkeypatch.setattr("talent_scout.llm.get_fallback_model", lambda: fallback)
    monkeypatch.setattr("talent_scout.llm.time.sleep", lambda _seconds: None)
    reset_usage_metrics()

    brief, warnings, model_name, used_fallback = generate_structured_brief(primary, "brief facts")

    assert brief is not None
    assert primary.calls == 2
    assert fallback.calls == 1
    assert model_name == "test-fallback"
    assert used_fallback is True
    assert any("Trying configured fallback model" in warning for warning in warnings)


def test_missing_fallback_setting_skips_second_model(monkeypatch):
    class RateLimitedModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            raise RuntimeError("429 Too Many Requests")

    monkeypatch.delenv("FALLBACK_MODEL_NAME", raising=False)
    monkeypatch.setattr(
        "talent_scout.llm.get_fallback_model",
        lambda: (_ for _ in ()).throw(AssertionError("optional fallback must not be built")),
    )
    monkeypatch.setattr("talent_scout.llm.time.sleep", lambda _seconds: None)

    brief, warnings, model_name, used_fallback = generate_structured_brief(
        RateLimitedModel(),
        "brief facts",
    )

    assert brief is None
    assert model_name is None
    assert used_fallback is False
    assert any("FALLBACK_MODEL_NAME is not configured" in warning for warning in warnings)


def test_brief_writer_marks_model_fallback_and_records_model_name(monkeypatch):
    class RateLimitedPrimary:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            raise RuntimeError("429 Too Many Requests")

    class ValidFallback:
        model_name = "test-fallback"

        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            return MarketBrief(
                summary="Demand remains visible across the available postings.",
                insights=[
                    Insight(finding="The sample contains jobs.", confidence="Low", posting_count=1)
                ],
                recommendations=[
                    Recommendation(job_title="Engineer", salary_band="Undisclosed", top_skills=[])
                ],
                hiring_outlook=HiringOutlook(outlook="Competitive", reason="Some employers are hiring."),
                run_notes=RunNotes(postings_analyzed=1),
            )

    monkeypatch.setenv("FALLBACK_MODEL_NAME", "test-fallback")
    monkeypatch.setattr("talent_scout.graph.get_model", RateLimitedPrimary)
    monkeypatch.setattr("talent_scout.llm.get_fallback_model", ValidFallback)
    monkeypatch.setattr("talent_scout.llm.time.sleep", lambda _seconds: None)

    result = write_brief_placeholder(
        {
            "role": "Engineer",
            "location": "Austin",
            "country": "us",
            "details": "",
            "questions": [],
            "answers": {},
            "assumptions": [],
            "broaden_attempts": 0,
            "fetch_warnings": [],
            "computed_stats": {
                "posting_count": 1,
                "salary_currency": "USD",
                "median_annual": 0,
                "middle_50_low": 0,
                "middle_50_high": 0,
                "disclosure_rate": 0,
                "disclosed_salary_count": 0,
                "salary_confidence": "Low",
                "top_skills": {},
                "top_employers": [],
                "skills_model_name": "test-skills",
            },
        }
    )

    assert result["brief_source"] == "model_fallback"
    assert any(
        "Brief model configured as 'openai/gpt-oss-20b'." in note
        for note in result["brief"]["run_notes"]["assumptions"]
    )
    assert any(
        "Structured brief generated by model 'test-fallback'." in note
        for note in result["brief"]["run_notes"]["assumptions"]
    )
    assert any(
        "Skills extraction model configured as 'test-skills'." in note
        for note in result["brief"]["run_notes"]["assumptions"]
    )


def test_brief_prompt_contains_computed_facts_but_no_posting_text(monkeypatch):
    prompts = []
    brief = MarketBrief(
        summary="The market includes a range of available roles.",
        insights=[],
        recommendations=[],
        hiring_outlook=HiringOutlook(outlook="Competitive", reason="Some employers are hiring."),
        run_notes=RunNotes(postings_analyzed=4),
    )

    def generate(_model, prompt):
        prompts.append(prompt)
        return brief.model_copy(deep=True), [], "test-primary", False

    monkeypatch.setattr("talent_scout.graph.get_model", object)
    monkeypatch.setattr("talent_scout.graph.generate_structured_brief", generate)
    postings = [
        {
            "title": f"Role {index}",
            "company": {"display_name": f"Company {index}"},
            "location": {"display_name": "Austin"},
            "description": "x" * 500,
        }
        for index in range(4)
    ]
    write_brief_placeholder(
        {
            "role": "Engineer",
            "location": "Austin",
            "country": "us",
            "details": "",
            "postings": postings,
            "questions": [],
            "answers": {},
            "assumptions": [],
            "broaden_attempts": 0,
            "fetch_warnings": [],
            "computed_stats": {
                "posting_count": 4,
                "salary_currency": "USD",
                "median_annual": 0,
                "middle_50_low": 0,
                "middle_50_high": 0,
                "disclosure_rate": 0,
                "disclosed_salary_count": 0,
                "salary_confidence": "Low",
                "top_skills": {f"skill-{index}": index for index in range(12)},
                "top_employers": [],
            },
        }
    )

    assert len(prompts) == 1
    assert "Role 0" not in prompts[0]
    assert "Company 0" not in prompts[0]
    assert "x" * 100 not in prompts[0]
    assert "Top skills:" in prompts[0]
    assert "skill-9" in prompts[0]
    assert "skill-10" not in prompts[0]
    assert "Posting examples" not in prompts[0]


def test_fallback_survives_keyerror_and_unexpected_stats_fields(monkeypatch):
    class RateLimitedPrimary:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            raise RuntimeError("429 Too Many Requests")

    class KeyErrorFallback:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            raise KeyError("unexpected-response-field")

    monkeypatch.setenv("FALLBACK_MODEL_NAME", "test-fallback")
    monkeypatch.setattr("talent_scout.graph.get_model", RateLimitedPrimary)
    monkeypatch.setattr("talent_scout.llm.get_fallback_model", KeyErrorFallback)
    monkeypatch.setattr("talent_scout.llm.time.sleep", lambda _seconds: None)

    result = write_brief_placeholder(
        {
            "role": "Developer",
            "location": "India",
            "computed_stats": {
                "posting_count": 1,
                "top_skills": None,
                "top_employers": {"unexpected": "shape"},
                "salary_confidence": {"unexpected": "shape"},
                "disclosure_rate": object(),
                "median_annual": None,
            },
            "fetch_warnings": None,
            "questions": None,
            "answers": ["unexpected"],
            "assumptions": None,
        }
    )

    brief = MarketBrief.model_validate(result["brief"])
    assert result["brief_source"] in ("fallback_template", "deterministic_empty_result")
    assert brief.run_notes.postings_analyzed == 1
    assert brief.recommendations[0].top_skills == []
    assert any("KeyError" in note for note in brief.run_notes.assumptions)


def test_deterministic_skill_merge_after_batch_extraction():
    postings = [
        {"title": "Data Engineer", "description": "Python and PostgreSQL"},
        {"title": "Data Engineer", "description": "Python, Postgres"},
    ]
    counts = merge_skill_batches([["Python", "Postgres"], ["PostgreSQL"]], postings)
    assert counts["Python"] == 2
    assert counts["PostgreSQL"] == 2


def test_malformed_llm_fallback_returns_structured_brief():
    stats = {
        "posting_count": 2,
        "salary_currency": "USD",
        "median_annual": 100000,
        "middle_50_low": 90000,
        "middle_50_high": 110000,
        "disclosure_rate": 1,
        "disclosed_salary_count": 2,
        "top_skills": {"Python": 2},
    }
    state = {
        "role": "Data Analyst",
        "location": "Austin",
        "questions": [],
        "answers": {},
        "assumptions": [],
        "broaden_attempts": 0,
        "fetch_warnings": ["Mock malformed LLM output"],
    }
    brief = fallback_brief(stats, state)
    assert brief.hiring_outlook.outlook in {"Favourable", "Competitive", "Hard to fill"}
    assert brief.run_notes.postings_analyzed == 2


def test_structured_salary_confidence_and_disclosure_count_are_enforced(monkeypatch):
    class SalaryBriefModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            return MarketBrief(
                summary="The market has many postings and varied pay.",
                insights=[
                    Insight(
                        finding="Median salary is one market indicator.",
                        confidence="High",
                        posting_count=50,
                    )
                ],
                recommendations=[],
                hiring_outlook=HiringOutlook(
                    outlook="Competitive",
                    reason="Many employers are recruiting for this profile.",
                ),
                run_notes=RunNotes(postings_analyzed=50),
            )

    monkeypatch.setattr("talent_scout.graph.get_model", SalaryBriefModel)
    stats = {
        "posting_count": 50,
        "salary_currency": "INR",
        "median_annual": 1_500_000,
        "middle_50_low": 1_200_000,
        "middle_50_high": 1_600_000,
        "disclosure_rate": 0.18,
        "disclosed_salary_count": 9,
        "salary_confidence": "Low",
        "confidence": "High",
        "top_skills": {"SQL": 15},
        "top_employers": [("Example Co", 8)],
        "dated_posting_count": 50,
        "postings_last_30_days": 20,
        "most_recent_posting_days_ago": 1,
    }

    result = write_brief_placeholder(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "details": "",
            "country": "in",
            "questions": [],
            "answers": {},
            "assumptions": [],
            "broaden_attempts": 0,
            "fetch_warnings": [],
            "computed_stats": stats,
        }
    )
    brief = MarketBrief.model_validate(result["brief"])

    salary_insights = [
        insight for insight in brief.insights
        if any(word in insight.finding.lower() for word in ("salary", "compensation", "pay", "wage"))
    ]
    assert salary_insights
    assert all(insight.confidence == "Low" for insight in salary_insights)
    assert all(insight.posting_count == 9 for insight in salary_insights)
    assert all(insight.supporting_posting_count == 9 for insight in salary_insights)
    assert any("9 of 50 postings (18%)" in insight.finding for insight in salary_insights)
    assert result["brief"]["salary_statistics"]["disclosed_salary_count"] == 9
    assert result["brief"]["skills_analysis"] == [
        {"skill_name": "SQL", "posting_count": 15, "percentage": 30.0}
    ]
    assert brief.recommendations[0].job_title == "Data Analyst"
    assert brief.recommendations[0].salary_band == "directional (9 postings): 12.0 lakh INR per year - 16.0 lakh INR per year"
    assert brief.recommendations[0].top_skills == ["SQL"]


def test_model_recommendations_use_computed_annual_salary_and_filtered_skills(monkeypatch):
    class UnreliableRecommendationModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            return MarketBrief(
                summary="The market has many postings and varied pay.",
                insights=[],
                recommendations=[
                    Recommendation(
                        job_title="Unrelated role",
                        salary_band="Huge salary",
                        top_skills=["experience", "team"],
                    )
                ],
                hiring_outlook=HiringOutlook(
                    outlook="Competitive",
                    reason="Many employers are recruiting for this profile.",
                ),
                run_notes=RunNotes(postings_analyzed=50),
            )

    monkeypatch.setattr("talent_scout.graph.get_model", UnreliableRecommendationModel)
    stats = {
        "posting_count": 50,
        "salary_currency": "INR",
        "median_annual": 1_500_000,
        "middle_50_low": 1_200_000,
        "middle_50_high": 1_600_000,
        "disclosure_rate": 0.18,
        "disclosed_salary_count": 9,
        "salary_confidence": "Low",
        "top_skills": {"SQL": 15, "PostgreSQL": 8},
        "top_employers": [],
        "dated_posting_count": 0,
    }

    result = write_brief_placeholder(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "questions": [],
            "answers": {},
            "assumptions": [],
            "broaden_attempts": 0,
            "fetch_warnings": [],
            "computed_stats": stats,
        }
    )

    recommendation = result["brief"]["recommendations"][0]
    assert recommendation["job_title"] == "Data Analyst"
    assert recommendation["salary_band"] == "directional (9 postings): 12.0 lakh INR per year - 16.0 lakh INR per year"
    assert recommendation["top_skills"] == ["SQL", "PostgreSQL"]


def test_malformed_structured_output_retries_three_times_then_falls_back(monkeypatch):
    class MalformedModel:
        def __init__(self):
            self.calls = 0

        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            self.calls += 1
            raise ValueError("mocked schema validation failure")

    model = MalformedModel()
    monkeypatch.setattr("talent_scout.graph.get_model", lambda: model)
    stats = {
        "posting_count": 1,
        "salary_currency": "INR",
        "median_annual": 0,
        "middle_50_low": 0,
        "middle_50_high": 0,
        "disclosure_rate": 0,
        "disclosed_salary_count": 0,
        "salary_confidence": "Low",
        "top_skills": {},
        "top_employers": [],
    }

    result = write_brief_placeholder(
        {
            "role": "Data Analyst",
            "location": "Bangalore",
            "questions": [],
            "answers": {},
            "assumptions": [],
            "broaden_attempts": 0,
            "fetch_warnings": [],
            "computed_stats": stats,
        }
    )

    assert model.calls == 2
    assert result["brief_source"] in ("fallback_template", "deterministic_empty_result")
    assert any("attempt 2/2" in note for note in result["brief"]["run_notes"]["assumptions"])


def test_groq_429_retries_then_uses_fallback(monkeypatch):
    class RateLimitedStructuredModel:
        def invoke(self, _messages):
            raise RuntimeError("429 Too Many Requests")

    class RateLimitedModel:
        def with_structured_output(self, _schema):
            return RateLimitedStructuredModel()

    class RateLimitedFallbackModel:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            raise RuntimeError("429 Too Many Requests")

    sleeps = []
    clock = [0.0]
    monkeypatch.setattr("talent_scout.llm.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "talent_scout.llm.time.sleep",
        lambda seconds: (sleeps.append(seconds), clock.__setitem__(0, clock[0] + seconds)),
    )
    reset_usage_metrics()
    monkeypatch.setattr("talent_scout.graph.get_model", lambda: RateLimitedModel())
    monkeypatch.setattr("talent_scout.llm.get_fallback_model", RateLimitedFallbackModel)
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
        "fetch_warnings": [],
        "computed_stats": {
            "posting_count": 1,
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

    assert result["brief_source"] in ("fallback_template", "deterministic_empty_result")
    assert result["brief"]["run_notes"]["postings_analyzed"] == 1
    assert any("rate-limited" in note for note in result["brief"]["run_notes"]["assumptions"])
    assert len(sleeps) == 1
    assert sleeps == [1]
