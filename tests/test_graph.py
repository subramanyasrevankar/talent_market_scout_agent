"""Tests for LangGraph routing, tool input, and interrupt resume."""

from types import SimpleNamespace

from langgraph.types import Command

from talent_scout.llm import reset_usage_metrics
from talent_scout.graph import (
    MIN_POSTINGS,
    _vague,
    broaden_search,
    build_graph,
    clarify_request,
    clarify_or_skip,
    enough_postings_or_broaden,
    fetch_postings,
    intake_request,
    normalize_role_title,
    plan_search,
)
from talent_scout.tools.adzuna import adzuna_search


def test_broadening_routes_until_two_attempts():
    assert enough_postings_or_broaden({"postings": [], "broaden_attempts": 0}) == "broaden"
    assert enough_postings_or_broaden({"postings": [], "broaden_attempts": 2}) == "analyse"
    assert enough_postings_or_broaden({"postings": [{}] * MIN_POSTINGS, "broaden_attempts": 0}) == "analyse"


def test_anything_is_treated_as_a_vague_answer():
    assert _vague("anything")
    assert _vague("idk")
    assert _vague("I don't know")


def test_intake_corrects_a_close_role_typo_and_records_the_assumption():
    assert normalize_role_title("Engineer") == ("Engineer", None)
    assert normalize_role_title("Sofware Enginer") == (
        "Software Engineer",
        "Corrected likely role typo 'Sofware Enginer' to 'Software Engineer'.",
    )
    intake = intake_request(
        {
            "role": "  Sofware   Enginer ",
            "location": " Pune ",
            "assumptions": [],
            "trace": [],
        }
    )

    assert intake["role"] == "Software Engineer"
    assert intake["location"] == "Pune"
    assert intake["original_role"] == "Sofware Enginer"
    assert "Sofware Enginer" in intake["assumptions"][0]
    assert "Software Engineer" in intake["trace"][0]


def test_clarification_router_has_distinct_clear_and_ambiguous_paths():
    assert clarify_or_skip({"questions": []}) == "planning"
    assert clarify_or_skip({"questions": ["Which role do you mean?"]}) == "clarification"


def test_clarification_questions_use_the_requested_role_and_region():
    update = clarify_request({"role": "Manager", "location": "California", "trace": []})

    assert "manager" in update["questions"][0].lower()
    assert "California" in update["questions"][1]
    assert "Texas" not in update["questions"][1]


def test_planning_maps_role_and_city_answers_to_their_own_fields():
    plan = plan_search(
        {
            "role": "Engineer",
            "location": "Texas",
            "details": "",
            "questions": [
                "Which specific type of engineer or role do you mean?",
                "Which city or should 'Texas' mean the whole state?",
            ],
            "answers": {
                "q1": "Software engineer",
                "q2": "Austin, Texas",
            },
            "trace": [],
        }
    )

    assert plan["role"] == "Software engineer"
    assert plan["location"] == "Austin, Texas"
    assert plan["search_queries"] == ["Software engineer"]
    assert plan["search_location"] == "Austin, Texas"
    assert plan["trace"][0].startswith("plan:")


def test_planning_keeps_original_typo_for_first_search_attempt():
    plan = plan_search(
        {
            "role": "Software Engineer",
            "original_role": "Sofware Enginer",
            "location": "Pune",
            "details": "",
            "questions": [],
            "answers": {},
            "trace": [],
        }
    )

    assert plan["role"] == "Software Engineer"
    assert plan["search_queries"] == ["Sofware Enginer"]


def test_corrected_title_is_used_as_a_broadened_search(monkeypatch):
    class Model:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            return SimpleNamespace(tool_calls=[])

    captured = []
    monkeypatch.setattr("talent_scout.graph.get_model", Model)
    monkeypatch.setattr(
        "talent_scout.graph.adzuna_search",
        SimpleNamespace(invoke=lambda args: captured.append(args) or {"postings": [], "warning": ""}),
    )

    fetch_postings(
        {
            "role": "Software Engineer",
            "location": "Pune",
            "country": "in",
            "search_queries": ["Sofware Enginer", "Software Engineer"],
            "search_location": "Pune",
            "target_postings": 50,
            "broaden_attempts": 1,
            "postings": [],
            "fetch_warnings": [],
            "trace": [],
        }
    )

    assert captured[0]["keywords"] == "Software Engineer"


def test_broaden_search_increments_attempt(monkeypatch):
    state = {"role": "Data Analyst", "search_location": "Bangalore", "broaden_attempts": 0, "search_queries": ["Data Analyst"]}
    update = broaden_search(state)
    assert update["broaden_attempts"] == 1
    assert len(update["search_queries"]) > 1


def test_broadening_adds_the_corrected_role_after_a_typo_search():
    update = broaden_search(
        {
            "role": "Software Engineer",
            "search_location": "Pune",
            "broaden_attempts": 0,
            "search_queries": ["Sofware Enginer"],
            "fetch_warnings": [],
            "trace": [],
        }
    )

    assert update["search_queries"][:2] == ["Sofware Enginer", "Software Engineer"]


def test_groq_429_tool_planning_uses_direct_adzuna_without_retries(monkeypatch):
    class RateLimitedBoundModel:
        calls = 0

        def invoke(self, _messages):
            type(self).calls += 1
            raise RuntimeError("429 Too Many Requests")

    class Model:
        def bind_tools(self, _tools):
            return RateLimitedBoundModel()

    sleeps = []
    fetch_args = []
    reset_usage_metrics()
    monkeypatch.setattr("talent_scout.graph.get_model", lambda: Model())
    monkeypatch.setattr("talent_scout.llm.time.sleep", sleeps.append)
    monkeypatch.setattr(
        "talent_scout.graph.adzuna_search",
        SimpleNamespace(invoke=lambda args: fetch_args.append(args) or {"postings": [], "warning": ""}),
    )

    result = fetch_postings(
        {
            "role": "Data Scientist",
            "location": "London",
            "country": "gb",
            "search_queries": ["Data Scientist"],
            "search_location": "London",
            "target_postings": 50,
            "broaden_attempts": 0,
            "postings": [],
            "fetch_warnings": [],
            "trace": [],
        }
    )

    assert RateLimitedBoundModel.calls == 1
    assert sleeps == []
    assert fetch_args[0]["country"] == "gb"
    assert "Groq rate limit persisted" in result["fetch_warnings"][0]
    assert "direct Adzuna tool invocation used" in result["trace"][0]


def test_llm_tool_arguments_cannot_change_requested_market(monkeypatch):
    class ToolCallingModel:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            return SimpleNamespace(
                tool_calls=[
                    {
                        "args": {
                            "keywords": "wrong role",
                            "location": "Chicago",
                            "country": "us",
                            "results_per_page": 1,
                            "page": 3,
                        }
                    }
                ]
            )

    captured = []
    monkeypatch.setattr("talent_scout.graph.get_model", ToolCallingModel)
    monkeypatch.setattr(
        "talent_scout.graph.adzuna_search",
        SimpleNamespace(invoke=lambda args: captured.append(args) or {"postings": [], "warning": ""}),
    )

    result = fetch_postings(
        {
            "role": "Data Scientist",
            "location": "London",
            "country": "gb",
            "search_queries": ["Data Scientist"],
            "search_location": "London",
            "target_postings": 50,
            "broaden_attempts": 0,
            "postings": [],
            "fetch_warnings": [],
            "trace": [],
        }
    )

    assert captured == [{
        "keywords": "Data Scientist",
        "location": "London",
        "country": "gb",
        "results_per_page": 50,
        "page": 1,
    }]
    assert result["trace"][0] == "fetch: Groq tool call used: adzuna_search"


def test_ambiguous_pause_resumes_on_same_thread(monkeypatch):
    app = build_graph()
    config = {"configurable": {"thread_id": "pause-test-thread"}}
    initial = {
        "role": "Engineer",
        "location": "Texas",
        "details": "",
        "country": "us",
        "questions": [],
        "answers": {},
        "clarification_attempts": 0,
        "assumptions": [],
        "postings": [],
        "broaden_attempts": 0,
        "fetch_warnings": [],
        "trace": [],
    }

    paused = app.invoke(initial, config)
    assert "__interrupt__" in paused

    monkeypatch.setattr("talent_scout.graph.get_model", lambda: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("talent_scout.graph.get_skills_model", lambda: (_ for _ in ()).throw(RuntimeError("mocked")))
    fetch_arguments = []
    monkeypatch.setattr(
        "talent_scout.graph.adzuna_search",
        SimpleNamespace(
            invoke=lambda args: fetch_arguments.append(args)
            or {"postings": [], "warning": "mocked Adzuna"}
        ),
    )
    resumed = app.invoke(
        Command(resume={"answers": {"q1": "Software engineer", "q2": "Austin"}}),
        config,
    )
    assert resumed["brief"]["run_notes"]["postings_analyzed"] == 0
    assert any(event.startswith("pause:") for event in resumed["trace"])
    assert fetch_arguments[0]["keywords"] == "Software engineer"
    assert fetch_arguments[0]["location"] == "Austin"


def test_niche_request_refetches_at_most_twice_then_continues(monkeypatch):
    app = build_graph()
    fetches = []
    monkeypatch.setattr("talent_scout.graph.get_model", lambda: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("talent_scout.graph.get_skills_model", lambda: (_ for _ in ()).throw(RuntimeError("mocked")))

    def no_results(arguments):
        fetches.append(arguments)
        return {"postings": [], "warning": ""}

    monkeypatch.setattr(
        "talent_scout.graph.adzuna_search",
        SimpleNamespace(invoke=no_results),
    )
    result = app.invoke(
        {
            "role": "Quantum Firmware Engineer",
            "location": "Kumta",
            "details": "",
            "country": "in",
            "questions": [],
            "answers": {},
            "clarification_attempts": 0,
            "assumptions": [],
            "postings": [],
            "broaden_attempts": 0,
            "fetch_warnings": [],
            "trace": [],
        },
        {"configurable": {"thread_id": "niche-retry-test"}},
    )

    assert len(fetches) == 3
    assert result["broaden_attempts"] == 2
    assert result["brief_source"] == "deterministic_empty_result"
    assert any("Search broadened after attempt 2" in note for note in result["brief"]["run_notes"]["assumptions"])
    assert any("exhausted the maximum of 2 broadening retries" in note for note in result["brief"]["run_notes"]["assumptions"])
    assert any(event.startswith("broaden:") for event in result["trace"])
    assert any(event.startswith("fetch:") for event in result["trace"])
    assert any(event.startswith("analyse:") for event in result["trace"])
    assert any(event.startswith("brief:") for event in result["trace"])


def test_vague_answer_is_reasked_once_then_specific_answer_resumes(monkeypatch):
    app = build_graph()
    config = {"configurable": {"thread_id": "vague-answer-test"}}
    initial = {
        "role": "Engineer",
        "location": "Texas",
        "details": "",
        "country": "us",
        "questions": [],
        "answers": {},
        "clarification_attempts": 0,
        "assumptions": [],
        "postings": [],
        "broaden_attempts": 0,
        "fetch_warnings": [],
        "trace": [],
    }
    paused = app.invoke(initial, config)
    reasked = app.invoke(Command(resume={"answers": {"q1": "anything", "q2": "anything"}}), config)
    assert "__interrupt__" in paused
    assert "__interrupt__" in reasked
    assert "One answer is still vague" in reasked["__interrupt__"][0].value["message"]

    monkeypatch.setattr("talent_scout.graph.get_model", lambda: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("talent_scout.graph.get_skills_model", lambda: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr(
        "talent_scout.graph.adzuna_search",
        SimpleNamespace(invoke=lambda _arguments: {"postings": [], "warning": ""}),
    )
    resumed = app.invoke(Command(resume={"answers": {"q1": "Software engineer", "q2": "Austin"}}), config)

    assert resumed["brief"]["run_notes"]["answers"] == {
        "q1": "Software engineer",
        "q2": "Austin",
    }


def test_idk_is_reasked_once_then_proceeds_with_a_stated_assumption(monkeypatch):
    app = build_graph()
    config = {"configurable": {"thread_id": "idk-answer-test"}}
    initial = {
        "role": "Engineer",
        "location": "Texas",
        "details": "",
        "country": "us",
        "questions": [],
        "answers": {},
        "clarification_attempts": 0,
        "assumptions": [],
        "postings": [],
        "broaden_attempts": 0,
        "fetch_warnings": [],
        "trace": [],
    }

    paused = app.invoke(initial, config)
    reasked = app.invoke(Command(resume={"answers": {"q1": "idk", "q2": "idk"}}), config)
    assert "__interrupt__" in paused
    assert "__interrupt__" in reasked

    monkeypatch.setattr("talent_scout.graph.get_model", lambda: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr("talent_scout.graph.get_skills_model", lambda: (_ for _ in ()).throw(RuntimeError("mocked")))
    monkeypatch.setattr(
        "talent_scout.graph.adzuna_search",
        SimpleNamespace(invoke=lambda _arguments: {"postings": [], "warning": ""}),
    )
    resumed = app.invoke(Command(resume={"answers": {"q1": "idk", "q2": "idk"}}), config)

    assert "__interrupt__" not in resumed
    assert any("stayed vague: 'idk'" in note for note in resumed["brief"]["run_notes"]["assumptions"])
