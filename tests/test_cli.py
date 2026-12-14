"""Tests that the CLI handles repeated interrupts on one graph thread."""

import sys
from types import SimpleNamespace

from langgraph.types import Command
import pytest

from talent_scout import cli


@pytest.mark.parametrize(
    "argv",
    [
        ["talent_scout"],
        ["talent_scout", "Nurse"],
        ["talent_scout", "", "  "],
    ],
)
def test_cli_rejects_empty_or_incomplete_input_without_building_graph(monkeypatch, capsys, argv):
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(cli, "build_graph", lambda: pytest.fail("Graph should not run"))

    assert cli.main() == 2
    assert "provide both a non-empty role and location" in capsys.readouterr().err


def test_cli_verbose_prints_node_trace_and_friendly_network_warning(monkeypatch, capsys):
    class FakeApp:
        def invoke(self, _value, _config):
            return {
                "raw_posting_count": 0,
                "deduplicated_posting_count": 0,
                "computed_stats": {"posting_count": 0},
                "brief_source": "fallback_template",
                "fetch_warnings": [
                    "Adzuna timed out after retries.",
                    "Skill extraction failed after Groq rate-limit retries.",
                ],
                "trace": ["intake: request received", "clarity_check: request clear"],
            }

    monkeypatch.setattr(cli, "build_graph", FakeApp)
    monkeypatch.setattr(cli, "load_dotenv", lambda **_kwargs: None)
    monkeypatch.setattr(cli, "log_credential_status", lambda: None)
    for key in ("GROQ_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        monkeypatch.setenv(key, "present-for-test")
    monkeypatch.setattr(
        sys,
        "argv",
        ["talent_scout", "  data analyst  ", "  Bangalore  ", "--verbose"],
    )

    assert cli.main() == 0
    captured = capsys.readouterr()
    assert "[intake] role='data analyst', location='Bangalore'" in captured.out
    assert "Node trace:" in captured.out
    assert "intake: request received" in captured.out
    assert "Network warning: job postings could not be fetched reliably" in captured.err
    assert "AI warning: LLM analysis did not complete cleanly" in captured.err


def test_cli_does_not_call_groq_tool_planning_rate_limit_a_network_failure(capsys):
    cli._report_degraded_run(
        {
            "fetch_warnings": [
                "Groq rate limit persisted during tool planning; direct Adzuna call used."
            ]
        },
        [],
    )

    captured = capsys.readouterr()
    assert "Network warning:" not in captured.err
    assert "AI warning: LLM analysis did not complete cleanly" in captured.err


def test_cli_missing_keys_are_named_without_printing_values(monkeypatch, capsys):
    class FakeApp:
        def invoke(self, _value, _config):
            return {
                "raw_posting_count": 0,
                "deduplicated_posting_count": 0,
                "computed_stats": {"posting_count": 0},
                "brief_source": "fallback_template",
                "fetch_warnings": [],
                "trace": [],
            }

    monkeypatch.setattr(cli, "build_graph", FakeApp)
    monkeypatch.setattr(cli, "load_dotenv", lambda **_kwargs: None)
    monkeypatch.setattr(cli, "log_credential_status", lambda: None)
    for key in ("GROQ_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(sys, "argv", ["talent_scout", "Data Analyst", "Bangalore"])

    assert cli.main() == 0
    error = capsys.readouterr().err
    assert "missing GROQ_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY" in error
    assert "fallback behavior" in error


def test_cli_ends_cleanly_when_clarification_input_is_closed(monkeypatch, capsys):
    class FakeApp:
        def invoke(self, _value, _config):
            return {"__interrupt__": [SimpleNamespace(value={"questions": ["Which role?"]})]}

    monkeypatch.setattr(cli, "build_graph", lambda: FakeApp())
    monkeypatch.setattr(cli, "load_dotenv", lambda **_kwargs: None)
    monkeypatch.setattr(cli, "log_credential_status", lambda: None)
    monkeypatch.setattr(sys, "argv", ["talent_scout", "Developer", "India"])
    monkeypatch.setattr("builtins.input", lambda _prompt: (_ for _ in ()).throw(EOFError()))

    assert cli.main() == 2
    assert "Rerun the command in an interactive terminal" in capsys.readouterr().err


def test_cli_resumes_second_clarification_pause_on_same_thread(monkeypatch, capsys):
    class FakeApp:
        def __init__(self):
            self.configs = []
            self.commands = []
            self.calls = 0

        def invoke(self, value, config):
            self.calls += 1
            self.configs.append(config)
            if self.calls == 1:
                return {"__interrupt__": [SimpleNamespace(value={"questions": ["Role?", "Location?"]})]}
            if self.calls == 2:
                self.commands.append(value)
                return {
                    "__interrupt__": [
                        SimpleNamespace(value={
                            "questions": ["Role?", "Location?"],
                            "message": "One answer is still vague. Please be specific; you can answer once more.",
                        })
                    ]
                }
            self.commands.append(value)
            return {}

    app = FakeApp()
    monkeypatch.setattr(cli, "build_graph", lambda: app)
    monkeypatch.setattr(cli, "load_dotenv", lambda **_kwargs: None)
    monkeypatch.setattr(sys, "argv", ["talent_scout", "Engineer", "Texas", "--thread-id", "repeat-pause"])
    answers = iter(["anything", "anything", "Software engineer", "Austin"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))

    assert cli.main() == 0
    assert app.calls == 3
    assert app.configs[0] == app.configs[1] == app.configs[2]
    assert app.configs[0]["configurable"]["thread_id"] == "repeat-pause"
    assert app.commands[0].resume == {"answers": {"q1": "anything", "q2": "anything"}}
    assert app.commands[1].resume == {"answers": {"q1": "Software engineer", "q2": "Austin"}}
    assert "One answer is still vague" in capsys.readouterr().out
