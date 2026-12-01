"""Optional reasoning control: llm.call sends it only when asked, it is logged per attempt, reported, and shown.

No real model is contacted (rule 13): litellm.completion is stubbed for llm.call, llm.call is mocked above it.
"""

import json
from pathlib import Path
from typing import Any

import litellm
import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from soa import agent, llm
from soa.cli import app
from soa.eval import REASONING_OFF_NOTE, EvalReport, check_resume, plan_eval, run_eval, summary_row, write_results
from soa.llm import LLMResponse, Message, Reasoning
from soa.logger import AttemptLog, append_log, read_log
from typecast_mcp.schemas import JobPosting

MESSAGES = [Message(role="system", content="be brief"), Message(role="user", content="hi")]
ROUTER = "openrouter/anthropic/claude-haiku-5.5"
REQUIRE_PARAMETERS = {"provider": {"require_parameters": True}}
REASONING_OFF = {"reasoning": {"effort": "none"}}
VALID: dict[str, Any] = {
    "title": "Backend Engineer",
    "company": "Acme",
    "seniority": "mid",
    "min_years_experience": 3,
    "skills": [{"name": "Python", "required": True}],
    "location": {"city": "Pune", "country": "India", "mode": "hybrid"},
    "salary_mentioned": False,
}
BAD = json.dumps({**VALID, "seniority": "wizard"})
GOOD = json.dumps(VALID)


# --- llm.call: what is sent ------------------------------------------------------


def fake_response(**usage_extra: Any) -> litellm.ModelResponse:
    return litellm.ModelResponse(
        model="m",
        choices=[{"message": {"role": "assistant", "content": '{"ok": true}'}, "finish_reason": "stop", "index": 0}],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, **usage_extra},
    )


def stub_completion(monkeypatch: pytest.MonkeyPatch, result: object | None = None) -> dict[str, Any]:
    """Replace litellm.completion; the returned dict captures the kwargs of the call (empty if it was never made)."""
    seen: dict[str, Any] = {}

    def fake(**kwargs: Any) -> object:
        seen.update(kwargs)
        return result if result is not None else fake_response()

    monkeypatch.setattr(litellm, "completion", fake)
    return seen


def test_by_default_no_reasoning_is_sent_and_none_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = stub_completion(monkeypatch)
    plain = llm.call(MESSAGES, ROUTER)
    assert "extra_body" not in seen  # the Qwen behaviour: nothing extra goes out
    assert plain.reasoning is None
    seen = stub_completion(monkeypatch)
    llm.call(MESSAGES, ROUTER, response_model=JobPosting)
    assert seen["extra_body"] == REQUIRE_PARAMETERS  # schema mode alone is unchanged


def test_reasoning_off_is_sent_through_extra_body_and_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = stub_completion(monkeypatch)
    resp = llm.call(MESSAGES, ROUTER, reasoning="off")
    assert seen["extra_body"] == REASONING_OFF
    assert resp.reasoning == "off"


def test_reasoning_off_is_merged_with_require_parameters_in_schema_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = stub_completion(monkeypatch)
    llm.call(MESSAGES, ROUTER, response_model=JobPosting, reasoning="off")
    assert seen["extra_body"] == {**REQUIRE_PARAMETERS, **REASONING_OFF}  # both keys; neither replaces the other
    assert seen["response_format"]["type"] == "json_schema"
    assert llm.OPENROUTER_REQUIRE_PARAMETERS == REQUIRE_PARAMETERS  # the shared constant was not changed


def test_reasoning_control_is_refused_for_models_it_is_not_wired_for(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = stub_completion(monkeypatch)
    with pytest.raises(ValueError, match="only supported for openrouter/"):
        llm.call(MESSAGES, "gpt-4o-mini", reasoning="off")
    assert seen == {}  # nothing was sent


def test_reasoning_tokens_are_read_from_usage_and_none_when_usage_has_none(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_completion(monkeypatch, fake_response(completion_tokens_details={"reasoning_tokens": 456}))
    assert llm.call(MESSAGES, ROUTER).reasoning_tokens == 456
    stub_completion(monkeypatch, fake_response(completion_tokens_details={"reasoning_tokens": 0}))
    assert llm.call(MESSAGES, ROUTER, reasoning="off").reasoning_tokens == 0  # a reported zero stays 0
    stub_completion(monkeypatch, fake_response())
    assert llm.call(MESSAGES, ROUTER).reasoning_tokens is None  # not given: null, not 0


# --- extract(): passed on every attempt, logged ------------------------------------


def reply(text: str, reasoning: Reasoning | None, tokens: int | None) -> LLMResponse:
    return LLMResponse(
        text=text, prompt_tokens=100, completion_tokens=50, cost_usd=0.001, cost_known=True, cost_source="provider",
        latency_ms=500, model=ROUTER, reasoning=reasoning, reasoning_tokens=tokens,
    )


def mock_call(monkeypatch: pytest.MonkeyPatch, texts: list[str]) -> list[dict[str, Any]]:
    """llm.call answers `texts` in order; returns each call's extra keyword arguments (empty = none were passed)."""
    queue = list(texts)
    extras: list[dict[str, Any]] = []

    def fake(
        messages: list[Message], model: str, response_model: type[BaseModel] | None = None, **kwargs: Any
    ) -> LLMResponse:
        extras.append(kwargs)
        return reply(queue.pop(0), kwargs.get("reasoning"), 0 if "reasoning" in kwargs else None)

    monkeypatch.setattr(llm, "call", fake)
    monkeypatch.setattr(agent.time, "sleep", lambda seconds: None)
    return extras


def test_extract_passes_no_reasoning_argument_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    extras = mock_call(monkeypatch, [GOOD])
    agent.extract("some jd", ROUTER, log_path=tmp_path / "a.jsonl")
    assert extras == [{}]  # llm.call is called exactly as before
    [row] = read_log(tmp_path / "a.jsonl")
    assert (row.reasoning, row.reasoning_tokens) == (None, None)


def test_extract_passes_reasoning_on_every_attempt_and_logs_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    extras = mock_call(monkeypatch, [BAD, GOOD])
    result = agent.extract("some jd", ROUTER, 3, reasoning="off", log_path=tmp_path / "a.jsonl")
    assert result.attempts == 2
    assert extras == [{"reasoning": "off"}, {"reasoning": "off"}]  # the retry stays in the same mode
    rows = read_log(tmp_path / "a.jsonl")
    assert [(x.reasoning, x.reasoning_tokens) for x in rows] == [("off", 0), ("off", 0)]


def test_log_lines_round_trip_reasoning_and_older_lines_still_parse(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    base: dict[str, Any] = {
        "run_id": "r", "doc_id": "d", "attempt": 1, "model": "m", "ok": True, "error_type": None, "error": None,
        "raw_output": "{}", "latency_ms": 1, "prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.0, "cost_known": True,
    }
    append_log(AttemptLog.model_validate({**base, "reasoning": "off", "reasoning_tokens": 456}), path)
    old = {k: v for k, v in base.items()}  # a line from before the fields existed
    path.write_text(path.read_text(encoding="utf-8") + json.dumps(old) + "\n", encoding="utf-8")
    new_line, old_line = read_log(path)
    assert (new_line.reasoning, new_line.reasoning_tokens) == ("off", 456)
    assert (old_line.reasoning, old_line.reasoning_tokens) == (None, None)


# --- eval: report field, summary row, plan, resume ------------------------------------


@pytest.fixture
def world(tmp_path: Path) -> tuple[Path, Path]:
    jds, labels = tmp_path / "jds", tmp_path / "labels"
    jds.mkdir()
    labels.mkdir()
    (jds / "jd_001.txt").write_text("Backend Engineer\nAcme\nPune, India\nHybrid\n", encoding="utf-8")
    return jds, labels


def test_report_records_reasoning_off_and_it_survives_a_json_round_trip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, world: tuple[Path, Path]
) -> None:
    jds, labels = world
    extras = mock_call(monkeypatch, [GOOD])
    report = run_eval(ROUTER, "A", jds, labels, log_path=tmp_path / "a.jsonl", reasoning="off")
    assert extras == [{"reasoning": "off"}]
    assert report.reasoning == "off"
    assert EvalReport.model_validate_json(report.model_dump_json()).reasoning == "off"
    saved = write_results(report, tmp_path / "results")
    assert json.loads(saved.read_text(encoding="utf-8"))["reasoning"] == "off"


def test_report_reasoning_is_null_by_default_and_for_reports_from_before_it_existed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, world: tuple[Path, Path]
) -> None:
    jds, labels = world
    mock_call(monkeypatch, [GOOD])
    report = run_eval(ROUTER, "A", jds, labels, log_path=tmp_path / "a.jsonl")
    assert report.reasoning is None
    old = json.loads(report.model_dump_json())
    del old["reasoning"]
    assert EvalReport.model_validate_json(json.dumps(old)).reasoning is None


def test_summary_row_says_reasoning_off_only_when_it_was(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, world: tuple[Path, Path]
) -> None:
    jds, labels = world
    mock_call(monkeypatch, [GOOD, GOOD])
    off = run_eval(ROUTER, "A", jds, labels, log_path=tmp_path / "a.jsonl", reasoning="off")
    default = run_eval(ROUTER, "A", jds, labels, log_path=tmp_path / "b.jsonl")
    assert summary_row(off).startswith(f"| {ROUTER}{REASONING_OFF_NOTE} | A |")
    assert summary_row(default).startswith(f"| {ROUTER} | A |")  # default-settings rows are unchanged


def test_eval_refuses_reasoning_off_for_other_models_before_any_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, world: tuple[Path, Path]
) -> None:
    jds, labels = world
    extras = mock_call(monkeypatch, [GOOD])
    with pytest.raises(ValueError, match="only supported for openrouter/"):
        run_eval("gpt-4o-mini", "A", jds, labels, log_path=tmp_path / "a.jsonl", reasoning="off")
    with pytest.raises(ValueError, match="only supported for openrouter/"):
        plan_eval("gpt-4o-mini", ["A"], jds, reasoning="off")
    assert extras == []


def test_the_plan_shows_reasoning_off_only_when_set(world: tuple[Path, Path]) -> None:
    jds, _ = world
    assert any(x.startswith("reasoning: off") for x in plan_eval(ROUTER, ["B"], jds, reasoning="off").describe())
    assert not any(x.startswith("reasoning") for x in plan_eval(ROUTER, ["B"], jds).describe())


def test_resume_needs_the_same_reasoning_setting(tmp_path: Path) -> None:
    log = tmp_path / "a.jsonl"
    base: dict[str, Any] = {
        "run_id": "eval-B-abc123-jd_001", "doc_id": "jd_001", "attempt": 1, "model": ROUTER, "ok": True,
        "error_type": None, "error": None, "raw_output": "{}", "latency_ms": 1, "prompt_tokens": 1,
        "completion_tokens": 1, "cost_usd": 0.0, "cost_known": True, "reasoning": "off",
    }
    append_log(AttemptLog.model_validate(base), log)
    check_resume("abc123", ROUTER, log, "off")
    with pytest.raises(ValueError, match="different --reasoning setting"):
        check_resume("abc123", ROUTER, log)  # the run was made with thinking off, this resume would send nothing


# --- the CLI ------------------------------------------------------------------------------

runner = CliRunner()


@pytest.fixture
def cli_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world: tuple[Path, Path]) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SOA_LOG_PATH", str(tmp_path / "attempts.jsonl"))
    monkeypatch.delenv("SOA_MODEL_PRIMARY", raising=False)
    monkeypatch.delenv("SOA_MAX_ATTEMPTS", raising=False)
    return tmp_path


def eval_args(root: Path, *extra: str) -> list[str]:
    return [
        "eval", "--setup", "A", "--data-dir", str(root / "jds"), "--results-dir", str(root / "res"),
        "--pause", "0", "--yes", *extra,
    ]


def test_cli_eval_reasoning_off_reaches_the_model_call_the_plan_and_the_report(
    monkeypatch: pytest.MonkeyPatch, cli_world: Path
) -> None:
    extras = mock_call(monkeypatch, [GOOD])
    result = runner.invoke(app, eval_args(cli_world, "--model", ROUTER, "--reasoning", "off"))
    assert result.exit_code == 0, result.output
    assert extras == [{"reasoning": "off"}]
    assert "reasoning: off" in result.output and REASONING_OFF_NOTE in result.output
    [saved] = (cli_world / "res").glob("*.json")
    assert json.loads(saved.read_text(encoding="utf-8"))["reasoning"] == "off"


def test_cli_eval_default_sends_nothing(monkeypatch: pytest.MonkeyPatch, cli_world: Path) -> None:
    extras = mock_call(monkeypatch, [GOOD])
    result = runner.invoke(app, eval_args(cli_world, "--model", ROUTER, "--reasoning", "default"))
    assert result.exit_code == 0, result.output
    assert extras == [{}] and REASONING_OFF_NOTE not in result.output


def test_cli_rejects_unknown_values_and_models_without_reasoning_control(
    monkeypatch: pytest.MonkeyPatch, cli_world: Path
) -> None:
    extras = mock_call(monkeypatch, [GOOD])
    bad_value = runner.invoke(app, eval_args(cli_world, "--model", ROUTER, "--reasoning", "high"))
    assert bad_value.exit_code == 2 and "must be 'off' or 'default'" in bad_value.stderr
    wrong_model = runner.invoke(app, eval_args(cli_world, "--model", "gpt-4o-mini", "--reasoning", "off"))
    assert wrong_model.exit_code == 2 and "only supported for openrouter/" in wrong_model.stderr
    assert extras == []


def test_cli_extract_takes_the_same_option(monkeypatch: pytest.MonkeyPatch, cli_world: Path) -> None:
    extras = mock_call(monkeypatch, [GOOD])
    jd = cli_world / "jds" / "jd_001.txt"
    result = runner.invoke(app, ["extract", str(jd), "--model", ROUTER, "--reasoning", "off"])
    assert result.exit_code == 0, result.output
    assert extras == [{"reasoning": "off"}]
