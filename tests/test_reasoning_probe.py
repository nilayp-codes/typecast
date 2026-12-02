"""scripts/reasoning_probe.py: the printed table (llm.call is mocked; no model is called)."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from soa.llm import LLMResponse, Message, Reasoning

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = load_script("reasoning_probe")
MODEL = "openrouter/anthropic/claude-haiku-5.5"


def fake_call(
    messages: list[Message], model: str, response_model: object = None, temperature: float | None = None,
    reasoning: Reasoning | None = None,
) -> LLMResponse:
    """Default: 642 output tokens, 456 of them reasoning; off: 226 tokens, 0 reasoning."""
    assert response_model is None and temperature is None
    off = reasoning == "off"
    return LLMResponse(
        text="x" * (535 if off else 442), prompt_tokens=2850, completion_tokens=226 if off else 642,
        cost_usd=0.000398 if off else 0.000594, cost_known=True, cost_source="provider", latency_ms=5000,
        model=model, provider="Claude Platform on AWS", reasoning=reasoning, reasoning_tokens=0 if off else 456,
    )


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(probe.llm, "call", fake_call)
    calls = probe.run_probe("a job description", MODEL, pairs=3, max_cost=0.005)
    text: str = probe.format_table(calls, "jd_001", MODEL)
    return text


def test_every_line_is_plain_ascii_and_under_75_characters(table: str) -> None:
    for line in table.splitlines():
        assert len(line) < 75, line
        assert line.isascii() and "\x1b" not in line, line


def test_header_sections_and_rows(table: str) -> None:
    lines = table.splitlines()
    assert lines[0] == "reasoning probe - jd_001 - claude-haiku-5.5 via OpenRouter"
    assert lines[1] == "same prompt, plain mode, 3 calls each"
    assert "reasoning: default (nothing sent)" in lines
    assert 'reasoning: off  {"effort": "none"}' in lines
    assert lines.count(probe.COLUMNS) == 2
    assert lines.count("  1               642        456          442  $0.000594") == 1
    assert lines.count("  3               226          0          535  $0.000398") == 1


def test_means_total_and_provider(table: str) -> None:
    assert "mean output tokens: 642 vs 226   mean cost per call: $0.00059 vs $0.00040" in table
    assert "total $0.002976 (cost source: provider)" in table
    assert "upstream: Claude Platform on AWS (6)" in table


def test_missing_reasoning_tokens_print_as_n_a() -> None:
    call = probe.ProbeCall(
        setting=None, call=1, completion_tokens=10, reasoning_tokens=None, reply_chars=5, cost_usd=0.0,
        cost_source="none", provider=None,
    )
    text = probe.format_table([call], "jd_001", MODEL)
    assert "n/a" in text and "upstream: not reported (1)" in text


def test_long_provider_list_wraps_under_75() -> None:
    calls = [
        probe.ProbeCall(setting=s, call=1, completion_tokens=1, reasoning_tokens=0, reply_chars=1, cost_usd=0.0,
                        cost_source="provider", provider=p)
        for s, p in [(None, "Claude Platform on AWS"), ("off", "Amazon Bedrock"), (None, "Google"), ("off", "Azure")]
    ]
    assert all(len(line) < 75 for line in probe.format_table(calls, "jd_001", MODEL).splitlines())


def test_replay_prints_the_original_table_without_calling_the_model(
    table: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    saved = tmp_path / "probe.md"
    saved.write_text(probe.format_markdown(table, MODEL, "2026-12-02"), encoding="utf-8")

    def no_call(*args: object, **kwargs: object) -> LLMResponse:
        raise AssertionError("llm.call must not be called in replay mode")

    monkeypatch.setattr(probe.llm, "call", no_call)
    assert probe.main(["--replay", str(saved)]) == 0
    assert capsys.readouterr().out == table


def test_markdown_carries_date_model_and_table(table: str) -> None:
    md = probe.format_markdown(table, MODEL, "2026-12-02")
    assert md.startswith("# Reasoning probe, 2026-12-02\n")
    assert f"`{MODEL}`" in md and table in md
