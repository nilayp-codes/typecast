"""Reasoning probe: the same eval prompt sent with reasoning left at the default and with reasoning switched off.

    uv run python scripts/reasoning_probe.py [--doc data/jds/jd_001.txt] [--model openrouter/anthropic/claude-haiku-5.5]
                                             [--pairs 3] [--max-cost 0.005] [--out results/reasoning_probe.md]
    uv run python scripts/reasoning_probe.py --replay results/reasoning_probe.md   # reprint a saved run, no API call

The prompt is the eval's own (`agent.build_messages` on the JD), in plain mode (setup B's first attempt: no schema, no
temperature). Each pair is one call with nothing sent about reasoning (the provider default) and one with
`reasoning="off"` (`{"effort": "none"}`). Every call goes through `soa.llm.call`; no log line is written, the results
file is the record. The run stops before a call that could take the total past `--max-cost` (estimated from the most
expensive call so far). The API key and request headers are never printed. Exit code: 0 ok, 2 on an API error or a
budget stop.
"""

import argparse
import textwrap
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

from soa import llm
from soa.agent import build_messages
from soa.errors import redact_keys
from soa.llm import LLMAPIError, Reasoning

DOC = Path("data/jds/jd_001.txt")
MODEL = "openrouter/anthropic/claude-haiku-5.5"
OUT_PATH = Path("results/reasoning_probe.md")
SETTINGS: list[tuple[Reasoning | None, str]] = [(None, "default (nothing sent)"), ("off", 'off  {"effort": "none"}')]
COLUMNS = "  call  output tokens  reasoning  reply chars  cost"
WIDTH = 75  # every printed line is shorter than this (phone screenshot)


class ProbeCall(BaseModel):
    """One probe call. reasoning_tokens None = the usage block did not report it."""

    setting: Reasoning | None
    call: int
    completion_tokens: int
    reasoning_tokens: int | None
    reply_chars: int
    cost_usd: float
    cost_source: str
    provider: str | None


class BudgetExceeded(Exception):
    """The next call could take the total spend past the budget."""


def probe_call(messages: list[llm.Message], model: str, setting: Reasoning | None, n: int) -> ProbeCall:
    r = llm.call(messages, model, reasoning=setting)
    return ProbeCall(
        setting=setting, call=n, completion_tokens=r.completion_tokens, reasoning_tokens=r.reasoning_tokens,
        reply_chars=len(r.text), cost_usd=r.cost_usd, cost_source=r.cost_source, provider=r.provider,
    )


def run_probe(text: str, model: str, pairs: int, max_cost: float) -> list[ProbeCall]:
    """Alternate default / off for `pairs` pairs. Raises BudgetExceeded before a call that could pass `max_cost`."""
    messages = build_messages(text)
    calls: list[ProbeCall] = []
    for n in range(1, pairs + 1):
        for setting, _ in SETTINGS:
            spent = sum(c.cost_usd for c in calls)
            if calls and spent + max(c.cost_usd for c in calls) > max_cost:
                raise BudgetExceeded(f"stopped at ${spent:.6f}: the next call could pass ${max_cost}")
            calls.append(probe_call(messages, model, setting, n))
    return calls


def _mean(values: list[int] | list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _row(c: ProbeCall) -> str:
    reasoning = "n/a" if c.reasoning_tokens is None else str(c.reasoning_tokens)
    return f"  {c.call:<4}  {c.completion_tokens:>13}  {reasoning:>9}  {c.reply_chars:>11}  ${c.cost_usd:.6f}"


def _providers(calls: list[ProbeCall]) -> str:
    counts: dict[str, int] = {}
    for c in calls:
        counts[c.provider or "not reported"] = counts.get(c.provider or "not reported", 0) + 1
    return ", ".join(f"{name} ({n})" for name, n in counts.items())


def format_table(calls: list[ProbeCall], doc_id: str, model: str) -> str:
    """The probe as plain ASCII text, every line under 75 characters."""
    short = model.rsplit("/", 1)[-1]
    lines = [f"reasoning probe - {doc_id} - {short} via OpenRouter", "same prompt, plain mode, "
             f"{max((c.call for c in calls), default=0)} calls each", ""]
    groups = [[c for c in calls if c.setting == s] for s, _ in SETTINGS]
    for (_, label), group in zip(SETTINGS, groups, strict=True):
        lines += [f"reasoning: {label}", COLUMNS, *(_row(c) for c in group), ""]
    tokens = [f"{_mean([c.completion_tokens for c in g]):.0f}" for g in groups]
    costs = [f"${_mean([c.cost_usd for c in g]):.5f}" for g in groups]
    lines.append(f"mean output tokens: {tokens[0]} vs {tokens[1]}   mean cost per call: {costs[0]} vs {costs[1]}")
    sources = sorted({c.cost_source for c in calls})
    lines.append(f"total ${sum(c.cost_usd for c in calls):.6f} (cost source: {', '.join(sources)})")
    lines += textwrap.wrap(f"upstream: {_providers(calls)}", width=WIDTH - 1, subsequent_indent="  ")
    return "\n".join(lines) + "\n"


def format_markdown(table: str, model: str, run_date: str) -> str:
    return (f"# Reasoning probe, {run_date}\n\nModel `{model}`. Prompt: the eval prompt (`agent.build_messages`), plain "
            "mode, no temperature; output tokens include reasoning tokens.\n\n```\n" + table + "```\n")


def replay_table(markdown: str) -> str:
    """The terminal table saved by format_markdown (its fenced block). Raises ValueError when there is none."""
    _, start, rest = markdown.partition("```\n")
    table, end, _ = rest.partition("```\n")
    if not (start and end):
        raise ValueError("no fenced probe table found")
    return table


def replay(path: Path) -> int:
    """Print a saved probe table: no model call, no API key."""
    try:
        print(replay_table(path.read_text(encoding="utf-8")), end="")
    except (OSError, ValueError) as exc:
        print(f"error: {path}: {exc}")
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Same prompt with reasoning at the default and switched off.")
    parser.add_argument("--replay", type=Path, help="print the table saved in this results file; no model call")
    parser.add_argument("--doc", type=Path, default=DOC)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--max-cost", type=float, default=0.005)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)
    if args.replay:
        return replay(args.replay)
    load_dotenv()
    try:
        calls = run_probe(args.doc.read_text(encoding="utf-8-sig"), args.model, args.pairs, args.max_cost)
    except (LLMAPIError, BudgetExceeded) as exc:
        print(f"error: {redact_keys(str(exc))}")
        return 2
    table = format_table(calls, args.doc.stem, args.model)
    print(table, end="")
    args.out.write_text(format_markdown(table, args.model, date.today().isoformat()), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
