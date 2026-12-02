"""Label-bias check: re-score saved eval reports against a second label set and compare with the gold labels.

    uv run python scripts/score_blind.py results/A.json results/B.json ... [--labels-dir data/labels_blind]
                                         [--out results/blind_check.md]

Every report holds each document's raw and normalized posting, so the second scoring needs no model call and no log
file. Runs are grouped by model and setup. Per group the table shows the field accuracy (normalized, over valid
outputs: the eval's `field acc`) on the second labels and on the gold labels (read from the report) as mean (min-max)
over the runs, the number of labelled documents behind each run's figure, and the gap (second minus gold) in points.
With a handful of labelled documents one document moves a figure by several points, so read a gap of a few points as
noise. Exit code: 0 ok, 2 on an unreadable report, a missing or empty labels folder, or no input.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from soa.eval import EvalReport, Labels, build_report, load_labels

LABELS_DIR = Path("data/labels_blind")
OUT_PATH = Path("results/blind_check.md")
HEADER = ["model", "setup", "runs", "blind acc", "blind n", "gold acc", "gold n", "gap (points)"]

Group = dict[tuple[str, str], list[EvalReport]]


def load_reports(paths: list[Path]) -> list[EvalReport]:
    """Each file as an EvalReport. Raises ValueError naming the file when one cannot be read or parsed."""
    reports: list[EvalReport] = []
    for path in paths:
        try:
            reports.append(EvalReport.model_validate_json(path.read_text(encoding="utf-8")))
        except (OSError, ValidationError) as exc:
            raise ValueError(f"{path}: not a readable eval report ({type(exc).__name__})") from exc
    return reports


def rescore(report: EvalReport, labels: Labels) -> EvalReport:
    """The same run scored against `labels`. Validity and cost need the log and are not meaningful here; only accuracy is."""
    return build_report(
        model=report.model, setup=report.setup, max_attempts=report.max_attempts, docs=report.docs, logs=[],
        labels=labels, run_date=report.run_date, eval_id=report.eval_id,
    )


def accuracy(report: EvalReport) -> tuple[float, int] | None:
    """(field accuracy normalized over valid outputs, documents behind it), or None when nothing was scored."""
    acc = report.accuracy_normalized
    return None if acc is None else (acc.overall, acc.n)


def mean_range(values: list[float]) -> str:
    """`mean (min-max)` with one decimal and a % suffix; `n/a` with no values."""
    if not values:
        return "n/a"
    return f"{sum(values) / len(values):.1f}% ({min(values):.1f}%-{max(values):.1f}%)"


def n_range(counts: list[int]) -> str:
    if not counts:
        return "n/a"
    return str(min(counts)) if min(counts) == max(counts) else f"{min(counts)}-{max(counts)}"


def row(model: str, setup: str, runs: list[EvalReport], labels: Labels) -> list[str]:
    blind = [a for r in runs if (a := accuracy(rescore(r, labels)))]
    gold = [a for r in runs if (a := accuracy(r))]
    b, g = [x[0] for x in blind], [x[0] for x in gold]
    gap = f"{sum(b) / len(b) - sum(g) / len(g):+.1f}" if b and g else "n/a"
    return [
        model, setup, str(len(runs)), mean_range(b), n_range([x[1] for x in blind]),
        mean_range(g), n_range([x[1] for x in gold]), gap,
    ]


def render(groups: Group, labels: Labels, labels_dir: Path) -> str:
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    for (model, setup), runs in groups.items():
        lines.append("| " + " | ".join(row(model, setup, runs, labels)) + " |")
    docs = ", ".join(sorted(labels.by_doc))
    lines += [
        "",
        f"Second label set: {labels_dir.as_posix()} ({docs}). Accuracy = normalized field accuracy over valid outputs; `n` = labelled",
        "documents with a valid output behind each run's figure; cells are mean (min-max) over the runs; gap = blind - gold.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-score saved eval reports against a second label set.")
    parser.add_argument("reports", nargs="+", type=Path, help="results/*.json files")
    parser.add_argument("--labels-dir", type=Path, default=LABELS_DIR)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)
    labels = load_labels(args.labels_dir)
    if not labels.by_doc:
        print(f"error: no usable labels in {args.labels_dir}")
        return 2
    groups: Group = defaultdict(list)
    try:
        for report in load_reports(args.reports):
            groups[(report.model, report.setup)].append(report)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    text = render(dict(sorted(groups.items())), labels, args.labels_dir)
    print(text, end="")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
