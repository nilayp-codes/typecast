"""scripts/score_blind.py: re-scoring saved reports against a second label set (no model, no log)."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from test_eval import Labels, doc, line, posting, report

from soa.eval import EvalReport

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


blind = load_script("score_blind")


def saved_report(tmp_path: Path) -> Path:
    """A run whose one document matches the gold label exactly."""
    gold = Labels(by_doc={"doc-r1": posting()}, skipped=[])
    r: EvalReport = report([doc("r1")], [line("r1")], gold)
    path = tmp_path / "r.json"
    path.write_text(r.model_dump_json(indent=2), encoding="utf-8")
    return path


def labels_dir(tmp_path: Path, **changes: str) -> Path:
    folder = tmp_path / "blind"
    folder.mkdir()
    (folder / "doc-r1.json").write_text(posting(**changes).model_dump_json(), encoding="utf-8")
    return folder


def test_gap_is_blind_minus_gold_and_needs_no_log(tmp_path: Path) -> None:
    out = tmp_path / "blind_check.md"
    code = blind.main([str(saved_report(tmp_path)), "--labels-dir", str(labels_dir(tmp_path, title="Other Title")), "--out", str(out)])
    assert code == 0
    text = out.read_text(encoding="utf-8")
    # the title is the only miss on the blind label: 8 of 9 scores right; the gold label matches everything
    assert "| m | B | 1 | 88.9% (88.9%-88.9%) | 1 | 100.0% (100.0%-100.0%) | 1 | -11.1 |" in text


def test_identical_labels_give_a_zero_gap(tmp_path: Path) -> None:
    out = tmp_path / "blind_check.md"
    assert blind.main([str(saved_report(tmp_path)), "--labels-dir", str(labels_dir(tmp_path)), "--out", str(out)]) == 0
    assert "| 100.0% (100.0%-100.0%) | 1 | 100.0% (100.0%-100.0%) | 1 | +0.0 |" in out.read_text(encoding="utf-8")


def test_an_empty_labels_folder_or_an_unreadable_report_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert blind.main([str(saved_report(tmp_path)), "--labels-dir", str(empty), "--out", str(tmp_path / "x.md")]) == 2
    assert "no usable labels" in capsys.readouterr().out
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert blind.main([str(bad), "--labels-dir", str(labels_dir(tmp_path)), "--out", str(tmp_path / "x.md")]) == 2
    assert "bad.json" in capsys.readouterr().out
    assert not (tmp_path / "x.md").exists()


def test_every_function_is_at_most_40_lines() -> None:
    import ast

    tree = ast.parse((SCRIPTS / "score_blind.py").read_text(encoding="utf-8"))
    long = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and (n.end_lineno or 0) - n.lineno + 1 > 40]
    assert long == []
