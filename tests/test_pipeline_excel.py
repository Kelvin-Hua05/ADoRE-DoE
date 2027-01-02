"""Excel report.  All data are analytic functions: SYNTHETIC."""
import copy
import sys

import numpy as np
import pandas as pd
import pytest

from adore_doe.cli import main
from adore_doe.pipeline import RunError, generate_excel, generate_report, parse_config, run_pipeline
from adore_doe.pipeline.report_text import TEXT

pytest.importorskip("yaml")
pytest.importorskip("sklearn")
openpyxl = pytest.importorskip("openpyxl")

RAW = {
    "version": 1,
    "project": {"name": "xl", "seed": 3, "data_origin": "synthetic"},
    "factors": [{"name": "A", "low": 0, "high": 10}, {"name": "B", "low": 0, "high": 10}],
    "responses": [{"name": "y"}],
    "design": {"runs": 9},
    "active_learning": {"enabled": False},
    "optimization": {"goals": {"y": {"maximize": True}}, "n_starts": 4},
    "sensitivity": {"sigma": {"A": 0.5, "B": 0.5}, "n": 300, "specs": {"y": {"min": 1.0}}},
}
EN = TEXT["en"]


def sim(points):
    a, b = (points["A"] - 5) / 5, (points["B"] - 5) / 5
    return {"y": 3 - (a - 0.3) ** 2 - (b + 0.2) ** 2 + 0.001 * np.sin(7 * a)}


def config(tmp_path, **changes):
    raw = copy.deepcopy(RAW)
    raw.update(changes)
    return parse_config(raw, base_dir=tmp_path)


def rows(ws):
    return [[c.value for c in r] for r in ws.iter_rows()]


def flat(ws):
    return [v for r in rows(ws) for v in r if v is not None]


# ------------------------------------------------------------------ content
def test_workbook_has_the_sheets_and_the_numbers_of_the_run(tmp_path):
    run = run_pipeline(config(tmp_path), simulator=sim)
    path = generate_excel(run.path)
    assert path == run.path / "report" / "report.xlsx" and not list(path.parent.glob("*.tmp*"))
    wb = openpyxl.load_workbook(path)
    for key in ("status", "warnings", "limitations", "validation", "data_design", "rsm_summary", "coefficients_anova",
                "equation", "diagnostics", "optimization", "sensitivity", "reproducibility"):
        assert EN[key] in wb.sheetnames, key
    assert wb.sheetnames[:4] == [EN["status"], EN["warnings"], EN["limitations"], EN["validation"]]
    assert {"Tornado", "Sobol"} <= set(wb.sheetnames)
    assert any("SYNTHETIC" in str(v) for v in flat(wb[EN["status"]]))
    data = rows(wb[EN["data_design"]])
    head = next(i for i, r in enumerate(data) if "StdOrder" in r or "Source" in r)
    assert len(data) - head - 1 == 9
    opt = pd.read_csv(run.path / "results" / "optimization.csv", encoding="utf-8-sig")
    values = [v for v in flat(wb[EN["optimization"]]) if isinstance(v, float)]
    assert any(v == pytest.approx(float(opt.value.iloc[0])) for v in values)          # a number stays a number
    assert any("confirmation experiment" in str(v) for v in flat(wb[EN["limitations"]]))


def test_chinese_names_hidden_sections_and_protected_sheets(tmp_path):
    hide = ["data_design", "equation", "sensitivity", "reproducibility"]
    run = run_pipeline(config(tmp_path, report={"language": "zh-TW", "hide_sections": hide}), simulator=sim)
    wb = openpyxl.load_workbook(generate_excel(run.path))
    zh = TEXT["zh-TW"]
    assert not {zh[h] for h in hide} & set(wb.sheetnames) and "Tornado" not in wb.sheetnames
    assert {zh["status"], zh["warnings"], zh["limitations"], zh["validation"]} <= set(wb.sheetnames)
    assert EN["status"] in openpyxl.load_workbook(generate_excel(run.path, "en")).sheetnames
    with pytest.raises(RunError, match="language"):
        generate_excel(run.path, "fr")


def test_text_that_looks_like_a_formula_stays_text(tmp_path):
    name = '=HYPERLINK("http://example.invalid","x")'
    run = run_pipeline(config(tmp_path, responses=[{"name": name}], optimization={"goals": {name: {"maximize": True}}},
                              sensitivity={"sigma": {"A": 0.5}}), simulator=lambda p: {name: sim(p)["y"]})
    wb = openpyxl.load_workbook(generate_excel(run.path))
    cells = [c for ws in wb.worksheets for r in ws.iter_rows() for c in r]
    assert any(c.value == name for c in cells) and not any(c.data_type == "f" for c in cells)


def test_stopped_and_waiting_runs_still_give_a_workbook(tmp_path):
    stopped = run_pipeline(config(tmp_path), simulator=lambda p: {"y": np.random.default_rng(5).standard_normal(len(p))})
    wb = openpyxl.load_workbook(generate_excel(stopped.path))
    assert "STOPPED" in flat(wb[EN["status"]]) and EN["optimization"] not in wb.sheetnames
    assert "validation_failed" in flat(wb[EN["warnings"]]) and False in flat(wb[EN["validation"]])
    waiting = run_pipeline(config(tmp_path))
    wb2 = openpyxl.load_workbook(generate_excel(waiting.path))
    assert "WAITING FOR RESULTS" in flat(wb2[EN["status"]]) and EN["not_reached"] in flat(wb2[EN["validation"]])


# ------------------------------------------------------------------ failures are explicit
def test_unwritable_target_and_missing_openpyxl(tmp_path):
    run = run_pipeline(config(tmp_path), simulator=sim)
    (run.path / "report" / "report.xlsx").mkdir()                    # stands in for a file locked by Excel
    with pytest.raises(RunError, match="close the file in Excel"):
        generate_excel(run.path)
    assert not list((run.path / "report").glob("*.tmp*"))
    (run.path / "report" / "report.xlsx").rmdir()
    saved = sys.modules.get("openpyxl")
    sys.modules["openpyxl"] = None
    try:
        with pytest.raises(ImportError, match=r"adore-doe\[report\]"):
            generate_excel(run.path)
        assert generate_report(run.path).is_file()                   # HTML does not depend on openpyxl
    finally:
        sys.modules["openpyxl"] = saved


def test_cli_writes_exactly_the_configured_formats(tmp_path, capsys):
    import yaml
    measured = pd.DataFrame({"A": np.tile([0, 5, 10], 3), "B": np.repeat([0, 5, 10], 3)})
    measured["y"] = sim(measured)["y"]
    measured.to_csv(tmp_path / "m.csv", index=False)
    for formats in (["html", "xlsx"], ["html"], ["xlsx"]):
        raw = copy.deepcopy(RAW)
        raw.update(data={"results_csv": "m.csv"}, report={"formats": formats})
        raw["project"]["name"] = "x_" + "_".join(formats)
        p = tmp_path / "c.yaml"
        p.write_text(yaml.safe_dump(raw), encoding="utf-8")
        assert main(["run", str(p)]) == 0
        out = capsys.readouterr().out
        assert ("report.html" in out) == ("html" in formats) and ("report.xlsx" in out) == ("xlsx" in formats)
        assert "not implemented" not in out
