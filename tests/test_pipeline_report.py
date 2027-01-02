"""HTML report and command line.  All data are analytic functions: SYNTHETIC."""
import copy
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from adore_doe.cli import main
from adore_doe.pipeline import (PROTECTED_SECTIONS, RunDirectory, generate_report, parse_config, pending_runs_file,
                                run_pipeline)
from adore_doe.pipeline.report import ORDER
from adore_doe.pipeline.report_text import TEXT

pytest.importorskip("yaml")
pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

RAW = {
    "version": 1,
    "project": {"name": "rep", "seed": 3, "data_origin": "synthetic"},
    "factors": [{"name": "A", "low": 0, "high": 10}, {"name": "B", "low": 0, "high": 10}],
    "responses": [{"name": "y"}],
    "design": {"runs": 9},
    "active_learning": {"enabled": False},
    "optimization": {"goals": {"y": {"maximize": True}}, "n_starts": 4},
    "sensitivity": {"sigma": {"A": 0.5, "B": 0.5}, "n": 300, "specs": {"y": {"min": 1.0}}},
}


def sim(points):
    a, b = (points["A"] - 5) / 5, (points["B"] - 5) / 5
    return {"y": 3 - (a - 0.3) ** 2 - (b + 0.2) ** 2 + 0.001 * np.sin(7 * a)}


def config(tmp_path, **changes):
    raw = copy.deepcopy(RAW)
    for key, value in changes.items():
        raw[key] = value
    return parse_config(raw, base_dir=tmp_path)


def sections(page):
    return re.findall(r'<section id="(\w+)">', page)


def section(page, name):
    return page.split(f'<section id="{name}">')[1].split("</section>")[0]


# ------------------------------------------------------------------ content
def test_report_has_every_section_embedded_figures_and_the_synthetic_label(tmp_path):
    run = run_pipeline(config(tmp_path), simulator=sim)
    page = generate_report(run.path).read_text(encoding="utf-8")
    assert sections(page) == list(ORDER) and page.count("data:image/png;base64,") >= 6
    assert "SYNTHETIC DATA" in section(page, "status") and "SYNTHETIC DATA" in section(page, "limitations")
    assert "confirmation experiment" in section(page, "limitations") and "run_id" in section(page, "reproducibility")
    assert "SLSQP" in section(page, "optimization") and "GA:" not in section(page, "optimization")   # only what actually ran
    assert "<script" not in page and 'src="http' not in page                                           # self-contained
    assert "validation" in PROTECTED_SECTIONS and "predicted R2" in section(page, "validation")


def test_chinese_report_and_hidden_sections_but_never_the_protected_ones(tmp_path):
    hidden = ["equation", "coefficients_anova", "reproducibility"]
    run = run_pipeline(config(tmp_path, report={"language": "zh-TW", "hide_sections": hidden}), simulator=sim)
    page = generate_report(run.path).read_text(encoding="utf-8")
    got = sections(page)
    assert not set(hidden) & set(got) and {"status", "warnings", "validation", "limitations"} <= set(got)
    assert '<html lang="zh-TW">' in page and "合成資料" in page and "重要限制" in page
    assert "Run status" in generate_report(run.path, "en").read_text(encoding="utf-8")                 # override
    assert set(TEXT["en"]) == set(TEXT["zh-TW"])                                                          # nothing untranslated


def test_a_stopped_run_still_gets_a_report_that_says_why(tmp_path):
    def noise(points):
        return {"y": np.random.default_rng(5).standard_normal(len(points))}

    run = run_pipeline(config(tmp_path), simulator=noise)
    assert run.status == "stopped"
    page = generate_report(run.path).read_text(encoding="utf-8")
    assert "STOPPED" in section(page, "status") and "validation_failed" in section(page, "status")
    assert "False" in section(page, "validation") and TEXT["en"]["not_reached"] in section(page, "optimization")
    assert "validation_failed" in section(page, "warnings")


def test_unmet_target_and_infeasible_goals_are_stated(tmp_path):
    al = {"batch_size": 1, "stopping": {"n_max": 10, "response_min_r2": 1.0}, "n_restarts": 0, "n_candidates": 60,
          "n_integration": 32, "cv_splits": 3}
    run = run_pipeline(config(tmp_path, active_learning=al, optimization={"goals": {"y": {"min": 100}}}), simulator=sim)
    page = generate_report(run.path, "zh-TW").read_text(encoding="utf-8")
    status = section(page, "status")
    assert "「未」達成" in status and "不可行" in status and 'banner bad' in status
    assert "budget_exhausted" in section(page, "warnings") and "模擬預算用完" in section(page, "warnings")
    assert "<td>否</td>" in section(page, "optimization")


def test_waiting_run_report_and_names_are_escaped(tmp_path):
    run = run_pipeline(config(tmp_path, responses=[{"name": "<b>y&</b>"}], optimization={"goals": {"<b>y&</b>": {"maximize": True}}},
                              sensitivity={"sigma": {"A": 0.5}}))
    page = generate_report(run.path).read_text(encoding="utf-8")
    assert "WAITING FOR RESULTS" in page and "<b>y&</b>" not in page and "&lt;b&gt;y&amp;" in page


def test_ga_history_is_stored_and_labelled_as_ga(tmp_path):
    run = run_pipeline(config(tmp_path, optimization={"goals": {"y": {"maximize": True}}, "method": "ga", "pop_size": 20,
                                                      "generations": 8}), simulator=sim)
    import json
    hist = json.loads((run.path / "results" / "optimization.json").read_text(encoding="utf-8"))["history"]
    assert len(hist) == 9 and all(b <= a + 1e-12 for a, b in zip(hist, hist[1:]))                  # best-so-far, real history
    assert "GA: best objective per generation" in generate_report(run.path).read_text(encoding="utf-8")


def test_missing_matplotlib_is_stated_not_silent(tmp_path):
    import sys
    run = run_pipeline(config(tmp_path), simulator=sim)
    saved = sys.modules.get("matplotlib.figure")
    sys.modules["matplotlib.figure"] = None
    try:
        page = generate_report(run.path).read_text(encoding="utf-8")
    finally:
        if saved is None:
            sys.modules.pop("matplotlib.figure", None)
        else:
            sys.modules["matplotlib.figure"] = saved
    assert "matplotlib is not installed" in page and "data:image/png" not in page


# ------------------------------------------------------------------ command line
def write_config(tmp_path, **changes):
    import yaml
    raw = copy.deepcopy(RAW)
    raw.update(changes)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def test_cli_validate_version_and_errors(tmp_path, capsys):
    assert main(["validate", str(write_config(tmp_path))]) == 0
    assert "OK: project 'rep'" in capsys.readouterr().out
    assert main(["validate", str(write_config(tmp_path, design={"runs": 2}))]) == 1
    assert "design.runs" in capsys.readouterr().err
    assert main(["resume", str(tmp_path / "nowhere")]) == 1
    assert "not a run directory" in capsys.readouterr().err
    assert main(["version"]) == 0 and "numpy" in capsys.readouterr().out


def test_cli_manual_cycle_uses_exit_codes_and_writes_the_report(tmp_path, capsys):
    assert main(["run", str(write_config(tmp_path))]) == 3                       # waiting for results
    out = capsys.readouterr().out
    assert "adore-doe resume" in out
    run_dir = pathlib.Path(re.search(r"run directory: (.+)", out).group(1))
    assert main(["resume", str(run_dir)]) == 1                                   # nothing filled in yet
    assert "value is missing" in capsys.readouterr().err
    path = pending_runs_file(RunDirectory.open(run_dir))
    t = pd.read_csv(path, encoding="utf-8-sig")
    t["y"] = np.asarray(sim(t)["y"])
    t.to_csv(path, index=False, encoding="utf-8-sig")
    assert main(["resume", str(run_dir)]) == 0
    assert "report:" in capsys.readouterr().out and (run_dir / "report" / "report.html").is_file()
    assert main(["report", str(run_dir), "--language", "zh-TW"]) == 0
    assert "合成資料" in (run_dir / "report" / "report.html").read_text(encoding="utf-8")


def test_measured_data_needs_no_design_runs(tmp_path):
    rng = np.random.default_rng(0)
    pts = pd.DataFrame({"A": rng.uniform(0, 10, 12), "B": rng.uniform(0, 10, 12)})
    pts["y"] = sim(pts)["y"]
    pts.to_csv(tmp_path / "m.csv", index=False)
    cfg = config(tmp_path, design={}, data={"results_csv": "m.csv"})
    assert run_pipeline(cfg).status == "completed"


def test_identical_replicates_from_a_deterministic_simulator_are_explained(tmp_path):
    cfg = config(tmp_path, design={"type": "ccd", "center_points": 3}, sensitivity={"sigma": {"A": 0.5}})
    def slightly_cubic(points):                                  # a^2 b is not a quadratic term: a small real misfit
        a, b = (points["A"] - 5) / 5, (points["B"] - 5) / 5
        return {"y": sim(points)["y"] + 0.02 * a * a * b}

    run = run_pipeline(cfg, simulator=slightly_cubic)            # pure error 0 -> lack of fit "significant" for any misfit
    assert run.status == "stopped" and "zero_pure_error" in {w["code"] for w in run.state["warnings"]}
    assert "pure error 0" in section(generate_report(run.path).read_text(encoding="utf-8"), "limitations")


def test_shipped_reference_data_reproduces_the_documented_optimum():
    """examples/data is SYNTHETIC; the optimum of the true functions under the demo goals is Width 38.0, Spacing 25.0."""
    cfg_path = pathlib.Path(__file__).resolve().parents[1] / "examples" / "configs" / "ic_from_data.yaml"
    from adore_doe.pipeline import load_config
    import tempfile, dataclasses
    cfg = load_config(cfg_path)
    cfg.project = dataclasses.replace(cfg.project, output_dir=tempfile.mkdtemp())
    run = run_pipeline(cfg)
    import json
    opt = json.loads((run.path / "results" / "optimization.json").read_text(encoding="utf-8"))
    assert run.status == "completed" and opt["feasible"]
    assert opt["setting"]["Width"] == pytest.approx(38.0, abs=1.0) and opt["setting"]["Spacing"] == pytest.approx(25.0, abs=0.1)
    assert opt["predicted"]["Resistance"] == pytest.approx(47.3, abs=1.0)
