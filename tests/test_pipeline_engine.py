"""End-to-end tests of the pipeline engine.  All "simulations" are analytic functions: SYNTHETIC data."""
import copy
import json
import sys

import numpy as np
import pandas as pd
import pytest

import adore_doe as ad
from adore_doe.pipeline import (DataError, RunDirectory, RunError, parse_config, pending_runs_file, resume_pipeline,
                                run_pipeline)

pytest.importorskip("yaml")
pytest.importorskip("sklearn")

RAW = {
    "version": 1,
    "project": {"name": "syn", "seed": 7},
    "factors": [{"name": "A", "low": 0, "high": 10}, {"name": "B", "low": 0, "high": 10}],
    "responses": [{"name": "y"}],
    "design": {"runs": 8},
    "active_learning": {"batch_size": 2, "stopping": {"n_max": 12, "response_min_r2": 0.999, "consecutive": 2},
                        "n_restarts": 1, "n_candidates": 80, "n_integration": 64, "cv_splits": 3},
    "optimization": {"goals": {"y": {"maximize": True}}, "n_starts": 6},
    "sensitivity": {"sigma": {"A": 0.5, "B": 0.5}, "n": 500, "specs": {"y": {"min": 1.0}}, "sobol": False},
}


def sim(points):
    a, b = (points["A"] - 5) / 5, (points["B"] - 5) / 5
    return {"y": 3 - (a - 0.3) ** 2 - (b + 0.2) ** 2 + 0.001 * np.sin(7 * a)}


def config(tmp_path, **changes):
    raw = copy.deepcopy(RAW)
    for key, value in changes.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return parse_config(raw, base_dir=tmp_path)


def result(run, name):
    return run.path / "results" / name


def load(run, name):
    return json.loads(result(run, name).read_text(encoding="utf-8"))


def data(run):
    return pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in sorted((run.path / "data").glob("round_*.csv"))],
                     ignore_index=True)


def fill(path, func=sim):
    table = pd.read_csv(path, encoding="utf-8-sig")
    table["y"] = np.asarray(func(table[["A", "B"]].astype(float))["y"])
    table.to_csv(path, index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ automatic mode
def test_automatic_run_goes_through_every_stage_and_records_the_results(tmp_path):
    run = run_pipeline(config(tmp_path), simulator=sim)
    assert run.status == "completed" and run.state["reason"] is None
    for name in ("al_history.csv", "al_stop.json", "validation.csv", "coefficients_01_y.csv", "anova_01_y.csv", "fit_statistics.json",
                 "equations.json", "transform_recommendations.json", "optimization.csv", "optimization.json", "monte_carlo.csv",
                 "uncertainty_decomposition.csv", "sensitivity.json", "tornado.csv", "summary.json"):
        assert result(run, name).is_file(), name
    assert not result(run, "sobol.csv").exists() and not result(run, "pareto.csv").exists()          # switched off
    s = load(run, "summary.json")
    assert s["status"] == "completed" and s["n_runs"] == len(data(run)) <= 12 and s["response_scale"] == "original"
    opt = s["optimization"]
    assert opt["feasible"] and opt["setting"]["A"] == pytest.approx(6.5, abs=0.1) and opt["setting"]["B"] == pytest.approx(4.0, abs=0.1)
    mc = pd.read_csv(result(run, "monte_carlo.csv"), encoding="utf-8-sig")
    assert set(mc.setting) == {"before", "after"} and {"Mean", "STD", "P(meet)"} <= set(mc.columns)
    assert s["sensitivity"]["probability_all_specs"]["after"] >= s["sensitivity"]["probability_all_specs"]["before"] - 0.02
    stages = [h["stage"] for h in run.state["history"]]
    assert stages.index("design") < stages.index("active_learning") < stages.index("modeling") < stages.index("optimization") < stages.index("sensitivity")
    assert run.changed_files() == []


def test_budget_exhausted_is_recorded_and_the_analysis_continues(tmp_path):
    hard = {"batch_size": 2, "stopping": {"n_max": 10, "response_min_r2": 1.0, "consecutive": 3},
            "n_restarts": 1, "n_candidates": 80, "n_integration": 64, "cv_splits": 3}
    run = run_pipeline(config(tmp_path, active_learning=hard), simulator=sim)
    stop = load(run, "al_stop.json")
    assert run.status == "completed" and stop["reason"] == "budget_exhausted" and stop["target_met"] is False and stop["n_runs"] == 10
    codes = {w["code"] for w in run.state["warnings"]}
    assert "budget_exhausted" in codes


# ------------------------------------------------------------------ manual mode = automatic mode
def test_pausing_and_resuming_gives_exactly_the_same_result_as_an_uninterrupted_run(tmp_path):
    auto = run_pipeline(config(tmp_path), simulator=sim)
    manual = run_pipeline(config(tmp_path))
    pauses = 0
    while manual.status == "waiting_for_results":
        pauses += 1
        assert pauses < 10
        todo = pending_runs_file(manual)
        assert todo.name == "next_runs.csv" and todo.is_file()
        fill(todo)
        manual = resume_pipeline(manual.path)
    assert manual.status == "completed" and pauses >= 2 and pending_runs_file(manual) is None
    a, m = data(auto), data(manual)
    assert np.array_equal(a[["A", "B", "y"]].to_numpy(), m[["A", "B", "y"]].to_numpy())          # the same points, bit for bit
    assert a.Source.tolist() == m.Source.tolist()
    for name in ("optimization.json", "sensitivity.json", "al_stop.json"):
        assert load(auto, name) == load(manual, name), name
    pd.testing.assert_frame_equal(pd.read_csv(result(auto, "monte_carlo.csv")), pd.read_csv(result(manual, "monte_carlo.csv")))
    pd.testing.assert_frame_equal(pd.read_csv(result(auto, "al_history.csv")), pd.read_csv(result(manual, "al_history.csv")))


def test_incomplete_results_leave_the_run_waiting_and_write_nothing(tmp_path):
    run = run_pipeline(config(tmp_path))
    assert run.status == "waiting_for_results" and not list((run.path / "data").iterdir())
    with pytest.raises(DataError, match="value is missing"):
        resume_pipeline(run.path)
    again = RunDirectory.open(run.path)
    assert again.status == "waiting_for_results" and not list((run.path / "data").iterdir())


# ------------------------------------------------------------------ the validation gate
def test_a_model_that_fails_validation_stops_the_run_with_the_reason(tmp_path):
    def noise(points):
        return {"y": np.random.default_rng(int(points["A"].sum() * 1000) % 2**31).standard_normal(len(points))}

    run = run_pipeline(config(tmp_path, active_learning={"enabled": False}), simulator=noise)
    assert run.status == "stopped" and run.state["reason"] == "validation_failed"
    assert result(run, "validation.csv").is_file() and not result(run, "optimization.json").exists()
    assert load(run, "summary.json")["status"] == "stopped"
    assert "validation_failed" in {w["code"] for w in run.state["warnings"]}
    with pytest.raises(RunError, match="cannot be resumed"):
        resume_pipeline(run.path, simulator=noise)


# ------------------------------------------------------------------ failures
def test_a_failing_simulator_marks_the_run_failed_and_it_can_be_resumed(tmp_path):
    calls = {"n": 0}

    def flaky(points):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("licence server down")
        return sim(points)

    cfg = config(tmp_path)
    with pytest.raises(RuntimeError, match="licence"):
        run_pipeline(cfg, simulator=flaky, run_id="r1")
    run = RunDirectory.open(tmp_path / "runs" / "syn" / "r1")
    assert run.status == "failed" and "licence server down" in run.state["reason"]
    first = data(run)
    done = resume_pipeline(run.path, simulator=sim)
    assert done.status == "completed"
    assert np.array_equal(data(done).iloc[:len(first)][["A", "B", "y"]].to_numpy(), first[["A", "B", "y"]].to_numpy())


@pytest.mark.parametrize("bad,expected", [
    (lambda p: {"z": p["A"]}, "did not return response"),
    (lambda p: {"y": p["A"].to_numpy()[:-1]}, "rows for"),
    (lambda p: {"y": np.full(len(p), np.nan)}, "non-finite"),
])
def test_the_simulator_contract_is_checked(tmp_path, bad, expected):
    with pytest.raises(DataError, match=expected):
        run_pipeline(config(tmp_path), simulator=bad, run_id="c")
    assert RunDirectory.open(tmp_path / "runs" / "syn" / "c").status == "failed"


def test_changed_data_files_block_a_resume(tmp_path):
    run = run_pipeline(config(tmp_path))
    fill(pending_runs_file(run))
    run = resume_pipeline(run.path)
    assert run.status == "waiting_for_results"
    first = run.path / "data" / "round_000.csv"
    first.write_text(first.read_text(encoding="utf-8-sig").replace("initial", "edited"), encoding="utf-8-sig")
    with pytest.raises(RunError, match="changed or removed"):
        resume_pipeline(run.path)


def test_simulator_is_loaded_from_the_configuration_folder(tmp_path):
    (tmp_path / "my_sim_xyz.py").write_text(
        "def run(points):\n    a = (points['A'] - 5) / 5\n    b = (points['B'] - 5) / 5\n"
        "    return {'y': 3 - (a - 0.3) ** 2 - (b + 0.2) ** 2}\n", encoding="utf-8")
    before = list(sys.path)
    run = run_pipeline(config(tmp_path, simulation={"mode": "callable", "callable": "my_sim_xyz:run"}, sensitivity=None))
    assert run.status == "completed" and sys.path == before
    sys.modules.pop("my_sim_xyz", None)
    with pytest.raises(DataError, match="cannot be loaded"):
        run_pipeline(config(tmp_path, simulation={"mode": "callable", "callable": "no_such_module_abc:run"}))


# ------------------------------------------------------------------ data sources and options
def test_measured_data_replaces_the_design(tmp_path):
    rng = np.random.default_rng(0)
    pts = pd.DataFrame({"A": rng.uniform(0, 10, 12), "B": rng.uniform(0, 10, 12)})
    pts["y"] = sim(pts)["y"]
    pts.to_csv(tmp_path / "measured.csv", index=False)
    run = run_pipeline(config(tmp_path, data={"results_csv": "measured.csv"}, active_learning={"enabled": False}, sensitivity=None))
    assert run.status == "completed" and len(data(run)) == 12 and np.allclose(data(run).A, pts.A)
    assert "design section is not used" in (run.path / "log.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("design,runs", [({"type": "ccd", "center_points": 3}, 11), ({"type": "csv", "path": "d.csv"}, 9)])
def test_ccd_and_csv_designs(tmp_path, design, runs):
    pd.DataFrame({"A": np.repeat([0, 5, 10], 3), "B": np.tile([0, 5, 10], 3)}).to_csv(tmp_path / "d.csv", index=False)
    run = run_pipeline(config(tmp_path, design=design, active_learning={"enabled": False}, sensitivity=None), simulator=sim)
    assert run.status == "completed" and len(data(run)) == runs


def test_residual_correction_hybrid_surrogate_pareto_and_explicit_settings(tmp_path):
    def two(points):
        a, b = (points["A"] - 5) / 5, (points["B"] - 5) / 5
        return {"y": 2 + a - b ** 2 + 0.6 * np.sin(3 * a), "z": 5 + a + 0.5 * b}

    cfg = config(tmp_path, responses=[{"name": "y"}, {"name": "z"}], design={"runs": 20}, active_learning={"enabled": False},
                 modeling={"validation": {"min_r2_pred": 0.3, "max_lof_alpha": None}},
                 residual_correction={"enabled": True, "learners": ["gp", "svr"]},
                 optimization={"goals": {"y": {"maximize": True}, "z": {"minimize": True}}, "surrogate": "hybrid", "method": "ga",
                               "pop_size": 20, "generations": 10, "pareto": True},
                 sensitivity={"sigma": {"A": 0.5}, "n": 300, "setting": "center", "before": {"A": 2, "B": 2}, "sobol": True,
                              "tornado": False})
    run = run_pipeline(cfg, simulator=two)
    assert run.status == "completed"
    info = load(run, "residual_summary.json")
    assert set(info) == {"y", "z"} and result(run, "residual_01_y.csv").is_file()
    assert result(run, "pareto.csv").is_file() and result(run, "sobol.csv").is_file() and not result(run, "tornado.csv").exists()
    assert load(run, "optimization.json")["surrogate"] == "hybrid" and load(run, "optimization.json")["method"] == "ga"
    assert load(run, "sensitivity.json")["after"] == {"A": 5.0, "B": 5.0} and load(run, "sensitivity.json")["before"] == {"A": 2.0, "B": 2.0}
    assert set(pd.read_csv(result(run, "sobol.csv"))["mode"]) == {"range", "distribution"}
    if info["y"]["corrected"]:
        assert "ml_uncalibrated" in {w["code"] for w in run.state["warnings"]}


def test_infeasible_goals_are_reported_not_hidden(tmp_path):
    run = run_pipeline(config(tmp_path, optimization={"goals": {"y": {"min": 100}}}, sensitivity=None,
                              active_learning={"enabled": False}), simulator=sim)
    opt = load(run, "optimization.json")
    assert run.status == "completed" and opt["feasible"] is False and opt["D"] == 0
    assert "optimization_infeasible" in {w["code"] for w in run.state["warnings"]}
