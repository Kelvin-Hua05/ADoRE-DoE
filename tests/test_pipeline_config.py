import copy
import inspect
import os
import pathlib
import subprocess
import sys

import pytest

import adore_doe as ad
from adore_doe import design, residual, rsm
from adore_doe.active_learning import ActiveLearner, MultiResponseStopping
from adore_doe.optimize import Bounds, Fixed, Maximize, Minimize, Range, Target, ValidationCriteria, solve_ga, solve_slsqp
from adore_doe.pipeline import (HIDEABLE_SECTIONS, PROTECTED_SECTIONS, ConfigError, PipelineConfig, load_config,
                                parse_config)
from adore_doe.sensitivity import InputDistribution, monte_carlo

# Synthetic minimal configuration used by the tests
BASE = {
    "version": 1,
    "project": {"name": "demo"},
    "factors": [{"name": "A", "low": 0, "high": 10}, {"name": "B", "low": 0, "high": 10}],
    "responses": [{"name": "y1"}, {"name": "y2"}],
    "design": {"runs": 8},
    "active_learning": {"stopping": {"n_max": 20}},
}


def cfg(**sections):
    d = copy.deepcopy(BASE)
    for key, value in sections.items():
        if value is None:
            d.pop(key, None)
        else:
            d[key] = value
    return d


def errors_of(data) -> str:
    with pytest.raises(ConfigError) as info:
        parse_config(data)
    return "\n".join(info.value.errors)


# ------------------------------------------------------------------ defaults
def test_minimal_configuration_gets_the_documented_defaults():
    c = parse_config(BASE)
    assert isinstance(c, PipelineConfig) and c.version == 1 and c.project.seed is None and c.project.output_dir == "runs"
    assert c.design.type == "i_optimal" and c.design.model == "quadratic" and c.simulation.mode == "manual"
    assert c.active_learning.enabled and c.active_learning.strategy == "ivr" and c.active_learning.batch_size == 1
    assert not c.residual_correction.enabled and not c.optimization.enabled and not c.sensitivity.enabled
    assert c.report.formats == ["html", "xlsx"] and c.report.language == "en" and c.report.hide_sections == []
    assert c.data.results_csv is None and c.response_names == ["y1", "y2"]


def default(func, name):
    return inspect.signature(func).parameters[name].default


def test_defaults_are_the_library_defaults_so_the_pipeline_cannot_silently_change_behaviour():
    c = parse_config(cfg(optimization={"goals": {"y1": {"maximize": True}}}, sensitivity={"sigma": {"A": 1.0}}))
    al, st, m, o, s, rc = (c.active_learning, c.active_learning.stopping, c.modeling, c.optimization, c.sensitivity,
                           c.residual_correction)
    assert c.design.n_starts == default(design.i_optimal, "n_starts") and c.design.center_points == default(design.ccd, "center_points")
    for name in ("strategy", "n_candidates", "n_integration", "min_distance", "n_restarts", "reestimate_hyperparameters"):
        assert getattr(al, name) == default(ActiveLearner, name), name
    for name in ("response_min_r2", "aggregate_r2", "aggregate_method", "weights", "consecutive", "n_min"):
        assert getattr(st, name) == default(MultiResponseStopping, name), name
    assert al.batch_size == default(MultiResponseStopping, "batch_size")
    assert (m.min_r2_pred, m.max_lof_alpha, m.min_df_resid) == (ValidationCriteria().min_r2_pred, ValidationCriteria().max_lof_alpha,
                                                                 ValidationCriteria().min_df_resid)
    assert m.model == default(rsm.fit, "model") and m.selection == default(rsm.fit, "selection")
    assert o.n_starts == default(solve_slsqp, "n_starts") and (o.pop_size, o.generations) == (default(solve_ga, "pop_size"), default(solve_ga, "generations"))
    for name in ("n", "include_residual", "coef_dist"):
        assert getattr(s, name) == default(monte_carlo, name), name
    assert s.truncate == default(InputDistribution, "truncate")
    assert rc.min_gain == default(residual.fit_hybrid, "min_gain") and rc.lam == default(residual.fit_hybrid, "lam")
    assert tuple(rc.learners) == default(residual.fit_hybrid, "learners")


def test_selection_defaults_match_select_terms():
    s = parse_config(cfg(modeling={"selection": {}})).modeling.selection
    for name in ("method", "criterion", "alpha_in", "alpha_out", "hierarchy"):
        assert s[name] == default(rsm.select_terms, name), name


# ------------------------------------------------------------------ the shipped example and round trips
EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / "examples" / "configs" / "ic_demo.yaml"


def test_example_file_loads_and_builds_library_objects():
    pytest.importorskip("yaml")
    c = load_config(EXAMPLE)
    assert c.project.name == "ic_demo" and c.base_dir == EXAMPLE.parent and c.sensitivity.setting == "optimum"
    f = c.factor_objects()
    assert [x.name for x in f] == ["Width", "Spacing", "Thickness"] and f[0].unit == "nm"
    goals = c.response_goals()
    assert isinstance(goals["Capacitance"], Target) and isinstance(goals["Resistance"], Minimize) and isinstance(goals["Delay"], Bounds)
    assert c.input_roles() == {"Thickness": Fixed(50.0)}
    assert c.spec_windows()["Capacitance"] == (pytest.approx(1.15), pytest.approx(1.45)) and c.spec_windows()["Delay"] == (None, 75.0)


def test_to_dict_and_to_yaml_round_trip_so_a_snapshot_can_be_reloaded(tmp_path):
    full = cfg(design={"type": "i_optimal", "runs": 9, "allow_replicates": True},
               modeling={"selection": {"criterion": "bic"}, "validation": {"max_lof_alpha": None, "min_r2_pred": 0.5}},
               residual_correction={"enabled": True, "learners": ["gp"], "lam": 0.5},
               optimization={"inputs": {"A": {"range": [1, 9], "minimize": True}, "B": {"fixed": 4}},
                             "goals": {"y1": {"maximize": {"low": 1.0}, "weight": 2}, "y2": {"min": 0, "max": 5}},
                             "surrogate": "hybrid", "method": "ga"},
               sensitivity={"sigma": {"A": 0.5}, "setting": {"A": 5, "B": 5}, "before": "center", "specs": {"y2": {"max": 5}}},
               report={"formats": ["html"], "language": "zh-TW", "hide_sections": ["equation"]})
    c = parse_config(full)
    assert parse_config(c.to_dict()) == c
    pytest.importorskip("yaml")
    path = tmp_path / "snapshot.yaml"
    path.write_text(c.to_yaml(), encoding="utf-8")
    assert load_config(path) == c
    roles = c.input_roles()
    assert isinstance(roles["A"], Range) and isinstance(roles["A"].goal, Minimize) and roles["B"] == Fixed(4.0)
    assert c.response_goals()["y1"] == Maximize(low=1.0, weight=2.0) and c.modeling.max_lof_alpha is None


# ------------------------------------------------------------------ errors are collected, located and helpful
def test_every_problem_is_reported_at_once_with_its_path_and_a_suggestion():
    bad = {"version": 1, "project": {"nme": "x"}, "factors": [{"name": "A", "low": 5, "high": 1}], "responses": [{"name": "y"}],
           "active_learning": {"stoping": {}}, "raport": {}}
    text = errors_of(bad)
    for part in ("project.name: is required", "did you mean 'name'", "factors[0]: low (5) must be smaller than high (1)",
                 "did you mean 'stopping'", "active_learning.stopping.n_max: is required", "raport: unknown key"):
        assert part in text, part


@pytest.mark.parametrize("change,expected", [
    (dict(version=None), "version: is required"),
    (dict(version=2), "only version 1"),
    (dict(factors=[]), "factors: is required"),
    (dict(factors=[{"name": "A", "low": 0, "high": 1}, {"name": "A", "low": 0, "high": 1}]), "used more than once"),
    (dict(responses=[{"name": "A"}]), "also a factor name"),
    (dict(project={"name": "a b"}), "folder name"),
    (dict(constraints=[{"A": 1}]), "constraints: not supported"),
    (dict(design={}), "design.runs: is required"),
    (dict(design={"runs": 5}), "must be >= 6"),
    (dict(design={"type": "ccd", "runs": 9}), "not used with a CCD"),
    (dict(design={"type": "csv"}), "design.path: is required"),
    (dict(active_learning={"stopping": {"n_max": 7}}), "smaller than the initial design"),
    (dict(active_learning={"stopping": {"n_max": 20, "n_min": 30}}), "exceeds n_max"),
    (dict(active_learning={"stopping": {"n_max": 20, "response_min_r2": 1.5}}), "<= 1"),
    (dict(active_learning={"stopping": {"n_max": 20, "weights": {"y1": 0.5, "y2": 0.5}}}), "only used with aggregate_method"),
    (dict(active_learning={"stopping": {"n_max": 20, "aggregate_r2": 0.9, "aggregate_method": "weighted_mean",
                                        "weights": {"y1": 0.9, "y2": 0.9}}}), "sum to 1"),
    (dict(active_learning={"strategy": "ei", "stopping": {"n_max": 20}}), "active_learning.strategy: must be one of"),
    (dict(active_learning={"batch_size": 1.5, "stopping": {"n_max": 20}}), "whole number"),
    (dict(simulation={"mode": "callable"}), "simulation.callable: is required"),
    (dict(simulation={"mode": "callable", "callable": "not a function"}), "module:function"),
    (dict(simulation={"callable": "m:f"}), "only used with mode = callable"),
    (dict(modeling={"model": "cubic"}), "modeling.model: must be one of"),
    (dict(modeling={"validation": {"min_r2_pred": 2}}), "<= 1"),
    (dict(residual_correction={"learners": ["rf"]}), "residual_correction.learners"),
    (dict(residual_correction={"lam": 2}), "residual_correction.lam"),
    (dict(report={"formats": ["pdf"]}), "report.formats"),
    (dict(report={"language": "fr"}), "report.language"),
])
def test_invalid_values_are_rejected_with_a_specific_message(change, expected):
    assert expected in errors_of(cfg(**change))


@pytest.mark.parametrize("opt,expected", [
    ({"goals": {}}, "at least one goal"),
    ({"goals": {"nope": {"maximize": True}}}, "not a response"),
    ({"inputs": {"Z": {"fixed": 1}}, "goals": {"y1": {"maximize": True}}}, "not a factor"),
    ({"goals": {"y1": {"maximize": True, "target": 1}}}, "exactly one of"),
    ({"goals": {"y1": {"target": 1}}}, "tol"),
    ({"goals": {"y1": {"maximize": True, "tol": 1}}}, "only belongs to a target"),
    ({"goals": {"y1": {"max": 1, "weight": 2}}}, "no effect on a hard"),
    ({"goals": {"y1": {"min": 3, "max": 1}}}, "low < high"),
    ({"goals": {"y1": {"maximize": {"low": 5, "target": 1}}}}, "low < target"),
    ({"goals": {"y1": {"maximize": {"best": 5}}}}, "unknown key"),
    ({"inputs": {"A": {"fixed": 99}}, "goals": {"y1": {"maximize": True}}}, "outside the factor range"),
    ({"inputs": {"A": {"range": [5, 20]}}, "goals": {"y1": {"maximize": True}}}, "inside [0, 10]"),
    ({"goals": {"y1": {"maximize": True}}, "pareto": True}, "at least two"),
    ({"goals": {"y1": {"maximize": True}}, "surrogate": "hybrid"}, "needs residual_correction.enabled"),
])
def test_optimization_rules(opt, expected):
    assert expected in errors_of(cfg(optimization=opt))


@pytest.mark.parametrize("sens,expected", [
    ({"sigma": {}}, "at least one factor"),
    ({"sigma": {"Z": 1}}, "not a factor"),
    ({"sigma": {"A": -1}}, ">= 0"),
    ({"sigma": {"A": 1}, "setting": "optimum"}, "needs the optimization section"),
    ({"sigma": {"A": 1}, "setting": {"A": 5}}, "sensitivity.setting.B: is required"),
    ({"sigma": {"A": 1}, "setting": {"A": 50, "B": 5}}, "<= 10"),
    ({"sigma": {"A": 1}, "specs": {"y1": {"maximize": True}}}, "specification is a window"),
    ({"sigma": {"A": 1}, "coef_dist": "uniform"}, "coef_dist"),
])
def test_sensitivity_rules(sens, expected):
    assert expected in errors_of(cfg(sensitivity=sens))


@pytest.mark.parametrize("section", PROTECTED_SECTIONS)
def test_warnings_status_validation_and_limitations_can_never_be_hidden(section):
    assert "cannot be hidden" in errors_of(cfg(report={"hide_sections": [section]}))


def test_other_sections_can_be_hidden_and_unknown_ones_are_rejected():
    assert parse_config(cfg(report={"hide_sections": list(HIDEABLE_SECTIONS)})).report.hide_sections == list(HIDEABLE_SECTIONS)
    assert "unknown section" in errors_of(cfg(report={"hide_sections": ["everything"]}))


def test_ccd_initial_run_count_and_disabled_active_learning():
    c = parse_config(cfg(design={"type": "ccd", "center_points": 3}, active_learning={"stopping": {"n_max": 11}}))
    assert c.design.type == "ccd"
    assert "smaller than the initial design (11 runs)" in errors_of(cfg(design={"type": "ccd", "center_points": 3},
                                                                       active_learning={"stopping": {"n_max": 10}}))
    off = parse_config(cfg(active_learning={"enabled": False}))
    assert not off.active_learning.enabled and off.active_learning.stopping.n_max is None


def test_paths_are_relative_to_the_configuration_folder(tmp_path):
    c = parse_config(cfg(data={"results_csv": "data/r.csv"}), base_dir=tmp_path)
    assert c.resolve_path(c.data.results_csv) == tmp_path / "data" / "r.csv"
    assert c.resolve_path(str(tmp_path / "abs.csv")) == tmp_path / "abs.csv"


def test_validation_never_imports_the_user_simulator():
    c = parse_config(cfg(simulation={"mode": "callable", "callable": "this_module_does_not_exist_123:run"}))
    assert c.simulation.callable == "this_module_does_not_exist_123:run" and "this_module_does_not_exist_123" not in sys.modules


# ------------------------------------------------------------------ YAML specifics
def write(tmp_path, text, name="c.yaml", encoding="utf-8"):
    p = tmp_path / name
    p.write_text(text, encoding=encoding)
    return p


YAML_OK = """version: 1
project: {name: demo}
factors: [{name: A, low: 0, high: 10}]
responses: [{name: y}]
design: {runs: 3}
active_learning: {stopping: {n_max: 10}}
"""


def test_yaml_duplicate_keys_are_errors(tmp_path):
    pytest.importorskip("yaml")
    with pytest.raises(ConfigError, match="duplicate key 'design'"):
        load_config(write(tmp_path, YAML_OK + "design: {runs: 5}\n"))


def test_yaml_quirks_scientific_notation_booleans_and_bom(tmp_path):
    pytest.importorskip("yaml")
    ok = YAML_OK + "residual_correction: {min_gain: 1e-2}\n"                      # PyYAML reads 1e-2 as a string
    assert load_config(write(tmp_path, ok)).residual_correction.min_gain == 0.01
    assert load_config(write(tmp_path, YAML_OK, "bom.yaml", "utf-8-sig")).project.name == "demo"     # Notepad's BOM
    with pytest.raises(ConfigError, match="put quotes around it"):
        load_config(write(tmp_path, YAML_OK.replace("{name: y}", "{name: on}"), "b.yaml"))


def test_yaml_is_loaded_safely_and_broken_files_are_reported(tmp_path):
    pytest.importorskip("yaml")
    evil = YAML_OK.replace("{name: demo}", "!!python/object/apply:os.system ['echo hacked']")
    with pytest.raises(ConfigError, match="safe"):
        load_config(write(tmp_path, evil))
    with pytest.raises(ConfigError, match="not valid"):
        load_config(write(tmp_path, "version: [1"))
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(tmp_path / "missing.yaml")
    with pytest.raises(ConfigError, match="empty or not a mapping"):
        load_config(write(tmp_path, "", "empty.yaml"))


def test_missing_pyyaml_gives_an_install_hint(tmp_path):
    src = os.path.dirname(os.path.dirname(ad.__file__))
    path = write(tmp_path, YAML_OK)
    code = ("import sys; sys.modules['yaml'] = None\n"
            "from adore_doe.pipeline import load_config\n"
            f"try:\n    load_config(r'{path}')\n"
            "except ImportError as e:\n    print('MSG', e)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": src})
    assert out.returncode == 0, out.stderr
    assert "adore-doe[pipeline]" in out.stdout
