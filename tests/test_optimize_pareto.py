import ast
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import adore_doe as ad
from adore_doe import design
from adore_doe import optimize as OPT
from adore_doe.optimize import (Bounds, Fixed, Maximize, Minimize, OptimizationProblem, Target, ValidatedSurrogate,
                                ValidationCriteria, crowding_distance, dominates, non_dominated_sort, pareto_nsga2)
from adore_doe.optimize.nsga2 import domination_matrix

FS = [ad.Factor("A", 0, 10), ad.Factor("B", 0, 10), ad.Factor("C", 0, 10)]
CRIT = ValidationCriteria(max_lof_alpha=None)


def surrogate(**fns):
    d = design.ccd(FS, center_points=3)
    for name, f in fns.items():
        d.add_response(name, f(d.coded))
    return ValidatedSurrogate.from_dataset(d, list(fns), criteria=CRIT)


def front_problem(**extra):
    s = surrogate(f1=lambda Z: Z[:, 0] ** 2, f2=lambda Z: (Z[:, 0] - 1) ** 2, **extra)
    return s, {"B": Fixed(5.0), "C": Fixed(5.0)}


# ------------------------------------------------------------------ dominance, sorting, crowding (hand examples)
def test_constrained_domination_rules():
    a, b = np.array([1.0, 1.0]), np.array([2.0, 2.0])
    assert dominates(a, 0.0, b, 0.0) and not dominates(b, 0.0, a, 0.0)
    assert not dominates(a, 0.0, a, 0.0)                                       # equal: nobody dominates
    assert not dominates(np.array([1.0, 3.0]), 0, np.array([2.0, 2.0]), 0)     # trade-off
    assert dominates(b, 0.0, a, 0.5) and not dominates(a, 0.5, b, 0.0)         # feasible beats infeasible, whatever F says
    assert dominates(b, 0.1, a, 0.5) and not dominates(a, 0.5, b, 0.1)         # both infeasible: smaller violation wins
    assert not dominates(a, 0.2, b, 0.2)


def test_non_dominated_sort_hand_example_and_constraints():
    F = np.array([[1, 5], [2, 3], [3, 1], [2, 4], [4, 4], [5, 5]], float)
    assert non_dominated_sort(F, np.zeros(6)) == [[0, 1, 2], [3], [4], [5]]
    viol = np.array([0, 0, 0, 0, 0, 0.0])
    viol[1] = 0.3                                                              # make the (2,3) point infeasible
    fr = non_dominated_sort(F, viol)
    assert fr[0] == [0, 2, 3] or set(fr[0]) == {0, 2} | ({3} if not dominates(F[0], 0, F[3], 0) and not dominates(F[2], 0, F[3], 0) else set())
    assert fr[-1] == [1] or 1 in fr[-1]                                         # the infeasible point comes after all feasible ones
    assert sorted(i for f in fr for i in f) == list(range(6))


def test_vectorised_domination_equals_the_scalar_rule():
    rng = np.random.default_rng(0)
    F = rng.random((50, 3))
    v = np.where(rng.random(50) < 0.3, rng.random(50), 0.0)
    D = domination_matrix(F, v)
    ref = np.array([[dominates(F[p], v[p], F[q], v[q]) if p != q else False for q in range(50)] for p in range(50)])
    assert np.array_equal(D, ref) and not D.diagonal().any()
    assert not (D & D.T).any()                                                  # antisymmetric


def test_crowding_distance_hand_example():
    F = np.array([[0, 3], [1, 2], [2, 1], [3, 0]], float)
    d = crowding_distance(F)
    assert np.isinf(d[0]) and np.isinf(d[3]) and d[1] == pytest.approx(4 / 3) and d[2] == pytest.approx(4 / 3)
    assert np.isinf(crowding_distance(F[:2])).all()
    crowded = crowding_distance(np.array([[0, 3], [1.0, 2.0], [1.1, 1.9], [3, 0]]))
    assert crowded[1] > crowded[2] or crowded[2] > crowded[1]                  # interior points differ


# ------------------------------------------------------------------ NSGA-II on a problem with a known front
def test_nsga2_recovers_the_analytic_pareto_front():
    s, inp = front_problem()
    r = pareto_nsga2(OptimizationProblem(s, inputs=inp, goals={"f1": Minimize(), "f2": Minimize()}), seed=1)
    f1, f2 = r.objectives["f1"].to_numpy(), r.objectives["f2"].to_numpy()
    assert len(r) >= 40 and r.feasible.all() and r.info["method"] == "nsga2" and r.info["n_front"] == len(r)
    assert np.abs(f2 - (1 - np.sqrt(np.maximum(f1, 0))) ** 2).max() < 2e-3          # f2 = (1 - sqrt f1)^2 on the front
    z1 = r.Z[:, 0]
    assert z1.min() < 0.03 and z1.max() > 0.97 and z1.min() > -0.01 and z1.max() < 1.01     # Pareto set z1 in [0, 1]
    assert np.all(np.diff(f1) >= -1e-12)                                                      # sorted along the first objective
    F = np.column_stack([f1, f2])
    assert not domination_matrix(F, np.zeros(len(F))).any()                                   # mutually non-dominated
    grid = np.linspace(0, 1, 21)
    assert all(np.min(np.abs(z1 - g)) < 0.05 for g in grid)                                   # the whole front is covered


def test_nsga2_is_reproducible_and_reports_natural_values():
    s, inp = front_problem()
    p = OptimizationProblem(s, inputs=inp, goals={"f1": Minimize(), "f2": Minimize()})
    a, b, c = (pareto_nsga2(p, pop_size=40, generations=30, seed=sd) for sd in (3, 3, 4))
    assert np.array_equal(a.Z, b.Z) and not np.array_equal(a.Z, c.Z)
    mix = surrogate(y1=lambda Z: Z[:, 0], y2=lambda Z: Z[:, 0] ** 2)                         # maximise y1, minimise y2
    m = pareto_nsga2(OptimizationProblem(mix, inputs=inp, goals={"y1": Maximize(), "y2": Minimize()}), pop_size=60, generations=60, seed=1)
    assert np.allclose(m.objectives["y1"], m.predicted["y1"]) and np.allclose(m.objectives["y2"], m.predicted["y2"])   # natural orientation
    assert m.Z[:, 0].min() > -0.02 and m.Z[:, 0].max() > 0.98                                 # z1 in [0, 1]
    t = surrogate(y1=lambda Z: Z[:, 0], y2=lambda Z: Z[:, 0] + 0.5)
    tg = pareto_nsga2(OptimizationProblem(t, inputs=inp, goals={"y1": Maximize(), "y2": Target(0.2, 1.0)}), pop_size=40, generations=40, seed=1)
    assert np.allclose(tg.objectives["y2"], np.abs(tg.predicted["y2"] - 0.2))                  # target objective = deviation


def test_hard_bounds_restrict_the_front_and_all_infeasible_problems_are_flagged():
    s = surrogate(f1=lambda Z: Z[:, 0] ** 2, f2=lambda Z: (Z[:, 0] - 1) ** 2, g=lambda Z: Z[:, 0])
    inp = {"B": Fixed(5.0), "C": Fixed(5.0)}
    r = pareto_nsga2(OptimizationProblem(s, inputs=inp, goals={"f1": Minimize(), "f2": Minimize(), "g": Bounds(high=0.5)}), seed=2)
    assert r.feasible.all() and r.Z[:, 0].max() <= 0.5 + 1e-6 and r.Z[:, 0].min() < 0.02
    imp = pareto_nsga2(OptimizationProblem(s, inputs=inp, goals={"f1": Minimize(), "f2": Minimize(), "g": Bounds(low=5.0)}), pop_size=30, generations=30, seed=2)
    assert not imp.feasible.any() and (imp.desirability == 0).all()
    assert imp.select("desirability") == int(np.argmin(imp.violation)) and imp.violation.min() > 0         # the closest point


def test_select_a_compromise_point():
    s, inp = front_problem()
    r = pareto_nsga2(OptimizationProblem(s, inputs=inp, goals={"f1": Minimize(), "f2": Minimize()}), seed=1)
    i = r.select("desirability")
    assert r.desirability[i] == r.desirability[r.feasible].max()
    k = r.select("knee")
    assert abs(r.Z[k, 0] - 0.5) < 0.06                                                        # symmetric problem: knee in the middle
    w = r.select("weights", weights=[1, 0])
    assert r.objectives["f1"].iloc[w] == r.objectives["f1"].min()                              # only f1 matters
    assert r.select("weights") == r.select("knee") or abs(r.Z[r.select("weights"), 0] - 0.5) < 0.06
    for bad in (dict(how="best"), dict(how="weights", weights=[1.0]), dict(how="weights", weights=[-1.0, 1.0])):
        with pytest.raises(ad.DesignError):
            r.select(**bad)
    df = r.to_dataframe()
    assert {"x:A", "y:f1", "D", "feasible", "extrapolating"} <= set(df.columns) and len(df) == len(r)
    assert not r.extrapolating.any()


def test_pareto_needs_two_objectives_and_free_inputs():
    s, inp = front_problem()
    with pytest.raises(ad.DesignError, match="at least two"):
        pareto_nsga2(OptimizationProblem(s, inputs=inp, goals={"f1": Minimize(), "f2": Bounds(high=1.0)}))
    with pytest.raises(ad.DesignError, match="fixed"):
        pareto_nsga2(OptimizationProblem(s, inputs={"A": Fixed(5.0), "B": Fixed(5.0), "C": Fixed(5.0)}, goals={"f1": Minimize(), "f2": Minimize()}))


# ------------------------------------------------------------------ pymoo adapter (optional dependency)
def test_pymoo_adapter_gives_a_clear_message_when_pymoo_is_missing():
    src = os.path.dirname(os.path.dirname(ad.__file__))
    code = ("import sys; sys.modules['pymoo'] = None\n"
            "from adore_doe.optimize import pareto_pymoo, solve_pymoo_ga\n"
            "try:\n    pareto_pymoo(None)\n"
            "except ImportError as e:\n    print('MSG', e)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": src})
    assert out.returncode == 0, out.stderr
    assert "adore-doe[opt]" in out.stdout


def test_pymoo_nsga2_front_matches_the_builtin_one_when_pymoo_is_installed():
    pytest.importorskip("pymoo")
    s, inp = front_problem()
    p = OptimizationProblem(s, inputs=inp, goals={"f1": Minimize(), "f2": Minimize()})
    r = OPT.pareto_pymoo(p, pop_size=60, generations=80, seed=1)
    f1, f2 = r.objectives["f1"].to_numpy(), r.objectives["f2"].to_numpy()
    assert len(r) >= 10 and np.abs(f2 - (1 - np.sqrt(np.maximum(f1, 0))) ** 2).max() < 1e-2
    g = OPT.solve_pymoo_ga(OptimizationProblem(surrogate(y=lambda Z: -(Z[:, 0] - 0.3) ** 2), goals={"y": Maximize()}), seed=1)
    assert abs(g.U[0] - 0.3) < 0.05


# ------------------------------------------------------------------ the optimiser never touches raw experiment data
def test_optimisation_modules_do_not_import_the_dataset_class():
    root = pathlib.Path(OPT.__file__).parent
    bad = []
    for f in root.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            mods = []
            if isinstance(node, ast.ImportFrom):
                mods = [("." * node.level) + (node.module or "")] + [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            if any(m.endswith("core.dataset") or m == "ExperimentDataset" for m in mods):
                bad.append((f.name, mods))
    assert bad == []
