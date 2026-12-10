import numpy as np
import pytest

import adore_doe as ad
from adore_doe import design
from adore_doe.optimize import (Bounds, Fixed, Free, Maximize, Minimize, OptimizationProblem, Range, Target,
                                ValidatedSurrogate, ValidationCriteria, optimize, solve_ga, solve_slsqp)
from adore_doe.optimize.solvers import polynomial_mutation, sbx_crossover

FS = [ad.Factor("A", 0, 10), ad.Factor("B", 0, 10), ad.Factor("C", 0, 10)]
CRIT = ValidationCriteria(max_lof_alpha=None)


def surrogate(**fns):
    d = design.ccd(FS, center_points=3)
    for name, f in fns.items():
        d.add_response(name, f(d.coded))
    return ValidatedSurrogate.from_dataset(d, list(fns), criteria=CRIT)


PEAK = lambda Z: -(Z[:, 0] - 0.3) ** 2 - (Z[:, 1] + 0.2) ** 2            # maximum at z = (0.3, -0.2), C irrelevant
ZOPT = np.array([0.3, -0.2])


def z_of(res):
    return np.array([res.coded["A"], res.coded["B"], res.coded["C"]])


# ------------------------------------------------------------------ analytic optima
@pytest.mark.parametrize("method,tol", [("slsqp", 1e-4), ("ga", 5e-2)])
def test_maximize_finds_the_analytic_optimum(method, tol):
    r = optimize(OptimizationProblem(surrogate(y=PEAK), goals={"y": Maximize()}), method=method, seed=1)
    assert r.feasible and r.D > 0.999 and r.method == method
    assert np.allclose(z_of(r)[:2], ZOPT, atol=tol)
    assert r.actual["A"] == pytest.approx(5 + 5 * 0.3, abs=10 * tol) and r.warnings == []
    assert r.info["n_evals"] > 0 and r.problem.n_free == 3


def test_unconstrained_inputs_are_free_and_flat_ones_are_recentred():
    p = OptimizationProblem(surrogate(y=PEAK), goals={"y": Maximize()})
    r = optimize(p, method="ga", seed=1)
    assert r.coded["C"] == pytest.approx(0.0, abs=1e-9) and r.actual["C"] == pytest.approx(5.0)       # C is irrelevant -> centre
    raw = optimize(p, method="ga", seed=1, recenter_flat_inputs=False)
    assert abs(raw.coded["C"]) > 1e-3 and raw.D == pytest.approx(r.D, abs=2e-3)                         # same quality, arbitrary C
    assert p.input_roles == {"A": "free", "B": "free", "C": "free"}


def test_fixed_inputs_leave_the_decision_vector_and_the_rest_re_optimise():
    p = OptimizationProblem(surrogate(y=PEAK), inputs={"A": Fixed(8.0)}, goals={"y": Maximize()})
    r = optimize(p, seed=1)
    assert p.n_free == 2 and p.free_names == ["B", "C"] and r.actual["A"] == 8.0 and r.coded["A"] == pytest.approx(0.6)
    assert r.coded["B"] == pytest.approx(-0.2, abs=1e-4) and r.feasible
    assert r.predicted["y"] == pytest.approx(-(0.6 - 0.3) ** 2, abs=1e-6)


def test_sub_range_restricts_the_search_and_the_optimum_moves_to_its_edge():
    p = OptimizationProblem(surrogate(y=PEAK), inputs={"A": Range(7.5, 10.0)}, goals={"y": Maximize()})   # z in [0.5, 1]
    r = optimize(p, seed=1)
    assert r.coded["A"] == pytest.approx(0.5, abs=1e-6) and any("edge" in w and "'A'" in w for w in r.warnings)


def test_target_is_a_band_not_an_equality():
    s = surrogate(y=lambda Z: Z[:, 0] + Z[:, 1])
    r = optimize(OptimizationProblem(s, goals={"y": Target(0.8, 0.3)}), seed=2)
    assert r.feasible and r.predicted["y"] == pytest.approx(0.8, abs=1e-3) and r.D > 0.99
    p = OptimizationProblem(s, inputs={"A": Fixed(10.0)}, goals={"y": Target(0.5, 0.2)})        # A = +1 -> y = 1 + z2, z2 in [-1, 1]
    assert optimize(p, seed=2).predicted["y"] == pytest.approx(0.5, abs=1e-3)
    far = optimize(OptimizationProblem(s, goals={"y": Target(5.0, 0.5)}), seed=2)                  # y <= 2: unreachable
    assert not far.feasible and far.D == 0 and "y" in far.violations and "INFEASIBLE" in far.warnings[0]
    assert far.predicted["y"] > 1.9                                                                  # closest = the largest y


# ------------------------------------------------------------------ compromise between responses
def grid_best(problem, n=41):
    g = np.linspace(*problem.bounds[0][:1], n)
    axes = [np.linspace(lo, hi, n) for lo, hi in zip(*problem.bounds)]
    U = np.array(np.meshgrid(*axes)).reshape(len(axes), -1).T
    ev = problem.evaluate(U)
    f = problem.objective(U)
    i = int(np.argmin(f))
    return U[i], ev.D[i], f[i]


@pytest.mark.parametrize("w1,expected", [(1.0, 0.0), (2.0, 1 / 3)])
def test_conflicting_responses_give_the_weighted_compromise_and_match_an_exhaustive_grid(w1, expected):
    s = surrogate(y1=lambda Z: Z[:, 0], y2=lambda Z: -Z[:, 0])
    p = OptimizationProblem(s, inputs={"B": Fixed(5.0), "C": Fixed(5.0)}, goals={"y1": Maximize(weight=w1), "y2": Maximize()})
    r = optimize(p, seed=3)
    assert r.coded["A"] == pytest.approx(expected, abs=1e-4)                  # argmax of d1^(w1/(w1+1)) d2^(1/(w1+1)), by hand
    _, D_grid, f_grid = grid_best(p, 201)
    assert r.D >= D_grid - 1e-9 and r.info["f"] <= f_grid + 1e-9


def test_hard_bounds_cut_the_feasible_region_and_shape_the_optimum():
    s = surrogate(y1=lambda Z: Z[:, 0], y2=lambda Z: 1 - Z[:, 0])
    p = OptimizationProblem(s, inputs={"B": Fixed(5.0), "C": Fixed(5.0)}, goals={"y1": Maximize(), "y2": Bounds(low=0.6)})
    r = optimize(p, seed=1)
    assert r.feasible and r.coded["A"] == pytest.approx(0.4, abs=1e-6) and r.predicted["y2"] == pytest.approx(0.6, abs=1e-6)
    assert r.D == pytest.approx((0.4 + 1) / 2, abs=1e-6) and "y2" not in r.desirabilities or r.desirabilities["y2"] == 1.0
    imp = OptimizationProblem(s, inputs={"B": Fixed(5.0), "C": Fixed(5.0)}, goals={"y1": Maximize(), "y2": Bounds(low=5.0)})
    bad = optimize(imp, seed=1)
    assert not bad.feasible and bad.D == 0 and bad.violations["y2"] > 0 and "INFEASIBLE" in bad.warnings[0]
    assert bad.coded["A"] == pytest.approx(-1.0, abs=1e-6)                    # closest to y2 >= 5 is the smallest A
    assert bad.D == 0                                                         # an infeasible point has D = 0
    # The objectives alone can score > 0 while the point is infeasible: y1 depends on A, the violated bound only on B.
    s3 = surrogate(y1=lambda Z: Z[:, 0], y3=lambda Z: Z[:, 1])
    q = OptimizationProblem(s3, inputs={"C": Fixed(5.0)}, goals={"y1": Maximize(), "y3": Bounds(low=5.0)})
    far = optimize(q, seed=1)
    assert not far.feasible and far.D == 0 and far.info["D_objectives"] == pytest.approx(1.0, abs=1e-6)
    assert far.coded["A"] == pytest.approx(1.0, abs=1e-6) and far.coded["B"] == pytest.approx(1.0, abs=1e-6)   # best y1, closest y3


def test_goals_on_inputs():
    flat = surrogate(y=lambda Z: Z[:, 0])
    p = OptimizationProblem(flat, inputs={"C": Minimize()}, goals={"y": Maximize()})
    r = optimize(p, seed=1)
    assert r.actual["C"] == pytest.approx(0.0, abs=1e-6) and r.coded["A"] == pytest.approx(1.0, abs=1e-6)   # C as small as possible
    q = OptimizationProblem(flat, inputs={"B": Range(2.0, 6.0, goal=Maximize())}, goals={"y": Maximize()})
    assert optimize(q, seed=1).actual["B"] == pytest.approx(6.0, abs=1e-6)                                  # maximise inside the sub-range
    t = OptimizationProblem(flat, inputs={"C": Target(3.0, 1.0)}, goals={"y": Maximize()})
    assert optimize(t, seed=1).actual["C"] == pytest.approx(3.0, abs=1e-4)
    only = OptimizationProblem(flat, inputs={"C": Minimize()}, goals={})
    assert optimize(only, seed=1).actual["C"] == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------ extrapolation, reliability, reproducibility
def test_optimum_beyond_the_validated_runs_is_flagged_as_extrapolation():
    d = design.ccd(FS, center_points=3)
    sub = ad.ExperimentDataset(FS, 0.5 * d.coded)                                   # runs only cover |z| <= 0.5
    sub.add_response("y", sub.coded[:, 0] + 0.5 * sub.coded[:, 1])
    s = ValidatedSurrogate.from_dataset(sub, ["y"], criteria=CRIT)
    r = optimize(OptimizationProblem(s, goals={"y": Maximize()}), seed=1)
    assert r.coded["A"] == pytest.approx(1.0, abs=1e-6)                              # the optimiser happily goes to the corner ...
    assert r.extrapolation["extrapolating"] and r.extrapolation["max_leverage_ratio"] > 1.5
    assert any("EXTRAPOLATION" in w for w in r.warnings)                             # ... and the result says so
    inside = optimize(OptimizationProblem(surrogate(y=PEAK), goals={"y": Maximize()}), seed=1)
    assert not inside.extrapolation["extrapolating"]


def test_multi_start_reports_how_many_starts_found_the_best_and_handles_several_optima():
    s = surrogate(y=lambda Z: Z[:, 0] ** 2)                                             # two maxima: z1 = -1 and +1
    out = solve_slsqp(OptimizationProblem(s, goals={"y": Maximize()}), n_starts=12, seed=4)
    assert out.info["n_starts"] == 12 and 1 <= out.info["starts_reaching_best"] <= 12 and out.f == pytest.approx(-1.0, abs=1e-6)
    assert abs(abs(out.U[0]) - 1.0) < 1e-6


@pytest.mark.parametrize("method", ["slsqp", "ga"])
def test_reproducible_and_inside_the_bounds(method):
    p = OptimizationProblem(surrogate(y=PEAK), inputs={"A": Range(2.0, 9.0)}, goals={"y": Maximize()})
    a, b, c = (optimize(p, method=method, seed=s) for s in (7, 7, 8))
    assert a.actual == b.actual and a.D == b.D
    for r in (a, c):
        assert 2.0 - 1e-9 <= r.actual["A"] <= 9.0 + 1e-9 and all(-1 - 1e-9 <= v <= 1 + 1e-9 for v in r.coded.values())


def test_ga_history_never_gets_worse_and_improves():
    p = OptimizationProblem(surrogate(y=PEAK), goals={"y": Maximize()})
    out = solve_ga(p, pop_size=30, generations=40, seed=5, polish=False)
    h = np.array(out.history)
    assert len(h) == 41 and np.all(np.diff(h) <= 1e-12) and h[-1] < h[0] + 1e-12                     # elitism
    assert out.info["polished"] is False and out.n_evals >= 30 * 41


def test_ga_operators_stay_inside_the_bounds():
    rng = np.random.default_rng(0)
    lo, hi = np.array([-1.0, 0.0, -0.5]), np.array([1.0, 2.0, 0.5])
    for _ in range(300):
        p1, p2 = rng.uniform(lo, hi), rng.uniform(lo, hi)
        c1, c2 = sbx_crossover(p1, p2, lo, hi, rng)
        assert np.all(c1 >= lo - 1e-12) and np.all(c1 <= hi + 1e-12) and np.all(c2 >= lo - 1e-12) and np.all(c2 <= hi + 1e-12)
        m = polynomial_mutation(p1, lo, hi, rng, prob=1.0)
        assert np.all(m >= lo - 1e-12) and np.all(m <= hi + 1e-12)
    p = np.array([0.2, 1.0, 0.1])
    assert np.array_equal(polynomial_mutation(p, lo, hi, rng, prob=0.0), p)
    c1, c2 = sbx_crossover(p, p, lo, hi, rng)
    assert np.allclose(c1, p) and np.allclose(c2, p)


# ------------------------------------------------------------------ the surrogate is the only door
def test_raw_data_and_bad_specifications_are_rejected():
    d = design.ccd(FS, center_points=3)
    d.add_response("y", PEAK(d.coded))
    with pytest.raises(ad.DesignError, match="Raw experiment data"):
        OptimizationProblem(d, goals={"y": Maximize()})                                   # a dataset is not a surrogate
    s = surrogate(y=PEAK)
    for kw in (dict(inputs={"Z": Fixed(1.0)}, goals={"y": Maximize()}), dict(goals={"nope": Maximize()}), dict(goals={}),
               dict(inputs={"A": Fixed(99.0)}, goals={"y": Maximize()}), dict(inputs={"A": Range(-5, 5)}, goals={"y": Maximize()}),
               dict(goals={"y": "max"}), dict(inputs={"A": 3.0}, goals={"y": Maximize()})):
        with pytest.raises(ad.DesignError):
            OptimizationProblem(s, **kw)
    with pytest.raises(ad.DesignError):
        optimize(OptimizationProblem(s, goals={"y": Maximize()}), method="newton")
    with pytest.raises(ad.DesignError):
        optimize("problem")


def test_result_table_and_description():
    r = optimize(OptimizationProblem(surrogate(y=PEAK), inputs={"A": Fixed(6.0)}, goals={"y": Maximize()}), seed=1)
    t = r.table().set_index("name")
    assert t.loc["A", "role/goal"] == "fixed = 6" and t.loc["A", "value"] == 6.0 and t.loc["y", "role/goal"] == "maximize"
    assert list(r.table().kind) == ["input", "input", "input", "response"] and r.setting == r.actual
