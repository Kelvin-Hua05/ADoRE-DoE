import numpy as np
import pandas as pd
import pytest
from scipy import stats

import adore_doe as ad
from adore_doe import design, residual, rsm
from adore_doe.optimize import (Bounds, Fixed, Maximize, Minimize, OptimizationProblem, Target, ValidatedSurrogate,
                                ValidationCriteria, optimize)
from adore_doe.sensitivity import (InputDistribution, before_after, compare_settings, monte_carlo, sample_coefficients,
                                   specs_from_problem, uncertainty_decomposition, window)

FS = [ad.Factor("A", 0, 10), ad.Factor("B", 0, 10), ad.Factor("C", 0, 10)]
CRIT = ValidationCriteria(max_lof_alpha=None, min_r2_pred=0.5)
CENTER = {"A": 5.0, "B": 5.0, "C": 5.0}


def make(fn, noise=0.05, model="linear", seed=0, name="y"):
    d = design.ccd(FS, center_points=3)
    d.add_response(name, fn(d.coded) + noise * np.random.default_rng(seed).standard_normal(d.n_runs))
    return ValidatedSurrogate({name: rsm.fit(d, name, model=model)}, criteria=CRIT)


LIN = lambda Z: 2 + 3 * Z[:, 0] - 2 * Z[:, 1]


# ------------------------------------------------------------------ the input distribution
def test_input_distribution_truncation_fixed_inputs_and_common_random_numbers():
    dist = InputDistribution(FS, {"A": 2.0, "B": 3.0})
    u = np.random.default_rng(0).random((20000, 3))
    Z = dist.transform(u, {"A": 9.5, "B": 1.0, "C": 5.0})                              # means near the boundaries
    X = np.column_stack([f.from_coded(Z[:, j]) for j, f in enumerate(FS)])
    assert X[:, 0].min() >= 0 and X[:, 0].max() <= 10 and X[:, 1].min() >= 0 and np.allclose(X[:, 2], 5.0)   # inside the range; C constant
    a, b = (9.5 - 2 * 0 - 10) / 2.0, 0.0
    assert X[:, 0].mean() < 9.5 and X[:, 0].std() < 2.0                                  # truncation: mean pulled in, std shrinks
    ref = stats.truncnorm(a=(0 - 9.5) / 2.0, b=(10 - 9.5) / 2.0, loc=9.5, scale=2.0)
    assert X[:, 0].mean() == pytest.approx(ref.mean(), abs=0.03) and X[:, 0].std() == pytest.approx(ref.std(), abs=0.03)
    plain = InputDistribution(FS, {"A": 2.0}, truncate=False).transform(u, {"A": 9.5, "B": 1.0, "C": 5.0})
    assert FS[0].from_coded(plain[:, 0]).max() > 10                                      # untruncated normal leaves the range
    shifted = dist.transform(u, {"A": 5.0, "B": 5.0, "C": 5.0})
    assert np.corrcoef(Z[:, 0], shifted[:, 0])[0, 1] > 0.9                               # same u -> strongly coupled draws (CRN)
    assert np.array_equal(dist.transform(u, {"A": 9.5, "B": 1.0, "C": 5.0}), Z)         # same u and setting -> identical draws


def test_input_distribution_validation_and_sampling_modes():
    for bad in (dict(sigma={"Z": 1.0}), dict(sigma={"A": -1.0}), dict(sigma={"A": float("nan")})):
        with pytest.raises(ad.DesignError):
            InputDistribution(FS, **bad)
    dist = InputDistribution(FS, {"A": 1.0})
    with pytest.raises(ad.DesignError, match="outside the factor range"):
        dist.transform(np.full((3, 3), 0.5), {"A": 11.0, "B": 5.0, "C": 5.0})
    with pytest.raises(ad.DesignError, match="missing"):
        dist.transform(np.full((3, 3), 0.5), {"A": 1.0})
    rng = np.random.default_rng(1)
    for mode in ("random", "sobol"):
        u = dist.uniforms(256, np.random.default_rng(1), mode)
        assert u.shape == (256, 3) and u.min() >= 0 and u.max() <= 1
    with pytest.raises(ad.DesignError):
        dist.uniforms(10, rng, "grid")


# ------------------------------------------------------------------ coefficient uncertainty
def test_sampled_coefficients_have_the_regression_covariance_and_t_inflates_it():
    s = make(LIN, noise=0.3)
    b = s.base["y"]
    B = sample_coefficients(s, "y", 60000, 1)
    assert np.allclose(B.mean(axis=0), b.beta, atol=0.01)
    C = s.coef_covariance("y")
    assert np.allclose(np.cov(B.T), C, rtol=0.05, atol=0.03 * np.diag(C).max())           # sigma^2 (X'X)^-1 (off-diagonals ~ 0 here)
    T = sample_coefficients(s, "y", 60000, 1, "t")
    ratio = np.diag(np.cov(T.T)) / np.diag(s.coef_covariance("y"))
    assert np.allclose(ratio, b.df_resid / (b.df_resid - 2), rtol=0.15)                   # multivariate t: df / (df - 2)
    assert np.array_equal(sample_coefficients(s, "y", 100, 5), sample_coefficients(s, "y", 100, 5))
    with pytest.raises(ad.DesignError):
        sample_coefficients(s, "y", 10, 1, "laplace")


# ------------------------------------------------------------------ Monte-Carlo against analytic results (linear model)
def test_input_only_variation_matches_the_analytic_std():
    s = make(LIN)
    dist = InputDistribution(FS, {"A": 0.5, "B": 0.5}, truncate=False)
    r = monte_carlo(s, CENTER, dist, n=40000, include_coef=False, seed=1)
    b = s.base["y"].beta                                                                     # [b0, bA, bB, bC] in coded units
    sz = 0.5 / 5.0                                                                           # sigma in coded units
    want = np.sqrt((b[1] * sz) ** 2 + (b[2] * sz) ** 2)
    m = r.summary().loc["y"]
    assert m.STD == pytest.approx(want, rel=0.02) and m.Mean == pytest.approx(b[0], abs=0.01)
    assert m.CV == pytest.approx(m.STD / abs(m.Mean)) and m.P5 < m.P50 < m.P95
    assert m.P50 == pytest.approx(np.median(r.samples["y"])) and r.n == 40000 and r.flags["input"] and not r.flags["coefficients"]


def test_coefficient_only_uncertainty_matches_x_sigma_x_and_residual_adds_sigma_squared():
    s = make(LIN, noise=0.3)
    b = s.base["y"]
    r = monte_carlo(s, CENTER, None, n=60000, include_input=False, seed=2)
    f = np.array([1.0, 0.0, 0.0, 0.0])                                                      # the centre point: only the intercept
    want = np.sqrt(f @ s.coef_covariance("y") @ f)
    assert r.samples["y"].std() == pytest.approx(want, rel=0.03) and r.samples["y"].mean() == pytest.approx(b.beta[0], abs=0.01)
    pt = {"A": 8.0, "B": 2.0, "C": 5.0}
    z = s.to_coded(pt)
    f2 = np.array([1.0, z[0], z[1], z[2]])
    r2 = monte_carlo(s, pt, None, n=60000, include_input=False, seed=2)
    assert r2.samples["y"].std() == pytest.approx(np.sqrt(f2 @ s.coef_covariance("y") @ f2), rel=0.03)
    rr = monte_carlo(s, pt, None, n=60000, include_input=False, include_residual=True, seed=2)
    assert rr.samples["y"].var() == pytest.approx(r2.samples["y"].var() + b.sigma2, rel=0.04)     # new observation = model + scatter
    t = monte_carlo(s, pt, None, n=60000, include_input=False, coef_dist="t", seed=2)
    assert t.samples["y"].var() > r2.samples["y"].var() * 1.1


def test_both_sources_combine_and_decomposition_is_consistent():
    s = make(LIN, noise=0.4)
    dist = InputDistribution(FS, {"A": 0.5, "B": 0.5}, truncate=False)
    dec = uncertainty_decomposition(s, CENTER, dist, n=40000, seed=3).loc["y"]
    assert dec.Var_both == pytest.approx(dec.Var_input + dec.Var_model, rel=0.06)             # independent sources add (linear model)
    assert dec.share_input + dec.share_model == pytest.approx(1.0, abs=0.06) and 0 < dec.share_model < 1
    assert dec.Var_input == pytest.approx(monte_carlo(s, CENTER, dist, n=40000, include_coef=False, seed=3).samples["y"].var(ddof=1))


# ------------------------------------------------------------------ reproducibility and common random numbers
def test_seeded_streams_are_independent_across_sources():
    s = make(LIN)
    dist = InputDistribution(FS, {"A": 0.5, "B": 0.5})
    a, b = monte_carlo(s, CENTER, dist, n=500, seed=7), monte_carlo(s, CENTER, dist, n=500, seed=7)
    assert np.array_equal(a.samples["y"], b.samples["y"]) and a.seed == 7
    assert not np.array_equal(a.samples["y"], monte_carlo(s, CENTER, dist, n=500, seed=8).samples["y"])
    no_coef = monte_carlo(s, CENTER, dist, n=500, include_coef=False, seed=7)
    assert np.array_equal(a.inputs_coded, no_coef.inputs_coded)                            # toggling the model source keeps the x draws
    only_coef = monte_carlo(s, CENTER, None, n=500, include_input=False, seed=7)
    both_resid = monte_carlo(s, CENTER, dist, n=500, include_residual=True, seed=7)
    assert np.array_equal(a.inputs_coded, both_resid.inputs_coded) and not np.array_equal(a.samples["y"], both_resid.samples["y"])
    assert only_coef.inputs_coded.std(axis=0).max() == 0                                    # no input variation: constant x


def test_default_run_is_10000_simulations():
    s = make(LIN)
    r = monte_carlo(s, CENTER, InputDistribution(FS, {"A": 0.3}))
    assert r.n == 10_000 and r.samples["y"].shape == (10_000,) and r.flags["coefficients"] and not r.flags["residual"]


# ------------------------------------------------------------------ specifications and probabilities
def test_probability_of_meeting_specifications_and_joint_probability():
    d = design.ccd(FS, center_points=3)
    d.add_response("y1", 2 + 3 * d.coded[:, 0] - 2 * d.coded[:, 1] + 0.05 * np.random.default_rng(0).standard_normal(d.n_runs))
    d.add_response("y2", 1 + d.coded[:, 2] + 0.05 * np.random.default_rng(1).standard_normal(d.n_runs))
    s = ValidatedSurrogate({r: rsm.fit(d, r, model="linear") for r in ("y1", "y2")}, criteria=CRIT)
    dist = InputDistribution(FS, {"A": 0.6, "B": 0.6, "C": 0.6})
    specs = {"y1": Target(2.0, 0.5), "y2": Bounds(low=0.9)}
    r = monte_carlo(s, CENTER, dist, n=20000, specs=specs, seed=4)
    t = r.summary()
    y1, y2 = r.samples["y1"], r.samples["y2"]
    assert t.loc["y1", "P(meet)"] == pytest.approx(np.mean((y1 >= 1.5) & (y1 <= 2.5)))
    assert t.loc["y2", "P(meet)"] == pytest.approx(np.mean(y2 >= 0.9))
    j = r.joint_probability
    assert j == pytest.approx(np.mean((y1 >= 1.5) & (y1 <= 2.5) & (y2 >= 0.9))) and j <= t["P(meet)"].min() + 1e-12
    assert r.meets().dtype == bool and monte_carlo(s, CENTER, dist, n=100, seed=1).joint_probability != j and np.isnan(monte_carlo(s, CENTER, dist, n=100, seed=1).joint_probability)


def test_specification_windows_and_validation():
    assert window(Bounds(1.0, 2.0)) == (1.0, 2.0) and window(Target(5.0, 1.0)) == (4.0, 6.0)
    assert window(Maximize(low=3.0)) == (3.0, np.inf) and window(Minimize(high=7.0)) == (-np.inf, 7.0) and window((0, 1)) == (0.0, 1.0)
    for bad in (Maximize(), Minimize(), (2, 1), "x"):
        with pytest.raises(ad.DesignError):
            window(bad)
    s = make(LIN)
    dist = InputDistribution(FS, {"A": 0.3})
    with pytest.raises(ad.DesignError, match="unknown response"):
        monte_carlo(s, CENTER, dist, specs={"nope": (0, 1)})
    with pytest.raises(ad.DesignError, match="InputDistribution"):
        monte_carlo(s, CENTER, None)
    with pytest.raises(ad.DesignError):
        monte_carlo(s, CENTER, dist, n=1)
    with pytest.raises(ad.DesignError, match="ValidatedSurrogate"):
        monte_carlo(make(LIN).base["y"], CENTER, dist)
    sat = rsm.fit_arrays(np.array([[-1.0], [0.0], [1.0]]), np.array([1.0, 3.0, 2.0]), rsm.universe("quadratic", 1), ["A"], factors=[ad.Factor("A", 0, 10)])
    bad_s = ValidatedSurrogate({"y": sat}, on_fail="warn")
    with pytest.raises(ad.DesignError, match="no residual degrees"):
        monte_carlo(bad_s, {"A": 5.0}, None, include_input=False)


def test_specs_from_problem_and_hybrid_correction_offset():
    d = design.ccd(FS, center_points=3)
    d.add_response("y", 1 + d.coded[:, 0] + 0.02 * np.random.default_rng(0).standard_normal(d.n_runs))
    s = ValidatedSurrogate({"y": rsm.fit(d, "y", model="linear")}, criteria=CRIT)
    p = OptimizationProblem(s, goals={"y": Target(1.0, 0.4)})
    assert specs_from_problem(p) == {"y": (pytest.approx(0.6), pytest.approx(1.4))}
    d.add_response("h", 1 + d.coded[:, 0] + 2 * np.sin(3 * d.coded[:, 1]) + 0.02 * np.random.default_rng(1).standard_normal(d.n_runs))
    hyb = residual.fit(d, "h", seed=1, min_gain=0.0)
    sh = ValidatedSurrogate({"h": hyb}, criteria=ValidationCriteria(max_lof_alpha=None, min_r2_pred=-100.0), on_fail="warn")
    r = monte_carlo(sh, CENTER, None, n=2000, include_input=False, include_coef=False, seed=1)
    assert r.samples["h"][0] == pytest.approx(float(hyb.predict(sh.to_coded(CENTER)[None, :])[0]))     # hybrid mean incl. correction
    assert r.info["uncalibrated_ml"] == (["h"] if hyb.corrected else [])


# ------------------------------------------------------------------ before / after and robustness
def peaked():
    return make(lambda Z: 5 - 4 * Z[:, 0] ** 2 + 0.5 * Z[:, 1], model="quadratic", noise=0.02)


def test_flat_optimum_is_more_robust_than_a_steep_setting():
    s = peaked()
    dist = InputDistribution(FS, {"A": 0.8, "B": 0.0})
    cmp = compare_settings(s, {"steep": {"A": 8.5, "B": 5.0, "C": 5.0}, "flat": {"A": 5.0, "B": 5.0, "C": 5.0}}, dist, n=20000, seed=1,
                           specs={"y": Bounds(low=4.5)}, include_coef=True)
    st = cmp.summary
    assert st.loc[("flat", "y"), "STD"] < 0.5 * st.loc[("steep", "y"), "STD"]                      # zero slope at the optimum
    assert cmp.joint["flat"] > cmp.joint["steep"] and list(cmp.ranking.index) == ["flat", "steep"]
    assert cmp.ranking.loc["flat", "rank"] == 1
    dl = cmp.deltas("steep", "flat")
    assert dl.loc["y", "STD_ratio"] < 0.5 and dl.loc["y", "P(meet)_change"] > 0 and dl.loc["y", "mean_shift"] > 0
    nospec = compare_settings(s, {"steep": {"A": 8.5, "B": 5.0, "C": 5.0}, "flat": CENTER}, dist, n=2000, seed=1)
    assert list(nospec.ranking.index) == ["flat", "steep"] and np.isnan(nospec.joint).all()        # without specs: ranked by CV


def test_identical_settings_give_identical_results_common_random_numbers():
    s = peaked()
    dist = InputDistribution(FS, {"A": 0.8})
    cmp = compare_settings(s, {"one": CENTER, "two": dict(CENTER)}, dist, n=3000, seed=2)
    assert np.array_equal(cmp.results["one"].samples["y"], cmp.results["two"].samples["y"])
    with pytest.raises(ad.DesignError):
        compare_settings(s, {"only": CENTER}, dist)


def test_before_after_accepts_an_optimisation_result():
    d = design.ccd(FS, center_points=3)
    d.add_response("y", 5 - 4 * (d.coded[:, 0] - 0.2) ** 2 + 0.02 * np.random.default_rng(0).standard_normal(d.n_runs))
    s = ValidatedSurrogate({"y": rsm.fit(d, "y", model="quadratic")}, criteria=CRIT)
    res = optimize(OptimizationProblem(s, goals={"y": Maximize()}), seed=1)
    start = {"A": 9.0, "B": 5.0, "C": 5.0}
    dist = InputDistribution(FS, {"A": 0.5, "B": 0.5, "C": 0.5})
    ba = before_after(s, start, res, dist, n=8000, seed=3, specs={"y": Bounds(low=4.5)})
    assert ba.names == ["before", "after"]
    t = ba.summary
    assert t.loc[("after", "y"), "Mean"] > t.loc[("before", "y"), "Mean"]
    assert t.loc[("after", "y"), "P(meet)"] > t.loc[("before", "y"), "P(meet)"] and ba.joint["after"] > ba.joint["before"]
    assert ba.results["after"].setting == res.setting
