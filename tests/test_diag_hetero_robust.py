import numpy as np
import pandas as pd
import pytest
from scipy import stats

import adore_doe as ad
from adore_doe import design, rsm
from adore_doe.diagnostics import (breusch_pagan, hc3_covariance, koenker_lm, robust_coef_table, transform_diagnostics)
from adore_doe.optimize import Maximize, OptimizationProblem, ValidatedSurrogate, ValidationCriteria, optimize
from adore_doe.rsm import terms as T

TERMS = T.universe("quadratic", 2)
BETA = np.array([1.0, 0.6, -0.4, 0.2, 0.3, -0.2])
NAMES = ["a", "b"]


def make(seed, n=40, het=0.0, kind="normal", sd=0.3):
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-1, 1, (n, 2))
    eta = T.expand(Z, TERMS) @ BETA
    s = sd * np.exp(het * eta / np.std(eta)) if het else sd
    y = eta + s * rng.standard_normal(n) if kind == "normal" else np.exp(0.3 * eta + 0.05 * rng.standard_normal(n))
    return rsm.fit_arrays(Z, y, TERMS, NAMES)


# ------------------------------------------------------------------ Breusch-Pagan (Koenker)
def test_koenker_helper_on_a_perfect_and_a_hand_computed_case():
    w = np.arange(1.0, 9.0)
    W = np.column_stack([np.ones(8), w])
    lm, df, r2 = koenker_lm(2 + 3 * w, W)
    assert r2 == pytest.approx(1.0) and lm == pytest.approx(8.0) and df == 1                # u exactly linear in W: LM = n
    u = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 5.0, 8.0])
    lm2, df2, r22 = koenker_lm(u, W)
    slope = np.sum((w - w.mean()) * (u - u.mean())) / np.sum((w - w.mean()) ** 2)
    r2_hand = slope ** 2 * np.sum((w - w.mean()) ** 2) / np.sum((u - u.mean()) ** 2)
    assert r22 == pytest.approx(r2_hand) and lm2 == pytest.approx(8 * r2_hand) and df2 == 1
    assert koenker_lm(np.ones(8), W)[2] == 0.0                                              # constant u: R^2 defined as 0


@pytest.mark.parametrize("kind,df", [("fitted", 1), ("model", 5)])
def test_breusch_pagan_equals_the_manual_auxiliary_regression(kind, df):
    r = make(3)
    W = np.column_stack([np.ones(r.n), r.fitted]) if kind == "fitted" else r.X
    u = r.resid ** 2
    beta = np.linalg.lstsq(W, u, rcond=None)[0]
    r2 = 1 - np.sum((u - W @ beta) ** 2) / np.sum((u - u.mean()) ** 2)
    h = breusch_pagan(r, kind)
    assert h.applicable and h.kind == kind and h.df == df and h.n == r.n
    assert h.statistic == pytest.approx(r.n * r2) and h.p_value == pytest.approx(stats.chi2.sf(r.n * r2, df)) and h.r2_aux == pytest.approx(r2)
    assert h.significant(1.0) and not h.significant(0.0)


def test_breusch_pagan_size_and_power_by_simulation():
    """Measured with 600 data sets (n = 40 / 80): size 3.7-6.3 % at the nominal 5 %; power 70 % (fitted) and 84-99.7 % (model)."""
    size = [0, 0]
    for s in range(400):
        r = make(s, n=60)
        size[0] += breusch_pagan(r, "fitted").significant()
        size[1] += breusch_pagan(r, "model").significant()
    assert 0.02 <= size[0] / 400 <= 0.10 and 0.02 <= size[1] / 400 <= 0.10
    power = [0, 0]
    for s in range(150):
        r = make(1000 + s, n=80, het=1.0)
        power[0] += breusch_pagan(r, "fitted").significant()
        power[1] += breusch_pagan(r, "model").significant()
    assert power[0] / 150 >= 0.55 and power[1] / 150 >= 0.85


def test_breusch_pagan_limits_are_reported():
    sat = rsm.fit_arrays(np.array([[-1.0], [0.0], [1.0]]), np.array([1.0, 3.0, 2.0]), T.universe("quadratic", 1), ["x"])
    h = breusch_pagan(sat)
    assert not h.applicable and "degrees of freedom" in h.reason and not h.significant()
    icpt = rsm.fit_arrays(np.zeros((10, 1)), np.arange(10.0), [(0,)], ["x"])
    for kind in ("fitted", "model"):
        z = breusch_pagan(icpt, kind)
        assert not z.applicable and "no variation" in z.reason
    assert breusch_pagan(make(1, n=15)).low_power and not breusch_pagan(make(1, n=60), "fitted").low_power
    assert breusch_pagan(make(1, n=18), "model").low_power and not breusch_pagan(make(1, n=60), "model").low_power
    with pytest.raises(ValueError):
        breusch_pagan(make(1), "white")


def test_breusch_pagan_cross_check_against_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.diagnostic")
    r = make(4, n=50, het=0.8)
    for kind, W in (("fitted", np.column_stack([np.ones(r.n), r.fitted])), ("model", r.X)):
        lm, p, _, _ = sm.het_breuschpagan(r.resid, W)                                      # robust=True is the Koenker version
        h = breusch_pagan(r, kind)
        assert h.statistic == pytest.approx(lm, rel=1e-8) and h.p_value == pytest.approx(p, rel=1e-8)


# ------------------------------------------------------------------ HC3
def test_hc3_matches_the_matrix_formula_and_leaves_ols_untouched():
    r = make(2, n=30)
    beta0, se0, resid0 = r.beta.copy(), r.se.copy(), r.resid.copy()
    X, e = r.X, r.resid
    h = np.diag(X @ np.linalg.inv(X.T @ X) @ X.T)
    A = np.linalg.inv(X.T @ X)
    cov = A @ (X.T @ np.diag(e ** 2 / (1 - h) ** 2) @ X) @ A
    got, reason = hc3_covariance(r)
    assert reason == "" and np.allclose(got, cov, rtol=1e-10, atol=1e-14) and np.allclose(got, got.T)
    t = robust_coef_table(r)
    se = np.sqrt(np.diag(cov))
    assert list(t.columns) == ["Term", "Coefficient", "StdErr_OLS", "StdErr_HC3", "SE_ratio", "CI_low", "CI_high", "t", "p", "p_OLS"]
    assert np.allclose(t.StdErr_HC3, se) and np.allclose(t.StdErr_OLS, r.se) and np.allclose(t.SE_ratio, se / r.se)
    assert np.allclose(t.Coefficient, r.beta) and np.allclose(t.p_OLS, r.pvalue)
    tc = stats.t.ppf(1 - r.alpha / 2, r.df_resid)
    assert np.allclose(t.CI_low, r.beta - tc * se) and np.allclose(t.CI_high, r.beta + tc * se)
    assert np.allclose(t.p, 2 * stats.t.sf(np.abs(r.beta / se), r.df_resid)) and t.attrs["kind"] == "HC3" and t.attrs["reason"] == ""
    assert np.array_equal(r.beta, beta0) and np.array_equal(r.se, se0) and np.array_equal(r.resid, resid0)    # OLS untouched
    assert np.allclose(r.robust_coef_table().StdErr_HC3, t.StdErr_HC3)                                       # method == function


def test_hc3_inflates_the_standard_error_only_when_the_variance_is_not_constant():
    terms = T.universe("linear", 1)

    def slope_ratio(seed, het):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1, 1, (400, 1))
        sd = 0.2 + 1.5 * np.abs(x[:, 0]) if het else 0.5
        return rsm.fit_arrays(x, 1 + 2 * x[:, 0] + sd * rng.standard_normal(400), terms, ["x"]).robust_coef_table().SE_ratio.to_numpy()

    homo = np.array([slope_ratio(s, False) for s in range(15)])
    hetero = np.array([slope_ratio(s, True) for s in range(15)])
    assert homo.min() > 0.85 and homo.max() < 1.2                                       # measured 0.93 - 1.06
    assert hetero[:, 1].min() > 1.1 and hetero[:, 1].mean() > 1.2                       # measured 1.20 - 1.38 for the slope


def test_hc3_undefined_cases_are_reported_not_hidden():
    Z = np.array([[-1.0], [-1.0], [0.0], [0.0], [1.0]])                                  # one run alone at x = 1: leverage 1
    r = rsm.fit_arrays(Z, np.array([1.0, 1.2, 0.1, 0.0, 1.1]), T.universe("quadratic", 1), ["x"])
    assert r.leverage.max() > 1 - 1e-9
    with pytest.warns(ad.InferenceWarning, match="not defined"):
        t = robust_coef_table(r)
    assert t.StdErr_HC3.isna().all() and t.p.isna().all() and "leverage 1" in t.attrs["reason"]
    assert np.allclose(t.Coefficient, r.beta) and np.allclose(t.StdErr_OLS, r.se)         # the OLS part is still there
    sat = rsm.fit_arrays(np.array([[-1.0], [0.0], [1.0]]), np.array([1.0, 3.0, 2.0]), T.universe("quadratic", 1), ["x"])
    with pytest.warns(ad.InferenceWarning):
        s = sat.robust_coef_table()
    assert s.StdErr_HC3.isna().all() and "degrees of freedom" in s.attrs["reason"]
    assert hc3_covariance(sat)[0] is None
    with pytest.raises(ValueError, match="HC3"):
        robust_coef_table(make(1), "HC0")


def test_hc3_cross_check_against_statsmodels():
    smapi = pytest.importorskip("statsmodels.api")
    r = make(5, n=45, het=0.7)
    fit = smapi.OLS(r.y, r.X).fit().get_robustcov_results(cov_type="HC3")
    cov, _ = hc3_covariance(r)
    assert np.allclose(cov, fit.cov_params(), rtol=1e-8, atol=1e-12) and np.allclose(robust_coef_table(r).StdErr_HC3, fit.bse, rtol=1e-8)


# ------------------------------------------------------------------ recommendations
def test_recommendations_for_known_situations():
    ln = make(1, n=60, kind="lognormal")
    t = transform_diagnostics(ln)
    assert "diagnostics_only" in t.codes() and t.response_scale == "original"
    assert "boxcox_log_suggested" in t.codes() or "boxcox_power_suggested" in t.codes()
    # additive errors with an informative profile: lambda = 1 inside the interval (measured 20/20; 5 % of data sets
    # would be expected to miss, so 8 of 10 is required)
    none_needed = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        Z = rng.uniform(-1, 1, (60, 2))
        add = rsm.fit_arrays(Z, 5.0 + T.expand(Z, TERMS) @ BETA + 0.2 * rng.standard_normal(60), TERMS, NAMES)
        none_needed += "boxcox_none_needed" in transform_diagnostics(add).codes()
    assert none_needed >= 8
    rng = np.random.default_rng(2)
    Z = rng.uniform(-1, 1, (60, 2))
    neg = rsm.fit_arrays(Z, T.expand(Z, TERMS) @ BETA - 3.0 + 0.3 * rng.standard_normal(60), TERMS, NAMES)     # shifted: y < 0 for most runs
    assert neg.y.min() < 0
    tn = transform_diagnostics(neg)
    assert "boxcox_not_applicable" in tn.codes() and not tn.boxcox.applicable and np.isfinite(tn.bp_fitted.p_value)
    # strong heteroscedasticity, n = 80 (measured over 100 data sets: 'hetero_significant' 81/100, either hetero code 100/100)
    codes = [transform_diagnostics(make(500 + s, n=80, het=2.0)).codes() for s in range(10)]
    assert sum("hetero_significant" in c for c in codes) >= 5
    assert sum(("hetero_significant" in c) or ("hetero_model_terms" in c) for c in codes) >= 9
    # homoscedastic data: false alarms (either code) were 11/200 = 5.5 % -- allow up to 10 of 60
    false_alarm = sum(any(k in transform_diagnostics(make(9000 + s, n=80)).codes() for k in ("hetero_significant", "hetero_model_terms"))
                      for s in range(60))
    assert false_alarm <= 10
    small = make(3, n=9)
    assert small.df_resid == 3 and "small_sample_low_power" in transform_diagnostics(small).codes()
    for rec in t.recommendations:
        assert isinstance(rec["code"], str) and isinstance(rec["message"], str) and len(rec["message"]) > 20
    text = t.summary()
    assert "Box-Cox: lambda_hat" in text and "Breusch-Pagan [fitted]" in text and "response scale: original" in text


def test_an_uninformative_box_cox_interval_is_not_reported_as_no_transformation_needed():
    """y varies very little relative to its level: the profile is flat over the whole search range, the interval is open on
    both sides, and the recommendation must say 'uninformative' instead of 'lambda = 1 is inside the interval'."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        Z = rng.uniform(-1, 1, (30, 2))
        r = rsm.fit_arrays(Z, 1000.0 + 0.6 * Z[:, 0] - 0.4 * Z[:, 1] + 0.2 * rng.standard_normal(30), TERMS, NAMES)
        t = transform_diagnostics(r)
        assert t.boxcox.ci_open_low and t.boxcox.ci_open_high
        assert "boxcox_uninformative" in t.codes() and "boxcox_none_needed" not in t.codes()
        assert "NOT evidence" in next(x["message"] for x in t.recommendations if x["code"] == "boxcox_uninformative")
    informative = transform_diagnostics(make(1, n=60, kind="lognormal"))
    assert "boxcox_uninformative" not in informative.codes()


def test_diagnostics_never_change_the_model_or_any_downstream_result():
    fs = [ad.Factor("A", 0, 10), ad.Factor("B", 0, 10), ad.Factor("C", 0, 10)]
    d = design.ccd(fs, center_points=3)
    d.add_response("y", np.exp(0.5 + 0.4 * d.coded[:, 0] - 0.3 * d.coded[:, 1]) + 0.01 * np.random.default_rng(0).standard_normal(d.n_runs))
    m = rsm.fit(d, "y", model="quadratic")
    crit = ValidationCriteria(max_lof_alpha=None, min_r2_pred=0.0)

    def snapshot():
        sur = ValidatedSurrogate({"y": m}, criteria=crit, on_fail="warn")
        res = optimize(OptimizationProblem(sur, goals={"y": Maximize()}), seed=1)
        return (m.beta.copy(), m.predict(d.coded).copy(), m.anova().copy(), res.actual, res.D, res.predicted)

    before = snapshot()
    m.transform_diagnostics()
    m.robust_coef_table()
    from adore_doe.diagnostics import boxcox_profile
    boxcox_profile(m)
    after = snapshot()
    assert np.array_equal(before[0], after[0]) and np.array_equal(before[1], after[1])
    assert before[2].equals(after[2])                                                      # DataFrame.equals treats NaN == NaN
    assert before[3] == after[3] and before[4] == after[4] and before[5] == after[5]


def test_response_scale_is_labelled_and_never_mixed():
    fs = [ad.Factor("A", 0, 10), ad.Factor("B", 0, 10)]
    d = design.ccd(fs, center_points=3)
    d.add_response("y1", 1 + d.coded[:, 0] + 0.02 * np.random.default_rng(0).standard_normal(d.n_runs))
    d.add_response("y2", 2 - d.coded[:, 1] + 0.02 * np.random.default_rng(1).standard_normal(d.n_runs))
    m1, m2 = rsm.fit(d, "y1"), rsm.fit(d, "y2")
    assert m1.response_scale == "original" and rsm.RSMResult.response_scale == "original"
    sur = ValidatedSurrogate({"y1": m1, "y2": m2}, criteria=ValidationCriteria(max_lof_alpha=None, min_r2_pred=0.0), on_fail="warn")
    assert sur.response_scale == {"y1": "original", "y2": "original"}
    assert m1.transform_diagnostics().response_scale == "original"
    assert m1.transform_diagnostics().codes() == transform_diagnostics(m1).codes()
