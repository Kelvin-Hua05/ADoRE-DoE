import numpy as np
import pytest
from scipy import stats

import adore_doe as ad
from adore_doe import rsm
from adore_doe.diagnostics import boxcox_profile
from adore_doe.rsm import terms as T

NAMES = ["a", "b"]
TERMS = T.universe("quadratic", 2)
BETA = np.array([1.0, 0.6, -0.4, 0.2, 0.3, -0.2])


def fit(y, Z, terms=TERMS):
    return rsm.fit_arrays(Z, y, terms, NAMES[: Z.shape[1]] if Z.shape[1] <= 2 else [f"x{i}" for i in range(Z.shape[1])])


def data(seed, n=40, kind="lognormal", sd=0.05):
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-1, 1, (n, 2))
    eta = T.expand(Z, TERMS) @ BETA
    if kind == "lognormal":
        y = np.exp(eta + sd * rng.standard_normal(n))                    # lambda = 0 is the right transformation
    elif kind == "linear":
        y = 20 + eta + sd * rng.standard_normal(n)                       # positive, additive: lambda = 1
    else:
        y = (4 + eta + sd * rng.standard_normal(n)) ** 2                 # sqrt(y) is linear: lambda = 0.5
    return Z, y


def brute_ll(y, X, lam):
    z = np.log(y) if abs(lam) < 1e-10 else (y ** lam - 1) / lam
    beta = np.linalg.lstsq(X, z, rcond=None)[0]
    rss = np.sum((z - X @ beta) ** 2)
    return -0.5 * len(y) * np.log(rss / len(y)) + (lam - 1) * np.sum(np.log(y))


# ------------------------------------------------------------------ the definition, checked independently
def test_profile_loglikelihood_matches_an_independent_implementation():
    Z, y = data(1)
    r = fit(y, Z)
    b = boxcox_profile(r)
    for lam in (-2.5, -1.0, -0.3, 0.0, 0.4, 1.0, 2.0):
        assert b.loglik(lam) == pytest.approx(brute_ll(y, r.X, lam), rel=1e-10, abs=1e-9)
    prof = b.profile
    assert len(prof) == 601 and list(prof.columns) == ["lambda", "loglik"] and prof["lambda"].iloc[0] == -3 and prof["lambda"].iloc[-1] == 3
    assert b.loglik_max >= prof.loglik.max() - 1e-9 and b.loglik_at_0 == pytest.approx(brute_ll(y, r.X, 0.0))
    assert b.loglik_at_1 == pytest.approx(brute_ll(y, r.X, 1.0)) and prof.loglik.idxmax() in range(len(prof))
    assert b.n == 40 and b.p == 6 and b.applicable and b.reason == ""


def test_intercept_only_case_equals_scipy_boxcox():
    """With only an intercept in the model the profile is exactly scipy.stats.boxcox_llf (a published reference)."""
    rng = np.random.default_rng(3)
    y = np.exp(0.4 + 0.5 * rng.standard_normal(60))
    r = rsm.fit_arrays(np.zeros((60, 1)), y, [(0,)], ["x"])
    b = boxcox_profile(r)
    for lam in (-1.0, -0.2, 0.0, 0.7, 1.5):
        assert b.loglik(lam) == pytest.approx(stats.boxcox_llf(lam, y), rel=1e-10, abs=1e-9)
    _, lam_sp, ci_sp = stats.boxcox(y, alpha=0.05)
    assert b.lam_hat == pytest.approx(lam_sp, abs=2e-4)
    assert b.ci_low == pytest.approx(ci_sp[0], abs=2e-4) and b.ci_high == pytest.approx(ci_sp[1], abs=2e-4)


def test_interval_is_the_likelihood_ratio_interval():
    Z, y = data(2)
    b = boxcox_profile(fit(y, Z))
    thr = b.loglik_max - stats.chi2.ppf(0.95, 1) / 2                                        # 1.9207
    assert b.loglik(b.ci_low) == pytest.approx(thr, abs=1e-8) and b.loglik(b.ci_high) == pytest.approx(thr, abs=1e-8)
    assert b.ci_low < b.lam_hat < b.ci_high and b.loglik(0.5 * (b.ci_low + b.lam_hat)) > thr
    assert b.loglik(b.ci_low - 0.2) < thr and b.loglik(b.ci_high + 0.2) < thr
    assert b.contains(b.lam_hat) and not b.contains(b.ci_high + 0.05) and not b.contains(b.ci_low - 0.05)
    wide = boxcox_profile(fit(y, Z), alpha=0.01)
    assert wide.ci_low < b.ci_low and wide.ci_high > b.ci_high                              # a higher level gives a wider interval
    for lam0, got in ((0.0, b.lr_lambda0), (1.0, b.lr_lambda1)):
        stat = 2 * (b.loglik_max - b.loglik(lam0))
        assert got[0] == pytest.approx(stat) and got[1] == pytest.approx(stats.chi2.sf(stat, 1))


# ------------------------------------------------------------------ behaviour on data with a known right transformation
def profile_of(seed, kind, sd=0.05, n=60):
    Z, y = data(seed, n=n, kind=kind, sd=sd)
    return boxcox_profile(fit(y, Z))


@pytest.mark.parametrize("kind,target,sd", [("lognormal", 0.0, 0.05), ("linear", 1.0, 0.3), ("sqrt", 0.5, 0.05)])
def test_the_interval_covers_the_true_lambda_at_about_its_nominal_level(kind, target, sd):
    """95% interval, 40 simulated data sets per scenario.  Measured over 100 seeds: coverage 97 / 99 / 96 %.
    The threshold (>= 34 of 40) is what a correct 95% interval passes with probability > 99.9%."""
    assert sum(profile_of(seed, kind, sd).contains(target) for seed in range(40)) >= 34


def test_power_depends_on_how_strong_the_nonlinearity_is():
    """Honest statement of the diagnostic's limits (power measured over 100 seeds):
    log-normal data: lambda = 1 is rejected 100/100; a mild square-root relation only 45/100; additive data cannot tell
    lambda = 1 from the log (1/100).  Only the strong case is asserted, plus that the log is NOT excluded for additive data."""
    assert sum(not profile_of(s, "lognormal").contains(1.0) for s in range(40)) >= 36
    flat = [profile_of(s, "linear", sd=0.3) for s in range(10)]
    assert all(b.contains(1.0) for b in flat) and sum(b.contains(0.0) for b in flat) >= 5


def test_lambda_hat_is_invariant_to_the_scale_of_y_when_the_model_has_an_intercept():
    Z, y = data(4)
    a, b = boxcox_profile(fit(y, Z)), boxcox_profile(fit(250.0 * y, Z))
    assert b.lam_hat == pytest.approx(a.lam_hat, abs=1e-6) and b.ci_low == pytest.approx(a.ci_low, abs=1e-6)
    assert b.ci_high == pytest.approx(a.ci_high, abs=1e-6)


def test_the_model_is_not_modified_by_the_diagnostic():
    Z, y = data(5)
    r = fit(y, Z)
    before = (r.beta.copy(), r.y.copy(), r.rss, r.response_scale if hasattr(r, "response_scale") else None)
    boxcox_profile(r)
    boxcox_profile(r, alpha=0.1, lam_range=(-1, 2))
    assert np.array_equal(r.beta, before[0]) and np.array_equal(r.y, before[1]) and r.rss == before[2]


# ------------------------------------------------------------------ not applicable / limits
def test_not_applicable_cases_say_why():
    Z, y = data(6)
    y2 = y.copy()
    y2[3] = -0.5
    nb = boxcox_profile(fit(y2, Z))
    assert not nb.applicable and "strictly positive" in nb.reason and "-0.5" in nb.reason and not nb.contains(1.0)
    assert np.isnan(nb.lam_hat) and nb.profile is None
    with pytest.raises(ValueError, match="not applicable"):
        nb.loglik(1.0)
    with pytest.raises(ValueError, match="not applicable"):
        nb.plot()
    zero = boxcox_profile(fit(np.where(np.arange(40) == 0, 0.0, y), Z))
    assert not zero.applicable and "strictly positive" in zero.reason
    sat = rsm.fit_arrays(np.array([[-1.0], [0.0], [1.0]]), np.array([1.0, 3.0, 2.0]), T.universe("quadratic", 1), ["x"])
    s = boxcox_profile(sat)
    assert not s.applicable and "degrees of freedom" in s.reason


def test_open_interval_and_argument_validation():
    Z, y = data(7, n=14, sd=0.4)
    b = boxcox_profile(fit(y, Z), lam_range=(-0.4, 0.4))
    assert b.ci_open_low or b.ci_open_high                                                  # reaches the search limit: reported as open
    assert (b.ci_low == -0.4 and b.ci_open_low) or (b.ci_high == 0.4 and b.ci_open_high)
    full = boxcox_profile(fit(y, Z))
    assert full.lam_range == (-3.0, 3.0)
    for bad in (dict(alpha=0.0), dict(alpha=1.0), dict(lam_range=(1, 1)), dict(lam_range=(2, 1)), dict(n_grid=5)):
        with pytest.raises(ValueError):
            boxcox_profile(fit(y, Z), **bad)


def test_plot(tmp_path):
    import matplotlib.pyplot as plt
    Z, y = data(8)
    b = boxcox_profile(fit(y, Z))
    ax = b.plot(save_path=tmp_path / "bc.png")
    assert (tmp_path / "bc.png").exists() and ax.get_xlabel() == "lambda" and len(ax.lines) >= 4 and "diagnostic only" in ax.get_title()
    plt.close("all")
