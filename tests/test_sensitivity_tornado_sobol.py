import numpy as np
import pandas as pd
import pytest

import adore_doe as ad
from adore_doe import design, rsm
from adore_doe.optimize import ValidatedSurrogate, ValidationCriteria
from adore_doe.sensitivity import InputDistribution, sobol_from_function, sobol_surrogate, tornado
from adore_doe.sensitivity import plots as SP

FS = [ad.Factor("A", 0, 10), ad.Factor("B", 0, 10), ad.Factor("C", 0, 10)]
CRIT = ValidationCriteria(max_lof_alpha=None, min_r2_pred=0.5)
CENTER = {"A": 5.0, "B": 5.0, "C": 5.0}


def make(fns, model="linear", noise=0.02):
    d = design.ccd(FS, center_points=3)
    for i, (name, fn) in enumerate(fns.items()):
        d.add_response(name, fn(d.coded) + noise * np.random.default_rng(i).standard_normal(d.n_runs))
    return ValidatedSurrogate({r: rsm.fit(d, r, model=model) for r in fns}, criteria=CRIT)


LIN = lambda Z: 2 + 3 * Z[:, 0] - 2 * Z[:, 1] + 0.5 * Z[:, 2]


# ------------------------------------------------------------------ tornado
def test_tornado_swing_of_a_linear_model_is_exact_and_ranked():
    s = make({"y": LIN})
    b = s.base["y"].beta                                                                  # [b0, bA, bB, bC]
    dist = InputDistribution(FS, {"A": 1.0, "B": 1.0, "C": 1.0})
    t = tornado(s, CENTER, "sigma", dist)
    row = t.set_index("input")
    for j, n in enumerate("ABC"):
        assert row.loc[n, "swing"] == pytest.approx(2 * b[j + 1] * (1.0 / 5.0), rel=1e-9)   # +-sigma = +-0.2 coded units
        assert row.loc[n, "x_low"] == 4.0 and row.loc[n, "x_high"] == 6.0
    assert list(t.input) == ["A", "B", "C"] and t.share.sum() == pytest.approx(1.0) and (t.base == t.base.iloc[0]).all()
    full = tornado(s, CENTER, "range").set_index("input")
    assert full.loc["A", "swing"] == pytest.approx(2 * b[1]) and full.loc["A", "x_low"] == 0 and full.loc["A", "x_high"] == 10
    frac = tornado(s, CENTER, 0.1).set_index("input")
    assert frac.loc["B", "swing"] == pytest.approx(2 * b[2] * 0.2) and frac.loc["B", "x_low"] == 4.0


def test_tornado_clips_at_the_range_and_sees_curvature():
    s = make({"y": LIN})
    dist = InputDistribution(FS, {"A": 2.0, "B": 0.0, "C": 0.0})
    t = tornado(s, {"A": 9.0, "B": 5.0, "C": 5.0}, "sigma", dist).set_index("input")
    assert t.loc["A", "x_high"] == 10.0 and t.loc["A", "x_low"] == 7.0                         # clipped to the factor range
    assert t.loc["B", "swing"] == 0.0 and t.loc["C", "swing"] == 0.0                           # sigma = 0: no perturbation
    q = make({"y": lambda Z: 1 + Z[:, 0] ** 2}, model="quadratic", noise=0.0)
    d2 = InputDistribution(FS, {"A": 2.5})
    assert tornado(q, CENTER, "sigma", d2).set_index("input").loc["A", "swing"] == pytest.approx(0.0, abs=1e-9)     # symmetric at the optimum
    off = tornado(q, {"A": 7.5, "B": 5.0, "C": 5.0}, "sigma", d2).set_index("input").loc["A"]
    assert off.swing == pytest.approx((1 + 1.0) - (1 + 0.0), rel=1e-6) and off.y_high > off.y_low


def test_tornado_per_response_validation_and_plot(tmp_path):
    import matplotlib.pyplot as plt
    s = make({"y1": LIN, "y2": lambda Z: Z[:, 2]})
    dist = InputDistribution(FS, {"A": 1.0, "B": 1.0, "C": 1.0})
    t = tornado(s, CENTER, "sigma", dist)
    assert set(t.response) == {"y1", "y2"} and list(t[t.response == "y2"].input)[0] == "C"
    assert set(tornado(s, CENTER, "range", responses=["y2"]).response) == {"y2"}
    for bad in (dict(delta="sigma"), dict(delta="huge", dist=dist), dict(delta=0.0, dist=dist), dict(delta=1.5), dict(delta=True),
                dict(delta="range", responses=["nope"])):
        with pytest.raises(ad.DesignError):
            tornado(s, CENTER, **bad)
    ax = SP.plot_tornado(t, "y1", save_path=tmp_path / "t.png")
    assert len(ax.patches) == 6 and [x.get_text() for x in ax.get_yticklabels()][-1] == "A" and (tmp_path / "t.png").exists()
    plt.close("all")


# ------------------------------------------------------------------ Sobol' indices against known results
def ishigami(X, a=7.0, b=0.1):
    return np.sin(X[:, 0]) + a * np.sin(X[:, 1]) ** 2 + b * X[:, 2] ** 4 * np.sin(X[:, 0])


def test_sobol_indices_of_the_ishigami_function():
    df = sobol_from_function(ishigami, 3, lambda U: np.pi * (2 * U - 1), n_base=2 ** 15, seed=1, n_boot=200, conf=0.999)
    S1, ST = np.array([0.3139, 0.4424, 0.0]), np.array([0.5576, 0.4424, 0.2437])            # published analytic values
    assert np.allclose(df.S1, S1, atol=0.02) and np.allclose(df.ST, ST, atol=0.02)
    assert ((df.S1_low <= S1 + 1e-9) & (S1 - 1e-9 <= df.S1_high)).all()                        # the bootstrap interval covers the truth
    assert ((df.ST_low <= ST + 1e-9) & (ST - 1e-9 <= df.ST_high)).all() and list(df.input) == ["x1", "x2", "x3"]
    assert df.attrs["n_evals"] == 2 ** 15 * 5 and (df.ST >= df.S1 - 0.02).all()
    again = sobol_from_function(ishigami, 3, lambda U: np.pi * (2 * U - 1), n_base=2 ** 15, seed=1, n_boot=200, conf=0.999)
    pd.testing.assert_frame_equal(df, again)


def test_sobol_additive_and_interaction_only_functions():
    add = sobol_from_function(lambda X: 3 * X[:, 0] + 1 * X[:, 1], 2, n_base=2 ** 13, seed=2, n_boot=0)
    assert np.allclose(add.S1, [9 / 10, 1 / 10], atol=0.02) and np.allclose(add.ST, add.S1, atol=0.02)         # S_i = a_i^2 / sum a^2
    prod = sobol_from_function(lambda X: X[:, 0] * X[:, 1], 2, lambda U: 2 * U - 1, n_base=2 ** 14, seed=2, n_boot=0)
    assert np.allclose(prod.S1, 0.0, atol=0.03) and np.allclose(prod.ST, 1.0, atol=0.03)                         # pure interaction
    const = sobol_from_function(lambda X: np.ones(len(X)), 2, n_base=2 ** 6, seed=1)
    assert const.S1.isna().all() and const.attrs["variance_is_zero"]                                              # no variance: undefined
    for bad in (dict(n_base=100), dict(n_base=4)):
        with pytest.raises(ad.DesignError):
            sobol_from_function(lambda X: X[:, 0], 1, **bad)


def test_sobol_of_the_surrogate_over_the_range_and_around_a_setting():
    s = make({"y": LIN})
    b = s.base["y"].beta
    g = sobol_surrogate(s, mode="range", n_base=2 ** 13, seed=3, n_boot=0).set_index("input")
    want = b[1:] ** 2 / np.sum(b[1:] ** 2)                                                       # coded U[-1,1]: equal variances
    assert np.allclose(g.S1.to_numpy(), want, atol=0.02) and np.allclose(g.ST.to_numpy(), want, atol=0.02)
    dist = InputDistribution(FS, {"A": 0.3, "B": 1.0}, truncate=False)                           # C constant
    loc = sobol_surrogate(s, mode="distribution", setting=CENTER, dist=dist, n_base=2 ** 13, seed=3, n_boot=0).set_index("input")
    sz = np.array([0.3, 1.0, 0.0]) / 5.0
    w = (b[1:] * sz) ** 2 / np.sum((b[1:] * sz) ** 2)
    assert np.allclose(loc.S1.to_numpy(), w, atol=0.02) and abs(loc.loc["C", "S1"]) < 0.01 and abs(loc.loc["C", "ST"]) < 0.01
    q = make({"y": lambda Z: Z[:, 0] * Z[:, 1] + 0.5 * Z[:, 2]}, model="interaction", noise=0.0)
    iq = sobol_surrogate(q, mode="range", n_base=2 ** 14, seed=3, n_boot=0).set_index("input")
    assert iq.loc["A", "ST"] > iq.loc["A", "S1"] + 0.2 and iq.loc["C", "ST"] == pytest.approx(iq.loc["C", "S1"], abs=0.03)   # A, B interact
    two = sobol_surrogate(make({"y1": LIN, "y2": lambda Z: Z[:, 2]}), mode="range", responses=["y2"], n_base=2 ** 10, seed=1, n_boot=0)
    assert set(two.response) == {"y2"} and two.set_index("input").loc["C", "S1"] > 0.95 and two.attrs["mode"] == "range"


def test_sobol_surrogate_validation_and_plot(tmp_path):
    import matplotlib.pyplot as plt
    s = make({"y": LIN})
    with pytest.raises(ad.DesignError):
        sobol_surrogate(s, mode="distribution")
    with pytest.raises(ad.DesignError):
        sobol_surrogate(s, mode="global")
    with pytest.raises(ad.DesignError):
        sobol_surrogate(s, responses=["nope"])
    df = sobol_surrogate(s, mode="range", n_base=2 ** 8, seed=1, n_boot=20)
    ax = SP.plot_sobol(df, "y", save_path=tmp_path / "s.png")
    assert len(ax.patches) == 6 and (tmp_path / "s.png").exists() and "Sobol" in ax.get_title()
    plt.close("all")


# ------------------------------------------------------------------ Monte-Carlo histogram plot
def test_mc_histogram_overlay(tmp_path):
    import matplotlib.pyplot as plt
    from adore_doe.optimize import Bounds
    from adore_doe.sensitivity import before_after
    s = make({"y": LIN}, noise=0.05)
    dist = InputDistribution(FS, {"A": 0.5, "B": 0.5})
    ba = before_after(s, CENTER, {"A": 7.0, "B": 3.0, "C": 5.0}, dist, n=2000, seed=1, specs={"y": Bounds(low=1.0)})
    ax = SP.plot_mc_histograms(ba.results, "y", save_path=tmp_path / "h.png")
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any(x.startswith("before") for x in legend) and any(x.startswith("after") for x in legend) and "specification window" in legend
    assert (tmp_path / "h.png").exists()
    plt.close("all")
