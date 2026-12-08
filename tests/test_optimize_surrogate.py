import numpy as np
import pandas as pd
import pytest

import adore_doe as ad
from adore_doe import design, residual, rsm
from adore_doe.optimize.surrogate import SurrogateValidationError, ValidatedSurrogate, ValidationCriteria
from adore_doe.rsm import terms as T

FS = [ad.Factor("A", 0, 10), ad.Factor("B", 0, 10), ad.Factor("C", 0, 10)]


def make(noise=0.02, centers=3, seed=0, fn=None):
    d = design.ccd(FS, center_points=centers)
    Z = d.coded
    rng = np.random.default_rng(seed)
    f1 = fn or (lambda Z: 1 + 2 * Z[:, 0] - Z[:, 1] ** 2)
    d.add_response("y1", f1(Z) + noise * rng.standard_normal(d.n_runs))
    d.add_response("y2", 5 - Z[:, 0] + Z[:, 1] * Z[:, 2] + noise * rng.standard_normal(d.n_runs))
    return d


# ------------------------------------------------------------------ construction and validation
def test_builds_from_fitted_rsm_models_and_reports_the_checks():
    d = make()
    s = ValidatedSurrogate({r: rsm.fit(d, r) for r in ("y1", "y2")})
    assert s.passed and s.responses == ["y1", "y2"] and s.factor_names == ["A", "B", "C"] and s.k == 3
    t = s.report["y1"].table()
    assert set(t.check) == {"residual df", "predicted R2", "lack of fit p"} and t.passed.all()
    s2 = ValidatedSurrogate.from_dataset(d, ["y1", "y2"], selection={"method": "stepwise", "criterion": "p"})
    assert s2.passed and s2.base["y1"].p < 10


def test_raw_data_and_inconsistent_models_are_refused():
    d = make()
    with pytest.raises(ad.DesignError, match="raw data"):
        ValidatedSurrogate({"y1": d})                                                  # the optimiser never takes datasets
    with pytest.raises(ad.DesignError, match="raw data"):
        ValidatedSurrogate({"y1": np.zeros((5, 3))})
    with pytest.raises(ad.DesignError):
        ValidatedSurrogate({})
    with pytest.raises(ad.DesignError):
        ValidatedSurrogate({"y1": rsm.fit(d, "y1")}, on_fail="ignore")
    other = design.ccd([ad.Factor("A", 0, 10), ad.Factor("B", 0, 10), ad.Factor("D", 0, 10)], center_points=3)
    other.add_response("y", np.arange(other.n_runs, dtype=float))
    with pytest.raises(ad.DesignError, match="same factors"):
        ValidatedSurrogate({"y1": rsm.fit(d, "y1"), "y": rsm.fit(other, "y")}, on_fail="warn")
    bare = rsm.fit_arrays(d.coded, d.get_response("y1"), T.universe("quadratic", 3), ["A", "B", "C"])
    with pytest.raises(ad.DesignError, match="Factor definitions"):
        ValidatedSurrogate({"y1": bare})


def test_poorly_predicting_model_fails_validation_loudly():
    rng = np.random.default_rng(0)
    d = make(noise=0.02)
    d.add_response("noisy", rng.standard_normal(d.n_runs))                              # pure noise: no predictive power
    with pytest.raises(SurrogateValidationError, match="predicted R2"):
        ValidatedSurrogate({"noisy": rsm.fit(d, "noisy")})
    with pytest.warns(ad.InferenceWarning, match="failed validation"):
        s = ValidatedSurrogate({"noisy": rsm.fit(d, "noisy")}, on_fail="warn")
    assert not s.passed and not s.report["noisy"].passed
    ok = ValidatedSurrogate({"noisy": rsm.fit(d, "noisy")}, criteria=ValidationCriteria(min_r2_pred=-10.0, max_lof_alpha=None))
    assert ok.passed                                                                      # the thresholds are the user's choice


def test_significant_lack_of_fit_and_missing_df_fail_unavailable_lof_is_noted():
    d = make(centers=5, noise=0.01, fn=lambda Z: 1 + 2 * Z[:, 0] + 3 * Z[:, 0] * Z[:, 1] * Z[:, 2])   # 3-factor interaction: not quadratic
    m = rsm.fit(d, "y1")
    s = ValidatedSurrogate({"y1": m}, criteria=ValidationCriteria(min_r2_pred=-10.0), on_fail="warn")
    t = s.report["y1"].table().set_index("check")
    assert not t.loc["lack of fit p", "passed"] and "lack of fit" in t.loc["lack of fit p", "note"]
    one = make(centers=1)                                                                  # ADR-010: no pure error
    ok = ValidatedSurrogate({"y1": rsm.fit(one, "y1")})
    note = ok.report["y1"].table().set_index("check").loc["lack of fit p", "note"]
    assert ok.passed and "not available" in note and "not verified" in note
    Z = np.array([[-1.0], [0.0], [1.0]])
    sat = rsm.fit_arrays(Z, np.array([1.0, 3.0, 2.0]), T.universe("quadratic", 1), ["A"], factors=[ad.Factor("A", 0, 1)])
    bad = ValidatedSurrogate({"y": sat}, on_fail="warn")
    assert not bad.report["y"].passed and "no residual df" in bad.report["y"].table().note.str.cat()
    with pytest.raises(ad.DesignError, match="no residual degrees"):
        bad.coef_covariance("y")


# ------------------------------------------------------------------ prediction and coordinates
def test_prediction_coordinates_and_coefficient_covariance():
    d = make()
    s = ValidatedSurrogate({r: rsm.fit(d, r) for r in ("y1", "y2")})
    Z = np.random.default_rng(1).uniform(-1, 1, (6, 3))
    p = s.predict(Z)
    assert set(p) == {"y1", "y2"} and all(v.shape == (6,) for v in p.values())
    assert np.allclose(s.predict_array(Z), np.column_stack([p["y1"], p["y2"]]))
    assert np.allclose(p["y1"], rsm.fit(d, "y1").predict(Z)) and np.allclose(s.predict_base(Z)["y2"], p["y2"])
    assert np.allclose(s.correction("y1", Z), 0.0)                                         # plain RSM: no ML correction
    act = s.to_actual(Z)
    assert list(act.columns) == ["A", "B", "C"] and np.allclose(s.to_coded(act.iloc[2].to_dict()), Z[2])
    with pytest.raises(ad.DesignError, match="missing"):
        s.to_coded({"A": 1.0})
    m = s.base["y1"]
    assert np.allclose(s.coef_covariance("y1"), m.sigma2 * np.linalg.inv(m.X.T @ m.X))


def test_hybrid_models_are_accepted_with_their_ml_part_flagged_as_uncalibrated():
    d = make(noise=0.05)
    d.add_response("y3", 1 + d.coded[:, 0] + 2.0 * np.sin(3 * d.coded[:, 1]) + 0.02 * np.random.default_rng(2).standard_normal(d.n_runs))
    h = residual.fit(d, "y3", seed=1, min_gain=0.0)
    s = ValidatedSurrogate({"y3": h}, criteria=ValidationCriteria(min_r2_pred=-100.0, max_lof_alpha=None), on_fail="warn")
    Z = np.random.default_rng(3).uniform(-1, 1, (5, 3))
    assert np.allclose(s.predict(Z)["y3"], h.predict(Z))
    assert np.allclose(s.correction("y3", Z), h.predict(Z) - h.base.predict(Z))
    assert (s.uncalibrated_ml == ["y3"]) == h.corrected
    nc = residual.fit(d, "y3", seed=1, min_gain=0.99)
    s2 = ValidatedSurrogate({"y3": nc}, criteria=ValidationCriteria(min_r2_pred=-100.0, max_lof_alpha=None), on_fail="warn")
    assert s2.uncalibrated_ml == [] and np.allclose(s2.correction("y3", Z), 0.0)


# ------------------------------------------------------------------ extrapolation
def test_extrapolation_uses_leverage_against_the_training_maximum_and_the_box():
    d = make()
    s = ValidatedSurrogate({r: rsm.fit(d, r) for r in ("y1", "y2")})
    tr = s.extrapolation(d.coded)
    assert (tr.max_leverage_ratio <= 1 + 1e-9).all() and not tr.extrapolating.any() and not tr.outside_box.any()
    b = s.base["y1"]
    F = T.expand(np.array([[0.3, -0.2, 0.5]]), b.terms)
    h = float((F @ np.linalg.inv(b.X.T @ b.X) @ F.T)[0, 0])
    e = s.extrapolation(np.array([[0.3, -0.2, 0.5]]))
    assert e.leverage_ratio_y1[0] == pytest.approx(h / b.leverage.max()) and not e.extrapolating[0]
    out = s.extrapolation(np.array([[1.0, 1.0, 1.0], [1.3, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    assert out.extrapolating.tolist() == [False, True, False] and out.outside_box.tolist() == [False, True, False]
    assert out.max_leverage_ratio[0] == pytest.approx(1.0)                                  # a CCD corner IS the max-leverage point
    sub = make()
    sub.add_response("z", 1 + sub.coded[:, 0])
    part = ValidatedSurrogate({"z": rsm.fit(sub, "z", model="linear")}, criteria=ValidationCriteria(min_r2_pred=0.0, max_lof_alpha=None), on_fail="warn")
    assert part.extrapolation(np.array([[0.0, 0.0, 0.0]])).extrapolating[0] == False  # noqa: E712


def test_predicted_range_brackets_every_prediction_and_is_cached():
    d = make()
    s = ValidatedSurrogate({r: rsm.fit(d, r) for r in ("y1", "y2")})
    rg = s.predicted_range()
    P = s.predict(np.random.default_rng(5).uniform(-1, 1, (500, 3)))
    for r in s.responses:
        assert rg[r][0] <= P[r].min() + 1e-9 and P[r].max() <= rg[r][1] + 1e-9 and rg[r][0] < rg[r][1]
    assert s.predicted_range() is rg
