import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

import adore_doe as ad
from adore_doe.benchmark.metrics import evaluate, response_metrics
from adore_doe.benchmark.problems import PROBLEMS, Problem, get_problem
from adore_doe.benchmark.stats import (censoring_summary, holm_adjust, km_median, paired_compare, summarize)
from adore_doe.rsm import fit_arrays, universe


# ------------------------------------------------------------------ problems
@pytest.mark.parametrize("name", sorted(PROBLEMS))
def test_registry_problems_are_synthetic_multi_response_with_known_truth(name):
    p = get_problem(name)
    Z = 2 * np.random.default_rng(0).random((7, p.k)) - 1
    t = p.truth(Z)
    assert p.synthetic and p.k == 3 and set(t) == set(p.responses) and len(p.responses) == 3
    assert all(v.shape == (7,) and np.isfinite(v).all() for v in t.values())
    assert all(np.array_equal(p.truth(Z)[r], t[r]) for r in p.responses)          # deterministic
    sd = p.spread()
    assert set(sd) == set(p.responses) and all(v > 0 for v in sd.values())
    assert max(sd.values()) / min(sd.values()) > 50                                # responses live on different scales


def test_simulation_noise_is_seeded_relative_and_optional():
    p = get_problem("quadratic_exact", noise_rel=0.05)
    Z = 2 * np.random.default_rng(1).random((20000, 3)) - 1
    t, s = p.truth(Z), p.simulate(Z, np.random.default_rng(3))
    for r in p.responses:
        assert np.std(s[r] - t[r]) == pytest.approx(0.05 * p.spread()[r], rel=0.05)     # noise sd = noise_rel x spread
    a, b = p.simulate(Z[:5], np.random.default_rng(3)), p.simulate(Z[:5], np.random.default_rng(3))
    assert all(np.array_equal(a[r], b[r]) for r in p.responses)
    assert not np.array_equal(a["R1"], p.simulate(Z[:5], np.random.default_rng(4))["R1"])
    quiet = get_problem("quadratic_exact", noise_rel=0.0)
    assert all(np.array_equal(quiet.simulate(Z[:5], np.random.default_rng(0))[r], quiet.truth(Z[:5])[r]) for r in quiet.responses)


def test_ic_like_hand_computed_values_and_exact_vs_structural_problems():
    p = get_problem("ic_like")
    t = p.truth(np.zeros((1, 3)))                                  # centre: W = 30, S = 17.5, T = 50 -> w = s = t = 1
    assert t["Capacitance"][0] == pytest.approx(1.3e-15) and t["Resistance"][0] == pytest.approx(55.0)
    assert t["Delay"][0] == pytest.approx(55.0 * 1.3e-15 * 1e15)
    Z = 2 * np.random.default_rng(0).random((40, 3)) - 1
    exact = get_problem("quadratic_exact").truth(Z)
    for r, y in exact.items():
        res = fit_arrays(Z, y / np.abs(y).max(), universe("quadratic", 3), ["a", "b", "c"])
        assert res.rss < 1e-20                                     # exactly quadratic: nothing left for an ML correction
    st = get_problem("structural_residual").truth(Z)
    for r, y in st.items():
        res = fit_arrays(Z, y / np.abs(y).max(), universe("quadratic", 3), ["a", "b", "c"])
        assert res.rss > 1e-4                                      # structure the quadratic RSM cannot represent


def test_problem_validation():
    f = [ad.Factor("A", 0, 1)]
    with pytest.raises(ad.DesignError):
        Problem("p", f, [], lambda Z: {})
    with pytest.raises(ad.DesignError):
        Problem("p", f, ["y", "y"], lambda Z: {"y": Z[:, 0]})
    with pytest.raises(ad.DesignError):
        Problem("p", f, ["y"], lambda Z: {"y": Z[:, 0]}, noise_rel=-1)
    with pytest.raises(ad.DesignError, match="exactly"):
        Problem("p", f, ["y"], lambda Z: {"z": Z[:, 0]}).truth([[0.0]])
    with pytest.raises(ad.DesignError, match="finite"):
        Problem("p", f, ["y"], lambda Z: {"y": np.full(len(Z), np.nan)}).truth([[0.0]])
    with pytest.raises(ad.DesignError):
        get_problem("nope")


# ------------------------------------------------------------------ metrics
def test_response_metrics_definitions_and_negative_r2():
    y = np.array([1.0, 2.0, 4.0, 7.0])
    m = response_metrics(y, y)
    assert m["rmse"] == 0 and m["mae"] == 0 and m["r2"] == 1.0 and m["nrmse"] == 0
    p = np.array([2.0, 2.0, 2.0, 2.0])
    m = response_metrics(y, p)
    e = y - p
    assert m["rmse"] == pytest.approx(np.sqrt(np.mean(e ** 2))) and m["mae"] == pytest.approx(np.mean(np.abs(e)))
    assert m["r2"] == pytest.approx(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
    assert m["nrmse"] == pytest.approx(m["rmse"] / y.std())
    bad = response_metrics(y, -10 * np.ones(4))
    assert bad["r2"] < 0                                           # never clipped to 0
    assert np.isnan(response_metrics(np.ones(4), np.zeros(4))["r2"])


def test_evaluate_is_per_response_and_scale_free_in_nrmse():
    rng = np.random.default_rng(0)
    t = {"a": rng.normal(size=50), "b": 1e6 * rng.normal(size=50)}
    p = {"a": t["a"] + 0.1 * rng.normal(size=50), "b": t["b"] + 1e5 * rng.normal(size=50)}
    out = evaluate(t, p)
    assert {"rmse_a", "mae_b", "r2_a", "nrmse_b", "mean_r2", "min_r2", "mean_nrmse"} <= set(out)
    assert out["nrmse_a"] == pytest.approx(out["nrmse_b"], rel=0.5)               # comparable despite 1e6 scale
    assert out["rmse_b"] > 1e3 * out["rmse_a"]                                     # raw RMSE is not comparable
    assert out["mean_r2"] == pytest.approx((out["r2_a"] + out["r2_b"]) / 2) and out["min_r2"] == min(out["r2_a"], out["r2_b"])
    const = evaluate({"a": np.ones(5), "b": rng.normal(size=5)}, {"a": np.ones(5), "b": rng.normal(size=5)})
    assert np.isnan(const["r2_a"]) and np.isnan(const["mean_r2"])                  # undefined stays undefined


# ------------------------------------------------------------------ statistics
def test_summarize_matches_numpy():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"g": np.repeat(["x", "y"], 9), "v": rng.normal(size=18)})
    s = summarize(df, ["g"], "v").set_index("g")
    for g in ("x", "y"):
        v = df[df.g == g].v.to_numpy()
        assert s.loc[g, "mean"] == pytest.approx(v.mean()) and s.loc[g, "std"] == pytest.approx(v.std(ddof=1))
        assert s.loc[g, "median"] == pytest.approx(np.median(v)) and s.loc[g, "n"] == 9
        assert s.loc[g, "q25"] == pytest.approx(np.percentile(v, 25)) and s.loc[g, "q75"] == pytest.approx(np.percentile(v, 75))


def test_kaplan_meier_median_handles_right_censoring():
    assert km_median([1, 2, 3, 4], [1, 1, 1, 1]) == 2.0                          # S(2) = 0.5 (KM definition)
    assert km_median([3, 4, 5, 6, 6], [1, 1, 1, 0, 0]) == 5.0                    # hand computed: S = .8, .6, .4
    assert np.isnan(km_median([3, 5, 6, 6, 6], [1, 0, 0, 0, 0]))                  # survival never reaches 0.5
    assert km_median([15, 30, 20, 30], [1, 0, 1, 0]) == 20.0
    with pytest.raises(ad.DesignError):
        km_median([1, 2], [True])


def test_censoring_summary_never_treats_the_budget_as_a_run_count():
    s = censoring_summary([15, np.nan, 20, np.nan], 30)
    assert s["reached"] == 2 and s["total"] == 4 and s["fraction_reached"] == 0.5
    assert s["mean_runs_reached_only"] == 17.5 and s["median_runs_reached_only"] == 17.5      # censored seeds excluded
    assert s["mean_runs_reached_only"] != pytest.approx(np.mean([15, 30, 20, 30]))              # NOT the naive average
    assert s["km_median_runs"] == 20.0 and "2/4" in s["label"] and "censored" in s["label"]
    none = censoring_summary([np.nan, np.nan, np.nan], 30)
    assert none["reached"] == 0 and np.isnan(none["mean_runs_reached_only"]) and np.isnan(none["km_median_runs"])
    allr = censoring_summary([12.0, 14.0, 13.0], 30)
    assert allr["fraction_reached"] == 1.0 and allr["km_median_runs"] == 13.0


def test_holm_adjustment():
    p = np.array([0.01, 0.04, 0.03, 0.5])
    adj = holm_adjust(p)
    order = np.argsort(p)
    manual, run = {}, 0.0
    for rank, i in enumerate(order):
        run = max(run, (4 - rank) * p[i])
        manual[i] = min(run, 1.0)
    assert np.allclose(adj, [manual[i] for i in range(4)]) and np.all(adj >= p)
    nan = holm_adjust(np.array([0.01, np.nan, 0.2]))
    assert np.isnan(nan[1]) and nan[0] == pytest.approx(0.02)


def test_paired_comparison_counts_means_and_wilcoxon():
    rng = np.random.default_rng(2)
    base = rng.normal(1.0, 0.1, 12)
    rows = []
    for s in range(12):
        rows.append({"problem": "p", "seed": s, "budget": 20, "group": "A", "v": base[s]})
        rows.append({"problem": "p", "seed": s, "budget": 20, "group": "B", "v": base[s] - 0.2 + 0.05 * rng.standard_normal()})
    df = pd.DataFrame(rows)
    r = paired_compare(df, "A", "B", "v")
    d = df[df.group == "B"].v.to_numpy() - df[df.group == "A"].v.to_numpy()
    assert r["n_pairs"] == 12 and r["mean_diff"] == pytest.approx(d.mean()) and r["std_diff"] == pytest.approx(d.std(ddof=1))
    assert r["b_better"] == int((d < 0).sum()) and r["b_worse"] == int((d > 0).sum()) and r["ties"] == 0
    assert r["wilcoxon_p"] == pytest.approx(sps.wilcoxon(d).pvalue) and r["wilcoxon_p"] < 0.01
    hi = paired_compare(df, "A", "B", "v", lower_is_better=False)
    assert hi["b_better"] == r["b_worse"]
    same = pd.concat([df[df.group == "A"], df[df.group == "A"].assign(group="C")])
    t = paired_compare(same, "A", "C", "v")
    assert t["ties"] == 12 and np.isnan(t["wilcoxon_p"]) and t["mean_diff"] == 0
    with pytest.raises(ad.DesignError, match="no common rows"):
        paired_compare(df, "A", "Z", "v")
