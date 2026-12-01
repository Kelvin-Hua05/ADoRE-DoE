import numpy as np
import pandas as pd
import pytest

import adore_doe as ad
from adore_doe.active_learning import MultiResponseStopping
from adore_doe.benchmark import (BenchmarkConfig, Problem, fixed_budget_table, paired_table, plot_learning_curves,
                                 run_seed, run_stop_mode, runs_to_target, summarize, target_summary)

F2 = [ad.Factor("A", 0, 10), ad.Factor("B", 0, 10)]
TINY = Problem("tiny", F2, ["y1", "y2"],
               lambda Z: {"y1": 1 + Z[:, 0] - Z[:, 1] + 0.5 * Z[:, 0] * Z[:, 1], "y2": 100 * (np.sin(2 * Z[:, 0]) + Z[:, 1] ** 2)}, 0.02)


def rows(spec):
    """spec: list of (group, seed, budget, r2_a, r2_b, nrmse)"""
    return pd.DataFrame([{"problem": "p", "group": g, "seed": s, "budget": b, "r2_a": a, "r2_b": c,
                          "mean_r2": (a + c) / 2, "mean_nrmse": n} for g, s, b, a, c, n in spec])


# ------------------------------------------------------------------ fixed-budget table
def test_fixed_budget_table_matches_manual_statistics_and_orders_groups():
    rng = np.random.default_rng(0)
    spec = [(g, s, b, 0.9, 0.9, rng.uniform(0.1, 0.5)) for g in ("D", "A", "B(fixed)", "A(b)", "B", "C") for s in range(6) for b in (15, 20)]
    df = rows(spec)
    t = fixed_budget_table(df)
    sub = t[(t.group == "A") & (t.budget == 20)].iloc[0]
    v = df[(df.group == "A") & (df.budget == 20)].mean_nrmse.to_numpy()
    assert sub["mean"] == pytest.approx(v.mean()) and sub["std"] == pytest.approx(v.std(ddof=1)) and sub["n"] == 6
    assert sub["median"] == pytest.approx(np.median(v)) and "±" in sub["mean ± std"]
    assert list(t[t.budget == 15].group) == ["A", "A(b)", "B", "B(fixed)", "C", "D"]


# ------------------------------------------------------------------ target accuracy and censoring
def test_runs_to_target_is_the_first_budget_meeting_every_response_threshold():
    spec = []
    for b, (a, c) in zip((15, 20, 25), ((0.90, 0.90), (0.96, 0.96), (0.99, 0.99))):
        spec.append(("A", 0, b, a, c, 0.1))                                 # reaches at 20
    for b, (a, c) in zip((15, 20, 25), ((0.96, 0.89), (0.99, 0.89), (0.99, 0.94))):
        spec.append(("A", 1, b, a, c, 0.1))                                 # one response always short: never
    for b, (a, c) in zip((15, 20, 25), ((0.96, 0.96), (0.80, 0.80), (0.99, 0.99))):
        spec.append(("A", 2, b, a, c, 0.1))                                 # reaches at 15, drops later: first one counts
    t = runs_to_target(rows(spec), tau_each=0.95).set_index("seed")
    assert t.loc[0, "runs_to_target"] == 20 and np.isnan(t.loc[1, "runs_to_target"]) and t.loc[2, "runs_to_target"] == 15
    assert (t.n_max == 25).all()


def test_aggregate_threshold_never_replaces_the_individual_threshold():
    df = rows([("A", 0, 15, 0.99, 0.89, 0.1), ("A", 1, 15, 0.91, 0.91, 0.1), ("A", 2, 15, 0.96, 0.94, 0.1)])
    t = runs_to_target(df, tau_each=0.90, tau_agg=0.95).set_index("seed")
    assert np.isnan(t.loc[0, "runs_to_target"])      # mean .94 < .95 and one response below .90
    assert np.isnan(t.loc[1, "runs_to_target"])      # both >= .90 but the mean .91 < .95: the aggregate fails
    assert t.loc[2, "runs_to_target"] == 15          # mean exactly .95 and both >= .90
    only_each = runs_to_target(df, tau_each=0.90).set_index("seed")
    assert np.isnan(only_each.loc[0, "runs_to_target"]) and only_each.loc[1, "runs_to_target"] == 15


def test_target_summary_reports_censoring_and_never_averages_the_budget():
    spec = []
    for s, hit in enumerate((15, 20, None, None, 25)):
        for b in (15, 20, 25):
            ok = hit is not None and b >= hit
            spec.append(("A", s, b, 0.99 if ok else 0.5, 0.99 if ok else 0.5, 0.1))
    ts = target_summary(runs_to_target(rows(spec), 0.95)).iloc[0]
    assert ts["reached"] == 3 and ts["total"] == 5 and ts["fraction_reached"] == 0.6
    assert ts["mean_runs_reached_only"] == pytest.approx(20.0)                       # (15 + 20 + 25) / 3, censored excluded
    assert ts["mean_runs_reached_only"] != pytest.approx(np.mean([15, 20, 25, 25, 25]))
    assert "3/5" in ts["label"] and "censored at 25" in ts["label"]
    assert ts["km_median_runs"] == 25.0                                               # S(15) = .8, S(20) = .6, S(25) = .2 (hand computed)
    none = target_summary(runs_to_target(rows([("B", s, b, 0.5, 0.5, 0.1) for s in range(3) for b in (15, 20)]), 0.95)).iloc[0]
    assert none["reached"] == 0 and np.isnan(none["mean_runs_reached_only"]) and np.isnan(none["km_median_runs"])


# ------------------------------------------------------------------ paired comparison
def test_paired_table_counts_budgets_and_holm_adjustment():
    rng = np.random.default_rng(1)
    spec = []
    for s in range(10):
        base = rng.uniform(0.3, 0.5)
        for b in (15, 20):
            spec += [("A", s, b, 0.9, 0.9, base), ("B", s, b, 0.9, 0.9, base - 0.1 - 0.01 * rng.standard_normal()),
                     ("C", s, b, 0.9, 0.9, base)]                                      # C is identical to A
    df = rows(spec)
    t = paired_table(df, pairs=(("A", "B"), ("A", "C"), ("A", "Z")))
    assert set(t.budget) == {15, 20} and set(zip(t.a, t.b)) == {("A", "B"), ("A", "C")}      # missing group skipped
    ab = t[(t.a == "A") & (t.b == "B") & (t.budget == 15)].iloc[0]
    A = df[(df.group == "A") & (df.budget == 15)].set_index("seed").mean_nrmse
    B = df[(df.group == "B") & (df.budget == 15)].set_index("seed").mean_nrmse
    assert ab.mean_diff == pytest.approx((B - A).mean()) and ab.b_better == 10 and ab.b_worse == 0 and ab.n_pairs == 10
    ac = t[(t.a == "A") & (t.b == "C")].iloc[0]
    assert ac.ties == 10 and np.isnan(ac.wilcoxon_p)
    sig = t.dropna(subset=["wilcoxon_p"])
    assert (sig.wilcoxon_p_holm >= sig.wilcoxon_p - 1e-12).all() and (sig.wilcoxon_p_holm <= 1).all()
    assert paired_table(df, pairs=(("A", "Z"),)).empty


def test_learning_curve_plot_draws_every_group_and_saves(tmp_path):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(2)
    df = rows([(g, s, b, 0.9, 0.9, 0.5 - 0.01 * b + 0.02 * rng.standard_normal()) for g in ("A", "B", "D") for s in range(5) for b in (15, 20, 25)])
    out = tmp_path / "lc.png"
    ax = plot_learning_curves(df, "p", save_path=out)
    assert len(ax.lines) == 3 and "mean_nrmse" in ax.get_ylabel() and "Synthetic" in ax.get_title() and out.exists()
    assert any("5 seeds" in t.get_text() for t in ax.get_legend().get_texts())
    plt.close("all")


# ------------------------------------------------------------------ stopping-point mode (ADR-012)
def cfg(**kw):
    base = dict(budgets=(12,), n0=8, seeds=(0,), n_val=100, gp_restarts=1, n_candidates=120, n_integration=64)
    base.update(kw)
    return BenchmarkConfig(**base)


def test_stop_mode_reports_gpr_rsm_and_hybrid_on_the_same_validation_set():
    st = MultiResponseStopping(n_max=11, response_min_r2=0.9999, consecutive=1, n_min=1)
    out = pd.DataFrame(run_stop_mode(TINY, 0, cfg(), st, cv={"n_splits": 3}))
    assert list(out.model) == ["gpr", "rsm", "hybrid"] and (out.group == "stop-mode").all()
    assert (out.stop_reason == "budget_exhausted").all() and not out.target_met.any()          # honest: not reached
    assert (out.n_stop == 11).all() and (out.n_max == 11).all()                                   # budget is exact
    assert {"cv_r2_y1", "cv_r2_y2", "aggregate_cv_r2", "r2_y1", "rmse_y2", "mean_r2"} <= set(out.columns)
    assert out.init_id.nunique() == 1
    shared = run_seed(TINY, 0, cfg(budgets=(9,), final_models=("rsm",)))
    init_b = {r["init_id"] for r in shared if r["group"] == "B"}
    assert init_b == {out.init_id.iloc[0]}                                                           # same start as the protocol
    again = pd.DataFrame(run_stop_mode(TINY, 0, cfg(), st, cv={"n_splits": 3}))
    pd.testing.assert_frame_equal(out, again)                                                       # reproducible


def test_stop_mode_stops_early_when_the_target_is_easy_and_budget_is_never_exceeded():
    st = MultiResponseStopping(n_max=14, response_min_r2=-5.0, consecutive=1, n_min=1)
    out = pd.DataFrame(run_stop_mode(TINY, 1, cfg(), st, cv={"n_splits": 3}))
    assert (out.stop_reason == "target_reached").all() and out.target_met.all() and (out.n_stop == 8).all()
    st2 = MultiResponseStopping(n_max=10, response_min_r2=0.9999, consecutive=2, n_min=1, batch_size=3)
    big = pd.DataFrame(run_stop_mode(TINY, 1, cfg(), st2, cv={"n_splits": 3}))
    assert (big.n_stop == 10).all()                                                                  # last batch trimmed to the budget
