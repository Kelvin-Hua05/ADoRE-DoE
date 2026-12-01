import numpy as np
import pandas as pd
import pytest

import adore_doe as ad
from adore_doe.benchmark.protocol import (BenchmarkConfig, adaptive_snapshots, run_benchmark, run_seed,
                                          validation_set)
from adore_doe.benchmark.problems import Problem, get_problem
from adore_doe.design import Region

F2 = [ad.Factor("A", 0, 10), ad.Factor("B", 0, 10)]
TINY = Problem("tiny", F2, ["y1", "y2"],
               lambda Z: {"y1": 1 + Z[:, 0] - Z[:, 1] + 0.5 * Z[:, 0] * Z[:, 1],
                          "y2": 100 * (np.sin(2 * Z[:, 0]) + Z[:, 1] ** 2)}, 0.02)
EXACT = Problem("exact2", F2, ["y1", "y2"],
                lambda Z: {"y1": 1 + Z[:, 0] - Z[:, 1] + 0.5 * Z[:, 0] * Z[:, 1], "y2": 5 + Z[:, 0] ** 2 - Z[:, 1]}, 0.001)


def cfg(**kw):
    base = dict(budgets=(9, 10, 11), n0=8, seeds=(0,), final_models=("rsm",), n_val=100)
    base.update(kw)
    return BenchmarkConfig(**base)


# ------------------------------------------------------------------ configuration
def test_config_validation():
    for bad in (dict(budgets=(8, 10)), dict(budgets=()), dict(seeds=()), dict(final_models=("gp",)), dict(final_models=()),
                dict(traditional=("grid",)), dict(adaptive_variants=("other",)), dict(n_val=10)):
        with pytest.raises(ad.DesignError):
            cfg(**bad)
    c = cfg(budgets=(11, 9, 10))
    assert c.budgets == (9, 10, 11)                                                # sorted
    with pytest.raises(ad.DesignError, match="below"):
        run_seed(TINY, 0, cfg(n0=5, budgets=(9,)))                                   # n0 < 6 terms of the quadratic model


# ------------------------------------------------------------------ the fairness guarantees (§9.1)
def test_all_groups_share_validation_set_budgets_and_initial_design():
    keep = {}
    rows = pd.DataFrame(run_seed(TINY, 3, cfg(traditional=("oneshot_i_optimal", "oneshot_ccd"),
                                              adaptive_variants=("reestimate", "fixed")), keep))
    assert rows.val_id.nunique() == 1                                                # same independent validation set
    assert set(rows.group) == {"A", "A(ccd)", "A(b)", "B", "B(fixed)"}
    for g, sub in rows.groupby("group"):
        assert list(sub.budget) == [9, 10, 11] and list(sub.n_runs) == [9, 10, 11]   # same budgets, exact run counts
    shared = rows[rows.group.isin(["A(b)", "B", "B(fixed)"])].init_id
    assert shared.nunique() == 1 and shared.iloc[0] != "n/a"                          # identical initial design + responses
    assert set(rows[rows.group.isin(["A", "A(ccd)"])].init_id) == {"n/a"}              # one-shot designs share no start
    z0 = keep[("A(b)", 9)][0][:8]
    for key in (("A(b)", 10), ("A(b)", 11), ("B", 9), ("B", 11), ("B(fixed)", 11)):
        assert np.array_equal(keep[key][0][:8], z0)                                    # the same first n0 points ...
        assert all(np.array_equal(keep[key][1][r][:8], keep[("A(b)", 9)][1][r][:8]) for r in TINY.responses)   # ... and responses


def test_adaptive_snapshots_are_nested_prefixes_and_stay_inside_the_region():
    keep = {}
    run_seed(TINY, 1, cfg(budgets=(9, 10, 12)), keep)
    z9, z10, z12 = (keep[("B", b)][0] for b in (9, 10, 12))
    assert np.array_equal(z10[:9], z9) and np.array_equal(z12[:10], z10)              # one sequence, snapshots at budgets
    assert len({tuple(np.round(r, 9)) for r in z12}) == 12                              # no repeated runs
    assert Region.unit_cube(2).contains(z12).all()
    z0 = keep[("A(b)", 9)][0][:8]
    for b in (9, 10, 12):
        zb = keep[("A(b)", b)][0]
        assert len(zb) == b and np.array_equal(zb[:8], z0) and len({tuple(np.round(r, 9)) for r in zb}) == b


def test_validation_points_never_enter_training_and_is_asserted():
    keep = {}
    run_seed(TINY, 2, cfg(traditional=("oneshot_i_optimal", "oneshot_d_optimal")), keep)
    Zv, _ = validation_set(TINY, cfg())
    for (g, b), (Z, _) in keep.items():
        d = np.max(np.abs(Z[:, None, :] - Zv[None, :, :]), axis=2).min()
        assert d > 1e-9, (g, b)
    assert {"A(d)", "A(b)", "B", "A"} <= {g for g, _ in keep}
    from adore_doe.active_learning import EvaluationSet
    with pytest.raises(ad.DesignError, match="coincide"):
        EvaluationSet(Zv, 0).check_disjoint(Zv[:2])                                     # the guard used by run_seed


def test_a_and_c_use_the_same_design_and_data_so_c_equals_a_when_no_correction_is_made():
    rows = pd.DataFrame(run_seed(EXACT, 0, cfg(final_models=("rsm", "hybrid"), hybrid={"min_gain": 0.99}, budgets=(10, 11),
                                               adaptive_variants=("reestimate",))))
    for a, c in (("A", "C"), ("B", "D"), ("A(b)", "C(b)")):
        ra, rc = rows[rows.group == a].set_index("budget"), rows[rows.group == c].set_index("budget")
        assert list(ra.index) == list(rc.index) == [10, 11]
        assert np.allclose(ra.mean_r2, rc.mean_r2) and np.allclose(ra.rmse_y1, rc.rmse_y1)     # fallback: hybrid == RSM
        assert (rc.learner_y1 == "none").all() and (rc["lambda_y2"] == 0).all()
        assert (ra.init_id == rc.init_id).all() and (ra.n_runs == rc.n_runs).all()


def test_fixed_variant_is_rsm_only_by_default_and_hybrid_on_request():
    base = dict(final_models=("rsm", "hybrid"), adaptive_variants=("reestimate", "fixed"), ablation_b=False,
                budgets=(10,), hybrid={"min_gain": 0.99})
    r = pd.DataFrame(run_seed(EXACT, 0, cfg(**base)))
    assert set(r.group) == {"A", "C", "B", "D", "B(fixed)"}                       # no D(fixed): cost control, stated in the config
    r2 = pd.DataFrame(run_seed(EXACT, 0, cfg(**base, fixed_variant_models=("rsm", "hybrid"))))
    assert set(r2.group) == {"A", "C", "B", "D", "B(fixed)", "D(fixed)"}
    with pytest.raises(ad.DesignError):
        cfg(fixed_variant_models=())


# ------------------------------------------------------------------ content, determinism, options
def test_rows_have_per_response_metrics_and_sensible_values():
    rows = pd.DataFrame(run_seed(EXACT, 0, cfg(budgets=(10, 12))))
    for col in ("rmse_y1", "mae_y2", "r2_y1", "nrmse_y2", "mean_r2", "min_r2", "mean_nrmse", "n_unique"):
        assert col in rows.columns
    assert (rows.mean_r2 > 0.99).all()                                              # exactly quadratic truth, tiny noise
    assert (rows.n_unique == rows.n_runs).all() and set(rows.model) == {"rsm"}


def test_reproducible_and_seeds_differ_but_share_the_validation_set():
    a, b = pd.DataFrame(run_seed(TINY, 5, cfg())), pd.DataFrame(run_seed(TINY, 5, cfg()))
    c = pd.DataFrame(run_seed(TINY, 6, cfg()))
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a.mean_r2, c.mean_r2) and set(a.init_id) != set(c.init_id)
    assert set(a.val_id) == set(c.val_id)                                           # same validation set across seeds


def test_adaptive_variants_and_strategies_run_and_sequences_are_nested():
    z0 = np.array([[0, 0], [1, 1], [-1, 1], [1, -1], [-1, -1], [0, 1], [1, 0], [-0.5, 0.5]], float)
    y0 = TINY.simulate(z0, np.random.default_rng(0))
    for strat in ("ivr", "max_variance", "i_optimal", "random"):
        for variant in ("reestimate", "fixed"):
            snaps = adaptive_snapshots(TINY, cfg(budgets=(9, 11), adaptive_strategy=strat), z0, y0, variant, 3)
            assert set(snaps) == {9, 11} and np.array_equal(snaps[11][0][:9], snaps[9][0]) and len(snaps[11][0]) == 11
            assert np.array_equal(snaps[9][0][:8], z0)


def test_ccd_rows_exist_only_for_budgets_where_a_ccd_exists():
    p3 = get_problem("quadratic_exact", noise_rel=0.001)
    rows = pd.DataFrame(run_seed(p3, 0, BenchmarkConfig(budgets=(11, 15), n0=10, seeds=(0,), final_models=("rsm",),
                                                        traditional=("oneshot_ccd",), ablation_b=False, n_val=100,
                                                        adaptive_variants=("reestimate",))))
    ccd_rows = rows[rows.group == "A(ccd)"]
    assert list(ccd_rows.budget) == [15] and ccd_rows.n_unique.iloc[0] == 15          # 2^3 + 6 + 1 centre; 11 < 14: skipped
    assert set(rows.group) == {"A(ccd)", "B"}                                          # ablation switched off


def test_run_benchmark_writes_incrementally_and_reports_progress(tmp_path):
    out = tmp_path / "res" / "bench.csv"
    msgs = []
    df = run_benchmark([TINY, EXACT], cfg(seeds=(0, 1), budgets=(9, 10)), out_csv=str(out), progress=msgs.append)
    assert len(msgs) == 4 and msgs[0] == "tiny seed 0 done"
    disk = pd.read_csv(out)
    assert len(disk) == len(df) and set(disk.problem) == {"tiny", "exact2"} and set(disk.seed) == {0, 1}
    assert set(df.group) == {"A", "A(b)", "B"} and len(df) == 2 * 2 * 3 * 2
