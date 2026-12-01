"""Phase 6 benchmark: the four groups A-D on SYNTHETIC multi-response problems with known truth.

  python phase6_benchmark.py run     --problems structural_residual --seeds 0-3 --out output/phase6_benchmark.csv
  python phase6_benchmark.py analyze --out output/phase6_benchmark.csv [--tau-each 0.95] [--tau-agg 0.97]
  python phase6_benchmark.py stop    --problems structural_residual --seeds 0-1 --out output/phase6_stopmode.csv

`run` appends rows to the CSV after every (problem, seed), so an interrupted run keeps its results and can be continued
with other seeds.  Groups: A traditional + RSM, B adaptive + RSM, C traditional + RSM + ML residual, D adaptive + RSM +
ML residual; A(b)/C(b) = ablation baseline (same initial design, one-shot response-blind augmentation); B(fixed) =
adaptive with frozen GPR hyper-parameters.  All numbers are on an independent validation set of 1024 points.
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd

from adore_doe import benchmark as bm
from adore_doe.active_learning import MultiResponseStopping


def parse_seeds(txt):
    a, _, b = txt.partition("-")
    return tuple(range(int(a), int(b or a) + 1))


def make_cfg(seeds, args):
    return bm.BenchmarkConfig(budgets=tuple(int(x) for x in args.budgets.split(",")), n0=args.n0, seeds=seeds,
                              traditional=("oneshot_i_optimal",), ablation_b=True,
                              adaptive_variants=("reestimate", "fixed"), final_models=("rsm", "hybrid"))


def cmd_run(args):
    warnings.simplefilter("ignore")
    cfg = make_cfg(parse_seeds(args.seeds), args)
    for name in args.problems.split(","):
        bm.run_benchmark(bm.get_problem(name), cfg, out_csv=args.out, progress=print)


def cmd_stop(args):
    warnings.simplefilter("ignore")
    cfg = make_cfg(parse_seeds(args.seeds), args)
    st = MultiResponseStopping(n_max=int(args.budgets.split(",")[-1]), response_min_r2=args.tau_each,
                               aggregate_r2=args.tau_agg, consecutive=3)
    for name in args.problems.split(","):
        for s in cfg.seeds:
            rows = bm.run_stop_mode(bm.get_problem(name), s, cfg, st, cv={"n_splits": 5})
            pd.DataFrame(rows).to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
            print(f"{name} seed {s}: stopped at {rows[0]['n_stop']} runs ({rows[0]['stop_reason']})", flush=True)


def cmd_analyze(args):
    df = pd.read_csv(args.out)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"{len(df)} rows; problems {sorted(df.problem.unique())}; seeds per problem "
          f"{df.groupby('problem').seed.nunique().to_dict()}; groups {sorted(df.group.unique())}")
    for metric in ("mean_nrmse", "mean_r2"):
        print(f"\n=== fixed budget: {metric} (mean ± std over seeds; validation set, Synthetic) ===")
        t = bm.fixed_budget_table(df, metric)
        for prob, g in t.groupby("problem"):
            print(f"\n{prob}")
            print(g.pivot(index="budget", columns="group", values="mean ± std")[
                [c for c in ["A", "A(b)", "B", "B(fixed)", "C", "C(b)", "D"] if c in g.group.values]].to_string())
    for tau in args.targets:
        ts = bm.target_summary(bm.runs_to_target(df, tau_each=tau, tau_agg=args.tau_agg))
        print(f"\n=== runs to target: every response R2 >= {tau}" + (f" and mean R2 >= {args.tau_agg}" if args.tau_agg else "") + " ===")
        print(ts[["problem", "group", "reached", "total", "median_runs_reached_only", "km_median_runs"]].to_string(index=False))
    print("\n=== paired comparisons on mean_nrmse (diff = second - first; negative = second better) ===")
    pt = bm.paired_table(df)
    print(pt[pt.budget.isin([20, 30])][["problem", "budget", "a", "b", "n_pairs", "mean_diff", "b_better", "ties", "b_worse",
                                       "wilcoxon_p", "wilcoxon_p_holm"]].round(4).to_string(index=False))
    h = df[df.model == "hybrid"]
    if len(h):
        lc = [c for c in h.columns if c.startswith("learner_")]
        none = (h[lc] == "none").to_numpy().mean(axis=1)
        print("\nshare of hybrid fits that fell back to 'no correction', by problem/group:")
        print(h.assign(none_share=none).groupby(["problem", "group"]).none_share.mean().round(2).unstack().to_string())
    if args.plots:
        os.makedirs(args.plots, exist_ok=True)
        for prob in df.problem.unique():
            bm.plot_learning_curves(df, prob, "mean_nrmse", save_path=os.path.join(args.plots, f"learning_curve_{prob}.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "analyze", "stop"])
    ap.add_argument("--problems", default="quadratic_exact,structural_residual,ic_like")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--budgets", default="15,20,25,30")
    ap.add_argument("--n0", type=int, default=12)
    ap.add_argument("--out", default="output/phase6_benchmark.csv")
    ap.add_argument("--tau-each", dest="tau_each", type=float, default=0.95)
    ap.add_argument("--tau-agg", dest="tau_agg", type=float, default=None)
    ap.add_argument("--targets", type=float, nargs="*", default=[0.90, 0.95, 0.99])
    ap.add_argument("--plots", default="output")
    args = ap.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze, "stop": cmd_stop}[args.mode](args)


if __name__ == "__main__":
    main()
