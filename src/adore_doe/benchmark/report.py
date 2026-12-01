"""Tables and plots from the benchmark rows (research_methodology §9.2).

fixed_budget_table : mean / std / median / IQR over seeds per (problem, group, budget);
runs_to_target     : first budget at which a group meets the target (every response R^2 >= tau_each AND, if given, the
                     aggregate R^2 >= tau_agg -- the same rule as the stopping criterion, evaluated on the independent
                     validation set); seeds that never reach it are CENSORED (NaN), never assigned the budget;
target_summary     : k/N reached, mean / median over the reached seeds (labelled), Kaplan-Meier median;
paired_table       : paired comparisons between groups on identical (problem, seed, budget) rows with Holm adjustment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..active_learning.stopping import check_round
from .stats import censoring_summary, holm_adjust, paired_compare, summarize

DEFAULT_PAIRS = (("A", "B"), ("C", "D"), ("A", "C"), ("B", "D"), ("A", "D"), ("A(b)", "B"))


def _group_order(groups):
    base = ["A", "A(b)", "A(ccd)", "A(d)", "B", "B(fixed)", "C", "C(b)", "C(ccd)", "C(d)", "D", "D(fixed)"]
    return sorted(set(groups), key=lambda g: base.index(g) if g in base else len(base))


def fixed_budget_table(df: pd.DataFrame, metric: str = "mean_nrmse") -> pd.DataFrame:
    t = summarize(df, ["problem", "group", "budget"], metric)
    t["mean ± std"] = [f"{m:.4f} ± {s:.4f}" if np.isfinite(s) else f"{m:.4f}" for m, s in zip(t["mean"], t["std"])]
    t["g"] = t["group"].map({g: i for i, g in enumerate(_group_order(t["group"]))})
    return t.sort_values(["problem", "budget", "g"]).drop(columns="g").reset_index(drop=True)


def runs_to_target(df: pd.DataFrame, tau_each: float = 0.95, tau_agg: float | None = None) -> pd.DataFrame:
    out = []
    for (prob, group, seed), g in df.groupby(["problem", "group", "seed"]):
        g = g.sort_values("budget")
        resp = [c[3:] for c in g.columns if c.startswith("r2_") and g[c].notna().all()]
        hit = np.nan
        for _, row in g.iterrows():
            chk = check_round({r: row[f"r2_{r}"] for r in resp}, response_min_r2=tau_each, aggregate_r2=tau_agg)
            if chk.met:
                hit = float(row["budget"])
                break
        out.append({"problem": prob, "group": group, "seed": seed, "runs_to_target": hit, "n_max": float(g.budget.max())})
    return pd.DataFrame(out)


def target_summary(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (prob, group), g in per_seed.groupby(["problem", "group"]):
        s = censoring_summary(g.runs_to_target.to_numpy(), float(g.n_max.iloc[0]))
        rows.append({"problem": prob, "group": group, **s})
    t = pd.DataFrame(rows)
    t["g"] = t["group"].map({g: i for i, g in enumerate(_group_order(t["group"]))})
    return t.sort_values(["problem", "g"]).drop(columns="g").reset_index(drop=True)


def paired_table(df: pd.DataFrame, pairs=DEFAULT_PAIRS, metric: str = "mean_nrmse", lower_is_better: bool = True) -> pd.DataFrame:
    rows = []
    present = set(df.group)
    for prob, dp in df.groupby("problem"):
        for a, b in pairs:
            if a not in present or b not in present:
                continue
            for bud, db in dp.groupby("budget"):
                if not ({a, b} <= set(db.group)):
                    continue
                r = paired_compare(db, a, b, metric, lower_is_better=lower_is_better)
                rows.append({"problem": prob, "budget": bud, **r})
    t = pd.DataFrame(rows)
    if len(t):
        t["wilcoxon_p_holm"] = holm_adjust(t["wilcoxon_p"].to_numpy())
    return t


def plot_learning_curves(df: pd.DataFrame, problem: str, metric: str = "mean_nrmse", ax=None, save_path=None):
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("Plotting needs matplotlib: pip install 'adore-doe[plot]'") from e
    d = df[df.problem == problem]
    ax = plt.subplots(figsize=(6.5, 4.5))[1] if ax is None else ax
    for g in _group_order(d.group):
        s = summarize(d[d.group == g], ["budget"], metric).sort_values("budget")
        ax.plot(s.budget, s["mean"], marker="o", label=f"{g} (n={int(s.n.max())} seeds)")
        if s["std"].notna().any():
            ax.fill_between(s.budget, s["mean"] - s["std"].fillna(0), s["mean"] + s["std"].fillna(0), alpha=0.12)
    ax.set_xlabel("runs (budget)")
    ax.set_ylabel(metric + " on the independent validation set")
    ax.set_title(f"{problem} - Synthetic Benchmark (mean ± std over seeds)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    if save_path is not None:
        ax.figure.savefig(save_path, dpi=150, bbox_inches="tight")
    return ax
