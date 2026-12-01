"""Summary statistics for multi-seed benchmarks, including RIGHT-CENSORED 'runs to target' data (research_methodology §9).

* summarize(): mean, std (ddof = 1), median, IQR over seeds;
* censoring: a seed that never reaches the target within the largest budget is CENSORED at that budget, never
  counted as having needed `n_max` runs.  `censoring_summary` reports k/N reached, the mean / median over the REACHED
  seeds (explicitly labelled as conditional on reaching) and the Kaplan-Meier median (valid under right censoring);
* paired comparisons between two groups on the same seeds (mean difference, wins / ties / losses, Wilcoxon
  signed-rank p-value) with Holm adjustment across the comparisons made.  The p-values are descriptive: with a few
  seeds and many comparisons they are NOT proof of superiority (research_methodology §11).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..exceptions import DesignError


def summarize(df: pd.DataFrame, by, value: str) -> pd.DataFrame:
    g = df.groupby(list(by))[value]
    out = g.agg(n="count", mean="mean", std="std", median="median").reset_index()
    q = g.quantile([0.25, 0.75]).unstack().reset_index()
    q.columns = list(by) + ["q25", "q75"]
    return out.merge(q, on=list(by))


def km_median(times, observed) -> float:
    """Kaplan-Meier median of right-censored times; NaN if the survival curve never reaches 0.5."""
    t = np.asarray(times, float)
    o = np.asarray(observed, bool)
    if t.shape != o.shape or len(t) == 0:
        raise DesignError("times and observed must have the same non-zero length.")
    surv = 1.0
    for u in np.unique(t[o]):
        at_risk = np.sum(t >= u)
        d = np.sum((t == u) & o)
        surv *= 1 - d / at_risk
        if surv <= 0.5 + 1e-12:
            return float(u)
    return float("nan")


def censoring_summary(runs_to_target, n_max: float) -> dict:
    """`runs_to_target`: array with NaN for seeds that never reached the target."""
    r = np.asarray(runs_to_target, float)
    reached = np.isfinite(r)
    k, n = int(reached.sum()), len(r)
    times = np.where(reached, r, n_max)
    return {"reached": k, "total": n, "fraction_reached": k / n if n else float("nan"),
            "label": f"{k}/{n} seeds reached the target (right-censored at {n_max:g} runs for the rest)",
            "mean_runs_reached_only": float(r[reached].mean()) if k else float("nan"),
            "median_runs_reached_only": float(np.median(r[reached])) if k else float("nan"),
            "km_median_runs": km_median(times, reached) if n else float("nan")}


def holm_adjust(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    m = int(np.sum(~np.isnan(p)))
    adj = np.full(len(p), np.nan)
    run = 0.0
    for rank, i in enumerate(order[:m]):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def paired_compare(df: pd.DataFrame, a: str, b: str, value: str, keys=("problem", "seed", "budget"),
                   lower_is_better: bool = True, tol: float = 1e-12) -> dict:
    """Compare group b with group a on identical (problem, seed, budget) rows: diff = value_b - value_a."""
    A = df[df.group == a].set_index(list(keys))[value]
    B = df[df.group == b].set_index(list(keys))[value]
    idx = A.index.intersection(B.index)
    if len(idx) == 0:
        raise DesignError(f"no common rows between groups {a!r} and {b!r}.")
    d = (B.loc[idx] - A.loc[idx]).to_numpy()
    d = d[np.isfinite(d)]
    better = (d < -tol) if lower_is_better else (d > tol)
    worse = (d > tol) if lower_is_better else (d < -tol)
    try:
        p = float(stats.wilcoxon(d).pvalue) if np.any(np.abs(d) > tol) else float("nan")
    except ValueError:
        p = float("nan")
    return {"a": a, "b": b, "n_pairs": int(len(d)), "mean_diff": float(d.mean()),
            "std_diff": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
            "b_better": int(better.sum()), "ties": int(len(d) - better.sum() - worse.sum()), "b_worse": int(worse.sum()),
            "wilcoxon_p": p}
