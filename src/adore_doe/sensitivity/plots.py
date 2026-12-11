"""Plots for the sensitivity tools (matplotlib is an optional extra: pip install 'adore-doe[plot]')."""
from __future__ import annotations

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError as e:
    raise ImportError("Plotting needs matplotlib: pip install 'adore-doe[plot]'") from e


def _ax(ax):
    return plt.subplots(figsize=(6.5, 4.2))[1] if ax is None else ax


def _save(ax, path):
    if path is not None:
        ax.figure.savefig(path, dpi=150, bbox_inches="tight")
    return ax


def plot_tornado(df, response: str, ax=None, save_path=None):
    d = df[df.response == response].sort_values("abs_swing")
    ax = _ax(ax)
    y = np.arange(len(d))
    ax.barh(y, d.y_low - d.base, color="#5B9BD5", label="input at low")
    ax.barh(y, d.y_high - d.base, color="#ED7D31", label="input at high")
    ax.set_yticks(y)
    ax.set_yticklabels(d.input)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"change of {response} from the base value")
    ax.set_title(f"Tornado: {response}", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="x")
    return _save(ax, save_path)


def plot_mc_histograms(results: dict, response: str, ax=None, save_path=None, bins: int = 60):
    """Overlay of the Monte-Carlo distributions of several settings (e.g. 'before' and 'after')."""
    ax = _ax(ax)
    lo = min(r.samples[response].min() for r in results.values())
    hi = max(r.samples[response].max() for r in results.values())
    edges = np.linspace(lo, hi, bins + 1)
    for name, r in results.items():
        ax.hist(r.samples[response], bins=edges, alpha=0.5, density=True, label=f"{name} (mean {r.samples[response].mean():.4g})")
    first = next(iter(results.values()))
    if first.specs and response in first.specs:
        a, b = first.specs[response]
        ax.axvspan(max(a, lo), min(b, hi), color="green", alpha=0.08, label="specification window")
    ax.set_xlabel(response)
    ax.set_ylabel("density")
    ax.set_title(f"Monte-Carlo distribution of {response}", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return _save(ax, save_path)


def plot_sobol(df, response: str | None = None, ax=None, save_path=None):
    d = df if response is None else df[df.response == response]
    ax = _ax(ax)
    x = np.arange(len(d))
    w = 0.38
    ax.bar(x - w / 2, d.S1, w, label="S1 (first order)", yerr=None if "S1_low" not in d else [d.S1 - d.S1_low, d.S1_high - d.S1], capsize=3)
    ax.bar(x + w / 2, d.ST, w, label="ST (total)", yerr=None if "ST_low" not in d else [d.ST - d.ST_low, d.ST_high - d.ST], capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(d.input)
    ax.set_ylabel("Sobol index")
    ax.set_title("Sobol' indices" + (f": {response}" if response else ""), fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    return _save(ax, save_path)
