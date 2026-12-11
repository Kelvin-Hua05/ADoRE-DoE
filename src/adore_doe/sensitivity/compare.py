"""Robustness comparison of settings (e.g. before vs after optimisation, or several Pareto candidates).

Every setting is run through the SAME uniform input numbers and the SAME coefficient draws (common random numbers),
so differences between settings are caused by the settings.  Settings may be dicts (actual units) or OptimizationResult
objects.  Ranking: larger probability of meeting ALL specifications first (if specs are given), otherwise smaller
mean CV first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..exceptions import DesignError
from .montecarlo import monte_carlo


def _setting(x) -> dict:
    return dict(x.setting) if hasattr(x, "setting") and not isinstance(x, dict) else dict(x)


class Comparison:
    def __init__(self, names, results, specs):
        self.names, self.results, self.specs = list(names), dict(results), specs

    @property
    def summary(self) -> pd.DataFrame:
        frames = []
        for nme in self.names:
            s = self.results[nme].summary().copy()
            s.insert(0, "setting", nme)
            frames.append(s.reset_index())
        return pd.concat(frames, ignore_index=True).set_index(["setting", "response"])

    @property
    def joint(self) -> pd.Series:
        return pd.Series({n: self.results[n].joint_probability for n in self.names}, name="P(all specs met)")

    @property
    def ranking(self) -> pd.DataFrame:
        s = self.summary
        cv = s.groupby(level="setting")["CV"].mean().reindex(self.names)
        df = pd.DataFrame({"mean_CV": cv, "P(all specs met)": self.joint.reindex(self.names)})
        by, asc = (["P(all specs met)", "mean_CV"], [False, True]) if self.specs else (["mean_CV"], [True])
        df = df.sort_values(by, ascending=asc, kind="stable")
        df["rank"] = np.arange(1, len(df) + 1)
        return df

    def deltas(self, a: str, b: str) -> pd.DataFrame:
        """b relative to a: mean shift, STD ratio, change of P(meet)."""
        sa, sb = self.results[a].summary(), self.results[b].summary()
        out = pd.DataFrame({"mean_shift": sb["Mean"] - sa["Mean"], "STD_ratio": sb["STD"] / sa["STD"]})
        if "P(meet)" in sa:
            out["P(meet)_change"] = sb["P(meet)"] - sa["P(meet)"]
        return out


def compare_settings(surrogate, settings: dict, dist, *, n: int = 10_000, specs: dict | None = None,
                     include_coef: bool = True, include_residual: bool = False, coef_dist: str = "normal",
                     seed=None, sampling: str = "random") -> Comparison:
    if len(settings) < 2:
        raise DesignError("give at least two settings to compare.")
    from ..core.seed import SeedManager
    sm = SeedManager(seed)
    u = dist.uniforms(n, sm.rng("inputs"), sampling)
    res = {}
    for name, st in settings.items():
        res[name] = monte_carlo(surrogate, _setting(st), dist, n=n, include_input=True, include_coef=include_coef,
                                include_residual=include_residual, coef_dist=coef_dist, specs=specs,
                                seed=sm.root, u=u)
    return Comparison(settings.keys(), res, specs)


def before_after(surrogate, before, after, dist, **kw) -> Comparison:
    """The user's workflow: Monte-Carlo at the current setting and at the optimised setting, side by side."""
    return compare_settings(surrogate, {"before": before, "after": after}, dist, **kw)
