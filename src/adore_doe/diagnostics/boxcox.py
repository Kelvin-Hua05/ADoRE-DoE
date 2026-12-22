"""Box-Cox DIAGNOSTIC for an RSM model (v0.4).  It only reports; it never transforms or refits anything.

Model:  y^(lambda) = X beta + e,   y^(lambda) = (y^lambda - 1) / lambda  (lambda != 0),  ln y  (lambda = 0),  e ~ N(0, s^2 I)
Profile log-likelihood of the ORIGINAL y (additive constants dropped):
        l(lambda) = -(n / 2) ln( RSS(lambda) / n ) + (lambda - 1) * sum_i ln y_i
where RSS(lambda) is the residual sum of squares of the regression of y^(lambda) on the model matrix X of the fitted RSM.
lambda_hat maximises l;  the (1 - alpha) interval is  { lambda : l(lambda) >= l(lambda_hat) - chi2_{1, 1-alpha} / 2 }
(likelihood-ratio interval).  LR tests of lambda = 1 (no transformation) and lambda = 0 (log) use 2 (l_max - l(lambda_0)) ~ chi2_1.
Requirements / limits: y must be strictly positive (otherwise "not applicable"); at least one residual degree of freedom;
the search covers `lam_range` (default [-3, 3]) -- an interval reaching the limit is reported as OPEN; the result relies on
normal errors and is low-powered with few residual degrees of freedom.  For an intercept-only model the profile equals
scipy.stats.boxcox_llf (checked in the tests).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats


@dataclass
class BoxCoxResult:
    applicable: bool
    reason: str
    alpha: float
    n: int
    p: int
    lam_hat: float = float("nan")
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    ci_open_low: bool = False
    ci_open_high: bool = False
    loglik_max: float = float("nan")
    loglik_at_0: float = float("nan")
    loglik_at_1: float = float("nan")
    lr_lambda1: tuple = (float("nan"), float("nan"))      # (statistic, p) for H0: lambda = 1
    lr_lambda0: tuple = (float("nan"), float("nan"))      # (statistic, p) for H0: lambda = 0 (log)
    lam_range: tuple = (-3.0, 3.0)
    profile: pd.DataFrame = field(default=None, repr=False)
    _ll: object = field(default=None, repr=False)

    def loglik(self, lam: float) -> float:
        """Profile log-likelihood at an arbitrary (e.g. user-specified) lambda -- diagnostic use only."""
        if not self.applicable:
            raise ValueError(f"Box-Cox is not applicable: {self.reason}")
        return float(self._ll(lam))

    def contains(self, lam: float) -> bool:
        """Is `lam` inside the confidence interval (an open end counts as extending to the search limit)?"""
        if not self.applicable:
            return False
        return bool(self.ci_low - 1e-12 <= lam <= self.ci_high + 1e-12)

    def plot(self, ax=None, save_path=None):
        """Profile log-likelihood with the interval; lambda = 0 and 1 marked (matplotlib: optional extra `plot`)."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            raise ImportError("Plotting needs matplotlib: pip install 'adore-doe[plot]'") from e
        if not self.applicable:
            raise ValueError(f"Box-Cox is not applicable: {self.reason}")
        ax = plt.subplots(figsize=(5.8, 4.2))[1] if ax is None else ax
        ax.plot(self.profile["lambda"], self.profile["loglik"], color="#1f77b4")
        thr = self.loglik_max - stats.chi2.ppf(1 - self.alpha, 1) / 2
        ax.axhline(thr, color="gray", ls="--", lw=1, label=f"{100 * (1 - self.alpha):g}% limit")
        ax.axvline(self.lam_hat, color="#d62728", lw=1, label=f"lambda_hat = {self.lam_hat:.3f}")
        for v, c in ((0.0, "#2ca02c"), (1.0, "#9467bd")):
            ax.axvline(v, color=c, lw=0.8, ls=":")
        ax.set_xlabel("lambda")
        ax.set_ylabel("profile log-likelihood")
        ax.set_title("Box-Cox profile (diagnostic only)", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        if save_path is not None:
            ax.figure.savefig(save_path, dpi=150, bbox_inches="tight")
        return ax


def _make_ll(y, X):
    n = len(y)
    logy = np.log(y)
    slog = float(logy.sum())
    Q, _ = np.linalg.qr(X)

    def ll(lam: float) -> float:
        z = logy if abs(lam) < 1e-10 else np.expm1(lam * logy) / lam
        r = z - Q @ (Q.T @ z)
        rss = float(r @ r)
        return -0.5 * n * np.log(max(rss, 1e-300) / n) + (lam - 1.0) * slog

    return ll


def boxcox_profile(res, alpha: float = 0.05, lam_range: tuple = (-3.0, 3.0), n_grid: int = 601) -> BoxCoxResult:
    """Box-Cox profile diagnostic of an RSMResult (see the module docstring for the definition)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1).")
    lo, hi = float(lam_range[0]), float(lam_range[1])
    if not lo < hi or n_grid < 11:
        raise ValueError("lam_range needs low < high and n_grid >= 11.")
    n, p = res.n, res.p
    base = dict(alpha=alpha, n=n, p=p, lam_range=(lo, hi))
    if res.df_resid < 1:
        return BoxCoxResult(False, "no residual degrees of freedom", **base)
    y = np.asarray(res.y, float)
    if not np.all(y > 0):
        return BoxCoxResult(False, f"y must be strictly positive for Box-Cox (minimum = {y.min():.6g})", **base)
    ll = _make_ll(y, res.X)
    grid = np.linspace(lo, hi, n_grid)
    vals = np.array([ll(g) for g in grid])
    i = int(np.argmax(vals))
    if 0 < i < n_grid - 1:
        step = grid[1] - grid[0]
        opt = optimize.minimize_scalar(lambda t: -ll(t), bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                                       options={"xatol": 1e-10 * max(1.0, step)})
        lam_hat = float(opt.x) if -opt.fun >= vals[i] else float(grid[i])
    else:
        lam_hat = float(grid[i])                                   # maximum at the edge of the search range
    lmax = float(ll(lam_hat))
    thr = lmax - 0.5 * stats.chi2.ppf(1 - alpha, 1)
    f = lambda t: ll(t) - thr
    open_low = open_high = False
    if f(lo) >= 0:
        ci_low, open_low = lo, True
    else:
        ci_low = optimize.brentq(f, lo, lam_hat, xtol=1e-12) if f(lam_hat) > 0 else lam_hat
    if f(hi) >= 0:
        ci_high, open_high = hi, True
    else:
        ci_high = optimize.brentq(f, lam_hat, hi, xtol=1e-12) if f(lam_hat) > 0 else lam_hat
    l0, l1 = float(ll(0.0)), float(ll(1.0))
    lr = lambda l_: (max(2.0 * (lmax - l_), 0.0), float(stats.chi2.sf(max(2.0 * (lmax - l_), 0.0), 1)))
    return BoxCoxResult(True, "", alpha, n, p, lam_hat, float(ci_low), float(ci_high), open_low, open_high, lmax, l0, l1,
                        lr(l1), lr(l0), (lo, hi), pd.DataFrame({"lambda": grid, "loglik": vals}), ll)
