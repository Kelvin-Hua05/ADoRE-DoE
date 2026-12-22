"""Breusch-Pagan test for heteroscedasticity, Koenker (studentised) version -- own implementation (v0.4).

Let u_i = e_i^2 (squared OLS residuals).  Regress u on W (with intercept):  u = W g + v.
        LM = n * R^2_aux  ~  chi2(df),   df = rank(W) - 1                         (Koenker 1981; robust to non-normal errors)
H0: the error variance does not depend on W.  Two choices of W:
  regressors='fitted'  W = [1, fitted value]   df = 1   "does the variance move with the predicted value?" (default)
  regressors='model'   W = the model matrix of the fitted RSM (all terms)   df = p - 1   (the default of statsmodels'
                       het_breuschpagan with the model's regressors; compared with it in the tests)
Limits: with few residual degrees of freedom the test has low power (flagged `low_power`); 'model' uses p - 1 degrees of
freedom of the auxiliary regression and is nearly uninformative when p is a large share of n.  A non-significant result is
not evidence of constant variance.  No White test (not implemented).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class HeteroResult:
    applicable: bool
    reason: str
    kind: str
    statistic: float = float("nan")
    df: int = 0
    p_value: float = float("nan")
    r2_aux: float = float("nan")
    n: int = 0
    low_power: bool = False

    def significant(self, alpha: float = 0.05) -> bool:
        return bool(self.applicable and np.isfinite(self.p_value) and self.p_value < alpha)


def koenker_lm(u, W):
    """(LM, df, R2_aux) of the auxiliary regression of u on the columns of W (W must contain the intercept)."""
    u, W = np.asarray(u, float), np.asarray(W, float)
    n = len(u)
    beta, *_ = np.linalg.lstsq(W, u, rcond=None)
    ssr = float(np.sum((u - W @ beta) ** 2))
    sst = float(np.sum((u - u.mean()) ** 2))
    r2 = 1.0 - ssr / sst if sst > 0 else 0.0
    return n * r2, int(np.linalg.matrix_rank(W) - 1), r2


def breusch_pagan(res, regressors: str = "fitted") -> HeteroResult:
    if regressors not in ("fitted", "model"):
        raise ValueError("regressors must be 'fitted' or 'model'.")
    n = res.n
    if res.df_resid < 1:
        return HeteroResult(False, "no residual degrees of freedom", regressors, n=n)
    W = np.column_stack([np.ones(n), res.fitted]) if regressors == "fitted" else res.X
    if np.linalg.matrix_rank(W) < 2:
        return HeteroResult(False, "the regressors of the auxiliary regression have no variation "
                            "(e.g. an intercept-only model): nothing to test", regressors, n=n)
    lm, df, r2 = koenker_lm(res.resid ** 2, W)
    p = float(stats.chi2.sf(lm, df))
    return HeteroResult(True, "", regressors, float(lm), df, p, float(r2), n, low_power=bool(n < 20 or df > n / 3))
