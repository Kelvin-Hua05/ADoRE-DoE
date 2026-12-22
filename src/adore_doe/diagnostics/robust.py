"""HC3 heteroscedasticity-robust standard errors (v0.4) -- REPORTING ONLY.

        Cov_HC3(beta_hat) = (X'X)^-1  X' diag( e_i^2 / (1 - h_ii)^2 )  X  (X'X)^-1
The OLS coefficients, fitted values, predictions and every downstream result are NOT changed; only the standard errors,
confidence intervals and p-values in this table differ from the classical ones.  Inference uses the t distribution with
the residual degrees of freedom n - p (a common small-sample choice; HC3 itself is an approximation and can still be
liberal in very small samples).  If a leverage is (numerically) 1 the HC3 weights are undefined: the table is then filled with
NaN, an InferenceWarning is issued and `attrs['reason']` says why -- nothing is silently replaced.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ..exceptions import InferenceWarning


def hc3_covariance(res):
    """(cov or None, reason)."""
    if res.df_resid < 1:
        return None, "no residual degrees of freedom"
    h = res.leverage
    if np.any(h >= 1 - 1e-10):
        return None, f"{int(np.sum(h >= 1 - 1e-10))} observation(s) have leverage 1: the HC3 weights e^2/(1-h)^2 are undefined"
    w = res.resid ** 2 / (1.0 - h) ** 2
    meat = (res.X * w[:, None]).T @ res.X
    return res.XtXinv @ meat @ res.XtXinv, ""


def robust_coef_table(res, kind: str = "HC3") -> pd.DataFrame:
    if kind != "HC3":
        raise ValueError("only kind='HC3' is implemented.")
    cov, reason = hc3_covariance(res)
    p = res.p
    cols = ["Term", "Coefficient", "StdErr_OLS", "StdErr_HC3", "SE_ratio", "CI_low", "CI_high", "t", "p", "p_OLS"]
    if cov is None:
        warnings.warn(f"HC3 robust standard errors are not defined: {reason}.", InferenceWarning, stacklevel=3)
        nan = np.full(p, np.nan)
        df = pd.DataFrame({"Term": res.term_names, "Coefficient": res.beta, "StdErr_OLS": res.se, "StdErr_HC3": nan,
                           "SE_ratio": nan, "CI_low": nan, "CI_high": nan, "t": nan, "p": nan, "p_OLS": res.pvalue})[cols]
        df.attrs.update({"kind": "HC3", "reason": reason, "df": res.df_resid})
        return df
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = res.beta / se
        ratio = se / res.se
    tc = stats.t.ppf(1 - res.alpha / 2, res.df_resid)
    pv = 2 * stats.t.sf(np.abs(t), res.df_resid)
    df = pd.DataFrame({"Term": res.term_names, "Coefficient": res.beta, "StdErr_OLS": res.se, "StdErr_HC3": se,
                       "SE_ratio": ratio, "CI_low": res.beta - tc * se, "CI_high": res.beta + tc * se, "t": t, "p": pv,
                       "p_OLS": res.pvalue})[cols]
    df.attrs.update({"kind": "HC3", "reason": "", "df": res.df_resid,
                     "note": "coefficients are the OLS coefficients; only SE / CI / p are heteroscedasticity-robust"})
    return df
