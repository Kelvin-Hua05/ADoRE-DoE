"""Tornado analysis: one-at-a-time perturbation of each input around a setting (local sensitivity).

For input j the value is moved to  x_j - delta_j  and  x_j + delta_j  (clipped to the factor range) while all other inputs
stay at the setting; swing_j = y(high) - y(low).  `delta`:
    'sigma'  delta_j = sigma_j of the InputDistribution (the same variation the Monte-Carlo uses);
    'range'  move to the factor's low and high bounds (full-range swing);
    a float f in (0, 1]   delta_j = f x (high - low) of the factor.
It answers "which input moves the response most near THIS setting"; it ignores interactions between inputs and is
exact only to first/second order -- use the Sobol indices for a variance decomposition.  The model mean (including a
hybrid's ML correction) is used; no model uncertainty.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..exceptions import DesignError


def tornado(surrogate, setting: dict, delta="sigma", dist=None, responses=None) -> pd.DataFrame:
    z0 = surrogate.to_coded(setting)
    resp = list(responses or surrogate.responses)
    bad = set(resp) - set(surrogate.responses)
    if bad:
        raise DesignError(f"unknown response(s) {sorted(bad)}.")
    if delta == "sigma" and dist is None:
        raise DesignError("delta='sigma' needs the InputDistribution (sigma per input).")
    if not (delta in ("sigma", "range") or (isinstance(delta, (int, float)) and not isinstance(delta, bool) and 0 < delta <= 1)):
        raise DesignError("delta must be 'sigma', 'range' or a fraction in (0, 1].")
    base = surrogate.predict(z0[None, :])
    rows = []
    for j, f in enumerate(surrogate.factors):
        mu = float(setting[f.name])
        if delta == "sigma":
            d = dist.sigma[f.name]
            lo, hi = mu - d, mu + d
        elif delta == "range":
            lo, hi = f.low, f.high
        else:
            d = delta * (f.high - f.low)
            lo, hi = mu - d, mu + d
        lo, hi = max(lo, f.low), min(hi, f.high)
        zl, zh = z0.copy(), z0.copy()
        zl[j], zh[j] = f.to_coded(lo), f.to_coded(hi)
        yl, yh = surrogate.predict(zl[None, :]), surrogate.predict(zh[None, :])
        for r in resp:
            rows.append({"response": r, "input": f.name, "x_low": lo, "x_high": hi, "y_low": float(yl[r][0]),
                         "y_high": float(yh[r][0]), "base": float(base[r][0]), "swing": float(yh[r][0] - yl[r][0])})
    df = pd.DataFrame(rows)
    df["abs_swing"] = df["swing"].abs()
    tot = df.groupby("response")["abs_swing"].transform("sum")
    df["share"] = np.where(tot > 0, df["abs_swing"] / tot.where(tot > 0, 1.0), np.nan)
    return df.sort_values(["response", "abs_swing"], ascending=[True, False], kind="stable").reset_index(drop=True)
