"""Validation metrics on the independent validation set (truth known).

RMSE, MAE, R^2 (may be negative; never clipped) and NRMSE = RMSE / SD(truth) per response (comparable across
responses of different scales); aggregates: mean R^2, minimum R^2, mean NRMSE.  Each response is evaluated on its own
-- responses are never pooled.  R^2 is NaN (and the aggregates NaN) when the truth of a response is constant."""
from __future__ import annotations

import numpy as np


def response_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    sst = float(np.sum((y - y.mean()) ** 2))
    rmse = float(np.sqrt(np.mean(e ** 2)))
    sd = float(np.std(y))
    return {"rmse": rmse, "mae": float(np.mean(np.abs(e))),
            "r2": float(1 - np.sum(e ** 2) / sst) if sst > 0 else float("nan"),
            "nrmse": rmse / sd if sd > 0 else float("nan")}


def evaluate(truth: dict, pred: dict) -> dict:
    """Flat dict: rmse_<r>, mae_<r>, r2_<r>, nrmse_<r> and mean_r2, min_r2, mean_nrmse."""
    out, r2s, nr = {}, [], []
    for r in truth:
        m = response_metrics(truth[r], pred[r])
        for k, v in m.items():
            out[f"{k}_{r}"] = v
        r2s.append(m["r2"])
        nr.append(m["nrmse"])
    out["mean_r2"] = float(np.mean(r2s)) if np.all(np.isfinite(r2s)) else float("nan")
    out["min_r2"] = float(np.min(r2s)) if np.all(np.isfinite(r2s)) else float("nan")
    out["mean_nrmse"] = float(np.mean(nr)) if np.all(np.isfinite(nr)) else float("nan")
    return out
