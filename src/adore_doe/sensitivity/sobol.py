"""Sobol' global sensitivity indices (variance decomposition), own implementation.

  S1_i  first-order index  = share of Var(Y) explained by X_i alone      (Saltelli et al. 2010 estimator)
  ST_i  total-effect index = share of Var(Y) involving X_i, incl. interactions   (Jansen 1999 estimator)
With independent inputs  sum_i S1_i <= 1  and  ST_i >= S1_i;  ST_i - S1_i measures the interactions of X_i.
Cost: N (d + 2) model evaluations with N = n_base = 2^m (scrambled Sobol' sequence, seeded).  Confidence intervals by the
bootstrap over the N base rows (`n_boot`, default 200; level `conf`).
Where the inputs vary:
  mode='range'         uniform over the whole factor ranges (global sensitivity of the design space);
  mode='distribution'  the Monte-Carlo input distribution around `setting` (what drives the spread near that setting;
                       inputs without sigma are constant and get index 0).
Only the model MEAN is analysed (no coefficient uncertainty); inputs are assumed independent.
Validated on the Ishigami function (known indices) and on additive / product functions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import qmc

from ..core.seed import SeedManager
from ..exceptions import DesignError


def _indices(fA, fB, fAB, idx=None):
    if idx is not None:
        fA, fB, fAB = fA[idx], fB[idx], fAB[idx]
    V = np.var(np.concatenate([fA, fB]), ddof=1)
    if V <= 0:
        return np.full(fAB.shape[1], np.nan), np.full(fAB.shape[1], np.nan)
    S1 = np.mean(fB[:, None] * (fAB - fA[:, None]), axis=0) / V
    ST = 0.5 * np.mean((fA[:, None] - fAB) ** 2, axis=0) / V
    return S1, ST


def sobol_from_function(f, d: int, transform=None, n_base: int = 2 ** 13, names=None, seed=None, n_boot: int = 200,
                        conf: float = 0.95) -> pd.DataFrame:
    """Sobol' indices of f(X) -> (n,), X = transform(U) with U uniform on [0, 1]^d."""
    if n_base < 8 or (n_base & (n_base - 1)):
        raise DesignError("n_base must be a power of two >= 8.")
    transform = transform or (lambda U: U)
    sm = SeedManager(seed)
    S = qmc.Sobol(2 * d, scramble=True, seed=sm.rng("sobol")).random(n_base)
    A, B = S[:, :d], S[:, d:]
    fA, fB = np.asarray(f(transform(A)), float), np.asarray(f(transform(B)), float)
    fAB = np.empty((n_base, d))
    for i in range(d):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fAB[:, i] = np.asarray(f(transform(ABi)), float)
    S1, ST = _indices(fA, fB, fAB)
    out = {"input": list(names) if names is not None else [f"x{i + 1}" for i in range(d)], "S1": S1, "ST": ST}
    if n_boot > 0 and np.all(np.isfinite(S1)):
        rng = sm.rng("boot")
        bs1, bst = [], []
        for _ in range(n_boot):
            idx = rng.integers(0, n_base, n_base)
            a, b = _indices(fA, fB, fAB, idx)
            bs1.append(a); bst.append(b)
        q = [(1 - conf) / 2 * 100, (1 + conf) / 2 * 100]
        out["S1_low"], out["S1_high"] = np.percentile(bs1, q, axis=0)
        out["ST_low"], out["ST_high"] = np.percentile(bst, q, axis=0)
    df = pd.DataFrame(out)
    df.attrs.update({"n_base": n_base, "n_evals": n_base * (d + 2), "seed": sm.root, "variance_is_zero": bool(np.isnan(S1).any())})
    return df


def sobol_surrogate(surrogate, responses=None, *, mode: str = "range", setting: dict | None = None, dist=None,
                    n_base: int = 2 ** 13, seed=None, n_boot: int = 200, conf: float = 0.95) -> pd.DataFrame:
    """Sobol' indices of the surrogate's responses (long table: response x input)."""
    if mode not in ("range", "distribution"):
        raise DesignError("mode must be 'range' or 'distribution'.")
    if mode == "distribution" and (dist is None or setting is None):
        raise DesignError("mode='distribution' needs `setting` and the InputDistribution.")
    resp = list(responses or surrogate.responses)
    bad = set(resp) - set(surrogate.responses)
    if bad:
        raise DesignError(f"unknown response(s) {sorted(bad)}.")
    k = surrogate.k
    tr = (lambda U: 2.0 * U - 1.0) if mode == "range" else (lambda U: dist.transform(U, setting))
    frames = []
    for r in resp:
        df = sobol_from_function(lambda Z, r=r: surrogate.predict(Z)[r], k, tr, n_base, surrogate.factor_names, seed, n_boot, conf)
        df.insert(0, "response", r)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.attrs.update({"mode": mode, "n_base": n_base, "n_evals_per_response": n_base * (k + 2)})
    return out
