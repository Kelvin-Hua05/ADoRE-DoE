"""Monte-Carlo propagation of INPUT variation and MODEL uncertainty through the validated RSM surrogate.

For each of N simulations (default 10,000) and each response:
  inputs      x_i ~ truncated Normal(setting, sigma)                                          (include_input)
  coefficients beta_i ~ N(beta_hat, sigma_hat^2 (X'X)^-1)  -- the regression covariance matrix   (include_coef)
              coef_dist='t' draws from the multivariate t with the residual df (sigma^2 itself uncertain)
  residual    y_i = f(x_i; beta_i) + eps_i,  eps_i ~ N(0, sigma_hat^2)   (optional, include_residual): the scatter of a
              NEW observation around the model, as opposed to the uncertainty of the model's mean prediction
Every simulation draws its own x_i and beta_i independently, so the output spread is the combination of both sources
(`uncertainty_decomposition` separates them).  A hybrid model contributes its ML correction as a fixed offset:
the ML part has NO calibrated uncertainty.
Output per response: Mean, STD, CV (= STD/|Mean|), P5, P50, P95 and the probability of meeting a specification; the joint
probability that ALL specified responses meet their specifications in the same simulation is reported as well.
Random numbers come from independent seeded streams (inputs / coefficients per response / residuals), so switching one
source on or off never changes the draws of the others.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import linalg

from ..core.seed import SeedManager
from ..exceptions import DesignError
from ..optimize.goals import Bounds, Maximize, Minimize, Target
from ..optimize.surrogate import ValidatedSurrogate
from ..rsm import terms as T
from .distributions import InputDistribution


def window(spec):
    """Acceptable window (lo, hi) of a specification: Bounds / Target(value +- tol) / Maximize(low) / Minimize(high) / (lo, hi)."""
    if isinstance(spec, tuple) and len(spec) == 2:
        lo, hi = spec
    elif isinstance(spec, Bounds):
        lo, hi = spec.low, spec.high
    elif isinstance(spec, Target):
        lo, hi = spec.value - spec.tol, spec.value + spec.tol
    elif isinstance(spec, Maximize):
        if spec.low is None:
            raise DesignError("a Maximize specification needs an explicit `low` (the acceptable minimum).")
        lo, hi = spec.low, None
    elif isinstance(spec, Minimize):
        if spec.high is None:
            raise DesignError("a Minimize specification needs an explicit `high` (the acceptable maximum).")
        lo, hi = None, spec.high
    else:
        raise DesignError(f"unsupported specification {spec!r}.")
    lo = -np.inf if lo is None else float(lo)
    hi = np.inf if hi is None else float(hi)
    if not lo < hi:
        raise DesignError("a specification window needs low < high.")
    return lo, hi


def specs_from_problem(problem) -> dict:
    """Acceptable windows of an OptimizationProblem's response goals (for 'probability of meeting the goals')."""
    out = {}
    for r, des in problem.resp_goals.items():
        lo = des.lo if np.isfinite(des.lo) else -np.inf
        hi = des.hi if np.isfinite(des.hi) else np.inf
        out[r] = (lo, hi)
    return out


def sample_coefficients(surrogate: ValidatedSurrogate, response: str, n: int, seed, coef_dist: str = "normal") -> np.ndarray:
    """n draws of the coefficient vector of `response` (n x p)."""
    if coef_dist not in ("normal", "t"):
        raise DesignError("coef_dist must be 'normal' or 't'.")
    b = surrogate.base[response]
    C = surrogate.coef_covariance(response)
    scale = float(np.mean(np.diag(C))) or 1.0
    L = linalg.cholesky(C + 1e-12 * scale * np.eye(len(C)), lower=True)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, b.p))
    if coef_dist == "t":
        z = z * np.sqrt(b.df_resid / rng.chisquare(b.df_resid, n))[:, None]
    return b.beta + z @ L.T


@dataclass
class MCResult:
    setting: dict
    n: int
    responses: list
    samples: dict
    inputs_coded: np.ndarray
    flags: dict
    specs: dict | None
    seed: int
    info: dict = field(default_factory=dict)

    def summary(self) -> pd.DataFrame:
        rows = []
        for r in self.responses:
            y = self.samples[r]
            m, s = float(y.mean()), float(y.std(ddof=1))
            p5, p50, p95 = np.percentile(y, [5, 50, 95])
            row = {"response": r, "Mean": m, "STD": s, "CV": s / abs(m) if m != 0 else np.nan, "P5": p5, "P50": p50, "P95": p95}
            if self.specs and r in self.specs:
                lo, hi = self.specs[r]
                row["P(meet)"] = float(np.mean((y >= lo) & (y <= hi)))
            rows.append(row)
        return pd.DataFrame(rows).set_index("response")

    def meets(self) -> np.ndarray | None:
        """Boolean array (n,): the simulation satisfies EVERY specified response at once."""
        if not self.specs:
            return None
        ok = np.ones(self.n, bool)
        for r, (lo, hi) in self.specs.items():
            ok &= (self.samples[r] >= lo) & (self.samples[r] <= hi)
        return ok

    @property
    def joint_probability(self) -> float:
        m = self.meets()
        return float("nan") if m is None else float(m.mean())


def monte_carlo(surrogate: ValidatedSurrogate, setting: dict, dist: InputDistribution | None = None, *, n: int = 10_000,
                include_input: bool = True, include_coef: bool = True, include_residual: bool = False,
                coef_dist: str = "normal", specs: dict | None = None, seed=None, sampling: str = "random",
                u: np.ndarray | None = None) -> MCResult:
    if not isinstance(surrogate, ValidatedSurrogate):
        raise DesignError("monte_carlo needs a ValidatedSurrogate (raw data is not accepted).")
    if n < 2:
        raise DesignError("n must be >= 2.")
    if include_input and dist is None:
        raise DesignError("input variation needs an InputDistribution (or set include_input=False).")
    if specs:
        bad = set(specs) - set(surrogate.responses)
        if bad:
            raise DesignError(f"specification for unknown response(s) {sorted(bad)}.")
    win = {r: window(s) for r, s in (specs or {}).items()}
    sm = SeedManager(seed)
    z0 = surrogate.to_coded(setting)
    if include_input:
        uu = u if u is not None else dist.uniforms(n, sm.rng("inputs"), sampling)
        Z = dist.transform(uu, setting)
    else:
        Z = np.tile(z0, (n, 1))
    out = {}
    for r in surrogate.responses:
        b = surrogate.base[r]
        F = T.expand(Z, b.terms)
        if include_coef:
            B = sample_coefficients(surrogate, r, n, sm.child_seed(f"coef-{r}"), coef_dist)
            y = np.einsum("ij,ij->i", F, B)
        else:
            y = F @ b.beta
        y = y + surrogate.correction(r, Z)
        if include_residual:
            if b.df_resid < 1:
                raise DesignError(f"model {r!r} has no residual degrees of freedom: residual scatter undefined.")
            y = y + b.sigma * sm.rng(f"resid-{r}").standard_normal(n)
        out[r] = y
    flags = {"input": include_input, "coefficients": include_coef, "residual": include_residual, "coef_dist": coef_dist,
             "truncate": dist.truncate if dist is not None else None}
    return MCResult(dict(setting), n, list(surrogate.responses), out, Z, flags, win or None, sm.root,
                    {"sigma": dict(dist.sigma) if dist is not None else {}, "uncalibrated_ml": list(surrogate.uncalibrated_ml)})


def uncertainty_decomposition(surrogate, setting, dist, *, n: int = 10_000, coef_dist: str = "normal", seed=None) -> pd.DataFrame:
    """Output variance caused by input variation alone, by model (coefficient) uncertainty alone, and by both
    (common random numbers).  Shares are relative to the variance with both sources; they need not add up to 1."""
    common = dict(n=n, coef_dist=coef_dist, seed=seed)
    inp = monte_carlo(surrogate, setting, dist, include_input=True, include_coef=False, **common)
    mod = monte_carlo(surrogate, setting, dist, include_input=False, include_coef=True, **common)
    both = monte_carlo(surrogate, setting, dist, include_input=True, include_coef=True, **common)
    rows = []
    for r in surrogate.responses:
        vi, vm, vb = (float(x.samples[r].var(ddof=1)) for x in (inp, mod, both))
        rows.append({"response": r, "Var_input": vi, "Var_model": vm, "Var_both": vb,
                     "share_input": vi / vb if vb > 0 else np.nan, "share_model": vm / vb if vb > 0 else np.nan})
    return pd.DataFrame(rows).set_index("response")
