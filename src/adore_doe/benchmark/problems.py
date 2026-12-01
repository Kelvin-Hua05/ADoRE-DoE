"""Synthetic benchmark problems with KNOWN truth (every result obtained with them is a *Synthetic Benchmark*).

A Problem bundles numeric factors, several responses with different scales / non-linearity, an analytic truth
function of the CODED factors, and a relative simulation noise (noise sd = noise_rel x the spread of the true
response over the design region).  `simulate` returns truth + seeded noise; `truth` is noise free and is only used
to build the independent validation set.  Nothing here is real IC data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import qmc

from ..core.factor import Factor
from ..exceptions import DesignError


@dataclass
class Problem:
    name: str
    factors: list
    responses: list
    fn: object                      # callable(Z coded (n x k)) -> {response: values}
    noise_rel: float = 0.02
    description: str = ""
    synthetic: bool = True
    _sd: dict = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if not self.responses or len(set(self.responses)) != len(self.responses):
            raise DesignError("responses must be a non-empty list of distinct names.")
        if self.noise_rel < 0:
            raise DesignError("noise_rel must be >= 0.")

    @property
    def k(self) -> int:
        return len(self.factors)

    def truth(self, Z) -> dict:
        Z = np.atleast_2d(np.asarray(Z, float))
        out = self.fn(Z)
        if set(out) != set(self.responses):
            raise DesignError(f"truth function must return exactly {self.responses}.")
        res = {}
        for r in self.responses:
            v = np.asarray(out[r], float).ravel()
            if v.shape != (len(Z),) or not np.all(np.isfinite(v)):
                raise DesignError(f"truth for {r!r} must be finite with one value per point.")
            res[r] = v
        return res

    def spread(self) -> dict:
        """SD of each true response over the design region (deterministic reference sample)."""
        if self._sd is None:
            Z = 2 * qmc.Sobol(self.k, seed=0).random(2048) - 1
            t = self.truth(Z)
            self._sd = {r: float(np.std(v)) for r, v in t.items()}
        return self._sd

    def simulate(self, Z, rng) -> dict:
        t = self.truth(Z)
        sd = self.spread()
        return {r: t[r] + self.noise_rel * sd[r] * rng.standard_normal(len(t[r])) for r in self.responses}


def _factors(names=("A", "B", "C")):
    return [Factor(n, 0.0, 10.0) for n in names]


def quadratic_exact(noise_rel: float = 0.02) -> Problem:
    """Control: every response is exactly a quadratic polynomial (the RSM is sufficient)."""
    def fn(Z):
        a, b, c = Z[:, 0], Z[:, 1], Z[:, 2]
        return {"R1": 1 + 2 * a - b + 0.5 * c ** 2 + 0.8 * a * b,
                "R2": 100 * (5 - a + 1.5 * b * c + a ** 2),
                "R3": 1e-3 * (0.3 * a + 0.2 * b ** 2 - 0.5 * c + 0.4 * a * c)}
    return Problem("quadratic_exact", _factors(), ["R1", "R2", "R3"], fn, noise_rel,
                   "three exactly-quadratic responses on different scales (control: nothing for ML to learn)")


def structural_residual(noise_rel: float = 0.02) -> Problem:
    """Quadratic + structure a quadratic RSM cannot represent, with different strengths per response."""
    def fn(Z):
        a, b, c = Z[:, 0], Z[:, 1], Z[:, 2]
        q = 1 + 2 * a - b + 0.5 * c ** 2 + 0.8 * a * b
        return {"R1": q + 1.0 * np.sin(2.5 * a) * np.cos(2 * b),                       # smooth, strong
                "R2": 100 * (q + 1.5 * np.exp(-6 * ((a - 0.4) ** 2 + (b + 0.3) ** 2))),  # localized bump
                "R3": 1e-3 * (q + 0.5 * np.sin(4 * c))}                                  # mild
    return Problem("structural_residual", _factors(), ["R1", "R2", "R3"], fn, noise_rel,
                   "quadratic + sin*cos / localized bump / mild sine: three levels of non-quadratic structure")


def ic_like(noise_rel: float = 0.02) -> Problem:
    """Toy 'parasitic extraction' shapes in natural units (ratios -> not polynomial): C ~ W*T/S, R ~ 1/(W*T), D ~ R*C."""
    factors = [Factor("Width", 20, 40, unit="nm"), Factor("Spacing", 10, 25, unit="nm"), Factor("Thickness", 30, 70, unit="nm")]

    def fn(Z):
        W = factors[0].from_coded(Z[:, 0]) / 30.0
        S = factors[1].from_coded(Z[:, 1]) / 17.5
        T = factors[2].from_coded(Z[:, 2]) / 50.0
        C = 1e-15 * (W * T / S + 0.3 * W)
        R = 50.0 / (W * T) + 5.0
        return {"Capacitance": C, "Resistance": R, "Delay": R * C * 1e15}
    return Problem("ic_like", factors, ["Capacitance", "Resistance", "Delay"], fn, noise_rel,
                   "toy IC-like shapes (ratios / products), Synthetic -- not real extraction data")


PROBLEMS = {"quadratic_exact": quadratic_exact, "structural_residual": structural_residual, "ic_like": ic_like}


def get_problem(name: str, **kw) -> Problem:
    if name not in PROBLEMS:
        raise DesignError(f"unknown problem {name!r}; available: {sorted(PROBLEMS)}.")
    return PROBLEMS[name](**kw)
