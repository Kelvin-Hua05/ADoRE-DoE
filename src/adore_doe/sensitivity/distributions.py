"""Input distribution for Monte-Carlo analysis.

Every input j is Normal(mu_j, sigma_j) where mu_j is the value in the analysed SETTING and sigma_j (actual units) is given
by the user; inputs without a sigma are held constant.  By default the distribution is TRUNCATED to the factor range
[low, high] (the user's rule "sample within the factor range"): the effective standard deviation is then somewhat
smaller than sigma, strongly so when mu is close to a boundary.  `truncate=False` gives the plain normal.

Samples are produced from uniform numbers u through the inverse CDF, so the SAME u can be reused for different settings
(common random numbers): differences between settings are then due to the settings, not to sampling noise.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import stats
from scipy.stats import qmc

from ..exceptions import DesignError


class InputDistribution:
    def __init__(self, factors, sigma: dict, truncate: bool = True):
        self.factors = list(factors)
        names = [f.name for f in self.factors]
        bad = set(sigma) - set(names)
        if bad:
            raise DesignError(f"sigma given for unknown input(s) {sorted(bad)}; factors are {names}.")
        for n, v in sigma.items():
            if not (np.isfinite(v) and v >= 0):
                raise DesignError(f"sigma of {n!r} must be a finite number >= 0.")
        self.sigma = {n: float(sigma.get(n, 0.0)) for n in names}
        self.truncate = bool(truncate)
        self.names = names

    @property
    def k(self) -> int:
        return len(self.factors)

    def uniforms(self, n: int, rng, sampling: str = "random") -> np.ndarray:
        if sampling == "random":
            return rng.random((n, self.k))
        if sampling == "sobol":
            with warnings.catch_warnings():            # n = 10,000 is not a power of 2: balance is not guaranteed (harmless)
                warnings.filterwarnings("ignore", message=".*balance properties.*")
                return qmc.Sobol(self.k, scramble=True, seed=rng).random(n)
        raise DesignError("sampling must be 'random' or 'sobol'.")

    def transform(self, u: np.ndarray, setting: dict) -> np.ndarray:
        """Uniform numbers (n x k) -> CODED input samples around `setting` (actual units)."""
        miss = set(self.names) - set(setting)
        if miss:
            raise DesignError(f"setting is missing factor(s): {sorted(miss)}.")
        u = np.clip(np.asarray(u, float), 1e-12, 1 - 1e-12)
        out = np.empty_like(u)
        for j, f in enumerate(self.factors):
            mu, s = float(setting[f.name]), self.sigma[f.name]
            if not f.low - 1e-9 <= mu <= f.high + 1e-9:
                raise DesignError(f"setting {f.name} = {mu} lies outside the factor range [{f.low}, {f.high}].")
            if s == 0.0:
                x = np.full(len(u), mu)
            elif self.truncate:
                a, b = (f.low - mu) / s, (f.high - mu) / s
                x = stats.truncnorm.ppf(u[:, j], a, b, loc=mu, scale=s)
            else:
                x = stats.norm.ppf(u[:, j], loc=mu, scale=s)
            out[:, j] = f.to_coded(np.clip(x, f.low, f.high) if self.truncate else x)
        return out

    def sample(self, setting: dict, n: int, rng, sampling: str = "random") -> np.ndarray:
        return self.transform(self.uniforms(n, rng, sampling), setting)
