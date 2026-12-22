"""ValidatedSurrogate: the ONLY thing the optimiser and the sensitivity tools are allowed to evaluate.

The optimiser never sees the raw DOE data -- it sees fitted RSM models that have passed explicit validation checks
(predicted R^2 from PRESS, lack-of-fit when replicates exist, residual degrees of freedom).  A failed check raises
`SurrogateValidationError` (default) or warns (`on_fail='warn'`); nothing is silently accepted.

Extrapolation: for a point x the leverage h(x) = f(x)' (X'X)^-1 f(x) is compared with the largest leverage of the
training runs (the classical hat-matrix rule); h(x) > h_max (or a coded value outside [-1, 1]) means the model is
extrapolating there.

Hybrid (RSM + ML residual) models may be supplied: predictions use the hybrid, but the coefficient covariance and the
leverage are those of its RSM part and the ML correction carries NO calibrated uncertainty (flagged in `uncalibrated_ml`).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import qmc

from ..exceptions import DesignError, InferenceWarning
from ..rsm import terms as T
from ..rsm.model import RSMResult


class SurrogateValidationError(DesignError):
    """The model did not pass the validation criteria required before it may be optimised."""


@dataclass
class ValidationCriteria:
    min_r2_pred: float = 0.80            # predicted R^2 (PRESS) must reach this
    max_lof_alpha: float | None = 0.05   # significant lack of fit (p < alpha) fails; None = ignore LOF
    min_df_resid: int = 1                # residual degrees of freedom needed for any uncertainty statement


@dataclass
class ValidationReport:
    response: str
    passed: bool
    checks: list = field(default_factory=list)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.checks)


def _check_model(name, base: RSMResult, crit: ValidationCriteria) -> ValidationReport:
    checks = []
    def add(check, value, threshold, passed, note=""):
        checks.append({"response": name, "check": check, "value": value, "threshold": threshold,
                       "passed": bool(passed), "note": note})
    add("residual df", base.df_resid, crit.min_df_resid, base.df_resid >= crit.min_df_resid,
        "" if base.df_resid >= crit.min_df_resid else "no residual df: no uncertainty statement possible")
    r2p = base.r2_pred
    add("predicted R2", r2p, crit.min_r2_pred, np.isfinite(r2p) and r2p >= crit.min_r2_pred,
        "" if np.isfinite(r2p) else "undefined (leverage 1 or no residual df)")
    if crit.max_lof_alpha is not None:
        a = base.anova().set_index("Source").loc["Lack of Fit"]
        if np.isfinite(a["p"]):
            add("lack of fit p", float(a["p"]), crit.max_lof_alpha, a["p"] >= crit.max_lof_alpha, "significant lack of fit" if a["p"] < crit.max_lof_alpha else "")
        else:
            add("lack of fit p", float("nan"), crit.max_lof_alpha, True, "not available (no pure error) - accepted, but not verified")
    return ValidationReport(name, all(c["passed"] for c in checks), checks)


class ValidatedSurrogate:
    def __init__(self, models: dict, criteria: ValidationCriteria | None = None, on_fail: str = "raise"):
        if on_fail not in ("raise", "warn"):
            raise DesignError("on_fail must be 'raise' or 'warn'.")
        if not models:
            raise DesignError("give at least one model.")
        self.models = dict(models)
        self.responses = list(models)
        self.base = {}
        self.uncalibrated_ml = []
        for r, m in models.items():
            if isinstance(m, RSMResult):
                self.base[r] = m
            elif hasattr(m, "base") and isinstance(m.base, RSMResult):          # HybridModel
                self.base[r] = m.base
                if getattr(m, "corrected", False):
                    self.uncalibrated_ml.append(r)
            else:
                raise DesignError(f"model for {r!r} must be an RSMResult or a HybridModel, got {type(m).__name__} "
                                  f"(raw data / datasets are not accepted).")
        first = self.base[self.responses[0]]
        self.factor_names = list(first.factor_names)
        if any(b.factor_names != self.factor_names for b in self.base.values()):
            raise DesignError("all models must use the same factors in the same order.")
        if first.factors is None:
            raise DesignError("the models need their Factor definitions (fit them with rsm.fit(dataset, ...)).")
        self.factors = list(first.factors)
        self.k = len(self.factors)
        self.criteria = criteria or ValidationCriteria()
        self.report = {r: _check_model(r, self.base[r], self.criteria) for r in self.responses}
        self.passed = all(rep.passed for rep in self.report.values())
        if not self.passed:
            bad = [f"{c['response']}: {c['check']} = {c['value']:.4g} (need {c['threshold']:g}) {c['note']}"
                   for rep in self.report.values() for c in rep.checks if not c["passed"]]
            msg = "surrogate failed validation: " + "; ".join(bad)
            if on_fail == "raise":
                raise SurrogateValidationError(msg)
            warnings.warn(msg, InferenceWarning, stacklevel=2)
        self._range = None

    @property
    def response_scale(self) -> dict:
        """Scale of every predicted response ('original' = the scale of the data the models were fitted to)."""
        return {r: getattr(self.base[r], "response_scale", "original") for r in self.responses}

    # ----------------------------------------------------------------------- construction helpers
    @classmethod
    def from_dataset(cls, dataset, responses, model: str = "quadratic", selection: dict | None = None,
                     criteria: ValidationCriteria | None = None, on_fail: str = "raise"):
        """Fit one RSM per response with rsm.fit and validate it (the optimiser still only sees the models)."""
        from ..rsm import fit
        return cls({r: fit(dataset, r, model=model, selection=selection) for r in responses}, criteria, on_fail)

    # ----------------------------------------------------------------------- coordinates
    def to_coded(self, setting: dict) -> np.ndarray:
        miss = set(self.factor_names) - set(setting)
        if miss:
            raise DesignError(f"setting is missing factor(s): {sorted(miss)}.")
        return np.array([float(f.to_coded(setting[f.name])) for f in self.factors])

    def to_actual(self, Z) -> pd.DataFrame:
        Z = np.atleast_2d(np.asarray(Z, float))
        return pd.DataFrame({f.name: f.from_coded(Z[:, j]) for j, f in enumerate(self.factors)})

    # ----------------------------------------------------------------------- prediction
    def predict_base(self, Z) -> dict:
        Z = np.atleast_2d(np.asarray(Z, float))
        return {r: self.base[r].predict(Z) for r in self.responses}

    def predict(self, Z) -> dict:
        Z = np.atleast_2d(np.asarray(Z, float))
        return {r: np.asarray(self.models[r].predict(Z), float) for r in self.responses}

    def predict_array(self, Z) -> np.ndarray:
        p = self.predict(Z)
        return np.column_stack([p[r] for r in self.responses])

    def correction(self, response: str, Z) -> np.ndarray:
        """ML correction of a hybrid model (0 for a plain RSM)."""
        Z = np.atleast_2d(np.asarray(Z, float))
        return np.asarray(self.models[response].predict(Z), float) - self.base[response].predict(Z)

    def coef_covariance(self, response: str) -> np.ndarray:
        b = self.base[response]
        if b.df_resid < 1:
            raise DesignError(f"model {response!r} has no residual degrees of freedom: coefficient covariance undefined.")
        return b.sigma2 * b.XtXinv

    # ----------------------------------------------------------------------- extrapolation
    def extrapolation(self, Z) -> pd.DataFrame:
        """Per point and response: leverage ratio h(x)/h_max (> 1 = extrapolation) and box violation."""
        Z = np.atleast_2d(np.asarray(Z, float))
        out = {"outside_box": np.any(np.abs(Z) > 1 + 1e-9, axis=1)}
        worst = np.zeros(len(Z))
        for r in self.responses:
            b = self.base[r]
            F = T.expand(Z, b.terms)
            h = np.einsum("ij,ij->i", F @ b.XtXinv, F)
            ratio = h / b.leverage.max()
            out[f"leverage_ratio_{r}"] = ratio
            worst = np.maximum(worst, ratio)
        out["max_leverage_ratio"] = worst
        out["extrapolating"] = out["outside_box"] | (worst > 1 + 1e-9)
        return pd.DataFrame(out)

    # ----------------------------------------------------------------------- predicted range (auto-scaling)
    def predicted_range(self, n: int = 4096) -> dict:
        """(min, max) of every response over the coded box, from a seeded Sobol sample plus the corners."""
        if self._range is None:
            Z = 2 * qmc.Sobol(self.k, seed=0).random(n) - 1
            corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * self.k)).reshape(self.k, -1).T if self.k <= 10 else np.zeros((0, self.k))
            P = self.predict(np.vstack([Z, corners]))
            self._range = {r: (float(P[r].min()), float(P[r].max())) for r in self.responses}
        return self._range
