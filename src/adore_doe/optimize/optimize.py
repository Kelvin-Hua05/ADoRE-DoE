"""optimize(): solve a problem and report the result with everything needed to judge it.

Returned `OptimizationResult` carries (D = 0 whenever the point is infeasible; `info['D_objectives']` is the value of the objectives alone): the setting (coded and actual units), predicted responses, each desirability,
the composite D, the violated windows (if any: then `feasible=False` and the point is the CLOSEST one found),
the extrapolation check (leverage vs the training maximum / outside the coded box), warnings, and solver info.

Free inputs to which the objective is flat (they do not matter for any goal) are moved to the centre of their allowed
range as long as the objective does not get worse (`recenter_flat_inputs=True`), so they do not end up at arbitrary values.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..exceptions import DesignError
from .problem import OptimizationProblem
from .solvers import solve_ga, solve_slsqp

METHODS = ("slsqp", "ga")


@dataclass
class OptimizationResult:
    method: str
    feasible: bool
    D: float
    coded: dict
    actual: dict
    predicted: dict
    desirabilities: dict
    violations: dict
    extrapolation: dict
    warnings: list
    info: dict
    problem: OptimizationProblem = field(repr=False, default=None)

    @property
    def setting(self) -> dict:
        """The optimal setting in actual units (input of the Monte-Carlo / robustness tools)."""
        return dict(self.actual)

    def table(self) -> pd.DataFrame:
        rows = []
        p = self.problem
        for f in p.surrogate.factors:
            j = p.surrogate.factor_names.index(f.name)
            goal = p.input_goals.get(f.name)
            rows.append({"kind": "input", "name": f.name, "role/goal": p.input_roles[f.name] + (f" ({goal.kind})" if goal else ""),
                         "value": self.actual[f.name], "desirability": self.desirabilities.get(f.name, np.nan)})
        for r in p.surrogate.responses:
            g = p.resp_goals.get(r)
            rows.append({"kind": "response", "name": r, "role/goal": g.kind if g else "ignored", "value": self.predicted[r],
                         "desirability": self.desirabilities.get(r, np.nan)})
        return pd.DataFrame(rows)


def _recenter(problem, U, f0):
    lo, hi = problem.bounds
    U = U.copy()
    for i in range(len(U)):
        mid = 0.5 * (lo[i] + hi[i])
        if abs(U[i] - mid) < 1e-12:
            continue
        trial = U.copy()
        trial[i] = mid
        if problem.objective(trial[None, :])[0] <= f0 + 1e-9:
            U = trial
    return U


def optimize(problem: OptimizationProblem, method: str = "slsqp", seed=None, recenter_flat_inputs: bool = True,
             **solver_kwargs) -> OptimizationResult:
    if not isinstance(problem, OptimizationProblem):
        raise DesignError("optimize() needs an OptimizationProblem (built from a ValidatedSurrogate).")
    if method not in METHODS:
        raise DesignError(f"method must be one of {METHODS}.")
    out = (solve_slsqp if method == "slsqp" else solve_ga)(problem, seed=seed, **solver_kwargs)
    U = out.U
    if recenter_flat_inputs and problem.n_free:
        U = _recenter(problem, U, out.f)
    ev = problem.evaluate(U[None, :])
    Z = ev.Z
    sur = problem.surrogate
    ex = sur.extrapolation(Z).iloc[0]
    coded = {n: float(Z[0, j]) for j, n in enumerate(sur.factor_names)}
    actual = {f.name: float(f.from_coded(Z[0, j])) for j, f in enumerate(sur.factors)}
    predicted = {r: float(ev.Y[r][0]) for r in sur.responses}
    des = {k: float(v[0]) for k, v in ev.d.items()}
    viol = {}
    for r, g in problem.resp_goals.items():
        v = float(g.violation(ev.Y[r])[0])
        if v > 1e-9:
            viol[r] = v
    for n, g in problem.input_goals.items():
        j = sur.factor_names.index(n)
        v = float(g.violation(np.asarray(sur.factors[j].from_coded(Z[:, j]), float))[0])
        if v > 1e-9:
            viol[n] = v
    warns = []
    feasible = bool(ev.feasible[0])
    if not feasible:
        warns.append("INFEASIBLE: no point satisfies every window/bound; this is the closest point found "
                     f"(violations: {', '.join(f'{k} by {v:.3g} (scaled)' for k, v in viol.items())}).")
    if bool(ex["extrapolating"]):
        warns.append(f"EXTRAPOLATION: leverage ratio {ex['max_leverage_ratio']:.2f} (> 1 means beyond the training runs) or outside the "
                     f"coded box; predictions here are not backed by the validated data. Confirm with an experiment.")
    if sur.uncalibrated_ml:
        warns.append(f"hybrid correction for {sur.uncalibrated_ml} has no calibrated prediction uncertainty.")
    lo, hi = problem.bounds
    for i, j in enumerate(problem.free_idx):
        if abs(U[i] - lo[i]) < 1e-9 or abs(U[i] - hi[i]) < 1e-9:
            warns.append(f"input {sur.factor_names[j]!r} sits on the edge of its allowed range (the optimum may lie beyond it).")
    d_obj = float(ev.D[0])
    info = {"n_evals": out.n_evals, "f": out.f, "D_objectives": d_obj, "history": [float(v) for v in out.history], **out.info}
    # a violated window / hard bound makes the composite desirability 0 (Derringer-Suich); the objectives-only value is kept in info
    return OptimizationResult(method, feasible, d_obj if feasible else 0.0, coded, actual, predicted, des, viol,
                              {"extrapolating": bool(ex["extrapolating"]), "max_leverage_ratio": float(ex["max_leverage_ratio"]),
                               "outside_box": bool(ex["outside_box"])}, warns, info, problem)
