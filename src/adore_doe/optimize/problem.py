"""OptimizationProblem: a validated surrogate + roles for the inputs + goals for the responses/inputs.

* Inputs not mentioned are FREE: the optimiser chooses them inside the factor range (user decision (a)).
* Fixed inputs are removed from the decision vector; Range restricts the bounds; goals on inputs are desirabilities
  of the input value (e.g. Minimize() on a spacing = as small as the allowed range permits).
* Responses without a goal are ignored.  Bounds are hard constraints; Target(value, tol) is a band, not an equality.
* The problem only ever evaluates the ValidatedSurrogate (never raw experiment data).
Objective minimised by the solvers:   f(u) = -D(u) + PENALTY * violation(u)
(D = composite desirability, violation = scaled distance outside every acceptable window).  When no point satisfies all
windows the minimiser returns the point with the SMALLEST violation and the result says `feasible=False`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..exceptions import DesignError
from .goals import (GOALS, Bounds, Desirability, Fixed, Free, Maximize, Minimize, Range, Target, composite, resolve)
from .surrogate import ValidatedSurrogate

PENALTY = 10.0


@dataclass
class Evaluation:
    Z: np.ndarray
    Y: dict
    d: dict
    D: np.ndarray
    violation: np.ndarray

    @property
    def feasible(self) -> np.ndarray:
        return self.violation <= 1e-9


class OptimizationProblem:
    def __init__(self, surrogate: ValidatedSurrogate, inputs: dict | None = None, goals: dict | None = None):
        if not isinstance(surrogate, ValidatedSurrogate):
            raise DesignError(f"the optimiser needs a ValidatedSurrogate (fitted and validated RSM models); got "
                              f"{type(surrogate).__name__}. Raw experiment data / datasets are not accepted.")
        self.surrogate = surrogate
        inputs, goals = dict(inputs or {}), dict(goals or {})
        bad = set(inputs) - set(surrogate.factor_names)
        if bad:
            raise DesignError(f"unknown input(s) {sorted(bad)}; factors are {surrogate.factor_names}.")
        bad = set(goals) - set(surrogate.responses)
        if bad:
            raise DesignError(f"unknown response(s) {sorted(bad)}; responses are {surrogate.responses}.")
        for r, g in goals.items():
            if not isinstance(g, GOALS):
                raise DesignError(f"goal for response {r!r} must be Maximize / Minimize / Target / Bounds.")
        self.k = surrogate.k
        self.zl, self.zu = -np.ones(self.k), np.ones(self.k)
        self.fixed = {}                                        # index -> coded value
        self.input_roles, input_goals = {}, {}
        for j, f in enumerate(surrogate.factors):
            role = inputs.get(f.name, Free())
            if isinstance(role, Fixed):
                if not f.low <= role.value <= f.high:
                    raise DesignError(f"Fixed value {role.value} of {f.name!r} lies outside its range [{f.low}, {f.high}].")
                self.fixed[j] = float(f.to_coded(role.value))
                self.input_roles[f.name] = f"fixed = {role.value:g}"
            elif isinstance(role, Range):
                if role.low < f.low - 1e-12 or role.high > f.high + 1e-12:
                    raise DesignError(f"Range of {f.name!r} must lie inside the factor range [{f.low}, {f.high}].")
                self.zl[j], self.zu[j] = float(f.to_coded(role.low)), float(f.to_coded(role.high))
                self.input_roles[f.name] = f"range [{role.low:g}, {role.high:g}]"
                if role.goal is not None:
                    input_goals[f.name] = role.goal
            elif isinstance(role, Free):
                self.input_roles[f.name] = "free"
            elif isinstance(role, GOALS):
                self.input_roles[f.name] = "free + goal"
                input_goals[f.name] = role
            else:
                raise DesignError(f"role of input {f.name!r} must be Free / Fixed / Range / a goal.")
        if not goals and not input_goals:
            raise DesignError("give at least one goal (on a response or on an input).")
        rng = surrogate.predicted_range()
        self.resp_goals = {r: resolve(g, *rng[r]) for r, g in goals.items()}
        self.input_goals = {}
        for name, g in input_goals.items():
            j = surrogate.factor_names.index(name)
            f = surrogate.factors[j]
            lo, hi = float(f.from_coded(self.zl[j])), float(f.from_coded(self.zu[j]))
            self.input_goals[name] = resolve(g, lo, hi)
        self.free_idx = [j for j in range(self.k) if j not in self.fixed]
        if not self.free_idx and not (goals or input_goals):
            raise DesignError("every input is fixed.")
        self.goals = goals
        self.raw_input_goals = input_goals

    # ------------------------------------------------------------------ decision vector
    @property
    def n_free(self) -> int:
        return len(self.free_idx)

    @property
    def free_names(self) -> list:
        return [self.surrogate.factor_names[j] for j in self.free_idx]

    @property
    def bounds(self):
        return self.zl[self.free_idx], self.zu[self.free_idx]

    def expand(self, U) -> np.ndarray:
        """Free coded values (n x n_free) -> all coded values (n x k) with the fixed inputs filled in."""
        U = np.atleast_2d(np.asarray(U, float))
        Z = np.empty((len(U), self.k))
        Z[:, self.free_idx] = U
        for j, v in self.fixed.items():
            Z[:, j] = v
        return Z

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, U) -> Evaluation:
        Z = self.expand(U)
        Yp = self.surrogate.predict(Z)
        cols, w, viol, dmap = [], [], np.zeros(len(Z)), {}
        for r, des in self.resp_goals.items():
            y = Yp[r]
            viol += des.violation(y)
            dd = des.d(y)
            dmap[r] = dd
            if des.has_desirability:
                cols.append(dd); w.append(des.weight)
        for name, des in self.input_goals.items():
            j = self.surrogate.factor_names.index(name)
            x = np.asarray(self.surrogate.factors[j].from_coded(Z[:, j]), float)
            viol += des.violation(x)
            dd = des.d(x)
            dmap[name] = dd
            if des.has_desirability:
                cols.append(dd); w.append(des.weight)
        D = composite(None, w, np.column_stack(cols) if cols else np.zeros((len(Z), 0)))
        return Evaluation(Z, Yp, dmap, D, viol)

    def pareto_objectives(self, U):
        """Objective vectors for multi-objective search, all to be MINIMISED, plus the constraint violation.

        Maximize -> -y, Minimize -> y, Target -> |y - value| (response goals first, then input goals).  Hard bounds and
        acceptable windows are NOT objectives; they enter only through the violation (constrained domination).
        Returns (F (n x m), violation (n,), labels [(name, kind)])."""
        Z = self.expand(U)
        Yp = self.surrogate.predict(Z)
        cols, labels, viol = [], [], np.zeros(len(Z))
        def add(name, kind, des, y):
            nonlocal viol
            viol = viol + des.violation(y)
            if kind == "maximize":
                cols.append(-y); labels.append((name, kind))
            elif kind == "minimize":
                cols.append(y); labels.append((name, kind))
            elif kind == "target":
                cols.append(np.abs(y - des.tgt)); labels.append((name, kind))
        for r, des in self.resp_goals.items():
            add(r, des.kind, des, Yp[r])
        for n, des in self.input_goals.items():
            j = self.surrogate.factor_names.index(n)
            add(n, des.kind, des, np.asarray(self.surrogate.factors[j].from_coded(Z[:, j]), float))
        F = np.column_stack(cols) if cols else np.zeros((len(Z), 0))
        return F, viol, labels

    def objective(self, U) -> np.ndarray:
        ev = self.evaluate(U)
        return -ev.D + PENALTY * ev.violation
