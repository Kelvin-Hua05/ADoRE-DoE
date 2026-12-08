"""Goals, input roles and Derringer-Suich desirability functions.

RESPONSE goals (what the user wants a response to do)
    Maximize(low=None, target=None)   d = 0 below `low`, ((y-low)/(target-low))^s between, 1 above `target`
    Minimize(target=None, high=None)  d = 1 below `target`, ((high-y)/(high-target))^s between, 0 above `high`
    Target(value, tol)                d = 1 at `value`, falling to 0 at value -/+ tol (shape s, t); 0 outside the band
    Bounds(low=None, high=None)       HARD constraint (no desirability): satisfied inside [low, high]
  `low` / `target` / `high` left as None are filled in from the range the validated model predicts over the design space
  ("maximum" = best of that range, "minimum" likewise).  A response with no goal is ignored.
INPUT roles / goals (what the optimiser may do with an input; actual units)
    Free()            default: the optimiser chooses freely inside the factor range
    Fixed(value)      not a decision variable any more
    Range(low, high)  decision variable restricted to a sub-range  (optionally with `goal=`)
    Maximize() / Minimize() / Target() / Bounds()   a goal on the input value itself (free inside the factor range)

Composite desirability  D = (prod_i d_i^{w_i})^{1/sum w_i}  over all goals with a desirability; D = 0 as soon as one
d_i = 0.  A target is NOT an equality constraint: the band `tol` makes the problem feasible and meaningful.
`violation(y)` measures (scaled) distance outside the acceptable region and gives the optimiser a gradient where D is 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..exceptions import DesignError


def _pos(name, v):
    if not (np.isfinite(v) and v > 0):
        raise DesignError(f"{name} must be a positive finite number, got {v!r}.")


@dataclass(frozen=True)
class Maximize:
    low: float | None = None
    target: float | None = None
    weight: float = 1.0
    shape: float = 1.0

    def __post_init__(self):
        _pos("weight", self.weight); _pos("shape", self.shape)
        if self.low is not None and self.target is not None and not self.low < self.target:
            raise DesignError("Maximize needs low < target.")


@dataclass(frozen=True)
class Minimize:
    target: float | None = None
    high: float | None = None
    weight: float = 1.0
    shape: float = 1.0

    def __post_init__(self):
        _pos("weight", self.weight); _pos("shape", self.shape)
        if self.high is not None and self.target is not None and not self.target < self.high:
            raise DesignError("Minimize needs target < high.")


@dataclass(frozen=True)
class Target:
    value: float
    tol: float
    weight: float = 1.0
    shape: float = 1.0

    def __post_init__(self):
        _pos("tol", self.tol); _pos("weight", self.weight); _pos("shape", self.shape)
        if not np.isfinite(self.value):
            raise DesignError("Target.value must be finite.")


@dataclass(frozen=True)
class Bounds:
    low: float | None = None
    high: float | None = None

    def __post_init__(self):
        if self.low is None and self.high is None:
            raise DesignError("Bounds needs low and/or high.")
        if self.low is not None and self.high is not None and not self.low < self.high:
            raise DesignError("Bounds needs low < high.")


@dataclass(frozen=True)
class Free:
    pass


@dataclass(frozen=True)
class Fixed:
    value: float

    def __post_init__(self):
        if not np.isfinite(self.value):
            raise DesignError("Fixed.value must be finite.")


@dataclass(frozen=True)
class Range:
    low: float
    high: float
    goal: object = None

    def __post_init__(self):
        if not self.low < self.high:
            raise DesignError("Range needs low < high.")
        if self.goal is not None and not isinstance(self.goal, (Maximize, Minimize, Target, Bounds)):
            raise DesignError("Range.goal must be Maximize / Minimize / Target / Bounds.")


GOALS = (Maximize, Minimize, Target, Bounds)


class Desirability:
    """A resolved goal: numbers filled in, vectorised d(y), violation(y) and acceptable(y)."""

    def __init__(self, kind: str, lo: float, tgt: float, hi: float, weight: float = 1.0, shape: float = 1.0,
                 shape_hi: float | None = None):
        self.kind, self.lo, self.tgt, self.hi = kind, float(lo), float(tgt), float(hi)
        self.weight, self.s, self.t = float(weight), float(shape), float(shape if shape_hi is None else shape_hi)
        self.scale = max(abs(self.hi - self.lo), 1e-12)

    @property
    def has_desirability(self) -> bool:
        return self.kind != "bounds"

    def acceptable(self, y) -> np.ndarray:
        y = np.asarray(y, float)
        return (y >= self.lo - 1e-12) & (y <= self.hi + 1e-12)

    def violation(self, y) -> np.ndarray:
        y = np.asarray(y, float)
        return (np.maximum(self.lo - y, 0.0) + np.maximum(y - self.hi, 0.0)) / self.scale

    def d(self, y) -> np.ndarray:
        y = np.asarray(y, float)
        if self.kind == "bounds":
            return self.acceptable(y).astype(float)
        out = np.zeros_like(y)
        if self.kind == "maximize":
            rise = np.clip((y - self.lo) / max(self.tgt - self.lo, 1e-12), 0.0, 1.0) ** self.s
            out = np.where(y >= self.tgt, 1.0, np.where(y <= self.lo, 0.0, rise))
        elif self.kind == "minimize":
            fall = np.clip((self.hi - y) / max(self.hi - self.tgt, 1e-12), 0.0, 1.0) ** self.s
            out = np.where(y <= self.tgt, 1.0, np.where(y >= self.hi, 0.0, fall))
        else:                                                              # target band
            left = np.clip((y - self.lo) / max(self.tgt - self.lo, 1e-12), 0.0, 1.0) ** self.s
            right = np.clip((self.hi - y) / max(self.hi - self.tgt, 1e-12), 0.0, 1.0) ** self.t
            out = np.where(y < self.lo, 0.0, np.where(y > self.hi, 0.0, np.where(y <= self.tgt, left, right)))
        return out


def resolve(goal, auto_lo: float, auto_hi: float) -> Desirability:
    """Turn a user goal into a Desirability; `auto_lo/auto_hi` is the range the model predicts (used for None)."""
    if isinstance(goal, Maximize):
        lo = auto_lo if goal.low is None else goal.low
        tg = auto_hi if goal.target is None else goal.target
        if not lo < tg:
            raise DesignError("Maximize: the acceptable `low` must be below the `target` (check the predicted range).")
        d = Desirability("maximize", lo, tg, np.inf, goal.weight, goal.shape)
        d.scale = max(tg - lo, 1e-12)                       # violation is measured relative to the rising ramp
        return d
    if isinstance(goal, Minimize):
        tg = auto_lo if goal.target is None else goal.target
        hi = auto_hi if goal.high is None else goal.high
        if not tg < hi:
            raise DesignError("Minimize: the `target` must be below the acceptable `high` (check the predicted range).")
        d = Desirability("minimize", -np.inf, tg, hi, goal.weight, goal.shape)
        d.scale = max(hi - tg, 1e-12)
        return d
    if isinstance(goal, Target):
        return Desirability("target", goal.value - goal.tol, goal.value, goal.value + goal.tol, goal.weight, goal.shape)  # scale = 2 tol
    if isinstance(goal, Bounds):
        lo = -np.inf if goal.low is None else goal.low
        hi = np.inf if goal.high is None else goal.high
        d = Desirability("bounds", lo, lo, hi)
        d.scale = max(auto_hi - auto_lo, 1e-12)
        return d
    raise DesignError(f"unknown goal {goal!r}.")


def composite(ds, weights, columns) -> np.ndarray:
    """Composite desirability of the rows of `columns` (n x m desirabilities in [0, 1])."""
    columns = np.atleast_2d(np.asarray(columns, float))
    w = np.asarray(weights, float)
    if columns.shape[1] == 0:
        return np.ones(len(columns))
    zero = np.any(columns <= 0.0, axis=1)
    with np.errstate(divide="ignore"):
        logd = np.log(np.where(columns > 0, columns, 1.0)) @ w / w.sum()
    return np.where(zero, 0.0, np.exp(logd))
