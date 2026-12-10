"""NSGA-II (Deb et al. 2002), own implementation, with constrained domination.

Objectives (all minimised): see OptimizationProblem.pareto_objectives.  Constrained domination: a feasible point
dominates every infeasible one; two infeasible points compare by violation; two feasible points by Pareto dominance.
Selection: fast non-dominated sorting + crowding distance, binary tournament on (rank, crowding), SBX + polynomial
mutation, (mu + lambda) survival.  All randomness from `seed`.  The result is a set of trade-off solutions; the
single compromise solution of `optimize()` remains the default, the Pareto set is the advanced view.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..core.seed import SeedManager
from ..exceptions import DesignError
from .problem import OptimizationProblem
from .solvers import polynomial_mutation, sbx_crossover, sobol_points


def dominates(a, va, b, vb) -> bool:
    """Constrained domination of point a over point b (F rows a, b; violations va, vb)."""
    fa, fb = va <= 1e-9, vb <= 1e-9
    if fa and not fb:
        return True
    if fb and not fa:
        return False
    if not fa and not fb:
        return va < vb
    return bool(np.all(a <= b) and np.any(a < b))


def domination_matrix(F, viol) -> np.ndarray:
    """D[p, q] = True if point p (constrained-)dominates point q.  Vectorised; equals `dominates` element-wise."""
    F, viol = np.asarray(F, float), np.asarray(viol, float)
    feas = viol <= 1e-9
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    pareto = le & lt
    return ((feas[:, None] & ~feas[None, :]) | (feas[:, None] & feas[None, :] & pareto)
            | (~feas[:, None] & ~feas[None, :] & (viol[:, None] < viol[None, :])))


def non_dominated_sort(F, viol) -> list:
    """List of fronts (lists of indices); front 0 is the non-dominated set."""
    D = domination_matrix(F, viol)
    cnt = D.sum(axis=0).astype(int)                 # how many points dominate q
    remaining = np.ones(len(cnt), bool)
    fronts = []
    while remaining.any():
        front = np.flatnonzero(remaining & (cnt == 0))
        if len(front) == 0:                         # cannot happen for a strict partial order; guard against NaNs
            front = np.flatnonzero(remaining)
        fronts.append(front.tolist())
        remaining[front] = False
        cnt = cnt - D[front].sum(axis=0)
    return fronts


def crowding_distance(F) -> np.ndarray:
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        o = np.argsort(F[:, j], kind="stable")
        d[o[0]] = d[o[-1]] = np.inf
        span = F[o[-1], j] - F[o[0], j]
        if span <= 0:
            continue
        d[o[1:-1]] += (F[o[2:], j] - F[o[:-2], j]) / span
    return d


@dataclass
class ParetoResult:
    Z: np.ndarray
    objectives: pd.DataFrame          # natural values: y for maximize/minimize goals, |y - target| for target goals
    predicted: pd.DataFrame
    actual: pd.DataFrame
    desirability: np.ndarray          # composite D of each point (0 if infeasible; for choosing a compromise)
    feasible: np.ndarray
    extrapolating: np.ndarray
    labels: list
    violation: np.ndarray = None
    info: dict = field(default_factory=dict)
    problem: OptimizationProblem = field(repr=False, default=None)

    def __len__(self):
        return len(self.Z)

    def to_dataframe(self) -> pd.DataFrame:
        df = pd.concat([self.actual.add_prefix("x:"), self.predicted.add_prefix("y:")], axis=1)
        df["D"], df["feasible"], df["extrapolating"] = self.desirability, self.feasible, self.extrapolating
        return df

    def select(self, how: str = "desirability", weights=None) -> int:
        """Index of a compromise point: 'desirability' (largest composite D), 'knee' (closest to the ideal point in
        min-max normalised objectives) or 'weights' (smallest weighted sum of the normalised objectives)."""
        ok = np.flatnonzero(self.feasible) if self.feasible.any() else np.arange(len(self))
        if not self.feasible.any() and self.violation is not None:
            return int(np.argmin(self.violation))                      # nothing feasible: the closest point
        if how == "desirability":
            return int(ok[np.argmax(self.desirability[ok])])
        O = self.objectives.to_numpy(float)
        sign = np.array([-1.0 if k == "maximize" else 1.0 for _, k in self.labels])
        F = O * sign
        lo, hi = F[ok].min(axis=0), F[ok].max(axis=0)
        N = (F - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
        if how == "knee":
            return int(ok[np.argmin(np.sqrt((N[ok] ** 2).sum(axis=1)))])
        if how == "weights":
            w = np.asarray(weights if weights is not None else np.ones(F.shape[1]), float)
            if w.shape != (F.shape[1],) or np.any(w < 0) or w.sum() <= 0:
                raise DesignError("weights must be non-negative with one entry per objective.")
            return int(ok[np.argmin(N[ok] @ (w / w.sum()))])
        raise DesignError("how must be 'desirability', 'knee' or 'weights'.")


def package(problem, U, F, viol, labels, info) -> ParetoResult:
    ev = problem.evaluate(U)
    sur = problem.surrogate
    sign = np.array([-1.0 if k == "maximize" else 1.0 for _, k in labels])
    obj = pd.DataFrame(F * sign, columns=[n for n, _ in labels])
    ex = sur.extrapolation(ev.Z)
    D = np.where(ev.feasible, ev.D, 0.0)                               # infeasible => D = 0 (as in optimize())
    return ParetoResult(ev.Z, obj, pd.DataFrame({r: ev.Y[r] for r in sur.responses}), sur.to_actual(ev.Z), D,
                        ev.feasible, ex.extrapolating.to_numpy(), labels, ev.violation, info, problem)


def pareto_nsga2(problem: OptimizationProblem, pop_size: int = 100, generations: int = 150, seed=None) -> ParetoResult:
    if problem.n_free == 0:
        raise DesignError("every input is fixed: there is nothing to trade off.")
    F0, v0, labels = problem.pareto_objectives(np.zeros((1, problem.n_free)))
    if F0.shape[1] < 2:
        raise DesignError("a Pareto front needs at least two objectives (Maximize / Minimize / Target goals); "
                          "use optimize() for a single compromise solution.")
    lo, hi = problem.bounds
    sm = SeedManager(seed)
    rng = sm.rng("nsga2")
    pop = sobol_points(lo, hi, pop_size, sm.child_seed("init"))
    F, v, _ = problem.pareto_objectives(pop)
    nev = len(pop)

    def ranks_and_crowding(F_, v_):
        fronts = non_dominated_sort(F_, v_)
        rk, cd = np.zeros(len(F_), int), np.zeros(len(F_))
        for r, fr in enumerate(fronts):
            rk[fr] = r
            cd[fr] = crowding_distance(F_[fr])
        return rk, cd, fronts

    rk, cd, _ = ranks_and_crowding(F, v)
    for _ in range(generations):
        a, b = rng.integers(0, pop_size, (2, pop_size))
        better = (rk[a] < rk[b]) | ((rk[a] == rk[b]) & (cd[a] >= cd[b]))
        parents = pop[np.where(better, a, b)]
        kids = []
        for i in range(0, pop_size, 2):
            c1, c2 = sbx_crossover(parents[i], parents[(i + 1) % pop_size], lo, hi, rng)
            kids += [polynomial_mutation(c1, lo, hi, rng), polynomial_mutation(c2, lo, hi, rng)]
        kids = np.array(kids[:pop_size])
        Fk, vk, _ = problem.pareto_objectives(kids)
        nev += len(kids)
        allp, allF, allv = np.vstack([pop, kids]), np.vstack([F, Fk]), np.concatenate([v, vk])
        _, _, fronts = ranks_and_crowding(allF, allv)
        keep = []
        for fr in fronts:
            if len(keep) + len(fr) <= pop_size:
                keep += fr
            else:
                c = crowding_distance(allF[fr])
                keep += [fr[i] for i in np.argsort(-c, kind="stable")[: pop_size - len(keep)]]
                break
        pop, F, v = allp[keep], allF[keep], allv[keep]
        rk, cd, _ = ranks_and_crowding(F, v)
    front0 = np.flatnonzero(rk == 0)
    # drop numerically identical points, then sort along the first objective for readability
    U = pop[front0]
    _, uniq = np.unique(np.round(U, 9), axis=0, return_index=True)
    U, Fu, vu = U[uniq], F[front0][uniq], v[front0][uniq]
    order = np.argsort(Fu[:, 0])
    return package(problem, U[order], Fu[order], vu[order], labels,
                   {"method": "nsga2", "pop_size": pop_size, "generations": generations, "n_evals": nev, "seed": sm.root,
                    "n_front": int(len(order))})
