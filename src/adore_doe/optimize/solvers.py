"""Single-objective solvers for the composite-desirability problem: multi-start SLSQP and a real-coded GA (own code).

SLSQP   scipy's sequential least-squares programming from several Sobol starts (the objective has kinks where a
        desirability reaches 0/1; the violation term gives it a direction outside the acceptable windows).
        `starts_reaching_best` records how many starts found the best value -- a reliability hint.
GA      real-coded genetic algorithm: binary tournament selection, simulated binary crossover (eta 15, p 0.9),
        polynomial mutation (eta 20, p 1/n), elitism (the best individual is never lost).  All randomness from `seed`.
        `polish=True` finishes with SLSQP from the best individual.
Both are heuristics (no global-optimality guarantee); on analytic test problems they are compared with exhaustive grids.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize as sopt
from scipy.stats import qmc

from ..core.seed import SeedManager
from ..exceptions import DesignError
from .problem import OptimizationProblem


@dataclass
class SolverOutput:
    U: np.ndarray
    f: float
    n_evals: int
    history: list = field(default_factory=list)
    info: dict = field(default_factory=dict)


def sobol_points(lo, hi, n, seed) -> np.ndarray:
    d = len(lo)
    with warnings.catch_warnings():                    # n need not be a power of 2 here (starting points / population)
        warnings.filterwarnings("ignore", message=".*balance properties.*")
        u = qmc.Sobol(d, scramble=True, seed=np.random.default_rng(seed)).random(n) if d else np.zeros((n, 0))
    return lo + u * (hi - lo)


def solve_slsqp(problem: OptimizationProblem, n_starts: int = 20, seed=None, maxiter: int = 200,
                x0=None) -> SolverOutput:
    lo, hi = problem.bounds
    sm = SeedManager(seed)
    if problem.n_free == 0:
        U = np.zeros((1, 0))
        return SolverOutput(U[0], float(problem.objective(U)[0]), 1, [], {"starts_reaching_best": 1, "seed": sm.root})
    starts = sobol_points(lo, hi, max(n_starts, 2), sm.child_seed("starts"))
    starts[0] = (lo + hi) / 2.0
    if x0 is not None:
        starts[1] = np.clip(np.asarray(x0, float), lo, hi)
    fun = lambda u: float(problem.objective(u[None, :])[0])
    best, vals, nev = None, [], 0
    for s in starts:
        res = sopt.minimize(fun, s, method="SLSQP", bounds=list(zip(lo, hi)), options={"maxiter": maxiter, "ftol": 1e-10})
        nev += int(res.nfev)
        x = np.clip(res.x, lo, hi)
        f = fun(x)
        vals.append(f)
        if best is None or f < best[1]:
            best = (x, f)
    hits = int(sum(abs(v - best[1]) <= 1e-6 * max(1.0, abs(best[1])) for v in vals))
    return SolverOutput(best[0], best[1], nev, vals, {"starts_reaching_best": hits, "n_starts": len(starts), "seed": sm.root})


# ---------------------------------------------------------------------------- GA operators
def sbx_crossover(p1, p2, lo, hi, rng, eta: float = 15.0, prob: float = 0.9):
    """Simulated binary crossover (Deb & Agrawal); children stay inside [lo, hi]."""
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() > prob:
        return c1, c2
    for i in range(len(p1)):
        if rng.random() > 0.5 or abs(p1[i] - p2[i]) < 1e-14:
            continue
        y1, y2 = min(p1[i], p2[i]), max(p1[i], p2[i])
        r = rng.random()
        for k, (ch, sign) in enumerate(((c1, -1.0), (c2, 1.0))):
            beta = 1.0 + 2.0 * (y1 - lo[i] if k == 0 else hi[i] - y2) / (y2 - y1)
            alpha = 2.0 - beta ** (-(eta + 1.0))
            bq = (r * alpha) ** (1.0 / (eta + 1.0)) if r <= 1.0 / alpha else (1.0 / (2.0 - r * alpha)) ** (1.0 / (eta + 1.0))
            ch[i] = 0.5 * ((y1 + y2) + sign * bq * (y2 - y1))
        c1[i], c2[i] = np.clip(c1[i], lo[i], hi[i]), np.clip(c2[i], lo[i], hi[i])
        if rng.random() < 0.5:
            c1[i], c2[i] = c2[i], c1[i]
    return c1, c2


def polynomial_mutation(x, lo, hi, rng, eta: float = 20.0, prob: float | None = None):
    x = x.copy()
    n = len(x)
    prob = 1.0 / max(n, 1) if prob is None else prob
    for i in range(n):
        if rng.random() > prob or hi[i] <= lo[i]:
            continue
        d1, d2 = (x[i] - lo[i]) / (hi[i] - lo[i]), (hi[i] - x[i]) / (hi[i] - lo[i])
        u = rng.random()
        if u < 0.5:
            dq = (2 * u + (1 - 2 * u) * (1 - d1) ** (eta + 1)) ** (1 / (eta + 1)) - 1
        else:
            dq = 1 - (2 * (1 - u) + 2 * (u - 0.5) * (1 - d2) ** (eta + 1)) ** (1 / (eta + 1))
        x[i] = np.clip(x[i] + dq * (hi[i] - lo[i]), lo[i], hi[i])
    return x


def solve_ga(problem: OptimizationProblem, pop_size: int = 80, generations: int = 120, seed=None,
             polish: bool = True) -> SolverOutput:
    lo, hi = problem.bounds
    sm = SeedManager(seed)
    if problem.n_free == 0:
        return solve_slsqp(problem, 1, seed)
    rng = sm.rng("ga")
    pop = sobol_points(lo, hi, pop_size, sm.child_seed("init"))
    f = problem.objective(pop)
    nev, hist = len(pop), []
    for _ in range(generations):
        hist.append(float(f.min()))
        elite = pop[np.argmin(f)].copy()
        # binary tournament
        a, b = rng.integers(0, pop_size, (2, pop_size))
        parents = pop[np.where(f[a] <= f[b], a, b)]
        kids = []
        for i in range(0, pop_size, 2):
            p1, p2 = parents[i], parents[(i + 1) % pop_size]
            c1, c2 = sbx_crossover(p1, p2, lo, hi, rng)
            kids += [polynomial_mutation(c1, lo, hi, rng), polynomial_mutation(c2, lo, hi, rng)]
        kids = np.array(kids[:pop_size])
        fk = problem.objective(kids)
        nev += len(kids)
        worst = int(np.argmax(fk))
        kids[worst], fk[worst] = elite, problem.objective(elite[None, :])[0]            # elitism
        pop, f = kids, fk
    hist.append(float(f.min()))
    i = int(np.argmin(f))
    x, fx = pop[i], float(f[i])
    info = {"pop_size": pop_size, "generations": generations, "seed": sm.root, "polished": False}
    if polish:
        pol = solve_slsqp(problem, n_starts=2, seed=sm.child_seed("polish"), x0=x)
        nev += pol.n_evals
        if pol.f < fx:
            x, fx, info["polished"] = pol.U, pol.f, True
    return SolverOutput(x, fx, nev, hist, info)
