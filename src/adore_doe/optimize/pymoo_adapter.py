"""Adapter to pymoo (optional dependency: pip install 'adore-doe[opt]').

Evaluates the SAME objective / constraint functions as the built-in solvers, so results are comparable.
NOTE: written against the pymoo 0.6 API; it has NOT been executed in the development sandbox (pymoo is not installed
there) -- the tests that need pymoo are skipped when it is absent and have to be run where it is installed.
"""
from __future__ import annotations

import numpy as np

from ..exceptions import DesignError
from .nsga2 import ParetoResult, package
from .problem import OptimizationProblem
from .solvers import SolverOutput


def _pymoo():
    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.algorithms.soo.nonconvex.ga import GA
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize
    except ImportError as e:
        raise ImportError("The pymoo adapter needs pymoo: pip install 'adore-doe[opt]'") from e
    return NSGA2, GA, Problem, minimize


def pareto_pymoo(problem: OptimizationProblem, pop_size: int = 100, generations: int = 150, seed: int | None = 1) -> ParetoResult:
    NSGA2, _, Problem, minimize = _pymoo()
    if problem.n_free == 0:
        raise DesignError("every input is fixed: there is nothing to trade off.")
    _, _, labels = problem.pareto_objectives(np.zeros((1, problem.n_free)))
    if len(labels) < 2:
        raise DesignError("a Pareto front needs at least two objectives.")
    lo, hi = problem.bounds

    class _P(Problem):
        def __init__(self):
            super().__init__(n_var=problem.n_free, n_obj=len(labels), n_ieq_constr=1, xl=lo, xu=hi)

        def _evaluate(self, X, out, *args, **kwargs):
            F, v, _ = problem.pareto_objectives(X)
            out["F"], out["G"] = F, v.reshape(-1, 1)                    # G <= 0 feasible; violation >= 0

    res = minimize(_P(), NSGA2(pop_size=pop_size), ("n_gen", generations), seed=seed, verbose=False)
    U = np.atleast_2d(res.X)
    F, v, _ = problem.pareto_objectives(U)
    order = np.argsort(F[:, 0])
    return package(problem, U[order], F[order], v[order], labels,
                   {"method": "pymoo-nsga2", "pop_size": pop_size, "generations": generations, "seed": seed, "n_front": len(U)})


def solve_pymoo_ga(problem: OptimizationProblem, pop_size: int = 80, generations: int = 120, seed: int | None = 1) -> SolverOutput:
    _, GA, Problem, minimize = _pymoo()
    lo, hi = problem.bounds

    class _P(Problem):
        def __init__(self):
            super().__init__(n_var=problem.n_free, n_obj=1, xl=lo, xu=hi)

        def _evaluate(self, X, out, *args, **kwargs):
            out["F"] = problem.objective(X).reshape(-1, 1)

    res = minimize(_P(), GA(pop_size=pop_size), ("n_gen", generations), seed=seed, verbose=False)
    U = np.atleast_1d(res.X)
    return SolverOutput(U, float(problem.objective(U[None, :])[0]), pop_size * (generations + 1), [], {"seed": seed, "method": "pymoo-ga"})
