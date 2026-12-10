"""Optimisation on a validated RSM surrogate (Phase 7): single compromise solution (default) and Pareto front (advanced).
See docs/optimization.md."""
from .goals import (Bounds, Desirability, Fixed, Free, Maximize, Minimize, Range, Target, composite, resolve)
from .nsga2 import ParetoResult, crowding_distance, dominates, non_dominated_sort, pareto_nsga2
from .optimize import OptimizationResult, optimize
from .problem import OptimizationProblem
from .pymoo_adapter import pareto_pymoo, solve_pymoo_ga
from .solvers import SolverOutput, solve_ga, solve_slsqp
from .surrogate import (SurrogateValidationError, ValidatedSurrogate, ValidationCriteria, ValidationReport)

__all__ = ["Maximize", "Minimize", "Target", "Bounds", "Free", "Fixed", "Range", "Desirability", "composite", "resolve",
           "ValidatedSurrogate", "ValidationCriteria", "ValidationReport", "SurrogateValidationError",
           "OptimizationProblem", "optimize", "OptimizationResult", "solve_slsqp", "solve_ga", "SolverOutput",
           "pareto_nsga2", "ParetoResult", "non_dominated_sort", "crowding_distance", "dominates",
           "pareto_pymoo", "solve_pymoo_ga"]
