"""Optimisation on a validated RSM surrogate (Phase 7).  See docs/optimization.md."""
from .goals import (Bounds, Desirability, Fixed, Free, Maximize, Minimize, Range, Target, composite, resolve)
from .optimize import OptimizationResult, optimize
from .problem import OptimizationProblem
from .solvers import SolverOutput, solve_ga, solve_slsqp
from .surrogate import (SurrogateValidationError, ValidatedSurrogate, ValidationCriteria, ValidationReport)

__all__ = ["Maximize", "Minimize", "Target", "Bounds", "Free", "Fixed", "Range", "Desirability", "composite", "resolve",
           "ValidatedSurrogate", "ValidationCriteria", "ValidationReport", "SurrogateValidationError",
           "OptimizationProblem", "optimize", "OptimizationResult", "solve_slsqp", "solve_ga", "SolverOutput"]
