"""Benchmark (Phase 6): four-group comparison (A: traditional + RSM, B: adaptive + RSM, C: traditional + RSM + ML residual,
D: adaptive + RSM + ML residual) on synthetic problems with known truth.  See docs/benchmark.md."""
from .metrics import evaluate, response_metrics
from .problems import PROBLEMS, Problem, get_problem
from .protocol import (BenchmarkConfig, adaptive_snapshots, final_models, initial_data, run_benchmark, run_seed,
                       validation_set)
from .report import (DEFAULT_PAIRS, fixed_budget_table, paired_table, plot_learning_curves, runs_to_target,
                     target_summary)
from .stats import censoring_summary, holm_adjust, km_median, paired_compare, summarize
from .stopmode import run_stop_mode

__all__ = ["Problem", "PROBLEMS", "get_problem", "BenchmarkConfig", "run_seed", "run_benchmark", "adaptive_snapshots",
           "initial_data", "validation_set", "final_models", "evaluate", "response_metrics", "summarize", "km_median",
           "censoring_summary", "holm_adjust", "paired_compare", "fixed_budget_table", "runs_to_target",
           "target_summary", "paired_table", "plot_learning_curves", "run_stop_mode", "DEFAULT_PAIRS"]
