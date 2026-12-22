import adore_doe


def test_import_and_version():
    assert isinstance(adore_doe.__version__, str) and adore_doe.__version__
    for name in ("core", "design", "screening", "active_learning", "rsm", "diagnostics", "residual", "benchmark", "optimize", "sensitivity"):
        assert hasattr(adore_doe, name)


def test_design_public_api_is_exported():
    import adore_doe.design as D
    for name in ("ccd", "i_optimal", "d_optimal", "augment", "generate_candidates", "Region",
                 "IntegrationDomain", "ModelSpec", "fds", "plot_fds", "check_design", "i_criterion"):
        assert hasattr(D, name), name
    import adore_doe.active_learning as AL
    for name in ("GaussianProcess", "ActiveLearner", "MultiResponseStopping", "select_batch", "EvaluationSet",
                 "gpr_cv_r2", "predictive_r2", "STRATEGIES"):
        assert hasattr(AL, name), name
    import adore_doe.residual as RS
    import adore_doe.rsm as RSM
    for name in ("fit", "fit_arrays", "select_terms", "anova_table", "RSMResult", "natural_polynomial"):
        assert hasattr(RSM, name), name
    for name in ("fit", "fit_hybrid", "fit_responses", "HybridModel", "oof_rsm", "RSMFitter", "make_learner"):
        assert hasattr(RS, name), name
    assert hasattr(adore_doe.diagnostics, "compute_diagnostics")
    for name in ("boxcox_profile", "breusch_pagan", "robust_coef_table", "transform_diagnostics", "koenker_lm", "hc3_covariance"):
        assert hasattr(adore_doe.diagnostics, name), name
    import adore_doe.optimize as OP
    import adore_doe.sensitivity as SE
    for name in ("optimize", "OptimizationProblem", "ValidatedSurrogate", "Maximize", "Minimize", "Target", "Bounds", "Fixed",
                 "Range", "pareto_nsga2", "pareto_pymoo", "solve_ga", "solve_slsqp"):
        assert hasattr(OP, name), name
    for name in ("monte_carlo", "InputDistribution", "compare_settings", "before_after", "tornado", "sobol_surrogate",
                 "sobol_from_function", "uncertainty_decomposition"):
        assert hasattr(SE, name), name
    import adore_doe.benchmark as BM
    for name in ("BenchmarkConfig", "run_seed", "run_benchmark", "get_problem", "fixed_budget_table", "runs_to_target",
                 "target_summary", "paired_table", "run_stop_mode", "km_median", "censoring_summary"):
        assert hasattr(BM, name), name
    from adore_doe.core import SeedManager, derive_seed, resolve_seed  # noqa: F401
    assert hasattr(adore_doe, "InfeasibleRegionError")


def test_core_import_does_not_need_matplotlib():
    """ADR-008: matplotlib is optional; importing the package must work without it and
    plotting must fail with an actionable message."""
    import os
    import subprocess
    import sys
    src = os.path.dirname(os.path.dirname(adore_doe.__file__))
    code = ("import sys; sys.modules['matplotlib'] = None; sys.modules['matplotlib.pyplot'] = None\n"
            "sys.modules['pymoo'] = None; sys.modules['sklearn'] = None          # scikit-learn is optional too (extra `ml`)\n"
            "import adore_doe, adore_doe.screening, adore_doe.design, adore_doe.active_learning\n"
            "import adore_doe.rsm, adore_doe.diagnostics, adore_doe.residual, adore_doe.benchmark\n"
            "import adore_doe.optimize, adore_doe.sensitivity\n"
            "from adore_doe.design import ccd, fds\n"
            "try:\n    from adore_doe.design import plots\n"
            "except ImportError as e:\n    print('MSG', e)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": src})
    assert out.returncode == 0, out.stderr
    assert "adore-doe[plot]" in out.stdout
