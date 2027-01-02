"""Pipeline engine: design -> Active Learning -> RSM + validation gate -> residual correction -> optimisation -> sensitivity.

* MANUAL mode pauses (`waiting_for_results`) after writing next_runs.csv; `resume_pipeline` continues.  CALLABLE mode
  runs through.
* Resuming never un-pickles objects: Active Learning is REPLAYED from the stored data, round by round.  All randomness is
  derived from the recorded seed and the round number, so a paused run and an uninterrupted one give identical results.
* A failed validation gate stops the run (`stopped`, reason `validation_failed`); no automatic fallback to another model.
  `budget_exhausted` is recorded as a warning (the target was NOT met) and the analysis continues on the data collected.
* Every warning raised by the library is recorded in state.json (and still shown).  Results are written to results/.
This module only calls the existing library functions; it changes none of their behaviour.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..active_learning import ActiveLearner, MultiResponseStopping
from ..core.dataset import ExperimentDataset
from ..core.seed import derive_seed
from ..design import ccd, i_optimal
from ..optimize import OptimizationProblem, ValidatedSurrogate, ValidationCriteria, optimize, pareto_nsga2
from ..residual import fit as fit_residual
from ..rsm import fit as fit_rsm
from ..sensitivity import (InputDistribution, compare_settings, sobol_surrogate, tornado, uncertainty_decomposition)
from .config import PipelineConfig, load_config
from .dataio import (has_filled_values, proposed_table, read_design_csv, read_filled_runs, read_measured_csv, write_table)
from .errors import DataError, RunError
from .rundir import RunDirectory
from .simulator import load_simulator, simulate


class _Stop(Exception):
    """A deliberate stop of the pipeline (not an error)."""


# ---------------------------------------------------------------------- public API
def run_pipeline(config, *, simulator=None, run_id: str | None = None) -> RunDirectory:
    """Start a new run.  `config`: path of a YAML file or a PipelineConfig.  `simulator` overrides the configured mode."""
    cfg = config if isinstance(config, PipelineConfig) else load_config(config)
    return _execute(RunDirectory.create(cfg, run_id), simulator)


def resume_pipeline(run_dir, *, simulator=None) -> RunDirectory:
    """Continue a paused (or failed) run.  Raises DataError, leaving the run unchanged, if the results are incomplete."""
    run = RunDirectory.open(run_dir)
    run.ensure_resumable()
    return _execute(run, simulator)


def pending_runs_file(run: RunDirectory) -> Path | None:
    """The next_runs.csv that waits for results (None if nothing is pending)."""
    k = _pending_round(run)
    return None if k is None else run.round_dir(k) / "next_runs.csv"


# ---------------------------------------------------------------------- execution
def _execute(run: RunDirectory, simulator) -> RunDirectory:
    cfg = run.config
    changed = run.changed_files()
    if changed:
        raise RunError("files written by the pipeline were changed or removed, so the run cannot be reproduced: "
                       + "; ".join(changed))
    try:
        if simulator is None and cfg.simulation.mode == "callable":
            simulator = load_simulator(cfg.simulation.callable, cfg.base_dir)
        _collect_pending(run, simulator)          # before any state change: incomplete results leave the run waiting
    except DataError as e:
        if run.status != "waiting_for_results":
            run.set_state("failed", reason=f"DataError: {e}")
        raise
    except Exception as e:
        run.set_state("failed", reason=f"{type(e).__name__}: {e}")
        raise
    try:
        run.set_state("running")
        _stages(run, simulator)
    except _Stop as stop:
        run.set_state("stopped", reason=str(stop))
        _write_summary(run)
    except Exception as e:
        run.set_state("failed", reason=f"{type(e).__name__}: {e}")
        raise
    return run


def _stages(run: RunDirectory, simulator) -> None:
    cfg = run.config
    factors, responses = cfg.factor_objects(), cfg.response_names
    if not _data_file(run, 0).exists():
        run.set_state("running", "design")
        with run.capture_warnings("design"):
            _initial_data(run, factors, responses, simulator)
        if not _data_file(run, 0).exists():
            run.set_state("waiting_for_results", "design", round_no=0)
            return
    dataset = _load_initial(run, factors, responses)

    if cfg.active_learning.enabled:
        run.set_state("running", "active_learning")
        with run.capture_warnings("active_learning"):
            finished = _active_learning(run, dataset, factors, responses, simulator)
        if not finished:
            return

    run.set_state("running", "modeling")
    with run.capture_warnings("modeling"):
        models, surrogate = _modeling(run, dataset, responses)

    hybrids = None
    if cfg.residual_correction.enabled:
        run.set_state("running", "residual_correction")
        with run.capture_warnings("residual_correction"):
            hybrids = _residual(run, dataset, responses)
    chosen = surrogate
    if cfg.optimization.surrogate == "hybrid":
        with run.capture_warnings("residual_correction"):
            chosen = ValidatedSurrogate(hybrids, _criteria(cfg))

    optimum = None
    if cfg.optimization.enabled:
        run.set_state("running", "optimization")
        with run.capture_warnings("optimization"):
            optimum = _optimization(run, chosen)
    if cfg.sensitivity.enabled:
        run.set_state("running", "sensitivity")
        with run.capture_warnings("sensitivity"):
            _sensitivity(run, chosen, optimum)

    run.set_state("completed")
    _write_summary(run)


# ---------------------------------------------------------------------- data exchange
def _data_file(run, k: int) -> Path:
    return run.path / "data" / f"round_{k:03d}.csv"


def _pending_round(run) -> int | None:
    for folder in sorted((run.path / "rounds").glob("round_*")):
        k = int(folder.name.split("_")[1])
        if (folder / "proposed.csv").exists() and not _data_file(run, k).exists():
            return k
    return None


def _source(k: int) -> str:
    return "initial" if k == 0 else f"AL-iter-{k}"


def _save_round(run, k: int, table: pd.DataFrame, factors, responses, source) -> None:
    out = table[[f.name for f in factors]].copy()
    out["Source"] = source
    for r in responses:
        out[r] = table[r].to_numpy(float)
    path = write_table(_data_file(run, k), out)
    run.record_file(path)


def _propose(run, k: int, coded, factors, responses) -> None:
    table = proposed_table(factors, responses, coded, round_no=k, point_type="design" if k == 0 else "active_learning",
                           source=_source(k))
    folder = run.round_dir(k)
    write_table(folder / "proposed.csv", table)
    run.record_file(folder / "proposed.csv")
    write_table(folder / "next_runs.csv", table, responses, protect=True)
    run.log(f"round {k}: {len(table)} run(s) proposed in {folder / 'next_runs.csv'}")


def _collect_pending(run, simulator) -> None:
    """Turn the pending round into a data file, from the filled next_runs.csv or from the simulator."""
    k = _pending_round(run)
    if k is None:
        return
    factors, responses = run.config.factor_objects(), run.config.response_names
    folder = run.round_dir(k)
    proposed, filled = folder / "proposed.csv", folder / "next_runs.csv"
    if simulator is None or (filled.exists() and has_filled_values(filled, responses)):
        table = read_filled_runs(filled, proposed, factors, responses)
    else:
        points = pd.read_csv(proposed, encoding="utf-8-sig")[[f.name for f in factors]].astype(float)
        table = simulate(simulator, points, responses)
    _save_round(run, k, table, factors, responses, _source(k))


def _initial_data(run, factors, responses, simulator) -> None:
    cfg = run.config
    d = cfg.design
    if cfg.data.results_csv is not None:                       # already simulated runs replace the generated design
        ds = read_measured_csv(cfg.resolve_path(cfg.data.results_csv), factors, responses)
        table = ds.actual_df()[[f.name for f in factors]].astype(float)
        for r in responses:
            table[r] = ds.get_response(r)
        source = [s if isinstance(s, str) and s not in ("", "initial") else "initial" for s in ds.source]
        _save_round(run, 0, table, factors, responses, source)
        run.log(f"initial data: {len(table)} measured runs from {cfg.data.results_csv}; the design section is not used")
        return
    seed = derive_seed(run.seed, "design")
    if d.type == "i_optimal":
        coded = i_optimal(factors, d.model, d.runs, seed=seed, n_starts=d.n_starts, allow_replicates=d.allow_replicates).coded
    elif d.type == "ccd":
        coded = ccd(factors, center_points=d.center_points, seed=seed).coded
    else:
        coded = read_design_csv(cfg.resolve_path(d.path), factors)
    _propose(run, 0, coded, factors, responses)
    if simulator is not None:
        _collect_pending(run, simulator)


def _read_round(run, k: int, factors, responses):
    df = pd.read_csv(_data_file(run, k), encoding="utf-8-sig")
    X = df[[f.name for f in factors]].to_numpy(float)
    coded = np.column_stack([f.to_coded(X[:, j]) for j, f in enumerate(factors)])
    return coded, {r: df[r].to_numpy(float) for r in responses}, df["Source"].astype(str).to_numpy(dtype=object)


def _load_initial(run, factors, responses) -> ExperimentDataset:
    coded, values, source = _read_round(run, 0, factors, responses)
    ds = ExperimentDataset(factors, coded, source=source)
    for r in responses:
        ds.add_response(r, values[r])
    return ds


# ---------------------------------------------------------------------- stages
def _active_learning(run, dataset, factors, responses, simulator) -> bool:
    """Replay the finished rounds, then continue.  False = waiting for results."""
    cfg = run.config
    a, s = cfg.active_learning, cfg.active_learning.stopping
    stopping = MultiResponseStopping(s.n_max, s.response_min_r2, s.aggregate_r2, s.aggregate_method, s.weights,
                                     s.consecutive, s.n_min, a.batch_size)
    learner = ActiveLearner(dataset, responses, stopping, strategy=a.strategy, n_candidates=a.n_candidates,
                            n_integration=a.n_integration, min_distance=a.min_distance, n_restarts=a.n_restarts,
                            reestimate_hyperparameters=a.reestimate_hyperparameters, cv={"n_splits": a.cv_splits},
                            seed=run.seed)
    k = 0
    while True:
        decision = learner.assess()
        learner.history_df().to_csv(run.path / "results" / "al_history.csv", index=False, encoding="utf-8-sig")
        if decision.stop:
            break
        if not _data_file(run, k + 1).exists():
            selection = learner.recommend()
            if len(selection) == 0:
                run.add_warning("no_admissible_candidate", "Active Learning stopped: no admissible candidate point is left "
                                "(check min_distance); the target was NOT met.")
                break
            _propose(run, k + 1, selection.points, factors, responses)
            if simulator is None:
                run.set_state("waiting_for_results", "active_learning", round_no=k + 1)
                return False
            _collect_pending(run, simulator)
        coded, values, _ = _read_round(run, k + 1, factors, responses)
        learner.update(coded, values)
        k += 1
        run.set_state("running", "active_learning", round_no=k)
    stop = {"reason": decision.reason if decision.stop else "no_admissible_candidate",
            "target_met": bool(decision.stop and decision.target_met), "n_runs": int(learner.n_runs),
            "message": decision.message, "unmet": list(decision.unmet)}
    _write_json(run.path / "results" / "al_stop.json", stop)
    if stop["reason"] == "budget_exhausted":
        run.add_warning("budget_exhausted", "The run budget n_max is used up and the R2 target was NOT met: "
                        + "; ".join(stop["unmet"]))
    return True


def _criteria(cfg) -> ValidationCriteria:
    m = cfg.modeling
    return ValidationCriteria(m.min_r2_pred, m.max_lof_alpha, m.min_df_resid)


def _file_stem(i: int, name: str) -> str:
    return f"{i + 1:02d}_" + re.sub(r"[^\w\-]+", "_", name)


def _modeling(run, dataset, responses):
    cfg = run.config
    out = run.path / "results"
    models = {r: fit_rsm(dataset, r, model=cfg.modeling.model, selection=cfg.modeling.selection) for r in responses}
    stats, equations, advice = {}, {}, {}
    for i, r in enumerate(responses):
        m = models[r]
        m.coef_table().to_csv(out / f"coefficients_{_file_stem(i, r)}.csv", index=False, encoding="utf-8-sig")
        m.anova().to_csv(out / f"anova_{_file_stem(i, r)}.csv", index=False, encoding="utf-8-sig")
        stats[r] = {k: float(v) for k, v in m.fit_statistics().items()}
        equations[r] = {"coded": m.equation(coded=True), "actual": m.equation(coded=False)}
        advice[r] = m.transform_diagnostics().recommendations
    _write_json(out / "fit_statistics.json", stats)
    _write_json(out / "equations.json", equations)
    _write_json(out / "transform_recommendations.json", advice)
    _warn_zero_pure_error(run, dataset, responses)
    surrogate = ValidatedSurrogate(models, _criteria(cfg), on_fail="warn")
    pd.concat([surrogate.report[r].table() for r in responses]).to_csv(out / "validation.csv", index=False, encoding="utf-8-sig")
    if not surrogate.passed:
        failed = [r for r in responses if not surrogate.report[r].passed]
        run.add_warning("validation_failed", f"The model(s) of {failed} did not pass the validation criteria; see "
                        f"results/validation.csv. The pipeline stops here (no automatic fallback).")
        raise _Stop("validation_failed")
    return models, surrogate


def _warn_zero_pure_error(run, dataset, responses) -> None:
    """Deterministic simulators give identical replicates: pure error 0, so the lack-of-fit test rejects ANY misfit."""
    use = dataset.training_mask
    _, group, count = np.unique(np.round(dataset.coded[use], 9), axis=0, return_inverse=True, return_counts=True)
    group = np.asarray(group).ravel()
    if not (count > 1).any():
        return
    for r in responses:
        y = dataset.get_response(r)[use]
        if all(np.ptp(y[group == g]) == 0 for g in np.flatnonzero(count > 1)):
            run.add_warning("zero_pure_error", f"{r}: replicated runs gave identical values (pure error = 0, typical of a "
                            f"deterministic simulator). The lack-of-fit test then rejects any misfit, however small. Avoid "
                            f"replicates (CCD center_points: 1) or set modeling.validation.max_lof_alpha: null.")


def _residual(run, dataset, responses) -> dict:
    cfg = run.config
    c = cfg.residual_correction
    hybrids, info = {}, {}
    for i, r in enumerate(responses):
        h = fit_residual(dataset, r, model=cfg.modeling.model, selection=cfg.modeling.selection, learners=tuple(c.learners),
                         min_gain=c.min_gain, lam=c.lam, seed=derive_seed(run.seed, f"residual-{r}"))
        h.report.to_csv(run.path / "results" / f"residual_{_file_stem(i, r)}.csv", index=False, encoding="utf-8-sig")
        hybrids[r] = h
        info[r] = {"learner": h.learner_name, "lambda": h.lam, "corrected": h.corrected,
                   "rmse_oof_rsm": h.config["rmse_oof_rsm"]}
        if h.corrected:
            run.add_warning("ml_uncalibrated", f"{r}: an ML residual correction ({h.learner_name}) is in the hybrid model; "
                            f"it has no calibrated uncertainty and was not checked on independent validation data.")
    _write_json(run.path / "results" / "residual_summary.json", info)
    return hybrids


def _optimization(run, surrogate):
    cfg = run.config
    o = cfg.optimization
    out = run.path / "results"
    problem = OptimizationProblem(surrogate, inputs=cfg.input_roles(), goals=cfg.response_goals())
    options = {"n_starts": o.n_starts} if o.method == "slsqp" else {"pop_size": o.pop_size, "generations": o.generations}
    res = optimize(problem, o.method, seed=derive_seed(run.seed, "optimize"), **options)
    res.table().to_csv(out / "optimization.csv", index=False, encoding="utf-8-sig")
    _write_json(out / "optimization.json", {
        "method": res.method, "feasible": res.feasible, "D": res.D, "setting": res.actual, "predicted": res.predicted,
        "violations": res.violations, "extrapolation": res.extrapolation, "warnings": res.warnings,
        "surrogate": o.surrogate, "history": res.info.get("history", [])})
    for message in res.warnings:
        code = ("optimization_infeasible" if message.startswith("INFEASIBLE") else
                "extrapolation" if message.startswith("EXTRAPOLATION") else "optimization_note")
        run.add_warning(code, message)
    if o.pareto:
        front = pareto_nsga2(problem, seed=derive_seed(run.seed, "pareto"))
        front.to_dataframe().to_csv(out / "pareto.csv", index=False, encoding="utf-8-sig")
    return res


def _sensitivity(run, surrogate, optimum) -> None:
    cfg = run.config
    z = cfg.sensitivity
    out = run.path / "results"
    factors = cfg.factor_objects()
    center = {f.name: f.center for f in factors}

    def point(value):
        if value == "center":
            return center
        if value == "optimum":
            return optimum.setting
        return dict(value)

    setting, before = point(z.setting), point(z.before)
    if z.setting == "optimum" and not optimum.feasible:
        run.add_warning("sensitivity_of_infeasible_setting", "The analysed 'optimum' does not satisfy all goals.")
    dist = InputDistribution(factors, z.sigma, truncate=z.truncate)
    specs = cfg.spec_windows() or None
    cmp = compare_settings(surrogate, {"before": before, "after": setting}, dist, n=z.n, specs=specs,
                           include_residual=z.include_residual, coef_dist=z.coef_dist, seed=derive_seed(run.seed, "mc"))
    cmp.summary.reset_index().to_csv(out / "monte_carlo.csv", index=False, encoding="utf-8-sig")
    uncertainty_decomposition(surrogate, setting, dist, n=z.n, coef_dist=z.coef_dist,
                              seed=derive_seed(run.seed, "decomposition")).to_csv(out / "uncertainty_decomposition.csv",
                                                                                  encoding="utf-8-sig")
    joint = {k: (None if not specs else float(v)) for k, v in cmp.joint.items()}
    _write_json(out / "sensitivity.json", {"before": before, "after": setting, "n": z.n, "specifications": specs,
                                           "probability_all_specs": joint, "sigma": z.sigma, "truncate": z.truncate})
    if z.tornado:
        tornado(surrogate, setting, "sigma", dist).to_csv(out / "tornado.csv", index=False, encoding="utf-8-sig")
    if z.sobol:
        tables = []
        for mode in ("range", "distribution"):
            t = sobol_surrogate(surrogate, mode=mode, setting=setting, dist=dist, seed=derive_seed(run.seed, f"sobol-{mode}"))
            t.insert(0, "mode", mode)
            tables.append(t)
        pd.concat(tables).to_csv(out / "sobol.csv", index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------- summary
def _clean(value):
    """JSON-safe: NaN / inf become null, NumPy types become Python types."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _write_json(path: Path, data) -> None:
    Path(path).write_text(json.dumps(_clean(data), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _write_summary(run: RunDirectory) -> None:
    out = run.path / "results"
    summary = {"project": run.config.project.name, "run_id": run.state["run_id"], "status": run.status,
               "reason": run.state["reason"], "seed": run.seed, "response_scale": "original",
               "n_runs": int(sum(len(pd.read_csv(p, encoding="utf-8-sig")) for p in sorted((run.path / "data").glob("round_*.csv")))),
               "warnings": len(run.state["warnings"])}
    for key, name in (("active_learning", "al_stop.json"), ("optimization", "optimization.json"), ("sensitivity", "sensitivity.json")):
        if (out / name).exists():
            summary[key] = json.loads((out / name).read_text(encoding="utf-8"))
    _write_json(out / "summary.json", summary)
