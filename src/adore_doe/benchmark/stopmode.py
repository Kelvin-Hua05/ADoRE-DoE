"""Stopping-point mode (ADR-012, research_methodology §11.2).

Module 1 runs with its real stopping rule (GPR cross-validated predictive R^2).  At the stopping point we report, on the
SAME independent validation set,  (i) the GPR the rule was based on,  (ii) the final RSM and (iii) the final hybrid
trained on the runs collected so far.  A GPR that satisfies the rule does not imply that the final RSM does -- this mode
quantifies that gap (`cv_r2_*` = what the stopping rule saw, `r2_*` = truth on the validation set).
"""
from __future__ import annotations

from ..active_learning import ActiveLearner, MultiResponseStopping
from ..core.dataset import ExperimentDataset
from ..core.seed import derive_seed, make_rng
from .metrics import evaluate
from .problems import Problem
from .protocol import BenchmarkConfig, final_models, initial_data, validation_set


def run_stop_mode(problem: Problem, seed: int, cfg: BenchmarkConfig, stopping: MultiResponseStopping,
                  strategy: str | None = None, cv: dict | None = None, learner_kwargs: dict | None = None) -> list:
    Z0, Y0, init_id = initial_data(problem, cfg, seed)
    ds = ExperimentDataset(problem.factors, Z0)
    for r in problem.responses:
        ds.add_response(r, Y0[r])
    counter = {"n": 0}

    def simulator(P):
        counter["n"] += 1
        return problem.simulate(P, make_rng(derive_seed(seed, f"noise-stop-{counter['n']}")))

    L = ActiveLearner(ds, problem.responses, stopping, strategy=strategy or cfg.adaptive_strategy, seed=seed,
                      n_restarts=cfg.gp_restarts, n_candidates=cfg.n_candidates, n_integration=cfg.n_integration,
                      cv=cv or {"n_splits": 5}, **(learner_kwargs or {}))
    decision = L.run(simulator)
    Zv, tv = validation_set(problem, cfg)
    Z = ds.coded[ds.training_mask]
    Y = {r: ds.get_response(r)[ds.training_mask] for r in problem.responses}
    last = L.history[-1]
    base = {"problem": problem.name, "seed": seed, "group": "stop-mode", "init_id": init_id, "n_stop": int(L.n_runs),
            "n_max": stopping.n_max, "stop_reason": decision.reason, "target_met": bool(decision.target_met),
            "rounds": L.round, "aggregate_cv_r2": last["aggregate_r2"],
            **{f"cv_r2_{r}": last["r2"][r].value for r in problem.responses}}
    rows = []
    gpr_pred = {r: L.models[r].predict(Zv)[0] for r in problem.responses}
    rows.append({**base, "model": "gpr", **evaluate(tv, gpr_pred)})
    for model, (pred, info) in final_models(problem, cfg, Z, Y, Zv, derive_seed(seed, "final-stop")).items():
        rows.append({**base, "model": model, **evaluate(tv, pred), **info})
    return rows
