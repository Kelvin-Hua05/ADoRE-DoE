"""Four-group benchmark protocol (research_methodology §9, ADR-012).

        design        |  model:  RSM   |  RSM + ML residual correction
        --------------+----------------+------------------------------
        Traditional   |        A       |        C
        Adaptive      |        B       |        D

BASELINE DEFINITION (§9.3, decided here):
  (a) MAIN   -- "Traditional" = for every budget N an independent ONE-SHOT N-run I-optimal design (not nested, no
                shared start).  Groups A, C.  Optionally also one-shot CCD / D-optimal designs: A(ccd), C(ccd), A(d), C(d).
  (b) ABLATION -- the SAME initial n0-run design as the adaptive groups, extended once to N runs by an I-optimal
                augmentation that does not look at any response.  Groups A(b), C(b).  It isolates what the
                response-driven part of "Adaptive" adds.  (a) and (b) are always reported together.
  "Adaptive" = initial n0-run design, then one run at a time chosen by the GPR strategy (default IVR); both the
                'reestimate' (hyper-parameters refitted every round) and 'fixed' (frozen after the first fit)
                variants can be run -- with fixed hyper-parameters the GPR variance does not depend on y (§9.4).
                Groups B, D (and B(fixed), D(fixed)).

FAIRNESS: for one (problem, seed) every group shares the independent validation set (hash `val_id`), the budgets,
the model recipe (the hybrid's RSM part is exactly the plain RSM of A/B) and, for B/D/A(b)/C(b), the identical initial
design AND its simulated responses (hash `init_id`).  Runs of every design are simulated by the same Problem with
seeded noise.  Everything is seeded.  The validation set is never used in any fit (disjointness is asserted).
"""
from __future__ import annotations

import hashlib
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..active_learning import EvaluationSet, GaussianProcess, build_candidates, select_batch
from ..core.dataset import ExperimentDataset
from ..core.seed import SeedManager, derive_seed, make_rng
from ..design import ModelSpec, Region, augment, ccd, d_optimal, generate_candidates, i_optimal
from ..exceptions import DesignError
from ..residual import RSMFitter, fit_hybrid
from .metrics import evaluate
from .problems import Problem

TRADITIONAL = ("oneshot_i_optimal", "oneshot_ccd", "oneshot_d_optimal")
SUFFIX = {"oneshot_i_optimal": "", "oneshot_ccd": "(ccd)", "oneshot_d_optimal": "(d)"}


@dataclass
class BenchmarkConfig:
    budgets: tuple = (15, 20, 25, 30)
    n0: int = 12
    seeds: tuple = tuple(range(8))
    model: str = "quadratic"
    selection: dict | None = None
    final_models: tuple = ("rsm", "hybrid")
    traditional: tuple = ("oneshot_i_optimal",)
    ablation_b: bool = True
    adaptive_strategy: str = "ivr"
    adaptive_variants: tuple = ("reestimate",)
    fixed_variant_models: tuple = ("rsm",)      # models evaluated for the 'fixed' hyper-parameter variant (cost control)
    n_candidates: int = 400
    n_integration: int = 256
    pool_size: int = 800
    n_val: int = 1024
    val_seed: int = 12345
    n_starts: int = 10
    gp_restarts: int = 2
    hybrid: dict = field(default_factory=dict)

    def __post_init__(self):
        self.budgets = tuple(sorted(int(b) for b in self.budgets))
        self.seeds = tuple(int(s) for s in self.seeds)
        if not self.budgets or not self.seeds:
            raise DesignError("budgets and seeds must be non-empty.")
        if self.n0 >= self.budgets[0]:
            raise DesignError(f"every budget must exceed the initial run count n0 = {self.n0}.")
        if not set(self.final_models) <= {"rsm", "hybrid"} or not self.final_models:
            raise DesignError("final_models must be a non-empty subset of ('rsm', 'hybrid').")
        if not set(self.traditional) <= set(TRADITIONAL):
            raise DesignError(f"traditional designs must be among {TRADITIONAL}.")
        if not set(self.fixed_variant_models) <= {"rsm", "hybrid"} or not self.fixed_variant_models:
            raise DesignError("fixed_variant_models must be a non-empty subset of ('rsm', 'hybrid').")
        if not set(self.adaptive_variants) <= {"reestimate", "fixed"}:
            raise DesignError("adaptive_variants must be a subset of ('reestimate', 'fixed').")
        if self.n_val < 50:
            raise DesignError("the validation set needs at least 50 points.")


def _hash(a) -> str:
    return hashlib.sha256(np.round(np.asarray(a, float), 12).tobytes()).hexdigest()[:12]


def _dataset(problem: Problem, Z, Y) -> ExperimentDataset:
    ds = ExperimentDataset(problem.factors, Z)
    for r in problem.responses:
        ds.add_response(r, Y[r])
    return ds


def validation_set(problem: Problem, cfg: BenchmarkConfig):
    Zv = Region.from_factors(problem.factors).sample(cfg.n_val, seed=cfg.val_seed)[0]
    return Zv, problem.truth(Zv)


def final_models(problem, cfg, Z, Y, Zv, seed, which=None) -> dict:
    """{'rsm': (pred, {}), 'hybrid': (pred, info)} trained on (Z, Y); predictions on Zv."""
    names = [f.name for f in problem.factors]
    fitter = RSMFitter(cfg.model, cfg.selection, factor_names=names)
    which = tuple(cfg.final_models if which is None else which)
    out = {}
    if "rsm" in which:
        out["rsm"] = ({r: fitter.fit(Z, Y[r]).predict(Zv) for r in problem.responses}, {})
    if "hybrid" in which:
        pred, info = {}, {}
        for r in problem.responses:
            h = fit_hybrid(Z, Y[r], names, fitter=fitter, seed=derive_seed(seed, f"hyb-{r}"), **cfg.hybrid)
            pred[r] = h.predict(Zv)
            info[f"learner_{r}"], info[f"lambda_{r}"] = h.learner_name, h.lam
        out["hybrid"] = (pred, info)
    return out


def adaptive_snapshots(problem: Problem, cfg: BenchmarkConfig, Z0, Y0, variant: str, seed: int) -> dict:
    """Run the adaptive sequence from (Z0, Y0) one run at a time up to the largest budget; return
    {budget: (Z, Y)} snapshots (each is a PREFIX of the same sequence, so all budgets share the initial design)."""
    region = Region.from_factors(problem.factors)
    Z, Y = np.array(Z0, float), {r: np.array(v, float) for r, v in Y0.items()}
    theta, snaps = {}, {}
    nmax = cfg.budgets[-1]
    while len(Z) < nmax:
        n = len(Z)
        models = {}
        for r in problem.responses:
            gp = GaussianProcess(n_restarts=cfg.gp_restarts, seed=derive_seed(seed, f"gp-{r}-{n}"))
            if variant == "fixed" and r in theta:
                gp.fit(Z, Y[r], fixed_theta=theta[r])
            else:
                gp.fit(Z, Y[r], init_theta=theta.get(r) if variant == "reestimate" else None)
            if r not in theta or variant == "reestimate":
                theta[r] = gp.theta
            models[r] = gp
        cand, _ = build_candidates(region, cfg.n_candidates, "sobol", seed=derive_seed(seed, f"cand-{n}"), existing=Z)
        sel = select_batch(cand, 1, cfg.adaptive_strategy, models=models, existing=Z, region=region,
                           n_integration=cfg.n_integration, seed=derive_seed(seed, f"sel-{n}"))
        new = problem.simulate(sel.points, make_rng(derive_seed(seed, f"noise-ad-{n}")))
        Z = np.vstack([Z, sel.points])
        Y = {r: np.append(Y[r], new[r]) for r in problem.responses}
        if len(Z) in cfg.budgets:
            snaps[len(Z)] = (Z.copy(), {r: v.copy() for r, v in Y.items()})
    return snaps


def initial_data(problem: Problem, cfg: BenchmarkConfig, seed: int, pool=None):
    """The initial n0-run I-optimal design and its simulated responses (shared by B, D, A(b), C(b) and the stop mode)."""
    sm = SeedManager(seed)
    region = Region.from_factors(problem.factors)
    if pool is None:
        pool = generate_candidates(region, "sobol", n=cfg.pool_size, seed=sm.child_seed("pool"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds0 = i_optimal(problem.factors, cfg.model, cfg.n0, candidates=pool, seed=sm.child_seed("init"),
                        n_starts=cfg.n_starts)
    Z0 = ds0.coded
    Y0 = problem.simulate(Z0, make_rng(derive_seed(seed, "noise-init")))
    return Z0, Y0, _hash(np.column_stack([Z0] + [Y0[r] for r in problem.responses]))


def run_seed(problem: Problem, seed: int, cfg: BenchmarkConfig, keep: dict | None = None) -> list:
    """All benchmark rows (one per group x budget x final model) for one (problem, seed).  If `keep` is a dict it
    receives {(group_letter_of_the_RSM_group, budget): (Z, Y)} -- the training data each design used (for inspection)."""
    k = problem.k
    p = ModelSpec(cfg.model, k).n_terms
    if cfg.n0 < p:
        raise DesignError(f"n0 = {cfg.n0} is below the {p} terms of the {cfg.model} model.")
    sm = SeedManager(seed)
    region = Region.from_factors(problem.factors)
    Zv, tv = validation_set(problem, cfg)
    val_id = _hash(Zv)
    pool = generate_candidates(region, "sobol", n=cfg.pool_size, seed=sm.child_seed("pool"))
    rows = []

    def emit(kind, suffix, design, budget, Z, Y, init_id, which=None):
        EvaluationSet(Zv, cfg.val_seed).check_disjoint(Z)               # validation data never in training
        letters = {"trad": {"rsm": "A", "hybrid": "C"}, "adaptive": {"rsm": "B", "hybrid": "D"}}[kind]
        if keep is not None:
            keep[(letters["rsm"] + suffix, budget)] = (Z.copy(), {r: v.copy() for r, v in Y.items()})
        fm = final_models(problem, cfg, Z, Y, Zv, derive_seed(seed, f"final-{kind}{suffix}-{budget}"), which)
        for model, (pred, info) in fm.items():
            rows.append({"problem": problem.name, "seed": seed, "group": letters[model] + suffix, "design": design,
                         "model": model, "budget": budget, "n_runs": len(Z),
                         "n_unique": len({tuple(np.round(r, 9)) for r in Z}), "init_id": init_id, "val_id": val_id,
                         **evaluate(tv, pred), **info})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # ---- (a) one-shot traditional designs, one independent design per budget ---------------------------------
        for name in cfg.traditional:
            for N in cfg.budgets:
                s = sm.child_seed(f"{name}-{N}")
                if name == "oneshot_i_optimal":
                    ds = i_optimal(problem.factors, cfg.model, N, candidates=pool, seed=s, n_starts=cfg.n_starts)
                elif name == "oneshot_d_optimal":
                    ds = d_optimal(problem.factors, cfg.model, N, candidates=pool, seed=s, n_starts=cfg.n_starts)
                else:
                    centers = N - (2 ** k + 2 * k)
                    if centers < 0:
                        continue                                        # CCD does not exist for this budget
                    ds = ccd(problem.factors, center_points=centers, seed=s)
                Z = ds.coded
                Y = problem.simulate(Z, make_rng(derive_seed(seed, f"noise-{name}-{N}")))
                emit("trad", SUFFIX[name], name, N, Z, Y, "n/a")
        # ---- shared initial design (B, D, A(b), C(b)) ------------------------------------------------------------
        Z0, Y0, init_id = initial_data(problem, cfg, seed, pool)
        # ---- (b) ablation: same start, ONE-SHOT response-blind I-optimal augmentation to N -----------------------
        if cfg.ablation_b:
            for N in cfg.budgets:
                aug = augment(_dataset(problem, Z0, Y0), N - cfg.n0, criterion="I", candidates=pool,
                              seed=sm.child_seed(f"aug-{N}"), n_starts=5)
                Yn = problem.simulate(aug.points, make_rng(derive_seed(seed, f"noise-aug-{N}")))
                Z = np.vstack([Z0, aug.points])
                Y = {r: np.append(Y0[r], Yn[r]) for r in problem.responses}
                emit("trad", "(b)", "augment_i_optimal", N, Z, Y, init_id)
        # ---- adaptive groups ---------------------------------------------------------------------------------------
        for variant in cfg.adaptive_variants:
            snaps = adaptive_snapshots(problem, cfg, Z0, Y0, variant, sm.child_seed(f"adaptive-{variant}"))
            for N, (Z, Y) in sorted(snaps.items()):
                which = None if variant == "reestimate" else tuple(m for m in cfg.fixed_variant_models if m in cfg.final_models)
                emit("adaptive", "" if variant == "reestimate" else "(fixed)", f"adaptive_{cfg.adaptive_strategy}_{variant}",
                     N, Z, Y, init_id, which)
    return rows


def run_benchmark(problems, cfg: BenchmarkConfig, out_csv: str | None = None, progress=None) -> pd.DataFrame:
    """Run every (problem, seed); rows are appended to `out_csv` after each (problem, seed) so that an interrupted
    run keeps its results."""
    frames = []
    for prob in ([problems] if isinstance(problems, Problem) else problems):
        for s in cfg.seeds:
            rows = run_seed(prob, s, cfg)
            frames.append(pd.DataFrame(rows))
            if out_csv:
                os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
                frames[-1].to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
            if progress:
                progress(f"{prob.name} seed {s} done")
    return pd.concat(frames, ignore_index=True)
