"""Pipeline configuration (version 1): YAML -> validated dataclasses.

Rules
-----
* every problem is collected and reported at once, with the path of the field (`active_learning.stopping.n_max: ...`);
* unknown keys are errors (protects against typos); duplicate YAML keys are errors; only safe YAML is loaded;
* defaults are the defaults of the library functions the pipeline calls (tested), so the pipeline never changes behaviour
  silently; goals, stopping rule, validation criteria and input distribution are validated by the library's own classes;
* validation never imports or runs user code (the simulator `module:function` is only checked for its form).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..active_learning import STRATEGIES, MultiResponseStopping, validate_weights
from ..core.factor import Factor
from ..design.model import ModelSpec
from ..exceptions import DesignError
from ..optimize.goals import Bounds, Fixed, Free, Maximize, Minimize, Range, Target
from ..residual import LEARNERS
from ..sensitivity.distributions import InputDistribution
from .errors import ConfigError
from .reader import Reader

CONFIG_VERSION = 1
MODELS = ("linear", "interaction", "quadratic")
REPORT_FORMATS = ("html", "xlsx")
LANGUAGES = ("en", "zh-TW")
PROTECTED_SECTIONS = ("status", "warnings", "validation", "limitations")          # can never be hidden
HIDEABLE_SECTIONS = ("data_design", "al_history", "al_stop", "rsm_summary", "coefficients_anova", "equation",
                     "diagnostics", "residual_correction", "optimization", "sensitivity", "reproducibility")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")
_CALLABLE = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)*:[A-Za-z_]\w*$")
_GOAL_KEYS = ("maximize", "minimize", "target", "tol", "min", "max", "weight", "shape")


@dataclass
class ProjectConfig:
    name: str = "project"
    seed: int | None = None
    output_dir: str = "runs"
    data_origin: str = "unspecified"        # synthetic | simulation | experiment | unspecified (shown in reports)


@dataclass
class FactorSpec:
    name: str
    low: float
    high: float
    unit: str | None = None


@dataclass
class ResponseSpec:
    name: str
    unit: str | None = None


@dataclass
class DesignConfig:
    type: str = "i_optimal"
    runs: int | None = None
    model: str = "quadratic"
    center_points: int = 1
    path: str | None = None
    n_starts: int = 20
    allow_replicates: bool = False


@dataclass
class DataConfig:
    results_csv: str | None = None


@dataclass
class SimulationConfig:
    mode: str = "manual"
    callable: str | None = None


@dataclass
class StoppingConfig:
    n_max: int | None = None
    response_min_r2: float | dict = 0.95
    aggregate_r2: float | None = None
    aggregate_method: str = "mean"
    weights: dict | None = None
    consecutive: int = 3
    n_min: int | None = None


@dataclass
class ActiveLearningConfig:
    enabled: bool = True
    strategy: str = "ivr"
    batch_size: int = 1
    stopping: StoppingConfig = field(default_factory=StoppingConfig)
    n_candidates: int = 500
    n_integration: int = 512
    min_distance: float = 0.0
    n_restarts: int = 3
    reestimate_hyperparameters: bool = True
    cv_splits: int = 5


@dataclass
class ModelingConfig:
    model: str = "quadratic"
    selection: dict | None = None
    min_r2_pred: float = 0.80
    max_lof_alpha: float | None = 0.05
    min_df_resid: int = 1


@dataclass
class ResidualConfig:
    enabled: bool = False
    learners: list = field(default_factory=lambda: ["gp", "mlp", "svr"])
    min_gain: float = 0.05
    lam: float | str = "auto"


@dataclass
class OptimizationConfig:
    enabled: bool = False
    inputs: dict = field(default_factory=dict)
    goals: dict = field(default_factory=dict)
    method: str = "slsqp"
    pareto: bool = False
    surrogate: str = "rsm"
    n_starts: int = 20
    pop_size: int = 80
    generations: int = 120


@dataclass
class SensitivityConfig:
    enabled: bool = False
    sigma: dict = field(default_factory=dict)
    specs: dict = field(default_factory=dict)
    setting: Any = "optimum"
    before: Any = "center"
    n: int = 10000
    include_residual: bool = False
    coef_dist: str = "normal"
    truncate: bool = True
    tornado: bool = True
    sobol: bool = True


@dataclass
class ReportConfig:
    formats: list = field(default_factory=lambda: ["html", "xlsx"])
    language: str = "en"
    hide_sections: list = field(default_factory=list)


@dataclass
class PipelineConfig:
    version: int
    project: ProjectConfig
    factors: list
    responses: list
    design: DesignConfig
    data: DataConfig
    simulation: SimulationConfig
    active_learning: ActiveLearningConfig
    modeling: ModelingConfig
    residual_correction: ResidualConfig
    optimization: OptimizationConfig
    sensitivity: SensitivityConfig
    report: ReportConfig
    base_dir: Path = field(default=Path("."), compare=False)

    # ------------------------------------------------------------------ helpers for the engine
    @property
    def response_names(self) -> list[str]:
        return [r.name for r in self.responses]

    def factor_objects(self) -> list[Factor]:
        return [Factor(f.name, f.low, f.high, unit=f.unit) for f in self.factors]

    def resolve_path(self, value: str) -> Path:
        """Paths in the file are relative to the folder of the configuration file."""
        p = Path(value)
        return p if p.is_absolute() else Path(self.base_dir) / p

    def input_roles(self) -> dict:
        return {n: _role_object(spec) for n, spec in self.optimization.inputs.items()}

    def response_goals(self) -> dict:
        return {r: _goal_object(spec) for r, spec in self.optimization.goals.items()}

    def spec_windows(self) -> dict:
        return {r: (s.get("min"), s.get("max")) if "target" not in s else (s["target"] - s["tol"], s["target"] + s["tol"])
                for r, s in self.sensitivity.specs.items()}

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("base_dir")
        m = d["modeling"]                                   # back to the file's nested layout
        d["modeling"] = {"model": m["model"], "selection": m["selection"],
                         "validation": {k: m[k] for k in ("min_r2_pred", "max_lof_alpha", "min_df_resid")}}
        return d

    def to_yaml(self) -> str:
        from .yamlio import dump_yaml
        return dump_yaml(self.to_dict())


# ---------------------------------------------------------------------- goals / roles
def _goal_object(spec: dict):
    """Turn a validated goal mapping into the library's goal object."""
    common = {k: spec[k] for k in ("weight", "shape") if k in spec}
    if "maximize" in spec:
        opts = spec["maximize"] if isinstance(spec["maximize"], dict) else {}
        return Maximize(**opts, **common)
    if "minimize" in spec:
        opts = spec["minimize"] if isinstance(spec["minimize"], dict) else {}
        return Minimize(**opts, **common)
    if "target" in spec:
        return Target(spec["target"], spec["tol"], **common)
    return Bounds(spec.get("min"), spec.get("max"))


def _role_object(spec: dict):
    if "fixed" in spec:
        return Fixed(spec["fixed"])
    goal = {k: v for k, v in spec.items() if k in _GOAL_KEYS}
    if "range" in spec:
        return Range(spec["range"][0], spec["range"][1], _goal_object(goal) if goal else None)
    return _goal_object(goal) if goal else Free()


def _read_goal(r: Reader) -> dict:
    """Validate the goal keys of a mapping; returns the normalised goal (empty dict if invalid)."""
    out: dict = {}
    kinds = [k for k in ("maximize", "minimize", "target") if r.has(k)] + (["bounds"] if r.has("min") or r.has("max") else [])
    for k in ("maximize", "minimize"):
        v = r.raw(k)
        if v is None:
            continue
        if v is True:
            out[k] = True
        elif isinstance(v, dict):
            sub = Reader(v, r.at(k), r.errors)
            names = ("low", "target") if k == "maximize" else ("target", "high")
            opts = {n: sub.get(n, "float") for n in names}
            sub.close()
            out[k] = {n: x for n, x in opts.items() if x is not None}
        else:
            r.error(k, "must be true or a mapping such as {low: 1, target: 2}")
    for k in ("target", "tol", "min", "max"):
        v = r.get(k, "float")
        if v is not None:
            out[k] = v
    for k in ("weight", "shape"):
        v = r.get(k, "float", lo=0, lo_open=True)
        if v is not None:
            out[k] = v
    if len(kinds) != 1:
        r.errors.append(f"{r.path}: needs exactly one of maximize / minimize / target (+tol) / min,max -- found {kinds or 'none'}")
        return {}
    if kinds == ["target"] and "tol" not in out:
        r.error("tol", "is required with target (a target is a band value +- tol, not an equality)")
        return {}
    if kinds != ["target"] and "tol" in out:
        r.error("tol", "only belongs to a target goal")
        return {}
    if kinds == ["bounds"] and ("weight" in out or "shape" in out):
        r.errors.append(f"{r.path}: weight/shape have no effect on a hard min/max bound; remove them")
        return {}
    try:
        _goal_object(out)
    except (DesignError, TypeError) as e:
        r.errors.append(f"{r.path}: {e}")
        return {}
    return out


# ---------------------------------------------------------------------- sections
def _read_named_list(root: Reader, key: str, errors: list[str]) -> list[Reader]:
    items = root.raw(key)
    if not isinstance(items, list) or not items:
        errors.append(f"{key}: is required and must be a non-empty list")
        return []
    return [Reader(item, f"{key}[{i}]", errors) for i, item in enumerate(items)]


def parse_config(data: Any, base_dir: str | Path = ".") -> PipelineConfig:
    """Validate a configuration mapping and apply the defaults.  Raises ConfigError listing all problems."""
    errors: list[str] = []
    root = Reader(data, "", errors)
    if not isinstance(data, dict):
        raise ConfigError(errors or ["<root>: the file is empty or not a mapping"])
    version = root.get("version", "int", required=True)
    if version is not None and version != CONFIG_VERSION:
        raise ConfigError([f"version: only version {CONFIG_VERSION} is supported, got {version!r}"])
    if "constraints" in data:
        errors.append("constraints: not supported by the v1.0 pipeline (the optimiser cannot enforce linear constraints, "
                      "so they would be silently ignored there)")
        root.known.append("constraints")

    # ---- project
    p = root.sub("project")
    project = ProjectConfig(p.get("name", "str", "project", required=True), p.get("seed", "int", None, lo=0),
                            p.get("output_dir", "str", "runs"),
                            p.get("data_origin", "str", "unspecified", choices=("synthetic", "simulation", "experiment", "unspecified")))
    if not _NAME.match(project.name):
        p.error("name", "may contain only letters, digits, '_' and '-' (it becomes a folder name)")
    p.close()

    # ---- factors / responses
    factors: list[FactorSpec] = []
    for r in _read_named_list(root, "factors", errors):
        name = r.get("name", "str", required=True)
        low, high = r.get("low", "float", required=True), r.get("high", "float", required=True)
        unit = r.get("unit", "str")
        r.close()
        if name is None or low is None or high is None:
            continue
        if not low < high:
            errors.append(f"{r.path}: low ({low:g}) must be smaller than high ({high:g})")
            continue
        factors.append(FactorSpec(name, low, high, unit))
    responses: list[ResponseSpec] = []
    for r in _read_named_list(root, "responses", errors):
        name, unit = r.get("name", "str", required=True), r.get("unit", "str")
        r.close()
        if name is not None:
            responses.append(ResponseSpec(name, unit))
    fnames, rnames = [f.name for f in factors], [r.name for r in responses]
    for label, names in (("factors", fnames), ("responses", rnames)):
        for n in sorted({n for n in names if names.count(n) > 1}):
            errors.append(f"{label}: name {n!r} is used more than once")
    for n in sorted(set(fnames) & set(rnames)):
        errors.append(f"responses: {n!r} is also a factor name")
    k = len(factors)

    # ---- modeling (read first: the design uses the same model by default)
    m = root.sub("modeling")
    model = m.get("model", "str", "quadratic", choices=MODELS)
    selection = None
    if m.has("selection"):
        s = m.sub("selection")
        selection = {"method": s.get("method", "str", "stepwise", choices=("stepwise", "forward", "backward")),
                     "criterion": s.get("criterion", "str", "p", choices=("p", "aicc", "bic", "aic")),
                     "alpha_in": s.get("alpha_in", "float", 0.10, lo=0, lo_open=True, hi=0.999),
                     "alpha_out": s.get("alpha_out", "float", 0.10, lo=0, lo_open=True, hi=0.999),
                     "hierarchy": s.get("hierarchy", "str", "strong", choices=("strong", "none"))}
        s.close()
    else:
        m.known.append("selection")
    v = m.sub("validation")
    modeling = ModelingConfig(model, selection, v.get("min_r2_pred", "float", 0.80, hi=1.0),
                              v.get("max_lof_alpha", "float", 0.05, lo=0, lo_open=True, hi=0.999, nullable=True),
                              v.get("min_df_resid", "int", 1, lo=0))
    v.close()
    m.close()

    # ---- design
    d = root.sub("design")
    design = DesignConfig(d.get("type", "str", "i_optimal", choices=("i_optimal", "ccd", "csv")), d.get("runs", "int", None, lo=1),
                          d.get("model", "str", model, choices=MODELS), d.get("center_points", "int", 1, lo=0),
                          d.get("path", "str"), d.get("n_starts", "int", 20, lo=1), d.get("allow_replicates", "bool", False))
    d.close()
    initial_runs = None
    measured = isinstance(data.get("data"), dict) and data["data"].get("results_csv") is not None
    if measured:
        pass                                    # measured runs replace the design: nothing to require from this section
    elif k and design.type == "i_optimal":
        p_terms = ModelSpec(design.model, k).n_terms
        if design.runs is None:
            d.error("runs", f"is required for an i_optimal design (at least {p_terms} for a {design.model} model with {k} factors)")
        elif design.runs < p_terms:
            d.error("runs", f"must be >= {p_terms}, the number of terms of a {design.model} model with {k} factors")
        initial_runs = design.runs
    elif k and design.type == "ccd":
        if design.runs is not None:
            d.error("runs", "is not used with a CCD (the number of runs is 2^k + 2k + center_points)")
        if not 2 <= k <= 8:
            d.error("type", f"a CCD needs 2 to 8 factors, got {k}")
        else:
            initial_runs = 2 ** k + 2 * k + design.center_points
    elif design.type == "csv" and design.path is None:
        d.error("path", "is required for design.type = csv")

    # ---- data / simulation
    dd = root.sub("data")
    data_cfg = DataConfig(dd.get("results_csv", "str"))
    dd.close()
    s = root.sub("simulation")
    sim = SimulationConfig(s.get("mode", "str", "manual", choices=("manual", "callable")), s.get("callable", "str"))
    s.close()
    if sim.mode == "callable" and sim.callable is None:
        s.error("callable", "is required when mode = callable (form: 'module:function')")
    if sim.callable is not None and not _CALLABLE.match(sim.callable):
        s.error("callable", f"must have the form 'module:function', got {sim.callable!r}")
    if sim.mode == "manual" and sim.callable is not None:
        s.error("callable", "is only used with mode = callable")

    # ---- active learning
    a = root.sub("active_learning")
    enabled = a.get("enabled", "bool", True)
    st = a.sub("stopping")
    thr = st.raw("response_min_r2", 0.95)
    if isinstance(thr, dict):
        t = Reader(thr, st.at("response_min_r2"), errors)
        thr = {n: t.get(n, "float", 0.95, hi=1.0) for n in rnames}
        t.close()
    else:
        thr = st.get("response_min_r2", "float", 0.95, hi=1.0)
    weights = st.raw("weights")
    if weights is not None:
        w = Reader(weights, st.at("weights"), errors)
        weights = {n: w.get(n, "float", None, required=True, lo=0) for n in rnames}
        w.close()
    stopping = StoppingConfig(st.get("n_max", "int", None, lo=1), thr, st.get("aggregate_r2", "float", None, hi=1.0, nullable=True),
                              st.get("aggregate_method", "str", "mean", choices=("mean", "weighted_mean")), weights,
                              st.get("consecutive", "int", 3, lo=1), st.get("n_min", "int", None, lo=0, nullable=True))
    st.close()
    al = ActiveLearningConfig(
        enabled, a.get("strategy", "str", "ivr", choices=STRATEGIES), a.get("batch_size", "int", 1, lo=1), stopping,
        a.get("n_candidates", "int", 500, lo=10), a.get("n_integration", "int", 512, lo=16),
        a.get("min_distance", "float", 0.0, lo=0), a.get("n_restarts", "int", 3, lo=0),
        a.get("reestimate_hyperparameters", "bool", True), a.get("cv_splits", "int", 5, lo=2))
    a.close()
    if enabled:
        if stopping.n_max is None:
            st.error("n_max", "is required when active learning is enabled (no default: it is your simulation budget)")
        else:
            if initial_runs is not None and stopping.n_max < initial_runs:
                st.error("n_max", f"({stopping.n_max}) is smaller than the initial design ({initial_runs} runs)")
            if not (stopping.weights is not None and any(x is None for x in stopping.weights.values())):
                try:
                    rule = MultiResponseStopping(stopping.n_max, stopping.response_min_r2, stopping.aggregate_r2,
                                                 stopping.aggregate_method, stopping.weights, stopping.consecutive,
                                                 stopping.n_min, al.batch_size)
                    if k and rule.n_min_for(k) > stopping.n_max:
                        errors.append(f"{st.path}: N_min = {rule.n_min_for(k)} exceeds n_max = {stopping.n_max}")
                    # the library checks the weights only at the first stopping check -- after simulations were run;
                    # check them now with the library's own validator
                    if stopping.aggregate_method == "weighted_mean" and stopping.weights is not None:
                        validate_weights(stopping.weights, rnames)
                except DesignError as e:
                    errors.append(f"{st.path}: {e}")
        if stopping.weights is not None and stopping.aggregate_method != "weighted_mean":
            st.error("weights", "is only used with aggregate_method = weighted_mean")

    # ---- residual correction
    rc = root.sub("residual_correction")
    learners = rc.raw("learners", ["gp", "mlp", "svr"])
    if not isinstance(learners, list) or not learners or not all(x in LEARNERS for x in learners):
        rc.error("learners", f"must be a non-empty list of {sorted(LEARNERS)}, got {learners!r}")
        learners = ["gp", "mlp", "svr"]
    lam = rc.raw("lam", "auto")
    if lam != "auto":
        lam = rc.get("lam", "float", "auto", lo=0, hi=1)
    residual = ResidualConfig(rc.get("enabled", "bool", False), list(learners), rc.get("min_gain", "float", 0.05, lo=0), lam)
    rc.close()

    # ---- optimisation
    o = root.sub("optimization")
    opt_on = o.get("enabled", "bool", root.has("optimization"))
    inputs: dict = {}
    raw_in = o.sub("inputs")
    for name in list(raw_in.data):
        raw_in.known.append(name)
        if name not in fnames:
            raw_in.error(name, f"is not a factor; factors: {fnames}")
            continue
        f = factors[fnames.index(name)]
        r = raw_in.sub(name)
        spec: dict = {}
        if r.has("fixed"):
            val = r.get("fixed", "float")
            if val is not None and not f.low <= val <= f.high:
                r.error("fixed", f"{val:g} lies outside the factor range [{f.low:g}, {f.high:g}]")
            elif val is not None:
                spec = {"fixed": val}
            r.close()
        else:
            rng = r.raw("range")
            has_goal = any(r.has(key) for key in _GOAL_KEYS)
            if has_goal:
                spec = _read_goal(r)
            if rng is not None:
                if (not isinstance(rng, list) or len(rng) != 2 or
                        not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in rng) or
                        not f.low <= rng[0] < rng[1] <= f.high):
                    r.error("range", f"must be [low, high] inside [{f.low:g}, {f.high:g}], got {rng!r}")
                else:
                    spec["range"] = [float(rng[0]), float(rng[1])]
            elif not has_goal and not r.data:
                spec = {}
            r.close()
        inputs[name] = spec
    goals: dict = {}
    raw_goals = o.sub("goals")
    for name in list(raw_goals.data):
        raw_goals.known.append(name)
        if name not in rnames:
            raw_goals.error(name, f"is not a response; responses: {rnames}")
            continue
        r = raw_goals.sub(name)
        g = _read_goal(r)
        r.close()
        if g:
            goals[name] = g
    optimization = OptimizationConfig(
        opt_on, inputs, goals, o.get("method", "str", "slsqp", choices=("slsqp", "ga")), o.get("pareto", "bool", False),
        o.get("surrogate", "str", "rsm", choices=("rsm", "hybrid")), o.get("n_starts", "int", 20, lo=2),
        o.get("pop_size", "int", 80, lo=8), o.get("generations", "int", 120, lo=1))
    o.close()
    if opt_on:
        objectives = [g for g in goals.values() if set(g) & {"maximize", "minimize", "target"}]
        objectives += [s_ for s_ in inputs.values() if set(s_) & {"maximize", "minimize", "target"}]
        any_goal = bool(goals) or any(set(s_) & {"maximize", "minimize", "target", "min", "max"} for s_ in inputs.values())
        if not any_goal and not raw_goals.data:
            errors.append("optimization: needs at least one goal (on a response or on an input)")
        if optimization.pareto and len(objectives) < 2:
            o.error("pareto", "needs at least two maximize / minimize / target goals")
    if optimization.surrogate == "hybrid" and not residual.enabled:
        o.error("surrogate", "'hybrid' needs residual_correction.enabled = true")

    # ---- sensitivity
    z = root.sub("sensitivity")
    sens_on = z.get("enabled", "bool", root.has("sensitivity"))
    sg = z.sub("sigma")
    sigma = {}
    for name in list(sg.data):
        sg.known.append(name)
        if name not in fnames:
            sg.error(name, f"is not a factor; factors: {fnames}")
            continue
        val = sg.get(name, "float", None, lo=0)
        if val is not None:
            sigma[name] = val
    sp = z.sub("specs")
    specs = {}
    for name in list(sp.data):
        sp.known.append(name)
        if name not in rnames:
            sp.error(name, f"is not a response; responses: {rnames}")
            continue
        r = sp.sub(name)
        g = _read_goal(r)
        r.close()
        if g and set(g) & {"maximize", "minimize"}:
            errors.append(f"{r.path}: a specification is a window: use min / max or target + tol")
        elif g:
            specs[name] = {key: g[key] for key in ("min", "max", "target", "tol") if key in g}

    def read_setting(key: str, default: str, allowed: tuple) -> Any:
        val = z.raw(key, default)
        if isinstance(val, str):
            if val not in allowed:
                z.error(key, f"must be one of {list(allowed)} or a mapping of all factors, got {val!r}")
                return default
            return val
        r = Reader(val, z.at(key), errors)
        out = {f.name: r.get(f.name, "float", None, required=True, lo=f.low, hi=f.high) for f in factors}
        r.close()
        return out

    sensitivity = SensitivityConfig(
        sens_on, sigma, specs, read_setting("setting", "optimum" if opt_on else "center", ("optimum", "center")),
        read_setting("before", "center", ("center",)), z.get("n", "int", 10000, lo=100),
        z.get("include_residual", "bool", False), z.get("coef_dist", "str", "normal", choices=("normal", "t")),
        z.get("truncate", "bool", True), z.get("tornado", "bool", True), z.get("sobol", "bool", True))
    z.close()
    if sens_on:
        if not sigma or not any(x > 0 for x in sigma.values()):
            z.error("sigma", "needs a standard deviation > 0 for at least one factor")
        if sensitivity.setting == "optimum" and not opt_on:
            z.error("setting", "'optimum' needs the optimization section")
        if factors and sigma:
            try:
                InputDistribution([Factor(f.name, f.low, f.high) for f in factors], sigma)
            except DesignError as e:
                errors.append(f"{z.path}.sigma: {e}")

    # ---- report
    rp = root.sub("report")
    formats = rp.raw("formats", ["html", "xlsx"])
    if not isinstance(formats, list) or not formats or not all(x in REPORT_FORMATS for x in formats):
        rp.error("formats", f"must be a non-empty list of {list(REPORT_FORMATS)}, got {formats!r}")
        formats = ["html", "xlsx"]
    hide = rp.raw("hide_sections", [])
    if not isinstance(hide, list):
        rp.error("hide_sections", "must be a list")
        hide = []
    for sec in hide:
        if sec in PROTECTED_SECTIONS:
            rp.error("hide_sections", f"'{sec}' cannot be hidden (warnings, status, validation and limitations are always shown)")
        elif sec not in HIDEABLE_SECTIONS:
            rp.error("hide_sections", f"unknown section {sec!r}; hideable: {list(HIDEABLE_SECTIONS)}")
    report = ReportConfig(list(formats), rp.get("language", "str", "en", choices=LANGUAGES), list(hide))
    rp.close()

    root.close()
    if errors:
        raise ConfigError(errors)
    return PipelineConfig(CONFIG_VERSION, project, factors, responses, design, data_cfg, sim, al, modeling, residual,
                          optimization, sensitivity, report, Path(base_dir))


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML configuration file (needs the optional extra `pipeline`: PyYAML)."""
    from .yamlio import read_yaml
    path = Path(path)
    if not path.is_file():
        raise ConfigError([f"<file>: {path} does not exist"])
    return parse_config(read_yaml(path), base_dir=path.parent)
