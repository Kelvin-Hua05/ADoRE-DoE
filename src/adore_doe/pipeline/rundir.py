"""Run directory: configuration snapshot, environment record, state (for resuming), warnings, data hashes and log.

    <output_dir>/<project>/<run_id>/
        config.snapshot.yaml   environment.json   state.json   log.txt
        data/   rounds/round_001/   results/   report/
State changes are validated, written atomically (temporary file + rename) and appended to a history.  Warnings are kept in
state.json (identical ones are counted, never dropped).  Opening a run verifies the configuration snapshot (it must not
have been edited) and records a warning if Python or package versions changed since the run was created.
"""
from __future__ import annotations

import json
import os
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from ..core.seed import resolve_seed
from .config import PipelineConfig, parse_config
from .environment import environment_differences, environment_info, sha256_file
from .errors import RunError

SCHEMA_VERSION = 1
STAGES = ("setup", "design", "active_learning", "modeling", "residual_correction", "optimization", "sensitivity", "report")
TRANSITIONS = {
    "created": {"running", "failed"},
    "running": {"running", "waiting_for_results", "stopped", "failed", "completed"},
    "waiting_for_results": {"running", "failed"},
    "failed": {"running"},                      # may be resumed after the cause was fixed
    "stopped": set(),                           # deliberate stop (e.g. validation failed): start a new run
    "completed": set(),
}
_SNAPSHOT = "config.snapshot.yaml"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


def _write_json(path: Path, data) -> None:
    _write_atomic(path, json.dumps(data, indent=2, ensure_ascii=False))


class RunDirectory:
    def __init__(self, path: Path, config: PipelineConfig, state: dict):
        self.path, self.config, self.state = path, config, state

    # ------------------------------------------------------------------ create / open
    @classmethod
    def create(cls, config: PipelineConfig, run_id: str | None = None) -> "RunDirectory":
        """New run directory under <output_dir>/<project>/ (relative to the configuration file's folder)."""
        root = config.resolve_path(config.project.output_dir) / config.project.name
        root.mkdir(parents=True, exist_ok=True)
        base = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
        for i in range(1, 1000):
            path = root / (base if i == 1 else f"{base}-{i}")
            try:
                path.mkdir()
                break
            except FileExistsError:
                if run_id:
                    raise RunError(f"run directory {path} already exists") from None
        else:
            raise RunError(f"could not create a new run directory in {root}")
        for sub in ("data", "rounds", "results", "report"):
            (path / sub).mkdir()
        seed = resolve_seed(config.project.seed)
        _write_atomic(path / _SNAPSHOT, config.to_yaml())
        _write_json(path / "environment.json", environment_info())
        state = {"schema_version": SCHEMA_VERSION, "run_id": path.name, "project": config.project.name, "status": "created",
                 "stage": "setup", "round": 0, "reason": None, "seed": int(seed), "seed_from_config": config.project.seed is not None,
                 "created": _now(), "updated": _now(), "config_dir": str(Path(config.base_dir).resolve()),
                 "config_sha256": sha256_file(path / _SNAPSHOT), "files": {}, "warnings": [], "history": []}
        run = cls(path, config, state)
        run._save()
        run.log(f"created run {path.name} (seed {seed})")
        return run

    @classmethod
    def open(cls, path: str | Path) -> "RunDirectory":
        path = Path(path)
        if not (path / "state.json").is_file() or not (path / _SNAPSHOT).is_file():
            raise RunError(f"{path} is not a run directory (state.json / {_SNAPSHOT} missing)")
        try:
            state = json.loads((path / "state.json").read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise RunError(f"state.json is damaged: {e}") from None
        if state.get("schema_version") != SCHEMA_VERSION:
            raise RunError(f"unsupported state schema version {state.get('schema_version')!r}")
        if sha256_file(path / _SNAPSHOT) != state["config_sha256"]:
            raise RunError(f"{_SNAPSHOT} was modified after the run was created; start a new run with the new configuration")
        from .yamlio import read_yaml
        config = parse_config(read_yaml(path / _SNAPSHOT), base_dir=state["config_dir"])
        run = cls(path, config, state)
        diff = environment_differences(json.loads((path / "environment.json").read_text(encoding="utf-8")), environment_info())
        if diff:
            run.add_warning("environment_changed", "versions differ from the ones the run was created with: " + "; ".join(diff))
        return run

    # ------------------------------------------------------------------ state
    @property
    def status(self) -> str:
        return self.state["status"]

    @property
    def seed(self) -> int:
        return self.state["seed"]

    def _save(self) -> None:
        self.state["updated"] = _now()
        _write_json(self.path / "state.json", self.state)

    def ensure_resumable(self) -> None:
        if not TRANSITIONS[self.status]:
            raise RunError(f"run {self.state['run_id']} is '{self.status}' ({self.state['reason'] or 'no further steps'}) "
                           f"and cannot be resumed; start a new run")

    def set_state(self, status: str, stage: str | None = None, *, round_no: int | None = None, reason: str | None = None) -> None:
        if status not in TRANSITIONS:
            raise RunError(f"unknown status {status!r}")
        if status not in TRANSITIONS[self.status] and status != self.status:
            raise RunError(f"a run cannot go from '{self.status}' to '{status}'")
        if status == self.status and status in ("stopped", "completed"):
            raise RunError(f"the run is already '{status}'")
        if stage is not None and stage not in STAGES:
            raise RunError(f"unknown stage {stage!r}; stages: {STAGES}")
        if status in ("stopped", "failed") and not reason:
            raise RunError(f"status '{status}' needs a reason")
        self.state["status"] = status
        if stage is not None:
            self.state["stage"] = stage
        if round_no is not None:
            self.state["round"] = int(round_no)
        self.state["reason"] = reason
        self.state["history"].append({"time": _now(), "status": status, "stage": self.state["stage"],
                                      "round": self.state["round"], "reason": reason})
        self._save()
        self.log(f"status={status} stage={self.state['stage']} round={self.state['round']}" + (f" reason={reason}" if reason else ""))

    # ------------------------------------------------------------------ warnings / log
    def add_warning(self, code: str, message: str, stage: str | None = None) -> None:
        stage = stage or self.state["stage"]
        for w in self.state["warnings"]:
            if (w["stage"], w["code"], w["message"]) == (stage, code, message):
                w["count"] += 1
                break
        else:
            self.state["warnings"].append({"time": _now(), "stage": stage, "code": code, "message": message, "count": 1})
            self.log(f"WARNING [{stage}] {code}: {message}")
        self._save()

    @contextmanager
    def capture_warnings(self, stage: str):
        """Record every Python warning raised inside the block in state.json, then re-emit it (nothing is hidden).
        The warnings are recorded even if the block raises."""
        caught: list = []
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                yield
        finally:                                  # outside catch_warnings, also when the block raised
            for w in caught:                      # record all of them first ...
                self.add_warning(w.category.__name__, str(w.message), stage)
            for w in caught:                      # ... then show them again
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)

    def log(self, message: str) -> None:
        with open(self.path / "log.txt", "a", encoding="utf-8") as fh:
            fh.write(f"{_now()}  {message}\n")

    # ------------------------------------------------------------------ files
    def round_dir(self, round_no: int) -> Path:
        p = self.path / "rounds" / f"round_{int(round_no):03d}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _relative(self, path) -> str:
        p = Path(path).resolve()
        try:
            return p.relative_to(self.path.resolve()).as_posix()
        except ValueError:
            raise RunError(f"{p} is not inside the run directory") from None

    def record_file(self, path) -> None:
        """Remember the hash of a file the pipeline wrote (and nobody is supposed to edit)."""
        rel = self._relative(path)                       # check the location before touching the file
        self.state["files"][rel] = sha256_file(path)
        self._save()

    def changed_files(self) -> list[str]:
        out = []
        for rel, digest in self.state["files"].items():
            p = self.path / rel
            if not p.is_file():
                out.append(f"{rel}: missing")
            elif sha256_file(p) != digest:
                out.append(f"{rel}: modified")
        return out
