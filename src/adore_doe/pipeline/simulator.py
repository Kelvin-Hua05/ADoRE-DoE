"""The automatic mode's simulator: `f(points: DataFrame of actual factor values) -> DataFrame or dict of responses`."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .errors import DataError


def load_simulator(spec: str, search_dir):
    """Import `module:function`.  The configuration's folder is searched first; sys.path is restored afterwards."""
    module_name, func_name = spec.split(":")
    added = str(Path(search_dir).resolve())
    sys.path.insert(0, added)
    try:
        importlib.invalidate_caches()
        func = getattr(importlib.import_module(module_name), func_name)
    except (ImportError, AttributeError) as e:
        raise DataError([f"simulator {spec!r} cannot be loaded: {e}"]) from e
    finally:
        sys.path.remove(added)
    if not callable(func):
        raise DataError([f"simulator {spec!r} is not a function"])
    return func


def simulate(func, points: pd.DataFrame, responses) -> pd.DataFrame:
    """Call the simulator and check its answer: every response, one finite value per point, same order."""
    out = func(points.copy())
    try:
        out = pd.DataFrame(out)
    except (ValueError, TypeError) as e:
        raise DataError([f"the simulator must return a table or a dict of lists: {e}"]) from e
    errors = []
    missing = [r for r in responses if r not in out.columns]
    if missing:
        errors.append(f"the simulator did not return response(s) {missing}")
    if len(out) != len(points):
        errors.append(f"the simulator returned {len(out)} rows for {len(points)} points")
    if not errors:
        for r in responses:
            v = pd.to_numeric(out[r], errors="coerce").to_numpy(float)
            if not np.all(np.isfinite(v)):
                errors.append(f"the simulator returned missing or non-finite values for {r!r}")
    if errors:
        raise DataError(errors)
    result = points.reset_index(drop=True).copy()
    for r in responses:
        result[r] = pd.to_numeric(out[r]).to_numpy(float)
    return result
