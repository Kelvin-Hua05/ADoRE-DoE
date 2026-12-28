"""CSV input / output of the pipeline (ExperimentDataset column format, actual units).

* `next_runs.csv` is written for YOU to fill in: the usual dataset columns (StdOrder, RunOrder, PointType, Source, Stage,
  factors) plus empty response columns, without the metadata comment line (spreadsheet programs corrupt it), UTF-8 with BOM.
* Files you provide may be ExperimentDataset.to_csv output (the metadata line is skipped) or plain tables with the factor
  columns (and response columns for measured data).
* Missing, non-numeric or out-of-range values are errors that name the row and column.  Nothing is ever imputed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..core.dataset import ExperimentDataset
from .errors import DataError

_META = "# adore_doe-dataset "
_BOOK = ("StdOrder", "RunOrder", "PointType", "Source", "Stage")


def _read_table(path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise DataError([f"{path}: file does not exist"])
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise DataError([f"{path.name}: not UTF-8. In Excel choose 'CSV UTF-8 (comma delimited)' when saving."]) from None
    skip = 1 if text.startswith(_META) else 0
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", skiprows=skip, dtype=str, keep_default_na=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        raise DataError([f"{path.name}: cannot be read as CSV ({e})"]) from None
    df.columns = [str(c).strip() for c in df.columns]
    if len(df) == 0:
        raise DataError([f"{path.name}: has no data rows"])
    return df


def _require(df, columns, path) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        hint = " (only one column was found: is the separator a comma?)" if df.shape[1] == 1 else ""
        raise DataError([f"{Path(path).name}: missing column(s) {missing}; found {list(df.columns)}{hint}"])


def _numbers(df, column, errors, label) -> np.ndarray:
    out = np.full(len(df), np.nan)
    for i, raw in enumerate(df[column].astype(str).str.strip()):
        where = f"{label}: row {i + 2}, column '{column}'"        # +2: header line, 1-based
        if raw == "":
            errors.append(f"{where}: value is missing")
            continue
        try:
            v = float(raw)
        except ValueError:
            errors.append(f"{where}: {raw!r} is not a number")
            continue
        if not np.isfinite(v):
            errors.append(f"{where}: {raw!r} is not a finite number")
            continue
        out[i] = v
    return out


def _factor_matrix(df, factors, errors, label) -> np.ndarray:
    X = np.column_stack([_numbers(df, f.name, errors, label) for f in factors])
    for j, f in enumerate(factors):
        tol = 1e-9 * (f.high - f.low)
        for i in np.flatnonzero((X[:, j] < f.low - tol) | (X[:, j] > f.high + tol)):
            errors.append(f"{label}: row {i + 2}, column '{f.name}': {X[i, j]:g} is outside the range [{f.low:g}, {f.high:g}]")
    return X


def _coded(X, factors) -> np.ndarray:
    return np.column_stack([factors[j].to_coded(X[:, j]) for j in range(len(factors))])


def read_design_csv(path, factors) -> np.ndarray:
    """Points still to be simulated (design.type = csv).  Returns CODED points."""
    df = _read_table(path)
    _require(df, [f.name for f in factors], path)
    errors: list[str] = []
    X = _factor_matrix(df, factors, errors, Path(path).name)
    extra = [c for c in df.columns if c not in _BOOK and c not in {f.name for f in factors} and not c.endswith("[coded]")]
    filled = [c for c in extra if (df[c].str.strip() != "").any()]
    if filled:
        errors.append(f"{Path(path).name}: column(s) {filled} contain values; a design file holds factors only "
                      f"(measured data belongs in data.results_csv)")
    if errors:
        raise DataError(errors)
    return _coded(X, factors)


def read_measured_csv(path, factors, responses) -> ExperimentDataset:
    """Already simulated runs (data.results_csv): every factor and response value must be present."""
    df = _read_table(path)
    _require(df, [f.name for f in factors] + list(responses), path)
    errors: list[str] = []
    name = Path(path).name
    X = _factor_matrix(df, factors, errors, name)
    Y = {r: _numbers(df, r, errors, name) for r in responses}
    if errors:
        raise DataError(errors)
    source = df["Source"].to_numpy(dtype=object) if "Source" in df.columns else None
    ds = ExperimentDataset(factors, _coded(X, factors), source=source)
    for r in responses:
        ds.add_response(r, Y[r])
    return ds


def proposed_table(factors, responses, coded, *, round_no: int, point_type: str, source: str) -> pd.DataFrame:
    """The table of runs to be simulated (responses empty); factor values written with 10 significant digits."""
    coded = np.atleast_2d(np.asarray(coded, float))
    n = len(coded)
    data = {"StdOrder": np.arange(1, n + 1), "RunOrder": np.arange(1, n + 1), "PointType": [point_type] * n,
            "Source": [source] * n, "Stage": [round_no] * n}
    for j, f in enumerate(factors):
        data[f.name] = [float(f"{v:.10g}") for v in np.clip(f.from_coded(coded[:, j]), f.low, f.high)]
    for r in responses:
        data[r] = [""] * n
    return pd.DataFrame(data)


def has_filled_values(path, responses) -> bool:
    df = _read_table(path)
    return any((df[r].str.strip() != "").any() for r in responses if r in df.columns)


def write_table(path, df: pd.DataFrame, responses=(), *, protect: bool = False) -> Path:
    """Write a CSV (UTF-8 with BOM).  With `protect`, never overwrite a file in which responses were already filled in."""
    path = Path(path)
    if protect and path.exists() and has_filled_values(path, responses):
        raise DataError([f"{path.name}: already contains filled-in results; it is not overwritten"])
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def read_filled_runs(filled_path, proposed_path, factors, responses) -> pd.DataFrame:
    """Read the file you filled in and check it against what was proposed.  Returns factors + responses, in the
    proposed order (rows are matched by StdOrder, so re-sorting in a spreadsheet is fine)."""
    filled, prop = _read_table(filled_path), _read_table(proposed_path)
    name = Path(filled_path).name
    _require(filled, ["StdOrder"] + [f.name for f in factors] + list(responses), filled_path)
    errors: list[str] = []
    ids = _numbers(filled, "StdOrder", errors, name)
    want = prop["StdOrder"].astype(float).to_numpy()
    if errors or sorted(ids) != sorted(want):
        raise DataError(errors + [f"{name}: StdOrder must contain exactly {want.astype(int).tolist()} "
                                  f"(no rows added, removed or duplicated)"])
    filled = filled.iloc[np.argsort(ids, kind="stable")].reset_index(drop=True)
    prop = prop.iloc[np.argsort(want, kind="stable")].reset_index(drop=True)
    X = _factor_matrix(filled, factors, errors, name)
    for j, f in enumerate(factors):
        p = prop[f.name].astype(float).to_numpy()
        for i in np.flatnonzero(np.abs(X[:, j] - p) > 1e-6 * (f.high - f.low)):
            errors.append(f"{name}: StdOrder {i + 1}, column '{f.name}': {X[i, j]:g} differs from the proposed value "
                          f"{p[i]:g}; do not edit factor values")
    Y = {r: _numbers(filled, r, errors, name) for r in responses}
    if errors:
        raise DataError(errors)
    out = pd.DataFrame({f.name: prop[f.name].astype(float) for f in factors})
    for r in responses:
        out[r] = Y[r]
    return out
