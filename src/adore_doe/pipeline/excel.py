"""Excel (.xlsx) report of a run directory: the same stored results as the HTML report, as tables.

Needs openpyxl (pip install 'adore-doe[report]').  Status, warnings, limitations and validation sheets are always
written; `report.hide_sections` removes the others.  Numbers stay numbers; every text cell is stored as TEXT, so a name
beginning with '=' can never become a formula.  No charts (they are in the HTML report).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LANGUAGES
from .errors import RunError
from .report import _Report
from .report_text import WARNING_ZH
from .rundir import RunDirectory

_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _openpyxl():
    try:
        import openpyxl
    except ImportError as e:
        raise ImportError("The Excel report needs openpyxl: pip install 'adore-doe[report]'") from e
    return openpyxl


def _cell(value):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return _ILLEGAL.sub(" ", str(value))[:32000]


class _Book:
    def __init__(self, openpyxl):
        self.wb = openpyxl.Workbook()
        self.wb.remove(self.wb.active)
        self.bold = openpyxl.styles.Font(bold=True)

    def sheet(self, title: str):
        title = re.sub(r"[\[\]:*?/\\]", " ", title)[:31]
        name, i = title, 2
        while name in self.wb.sheetnames:
            name, i = f"{title[:28]} {i}", i + 1
        return self.wb.create_sheet(name)

    def table(self, ws, header, rows, heading: str | None = None):
        """Append a block (optional heading, header row, data rows, one empty row)."""
        if ws.max_row > 1 or ws["A1"].value is not None:
            ws.append([])
        if heading:
            self._row(ws, [heading], bold=True)
        self._row(ws, list(header), bold=True)
        for r in rows:
            self._row(ws, list(r))

    def _row(self, ws, values, bold=False):
        ws.append([_cell(v) for v in values])
        for c in ws[ws.max_row]:
            if isinstance(c.value, str):
                c.data_type = "s"                      # never interpret text as a formula
            if bold:
                c.font = self.bold

    def frame(self, ws, df: pd.DataFrame, heading: str | None = None):
        self.table(ws, df.columns, df.astype(object).where(pd.notna(df), None).itertuples(index=False, name=None), heading)

    def finish(self):
        for ws in self.wb.worksheets:
            ws.freeze_panes = "A2"
            for column in ws.columns:
                width = max((len(str(c.value)) for c in column if c.value is not None), default=8)
                ws.column_dimensions[column[0].column_letter].width = min(max(width + 2, 10), 70)


def generate_excel(run_dir, language: str | None = None) -> Path:
    """Write <run_dir>/report/report.xlsx for a run in any state and return its path."""
    openpyxl = _openpyxl()
    run = RunDirectory.open(run_dir)
    language = language or run.config.report.language
    if language not in LANGUAGES:
        raise RunError(f"language must be one of {list(LANGUAGES)}")
    rep = _Report(run, language)
    t, st, cfg = rep.t, run.state, run.config
    hidden = set(cfg.report.hide_sections)                       # protected sections can never be listed here
    book = _Book(openpyxl)

    # ---- always present
    ws = book.sheet(t["status"])
    al, opt = rep.json("al_stop.json"), rep.json("optimization.json")
    rows = [(t["status"], t["st_" + st["status"]]), (t["reason"], st["reason"]), (t["runs"], 0 if rep.data is None else len(rep.data)),
            ("data_origin", t[cfg.project.data_origin])]
    if al:
        rows.append(("Active Learning", t["target_met" if al["target_met"] else "target_not_met"]))
    if opt:
        rows.append((t["optimization"], t["opt_feasible" if opt["feasible"] else "opt_infeasible"]))
    book.table(ws, ["item", "value"], rows)

    ws = book.sheet(t["warnings"])
    if not st["warnings"]:
        book.table(ws, [t["message"]], [(t["no_warnings"],)])
    elif language == "zh-TW":
        book.table(ws, [t["stage"], t["code"], t["count"], t["summary"], t["original"]],
                   [(w["stage"], w["code"], w["count"], WARNING_ZH.get(w["code"], "（無中文摘要，見原文）"), w["message"]) for w in st["warnings"]])
    else:
        book.table(ws, [t["stage"], t["code"], t["count"], t["message"]],
                   [(w["stage"], w["code"], w["count"], w["message"]) for w in st["warnings"]])

    book.table(book.sheet(t["limitations"]), [t["limitations"]], [(x,) for x in rep.limitation_items()])
    ws = book.sheet(t["validation"])
    v = rep.csv("validation.csv")
    book.frame(ws, v) if v is not None else book.table(ws, [t["validation"]], [(t["not_reached"],)])

    # ---- the other sections (only those that exist and are not hidden)
    def want(name):
        return name not in hidden

    if want("data_design") and rep.data is not None:
        ws = book.sheet(t["data_design"])
        book.table(ws, ["factor", "low", "high", "unit"], [(f.name, f.low, f.high, f.unit) for f in rep.factors])
        book.frame(ws, rep.data)
    if want("al_history") and rep.csv("al_history.csv") is not None:
        book.frame(book.sheet(t["al_history"]), rep.csv("al_history.csv"))
    if want("al_stop") and al:
        book.table(book.sheet(t["al_stop"]), ["item", "value"],
                   [("reason", al["reason"]), ("", t.get("r_" + al["reason"], t["r_other"])), ("target_met", al["target_met"]),
                    (t["runs"], al["n_runs"]), (t["original"], al.get("message"))])
    stats = rep.json("fit_statistics.json")
    if want("rsm_summary") and stats:
        keys = list(next(iter(stats.values())))
        book.table(book.sheet(t["rsm_summary"]), ["response"] + keys, [[r] + [stats[r][k] for k in keys] for r in stats])
    if want("coefficients_anova") and rep.stem("coefficients", 0) is not None:
        ws = book.sheet(t["coefficients_anova"])
        for i, r in enumerate(rep.responses):
            coef, anova = rep.stem("coefficients", i), rep.stem("anova", i)
            if coef is not None:
                book.frame(ws, coef, heading=r)
                book.frame(ws, anova, heading=f"{r} - ANOVA")
    eq = rep.json("equations.json")
    if want("equation") and eq:
        book.table(book.sheet(t["equation"]), ["response", t["actual_units"], t["coded_units"]],
                   [(r, x["actual"], x["coded"]) for r, x in eq.items()])
    advice = rep.json("transform_recommendations.json")
    if want("diagnostics") and advice:
        book.table(book.sheet(t["diagnostics"]), ["response", t["code"], t["original"]],
                   [(r, x["code"], x["message"]) for r, items in advice.items() for x in items])
    residual = rep.json("residual_summary.json")
    if want("residual_correction") and residual:
        book.table(book.sheet(t["residual_correction"]), ["response", "learner", "lambda", "corrected", "OOF RMSE (RSM)"],
                   [(r, x["learner"], x["lambda"], x["corrected"], x["rmse_oof_rsm"]) for r, x in residual.items()])
    if want("optimization") and opt:
        ws = book.sheet(t["optimization"])
        book.frame(ws, rep.csv("optimization.csv"))
        book.table(ws, ["item", "value"], [("method", opt["method"]), ("surrogate", opt["surrogate"]), ("feasible", opt["feasible"]),
                                           ("composite D", opt["D"])])
        if rep.csv("pareto.csv") is not None:
            book.frame(book.sheet(t["pareto"]), rep.csv("pareto.csv"))
    info = rep.json("sensitivity.json")
    if want("sensitivity") and info:
        ws = book.sheet(t["sensitivity"])
        book.frame(ws, rep.csv("monte_carlo.csv"), heading=t["mc"])
        if info["specifications"]:
            book.table(ws, ["setting", t["joint"]], list(info["probability_all_specs"].items()))
        book.frame(ws, rep.csv("uncertainty_decomposition.csv"), heading=t["decomp"])
        for name, key in (("tornado.csv", "Tornado"), ("sobol.csv", "Sobol")):
            if rep.csv(name) is not None:
                book.frame(book.sheet(key), rep.csv(name))
    if want("reproducibility"):
        env = json.loads((run.path / "environment.json").read_text(encoding="utf-8"))
        ws = book.sheet(t["reproducibility"])
        book.table(ws, ["item", "value"], [("run_id", st["run_id"]), (t["seed"], st["seed"]), ("python", env["python"]),
                                           ("platform", env["platform"])] + [(k, x) for k, x in env["packages"].items() if x])
        book.table(ws, ["file", "SHA-256"], st["files"].items(), heading=t["files"])
        book.table(ws, ["time", "status", "stage", "round", "reason"],
                   [(h["time"], h["status"], h["stage"], h["round"], h["reason"]) for h in st["history"]], heading=t["history"])
        snapshot = (run.path / "config.snapshot.yaml").read_text(encoding="utf-8")
        book.table(ws, [t["config"]], [(line,) for line in snapshot.splitlines()])

    book.finish()
    path = run.path / "report" / "report.xlsx"
    tmp = path.with_name("report.tmp.xlsx")
    try:
        book.wb.save(tmp)
        os.replace(tmp, path)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise RunError(f"cannot write {path} ({e.strerror or e}); close the file in Excel and run "
                       f"`adore-doe report` again") from e
    run.log(f"Excel report written ({language})")
    return path
