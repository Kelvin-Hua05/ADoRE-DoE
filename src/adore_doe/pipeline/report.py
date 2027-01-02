"""Self-contained HTML report of a run directory (figures embedded; print to PDF from the browser).

Honesty rules (not configurable): status, warnings, validation and limitations are always shown; synthetic data,
unmet targets, infeasibility, extrapolation, unavailable lack-of-fit and uncalibrated ML corrections are stated.
Everything shown comes from the run's stored files; diagnostic plots refit the RSM on the stored data.
"""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..core.dataset import ExperimentDataset
from ..rsm import fit as fit_rsm
from .config import LANGUAGES
from .errors import RunError
from .report_text import TEXT, WARNING_ZH
from .rundir import RunDirectory

CSS = """body{font-family:system-ui,'Microsoft JhengHei',sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#1c1c1c;background:#fff;line-height:1.5}
h1{font-size:1.5rem}h2{font-size:1.15rem;border-bottom:2px solid #ddd;margin-top:2rem}h3{font-size:1rem}
table{border-collapse:collapse;font-size:.82rem;margin:8px 0}td,th{border:1px solid #ccc;padding:3px 8px;text-align:left}th{background:#f2f2f2}
.scroll{overflow-x:auto}.banner{padding:10px 14px;border-radius:6px;margin:8px 0;font-weight:600}
.bad{background:#fde8e8;border:1px solid #c0392b}.warn{background:#fff4d6;border:1px solid #b7791f}.ok{background:#e8f5e9;border:1px solid #2e7d32}
img{max-width:100%;height:auto}pre{background:#f6f6f6;padding:8px;overflow-x:auto;font-size:.75rem}
@media print{h2{break-after:avoid}img,table{break-inside:avoid}}"""


def _e(v) -> str:
    return html.escape(str(v))


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return _e(v)


def _table(header, rows) -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{_fmt(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><tr>{head}</tr>{body}</table></div>'


def _frame(df: pd.DataFrame) -> str:
    return _table(df.columns, df.itertuples(index=False, name=None))


def _banner(kind, text) -> str:
    return f'<div class="banner {kind}">{_e(text)}</div>'


class _Report:
    def __init__(self, run: RunDirectory, language: str):
        self.run, self.cfg, self.t = run, run.config, TEXT[language]
        self.language = language
        self.res = run.path / "results"
        self.factors, self.responses = self.cfg.factor_objects(), self.cfg.response_names
        files = sorted((run.path / "data").glob("round_*.csv"))
        self.data = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in files], ignore_index=True) if files else None
        try:
            from matplotlib.figure import Figure
            self.Figure = Figure
        except ImportError:
            self.Figure = None

    # ---------------- helpers
    def json(self, name):
        p = self.res / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def csv(self, name):
        p = self.res / name
        return pd.read_csv(p, encoding="utf-8-sig") if p.is_file() else None

    def stem(self, prefix, i):
        found = sorted(self.res.glob(f"{prefix}_{i + 1:02d}_*.csv"))
        return pd.read_csv(found[0], encoding="utf-8-sig") if found else None

    def fig(self, title, draw, size=(5.6, 3.6)) -> str:
        if self.Figure is None:
            return f"<p><em>{_e(title)}: {_e(self.t['no_matplotlib'])}</em></p>"
        fig = self.Figure(figsize=size, layout="constrained")
        draw(fig)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110)
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        return f'<h3>{_e(title)}</h3><img alt="{_e(title)}" src="data:image/png;base64,{data}">'

    def models(self):
        if self.data is None or not any(self.res.glob("coefficients_*.csv")):
            return {}
        coded = np.column_stack([f.to_coded(self.data[f.name].to_numpy(float)) for f in self.factors])
        ds = ExperimentDataset(self.factors, coded, source=self.data["Source"].astype(str).to_numpy(dtype=object))
        for r in self.responses:
            ds.add_response(r, self.data[r].to_numpy(float))
        return {r: fit_rsm(ds, r, model=self.cfg.modeling.model, selection=self.cfg.modeling.selection) for r in self.responses}

    # ---------------- protected sections
    def status(self):
        t, st = self.t, self.run.state
        origin = self.cfg.project.data_origin
        out = [_banner("warn" if origin in ("synthetic", "unspecified") else "ok", t[origin])]
        kind = {"completed": "ok", "stopped": "bad", "failed": "bad"}.get(st["status"], "warn")
        out.append(_banner(kind, t["st_" + st["status"]] + (f" — {t['reason']}: {st['reason']}" if st["reason"] else "")))
        al, opt = self.json("al_stop.json"), self.json("optimization.json")
        if al:
            out.append(_banner("ok" if al["target_met"] else "bad", t["target_met" if al["target_met"] else "target_not_met"]))
        if opt:
            out.append(_banner("ok" if opt["feasible"] else "bad", t["opt_feasible" if opt["feasible"] else "opt_infeasible"]))
        out.append(f"<p>{_e(t['runs'])}: {0 if self.data is None else len(self.data)}</p>")
        return "".join(out)

    def warnings(self):
        t = self.t
        ws = self.run.state["warnings"]
        if not ws:
            return f"<p>{_e(t['no_warnings'])}</p>"
        if self.language == "zh-TW":
            rows = [(w["stage"], w["code"], w["count"], WARNING_ZH.get(w["code"], "（無中文摘要，見原文）"), w["message"]) for w in ws]
            return _table([t["stage"], t["code"], t["count"], t["summary"], t["original"]], rows)
        return _table([t["stage"], t["code"], t["count"], t["message"]], [(w["stage"], w["code"], w["count"], w["message"]) for w in ws])

    def validation(self):
        v = self.csv("validation.csv")
        return _frame(v) if v is not None else f"<p>{_e(self.t['not_reached'])}</p>"

    def limitations(self):
        return "<ul>" + "".join(f"<li>{_e(i)}</li>" for i in self.limitation_items()) + "</ul>"

    def limitation_items(self) -> list:
        """Shared by the HTML and the Excel report."""
        t, items = self.t, []
        origin = self.cfg.project.data_origin
        if origin in ("synthetic", "unspecified"):
            items.append(t[origin])
        v = self.csv("validation.csv")
        if v is not None:
            if v["note"].fillna("").str.contains("not available").any():
                items.append(t["lim_lof"])
            for row in v[v["check"] == "residual df"].itertuples():
                if row.value < 10:
                    items.append(t["lim_df"].format(resp=row.response, df=int(row.value)))
        if any(w["code"] == "zero_pure_error" for w in self.run.state["warnings"]):
            items.append(t["lim_zero_pe"])
        info = self.json("residual_summary.json")
        if info and any(x["corrected"] for x in info.values()):
            items.append(t["lim_ml"])
        al, opt = self.json("al_stop.json"), self.json("optimization.json")
        if al and al["reason"] == "budget_exhausted":
            items.append(t["lim_budget"])
        if opt:
            if not opt["feasible"]:
                items.append(t["lim_infeasible"])
            if opt["extrapolation"]["extrapolating"]:
                items.append(t["lim_extrap"])
            items.append(t["lim_model"])
        if self.json("sensitivity.json"):
            items.append(t["lim_mc"])
        if v is not None:
            items.append(t["lim_transform"])
        return items

    # ---------------- other sections
    def data_design(self):
        if self.data is None:
            return None
        out = [_table(["factor", "low", "high", "unit"], [(f.name, f.low, f.high, f.unit or "") for f in self.factors]), _frame(self.data)]
        k = len(self.factors)
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)][:6]
        if pairs:
            initial = self.data["Source"].astype(str) == "initial"
            def draw(fig):
                for n, (i, j) in enumerate(pairs):
                    ax = fig.add_subplot((len(pairs) + 2) // 3, min(3, len(pairs)), n + 1)
                    a, b = self.factors[i].name, self.factors[j].name
                    ax.scatter(self.data[a][initial], self.data[b][initial], s=18, label="initial")
                    ax.scatter(self.data[a][~initial], self.data[b][~initial], s=24, marker="x", label="AL")
                    ax.set_xlabel(a); ax.set_ylabel(b)
                fig.axes[0].legend(fontsize=7)
            out.append(self.fig(self.t["design_space"], draw, (8.5, 3.0 * ((len(pairs) + 2) // 3))))
        return "".join(out)

    def al_history(self):
        h = self.csv("al_history.csv")
        if h is None:
            return None
        def draw(fig):
            ax = fig.subplots()
            for r in self.responses:
                if f"r2_{r}" in h:
                    ax.plot(h["n_runs"], pd.to_numeric(h[f"r2_{r}"], errors="coerce"), marker="o", label=r)
            ax.set_xlabel("runs"); ax.set_ylabel("CV predictive R²"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        return self.fig(self.t["al_r2"], draw) + _frame(h)

    def al_stop(self):
        al = self.json("al_stop.json")
        if al is None:
            return None
        reason = self.t.get("r_" + al["reason"], self.t["r_other"])
        return (f"<p><strong>{_e(al['reason'])}</strong>: {_e(reason)}. {_e(self.t['runs'])}: {al['n_runs']}</p>"
                + (f"<p>{_e(self.t['original'])}: {_e(al['message'])}</p>" if al.get("message") else ""))

    def rsm_summary(self):
        s = self.json("fit_statistics.json")
        if s is None:
            return None
        keys = list(next(iter(s.values())))
        return _table(["response"] + keys, [[r] + [s[r][k] for k in keys] for r in s])

    def coefficients_anova(self):
        out = []
        for i, r in enumerate(self.responses):
            c, a = self.stem("coefficients", i), self.stem("anova", i)
            if c is not None:
                out.append(f"<h3>{_e(r)}</h3>{_frame(c)}{_frame(a.fillna(''))}")
        return "".join(out) or None

    def equation(self):
        q = self.json("equations.json")
        if q is None:
            return None
        return "".join(f"<h3>{_e(r)}</h3><p>{_e(self.t['actual_units'])}</p><pre>{_e(x['actual'])}</pre>"
                       f"<p>{_e(self.t['coded_units'])}</p><pre>{_e(x['coded'])}</pre>" for r, x in q.items())

    def diagnostics(self):
        models = self.models()
        if not models:
            return None
        out = []
        for r, m in models.items():
            def draw(fig, m=m):
                a, b, c = fig.subplots(1, 3)
                a.scatter(m.y, m.fitted, s=16); lim = [min(m.y.min(), m.fitted.min()), max(m.y.max(), m.fitted.max())]
                a.plot(lim, lim, color="gray", lw=1); a.set_title(self.t["pred_actual"], fontsize=8)
                b.scatter(m.fitted, m.resid, s=16); b.axhline(0, color="gray", lw=1); b.set_title(self.t["res_pred"], fontsize=8)
                (q, o), _ = stats.probplot(m.resid / m.sigma if m.sigma > 0 else m.resid)
                c.scatter(q, o, s=16); c.plot([q.min(), q.max()], [q.min(), q.max()], color="gray", lw=1); c.set_title(self.t["qq"], fontsize=8)
                for ax in (a, b, c):
                    ax.tick_params(labelsize=7)
            out.append(self.fig(r, draw, (8.8, 2.9)))
        advice = self.json("transform_recommendations.json") or {}
        rows = [(r, x["code"], x["message"]) for r, items in advice.items() for x in items]
        out.append(f"<h3>{_e(self.t['transform'])}</h3>" + _table(["response", self.t["code"], self.t["original"]], rows))
        return "".join(out)

    def residual_correction(self):
        info = self.json("residual_summary.json")
        if info is None:
            return None
        return _table(["response", "learner", "lambda", "corrected", "OOF RMSE (RSM)"],
                      [(r, x["learner"], x["lambda"], x["corrected"], x["rmse_oof_rsm"]) for r, x in info.items()])

    def optimization(self):
        opt, table = self.json("optimization.json"), self.csv("optimization.csv")
        if opt is None:
            return None
        t, out = self.t, [_frame(table.fillna(""))]
        rows = []
        for name, g in self.cfg.response_goals().items():
            y = opt["predicted"][name]
            kind = type(g).__name__
            lo, hi = getattr(g, "low", None), getattr(g, "high", None)
            if kind == "Target":
                lo, hi = g.value - g.tol, g.value + g.tol
            if lo is None and hi is None:                       # an open maximise / minimise goal has no pass/fail window
                rows.append((name, kind, y, "–"))
            else:
                ok = (lo is None or y >= lo - 1e-9) and (hi is None or y <= hi + 1e-9)
                rows.append((name, f"{kind} [{_fmt(lo)}, {_fmt(hi)}]", y, t["yes" if ok else "no"]))
        out.append(f"<h3>{_e(t['goals'])}</h3>" + _table(["response", t["goal"], t["predicted"], t["met"]], rows))
        hist = opt.get("history") or []
        if hist:
            ga = opt["method"] == "ga"
            def draw(fig):
                ax = fig.subplots()
                ax.plot(range(len(hist)), hist, "-" if ga else "o")
                ax.set_xlabel("generation" if ga else "start"); ax.set_ylabel("objective"); ax.grid(alpha=0.3)
            out.append(self.fig(t["ga_hist" if ga else "slsqp_hist"], draw))
        else:
            out.append(f"<p>{_e(t['no_hist'])}</p>")
        front = self.csv("pareto.csv")
        if front is not None:
            cols = [f"y:{n}" for n, g in self.cfg.response_goals().items() if type(g).__name__ != "Bounds" and f"y:{n}" in front]
            if len(cols) >= 2:
                def draw(fig):
                    ax = fig.subplots()
                    ax.scatter(front[cols[0]], front[cols[1]], s=14); ax.set_xlabel(cols[0][2:]); ax.set_ylabel(cols[1][2:])
                out.append(self.fig(t["pareto"], draw))
        return "".join(out)

    def sensitivity(self):
        info, mc = self.json("sensitivity.json"), self.csv("monte_carlo.csv")
        if info is None:
            return None
        t = self.t
        out = [f"<h3>{_e(t['mc'])}</h3>" + _frame(mc)]
        if info["specifications"]:
            out.append(f"<p>{_e(t['joint'])}: " + ", ".join(f"{_e(k)} = {_fmt(v)}" for k, v in info["probability_all_specs"].items()) + "</p>")
        def draw(fig):
            axes = np.atleast_1d(fig.subplots(1, len(self.responses)))
            for ax, r in zip(axes, self.responses):
                d = mc[mc.response == r]
                x = np.arange(len(d))
                ax.errorbar(x, d.P50, yerr=[d.P50 - d.P5, d.P95 - d.P50], fmt="o", capsize=5)
                ax.set_xticks(x, d.setting, fontsize=8); ax.set_title(r, fontsize=9); ax.set_xlim(-0.6, len(d) - 0.4)
        out.append(self.fig(t["mc_fig"], draw, (2.9 * len(self.responses), 3.0)))
        dec = self.csv("uncertainty_decomposition.csv")
        out.append(f"<h3>{_e(t['decomp'])}</h3>" + _frame(dec))
        for name, key, column in (("tornado.csv", "tornado", "swing"), ("sobol.csv", "sobol", "ST")):
            d = self.csv(name)
            if d is None:
                continue
            if key == "sobol":
                d = d[d["mode"] == "distribution"]
            def draw(fig, d=d, column=column):
                axes = np.atleast_1d(fig.subplots(1, len(self.responses)))
                for ax, r in zip(axes, self.responses):
                    s = d[d.response == r]
                    ax.barh(s["input"], s[column].fillna(0)); ax.set_title(r, fontsize=9); ax.tick_params(labelsize=7); ax.invert_yaxis()
            out.append(self.fig(t[key], draw, (2.9 * len(self.responses), 2.8)))
        return "".join(out)

    def reproducibility(self):
        t, st = self.t, self.run.state
        env = json.loads((self.run.path / "environment.json").read_text(encoding="utf-8"))
        versions = [("python", env["python"]), ("platform", env["platform"])] + [(k, v) for k, v in env["packages"].items() if v]
        return (f"<p>run_id: {_e(st['run_id'])} · {_e(t['seed'])}: {st['seed']}</p><h3>{_e(t['versions'])}</h3>" + _table(["", ""], versions)
                + f"<h3>{_e(t['files'])}</h3>" + _table(["file", "SHA-256"], st["files"].items())
                + f"<h3>{_e(t['config'])}</h3><pre>{_e((self.run.path / 'config.snapshot.yaml').read_text(encoding='utf-8'))}</pre>"
                + f"<h3>{_e(t['history'])}</h3>" + _table(["time", "status", "stage", "round", "reason"],
                                                            [(h["time"], h["status"], h["stage"], h["round"], h["reason"] or "") for h in st["history"]]))


ORDER = ("status", "warnings", "limitations", "data_design", "al_history", "al_stop", "rsm_summary", "coefficients_anova",
         "equation", "diagnostics", "residual_correction", "validation", "optimization", "sensitivity", "reproducibility")


def generate_report(run_dir, language: str | None = None) -> Path:
    """Write <run_dir>/report/report.html for a run in any state and return its path."""
    run = RunDirectory.open(run_dir)
    language = language or run.config.report.language
    if language not in LANGUAGES:
        raise RunError(f"language must be one of {list(LANGUAGES)}")
    rep = _Report(run, language)
    hidden = set(run.config.report.hide_sections)                 # validated: protected sections can never be in here
    parts = []
    for name in ORDER:
        if name in hidden:
            continue
        body = getattr(rep, name)()
        parts.append(f'<section id="{name}"><h2>{_e(rep.t[name])}</h2>{body or "<p>" + _e(rep.t["not_reached"]) + "</p>"}</section>')
    title = f"{rep.t['title']} — {run.config.project.name}"
    page = (f'<!DOCTYPE html><html lang="{language}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{_e(title)}</title><style>{CSS}</style></head><body><h1>{_e(title)}</h1><p>{_e(rep.t['print'])}</p>{''.join(parts)}</body></html>")
    path = run.path / "report" / "report.html"
    path.write_text(page, encoding="utf-8")
    run.log(f"report written ({language})")
    return path
