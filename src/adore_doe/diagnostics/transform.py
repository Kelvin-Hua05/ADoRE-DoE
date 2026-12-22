"""Transformation / robustness DIAGNOSTICS with plain-text recommendations (v0.4).

Collects the Box-Cox profile, two Breusch-Pagan tests, the existing residual normality test and the |residual|-vs-fitted
Spearman trend, and turns them into recommendations.  It NEVER transforms the response, refits the model or changes any
downstream result; refitting after a transformation and WLS are out of scope for v0.4.
Each recommendation has a stable `code` (used for translation in reports) and an English `message`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .boxcox import BoxCoxResult, boxcox_profile
from .hetero import HeteroResult, breusch_pagan
from .influence import compute_diagnostics

ROUND_LAMBDAS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)


@dataclass
class TransformDiagnostics:
    response: str
    n: int
    p: int
    df_resid: int
    alpha: float
    response_scale: str
    boxcox: BoxCoxResult
    bp_fitted: HeteroResult
    bp_model: HeteroResult
    normality: dict
    variance_trend: dict
    recommendations: list = field(default_factory=list)

    def codes(self) -> list:
        return [r["code"] for r in self.recommendations]

    def summary(self) -> str:
        lines = [f"Transformation diagnostics for {self.response!r} (n = {self.n}, p = {self.p}, residual df = {self.df_resid}; "
                 f"response scale: {self.response_scale})"]
        b = self.boxcox
        lines.append(f"Box-Cox: lambda_hat = {b.lam_hat:.3f}, {100 * (1 - b.alpha):g}% interval [{b.ci_low:.3f}, {b.ci_high:.3f}]"
                     f"{' (open)' if b.ci_open_low or b.ci_open_high else ''}" if b.applicable else f"Box-Cox: not applicable ({b.reason})")
        for h in (self.bp_fitted, self.bp_model):
            lines.append(f"Breusch-Pagan [{h.kind}]: LM = {h.statistic:.3f}, df = {h.df}, p = {h.p_value:.4f}" if h.applicable
                         else f"Breusch-Pagan [{h.kind}]: not applicable ({h.reason})")
        lines += [f"- [{r['code']}] {r['message']}" for r in self.recommendations]
        return "\n".join(lines)


def _nearest_round(b: BoxCoxResult):
    inside = [v for v in ROUND_LAMBDAS if b.contains(v) and v != 1.0]
    return min(inside, key=lambda v: abs(v - b.lam_hat)) if inside else None


def transform_diagnostics(res, alpha: float = 0.05) -> TransformDiagnostics:
    bc = boxcox_profile(res, alpha)
    bpf, bpm = breusch_pagan(res, "fitted"), breusch_pagan(res, "model")
    dg = compute_diagnostics(res)
    rec = []
    add = lambda code, msg: rec.append({"code": code, "message": msg})
    add("diagnostics_only", "These are diagnostics only: the model has NOT been changed, nothing was transformed or refitted, and "
                            "no downstream result (prediction, optimisation, Monte Carlo, validation gate) depends on them.")
    lvl = f"{100 * (1 - alpha):g}%"
    if not bc.applicable:
        add("boxcox_not_applicable", f"Box-Cox is not applicable: {bc.reason}.")
    elif bc.ci_open_low and bc.ci_open_high:
        add("boxcox_uninformative", f"The Box-Cox {lvl} interval covers the whole search range {bc.lam_range}: the data do not determine "
                                    f"lambda (typical when y varies little relative to its level), so Box-Cox says nothing here -- this is "
                                    f"NOT evidence that no transformation is needed.")
    else:
        if bc.contains(1.0):
            add("boxcox_none_needed", f"lambda = 1 (no transformation) lies inside the {lvl} interval "
                                      f"[{bc.ci_low:.3f}, {bc.ci_high:.3f}] (lambda_hat = {bc.lam_hat:.3f}): Box-Cox gives no evidence "
                                      f"that a transformation is needed.")
        elif bc.contains(0.0):
            add("boxcox_log_suggested", f"lambda = 1 lies outside and lambda = 0 (log) inside the {lvl} interval "
                                        f"[{bc.ci_low:.3f}, {bc.ci_high:.3f}] (lambda_hat = {bc.lam_hat:.3f}): a log transformation of "
                                        f"the response may be worth considering.")
        else:
            r = _nearest_round(bc)
            extra = f" The nearest simple power inside the interval is lambda = {r:g}." if r is not None else ""
            add("boxcox_power_suggested", f"lambda = 1 lies outside the {lvl} interval [{bc.ci_low:.3f}, {bc.ci_high:.3f}] "
                                          f"(lambda_hat = {bc.lam_hat:.3f}): a power transformation may be worth considering.{extra}")
        if (bc.ci_open_low or bc.ci_open_high) and not (bc.ci_open_low and bc.ci_open_high):
            add("boxcox_interval_open", f"The interval reaches the search limit {bc.lam_range}: the data do not determine lambda "
                                        f"on that side.")
    if res.df_resid < 10:
        add("small_sample_low_power", f"Only {res.df_resid} residual degrees of freedom: the Box-Cox interval is wide and the tests "
                                      f"have low power; a non-significant result is not evidence that no transformation is needed.")
    if bpf.applicable and bpf.significant(alpha):
        add("hetero_significant", f"Breusch-Pagan (variance vs predicted value) rejects constant variance (LM = {bpf.statistic:.3f}, "
                                  f"p = {bpf.p_value:.4f}). Consider robust standard errors (robust_coef_table('HC3')) or, if "
                                  f"Box-Cox agrees, a transformation; WLS is not available in this version.")
    elif bpf.applicable:
        add("hetero_not_detected", f"Breusch-Pagan (variance vs predicted value) does not reject constant variance (p = {bpf.p_value:.4f}); "
                                   f"this is not proof of constant variance, especially with few runs.")
    if bpm.applicable and bpm.significant(alpha) and not (bpf.applicable and bpf.significant(alpha)):
        add("hetero_model_terms", f"The Breusch-Pagan test on the model terms is significant (p = {bpm.p_value:.4f}) although the "
                                  f"fitted-value version is not: the variance may depend on specific factors.")
    nrm = dg.normality
    if np.isfinite(nrm.get("p", np.nan)) and nrm["p"] < alpha:
        add("normality_rejected", f"Shapiro-Wilk on the externally studentised residuals rejects normality (p = {nrm['p']:.4f}); "
                                  f"this test is only approximate for regression residuals.")
    if bc.applicable and not bc.contains(1.0) and bpf.applicable and bpf.significant(alpha):
        add("both_signals", "Both the Box-Cox interval and the heteroscedasticity test point away from the untransformed model; a "
                            "transformation (a possible later step, not performed here) addresses both at once more often than not.")
    return TransformDiagnostics(res.response, res.n, res.p, res.df_resid, alpha, getattr(res, "response_scale", "original"),
                                bc, bpf, bpm, dg.normality, dg.variance_trend, rec)
