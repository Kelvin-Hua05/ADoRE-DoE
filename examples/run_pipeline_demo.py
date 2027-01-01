"""Run the example configuration end to end with a SYNTHETIC simulator (not real IC data).

    python examples/run_pipeline_demo.py
The run directory is created under examples/configs/runs/ (ignored by git).
"""
import json
import sys
from pathlib import Path

import numpy as np

from adore_doe.pipeline import load_config, run_pipeline


def synthetic_simulator(points):
    """Quadratic truth plus 0.5 % noise that depends only on the point, so repeated runs give identical results."""
    a = (points["Width"].to_numpy() - 30) / 10
    b = (points["Spacing"].to_numpy() - 17.5) / 7.5
    c = (points["Thickness"].to_numpy() - 50) / 20
    clean = {"Capacitance": 1.30 + 0.35 * a - 0.30 * b + 0.15 * c + 0.10 * a * b - 0.06 * b ** 2,
             "Resistance": 55 - 12 * a - 8 * c + 3 * a ** 2 + 2.5 * c ** 2 - 2 * a * c,
             "Delay": 71.5 + 6 * a - 10 * b - 12 * c + 4 * a * b + 3 * c ** 2}
    out = {}
    for k, (name, values) in enumerate(clean.items()):
        noise = np.array([np.random.default_rng([k] + [int(round(v * 1e6)) + 10_000_000 for v in (x, y, z)]).standard_normal()
                          for x, y, z in zip(a, b, c)])
        out[name] = values * (1 + 0.005 * noise)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")          # e.g. redirected output on a cp950 console
    config = load_config(Path(__file__).parent / "configs" / "ic_demo.yaml")
    run = run_pipeline(config, simulator=synthetic_simulator)
    print("status:", run.status, run.state["reason"] or "")
    print("run directory:", run.path)
    print(json.dumps(json.loads((run.path / "results" / "summary.json").read_text(encoding="utf-8")), indent=2, ensure_ascii=False)[:1800])
    for w in run.state["warnings"]:
        print(f"WARNING [{w['stage']}] {w['code']} (x{w['count']}): {w['message'][:150]}")
