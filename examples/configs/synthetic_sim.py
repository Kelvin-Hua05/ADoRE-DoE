"""SYNTHETIC stand-in for your simulator (NOT real IC data).  Quadratic truth + 0.5 % noise, deterministic per point.

a = (Width - 30) / 10,  b = (Spacing - 17.5) / 7.5,  c = (Thickness - 50) / 20
"""
import numpy as np


def truth(points):
    a = (np.asarray(points["Width"], float) - 30) / 10
    b = (np.asarray(points["Spacing"], float) - 17.5) / 7.5
    c = (np.asarray(points["Thickness"], float) - 50) / 20
    return {"Capacitance": 1.30 + 0.35 * a - 0.30 * b + 0.15 * c + 0.10 * a * b - 0.06 * b ** 2,
            "Resistance": 55 - 12 * a - 8 * c + 3 * a ** 2 + 2.5 * c ** 2 - 2 * a * c,
            "Delay": 71.5 + 6 * a - 10 * b - 12 * c + 4 * a * b + 3 * c ** 2}


def run(points):
    keys = np.round(np.column_stack([points["Width"], points["Spacing"], points["Thickness"]]) * 1e6).astype("int64")
    out = {}
    for k, (name, values) in enumerate(truth(points).items()):
        noise = np.array([np.random.default_rng([k, *row]).standard_normal() for row in np.abs(keys)])
        out[name] = values * (1 + 0.005 * noise)
    return out
