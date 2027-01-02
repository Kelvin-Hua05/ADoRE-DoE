"""Practise the manual mode without real data: fill the pending next_runs.csv with SYNTHETIC results.

    python examples/fill_results.py <run directory>
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "configs"))
from synthetic_sim import run as simulate                     # noqa: E402

from adore_doe.pipeline import RunDirectory, pending_runs_file  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python examples/fill_results.py <run directory>")
    path = pending_runs_file(RunDirectory.open(sys.argv[1]))
    if path is None:
        sys.exit("nothing is waiting for results")
    table = pd.read_csv(path, encoding="utf-8-sig")
    for name, values in simulate(table).items():
        table[name] = values
    table.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"filled {len(table)} run(s) with SYNTHETIC values: {path}")
