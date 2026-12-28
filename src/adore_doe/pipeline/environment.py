"""What is needed to reproduce a run: interpreter, platform, package versions and file hashes."""
from __future__ import annotations

import hashlib
import platform
from importlib import metadata
from pathlib import Path

PACKAGES = ("adore-doe", "numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "PyYAML", "openpyxl", "pymoo",
            "statsmodels")


def environment_info() -> dict:
    """Versions of Python, the platform and the relevant packages (None = not installed)."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


def environment_differences(old: dict, new: dict) -> list[str]:
    out = []
    if old.get("python") != new.get("python"):
        out.append(f"python {old.get('python')} -> {new.get('python')}")
    a, b = old.get("packages", {}), new.get("packages", {})
    for name in sorted(set(a) | set(b)):
        if a.get(name) != b.get(name):
            out.append(f"{name} {a.get(name)} -> {b.get(name)}")
    return out


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
