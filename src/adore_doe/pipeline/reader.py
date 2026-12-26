"""A small strict reader for nested mappings: typed access, collected errors, unknown keys rejected."""
from __future__ import annotations

import difflib
import math
import re
from typing import Any

_FLOAT = re.compile(r"^\s*[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?\s*$")
_MISSING = object()


class Reader:
    def __init__(self, data: Any, path: str, errors: list[str]):
        self.path, self.errors = path, errors
        if data is None:
            data = {}
        if not isinstance(data, dict):
            errors.append(f"{path or '<root>'}: must be a mapping (key: value), got {type(data).__name__}")
            data = {}
        self.data = data
        self.known: list[str] = []

    def at(self, key: str) -> str:
        return f"{self.path}.{key}" if self.path else str(key)

    def error(self, key: str, message: str) -> None:
        self.errors.append(f"{self.at(key)}: {message}")

    def has(self, key: str) -> bool:
        return key in self.data and self.data[key] is not None

    def raw(self, key: str, default: Any = None) -> Any:
        self.known.append(key)
        return self.data.get(key, default)

    def get(self, key: str, kind: str, default: Any = None, *, required: bool = False, choices=None,
            lo: float | None = None, hi: float | None = None, lo_open: bool = False, nullable: bool = False) -> Any:
        """Typed value.  An explicit null is accepted only if `nullable`; a bad value returns the default."""
        self.known.append(key)
        if key not in self.data or (self.data[key] is None and not nullable):
            if required:
                self.error(key, "is required")
            return default
        v = self.data[key]
        if v is None:
            return None
        if kind == "bool":
            if not isinstance(v, bool):
                self.error(key, f"must be true or false, got {v!r}")
                return default
        elif kind == "int":
            if isinstance(v, bool) or not isinstance(v, int):
                self.error(key, f"must be a whole number, got {v!r}")
                return default
        elif kind == "float":
            # YAML 1.1 reads '1e-6' (no decimal point) as a string: accept strings that are plainly numbers
            if isinstance(v, str) and _FLOAT.match(v):
                v = float(v)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                self.error(key, f"must be a finite number, got {v!r}")
                return default
            v = float(v)
        elif kind == "str":
            if not isinstance(v, str) or not v.strip():
                hint = " (put quotes around it: YAML reads yes/no/on/off as true/false)" if isinstance(v, bool) else ""
                self.error(key, f"must be a non-empty text, got {v!r}{hint}")
                return default
        if choices is not None and v not in choices:
            self.error(key, f"must be one of {list(choices)}, got {v!r}")
            return default
        if lo is not None and (v <= lo if lo_open else v < lo):
            self.error(key, f"must be {'>' if lo_open else '>='} {lo:g}, got {v!r}")
            return default
        if hi is not None and v > hi:
            self.error(key, f"must be <= {hi:g}, got {v!r}")
            return default
        return v

    def sub(self, key: str) -> "Reader":
        self.known.append(key)
        return Reader(self.data.get(key), self.at(key), self.errors)

    def close(self) -> None:
        for key in self.data:
            if key not in self.known:
                near = difflib.get_close_matches(str(key), [str(k) for k in self.known], n=1)
                self.error(key, "unknown key" + (f" (did you mean '{near[0]}'?)" if near else
                                                 f"; allowed keys: {sorted(set(self.known))}"))
