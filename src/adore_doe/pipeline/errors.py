"""Errors of the pipeline package."""
from __future__ import annotations

from ..exceptions import DesignError


class ConfigError(DesignError):
    """The configuration is invalid.  `errors` lists EVERY problem found, each with the path of the offending field."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("invalid configuration:\n  - " + "\n  - ".join(self.errors))
