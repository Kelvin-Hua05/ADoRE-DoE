"""Safe YAML reading / writing (PyYAML is an optional dependency: pip install 'adore-doe[pipeline]')."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .errors import ConfigError


def _yaml():
    try:
        import yaml
    except ImportError as e:
        raise ImportError("Reading YAML needs PyYAML: pip install 'adore-doe[pipeline]'") from e
    return yaml


def read_yaml(path: Path) -> Any:
    """safe_load that also rejects duplicate keys (PyYAML would silently keep the last one)."""
    yaml = _yaml()

    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = loader.construct_object(key_node, deep=True)
            if key in seen:
                raise ConfigError([f"<yaml>: duplicate key {key!r} on line {key_node.start_mark.line + 1}"])
            seen.add(key)
        return yaml.SafeLoader.construct_mapping(loader, node, deep=True)

    UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    try:
        return yaml.load(path.read_text(encoding="utf-8-sig"), Loader=UniqueKeyLoader)
    except yaml.YAMLError as e:
        raise ConfigError([f"<yaml>: not valid (safe) YAML: {e}"]) from e
    except UnicodeDecodeError as e:
        raise ConfigError([f"<yaml>: the file must be saved as UTF-8 ({e.reason} at byte {e.start})"]) from e


def dump_yaml(data: dict) -> str:
    return _yaml().safe_dump(data, sort_keys=False, allow_unicode=True)
