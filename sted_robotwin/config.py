from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

def load_config(path: str | Path) -> dict[str, Any]:

    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".json"}:
        return json.loads(text)

    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("YAML configs require PyYAML. Install pyyaml or use JSON config files.") from exc

        data = yaml.safe_load(text)
        return expand_config_env(data or {})

    raise ValueError(f"Unsupported config suffix for {path}. Use .json, .yaml or .yml.")

def expand_config_env(value: Any) -> Any:

    if isinstance(value, dict):
        return {key: expand_config_env(child) for key, child in value.items()}
    if isinstance(value, list):
        return [expand_config_env(child) for child in value]
    if isinstance(value, str):
        return _expand_env_string(value)
    return value

def _expand_env_string(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2)
        resolved = os.environ.get(name)
        if resolved is None:
            return "" if default is None else default
        return resolved

    return _ENV_PATTERN.sub(replace, value)

def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:

    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result

def get_by_path(config: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    current: Any = config
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current
