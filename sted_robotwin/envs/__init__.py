from __future__ import annotations

from typing import Any

from .base import EnvAdapter, ReplaySnapshot

__all__ = [
    "EnvAdapter",
    "ReplaySnapshot",
    "make_env_adapter",
]

def make_env_adapter(config: dict[str, Any]) -> EnvAdapter:
    kind = str(config.get("name", "robotwin")).lower()
    if kind == "robotwin":
        from .robotwin_adapter import RoboTwinEnvAdapter, RoboTwinEnvConfig

        if config.get("fast_eval_cache_root"):
            from pathlib import Path
            from .robotwin_fast_eval import RoboTwinFastEvalEnv

            values = {k: v for k, v in config.items() if k not in ("name", "fast_eval_cache_root")}
            return RoboTwinFastEvalEnv(RoboTwinEnvConfig(**values), Path(config["fast_eval_cache_root"]))
        return RoboTwinEnvAdapter(RoboTwinEnvConfig(**{k: v for k, v in config.items() if k != "name"}))
    raise ValueError(f"Unknown StED environment adapter: {kind}")
