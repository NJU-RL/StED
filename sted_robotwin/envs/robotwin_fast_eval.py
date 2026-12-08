from __future__ import annotations

import importlib
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from .robotwin_adapter import RoboTwinEnvAdapter
from .robotwin_rollout_cache import RoboTwinCachedRolloutEnv

@contextmanager
def without_curobo_models():
    module = importlib.import_module("envs.robot.robot")
    original = module.CuroboPlanner

    class QposPlanner:
        plan_grippers = original.plan_grippers

        def __init__(self, *args, **kwargs):
            pass

        def __getattr__(self, name):
            raise RuntimeError(f"Qpos-only planner cannot provide {name}")

    with patch.object(module, "CuroboPlanner", QposPlanner):
        yield

class RoboTwinFastEvalEnv(RoboTwinCachedRolloutEnv):
    def __init__(self, config, cache_root: Path):
        if config.action_type != "qpos":
            raise ValueError("Fast evaluation requires qpos actions")
        super().__init__(config, cache_root)
        self._inside_cached_reset = False

    def reset(self, seed=None):
        if self._inside_cached_reset:
            return RoboTwinEnvAdapter.reset(self, seed)
        self._inside_cached_reset = True
        try:
            return self.reset_for_rollout(self.config.seed if seed is None else seed)
        finally:
            self._inside_cached_reset = False

    def _setup_episode(self, seed: int) -> None:
        with self._robotwin_cwd():
            task = importlib.import_module(f"envs.{self.config.task_name}")
            cls = getattr(task, self.config.task_name)
            setup = cls.setup_demo
            calls = 0
            cached = getattr(self, "_probe_cache", None) is not None

            def setup_scene(instance, *args, **kwargs):
                nonlocal calls
                calls += 1
                if cached or calls > 1:
                    with without_curobo_models():
                        return setup(instance, *args, **kwargs)
                return setup(instance, *args, **kwargs)

            with patch.object(cls, "setup_demo", setup_scene):
                super()._setup_episode(seed)
