from __future__ import annotations

import copy
import hashlib
import importlib
import json
from time import perf_counter
from typing import Any
from unittest.mock import patch

from .robotwin_adapter import RoboTwinEnvAdapter

class RoboTwinResetCacheProbe(RoboTwinEnvAdapter):
    def cache_identity(self, seed: int) -> dict[str, Any]:
        files = [
            self.root / "envs" / f"{self.config.task_name}.py",
            self.root / "envs/_base_task.py",
            self.root / "description/utils/generate_episode_instructions.py",
        ]
        return {
            "version": 1,
            "task": self.config.task_name,
            "task_config": self.config.task_config,
            "seed": int(seed),
            "args_sha256": hashlib.sha256(
                json.dumps(self._args, sort_keys=True, default=str).encode()
            ).hexdigest(),
            "sources_sha256": {
                str(p.relative_to(self.root)): hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
                for p in files
            },
        }

    def validate_cache(self, seed: int, entry: dict[str, Any]) -> None:
        if entry.get("identity") != self.cache_identity(seed):
            raise ValueError("Reset cache task/seed/config/source mismatch")
        if not isinstance(entry.get("episode_info"), dict) or not entry["episode_info"]:
            raise ValueError("Reset cache requires successful expert episode metadata")
        if self.config.instruction:
            raise ValueError("Explicit instruction does not need an episode-info cache")

    def probe_reset(self, seed: int, entry: dict[str, Any] | None = None):
        if entry is not None:
            self.validate_cache(seed, entry)
        self._probe_cache = entry
        self.reset_profile = {"setup_demo_seconds": [], "expert_play_seconds": []}
        captured: dict[str, Any] = {}
        task = importlib.import_module(f"envs.{self.config.task_name}")
        cls = getattr(task, self.config.task_name)
        original_setup, original_play = cls.setup_demo, cls.play_once
        original_resolve = self._resolve_instruction

        def setup(instance, *args, **kwargs):
            started = perf_counter()
            try:
                return original_setup(instance, *args, **kwargs)
            finally:
                self.reset_profile["setup_demo_seconds"].append(
                    perf_counter() - started
                )

        def play(instance, *args, **kwargs):
            started = perf_counter()
            try:
                result = original_play(instance, *args, **kwargs)
                captured["episode_info"] = (
                    copy.deepcopy(result.get("info")) if result else None
                )
                return result
            finally:
                self.reset_profile["expert_play_seconds"].append(
                    perf_counter() - started
                )

        def resolve(*args, **kwargs):
            started = perf_counter()
            try:
                return original_resolve(*args, **kwargs)
            finally:
                self.reset_profile["instruction_seconds"] = perf_counter() - started

        started = perf_counter()
        with (
            patch.object(cls, "setup_demo", setup),
            patch.object(cls, "play_once", play),
            patch.object(self, "_resolve_instruction", resolve),
        ):
            obs = self.reset(seed)
        self.reset_profile["total_seconds"] = perf_counter() - started
        info = entry["episode_info"] if entry else captured.get("episode_info")
        self.exported_reset_cache = {
            "identity": self.cache_identity(seed),
            "episode_info": info,
        }
        return obs

    def _setup_episode(self, seed: int) -> None:
        entry = getattr(self, "_probe_cache", None)
        if entry is None:
            super()._setup_episode(seed)
            return
        self.validate_cache(seed, entry)
        with self._robotwin_cwd():
            self.close()
            module = importlib.import_module(f"envs.{self.config.task_name}")
            args = copy.deepcopy(self._args)
            args["eval_mode"] = True
            args["render_freq"] = int(
                self.config.args_overrides.get("render_freq", 0) or 0
            )
            self.env = getattr(module, self.config.task_name)()
            self.env.setup_demo(
                now_ep_num=self.config.episode_index, seed=seed, is_test=True, **args
            )
            if "eval_step_limit" in self.config.args_overrides:
                self.env.step_lim = int(self.config.args_overrides["eval_step_limit"])
            instruction = self._resolve_instruction(
                args, episode_info=copy.deepcopy(entry["episode_info"])
            )
            suffix = str(self.config.instruction_suffix or "").strip()
            if suffix and suffix not in instruction:
                instruction = f"{instruction}; {suffix}"
            self.env.set_instruction(instruction=instruction)
            self._start_eval_video(args, seed)
            started = perf_counter()
            self._raw_obs = self.env.get_obs()
            self._obs = self._convert_obs(self._raw_obs)
            self.reset_profile["first_observation_seconds"] = perf_counter() - started
