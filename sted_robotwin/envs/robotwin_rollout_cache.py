from __future__ import annotations

import fcntl
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .robotwin_reset_cache import RoboTwinResetCacheProbe

def observation_fingerprint(obs: Any) -> str:
    digest = hashlib.sha256()
    digest.update(str(obs.language).encode())
    digest.update(str(int(obs.step_index)).encode())
    digest.update(np.asarray(obs.proprio, dtype=np.float32).tobytes())
    for camera in ("head_camera", "left_camera", "right_camera"):
        image = np.asarray(obs.images[camera], dtype=np.uint8)
        digest.update(str(image.shape).encode())
        digest.update(image.tobytes())
    return digest.hexdigest()

class RoboTwinCachedRolloutEnv(RoboTwinResetCacheProbe):

    def __init__(self, config: Any, cache_root: Path):
        super().__init__(config)
        self.cache_root = cache_root

    def reset_for_rollout(self, seed: int) -> Any:
        started = perf_counter()
        identity = self.cache_identity(seed)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
            :16
        ]
        directory = self.cache_root / self.config.task_name
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"seed_{seed}_{key}.json"
        disabled = path.with_suffix(".disabled.json")
        status = "miss"
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            random.seed(seed)
            np.random.seed(seed)
            if path.exists() and not disabled.exists():
                entry = json.loads(path.read_text())
                self.validate_cache(seed, entry)
                obs = self.probe_reset(seed, entry)
                actual = observation_fingerprint(obs)
                if actual == entry["initial_observation_sha256"]:
                    status = "hit_exact"
                else:
                    disabled.write_text(
                        json.dumps(
                            dict(
                                reason="initial observation parity mismatch",
                                expected=entry["initial_observation_sha256"],
                                actual=actual,
                            ),
                            indent=2,
                        )
                        + "\n"
                    )
                    random.seed(seed)
                    np.random.seed(seed)
                    obs = self.probe_reset(seed)
                    status = "mismatch_original_fallback"
            else:
                obs = self.probe_reset(seed)
                if disabled.exists():
                    status = "disabled_original_reset"
                else:
                    entry = self.exported_reset_cache
                    try:
                        self.validate_cache(seed, entry)
                    except ValueError:
                        status = "uncacheable_expert_metadata"
                    else:
                        entry = dict(
                            entry,
                            initial_observation_sha256=observation_fingerprint(obs),
                        )
                        temporary = path.with_suffix(".tmp")
                        temporary.write_text(json.dumps(entry, indent=2) + "\n")
                        temporary.replace(path)
                        status = "populated"
        self.rollout_reset_profile = dict(
            self.reset_profile,
            cache_status=status,
            cache_path=str(path),
            total_with_cache_seconds=perf_counter() - started,
        )
        print(
            json.dumps(dict(event="rollout_reset", **self.rollout_reset_profile)),
            flush=True,
        )
        return obs
