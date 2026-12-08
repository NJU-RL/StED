from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from sted_robotwin.lerobot_v30_writer import LeRobotV30Writer
from sted_robotwin.search.success_paths import CAMERA_FEATURE_MAP, STATE_DIM

class SuccessSegmentSink:

    def __init__(
        self,
        root_dir: str | Path,
        fps: int = 30,
        image_shape: tuple[int, ...] | None = None,
    ) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._fps = int(fps)
        self._image_shape = tuple(image_shape) if image_shape else None
        self._writer: LeRobotV30Writer | None = None
        self.segments_path = self.root / "success_segments.jsonl"
        self.paths_path = self.root / "success_paths.jsonl"
        self.episodes_path = self.root / "success_episodes.jsonl"
        self.episodes_path.touch(exist_ok=True)
        self.stats = {"segments_written": 0, "segments_failed": 0, "paths_written": 0}
        self.episode_instruction: str | None = None

    @staticmethod
    def _append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        with path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _features(self, sample_frames: dict[str, np.ndarray]) -> dict[str, dict]:
        shape = self._image_shape
        if shape is None:
            shape = tuple(np.asarray(sample_frames["observation.images.cam_high"]).shape[1:])
        features: dict[str, dict] = {
            feature_name: {
                "dtype": "image",
                "shape": list(shape),
                "names": ["height", "width", "channel"],
            }
            for feature_name in CAMERA_FEATURE_MAP.values()
        }
        features["observation.state"] = {
            "dtype": "float32",
            "shape": (STATE_DIM,),
            "names": ["state"],
        }
        features["action"] = {"dtype": "float32", "shape": (STATE_DIM,), "names": ["action"]}
        return features

    def write_segment(
        self,
        frames: dict[str, np.ndarray],
        *,
        task: str,
        meta: dict[str, Any],
    ) -> int | None:
        try:
            if self._writer is None:
                self._writer = LeRobotV30Writer(
                    self.root / "segments_lerobot",
                    fps=self._fps,
                    features=self._features(frames),
                )
            episode_index = self._writer.add_episode(frames, task=task)
        except Exception as exc:
            print(f"[success-segments] write failed ({type(exc).__name__}: {exc})", flush=True)
            self.stats["segments_failed"] += 1
            return None
        record = dict(meta)
        record.setdefault("instruction", self.episode_instruction)
        record["lerobot_ep"] = int(episode_index)
        self._append_jsonl(self.segments_path, [record])
        self.stats["segments_written"] += 1
        return int(episode_index)

    def write_paths(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        for record in records:
            record.setdefault("instruction", self.episode_instruction)
        self._append_jsonl(self.paths_path, records)
        self.stats["paths_written"] += len(records)

    def write_episode_complete(self, record: dict[str, Any]) -> None:
        self._append_jsonl(self.episodes_path, [dict(record)])

    def set_episode_instruction(self, instruction: str | None) -> None:
        self.episode_instruction = instruction

    def finalize(self) -> None:
        if self._writer is not None:
            self._writer.finalize()
            self._writer = None
