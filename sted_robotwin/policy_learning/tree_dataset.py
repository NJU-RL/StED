from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def contained_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Source path escapes its declared root: {relative}")
    return path

def validated_manifest(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("status") != "completed" or not manifest.get("data_ready"):
        raise ValueError("Index is incomplete or has failed validation")
    for name, expected in manifest["artifact_sha256"].items():
        if file_sha256(contained_path(root, name)) != expected:
            raise ValueError(f"Index artifact changed: {name}")
    return manifest

class TreePolicyDataset:

    def __init__(self, root: Path, *, split: str = "train", seed: int = 0,
                 mode: str = "q_weighted", cache_bytes: int = 64 * 1024 * 1024):
        if split not in {"train", "val"} or mode not in {"q_weighted", "uniform"}:
            raise ValueError("Unsupported split or candidate sampling mode")
        if seed < 0 or cache_bytes < 0:
            raise ValueError("Nonnegative seed and cache size required")
        self.root, self.seed, self.mode = Path(root), seed, mode
        manifest = validated_manifest(self.root)
        self.source_root = Path(manifest["source_root"])
        self.camera_map = manifest["camera_map"]
        self.rows = [json.loads(line) for line in
                     (self.root / f"nodes_{split}.jsonl").read_text().splitlines() if line.strip()]
        grouped: dict[str, dict[str, list[int]]] = {}
        for index, row in enumerate(self.rows):
            if row["split"] != split:
                raise ValueError("Split mismatch in node record")
            p = np.asarray(row["candidate_probabilities"], dtype=np.float64)
            q = np.asarray(row["q_values"], dtype=np.float64)
            if (len(p) != len(row["eligible_array_indices"]) or len(p) < 2
                    or p.ndim != 1 or q.shape != p.shape or not np.isfinite(q).all()
                    or not np.isfinite(p).all() or np.any(p < 0)
                    or not np.isclose(p.sum(), 1.0)):
                raise ValueError("Invalid candidate probability record")
            if np.any(p[q <= 0] != 0) or np.any(p[q > 0] <= 0):
                raise ValueError("Policy probabilities must support exactly Q > 0; rebuild the index")
            grouped.setdefault(row["task"], {}).setdefault(row["scene_group_id"], []).append(index)
        self.by_task = grouped
        self.tasks = sorted(grouped)
        self.scenes = {task: sorted(grouped[task]) for task in self.tasks}
        if not self.tasks:
            raise ValueError("Empty tree split")
        self.cache_bytes = cache_bytes
        self._cache: OrderedDict[str, tuple[dict, int]] = OrderedDict()
        self._cache_size = 0

    def __len__(self) -> int:
        return len(self.rows)

    def draw(self, sample_id: int) -> tuple[dict, int, float]:
        if sample_id < 0:
            raise ValueError("Nonnegative sample ID required")
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(sample_id)]))
        task = self.tasks[int(rng.integers(len(self.tasks)))]
        scene = self.scenes[task][int(rng.integers(len(self.scenes[task])))]
        candidates = self.by_task[task][scene]
        row = self.rows[candidates[int(rng.integers(len(candidates)))]]
        p = np.asarray(row["candidate_probabilities"], dtype=np.float64)
        if self.mode == "uniform":
            successful = np.asarray(row["q_values"], dtype=np.float64) > 0
            p = successful.astype(np.float64) / successful.sum()
        chosen = int(rng.choice(len(p), p=p))
        return row, chosen, float(p[chosen])

    def _load(self, row: dict) -> dict:
        key = row["source_array_path"]
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key][0]
        payload = contained_path(self.source_root, key).read_bytes()
        if hashlib.sha256(payload).hexdigest() != row["source_array_sha256"]:
            raise ValueError(f"Source array changed: {key}")
        with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
            result = {name: arrays[name] for name in
                      ["actions", "proprio", *(f"image__{k}" for k in self.camera_map)]}
        size = sum(array.nbytes for array in result.values())
        if size <= self.cache_bytes:
            while self._cache and self._cache_size + size > self.cache_bytes:
                _, (_, old_size) = self._cache.popitem(last=False)
                self._cache_size -= old_size
            self._cache[key] = (result, size)
            self._cache_size += size
        return result

    def __getitem__(self, sample_id: int) -> dict[str, Any]:
        row, chosen, probability = self.draw(sample_id)
        arrays = self._load(row)
        actions = arrays["actions"][row["eligible_array_indices"][chosen]].copy()
        return {
            "images": {target: arrays[f"image__{source}"].copy()
                       for source, target in self.camera_map.items()},
            "state": arrays["proprio"].copy(), "instruction": row["language"],
            "actions": actions, "valid": np.ones(len(actions), dtype=bool),
            "source_type": "tree", "task": row["task"],
            "scene_group_id": row["scene_group_id"], "node_key": row["node_key"],
            "candidate_id": row["candidate_ids"][chosen],
            "sampling_probability": probability, "q_tree": row["q_values"][chosen],
            "visits": row["visits"][chosen], "depth": row["depth"],
        }
