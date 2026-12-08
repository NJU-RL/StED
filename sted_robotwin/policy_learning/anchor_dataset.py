from __future__ import annotations

from collections import OrderedDict
import io
import json
from pathlib import Path

import numpy as np

from .tree_dataset import contained_path, validated_manifest

class AnchorPolicyDataset:

    def __init__(self, root: Path, *, split: str = "train", seed: int = 0,
                 cache_bytes: int = 64 * 1024 * 1024):
        import pyarrow.parquet as pq

        if split not in {"train", "val"} or seed < 0 or cache_bytes < 0:
            raise ValueError("Invalid anchor reader configuration")
        manifest = validated_manifest(Path(root))
        view = json.loads((Path(root) / f"anchor_{split}_view.json").read_text())
        self.dataset_root = Path(view["dataset_root"])
        self.rows = view["episodes"]
        self.seed, self.horizon = seed, int(manifest["options"]["horizon"])
        self.camera_keys = list(manifest["camera_map"].values())
        self.metadata = {}
        for path in sorted((self.dataset_root / "meta/episodes").glob("chunk-*/*.parquet")):
            for row in pq.read_table(path, columns=["episode_index", "length", "data/chunk_index",
                                                  "data/file_index"]).to_pylist():
                if row["episode_index"] in self.metadata:
                    raise ValueError("Duplicate anchor metadata")
                self.metadata[int(row["episode_index"])] = row
        self.by_task: dict[str, list[dict]] = {}
        for row in self.rows:
            meta = self.metadata[row["source_episode_index"]]
            if row["split"] != split or meta["length"] != row["frames"]:
                raise ValueError("Anchor view/metadata mismatch")
            self.by_task.setdefault(row["task"], []).append(row)
        self.tasks = sorted(self.by_task)
        if not self.tasks:
            raise ValueError("Empty anchor split")
        self.cache_bytes, self._cache_size = cache_bytes, 0
        self._cache: OrderedDict[int, tuple[object, int]] = OrderedDict()

    def __len__(self) -> int:
        return sum(int(row["frames"]) for row in self.rows)

    def draw(self, sample_id: int) -> tuple[dict, int]:
        if sample_id < 0:
            raise ValueError("Nonnegative sample ID required")
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(sample_id), 0xA]))
        task = self.tasks[int(rng.integers(len(self.tasks)))]
        rows = self.by_task[task]
        row = rows[int(rng.integers(len(rows)))]
        return row, int(rng.integers(row["frames"]))

    def table(self, row: dict):
        import pyarrow.parquet as pq

        episode = row["source_episode_index"]
        if episode in self._cache:
            self._cache.move_to_end(episode)
            return self._cache[episode][0]
        meta = self.metadata[episode]
        relative = (f"data/chunk-{meta['data/chunk_index']:03d}/"
                    f"file-{meta['data/file_index']:03d}.parquet")
        table = pq.read_table(contained_path(self.dataset_root, relative),
                              columns=["episode_index", "frame_index", "observation.state", "action",
                                       *self.camera_keys], filters=[("episode_index", "=", episode)])
        if (table.num_rows != row["frames"] or not np.array_equal(
                table["frame_index"].to_numpy(), np.arange(row["frames"]))):
            raise ValueError("Non-contiguous or incomplete anchor episode")
        size = table.nbytes
        if size <= self.cache_bytes:
            while self._cache and self._cache_size + size > self.cache_bytes:
                _, (_, old) = self._cache.popitem(last=False)
                self._cache_size -= old
            self._cache[episode] = (table, size)
            self._cache_size += size
        return table

    def __getitem__(self, sample_id: int) -> dict:
        from PIL import Image

        row, frame = self.draw(sample_id)
        table = self.table(row)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        indices = np.arange(frame, frame + self.horizon)
        images = {}
        for key in self.camera_keys:
            with Image.open(io.BytesIO(table[key][frame].as_py()["bytes"])) as image:
                images[key] = np.array(image.convert("RGB"), copy=True)
        return {"images": images,
                "state": np.asarray(table["observation.state"][frame].as_py(), dtype=np.float32),
                "actions": actions[np.minimum(indices, len(actions) - 1)].copy(),
                "valid": indices < len(actions), "instruction": row["instruction"],
                "source_type": "success", "task": row["task"],
                "scene_group_id": row["scene_group_id"],
                "episode_index": row["source_episode_index"], "frame_index": frame}
