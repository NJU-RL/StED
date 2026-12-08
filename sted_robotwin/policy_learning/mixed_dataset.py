from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .anchor_dataset import AnchorPolicyDataset
from .tree_dataset import TreePolicyDataset

class MixedPolicyPairs:
    def __init__(self, root: Path, *, seed: int, split: str = "train",
                 mode: str = "q_weighted", cache_bytes: int = 64 * 1024 * 1024):
        self.success = AnchorPolicyDataset(root, split=split, seed=seed, cache_bytes=cache_bytes)
        self.tree = TreePolicyDataset(root, split=split, seed=seed, mode=mode, cache_bytes=cache_bytes)
        if self.success.tasks != self.tree.tasks:
            raise ValueError("Success/tree task sets differ")

    def __len__(self) -> int:
        return 2**31

    def __getitem__(self, sample_id: int) -> tuple[dict, dict]:
        return self.success[sample_id], self.tree[sample_id]

class StepPairBatchSampler:
    def __init__(self, *, start_step: int, stop_step: int, pairs_per_rank: int,
                 rank: int = 0, world_size: int = 1):
        if (not 0 <= start_step <= stop_step or pairs_per_rank < 1
                or world_size < 1 or not 0 <= rank < world_size):
            raise ValueError("Invalid step-addressed batch sampler")
        self.start, self.stop = start_step, stop_step
        self.pairs, self.rank, self.world = pairs_per_rank, rank, world_size

    def __len__(self) -> int:
        return self.stop - self.start

    def __iter__(self):
        for step in range(self.start, self.stop):
            first = step * self.pairs * self.world + self.rank * self.pairs
            yield list(range(first, first + self.pairs))

def collate_policy_pairs(pairs: list[tuple[dict, dict]]) -> dict:
    samples = [sample for pair in pairs for sample in pair]
    camera_keys = list(samples[0]["images"])
    if any(list(s["images"]) != camera_keys for s in samples):
        raise ValueError("Camera identity/order differs across samples")
    return {
        "state": torch.from_numpy(np.stack([s["state"] for s in samples])),
        "actions": torch.from_numpy(np.stack([s["actions"] for s in samples])),
        "valid": torch.from_numpy(np.stack([s["valid"] for s in samples])),
        "source": torch.tensor([i % 2 for i in range(len(samples))], dtype=torch.int64),
        "images": {key: torch.from_numpy(np.stack([s["images"][key] for s in samples]))
                   for key in camera_keys},
        "instruction": [s["instruction"] for s in samples],
        "metadata": [{key: s[key] for key in (
            "source_type", "task", "scene_group_id", "node_key", "candidate_id",
            "sampling_probability", "q_tree", "visits", "depth", "episode_index",
            "frame_index") if key in s} for s in samples],
    }

def prepare_native_batch(batch: dict, processor) -> dict:
    raw = {"observation.state": batch["state"], "action": batch["actions"],
           "task": batch["instruction"]}
    raw.update({key: value.permute(0, 3, 1, 2).contiguous().float().div(255)
                for key, value in batch["images"].items()})
    return processor(raw)
