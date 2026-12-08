from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterator

def load_candidate_counts(dataset: Any, cache_path: str | Path | None = None) -> list[int]:
    import numpy as np

    identity = hashlib.sha256()
    identity.update(dataset.candidate_filter.encode())
    for record in dataset.records:
        identity.update(str(Path(record["_manifest_root"]) / record["array_path"]).encode())
        identity.update(b"\n")
    signature = identity.hexdigest()
    path = Path(cache_path) if cache_path is not None else None
    if path is not None and path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        counts = cached.get("counts", [])
        if cached.get("signature") != signature or len(counts) != len(dataset):
            raise ValueError("Candidate count cache does not match the filtered dataset and record order.")
        if any(not isinstance(count, int) or count <= 0 for count in counts):
            raise ValueError("Candidate counts must be positive integers.")
        return counts

    def read_count(record: dict[str, Any]) -> int:
        with np.load(Path(record["_manifest_root"]) / record["array_path"]) as arrays:
            visits = arrays["visit_counts"]
            count = int((visits > 0).sum()) if dataset.candidate_filter == "visited" else len(visits)
        if count <= 0:
            raise ValueError(f"Training record has no candidates: {record['sample_id']}")
        return count

    with ThreadPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(read_count, dataset.records))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(json.dumps({"signature": signature, "counts": counts}), encoding="utf-8")
        temporary.replace(path)
    return counts

class BalancedCandidateBatchSampler:

    def __init__(
        self,
        counts: list[int],
        batch_size: int,
        world_size: int = 1,
        rank: int = 0,
        seed: int = 0,
        epoch: int = 0,
    ) -> None:
        if not counts or any(count <= 0 for count in counts):
            raise ValueError("Candidate costs must be nonempty and positive.")
        if batch_size <= 0 or world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError("Invalid batch size, world size or rank.")
        self.counts = counts
        self.batch_size = int(batch_size)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.samples_per_rank = math.ceil(len(counts) / world_size)

    def __len__(self) -> int:
        return math.ceil(self.samples_per_rank / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        import torch

        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.counts), generator=generator).tolist()
        total = self.samples_per_rank * self.world_size
        indices += (indices * math.ceil((total - len(indices)) / len(indices)))[: total - len(indices)]
        global_batch_size = self.batch_size * self.world_size
        for batch_number, start in enumerate(range(0, total, global_batch_size)):
            group = indices[start : start + global_batch_size]
            capacity = len(group) // self.world_size
            assigned: list[list[int]] = [[] for _ in range(self.world_size)]
            costs = [0] * self.world_size
            rotation = (batch_number + self.epoch) % self.world_size
            for index in sorted(group, key=lambda item: self.counts[item], reverse=True):
                available = [rank for rank in range(self.world_size) if len(assigned[rank]) < capacity]
                rank = min(available, key=lambda rank: (costs[rank], (rank - rotation) % self.world_size))
                assigned[rank].append(index)
                costs[rank] += self.counts[index]
            yield assigned[self.rank]
