from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

def fit_scales(records: list[dict], *, min_nodes: int = 32, floor: float = 0.01) -> dict:
    if min_nodes < 1 or not np.isfinite(floor) or floor <= 0:
        raise ValueError("Positive scale floor and minimum node count required")
    groups: dict[str, list[float]] = defaultdict(list)
    for row in records:
        if row["split"] != "train":
            continue
        spread = float(np.ptp(row["q_values"]))
        if not np.isfinite(spread) or spread <= 0:
            raise ValueError("Scale records must have distinct finite Q targets")
        for key in ("global", f"task:{row['task']}", f"depth:{row['task']}:{row['depth']}"):
            groups[key].append(spread)
    if not groups:
        raise ValueError("No eligible training nodes for Q scales")
    return {
        "method": "train_task_depth_median_node_range", "min_nodes": min_nodes,
        "floor": floor, "groups": {
            key: {"count": len(values), "scale": max(float(np.median(values)), floor)}
            for key, values in sorted(groups.items())
        },
    }

def scale_for(stats: dict, task: str, depth: int) -> tuple[float, str]:
    for key in (f"depth:{task}:{depth}", f"task:{task}", "global"):
        group = stats["groups"].get(key)
        if group and (group["count"] >= stats["min_nodes"] or key == "global"):
            return float(group["scale"]), key
    raise ValueError("Global training scale missing")

def candidate_probabilities(
    q_values: Any, scale: float, *, temperature: float = 0.8, clip: float = 3.0,
) -> np.ndarray:
    q = np.asarray(q_values, dtype=np.float64)
    if (q.ndim != 1 or q.size < 2 or not np.isfinite(q).all()
            or not all(np.isfinite(x) and x > 0 for x in (scale, temperature, clip))):
        raise ValueError("Invalid candidate targets or weighting parameters")
    successful = q > 0
    if not successful.any():
        raise ValueError("At least one successful candidate (Q > 0) required")
    # Center over all valid siblings before restricting the policy support.
    logits = np.clip((q - q.mean()) / scale, -clip, clip) / temperature
    values = np.zeros_like(q)
    values[successful] = np.exp(logits[successful] - logits[successful].max())
    return values / values.sum()
