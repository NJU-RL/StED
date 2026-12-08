from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)

def scene_audit(observation: Any, task: str, seed: int) -> dict:
    digest = hashlib.sha256(observation.language.encode())
    digest.update(str(observation.step_index).encode())
    proprio = np.asarray(observation.proprio, dtype=np.float32)
    digest.update(proprio.tobytes())
    for image in observation.image_list():
        digest.update(np.asarray(image).tobytes())
    return {
        "task": task, "requested_seed": seed, "actual_seed": seed,
        "language": observation.language, "proprio": proprio.tolist(),
        "image_order": observation.metadata.get("image_order"),
        "image_shapes": {key: list(value.shape) for key, value in observation.images.items()},
        "observation_sha256": digest.hexdigest(),
        "sampling_seed": int.from_bytes(digest.digest()[:4], "little"),
    }

def export_tree(root: Any) -> dict:
    nodes = []
    stack = [root]
    while stack:
        node = stack.pop()
        edges = []
        for index, edge in enumerate(node.edges):
            edges.append({
                "index": index, "candidate_id": edge.candidate.candidate_id,
                "child_node_id": None if edge.child is None else edge.child.node_id,
                "prior": float(edge.prior), "visits": int(edge.visit_count),
                "value_sum": float(edge.value_sum), "q_tree": float(edge.q_value),
                "candidate_metadata": edge.candidate.metadata,
            })
            if edge.child is not None:
                stack.append(edge.child)
        nodes.append({
            "node_id": node.node_id, "parent_node_id": node.parent_node_id,
            "parent_edge_index": node.parent_edge_index, "depth": node.depth,
            "visits": node.visit_count, "terminal": node.terminal,
            "incoming_reward": float(node.incoming_reward), "edges": edges,
        })
    return {"root_node_id": root.node_id, "root_visits": root.visit_count,
            "nodes": sorted(nodes, key=lambda item: item["node_id"])}
