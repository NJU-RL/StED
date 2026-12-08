from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from .tree_dataset import contained_path, file_sha256
from .weighting import candidate_probabilities, fit_scales, scale_for

CAMERA_MAP = {
    "head_camera": "observation.images.cam_high",
    "left_camera": "observation.images.cam_left_wrist",
    "right_camera": "observation.images.cam_right_wrist",
}

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def digest_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")

def make_split_registry(jobs: list[dict], anchors: list[dict], *, fraction: float,
                        seed: int, evaluation_seeds: set[int]) -> dict:
    if not 0 < fraction < 1 or seed < 0:
        raise ValueError("Invalid validation fraction or split seed")
    parents: dict[int, int] = {}

    def find(value: int) -> int:
        parents.setdefault(value, value)
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    def seeds(row: dict) -> list[int]:
        actual = int(row.get("actual_seed", row.get("seed", -1)))
        logical = int(row.get("logical_seed", row.get("original_seed", actual)))
        values = [logical, actual, *(int(x) for x in row.get("seed_history", []))]
        if any(x < 0 for x in values):
            raise ValueError("Every data source needs an explicit scene seed")
        return values

    for row in [*jobs, *anchors]:
        values = seeds(row)
        for value in values[1:]:
            left, right = find(values[0]), find(value)
            parents[max(left, right)] = min(left, right)
    groups: dict[int, list[int]] = defaultdict(list)
    for value in sorted(parents):
        groups[find(value)].append(value)
    if set(parents) & evaluation_seeds:
        raise ValueError("Training sources overlap reserved environment evaluation seeds")
    keys = sorted(groups)
    if len(keys) < 2:
        raise ValueError("At least two independent lineage groups needed")
    order = np.random.default_rng(seed).permutation(keys)
    val = set(int(x) for x in order[:min(len(keys) - 1, max(1, round(len(keys) * fraction)))])
    return {
        "version": 1, "split_seed": seed, "validation_fraction": fraction,
        "grouping": "connected_seed_lineage_across_tasks_and_sources",
        "evaluation_seeds": sorted(evaluation_seeds),
        "groups": [{"scene_group_id": str(k), "seeds": values,
                    "split": "val" if k in val else "train"}
                   for k, values in sorted(groups.items())],
    }

def split_lookup(registry: dict) -> dict[int, tuple[str, str]]:
    return {int(seed): (group["scene_group_id"], group["split"])
            for group in registry["groups"] for seed in group["seeds"]}

def audit_job(payload: dict) -> dict:
    job, options = payload["job"], payload["options"]
    source_root = Path(payload["source_root"])
    output = Path(job["output_dir"]).resolve()
    result, tree = read_json(output / "result.json"), read_json(output / "tree.json")
    scene = read_json(output / "initial_scene_audit.json")
    if (scene.get("actual_seed") != job["seed"] or scene.get("task") != job["task"]):
        raise ValueError(f"Scene identity mismatch: {job['id']}")
    rows = read_jsonl(output / "manifest.jsonl")
    marker = read_jsonl(output / "episode_done.jsonl")[-1]
    if marker.get("saved_nodes") != len(rows):
        raise ValueError(f"Manifest count mismatch: {job['id']}")
    nodes = {int(node["node_id"]): node for node in tree["nodes"]}
    if len(nodes) != len(tree["nodes"]):
        raise ValueError("Duplicate topology node")
    by_id = {}
    for row in rows:
        key = int(row["mcts"]["node_id"])
        if key in by_id:
            raise ValueError("Duplicate manifest node")
        if (row["episode_id"] != result["episode_id"]
                or row["outcome"]["seed"] != job["seed"]
                or row["task_id"] != f"robotwin:{job['task']}"):
            raise ValueError("Manifest identity mismatch")
        by_id[key] = row
    segments = {}
    for path in sorted(output.glob("dense/worker_*/success_segments.jsonl")):
        for segment in read_jsonl(path):
            if segment["seed"] != job["seed"] or segment["episode_id"] != result["episode_id"]:
                raise ValueError("Dense segment identity mismatch")
            key = (int(segment["node_id"]), int(segment["edge_index"]))
            if key in segments and segments[key] != segment:
                raise ValueError("Conflicting dense replay records")
            segments[key] = segment
    kept, excluded, coverage = [], [], defaultdict(Counter)
    source_arrays: dict[str, str] = {}
    for node_id, row in sorted(by_id.items()):
        meta, outcome = row["mcts"], row["outcome"]
        depth = int(meta["depth"])
        counts = coverage[str(depth)]
        counts["nodes_raw"] += 1
        node = nodes[node_id]
        key = f"{job['id']}:{result['episode_id']}:{meta.get('worker_id', 0)}:{node_id}"
        if int(node["depth"]) != depth or bool(node["terminal"]) != bool(meta["terminal"]):
            raise ValueError("Topology/manifest node mismatch")
        path = contained_path(output / "arrays", Path(row["array_path"]).name)
        if (output / row["array_path"]).resolve() != path:
            raise ValueError("Unexpected array path")
        relative = str(path.relative_to(source_root))
        raw = path.read_bytes()
        source_arrays[relative] = hashlib.sha256(raw).hexdigest()
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            actions, q, visits = arrays["actions"], arrays["mcts_q"], arrays["visit_counts"]
            n = len(actions)
            if (actions.shape != (n, options["horizon"], options["action_dim"])
                    or q.shape != (n,) or visits.shape != (n,)
                    or arrays["priors"].shape != (n,)
                    or not all(np.isfinite(x).all() for x in (actions, q, arrays["proprio"]))
                    or arrays["proprio"].shape != (options["action_dim"],)
                    or not np.issubdtype(visits.dtype, np.integer) or np.any(visits < 0)
                    or len(row["candidate_ids"]) != n or not row["language"]):
                raise ValueError(f"Malformed node array: {path}")
            if len(set(row["candidate_ids"])) != n:
                raise ValueError("Ambiguous candidate ID")
            for camera in options["camera_map"]:
                image = arrays[f"image__{camera}"]
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                    raise ValueError(f"Malformed camera: {path}:{camera}")
            target_mask = arrays["target_mask"] if "target_mask" in arrays.files else np.ones(n, bool)
            if target_mask.shape != (n,):
                raise ValueError("Malformed target mask")
        edge_map = {edge["candidate_id"]: edge for edge in node["edges"]}
        if len(edge_map) != len(node["edges"]):
            raise ValueError("Ambiguous topology candidate ID")
        valid, evidence, original = [], [], []
        for index, candidate_id in enumerate(row["candidate_ids"]):
            counts["candidates_raw"] += 1
            reason = None
            edge = edge_map.get(candidate_id)
            steps, proof = None, None
            if edge is None:
                raise ValueError("Candidate missing from tree topology")
            if (int(edge["visits"]) != int(visits[index])
                    or not np.isclose(edge["q_tree"], q[index], rtol=1e-5, atol=1e-7)):
                raise ValueError("Topology Q/visits disagree with NPZ")
            if visits[index] == 0:
                reason = "unvisited"
            elif visits[index] < options["min_visits"]:
                reason = "low_visits"
            elif not target_mask[index]:
                reason = "target_mask_false"
            else:
                child_id = edge["child_node_id"]
                if child_id not in nodes:
                    raise ValueError("Visited edge missing a physical child")
                physical_child = nodes[child_id]
                child = by_id.get(child_id)
                if child is not None:
                    child_meta = child["mcts"]
                    if (child_meta["parent_node_id"] != node_id
                            or child_meta["parent_edge_index"] != edge["index"]):
                        raise ValueError("Child points to a different parent edge")
                    steps = int(child["outcome"]["env_step_index"]) - int(outcome["env_step_index"])
                    proof = "child_env_step_difference"
                segment = segments.get((node_id, int(edge["index"])))
                if segment is not None:
                    replay_steps = int(segment["num_frames"])
                    if steps is not None and steps != replay_steps:
                        reason = "execution_evidence_conflict"
                    elif (bool(segment["replay_done"]) != bool(physical_child["terminal"])
                          or bool(segment["replay_success"]) != (physical_child["incoming_reward"] > 0)):
                        reason = "replay_outcome_conflict"
                    else:
                        steps, proof = replay_steps, "dense_replay_num_frames"
                if reason is not None:
                    excluded.append({"kind": "candidate", "node_key": key, "task": job["task"],
                                     "depth": depth, "array_index": index, "candidate_id": candidate_id,
                                     "reason": reason, "search_steps": steps,
                                     "replay_steps": segment["num_frames"] if segment else None})
                elif steps is None:
                    reason = "unknown_execution_length"
                elif not 0 < steps <= options["horizon"]:
                    raise ValueError("Invalid executed step count")
                elif steps != options["horizon"]:
                    reason = "short_execution"
            if reason:
                counts[f"candidate_excluded:{reason}"] += 1
            else:
                counts["candidates_eligible"] += 1
                valid.append(index)
                evidence.append(proof)
                original.append(int(edge["index"]))
        reason = ("single_candidate" if len(valid) < 2 else
                  "equal_q" if np.ptp(q[valid]) <= options["q_equal_epsilon"] else None)
        if reason:
            counts[f"node_excluded:{reason}"] += 1
            excluded.append({"kind": "node", "node_key": key, "task": job["task"], "depth": depth,
                             "reason": reason, "eligible_candidates": len(valid)})
            continue
        for threshold in (1, 2, 4):
            subset = [i for i in valid if visits[i] >= threshold]
            if len(subset) >= 2 and np.ptp(q[subset]) > options["q_equal_epsilon"]:
                counts[f"nodes_min_visits_{threshold}"] += 1
        counts["nodes_eligible"] += 1
        kept.append({
            "schema_version": 1, "node_key": key, "task": job["task"],
            "actual_seed": int(job["seed"]), "logical_seed": int(job.get("original_seed", job["seed"])),
            "source_run_id": job["source_run_id"], "source_job": job["id"],
            "source_array_path": relative, "source_array_sha256": source_arrays[relative],
            "episode_id": result["episode_id"], "worker_id": meta.get("worker_id", 0),
            "node_id": node_id, "depth": depth, "env_step_index": outcome["env_step_index"],
            "language": row["language"], "eligible_array_indices": valid,
            "candidate_ids": [row["candidate_ids"][i] for i in valid],
            "original_edge_indices": original, "q_values": q[valid].astype(float).tolist(),
            "visits": visits[valid].astype(int).tolist(),
            "executed_steps": [options["horizon"]] * len(valid), "execution_evidence": evidence,
        })
    return {"job": job["id"], "task": job["task"], "nodes": kept, "excluded": excluded,
            "coverage": {key: dict(value) for key, value in coverage.items()},
            "source_arrays": source_arrays, "success": result["success"],
            "metadata_sha256": {str(p.relative_to(source_root)): file_sha256(p) for p in
                                [output / "manifest.jsonl", output / "tree.json",
                                 output / "result.json", output / "initial_scene_audit.json",
                                 output / "episode_done.jsonl", *sorted(output.glob(
                                     "dense/worker_*/success_segments.jsonl"))]}}

def finalize_records(records: list[dict], registry: dict, options: dict) -> tuple[list[dict], dict]:
    lookup = split_lookup(registry)
    records.sort(key=lambda r: (r["task"], r["actual_seed"], r["worker_id"], r["node_id"]))
    for row in records:
        row["scene_group_id"], row["split"] = lookup[row["actual_seed"]]
    stats = fit_scales(records, min_nodes=options["scale_min_nodes"], floor=options["scale_floor"])
    for row in records:
        scale, source = scale_for(stats, row["task"], row["depth"])
        p = candidate_probabilities(row["q_values"], scale,
                                    temperature=options["temperature"], clip=options["clip"])
        positive = p[p > 0]
        row.update(q_scale=scale, q_scale_source=source, candidate_probabilities=p.tolist(),
                   entropy=float(-(positive * np.log(positive)).sum()), effective_candidates=float(1 / (p @ p)),
                   max_probability=float(p.max()))
    return records, stats
