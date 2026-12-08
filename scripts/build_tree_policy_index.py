#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_mcts_pool import complete
from sted_robotwin.policy_learning.tree_dataset import file_sha256
from sted_robotwin.policy_learning.tree_index import (
    CAMERA_MAP, audit_job, digest_json, finalize_records, make_split_registry,
    read_json, read_jsonl, split_lookup, write_json, write_jsonl,
)

def code_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def collect_jobs(runs: list[Path], source_root: Path) -> tuple[list[dict], dict, dict]:
    selected, inventory, signatures = {}, [], set()
    for run in runs:
        plan, state = read_json(run / "plan.json"), read_json(run / "state.json")
        jobs = read_json(run / "jobs.json")
        if (state["status"] != "completed" or state.get("failed")
                or len(state["completed"]) != len(jobs)
                or len({job["id"] for job in jobs}) != len(jobs)):
            raise ValueError(f"Collection not fully completed: {run}")
        for original in jobs:
            job = dict(original, source_run_id=str(run.relative_to(source_root)))
            key = (job["task"], int(job.get("original_seed", job["seed"])))
            marker = read_jsonl(Path(job["output_dir"]) / "episode_done.jsonl")[-1]
            if not complete(job, int(plan["num_simulations"]), int(plan["candidate_count"])):
                raise ValueError(f"Invalid collection output: {job['id']}")
            if key in selected:
                previous = selected[key]
                previous_marker = read_jsonl(Path(previous["output_dir"]) / "episode_done.jsonl")[-1]
                if previous_marker.get("status") != "unstable_scene_skipped":
                    raise ValueError(f"Refusing to replace a completed physical search: {key}")
            config = read_json(Path(job["config"]))
            contract = {"mcts": config["mcts"], "candidate": config["candidate"],
                        "deployment": config["deployment"],
                        "env": {k: config["env"][k] for k in
                                ("name", "task_config", "action_type", "state_mode")}}
            signatures.add(digest_json(contract))
            selected[key] = job
            inventory.append({"source_run_id": job["source_run_id"], "job": job["id"],
                              "logical_seed": key[1], "actual_seed": job["seed"],
                              "task": job["task"], "output_dir": job["output_dir"],
                              "unstable_scene_skipped": marker.get("status") == "unstable_scene_skipped",
                              "config_sha256": file_sha256(Path(job["config"]))})
        inventory.append({"run": str(run), "plan_sha256": file_sha256(run / "plan.json"),
                          "jobs_sha256": file_sha256(run / "jobs.json"),
                          "state_sha256": file_sha256(run / "state.json")})
    if len(signatures) != 1:
        raise ValueError("Mixed collection protocols; prepare separate indices")
    jobs = sorted(selected.values(), key=lambda job: (job["task"], job.get("original_seed", job["seed"])))
    for job in jobs:
        output = Path(job["output_dir"]).resolve()
        output.relative_to(source_root)
        if read_jsonl(output / "episode_done.jsonl")[-1].get("status") == "unstable_scene_skipped":
            raise ValueError(f"Unresolved unstable scene: {job['id']}")
    return jobs, {"runs": inventory, "selected_jobs": jobs}, contract

def checkpoint_spec(initial: Path, collector: Path, *, hash_weights: bool) -> dict:
    evidence = None
    if initial != collector:
        report_path = collector / "conversion_report.json"
        report = read_json(report_path)
        if (Path(report["source_checkpoint"]).resolve() != initial
                or report.get("round_trip_exact") is not True):
            raise ValueError("Collection checkpoint is not an audited conversion of the requested start")
        evidence = {"path": str(report_path), "sha256": file_sha256(report_path),
                    "round_trip_exact": True}
    files = {}
    for path in sorted(initial.iterdir()):
        if path.is_file() and (path.suffix == ".json" or path.name.endswith("processor.safetensors")
                               or (hash_weights and path.name == "model.safetensors")):
            files[path.name] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    if not (initial / "model.safetensors").is_file():
        raise ValueError("Initial model weights missing")
    return {"initial_checkpoint": str(initial), "collection_checkpoint": str(collector),
            "conversion_evidence": evidence, "artifacts": files,
            "model_weights_hashed": "model.safetensors" in files}

def prepare(args: argparse.Namespace) -> Path:
    source_root, destination = args.source_root.resolve(), args.output.resolve()
    if args.workers < 1 or args.min_visits < 1:
        raise ValueError("Positive workers and visit threshold required")
    if destination.exists():
        raise FileExistsError(destination)
    stage = destination.with_name(destination.name + ".partial")
    if stage.exists():
        raise FileExistsError(f"Previous partial output retained: {stage}")
    stage.mkdir(parents=True)
    write_json(stage / "manifest.json", {"status": "building", "data_ready": False})
    runs = [path.resolve() for path in args.run_dir]
    jobs, inventory, protocol = collect_jobs(runs, source_root)
    anchor_source = read_json(args.anchor_manifest)
    anchor_rows = anchor_source["episodes"]
    anchor_dataset = args.anchor_manifest.resolve().parents[1]
    baseline = read_json(args.baseline_plan)
    if Path(baseline["initial_checkpoint"]).resolve() != args.initial_checkpoint.resolve():
        raise ValueError("Baseline plan starts from a different policy")
    evaluations = set()
    for path in args.evaluation_plan:
        plan = read_json(path)
        if "seed_sequences" not in plan:
            raise ValueError(f"Evaluation plan lacks explicit seed sequences: {path}")
        for values in plan["seed_sequences"].values():
            evaluations.update(int(x) for x in values)
    registry = make_split_registry(jobs, anchor_rows, fraction=args.validation_fraction,
                                   seed=args.split_seed, evaluation_seeds=evaluations)
    lookup = split_lookup(registry)
    canonical = {(job["task"], job["seed"]): job for job in jobs}
    anchors = {"train": [], "val": []}
    seen_episodes = set()
    for row in anchor_rows:
        actual, logical = int(row["actual_seed"]), int(row["logical_seed"])
        if (row["task"], actual) not in canonical or lookup[actual] != lookup[logical]:
            raise ValueError("Anchor scene does not match final search lineage")
        episode = int(row["merged_episode_index"] if "merged_episode_index" in row
                      else row["episode_index"])
        if episode in seen_episodes:
            raise ValueError("Duplicate anchor episode")
        seen_episodes.add(episode)
        group, split = lookup[actual]
        anchors[split].append(dict(row, source_episode_index=episode,
                                   dataset_root=str(anchor_dataset), scene_group_id=group, split=split))
    options = {"horizon": args.horizon, "action_dim": args.action_dim,
               "min_visits": args.min_visits, "q_equal_epsilon": args.q_equal_epsilon,
               "scale_min_nodes": args.scale_min_nodes, "scale_floor": args.scale_floor,
               "temperature": args.temperature, "clip": args.advantage_clip, "camera_map": CAMERA_MAP}
    print(json.dumps({"event": "sources_validated", "jobs": len(jobs),
                      "anchors": len(anchor_rows), "source_root": str(source_root)}), flush=True)
    spec = {"baseline_plan": str(args.baseline_plan.resolve()),
            "baseline_plan_sha256": file_sha256(args.baseline_plan),
            "baseline": baseline, "options": options,
            "anchor_source_sha256": file_sha256(args.anchor_manifest),
            "evaluation_plan_sha256": {str(p.resolve()): file_sha256(p) for p in args.evaluation_plan},
            "protocol": protocol, "collection_protocol_sha256": digest_json(protocol),
            "checkpoint": checkpoint_spec(args.initial_checkpoint.resolve(),
                                          Path(protocol["deployment"]["checkpoint"]).resolve(),
                                          hash_weights=args.hash_checkpoint),
            "validation_scope": "held-out from this update; original base pretraining exposure unknown",
            "code_revision": code_revision()}
    write_json(stage / "experiment_spec.json", spec)
    write_json(stage / "split_registry.json", registry)
    for split in anchors:
        write_json(stage / f"anchor_{split}_view.json", {
            "source_manifest": str(args.anchor_manifest.resolve()), "episodes": anchors[split],
            "dataset_root": str(anchor_dataset), "split": split})
    records, exclusions, coverage = [], [], defaultdict(Counter)
    fingerprints = {}
    payloads = [{"job": job, "options": options, "source_root": str(source_root)} for job in jobs]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, result in enumerate(executor.map(audit_job, payloads), 1):
            records.extend(result["nodes"])
            exclusions.extend(result["excluded"])
            for depth, counts in result["coverage"].items():
                coverage[f"{result['task']}:{depth}"].update(counts)
            for path, fingerprint in {**result["source_arrays"], **result["metadata_sha256"]}.items():
                if path in fingerprints:
                    raise ValueError("Duplicate source file imported")
                fingerprints[path] = fingerprint
            inventory.setdefault("job_audits", []).append({k: result[k] for k in
                                                           ("job", "task", "success", "coverage")})
            if index % 10 == 0 or index == len(jobs):
                print(json.dumps({"event": "jobs_audited", "done": index, "total": len(jobs),
                                  "eligible_nodes": len(records)}), flush=True)
    records, stats = finalize_records(records, registry, options)
    counts = {split: Counter(row["task"] for row in records if row["split"] == split)
              for split in ("train", "val")}
    tasks = sorted({job["task"] for job in jobs})
    for task in tasks:
        for split in counts:
            if counts[split][task] == 0 or not any(row["task"] == task for row in anchors[split]):
                raise ValueError(f"Missing usable {task} {split} data")
    for split in counts:
        write_jsonl(stage / f"nodes_{split}.jsonl", [r for r in records if r["split"] == split])
    write_json(stage / "q_scale_stats.json", stats)
    write_jsonl(stage / "exclusions.jsonl", exclusions)
    write_json(stage / "coverage_by_task_depth.json", {k: dict(v) for k, v in sorted(coverage.items())})
    write_json(stage / "source_inventory.json", inventory)
    write_json(stage / "source_fingerprints.json", dict(sorted(fingerprints.items())))
    artifacts = {p.name: file_sha256(p) for p in sorted(stage.iterdir()) if p.name != "manifest.json"}
    manifest = {"schema_version": 1, "status": "completed", "data_ready": True,
                "source_root": str(source_root), "camera_map": CAMERA_MAP,
                "options": options, "tasks": tasks, "jobs": len(jobs),
                "nodes": {k: sum(v.values()) for k, v in counts.items()},
                "nodes_by_task": {k: dict(v) for k, v in counts.items()},
                "anchor_episodes": {k: len(v) for k, v in anchors.items()},
                "artifact_sha256": artifacts, "content_sha256": digest_json(artifacts),
                "scope": "raw data index; backend preprocessing and model training not validated"}
    write_json(stage / "manifest.json", manifest)
    stage.rename(destination)
    print(json.dumps({"event": "completed", "output": str(destination),
                      "nodes": manifest["nodes"], "anchors": manifest["anchor_episodes"]}), flush=True)
    return destination

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "baseline-plan", "anchor-manifest", "initial-checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, action="append", required=True,
                        help="Base run followed by completed unstable-scene replacement runs")
    parser.add_argument("--evaluation-plan", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--action-dim", type=int, default=14)
    parser.add_argument("--min-visits", type=int, default=1)
    parser.add_argument("--q-equal-epsilon", type=float, default=1e-6)
    parser.add_argument("--scale-min-nodes", type=int, default=32)
    parser.add_argument("--scale-floor", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--advantage-clip", type=float, default=3.0)
    parser.add_argument("--hash-checkpoint", action="store_true")
    prepare(parser.parse_args())

if __name__ == "__main__":
    main()
