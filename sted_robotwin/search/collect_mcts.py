from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time as _time
import traceback
from pathlib import Path
from time import time
from typing import Any

from sted_robotwin.config import deep_update, load_config
from sted_robotwin.data_types import CandidateAction, Observation
from sted_robotwin.envs import make_env_adapter
from sted_robotwin.policies.websocket_policy import make_candidate_sampler, make_proposal_generator
from sted_robotwin.search.mcts import CandidateGenerator
from sted_robotwin.search.mcts import MCTSConfig, MCTSTeacher
from sted_robotwin.utils import set_global_seed
from sted_robotwin.value.dataset import StEDShardWriter

class DenseRecordingError(RuntimeError):
    pass

def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect StED MCTS teacher targets.")
    parser.add_argument("--config", required=True, help="Path to a JSON/YAML experiment config.")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--episode-start", type=int, default=None)
    parser.add_argument("--max-decision-steps", type=int, default=None)
    parser.add_argument("--proposal-port", type=int, default=None)
    parser.add_argument("--output-dir", "--output", dest="output_dir", type=str, default=None)
    parser.add_argument("--q-guidance-checkpoint", type=str, default=None)
    parser.add_argument("--q-guidance-server", type=str, default=None)
    parser.add_argument("--search-workers", type=int, default=None)
    parser.add_argument("--num-simulations", type=int, default=None)
    parser.add_argument(
        "--stop-on-first-success",
        dest="stop_on_first_success",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override MCTS early stopping. Use --no-stop-on-first-success "
            "to consume the full simulation budget."
        ),
    )
    parser.add_argument(
        "--seed-offset",
        type=int,
        default=None,
        help="Override collect.seed_offset; episode i uses seed_offset + i.",
    )
    parser.add_argument(
        "--round-id",
        type=str,
        default=None,
        help="Override collect.round_id written into search metadata.",
    )
    parser.add_argument("--suite-task-names", type=str, default=None)
    parser.add_argument(
        "--dense-success",
        dest="dense_success",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable in-collector dense success-path recording.",
    )
    parser.add_argument(
        "--require-dense-success",
        dest="dense_required",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Fail the episode if dense success-path recording is incomplete.",
    )
    parser.add_argument(
        "--max-success-seeds",
        type=int,
        default=0,
        help=(
            "Stop collecting once this many seeds have yielded at least one "
            "recorded success path. 0 (default) keeps the historical behaviour "
            "of running every configured episode."
        ),
    )
    return parser

def main(args: argparse.Namespace | None = None) -> None:
    args = build_argparser().parse_args() if args is None else args
    cfg = load_config(args.config)
    set_global_seed(cfg.get("seed", 0))

    suite = cfg.get("suite", {})
    tasks = suite.get("tasks")
    if tasks:
        task_filter = _parse_suite_task_names(getattr(args, "suite_task_names", None))
        for task_index, task in enumerate(tasks):
            task_name = task["name"]
            if task_filter and task_name not in task_filter:
                continue
            task_cfg = deep_update(cfg, task.get("overrides", {}))
            task_cfg.pop("suite", None)
            collect_cfg = task_cfg.get("collect", {})
            output_root = Path(args.output_dir or collect_cfg.get("output_dir", "data/sted_mcts/suite"))
            task_cfg.setdefault("collect", {})["output_dir"] = str(output_root / task_name)
            print(f"[mcts-suite] task={task_name}")
            _collect_one(task_cfg, args, task_index=task_index, task_name=task_name, allow_output_override=False)
        return

    _collect_one(cfg, args, task_index=0, task_name=cfg.get("env", {}).get("task_name"),
                 allow_output_override=True)

def _collect_one(
    cfg: dict,
    args: argparse.Namespace,
    task_index: int,
    task_name: str | None,
    allow_output_override: bool,
) -> None:
    collect_cfg = dict(cfg.get("collect", {}))
    if args.episodes is not None:
        collect_cfg["episodes"] = int(args.episodes)
    if args.episode_start is not None:
        collect_cfg["episode_start"] = int(args.episode_start)
    if args.max_decision_steps is not None:
        collect_cfg["max_decision_steps"] = int(args.max_decision_steps)
    if args.output_dir is not None and allow_output_override:
        collect_cfg["output_dir"] = args.output_dir
    if args.proposal_port is not None:
        cfg.setdefault("proposal", {})["port"] = int(args.proposal_port)
    if args.num_simulations is not None:
        cfg.setdefault("mcts", {})["num_simulations"] = int(args.num_simulations)
    if args.stop_on_first_success is not None:
        cfg.setdefault("mcts", {})["stop_on_first_success"] = bool(args.stop_on_first_success)
    if args.seed_offset is not None:
        collect_cfg["seed_offset"] = int(args.seed_offset)
    if collect_cfg.get("seed_offset") in (None, ""):
        raise ValueError("Set the scene seed in collect.seed_offset, its environment variable, or --seed-offset")
    if args.round_id is not None:
        collect_cfg["round_id"] = str(args.round_id)
    if args.dense_success is not None:
        collect_cfg["dense_success"] = bool(args.dense_success)
    if args.dense_required is not None:
        collect_cfg["dense_required"] = bool(args.dense_required)

    episode_start = int(collect_cfg.get("episode_start", 0))
    episodes = int(collect_cfg.get("episodes", 1))
    output_dir = collect_cfg.get("output_dir", "data/sted_mcts")
    max_steps = collect_cfg.get("max_decision_steps")
    save_candidate_filter = str(collect_cfg.get("save_candidate_filter", "visited"))
    search_workers = int(
        args.search_workers
        if args.search_workers is not None
        else collect_cfg.get("search_workers", 1)
    )
    num_simulations = int(cfg.get("mcts", {}).get("num_simulations", 64))
    max_depth = int(cfg.get("mcts", {}).get("max_depth", 100))
    round_id = str(collect_cfg.get("round_id") or "")
    max_success_seeds = int(getattr(args, "max_success_seeds", 0) or 0)
    dense_success = bool(collect_cfg.get("dense_success", True))
    dense_required = bool(collect_cfg.get("dense_required", dense_success))
    cfg["collect"] = collect_cfg

    save_format = str(collect_cfg.get("save_format", "npz")).lower()
    if save_format != "npz":
        raise ValueError(f"collect.save_format must be 'npz', got {save_format!r}")

    env = None
    mcts = None
    if search_workers <= 1:
        env = make_env_adapter(cfg["env"])
        proposal = make_proposal_generator(cfg["proposal"])
        sampler = make_candidate_sampler(cfg["candidate"], proposal)
        sampler = _maybe_build_q_guided_generator(
            sampler,
            cfg,
            getattr(args, "q_guidance_checkpoint", None),
            server_url=getattr(args, "q_guidance_server", None),
        )
        mcts = MCTSTeacher(env, sampler, MCTSConfig(**cfg.get("mcts", {})))
        env_name = str(env.name)
    else:
        env_name = str(cfg.get("env", {}).get("name", "robotwin"))
        print(
            f"[mcts-parallel] workers={search_workers} "
            f"num_simulations={num_simulations} per_worker={max(1, num_simulations // search_workers)}",
            flush=True,
        )

    try:
        completed_episodes = _read_existing_episodes(output_dir)
        if completed_episodes:
            print(
                f"[mcts-resume] output_dir={output_dir} "
                f"skip_episodes={sorted(completed_episodes)}"
            )
        success_seeds = _count_existing_success_seeds(output_dir)
        if max_success_seeds > 0:
            print(
                f"[mcts-success-cap] output_dir={output_dir} "
                f"already_success_seeds={success_seeds} target={max_success_seeds}",
                flush=True,
            )
        for episode in range(episode_start, episode_start + episodes):
            if episode in completed_episodes:
                continue
            removed_partial = _discard_partial_episode(output_dir, episode)
            if removed_partial:
                print(
                    f"[mcts-resume] output_dir={output_dir} episode={episode} "
                    f"removed_partial_records={removed_partial}"
                )
            task_seed_stride = int(collect_cfg.get("task_seed_stride", 1000))
            base_seed = (
                int(collect_cfg.get("seed_offset", 0))
                + episode
                + int(task_index) * task_seed_stride
            )
            unstable_retries = int(collect_cfg.get("unstable_seed_retries", 20))
            retry_stride = int(collect_cfg.get("unstable_seed_retry_stride", 10000))
            skip_unstable_seed = bool(collect_cfg.get("skip_unstable_seeds", False))
            if search_workers > 1:
                _collect_episode_parallel(
                    cfg=cfg,
                    episode=episode,
                    base_seed=base_seed,
                    task_index=task_index,
                    task_name=task_name,
                    num_simulations=num_simulations,
                    search_workers=search_workers,
                    unstable_retries=unstable_retries,
                    retry_stride=retry_stride,
                    output_dir=output_dir,
                    save_candidate_filter=save_candidate_filter,
                    env_name=env_name,
                    max_steps=max_steps,
                    max_depth=max_depth,
                    round_id=round_id,
                )
                continue
            obs = None
            seed = base_seed
            skipped_unstable = False
            for seed_attempt in range(unstable_retries + 1):
                seed = base_seed + seed_attempt * retry_stride
                try:
                    obs = env.reset(seed=seed)
                    break
                except Exception as exc:
                    if not _is_unstable_error(exc):
                        raise
                    try:
                        env.close()
                    except Exception:
                        pass
                    if seed_attempt >= unstable_retries:
                        if skip_unstable_seed:
                            _write_episode_complete(
                                output_dir,
                                {
                                    "record_type": "episode_complete",
                                    "episode_id": int(episode),
                                    "round_id": round_id,
                                    "task_name": task_name,
                                    "task_index": int(task_index),
                                    "seed": int(base_seed),
                                    "requested_seed": int(base_seed),
                                    "actual_seed": int(seed),
                                    "status": "unstable_scene_skipped",
                                    "seed_attempts": int(seed_attempt + 1),
                                    "error": str(exc).replace("\n", " "),
                                },
                            )
                            label = "" if task_name is None else f" task={task_name}"
                            reason = str(exc).replace("\n", " ")
                            print(
                                f"[mcts-seed-skip]{label} "
                                f"episode={episode} requested_seed={base_seed} actual_seed={seed} "
                                f"reason={reason}",
                                flush=True,
                            )
                            skipped_unstable = True
                            break
                        raise
                    message = str(exc).replace("\n", " ")
                    label = "" if task_name is None else f" task={task_name}"
                    print(
                        f"[mcts-seed-retry]{label} episode={episode} "
                        f"seed={seed} next_seed={seed + retry_stride} "
                        f"reason={message}"
                    )
            if skipped_unstable:
                continue
            if obs is None:
                raise RuntimeError(f"failed to reset episode {episode} after seed retries")
            audit_enabled = bool(collect_cfg.get("save_audits", False))
            if audit_enabled:
                from sted_robotwin.search.audit import scene_audit, write_json

                write_json(Path(output_dir) / "initial_scene_audit.json",
                           scene_audit(obs, cfg["env"]["task_name"], seed))
            started = _time.monotonic()
            targets = mcts.search_all_targets(
                obs,
                sim_trace_path=Path(output_dir) / "simulation_results.jsonl" if audit_enabled else None,
                trace_context={"task": cfg["env"]["task_name"], "seed": seed, "episode_id": episode},
            )
            dense_stats = _record_dense_success(
                env=env,
                root=getattr(mcts, "last_root", None),
                task_name=task_name,
                episode_id=episode,
                seed=seed,
                worker_id=0,
                collect_cfg=collect_cfg,
                instruction=getattr(obs, "language", None),
                enabled=dense_success,
                required=dense_required,
            )
            if int(dict(dense_stats or {}).get("paths", 0) or 0) > 0:
                success_seeds += 1
                if max_success_seeds > 0 and success_seeds >= max_success_seeds:
                    print(
                        f"[mcts-success-cap] reached {success_seeds}/{max_success_seeds} "
                        f"success seeds; stopping collection",
                        flush=True,
                    )
                    break
            _save_search_targets(
                targets=targets,
                output_dir=output_dir,
                save_candidate_filter=save_candidate_filter,
                env_name=env_name,
                episode=episode,
                seed=seed,
                task_index=task_index,
                task_name=task_name,
                max_steps=max_steps,
                max_depth=max_depth,
                search_workers=1,
                round_id=round_id,
                dense_stats=dense_stats,
            )
            if audit_enabled:
                from sted_robotwin.search.audit import export_tree, write_json

                tree = export_tree(mcts.last_root)
                write_json(Path(output_dir) / "tree.json", tree)
                traces = [json.loads(line) for line in
                          (Path(output_dir) / "simulation_results.jsonl").read_text().splitlines()]
                successes = [row["sim_number"] for row in traces if row["success"]]
                write_json(Path(output_dir) / "result.json", {
                    "task": cfg["env"]["task_name"], "requested_seed": base_seed,
                    "actual_seed": seed, "episode_id": episode,
                    "simulations_executed": len(traces), "max_simulations": num_simulations,
                    "root_visits": int(mcts.last_root.visit_count),
                    "stop_on_first_success": bool(cfg["mcts"].get("stop_on_first_success", True)),
                    "success": bool(successes), "first_success_sim": min(successes) if successes else None,
                    "stop_reason": "budget_exhausted" if len(traces) == num_simulations else "first_success",
                    "elapsed_s": _time.monotonic() - started, "tree_nodes": len(tree["nodes"]),
                    "dense_stats": dense_stats, "deployment": cfg.get("deployment", {}),
                })
    finally:
        if env is not None:
            env.close()

def _validate_episode_targets(targets: list[Any], episode: int) -> None:
    seen: set[tuple[int, int]] = set()
    by_worker: dict[int, dict[int, dict[str, Any]]] = {}
    for index, target in enumerate(targets):
        meta = getattr(target, "metadata", {}) or {}
        worker_id = int(meta.get("worker_id", 0))
        node_id = int(meta.get("node_id", index))
        key = (worker_id, node_id)
        if key in seen:
            raise ValueError(
                f"episode {episode}: duplicate (worker_id={worker_id}, node_id={node_id}) "
                f"at target index {index}; refusing to persist a corrupted manifest"
            )
        seen.add(key)
        by_worker.setdefault(worker_id, {})[node_id] = meta
    for worker_id, node_id in sorted(seen):
        meta = by_worker[worker_id][node_id]
        parent_id = meta.get("parent_node_id")
        if parent_id is None:
            continue
        if int(parent_id) not in by_worker[worker_id]:
            raise ValueError(
                f"episode {episode}: worker {worker_id} node {node_id} references "
                f"parent {parent_id} outside its own tree; refusing corrupted manifest"
            )

def _record_dense_success(
    *,
    env: Any,
    root: Any,
    task_name: str | None,
    episode_id: int,
    seed: int,
    worker_id: int,
    collect_cfg: dict,
    instruction: str | None = None,
    enabled: bool = True,
    required: bool = True,
) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "enabled": bool(enabled),
        "required": bool(required),
        "ok": True,
        "paths": 0,
        "expected_paths": 0,
        "segments": 0,
        "dropped_paths": 0,
    }
    if not enabled:
        return stats
    if root is None:
        return stats
    sink = None
    try:
        from sted_robotwin.search.success_paths import (
            collect_tree_index,
            extract_success_paths,
            replay_segment_frames,
            unique_segment_chunks,
        )
        from sted_robotwin.search.success_segment_sink import SuccessSegmentSink
    except Exception as exc:
        stats["ok"] = False
        stats["error"] = f"{type(exc).__name__}: {exc}"
        message = f"[dense-success] module unavailable ({exc})"
        if required:
            raise DenseRecordingError(message) from exc
        print(message + "; skipping", flush=True)
        return stats
    try:
        paths = extract_success_paths(root)
        stats["expected_paths"] = len(paths)
        if not paths:
            return stats
        index = collect_tree_index(root)
        dense_dir = Path(
            str(
                collect_cfg.get("dense_output_dir")
                or (Path(str(collect_cfg.get("output_dir", "data/sted_mcts"))) / "dense")
            )
        )
        sink = SuccessSegmentSink(
            dense_dir / f"worker_{int(worker_id)}",
            fps=int(collect_cfg.get("dense_fps", 30)),
        )
        sink.set_episode_instruction(instruction)
        label = "" if task_name is None else f" task={task_name}"
        task = str(task_name or "robotwin task")
        seg_episodes: dict[tuple[int, int], int] = {}
        for key, chunk in unique_segment_chunks(paths, index).items():
            node = index[int(key[0])]
            frames, replay_done, replay_success = replay_segment_frames(
                env, node.state, chunk
            )
            if frames is None:
                continue
            episode_index = sink.write_segment(
                frames,
                task=task,
                meta={
                    "worker_id": int(worker_id),
                    "episode_id": int(episode_id),
                    "seed": int(seed),
                    "node_id": int(key[0]),
                    "edge_index": int(key[1]),
                    "task": task,
                    "replay_done": bool(replay_done),
                    "replay_success": bool(replay_success),
                    "num_frames": int(frames["action"].shape[0]),
                },
            )
            if episode_index is not None:
                seg_episodes[(int(key[0]), int(key[1]))] = int(episode_index)
        path_records = []
        for path_id, path in enumerate(paths):
            if not all(tuple(seg) in seg_episodes for seg in path.segments):
                stats["dropped_paths"] += 1
                continue
            path_records.append(
                {
                    "worker_id": int(worker_id),
                    "episode_id": int(episode_id),
                    "seed": int(seed),
                    "path_id": int(path_id),
                    "segments": [[int(n), int(e)] for n, e in path.segments],
                    "final_reward": float(path.final_reward),
                    "depth": int(path.depth),
                }
            )
        sink.write_paths(path_records)
        stats["paths"] = len(path_records)
        stats["segments"] = len(seg_episodes)
        complete = bool(stats["dropped_paths"] == 0)
        if not complete:
            stats["ok"] = False
            stats["error"] = (
                f"{stats['dropped_paths']} of {stats['expected_paths']} successful paths "
                "lost one or more dense segments"
            )
        sink.finalize()
        sink.write_episode_complete(
            {
                "worker_id": int(worker_id),
                "episode_id": int(episode_id),
                "seed": int(seed),
                "expected_paths": int(stats["expected_paths"]),
                "paths_written": int(stats["paths"]),
                "segments_written": int(stats["segments"]),
                "dropped_paths": int(stats["dropped_paths"]),
                "complete": complete,
                "timestamp": time(),
            }
        )
        if not complete and required:
            raise DenseRecordingError(
                f"dense success recording incomplete for episode={episode_id}: {stats['error']}"
            )
        print(
            f"[dense-success]{label} episode={episode_id} worker={worker_id} "
            f"paths={stats['paths']} segments={stats['segments']} "
            f"dropped={stats['dropped_paths']}",
            flush=True,
        )
    except Exception as exc:
        stats["ok"] = False
        stats["error"] = f"{type(exc).__name__}: {exc}"
        if required:
            raise DenseRecordingError(
                f"dense success recording failed for episode={episode_id}: {exc}"
            ) from exc
        print("[dense-success] recording failed; continuing collection", flush=True)
        traceback.print_exc()
    finally:
        if sink is not None:
            try:
                sink.finalize()
            except Exception as exc:
                stats["ok"] = False
                stats["error"] = f"{type(exc).__name__}: {exc}"
                if required:
                    raise DenseRecordingError(
                        f"dense success writer finalization failed for episode={episode_id}: {exc}"
                    ) from exc
    return stats

def _save_search_targets(

    *,
    targets: list[Any],
    output_dir: str,
    save_candidate_filter: str,
    env_name: str,
    episode: int,
    seed: int,
    task_index: int,
    task_name: str | None,
    max_steps: Any,
    max_depth: int,
    search_workers: int = 1,
    round_id: str | None = None,
    dense_stats: dict[str, Any] | None = None,
) -> None:
    _validate_episode_targets(targets, episode)
    saved_nodes = 0
    skipped_zero_visit_targets = 0
    seen_keys: set[tuple[int, int, int]] = set()
    with StEDShardWriter(output_dir, candidate_filter=save_candidate_filter) as writer:
        for save_index, target in enumerate(targets):
            node_id = int(target.metadata.get("node_id", save_index))
            worker_id = int(target.metadata.get("worker_id", 0))
            global_node_id = worker_id * 1_000_000 + node_id
            target.metadata["worker_id"] = worker_id
            target.metadata["node_id_local"] = node_id
            target.metadata["global_node_id"] = global_node_id
            if round_id:
                target.metadata["round_id"] = str(round_id)
            target.metadata["task_index"] = int(task_index)
            if task_name is not None:
                target.metadata["task_name"] = task_name
            key = (int(episode), worker_id, node_id)
            if key in seen_keys:
                raise RuntimeError(
                    f"duplicate (episode, worker_id, node_id) key {key} inside one "
                    "search batch; refusing to write corrupted manifest"
                )
            seen_keys.add(key)
            sample_id = writer.write(
                target,
                env_name=env_name,
                episode_id=episode,
                step_index=global_node_id,
                outcome={
                    "search_only": True,
                    "save_index": int(save_index),
                    "node_id": node_id,
                    "worker_id": worker_id,
                    "global_node_id": global_node_id,
                    "round_id": round_id,
                    "depth": target.metadata.get("depth"),
                    "env_step_index": int(target.observation.step_index),
                    "node_visits": target.metadata.get("node_visits"),
                    "terminal": target.metadata.get("terminal"),
                    "seed": int(seed),
                },
            )
            if sample_id is None:
                skipped_zero_visit_targets += 1
            else:
                saved_nodes += 1
    ignored = "" if max_steps is None else f" max_decision_steps_ignored={max_steps}"
    label = "" if task_name is None else f" task={task_name}"
    skipped = (
        ""
        if skipped_zero_visit_targets == 0
        else f" skipped_zero_visit_targets={skipped_zero_visit_targets}"
    )
    print(
        f"[mcts]{label} episode={episode} saved_nodes={saved_nodes} "
        f"raw_targets={len(targets)} max_depth={max_depth} "
        f"search_only=True save_candidate_filter={save_candidate_filter}"
        f"{skipped}{ignored}",
        flush=True,
    )
    _write_episode_complete(
        output_dir,
        {
            "record_type": "episode_complete",
            "episode_id": int(episode),
            "round_id": round_id,
            "task_name": task_name,
            "task_index": int(task_index),
            "seed": int(seed),
            "saved_nodes": int(saved_nodes),
            "raw_targets": int(len(targets)),
            "skipped_zero_visit_targets": int(skipped_zero_visit_targets),
            "save_candidate_filter": save_candidate_filter,
            "search_workers": int(search_workers),
            "dense_stats": dense_stats or {},
            "timestamp": time(),
        },
    )

def _parallel_search_worker(
    cfg: dict,
    seed_candidates: list[int],
    num_simulations: int,
    worker_id: int,
    queue: Any,
    episode_id: int = 0,
) -> None:
    try:
        set_global_seed(int(cfg.get("seed", 0)) + int(worker_id) * 7919)
        env = make_env_adapter(cfg["env"])
        obs = None
        seed = None
        for seed in seed_candidates:
            try:
                obs = env.reset(seed=seed)
                break
            except Exception as exc:
                if not _is_unstable_error(exc):
                    raise
                try:
                    env.close()
                except Exception:
                    pass
        if obs is None:
            raise RuntimeError(f"worker {worker_id} failed to reset after seed retries")
        proposal = make_proposal_generator(cfg["proposal"])
        sampler = make_candidate_sampler(cfg["candidate"], proposal)
        sampler = _maybe_build_q_guided_generator(sampler, cfg, None, None)
        mcts_cfg = dict(cfg.get("mcts", {}))
        mcts_cfg["num_simulations"] = int(num_simulations)
        mcts = MCTSTeacher(env, sampler, MCTSConfig(**mcts_cfg))
        targets = mcts.search_all_targets(obs)
        dense_stats = _record_dense_success(
            env=env,
            root=getattr(mcts, "last_root", None),
            task_name=str(cfg.get("env", {}).get("task_name") or "robotwin task"),
            episode_id=int(episode_id),
            seed=int(seed) if seed is not None else -1,
            worker_id=int(worker_id),
            collect_cfg=dict(cfg.get("collect", {})),
            instruction=getattr(obs, "language", None),
            enabled=bool(cfg.get("collect", {}).get("dense_success", True)),
            required=bool(
                cfg.get("collect", {}).get(
                    "dense_required",
                    cfg.get("collect", {}).get("dense_success", True),
                )
            ),
        )
        for target in targets:
            target.metadata["worker_id"] = int(worker_id)
            target.state = None
        env.close()
        queue.put(
            {
                "worker_id": int(worker_id),
                "seed": int(seed),
                "targets": targets,
                "dense_stats": dense_stats,
                "error": None,
            }
        )
    except Exception:
        queue.put(
            {
                "worker_id": int(worker_id),
                "seed": None,
                "targets": None,
                "error": traceback.format_exc(),
            }
        )

def _collect_episode_parallel(
    *,
    cfg: dict,
    episode: int,
    base_seed: int,
    task_index: int,
    task_name: str | None,
    num_simulations: int,
    search_workers: int,
    unstable_retries: int,
    retry_stride: int,
    output_dir: str,
    save_candidate_filter: str,
    env_name: str,
    max_steps: Any,
    max_depth: int,
    round_id: str | None = None,
) -> None:
    ctx = multiprocessing.get_context("spawn")
    result_timeout = float(cfg.get("collect", {}).get("parallel_result_timeout_s", 2400))
    seed_candidates = [
        int(base_seed) + attempt * int(retry_stride)
        for attempt in range(int(unstable_retries) + 1)
    ]
    per_worker = max(1, int(num_simulations) // int(search_workers))
    procs: list[Any] = []
    queues: list[Any] = []
    for worker_id in range(int(search_workers)):
        queue = ctx.Queue()
        queues.append(queue)
        procs.append(
            ctx.Process(
                target=_parallel_search_worker,
                args=(cfg, seed_candidates, per_worker, worker_id, queue, episode),
            )
        )
    for proc in procs:
        proc.start()
    print(
        f"[mcts-parallel] episode={episode} workers={len(procs)} "
        f"per_worker_sims={per_worker}",
        flush=True,
    )
    results: list[dict[str, Any] | None] = [None] * len(procs)
    stuck: list[int] = []
    pending = set(range(len(procs)))
    deadline = _time.monotonic() + result_timeout
    while pending and _time.monotonic() < deadline:
        for worker_id in list(pending):
            try:
                results[worker_id] = queues[worker_id].get_nowait()
                pending.remove(worker_id)
            except Exception:
                pass
        if pending:
            _time.sleep(2)
    for worker_id in list(pending):
        stuck.append(worker_id)
        procs[worker_id].terminate()
        procs[worker_id].join(timeout=15)
        if procs[worker_id].is_alive():
            procs[worker_id].kill()
        print(
            f"[mcts-parallel] WARNING worker={worker_id} timed out after "
            f"{result_timeout:.0f}s; terminating and continuing without it",
            flush=True,
        )
    for proc in procs:
        proc.join()
    results = [result for result in results if result is not None]
    if not results:
        raise RuntimeError(f"parallel search failed for episode {episode}: all workers timed out")
    errors = [str(result["error"]) for result in results if result.get("error")]
    for result in results:
        status = "ok" if not result.get("error") else "FAILED"
        print(
            f"[mcts-parallel] worker={result.get('worker_id')} status={status} "
            f"targets={len(result.get('targets') or [])}",
            flush=True,
        )
    dense_required = bool(
        cfg.get("collect", {}).get(
            "dense_required",
            cfg.get("collect", {}).get("dense_success", True),
        )
    )
    if stuck and dense_required:
        raise DenseRecordingError(
            f"parallel search episode {episode} has timed-out workers while dense recording is required: "
            f"{stuck}"
        )
    if errors and dense_required:
        raise DenseRecordingError(
            f"parallel search episode {episode} has worker failures while dense recording is required:\n"
            + "\n---\n".join(errors)
        )
    if errors:
        ok_results = [result for result in results if not result.get("error")]
        if not ok_results:
            raise RuntimeError(
                f"parallel search failed for episode {episode}:\n" + "\n---\n".join(errors)
            )
        print(
            f"[mcts-parallel] WARNING episode={episode} workers_failed={len(errors)}; "
            "continuing with successful workers",
            flush=True,
        )
        results = ok_results
    used_seed = max(int(result["seed"]) for result in results)
    targets: list[Any] = []
    for result in results:
        targets.extend(result["targets"])
    print(
        f"[mcts-parallel] episode={episode} workers={len(results)} "
        f"workers_total={len(procs)} stuck={stuck} total_targets={len(targets)} seed={used_seed}",
        flush=True,
    )
    dense_stats = {
        "enabled": bool(cfg.get("collect", {}).get("dense_success", True)),
        "required": dense_required,
        "ok": all(bool(result.get("dense_stats", {}).get("ok", True)) for result in results),
        "paths": int(sum(int(result.get("dense_stats", {}).get("paths", 0) or 0) for result in results)),
        "expected_paths": int(
            sum(int(result.get("dense_stats", {}).get("expected_paths", 0) or 0) for result in results)
        ),
        "segments": int(sum(int(result.get("dense_stats", {}).get("segments", 0) or 0) for result in results)),
        "dropped_paths": int(
            sum(int(result.get("dense_stats", {}).get("dropped_paths", 0) or 0) for result in results)
        ),
    }
    _save_search_targets(
        targets=targets,
        output_dir=output_dir,
        save_candidate_filter=save_candidate_filter,
        env_name=env_name,
        episode=episode,
        seed=used_seed,
        task_index=task_index,
        task_name=task_name,
        max_steps=max_steps,
        max_depth=max_depth,
        search_workers=int(search_workers),
        round_id=round_id,
        dense_stats=dense_stats,
    )

def _count_existing_success_seeds(output_dir: str | Path) -> int:
    root = Path(output_dir)
    seeds: set[int] = set()
    for paths_file in sorted(root.glob("dense/worker_*/success_paths.jsonl")):
        marker_file = paths_file.with_name("success_episodes.jsonl")
        complete_by_episode_seed: dict[tuple[int, int], bool] | None = None
        if marker_file.exists():
            complete_by_episode_seed = {}
            for marker_line in marker_file.read_text(encoding="utf-8").splitlines():
                if not marker_line.strip():
                    continue
                try:
                    marker = json.loads(marker_line)
                    key = (int(marker["episode_id"]), int(marker.get("seed", -1)))
                    complete_by_episode_seed[key] = bool(marker.get("complete", False))
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    continue
        try:
            for line in paths_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if complete_by_episode_seed is not None:
                    try:
                        key = (int(record["episode_id"]), int(record.get("seed", -1)))
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not complete_by_episode_seed.get(key, False):
                        continue
                seed = record.get("seed")
                if seed is not None:
                    seeds.add(int(seed))
        except OSError:
            continue
    return len(seeds)

def _read_existing_episodes(output_dir: str | Path) -> set[int]:
    complete_path = Path(output_dir) / "episode_done.jsonl"
    if complete_path.exists():
        return _read_episode_complete_markers(complete_path)

    manifest_path = Path(output_dir) / "manifest.jsonl"
    if not manifest_path.exists():
        return set()
    print(
        f"[mcts-resume] legacy manifest resume for {output_dir}; "
        "episode_done.jsonl not found"
    )
    episodes: set[int] = set()
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        episode_id = record.get("episode_id")
        if episode_id is not None:
            episodes.add(int(episode_id))
    return episodes

def _read_episode_complete_markers(path: str | Path) -> set[int]:
    episodes: set[int] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("record_type") not in {None, "episode_complete"}:
            continue
        episode_id = record.get("episode_id")
        if episode_id is not None:
            episodes.add(int(episode_id))
    return episodes

def _write_episode_complete(output_dir: str | Path, record: dict) -> None:
    path = Path(output_dir) / "episode_done.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())

def _is_unstable_error(exc: Exception) -> bool:
    if exc.__class__.__name__ == "UnStableError":
        return True
    return "Objects is unstable" in str(exc)

def _parse_suite_task_names(value: str | None) -> set[str]:
    if not value:
        return set()
    return {item.strip() for item in value.split(",") if item.strip()}

class QGuidedCandidateGenerator:

    def __init__(
        self,
        base_generator: CandidateGenerator,
        scorer: Any,
        prior_mix_weight: float = 0.5,
        softmax_temperature: float = 1.0,
        trace_path: str | Path | None = None,
    ) -> None:
        self.base_generator = base_generator
        self.scorer = scorer
        self.prior_mix_weight = min(max(float(prior_mix_weight), 0.0), 1.0)
        self.softmax_temperature = max(float(softmax_temperature), 1e-6)
        self.trace_path = None if trace_path is None else Path(trace_path)
        self.expansions = 0

    def generate(self, observation: Observation, num_candidates: int | None = None) -> list[CandidateAction]:
        import numpy as np

        candidates = self.base_generator.generate(observation, num_candidates=num_candidates)
        if not candidates:
            return candidates

        scores = np.asarray(self.scorer.score_candidates(observation, candidates), dtype=np.float32).reshape(-1)
        if scores.shape[0] != len(candidates):
            raise ValueError(
                f"Q guidance produced {scores.shape[0]} scores for {len(candidates)} candidates."
            )
        if not np.isfinite(scores).all():
            raise ValueError("Q guidance returned non-finite scores")

        proposal_priors = np.asarray([max(float(candidate.prior), 0.0) for candidate in candidates], dtype=np.float32)
        proposal_priors = _normalize_distribution(proposal_priors)
        q_priors = _softmax(scores / self.softmax_temperature)
        mixed_priors = _normalize_distribution(
            (1.0 - self.prior_mix_weight) * proposal_priors + self.prior_mix_weight * q_priors
        )

        for index, candidate in enumerate(candidates):
            metadata = dict(candidate.metadata)
            metadata.update(
                {
                    "q_guidance_enabled": True,
                    "proposal_prior": float(proposal_priors[index]),
                    "q_score": float(scores[index]),
                    "q_prior": float(q_priors[index]),
                    "mixed_prior": float(mixed_priors[index]),
                    "q_guidance_prior_mix_weight": float(self.prior_mix_weight),
                    "q_guidance_softmax_temperature": float(self.softmax_temperature),
                }
            )
            candidate.metadata = metadata
            candidate.prior = float(mixed_priors[index])
        self.expansions += 1
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            shape = list(np.stack([candidate.actions for candidate in candidates]).shape)
            row = {"expansion": self.expansions, "step_index": observation.step_index,
                   "candidate_shape": shape, "q_scores": scores.tolist(),
                   "proposal_priors": proposal_priors.tolist(), "q_priors": q_priors.tolist(),
                   "mixed_priors": mixed_priors.tolist()}
            with self.trace_path.open("a") as handle:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
            if self.expansions == 1:
                from sted_robotwin.search.audit import write_json

                write_json(self.trace_path.parent / "root_q_guidance_audit.json", row)
                print(f"[root-q-audit] candidate_shape={shape} finite=True prior_sum={mixed_priors.sum():.6f}", flush=True)
        return candidates

def _maybe_build_q_guided_generator(
    sampler: CandidateGenerator,
    cfg: dict,
    checkpoint_override: str | None,
    server_url: str | None = None,
) -> CandidateGenerator:
    guidance_cfg = dict(cfg.get("search_guidance", {}))
    checkpoint = checkpoint_override or guidance_cfg.get("checkpoint")
    server_url = server_url or guidance_cfg.get("server_url")
    enabled = bool(guidance_cfg.get("enabled", False) or checkpoint or server_url)
    if not enabled:
        return sampler
    image_names = guidance_cfg.get("image_names") or cfg.get("eval", {}).get("image_names")
    prior_mix_weight = float(guidance_cfg.get("prior_mix_weight", 0.5))
    softmax_temperature = float(guidance_cfg.get("softmax_temperature", 1.0))

    if server_url:
        from sted_robotwin.value.q_utils import RemoteQScorer

        scorer = RemoteQScorer(server_url, image_names=image_names)
        print(
            "[q-guidance] remote_server="
            f"{server_url} prior_mix_weight={prior_mix_weight} "
            f"softmax_temperature={softmax_temperature} image_names={image_names}",
            flush=True,
        )
        return QGuidedCandidateGenerator(
            sampler,
            scorer,
            prior_mix_weight=prior_mix_weight,
            softmax_temperature=softmax_temperature,
            trace_path=(Path(cfg["collect"]["output_dir"]) / "q_guidance_trace.jsonl"
                        if cfg.get("collect", {}).get("save_audits") else None),
        )

    if not checkpoint:
        raise ValueError("search_guidance.enabled=true requires --q-guidance-checkpoint or search_guidance.checkpoint.")

    import torch

    from sted_robotwin.value.q_network import MultimodalQNetwork, QNetworkConfig
    from sted_robotwin.value.q_utils import QBatchScorer, prepare_processor_for_soft_tokens

    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path
    payload = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = QNetworkConfig(**payload["model_config"])
    model = MultimodalQNetwork(model_cfg)
    processor = None
    if model_cfg.use_qwen:
        try:
            from transformers import AutoProcessor
        except ImportError as exc:
            raise ImportError("Q-guided search with use_qwen=true requires transformers.") from exc
        processor = AutoProcessor.from_pretrained(model_cfg.vlm_model_name, trust_remote_code=True)
        prepare_processor_for_soft_tokens(processor, model)
    model.load_state_dict(payload["model"])
    scorer = QBatchScorer(
        model,
        device=guidance_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
        processor=processor,
        image_names=guidance_cfg.get("image_names") or cfg.get("eval", {}).get("image_names"),
    )
    print(
        "[q-guidance] "
        f"checkpoint={checkpoint_path} "
        f"prior_mix_weight={prior_mix_weight} "
        f"softmax_temperature={softmax_temperature} "
        f"device={scorer.device}",
        flush=True,
    )
    return QGuidedCandidateGenerator(
        sampler,
        scorer,
        prior_mix_weight=prior_mix_weight,
        softmax_temperature=softmax_temperature,
    )

def build_guided_generator_from_model(
    base_sampler: CandidateGenerator,
    q_model: Any,
    processor: Any | None,
    device: str,
    image_names: list[str] | None,
    prior_mix_weight: float = 0.5,
    softmax_temperature: float = 1.0,
) -> CandidateGenerator:
    from sted_robotwin.value.q_utils import QBatchScorer

    scorer = QBatchScorer(
        q_model,
        device=device,
        processor=processor,
        image_names=image_names,
    )
    return QGuidedCandidateGenerator(
        base_sampler,
        scorer,
        prior_mix_weight=prior_mix_weight,
        softmax_temperature=softmax_temperature,
    )

def _normalize_distribution(values):
    import numpy as np

    values = np.asarray(values, dtype=np.float32)
    total = float(values.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full_like(values, 1.0 / max(int(values.size), 1), dtype=np.float32)
    return values / total

def _softmax(values):
    import numpy as np

    values = np.asarray(values, dtype=np.float32)
    values = values - np.max(values)
    exp_values = np.exp(values)
    return _normalize_distribution(exp_values)

def _discard_partial_episode(output_dir: str | Path, episode_id: int) -> int:
    root = Path(output_dir)
    manifest_path = root / "manifest.jsonl"
    if not manifest_path.exists():
        return 0

    kept_lines: list[str] = []
    removed = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            kept_lines.append(line)
            continue
        if record.get("episode_id") != int(episode_id):
            kept_lines.append(line)
            continue
        removed += 1
        array_path = record.get("array_path")
        if array_path:
            path = Path(array_path)
            if not path.is_absolute():
                path = root / path
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    if removed:
        tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
        tmp_path.write_text(
            "".join(f"{line}\n" for line in kept_lines),
            encoding="utf-8",
        )
        tmp_path.replace(manifest_path)
    return removed

if __name__ == "__main__":
    main()
