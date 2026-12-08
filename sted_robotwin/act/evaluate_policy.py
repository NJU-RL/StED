from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import time

from sted_robotwin.config import deep_update, load_config
from sted_robotwin.envs import make_env_adapter
from sted_robotwin.act.rerank_policy import DirectPolicySelector, QSelector
from sted_robotwin.policies.websocket_policy import make_candidate_sampler, make_proposal_generator
from sted_robotwin.value.q_network import MultimodalQNetwork, QNetworkConfig
from sted_robotwin.value.q_utils import prepare_processor_for_soft_tokens

def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Pure Q Selection in a simulator.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--episode-start", type=int, default=None)
    parser.add_argument("--summary-output", default=None)
    parser.add_argument("--q-server-url", default=None)
    parser.add_argument(
        "--no-q",
        action="store_true",
        help="Bypass Q reranking: execute the raw pi0.5 proposal directly.",
    )
    return parser

def main(args: argparse.Namespace | None = None) -> None:
    import torch

    args = build_argparser().parse_args() if args is None else args
    cfg = load_config(args.config)
    _reset_q_trace_output(args, cfg)

    q_server_url = getattr(args, "q_server_url", None)
    if args.no_q:
        model = None
        processor = None
    else:
        if not args.checkpoint and not q_server_url:
            raise SystemExit("--checkpoint is required unless --no-q is given.")
        if q_server_url:
            model = None
            processor = None
        else:
            checkpoint = torch.load(args.checkpoint, map_location="cpu")
            model_cfg = QNetworkConfig(**checkpoint["model_config"])
            model = MultimodalQNetwork(model_cfg)
            processor = _build_processor(model_cfg) if model_cfg.use_qwen else None
            if processor is not None:
                prepare_processor_for_soft_tokens(processor, model)
            model.load_state_dict(checkpoint["model"])

    suite = cfg.get("suite", {})
    tasks = suite.get("tasks")
    if tasks:
        task_summaries = []
        for task_index, task in enumerate(tasks):
            task_name = str(task["name"])
            task_cfg = deep_update(cfg, task.get("overrides", {}))
            task_cfg.pop("suite", None)
            task_cfg.setdefault("env", {})["task_name"] = task_name
            print(f"[act-suite] task={task_name}")
            task_summaries.append(
                _evaluate_one_task(
                    task_cfg,
                    args,
                    model,
                    processor,
                    task_name=task_name,
                    task_index=task_index,
                )
            )
        total_successes = sum(int(item["successes"]) for item in task_summaries)
        total_episodes = sum(int(item["episodes"]) for item in task_summaries)
        summary = {
            "checkpoint": str(args.checkpoint),
            "config": str(args.config),
            "timestamp": time(),
            "tasks": task_summaries,
            "successes": int(total_successes),
            "episodes": int(total_episodes),
            "success_rate": float(total_successes / max(total_episodes, 1)),
        }
        q_trace_output = _resolve_q_trace_output(args, cfg)
        if q_trace_output is not None:
            summary["q_trace_output"] = str(q_trace_output)
        print(
            f"overall_success_rate={summary['success_rate']:.4f} "
            f"({total_successes}/{total_episodes})"
        )
        _write_summary(args, cfg, summary)
        return

    summary = _evaluate_one_task(cfg, args, model, processor, task_name=cfg.get("env", {}).get("task_name"), task_index=0)
    _write_summary(args, cfg, summary)

def _build_selector(cfg: dict, args: argparse.Namespace, model, processor):
    import torch

    eval_cfg = cfg.get("eval", {})
    proposal = make_proposal_generator(cfg["proposal"])
    q_server_url = getattr(args, "q_server_url", None)
    if args.no_q:
        return DirectPolicySelector(proposal)
    elif q_server_url:
        from sted_robotwin.act.rerank_policy import RemoteQSelector

        sampler = make_candidate_sampler(cfg["candidate"], proposal)
        return RemoteQSelector(
            sampler,
            server_url=q_server_url,
            image_names=eval_cfg.get("image_names") or cfg.get("server", {}).get("image_names"),
            baseline_fallback_margin=eval_cfg.get("baseline_fallback_margin"),
        )
    else:
        sampler = make_candidate_sampler(cfg["candidate"], proposal)
        return QSelector(
            sampler,
            model,
            device=eval_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
            processor=processor,
            image_names=eval_cfg.get("image_names") or cfg.get("server", {}).get("image_names"),
        )

def _evaluate_one_task(
    cfg: dict,
    args: argparse.Namespace,
    model,
    processor,
    task_name: str | None,
    task_index: int,
) -> dict:
    eval_cfg = cfg.get("eval", {})
    selector = None
    env = make_env_adapter(cfg["env"])
    observation_interval = int(eval_cfg.get("record_observation_interval", 0) or 0)
    if observation_interval:
        recorder = getattr(env, "configure_observation_recording", None)
        if recorder is None:
            raise ValueError("record_observation_interval requires an env with observation recording")
        recorder(observation_interval)

    episodes = int(args.episodes or eval_cfg.get("episodes", 10))
    episode_start = int(args.episode_start or 0)
    if episode_start >= episodes:
        raise SystemExit(f"--episode-start {episode_start} must be < --episodes {episodes}")
    max_steps = int(eval_cfg.get("max_decision_steps", 50))
    seed_offset = int(eval_cfg.get("seed_offset", 0))
    seed_sequence = eval_cfg.get("seed_sequence")
    unstable_retries = int(eval_cfg.get("unstable_seed_retries", cfg.get("collect", {}).get("unstable_seed_retries", 20)))
    retry_stride = int(eval_cfg.get("unstable_seed_retry_stride", cfg.get("collect", {}).get("unstable_seed_retry_stride", 10000)))
    successes = 0
    episode_results = []
    q_trace_file = _open_q_trace(args, cfg)
    q_trace_include_actions = bool(eval_cfg.get("q_trace_include_actions", False))
    try:
        for episode in range(episode_start, episodes):
            if isinstance(seed_sequence, (list, tuple)) and episode < len(seed_sequence):
                base_seed = int(seed_sequence[episode])
            else:
                base_seed = seed_offset + int(episode) + int(task_index) * 1000
            obs = None
            seed = base_seed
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
                        raise
                    message = str(exc).replace("\n", " ")
                    label = "" if task_name is None else f" task={task_name}"
                    print(
                        f"[act-seed-retry]{label} episode={episode} "
                        f"seed={seed} next_seed={seed + retry_stride} "
                        f"reason={message}",
                        flush=True,
                    )
            if obs is None:
                raise RuntimeError(f"failed to reset episode {episode} after seed retries")
            if selector is None:
                selector = _build_selector(cfg, args, model, processor)
            done = False
            reward = 0.0
            steps = 0
            decision_env_steps = []
            for steps in range(1, max_steps + 1):
                if observation_interval:
                    decision_env_steps.append(int(obs.step_index))
                selected = selector.select(obs)
                transition = env.step_chunk(selected.action_chunk)
                obs = transition.observation
                reward = max(reward, transition.reward)
                done = transition.done
                if q_trace_file is not None:
                    _write_q_trace(
                        q_trace_file,
                        checkpoint=str(args.checkpoint),
                        task_name=task_name,
                        task_index=task_index,
                        episode=episode,
                        seed=seed,
                        step=steps,
                        selected=selected,
                        transition_reward=float(transition.reward),
                        reward_so_far=float(reward),
                        done=bool(done),
                        include_actions=q_trace_include_actions,
                    )
                if done:
                    break
            success = bool(reward > 0.0)
            successes += int(success)
            result = {
                "episode": int(episode),
                "seed": int(seed),
                "success": success,
                "done": bool(done),
                "steps": int(steps),
                "reward": float(reward),
            }
            episode_results.append(result)
            if observation_interval:
                _write_observation_record(
                    env, args, cfg, task_name, episode, seed, decision_env_steps, success,
                )
            label = "" if task_name is None else f" task={task_name}"
            print(
                f"episode={episode}{label} seed={seed} "
                f"success={success} done={done} steps={steps}"
            )
    finally:
        env.close()
        if q_trace_file is not None:
            q_trace_file.close()

    n_completed = len(episode_results)
    success_rate = successes / max(n_completed, 1)
    label = "" if task_name is None else f" task={task_name}"
    print(f"success_rate{label}={success_rate:.4f} ({successes}/{n_completed})")
    return {
        "task_name": task_name,
        "task_index": int(task_index),
        "episodes": int(n_completed),
        "successes": int(successes),
        "success_rate": float(success_rate),
        "max_decision_steps": int(max_steps),
        "seed_offset": int(seed_offset),
        "episode_results": episode_results,
        "q_trace_output": str(_resolve_q_trace_output(args, cfg)) if q_trace_file is not None else None,
    }

def _write_summary(args: argparse.Namespace, cfg: dict, summary: dict) -> None:
    eval_cfg = cfg.get("eval", {})
    path = args.summary_output or eval_cfg.get("summary_output")
    if not path:
        return
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[act-summary] wrote {output_path}")

def _write_observation_record(
    env, args: argparse.Namespace, cfg: dict, task_name: str | None,
    episode: int, seed: int, decision_env_steps: list[int], success: bool,
) -> None:
    import os
    import numpy as np

    summary_output = args.summary_output or cfg.get("eval", {}).get("summary_output")
    if not summary_output:
        raise ValueError("observation recording requires a summary output path")
    summary_path = Path(summary_output)
    output = summary_path.with_name(f"{summary_path.stem}_ep{episode}_observations.npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    records = env.recorded_observations()
    if not records:
        raise RuntimeError(f"no recorded observations for {task_name} seed={seed}")
    mapping = {
        "head_camera": "observation.images.cam_high",
        "left_camera": "observation.images.cam_left_wrist",
        "right_camera": "observation.images.cam_right_wrist",
    }
    payload = {
        feature: np.stack([np.asarray(obs.images[camera], dtype=np.uint8) for _, obs in records])
        for camera, feature in mapping.items()
    }
    payload["observation.state"] = np.stack([
        np.asarray(obs.proprio, dtype=np.float32) for _, obs in records
    ])
    frame_indices = np.asarray([step for step, _ in records], dtype=np.int64)
    decision_indices = np.asarray(decision_env_steps, dtype=np.int64)
    if not set(decision_indices.tolist()).issubset(set(frame_indices.tolist())):
        raise RuntimeError(f"missing decision observations for {task_name} seed={seed}")
    payload.update(
        frame_indices=frame_indices,
        decision_frame_indices=decision_indices,
        language=np.asarray(records[0][1].language),
        seed=np.asarray(seed, dtype=np.int64),
        success_by_400=np.asarray(success, dtype=np.bool_),
    )
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(temporary, output)
    print(f"[act-observations] wrote {output} frames={len(records)} decisions={len(decision_indices)}", flush=True)

def _resolve_q_trace_output(args: argparse.Namespace, cfg: dict) -> Path | None:
    eval_cfg = cfg.get("eval", {})
    if not bool(eval_cfg.get("record_q_trace", False)):
        return None
    q_trace_output = eval_cfg.get("q_trace_output")
    if q_trace_output:
        return Path(q_trace_output)
    summary_output = args.summary_output or eval_cfg.get("summary_output")
    if summary_output:
        path = Path(summary_output)
        return path.with_name(f"{path.stem}_q_trace.jsonl")
    return Path("results/self_evolve/q_traces/q_trace.jsonl")

def _reset_q_trace_output(args: argparse.Namespace, cfg: dict) -> None:
    path = _resolve_q_trace_output(args, cfg)
    if path is None or bool(cfg.get("eval", {}).get("q_trace_append", False)):
        return
    if path.exists():
        path.unlink()

def _open_q_trace(args: argparse.Namespace, cfg: dict):
    path = _resolve_q_trace_output(args, cfg)
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("a", encoding="utf-8")

def _write_q_trace(
    q_trace_file,
    *,
    checkpoint: str,
    task_name: str | None,
    task_index: int,
    episode: int,
    seed: int,
    step: int,
    selected,
    transition_reward: float,
    reward_so_far: float,
    done: bool,
    include_actions: bool,
) -> None:
    import numpy as np

    scores = np.asarray(selected.scores, dtype=np.float32).reshape(-1)
    order = np.argsort(scores)[::-1] if scores.size else np.asarray([], dtype=np.int64)
    top1_score = float(scores[order[0]]) if order.size >= 1 else None
    top2_score = float(scores[order[1]]) if order.size >= 2 else None
    record = {
        "checkpoint": checkpoint,
        "task_name": task_name,
        "task_index": int(task_index),
        "episode": int(episode),
        "seed": int(seed),
        "step": int(step),
        "num_candidates": int(scores.shape[0]),
        "q_scores": [float(value) for value in scores.tolist()],
        "best_index": int(selected.best_index),
        "raw_best_index": int(selected.raw_best_index),
        "top1_index": int(order[0]) if order.size >= 1 else None,
        "top2_index": int(order[1]) if order.size >= 2 else None,
        "top1_score": top1_score,
        "top2_score": top2_score,
        "margin": None if top1_score is None or top2_score is None else float(top1_score - top2_score),
        "selected_score": float(scores[int(selected.best_index)]) if scores.size else None,
        "action": np.asarray(selected.action_chunk, dtype=np.float32).tolist(),
        "transition_reward": float(transition_reward),
        "reward_so_far": float(reward_so_far),
        "done": bool(done),
        "candidate_sources": [str(getattr(candidate, "source", "")) for candidate in selected.candidates],
        "candidate_ids": [str(getattr(candidate, "candidate_id", "")) for candidate in selected.candidates],
    }
    if include_actions:
        record["candidate_actions"] = [
            np.asarray(candidate.actions, dtype=np.float32).tolist() for candidate in selected.candidates
        ]
    q_trace_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    q_trace_file.flush()

_UNSTABLE_MESSAGE_PATTERNS = (
    "Objects is unstable",
    "cannot create buffer",
    "failed to create buffer",
    "fail to create buffer",
    "vk::",
    "Vulkan",
    "device lost",
    "OutOfDeviceMemoryError",
)

def _is_unstable_error(exc: Exception) -> bool:
    if exc.__class__.__name__ == "UnStableError":
        return True
    message = str(exc)
    return any(pattern in message for pattern in _UNSTABLE_MESSAGE_PATTERNS)

def _build_processor(model_cfg: QNetworkConfig):
    try:
        from transformers import AutoProcessor
    except ImportError as exc:
        raise ImportError("Qwen-backed Q selection requires transformers.") from exc
    return AutoProcessor.from_pretrained(model_cfg.vlm_model_name, trust_remote_code=True)

if __name__ == "__main__":
    main()
