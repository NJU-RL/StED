#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import deque
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.pool_utils import alive, event, save, spawn, stop
DEFAULT_TASKS = (
    "handover_mic,lift_pot,move_pillbottle_pad,place_dual_shoes,place_fan,"
    "stamp_seal,turn_switch,place_bread_skillet,pick_diverse_bottles,"
    "place_a2b_left,place_a2b_right"
)

def port_free(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) != 0

def service_ready(service: dict) -> bool:
    if service.get("kind") == "q":
        if not alive(service["pid"]):
            return False
        try:
            request = urllib.request.Request(
                f"http://127.0.0.1:{service['port']}/health", data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=3) as response:
                return bool(json.load(response).get("scorer_ready"))
        except (OSError, ValueError):
            return False
    if not alive(service["pid"]) or not Path(service["manifest"]).is_file():
        return False
    try:
        metadata = json.loads(Path(service["manifest"]).read_text())
        with socket.create_connection(("127.0.0.1", int(service["port"])), timeout=2):
            pass
        return (
            metadata.get("backend") == "lerobot_pi05"
            and metadata.get("native_lerobot_network_loaded") is True
            and metadata.get("strict_load") is True
            and metadata.get("denoising_steps") == 10
            and metadata.get("allow_tf32") is False
            and metadata.get("float32_matmul_precision") == "highest"
            and metadata.get("checkpoint") == service.get("checkpoint")
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False

def load_json(path: Path) -> dict | list | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None

def q_guidance_valid(output: Path, candidates: int) -> bool:
    audit = load_json(output / "root_q_guidance_audit.json")
    if not isinstance(audit, dict) or audit.get("candidate_shape") != [candidates, 50, 14]:
        return False
    try:
        for field in ("q_scores", "proposal_priors", "q_priors", "mixed_priors"):
            values = audit[field]
            if len(values) != candidates or not all(math.isfinite(x) for x in values):
                return False
            if field != "q_scores" and (
                    any(x < 0 for x in values) or not math.isclose(sum(values), 1.0, abs_tol=1e-5)):
                return False
        return (output / "q_guidance_trace.jsonl").stat().st_size > 0
    except (OSError, KeyError, TypeError, ValueError):
        return False

def policy_server_command(python: Path, checkpoint: Path, port: int, manifest: Path,
                          tokenizer: Path | None = None) -> list[str]:
    command = [str(python), "-u", "pi05_lerobot/scripts/verified_lerobot_pi05_server.py",
               "--checkpoint", str(checkpoint), "--port", str(port), "--manifest", str(manifest)]
    if tokenizer:
        command += ["--tokenizer-path", str(tokenizer)]
    return command

def complete(job: dict, simulations: int, candidates: int) -> bool:
    output = Path(job["output_dir"])
    marker_lines = (output / "episode_done.jsonl").read_text().splitlines() \
        if (output / "episode_done.jsonl").is_file() else []
    markers = []
    for line in marker_lines:
        try:
            markers.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    marker = next((row for row in reversed(markers)
                   if row.get("record_type") == "episode_complete"), None)
    if not marker or marker.get("seed") != job["seed"] or marker.get("task_name") != job["task"]:
        return False
    if marker.get("status") == "unstable_scene_skipped":
        return marker.get("requested_seed") == job["seed"]
    result = load_json(output / "result.json")
    tree = load_json(output / "tree.json")
    if not isinstance(result, dict) or not isinstance(tree, dict):
        return False
    root_id = tree.get("root_node_id")
    root = next((node for node in tree.get("nodes", []) if node.get("node_id") == root_id), None)
    try:
        trace_lines = (output / "simulation_results.jsonl").read_text().splitlines()
        trace = [json.loads(line) for line in trace_lines if line.strip()]
        return (
            result.get("task") == job["task"]
            and result.get("requested_seed") == result.get("actual_seed") == job["seed"]
            and result.get("root_visits") == result.get("simulations_executed") == simulations
            and result.get("dense_stats", {}).get("ok") is True
            and tree.get("root_visits") == simulations
            and root is not None and len(root.get("edges", [])) == candidates
            and len(trace) == simulations
            and (output / "initial_scene_audit.json").is_file()
            and (output / "manifest.jsonl").is_file()
            and (not job.get("q_guidance_required") or q_guidance_valid(output, candidates))
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False

def attempt_key(job: dict) -> str:
    return f"{job['task']}:{job['seed']}"

def unstable_scene_skipped(job: dict) -> bool:
    path = Path(job["output_dir"]) / "episode_done.jsonl"
    if not path.is_file():
        return False
    for line in reversed(path.read_text().splitlines()):
        try:
            marker = json.loads(line)
        except json.JSONDecodeError:
            continue
        if marker.get("record_type") == "episode_complete":
            return (
                marker.get("status") == "unstable_scene_skipped"
                and marker.get("task_name") == job["task"]
                and marker.get("seed") == marker.get("requested_seed") == job["seed"]
                and marker.get("actual_seed", job["seed"]) == job["seed"]
            )
    return False

def explicit_jobs(records: list[dict], configs: dict[str, Path], output_root: Path,
                  stride: int) -> list[dict]:
    if not isinstance(records, list) or not records:
        raise ValueError("--jobs-file must contain a non-empty JSON list")
    jobs = []
    origins = set()
    seed_classes = set()
    for record in records:
        task = record["task"]
        seed = record["seed"]
        original = record.get("original_seed", seed)
        if (task not in configs or type(seed) is not int or type(original) is not int
                or seed < 0 or original < 0 or seed < original):
            raise ValueError(f"Invalid explicit task/seed: {record}")
        key = f"{task}:{original}"
        if key in origins:
            raise ValueError(f"Duplicate original task/seed: {key}")
        if stride:
            residue = (task, seed % stride)
            if (seed - original) % stride or residue in seed_classes:
                raise ValueError(f"Overlapping or misaligned seed replacement chains: {record}")
            seed_classes.add(residue)
        origins.add(key)
        history = [original] if original == seed else [original, seed]
        jobs.append({
            "id": key, "task": task, "seed": seed, "original_seed": original,
            "initial_seed": seed, "seed_history": history,
            "source_output_dir": record.get("source_output_dir"),
            "config": str(configs[task]),
            "output_dir": str(output_root / task / f"seed_{seed}"),
        })
    return jobs

def restore_explicit_jobs(initial: list[dict], saved: list[dict], output_root: Path,
                          stride: int) -> list[dict]:
    if not isinstance(saved, list) or len(saved) != len(initial):
        raise ValueError("Saved explicit jobs differ from the requested job list")
    by_id = {job["id"]: job for job in saved}
    if set(by_id) != {job["id"] for job in initial} or len(by_id) != len(saved):
        raise ValueError("Saved explicit jobs have changed original task/seed identities")
    restored = []
    for job in initial:
        previous = by_id[job["id"]]
        seed = previous["seed"]
        history = previous["seed_history"]
        extra = history[len(job["seed_history"]):]
        expected = [job["initial_seed"] + (i + 1) * stride for i in range(len(extra))]
        if (type(seed) is not int or seed < job["initial_seed"]
                or history[:len(job["seed_history"])] != job["seed_history"]
                or extra != expected or history[-1] != seed
                or (not stride and seed != job["initial_seed"])):
            raise ValueError(f"Invalid saved seed history: {previous}")
        restored.append({**job, "seed": seed, "seed_history": history,
                         "output_dir": str(output_root / job["task"] / f"seed_{seed}")})
    return restored

def replacement_job(job: dict, output_root: Path, stride: int) -> dict:
    if stride <= 0 or not unstable_scene_skipped(job):
        raise ValueError("Only an explicitly skipped unstable scene may change seed")
    seed = job["seed"] + stride
    return {**job, "seed": seed,
            "original_seed": job.get("original_seed", job["seed"]),
            "seed_history": [*job.get("seed_history", [job["seed"]]), seed],
            "output_dir": str(output_root / job["task"] / f"seed_{seed}")}

def replace_unstable_job(run: Path, jobs: list[dict], job: dict,
                         output_root: Path, stride: int) -> dict:
    following = replacement_job(job, output_root, stride)
    index = next(i for i, row in enumerate(jobs) if row["id"] == job["id"])
    jobs[index] = following
    save(run / "jobs.json", jobs)
    event(run, {"event": "seed_replaced", "job": job["id"],
                "original_seed": following["original_seed"],
                "from_seed": job["seed"], "to_seed": following["seed"],
                "previous_output_dir": job["output_dir"],
                "output_dir": following["output_dir"]})
    print(f"Unstable scene: {job['task']} {job['seed']} -> {following['seed']}", flush=True)
    return following

def save_seed_lineage(run: Path, jobs: list[dict], completed: list[str]) -> None:
    if not any("original_seed" in job for job in jobs):
        return
    done = set(completed)
    save(run / "seed_lineage.json", [{
        "job": job["id"], "task": job["task"], "original_seed": job["original_seed"],
        "actual_seed": job["seed"], "seed_history": job["seed_history"],
        "source_output_dir": job.get("source_output_dir"), "output_dir": job["output_dir"],
        "resolved": job["id"] in done,
    } for job in jobs])

def gpu_layout(gpus: list[int], servers: int, clients: int,
               overrides: str | None = None) -> dict[int, dict[str, int]]:
    if min(servers, clients) < 1:
        raise ValueError("servers-per-gpu and clients-per-gpu must be positive")
    layout = {gpu: {"servers": servers, "clients": clients} for gpu in gpus}
    seen = set()
    for item in (overrides or "").split(","):
        if not item.strip():
            continue
        try:
            gpu, server_count, client_count = map(int, item.split(":"))
        except ValueError as exc:
            raise ValueError("GPU layout entries must be GPU:servers:clients") from exc
        if gpu not in layout or gpu in seen or min(server_count, client_count) < 1:
            raise ValueError(f"Invalid or duplicate GPU layout entry: {item}")
        seen.add(gpu)
        layout[gpu] = {"servers": server_count, "clients": client_count}
    return layout

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pi05_mcts_11task_formal.yaml")
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--policy-port-base", type=int, default=6144,
                        help="Base policy port; override when another pool occupies the default range")
    parser.add_argument("--servers-per-gpu", type=int, default=1)
    parser.add_argument("--clients-per-gpu", type=int, default=1)
    parser.add_argument("--gpu-layout",
                        help="Comma-separated GPU:servers:clients overrides, e.g. 0:1:1,1:2:2")
    parser.add_argument("--tasks", default=DEFAULT_TASKS)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seed-end", type=int, required=True)
    parser.add_argument("--jobs-file", type=Path,
                        help="JSON task/seed list; optionally records original_seed and source_output_dir")
    parser.add_argument("--unstable-seed-stride", type=int, default=0,
                        help="For explicit jobs, advance only unstable scenes by this stride until stable")
    parser.add_argument("--policy-checkpoint", type=Path, required=True)
    parser.add_argument("--policy-python", type=Path,
                        default=ROOT / "pi05_lerobot/.venv/bin/python")
    parser.add_argument("--search-python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--robotwin-root", type=Path, default=ROOT / "RoboTwin")
    parser.add_argument("--q-checkpoint", type=Path,
                        help="Enable remote Q prior guidance with this checkpoint")
    parser.add_argument("--q-python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--q-port-base", type=int, default=7540)
    parser.add_argument("--q-chunk-size", type=int, default=4)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--stall-timeout", type=int, default=21600)
    parser.add_argument("--max-jobs", type=int,
                        help="Start at most this many jobs in this invocation, then leave a resumable partial run")
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    run = args.run_dir.resolve()
    output_root = args.output_root.resolve()
    config_path = args.config.resolve()
    checkpoint = args.policy_checkpoint.resolve()
    policy_python = Path(os.path.abspath(args.policy_python))
    search_python = Path(os.path.abspath(args.search_python))
    q_python = Path(os.path.abspath(args.q_python))
    q_checkpoint = args.q_checkpoint.resolve() if args.q_checkpoint else None
    tokenizer = args.tokenizer_path.resolve() if args.tokenizer_path else None
    robotwin_root = args.robotwin_root.resolve()
    run.mkdir(parents=True, exist_ok=True)
    lock_handle = (run / "supervisor.lock").open("a")
    fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    sys.path.insert(0, str(ROOT))
    from sted_robotwin.config import load_config

    config_bytes = config_path.read_bytes()
    base = load_config(config_path)
    backend = base.get("deployment", {}).get("backend")
    if backend != "lerobot_pi05":
        raise ValueError("This release supports only the native LeRobot pi0.5 policy backend")
    if base.get("search_guidance", {}).get("enabled") and not q_checkpoint:
        raise ValueError("Q-guided pool requires --q-checkpoint")
    if q_checkpoint:
        if not q_checkpoint.is_file() or not q_python.is_file():
            raise FileNotFoundError("Q checkpoint or Python environment missing")
        base.setdefault("search_guidance", {})["enabled"] = True
    if tokenizer and not tokenizer.is_dir():
        raise FileNotFoundError(f"Tokenizer path missing: {tokenizer}")
    if not robotwin_root.is_dir():
        raise FileNotFoundError(f"RoboTwin/PiperX root missing: {robotwin_root}")
    simulations = int(base["mcts"]["num_simulations"])
    candidates = int(base["candidate"]["num_candidates"])
    expansions = int(base["mcts"]["expansion_candidates"])
    if candidates != expansions or int(base["proposal"]["batch_size"]) != candidates:
        raise ValueError("candidate, proposal batch_size, and expansion_candidates must match")
    if not base.get("collect", {}).get("skip_unstable_seeds", False):
        raise ValueError("Formal pool config must skip and record unstable scene seeds")
    if base.get("mcts", {}).get("stop_on_first_success", True):
        raise ValueError("Formal pool config must consume the full simulation budget")
    if not policy_python.is_file() or not search_python.is_file():
        raise FileNotFoundError(f"Python environments not found: {policy_python}, {search_python}")
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Policy checkpoint missing: {checkpoint}")
    for interpreter in (policy_python, search_python):
        subprocess.run(
            [str(interpreter), "-c", "import numpy, torch; assert torch.cuda.is_available()"],
            cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
        )

    tasks = [name.strip() for name in args.tasks.split(",") if name.strip()]
    configured_tasks = [task["name"] for task in base.get("suite", {}).get("tasks", [])]
    missing = sorted(set(tasks) - set(configured_tasks))
    if missing:
        raise ValueError(f"Tasks are missing from config: {missing}")
    gpus = [int(value) for value in args.gpus.split(",") if value.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("GPU list must contain unique GPU indices")
    if args.servers_per_gpu < 1 or args.clients_per_gpu < 1:
        raise ValueError("servers-per-gpu and clients-per-gpu must be positive")
    layout = gpu_layout(gpus, args.servers_per_gpu, args.clients_per_gpu, args.gpu_layout)
    port_stride = max(args.servers_per_gpu, *(row["servers"] for row in layout.values()))
    if args.seed_end < args.seed_start:
        raise ValueError("seed-end must be >= seed-start")
    if args.unstable_seed_stride < 0 or (args.unstable_seed_stride and not args.jobs_file):
        raise ValueError("A positive unstable seed stride requires --jobs-file")

    def service_port(gpu: int, server_index: int) -> int:
        return args.policy_port_base + gpu * port_stride + server_index

    query = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total",
        "--format=csv,noheader,nounits",
    ], text=True)
    devices = {int(row.split(",", 1)[0]): row.split(",", 3)[1:]
               for row in query.splitlines()}
    unavailable = [gpu for gpu in gpus if gpu not in devices]
    if unavailable:
        raise ValueError(f"GPU indices not found: {unavailable}")

    job_config_paths: dict[str, Path] = {}
    configs_dir = run / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        task_config = json.loads(json.dumps(base))
        task_config.pop("suite", None)
        task_config["env"]["task_name"] = task
        task_config["env"]["robotwin_root"] = str(robotwin_root)
        task_config["proposal"]["bridge_path"] = str(ROOT / "vla_eval_bridge")
        task_config["deployment"]["checkpoint"] = str(checkpoint)
        if q_checkpoint:
            task_config["deployment"]["q_checkpoint"] = str(q_checkpoint)
        task_config["collect"]["round_id"] = str(base["collect"].get("round_id", run.name))
        job_config = configs_dir / f"{task}.json"
        save(job_config, task_config)
        job_config_paths[task] = job_config

    if args.jobs_file:
        jobs = explicit_jobs(load_json(args.jobs_file), job_config_paths,
                             output_root, args.unstable_seed_stride)
    else:
        jobs = [{"id": f"{task}:{seed}", "task": task, "seed": seed,
                 "config": str(job_config_paths[task]),
                 "output_dir": str(output_root / task / f"seed_{seed}")}
                for seed in range(args.seed_start, args.seed_end + 1) for task in tasks]
    if q_checkpoint:
        for job in jobs:
            job["q_guidance_required"] = True
    plan = {
        "tasks": ",".join(tasks), "gpus": gpus,
        "servers_per_gpu": args.servers_per_gpu,
        "clients_per_gpu": args.clients_per_gpu,
        "service_ports": {
            str(gpu): [service_port(gpu, index)
                       for index in range(layout[gpu]["servers"])]
            for gpu in gpus
        },
        "gpu_devices": {str(gpu): devices[gpu] for gpu in gpus},
        "seed_start": args.seed_start, "seed_end": args.seed_end,
        "num_simulations": simulations, "candidate_count": candidates,
        "expansion_candidates": expansions, "total_jobs": len(jobs),
        "stop_on_first_success": False,
        "policy_checkpoint": str(checkpoint),
        "config": str(config_path), "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "run_dir": str(run), "output_root": str(output_root),
        "policy_python": str(policy_python), "search_python": str(search_python),
    }
    plan_path = run / "plan.json"
    plan.update(policy_backend=backend, tokenizer_path=str(tokenizer) if tokenizer else None)
    if args.policy_port_base != 6144:
        plan["policy_port_base"] = args.policy_port_base
    if robotwin_root != (ROOT / "RoboTwin").resolve():
        plan["robotwin_root"] = str(robotwin_root)
    if q_checkpoint:
        plan.update(q_checkpoint=str(q_checkpoint), q_python=str(q_python),
                    q_port_base=args.q_port_base, q_chunk_size=args.q_chunk_size,
                    search_guidance=base["search_guidance"])
    if args.gpu_layout:
        plan["gpu_layout"] = {str(gpu): row for gpu, row in layout.items()}
    if args.jobs_file:
        plan.update(jobs_file=str(args.jobs_file.resolve()),
                    jobs_file_sha256=hashlib.sha256(args.jobs_file.read_bytes()).hexdigest(),
                    initial_jobs=jobs, unstable_seed_stride=args.unstable_seed_stride,
                    seed_start=min(job["seed"] for job in jobs),
                    seed_end=max(job["seed"] for job in jobs))
    if plan_path.exists():
        previous = load_json(plan_path)
        if not isinstance(previous, dict):
            raise ValueError(f"Invalid existing plan: {plan_path}")
        for key in (
            "tasks", "gpus", "seed_start", "seed_end", "num_simulations",
            "candidate_count", "expansion_candidates", "policy_checkpoint",
            "config_sha256", "output_root", "servers_per_gpu", "clients_per_gpu",
            "jobs_file", "jobs_file_sha256", "initial_jobs", "unstable_seed_stride",
            "gpu_layout",
            "policy_backend", "tokenizer_path", "q_checkpoint", "q_python",
            "q_port_base", "q_chunk_size", "search_guidance",
            "policy_port_base", "robotwin_root",
        ):
            if previous.get(key) != plan.get(key):
                raise ValueError(f"Existing run differs in {key}; choose a new --run-dir")
        if args.jobs_file:
            jobs = restore_explicit_jobs(jobs, load_json(run / "jobs.json"),
                                         output_root, args.unstable_seed_stride)
    save(plan_path, plan)
    save(run / "jobs.json", jobs)
    if args.prepare_only:
        print(f"Prepared {len(jobs)} jobs: {tasks}, seeds {plan['seed_start']}..{plan['seed_end']}, "
              f"{simulations} simulations, {candidates} candidates", flush=True)
        return

    prior_state = load_json(run / "state.json") or {}
    if not isinstance(prior_state, dict):
        prior_state = {}
    attempts = dict(prior_state.get("attempts", {}))
    if args.unstable_seed_stride:
        for job in list(jobs):
            while unstable_scene_skipped(job):
                job = replace_unstable_job(run, jobs, job, output_root, args.unstable_seed_stride)
    by_id = {job["id"]: job for job in jobs}
    completed = [job["id"] for job in jobs if complete(job, simulations, candidates)]
    failed: dict[str, dict] = {
        key: value for key, value in prior_state.get("failed", {}).items()
        if key in by_id and key not in completed
        and attempts.get(attempt_key(by_id[key]), 0) >= args.max_attempts
    }
    started_this_run = 0
    slots: dict[tuple[int, int], dict | None] = {
        (gpu, client_index): None
        for gpu in gpus
        for client_index in range(layout[gpu]["clients"])
    }
    pending = deque(job for job in jobs if job["id"] not in set(completed) | set(failed))
    services: list[dict] = []
    owned_service_pids: set[int] = set()

    def shutdown(signum: int | None = None, _frame=None) -> None:
        for running in slots.values():
            if running:
                stop(running["process"].pid)
        for pid in owned_service_pids:
            stop(pid)
        save(run / "state.json", {
            "status": "interrupted", "total": len(jobs), "completed": completed,
            "attempts": attempts, "failed": failed,
            "pending": [job["id"] for job in pending],
        })
        if signum is not None:
            raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        service_by_key: dict[tuple[int, int], dict] = {}
        for gpu in gpus:
            for server_index in range(layout[gpu]["servers"]):
                port = service_port(gpu, server_index)
                suffix = f"_server{server_index}" if layout[gpu]["servers"] > 1 else ""
                manifest = run / f"policy_gpu{gpu}{suffix}_manifest.json"
                log = run / f"policy_gpu{gpu}{suffix}.log"
                if not port_free(port):
                    raise RuntimeError(f"Policy port {port} is already occupied")
                environment = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=devices[gpu][0].strip(),
                    PYTHONPATH=str(ROOT), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                    OPENBLAS_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
                    NO_PROXY="127.0.0.1,localhost",
                )
                command = policy_server_command(
                    policy_python, checkpoint, port, manifest, tokenizer)
                process = spawn(command, log, environment, ROOT)
                owned_service_pids.add(process.pid)
                service = {
                    "gpu": gpu, "server_index": server_index,
                    "uuid": devices[gpu][0].strip(), "port": port,
                    "pid": process.pid, "manifest": str(manifest), "log": str(log),
                    "command": command,
                    "kind": "policy", "backend": backend, "checkpoint": str(checkpoint),
                }
                service_by_key[(gpu, server_index)] = service
                services.append(service)
                save(run / "services.json", services)

            if q_checkpoint:
                port = args.q_port_base + gpu
                log = run / f"q_gpu{gpu}.log"
                if not port_free(port):
                    raise RuntimeError(f"Q port {port} is already occupied")
                environment = dict(
                    os.environ, CUDA_VISIBLE_DEVICES=devices[gpu][0].strip(),
                    PYTHONPATH=str(ROOT), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                    OPENBLAS_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
                    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                    NO_PROXY="127.0.0.1,localhost",
                )
                command = [str(q_python), "-u", "scripts/serve_q_training_images.py",
                           "--checkpoint", str(q_checkpoint), "--host", "127.0.0.1",
                           "--port", str(port), "--qwen-forward-chunk-size", str(args.q_chunk_size)]
                process = spawn(command, log, environment, ROOT)
                owned_service_pids.add(process.pid)
                service = dict(gpu=gpu, kind="q", port=port, pid=process.pid,
                               log=str(log), checkpoint=str(q_checkpoint), command=command)
                services.append(service)
                save(run / "services.json", services)

        deadline = time.monotonic() + 900
        while not all(service_ready(service) for service in services):
            dead = [service for service in services if not alive(int(service["pid"]))]
            if dead or time.monotonic() > deadline:
                raise RuntimeError(f"Policy/Q services failed readiness: {dead}")
            time.sleep(5)
        print(f"Ready: {len(services)} policy/Q services; jobs={len(pending)} "
              f"completed={len(completed)}", flush=True)

        while any(slots.values()) or (pending and (
            args.max_jobs is None or started_this_run < args.max_jobs
        )):
            for (gpu, client_index), running in list(slots.items()):
                if running:
                    process = running["process"]
                    log = running["log"]
                    stalled = time.time() - (
                        log.stat().st_mtime if log.exists() else running["started"]
                    ) > args.stall_timeout
                    if stalled and process.poll() is None:
                        stop(process.pid)
                    code = process.poll()
                    if code is None:
                        continue
                    job = running["job"]
                    ok = complete(job, simulations, candidates)
                    event(run, {
                        "event": "finished", "job": job["id"], "gpu": gpu,
                        "client": client_index,
                        "returncode": code, "valid": ok, "stalled": stalled,
                    })
                    if ok and args.unstable_seed_stride and unstable_scene_skipped(job):
                        following = replace_unstable_job(
                            run, jobs, job, output_root, args.unstable_seed_stride)
                        pending.append(following)
                    elif ok:
                        completed.append(job["id"])
                    elif attempts[attempt_key(job)] < args.max_attempts:
                        pending.append(job)
                    else:
                        failed[job["id"]] = {"returncode": code, "log": str(log), "stalled": stalled}
                    slots[(gpu, client_index)] = None

                can_start = args.max_jobs is None or started_this_run < args.max_jobs
                slot = (gpu, client_index)
                if slots[slot] is None and pending and can_start:
                    job = pending.popleft()
                    key_attempt = attempt_key(job)
                    attempt = attempts.get(key_attempt, 0) + 1
                    attempts[key_attempt] = attempt
                    output = Path(job["output_dir"])
                    if output.exists():
                        output.rename(output.with_name(
                            f"{output.name}.failed_attempt_{attempt - 1}_{int(time.time())}"
                        ))
                    if "original_seed" in job:
                        save(output / "seed_lineage.json", job)
                    log = run / (
                        f"{job['task']}_seed{job['seed']}_attempt{attempt}_"
                        f"gpu{gpu}_client{client_index}.log"
                    )
                    server_index = client_index % layout[gpu]["servers"]
                    port = int(service_by_key[(gpu, server_index)]["port"])
                    environment = dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=devices[gpu][0].strip(),
                        TORCH_EXTENSIONS_DIR=str(
                            ROOT / "pi05_lerobot/cache/robotwin_extensions"
                        ),
                        MAX_JOBS=os.environ.get("MAX_JOBS", "4"),
                        PATH=f"{search_python.parent}:{os.environ.get('PATH', '')}",
                        PYTHONPATH=str(ROOT), ROBOTWIN_ROOT=str(robotwin_root),
                        OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                        TOKENIZERS_PARALLELISM="false", NO_PROXY="127.0.0.1,localhost",
                        ROBOTWIN_SKIP_CUROBO_IMPORT="1",
                        STED_ROBOTWIN_PROPOSAL_PORT=str(port),
                    )
                    command = [
                        str(search_python), "-u", "-m", "sted_robotwin.cli", "search",
                        "--config", job["config"], "--proposal-port", str(port),
                        "--episodes", "1", "--episode-start", "0", "--seed-offset", str(job["seed"]),
                        "--num-simulations", str(simulations), "--search-workers", "1",
                        "--no-stop-on-first-success", "--round-id", str(base["collect"]["round_id"]),
                        "--output-dir", str(output),
                    ]
                    if q_checkpoint:
                        command += ["--q-guidance-server", f"http://127.0.0.1:{args.q_port_base + gpu}"]
                    process = spawn(command, log, environment, ROOT)
                    slots[slot] = {
                        "process": process, "job": job, "log": log, "started": time.time()
                    }
                    started_this_run += 1
                    event(run, {
                        "event": "started", "job": job["id"], "gpu": gpu,
                        "client": client_index, "server": server_index, "port": port,
                        "uuid": devices[gpu][0].strip(), "pid": process.pid,
                        "attempt": attempt, "command": command, "actual_seed": job["seed"],
                        "original_seed": job.get("original_seed", job["seed"]),
                    })

            if any(not alive(int(service["pid"])) for service in services):
                raise RuntimeError("A policy/Q service exited while search was running")
            save(run / "state.json", {
                "status": "running", "total": len(jobs), "completed": completed,
                "failed": failed, "attempts": attempts,
                "pending": [job["id"] for job in pending], "updated": time.time(),
                "running": [
                    {"gpu": gpu, "client": client_index, "pid": row["process"].pid,
                     "job": row["job"]["id"], "log": str(row["log"]), "started": row["started"]}
                    for (gpu, client_index), row in slots.items() if row
                ],
            })
            save_seed_lineage(run, jobs, completed)
            time.sleep(5)

        status = (
            "completed_with_errors" if failed and not pending
            else "completed" if not pending
            else "partial"
        )
        save(run / "state.json", {
            "status": status, "total": len(jobs), "completed": completed,
            "failed": failed, "attempts": attempts, "updated": time.time(),
        })
        save_seed_lineage(run, jobs, completed)
        for service in services:
            if int(service["pid"]) in owned_service_pids:
                stop(int(service["pid"]))
                owned_service_pids.discard(int(service["pid"]))
        print(f"Finished: {len(completed)}/{len(jobs)} complete, {len(failed)} failed", flush=True)
        if failed:
            raise SystemExit(2)
    except SystemExit:
        raise
    except BaseException:
        shutdown()
        raise

if __name__ == "__main__":
    main()
