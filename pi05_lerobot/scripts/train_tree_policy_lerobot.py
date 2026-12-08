#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.distributed as dist
from torch import nn

from sted_robotwin.policy_learning.flow_losses import source_flow_loss
from sted_robotwin.policy_learning.mixed_dataset import (
    MixedPolicyPairs, StepPairBatchSampler, collate_policy_pairs, prepare_native_batch,
)
from sted_robotwin.policy_learning.tree_dataset import file_sha256, validated_manifest

def read(path: Path) -> dict:
    return json.loads(path.read_text())

def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)

def signature(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def validate_inputs(plan: dict) -> dict:
    root = Path(plan["index_root"])
    manifest = validated_manifest(root)
    if manifest["content_sha256"] != plan["index_content_sha256"]:
        raise ValueError("Training index differs from the authorized plan")
    spec = read(root / "experiment_spec.json")
    if (spec["checkpoint"]["initial_checkpoint"] != plan["initial_checkpoint"]
            or manifest["options"]["temperature"] != plan["training"]["temperature"]):
        raise ValueError("Starting checkpoint or candidate temperature changed")
    for filename, expected in plan.get("code_fingerprints", {}).items():
        if file_sha256(Path(filename)) != expected:
            raise ValueError(f"Frozen training/pipeline code changed: {filename}")
    return manifest

def native_errors(policy, batch: dict) -> torch.Tensor:
    images, image_masks = policy._preprocess_images(batch)
    actions = policy.prepare_action(batch)
    noise = policy.model.sample_noise(actions.shape, actions.device)
    times = policy.model.sample_time(actions.shape[0], actions.device)
    return policy.model.forward(
        images, image_masks, batch["observation.language.tokens"],
        batch["observation.language.attention_mask"], actions, noise, times,
    )

class NativeTreeObjective(nn.Module):
    def __init__(self, policy, tree_lambda: float):
        super().__init__()
        self.policy, self.tree_lambda = policy, tree_lambda

    def forward(self, batch: dict, valid: torch.Tensor, source: torch.Tensor):
        loss, sources = source_flow_loss(native_errors(self.policy, batch), valid, source,
                                         tree_lambda=self.tree_lambda, action_dim=14)
        return loss, sources.detach()

def load_policy(plan: dict, checkpoint: Path, device: str):
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05 import PI05Policy
    from safetensors.torch import load_model
    from transformers.initialization import no_init_weights

    from pi05_lerobot.scripts.policy_loading import promote_expert_parameters
    from pi05_lerobot.scripts.policy_loading import ACTION_MARKERS

    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    config.device = device
    config.train_expert_only = True
    config.freeze_vision_encoder = True
    config.compile_model = False
    config.gradient_checkpointing = True
    config.push_to_hub = False
    config.optimizer_lr = plan["training"]["lr"]
    config.optimizer_weight_decay = plan["training"]["weight_decay"]
    config.scheduler_warmup_steps = plan["training"]["warmup_steps"]
    config.scheduler_decay_steps = plan["training"]["steps"]
    config.scheduler_decay_lr = plan["training"]["minimum_lr"]
    with no_init_weights():
        policy = PI05Policy(config)
    promote_expert_parameters(policy)
    load_model(policy, str(checkpoint / "model.safetensors"), strict=True, device="cpu")
    trainable = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    if (not trainable or any(not any(marker in n for marker in ACTION_MARKERS) for n in trainable)
            or any(not any(marker in n for n in trainable) for marker in ACTION_MARKERS)
            or any(p.dtype != torch.float32 for p in trainable.values())):
        raise ValueError("Native expert-only/FP32 parameter audit failed")
    processor, postprocessor = make_pre_post_processors(
        config, pretrained_path=plan["initial_checkpoint"], preprocessor_overrides={
            "device_processor": {"device": device},
            "tokenizer_processor": {"tokenizer_name": plan["tokenizer_path"]},
        })
    return policy, processor, postprocessor, trainable

def verify_native_reduction(policy, prepared: dict, valid: torch.Tensor) -> dict:
    from lerobot.utils.random_utils import get_rng_state, set_rng_state
    from pi05_lerobot.scripts.train_pi05 import _install_action_pad_mask

    _install_action_pad_mask()
    state = get_rng_state()
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            native, _ = policy.forward(dict(prepared, action_is_pad=~valid))
        set_rng_state(state)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            errors = native_errors(policy, prepared)[..., :14]
            expected = torch.where(valid.unsqueeze(-1), errors, 0).sum() / (valid.sum() * 14)
        torch.testing.assert_close(native, expected, rtol=1e-5, atol=1e-6)
        return {"native_loss": native.item(), "reconstructed_loss": expected.item(),
                "absolute_error": (native - expected).abs().item(),
                "padded_timesteps": int((~valid).sum())}
    finally:
        set_rng_state(state)

def train(args: argparse.Namespace) -> None:
    from lerobot.common.train_utils import load_training_state, save_checkpoint, update_last_checkpoint
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.utils.random_utils import get_rng_state, set_rng_state, set_seed

    plan = read(args.plan.resolve())
    settings = plan["training"]
    manifest = validate_inputs(plan)
    rank, world, local = (int(os.environ.get(k, d)) for k, d in
                           (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")))
    if world != len(plan["gpus"]) or settings["global_batch"] % (2 * world):
        raise ValueError("World size/batch differs from plan")
    stop = args.stop_step or settings["steps"]
    interval = args.save_every or settings["save_every"]
    if not 0 < stop <= settings["steps"] or interval < 1:
        raise ValueError("Invalid stop/checkpoint schedule")
    pairs_per_rank = settings["global_batch"] // (2 * world)
    torch.set_num_threads(settings.get("cpu_threads", 4))
    torch.cuda.set_device(local)
    device = f"cuda:{local}"
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=45))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_seed(settings["seed"] + rank)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    contract = {"index_content_sha256": manifest["content_sha256"], "training": settings,
                "initial_checkpoint": plan["initial_checkpoint"],
                "tokenizer_path": plan["tokenizer_path"], "world_size": world,
                "code_fingerprints": plan.get("code_fingerprints", {})}
    contract_hash = signature(contract)
    existing = output / "training_config.json"
    if existing.exists() and read(existing) != contract:
        raise ValueError("Output directory contains another training configuration")
    if rank == 0:
        save(existing, contract)
    checkpoint = args.resume_from.resolve() if args.resume_from else Path(plan["initial_checkpoint"])
    if args.resume_from:
        receipt = read(checkpoint / "TREE_CHECKPOINT_COMPLETE.json")
        if receipt["contract_sha256"] != contract_hash:
            raise ValueError("Resume checkpoint is from a different training contract")
    policy, processor, postprocessor, trainable = load_policy(
        plan, checkpoint / "pretrained_model" if args.resume_from else checkpoint, device)
    optimizer_cfg = policy.config.get_optimizer_preset()
    optimizer = optimizer_cfg.build(list(trainable.values()))
    scheduler_cfg = policy.config.get_scheduler_preset()
    scheduler = scheduler_cfg.build(optimizer, num_training_steps=settings["steps"])
    start = 0
    resume_rng = None
    if args.resume_from:
        start, optimizer, scheduler = load_training_state(checkpoint, optimizer, scheduler)
        rank_rng = torch.load(checkpoint / "training_state/rank_rng.pt", map_location="cpu", weights_only=False)
        if len(rank_rng) != world:
            raise ValueError("Cannot resume with a different world size")
        resume_rng = rank_rng[rank]
    if start > stop:
        raise ValueError("Resume step exceeds requested stop")
    objective = NativeTreeObjective(policy, settings["tree_lambda"]).to(device)
    objective.train()
    wrapped = torch.nn.parallel.DistributedDataParallel(
        objective, device_ids=[local], find_unused_parameters=True, broadcast_buffers=False,
    ) if world > 1 else objective
    frozen_versions = {n: p._version for n, p in policy.named_parameters() if not p.requires_grad}
    pairs = MixedPolicyPairs(Path(plan["index_root"]), seed=settings["seed"], mode=settings["mode"])
    sampler = StepPairBatchSampler(start_step=start, stop_step=stop, pairs_per_rank=pairs_per_rank,
                                   rank=rank, world_size=world)
    workers = settings["workers_per_rank"]
    loader = torch.utils.data.DataLoader(
        pairs, batch_sampler=sampler, collate_fn=collate_policy_pairs, num_workers=workers,
        persistent_workers=bool(workers), multiprocessing_context="spawn" if workers else None,
        prefetch_factor=2 if workers else None,
        generator=torch.Generator().manual_seed(settings["seed"] + 0xDADA + rank),
        pin_memory=True,
    )
    iterator = iter(loader)
    if resume_rng is not None:
        set_rng_state(resume_rng)
    config = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="tree_policy_mixed", root=pairs.success.dataset_root),
        policy=policy.config, output_dir=output, steps=settings["steps"], batch_size=2 * pairs_per_rank,
        seed=settings["seed"], save_freq=interval, num_workers=workers,
        optimizer=optimizer_cfg, scheduler=scheduler_cfg, env_eval_freq=0, eval_steps=0,
    )
    config.dataset.image_transforms.enable = False
    if rank == 0:
        save(output / "parameter_audit.json", {
            "trainable_parameters": sum(p.numel() for p in trainable.values()),
            "trainable_names": list(trainable), "frozen_parameters": len(frozen_versions),
            "expert_only": True, "fp32_optimizer_parameters": True,
            "global_batch": settings["global_batch"], "success_per_update": settings["global_batch"] // 2,
            "tree_per_update": settings["global_batch"] // 2, "world_size": world,
        })

    def checkpoint_save(step: int) -> None:
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, get_rng_state())
        else:
            states[0] = get_rng_state()
        if rank == 0:
            destination = output / "checkpoints" / f"{step:06d}"
            stage = destination.with_name(destination.name + ".partial")
            if destination.exists():
                raise FileExistsError(destination)
            if stage.exists():
                stage.rename(stage.with_name(stage.name + f".interrupted-{time.time_ns()}"))
            save_checkpoint(stage, step, config, policy, optimizer, scheduler, processor,
                            postprocessor, num_processes=world, batch_size=2 * pairs_per_rank)
            torch.save(states, stage / "training_state/rank_rng.pt")
            save(stage / "TREE_CHECKPOINT_COMPLETE.json", {
                "step": step, "contract_sha256": contract_hash,
                "index_content_sha256": manifest["content_sha256"], "per_rank_rng_saved": True,
                "model_bytes": (stage / "pretrained_model/model.safetensors").stat().st_size,
                "model_sha256": file_sha256(stage / "pretrained_model/model.safetensors"),
            })
            stage.rename(destination)
            update_last_checkpoint(destination)
            print(json.dumps({"event": "checkpoint_saved", "step": step, "path": str(destination)}), flush=True)
        if world > 1:
            dist.barrier()
        set_rng_state(states[rank])

    log = (output / "metrics.jsonl").open("a") if rank == 0 else None
    native_checked = False
    last_prepared = None
    try:
        for step in range(start, stop):
            tick = time.monotonic()
            raw = next(iterator)
            data_seconds = time.monotonic() - tick
            prepared = prepare_native_batch(raw, processor)
            valid, source = raw["valid"].to(device), raw["source"].to(device)
            if args.smoke and not native_checked:
                parity = verify_native_reduction(policy, prepared, valid)
                if rank == 0:
                    save(output / "native_loss_parity.json", parity)
                native_checked = True
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, source_losses = wrapped(prepared, valid, source)
            if not bool(torch.isfinite(loss)):
                raise ValueError(f"Nonfinite loss at step {step + 1}")
            loss.backward()
            if step == start:
                missing = [n for n, p in trainable.items() if p.grad is None]
                unexpected_missing = [n for n in missing if ".lm_head." not in n]
                bad_frozen = [n for n, p in policy.named_parameters()
                              if not p.requires_grad and p.grad is not None]
                if unexpected_missing or bad_frozen:
                    raise ValueError(f"Gradient audit failed: missing={unexpected_missing}, frozen={bad_frozen}")
                if rank == 0:
                    save(output / "gradient_audit.json", {"passed": True, "unused_head_parameters": missing})
            norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0, error_if_nonfinite=True)
            current_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            if step == start or step + 1 == stop:
                changed = [n for n, p in policy.named_parameters()
                           if n in frozen_versions and p._version != frozen_versions[n]]
                if changed:
                    raise ValueError(f"Frozen parameters were mutated: {changed[:3]}")
            metrics = torch.stack((loss.detach(), source_losses[0], source_losses[1], norm.detach()))
            if world > 1:
                dist.all_reduce(metrics)
                metrics /= world
            if args.smoke or step == start or (step + 1) % settings["log_every"] == 0:
                ids = [None] * world
                local_digest = signature({"samples": raw["metadata"]})
                if world > 1:
                    dist.all_gather_object(ids, local_digest)
                else:
                    ids[0] = local_digest
                if rank == 0:
                    row = {"event": "train_step", "step": step + 1, "loss": metrics[0].item(),
                           "loss_success": metrics[1].item(), "loss_tree": metrics[2].item(),
                           "grad_norm": metrics[3].item(), "lr": current_lr,
                           "step_seconds": time.monotonic() - tick, "data_seconds": data_seconds,
                           "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
                           "sample_digests_by_rank": ids,
                           "tree_selected_q_mean_rank0": sum(m["q_tree"] for m in raw["metadata"]
                                                             if m["source_type"] == "tree") / pairs_per_rank}
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    print(json.dumps(row), flush=True)
                    save(output / "training_state.json", dict(row, status="training"))
            if (step + 1) % interval == 0 or step + 1 == stop:
                checkpoint_save(step + 1)
            last_prepared = prepared
        if args.smoke:
            if last_prepared is None:
                raw = collate_policy_pairs([pairs[start * pairs_per_rank * world + rank * pairs_per_rank]])
                last_prepared = prepare_native_batch(raw, processor)
            state = get_rng_state()
            policy.eval()
            with torch.inference_mode():
                predicted = policy.predict_action_chunk(last_prepared)
                physical = postprocessor(predicted)
            if physical.shape[1:] != (50, 14) or not bool(torch.isfinite(physical).all()):
                raise ValueError("Native inference after training failed")
            if rank == 0:
                save(output / "inference_smoke.json", {"passed": True, "shape": list(physical.shape),
                                                       "all_finite": True})
            set_rng_state(state)
        if world > 1:
            dist.barrier()
        if rank == 0:
            save(output / "training_state.json", {"status": "completed", "step": stop,
                 "contract_sha256": contract_hash, "initial_step": start,
                 "frozen_parameter_versions_unchanged": True})
    finally:
        if log is not None:
            log.close()
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-step", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--smoke", action="store_true")
    train(parser.parse_args())

if __name__ == "__main__":
    main()
