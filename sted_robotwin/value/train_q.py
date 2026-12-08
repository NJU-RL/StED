from __future__ import annotations

import argparse
import math
import os
import random
import time
from functools import partial
from pathlib import Path
from typing import Any

from sted_robotwin.config import load_config
from sted_robotwin.utils import set_global_seed
from sted_robotwin.value.dataset import StEDDataset, _record_depth, collate_sted
from sted_robotwin.value.losses import StEDLossWeights, sted_q_loss
from sted_robotwin.value.q_network import MultimodalQNetwork, QNetworkConfig, resolve_action_quantile_stats
from sted_robotwin.value.q_utils import (
    build_vlm_inputs,
    prepare_processor_for_soft_tokens,
    uses_qwen_soft_tokens,
    vlm_num_candidates,
    packs_q_candidates,
)
from sted_robotwin.value.sampling import BalancedCandidateBatchSampler, load_candidate_counts

def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the distilled multimodal Q-network.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--output", default=None)
    return parser

def main(args: argparse.Namespace | None = None) -> None:
    import torch
    from torch.utils.data import DataLoader

    args = build_argparser().parse_args() if args is None else args
    cfg = load_config(args.config)
    train_cfg = cfg.get("train", {})
    set_global_seed(cfg.get("seed", 0))

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_distributed = world_size > 1 and local_rank >= 0
    rank0 = (not is_distributed) or local_rank == 0
    if is_distributed:
        import torch.distributed as dist

        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    dataset_roots = _resolve_dataset_roots(args.dataset, train_cfg, cfg)
    image_names = train_cfg.get("image_names")
    image_size = train_cfg.get("image_size")

    max_depth = train_cfg.get("max_depth")
    max_depth = int(max_depth) if max_depth is not None else None
    candidate_filter = str(train_cfg.get("candidate_filter", "all"))
    dataset = StEDDataset(dataset_roots, max_depth=max_depth, candidate_filter=candidate_filter)
    _filter_records_in_place(dataset, train_cfg, prefix="")
    if train_cfg.get("balance_candidate_costs", False):
        cache_path = train_cfg.get("candidate_count_cache")
        if is_distributed and cache_path:
            if rank0:
                dataset.candidate_counts = load_candidate_counts(dataset, cache_path)
            dist.barrier()
            if not rank0:
                dataset.candidate_counts = load_candidate_counts(dataset, cache_path)
        else:
            dataset.candidate_counts = load_candidate_counts(dataset, cache_path)
        print("Using candidate cost balancing with full epoch coverage")
    val_dataset_roots = train_cfg.get("val_dataset_dirs") or train_cfg.get("val_dataset_dir")
    val_max_depth = train_cfg.get("val_max_depth", max_depth)
    val_max_depth = int(val_max_depth) if val_max_depth is not None else None
    val_dataset = (
        StEDDataset(val_dataset_roots, max_depth=val_max_depth, candidate_filter=candidate_filter)
        if val_dataset_roots
        else None
    )
    if val_dataset is not None:
        _filter_records_in_place(val_dataset, train_cfg, prefix="val_")
    if max_depth is not None:
        print(f"Loaded train dataset with max_depth={max_depth}: {len(dataset)} samples")
    if val_dataset is not None and val_max_depth is not None:
        print(f"Loaded val dataset with max_depth={val_max_depth}: {len(val_dataset)} samples")
    if candidate_filter != "all":
        print(f"Using candidate_filter={candidate_filter}")
    print(f"Training dataset roots: {_format_dataset_roots(dataset_roots)}")
    print(f"Loaded train dataset: {len(dataset)} samples")
    if train_cfg.get("depth_sampling"):
        _print_depth_counts("train", dataset.records)
    if val_dataset is not None and train_cfg.get("val_depth_sampling", train_cfg.get("depth_sampling")):
        _print_depth_counts("val", val_dataset.records)

    model_cfg = QNetworkConfig(**train_cfg["model"])
    init_ckpt = None
    init_checkpoint_epoch = None
    init_checkpoint_global_step = None
    init_checkpoint = train_cfg.get("init_checkpoint")
    if init_checkpoint:
        init_checkpoint_path = Path(init_checkpoint)
        if not init_checkpoint_path.is_absolute():
            init_checkpoint_path = Path(args.config).resolve().parent.parent / init_checkpoint_path
        init_ckpt = torch.load(init_checkpoint_path, map_location="cpu")
        init_checkpoint_epoch = init_ckpt.get("epoch")
        init_checkpoint_global_step = init_ckpt.get("global_step")
        ckpt_model_cfg = init_ckpt.get("model_config", {})
        if model_cfg.action_q01 is None and ckpt_model_cfg.get("action_q01") is not None:
            model_cfg.action_q01 = ckpt_model_cfg["action_q01"]
        if model_cfg.action_q99 is None and ckpt_model_cfg.get("action_q99") is not None:
            model_cfg.action_q99 = ckpt_model_cfg["action_q99"]
        print(f"Loaded init checkpoint metadata from {init_checkpoint_path}")
    _populate_action_quantile_stats(model_cfg, dataset)
    model = MultimodalQNetwork(model_cfg)
    if is_distributed:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    processor = _build_processor(model_cfg) if model_cfg.use_qwen else None
    if processor is not None:
        prepare_processor_for_soft_tokens(processor, model)
    if init_ckpt is not None:
        missing, unexpected = model.load_state_dict(init_ckpt["model"], strict=False)
        print(f"Initialized model from checkpoint: missing={len(missing)} unexpected={len(unexpected)}")
        del init_ckpt
    if is_distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )

    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    weights = StEDLossWeights(**train_cfg.get("loss_weights", {}))
    epochs = int(train_cfg.get("epochs", 1))
    grad_accum_steps = int(train_cfg.get("gradient_accumulation_steps", 1))
    if grad_accum_steps <= 0:
        raise ValueError("train.gradient_accumulation_steps must be a positive integer.")
    amp_enabled = bool(train_cfg.get("amp", device.type == "cuda"))
    amp_dtype = _resolve_amp_dtype(torch, train_cfg.get("amp_dtype", model_cfg.qwen_torch_dtype))
    output_dir = Path(args.output or train_cfg.get("output_dir", "checkpoints/sted_q"))
    output_dir.mkdir(parents=True, exist_ok=True)
    wandb_run = _init_wandb(cfg, train_cfg, model_cfg, dataset_roots, output_dir) if rank0 else None
    train_steps_per_epoch = _steps_per_epoch(
        dataset, train_cfg, batch_size=int(train_cfg.get("batch_size", 4)), world_size=world_size
    )
    total_train_steps = max(math.ceil(train_steps_per_epoch / grad_accum_steps) * epochs, 1)
    scheduler = _build_scheduler(optimizer, train_cfg, total_train_steps)
    mid_saves_per_epoch = int(train_cfg.get("mid_epoch_checkpoints_per_epoch", 0) or 0)
    if mid_saves_per_epoch > 1:
        print(f"Using mid_epoch_checkpoints_per_epoch={mid_saves_per_epoch}")
    if grad_accum_steps > 1:
        print(
            f"Using gradient_accumulation_steps={grad_accum_steps}: "
            f"micro_batch_size={int(train_cfg.get('batch_size', 4))} "
            f"optimizer_steps_per_epoch={math.ceil(train_steps_per_epoch / grad_accum_steps)}"
        )

    if bool(train_cfg.get("resume_epoch_from_checkpoint", False)):
        if init_checkpoint_epoch is None:
            raise ValueError("train.resume_epoch_from_checkpoint=true requires train.init_checkpoint with epoch metadata.")
        start_epoch = int(init_checkpoint_epoch) + 1
    else:
        start_epoch = int(train_cfg.get("start_epoch", 0))

    if bool(train_cfg.get("resume_global_step_from_checkpoint", False)):
        if init_checkpoint_global_step is None:
            raise ValueError(
                "train.resume_global_step_from_checkpoint=true requires train.init_checkpoint with global_step metadata."
            )
        global_step = int(init_checkpoint_global_step)
    else:
        global_step = int(train_cfg.get("initial_global_step", 0))
    optimizer_step = int(train_cfg.get("initial_optimizer_step", global_step))
    if start_epoch or global_step or optimizer_step:
        print(
            f"Resuming train counters: start_epoch={start_epoch} "
            f"global_step={global_step} optimizer_step={optimizer_step}"
        )

    try:
        for local_epoch in range(epochs):
            epoch = start_epoch + local_epoch
            loader = _build_loader(
                dataset,
                train_cfg,
                image_names,
                image_size,
                epoch=epoch,
                prefix="",
                shuffle_without_sampling=True,
                distributed=is_distributed,
                local_rank=local_rank,
                world_size=world_size,
            )
            model.train()
            batch_fetch_start = time.perf_counter()
            interval_start = batch_fetch_start
            interval_batches = interval_nodes = interval_valid = interval_computed = 0
            optimizer.zero_grad(set_to_none=True)
            num_batches = len(loader)
            mid_checkpoint_steps = _mid_epoch_checkpoint_steps(num_batches, mid_saves_per_epoch)
            if mid_checkpoint_steps:
                print(
                    f"epoch={epoch} mid_epoch_checkpoint_batches="
                    f"{[int(step) for step in sorted(mid_checkpoint_steps)]}"
                )
            for batch_index, batch in enumerate(loader):
                step_start = time.perf_counter()
                data_time_sec = step_start - batch_fetch_start
                cpu_mask = batch["candidate_mask"]
                valid_candidates = int(cpu_mask.sum())
                interval_batches += 1
                interval_nodes += int(cpu_mask.shape[0])
                interval_valid += valid_candidates
                interval_computed += valid_candidates if packs_q_candidates(model) else cpu_mask.numel()
                batch = _to_device(batch, device, non_blocking=bool(train_cfg.get("pin_memory", False)))
                batch["actions"] = _pad_or_trim_last_dim(batch["actions"], model_cfg.action_dim)
                to_device_time_sec = time.perf_counter() - step_start
                processor_time_sec = 0.0
                forward_start = time.perf_counter()
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    if processor is None:
                        pred_q = model(
                            actions=batch["actions"],
                            image=batch["image"],
                            languages=batch["languages"],
                            candidate_mask=batch["candidate_mask"],
                        )
                    else:
                        processor_start = time.perf_counter()
                        vlm_inputs = build_vlm_inputs(
                            processor,
                            batch["languages"],
                            batch["raw_images"],
                            device,
                            sa_tokens=(
                                getattr(model, "module", model).sa_token_strings()
                                if uses_qwen_soft_tokens(model)
                                else None
                            ),
                            sa_token_ids=getattr(model, "module", model).sa_token_ids,
                            num_candidates=vlm_num_candidates(model, int(batch["actions"].shape[1])),
                            candidate_mask=cpu_mask if packs_q_candidates(model) else None,
                        )
                        processor_time_sec = time.perf_counter() - processor_start
                        pred_q = model(
                            actions=batch["actions"],
                            vlm_inputs=vlm_inputs,
                            candidate_mask=batch["candidate_mask"],
                        )
                forward_time_sec = time.perf_counter() - forward_start
                pred_q = pred_q.float()
                loss_start = time.perf_counter()
                total, logs = sted_q_loss(
                    pred_q,
                    batch["mcts_q"],
                    batch["visit_counts"],
                    batch["candidate_mask"],
                    weights=weights,
                    policy_tau=float(train_cfg.get("policy_tau", 1.0)),
                    rank_margin=float(train_cfg.get("rank_margin", 0.05)),
                    target_mask=batch.get("target_mask"),
                )
                loss_time_sec = time.perf_counter() - loss_start
                backward_start = time.perf_counter()
                (total / grad_accum_steps).backward()
                should_step = ((batch_index + 1) % grad_accum_steps == 0) or (batch_index + 1 == num_batches)
                grad_norm = None
                if should_step:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        float(train_cfg.get("grad_clip", 1.0)),
                    )
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_step += 1
                backward_time_sec = time.perf_counter() - backward_start
                step_time_sec = time.perf_counter() - step_start

                should_log = global_step % int(train_cfg.get("log_every", 20)) == 0
                interval_logs = {}
                if should_log:
                    interval_logs = _interval_metrics(
                        device, interval_start, interval_batches, interval_nodes,
                        interval_valid, interval_computed, is_distributed,
                    )
                if rank0 and should_log:
                    scalar_logs = {key: float(value.detach().cpu()) for key, value in logs.items()}
                    grad_norm_value = (
                        float(grad_norm.detach().cpu() if hasattr(grad_norm, "detach") else grad_norm)
                        if grad_norm is not None
                        else float("nan")
                    )
                    scalar_logs.update(
                        {
                            "grad_norm": grad_norm_value,
                            "epoch": float(epoch),
                            "lr": float(optimizer.param_groups[0]["lr"]),
                            "optimizer_step": float(optimizer_step),
                            "gradient_accumulation_steps": float(grad_accum_steps),
                            "did_optimizer_step": float(should_step),
                            "data_time_sec": float(data_time_sec),
                            "to_device_time_sec": float(to_device_time_sec),
                            "processor_time_sec": float(processor_time_sec),
                            "forward_time_sec": float(forward_time_sec),
                            "loss_time_sec": float(loss_time_sec),
                            "backward_time_sec": float(backward_time_sec),
                            "step_time_sec": float(step_time_sec),
                        }
                    )
                    scalar_logs.update(interval_logs)
                    print(f"epoch={epoch} step={global_step} {scalar_logs}")
                    if wandb_run is not None:
                        wandb_run.log(scalar_logs, step=global_step)
                if should_log:
                    interval_start = time.perf_counter()
                    interval_batches = interval_nodes = interval_valid = interval_computed = 0
                global_step += 1
                batch_number = batch_index + 1
                if rank0 and batch_number in mid_checkpoint_steps:
                    mid_index = mid_checkpoint_steps[batch_number]
                    mid_name = f"q_network_epoch{epoch:03d}_mid{mid_index:02d}_step{global_step:06d}.pt"
                    _save_checkpoint(
                        output_dir,
                        model,
                        model_cfg,
                        epoch=epoch,
                        global_step=global_step,
                        checkpoint_name=mid_name,
                        checkpoint_type="mid_epoch",
                        extra_metadata={
                            "batch_index": int(batch_index),
                            "batch_number": int(batch_number),
                            "num_batches": int(num_batches),
                            "mid_index": int(mid_index),
                            "mid_epoch_checkpoints_per_epoch": int(mid_saves_per_epoch),
                        },
                    )
                batch_fetch_start = time.perf_counter()

            ckpt_path = None
            if rank0:
                ckpt_path = _save_checkpoint(
                    output_dir,
                    model,
                    model_cfg,
                    epoch=epoch,
                    global_step=global_step,
                    checkpoint_name=f"q_network_epoch{epoch:03d}.pt",
                    checkpoint_type="epoch_end",
                )
            if rank0 and wandb_run is not None:
                wandb_run.log({"checkpoint_epoch": int(epoch)}, step=global_step)
                if bool(train_cfg.get("wandb", {}).get("log_checkpoints", False)):
                    wandb_run.save(str(ckpt_path))
            if rank0 and val_dataset is not None and (epoch + 1) % int(train_cfg.get("eval_every_epochs", 1)) == 0:
                val_loader = _build_loader(
                    val_dataset,
                    train_cfg,
                    image_names,
                    image_size,
                    epoch=epoch,
                    prefix="val_",
                    shuffle_without_sampling=False,
                )
                val_logs = _evaluate_loss(
                    getattr(model, "module", model),
                    val_loader,
                    device,
                    model_cfg,
                    processor,
                    weights,
                    amp_enabled,
                    amp_dtype,
                    train_cfg,
                    max_batches=(
                        int(train_cfg["val_max_batches"]) if train_cfg.get("val_max_batches") is not None else None
                    ),
                )
                val_logs["epoch"] = float(epoch)
                print(f"val epoch={epoch} step={global_step} {val_logs}")
                if wandb_run is not None:
                    wandb_run.log(val_logs, step=global_step)
            if is_distributed:
                dist.barrier()
    finally:
        if rank0 and wandb_run is not None:
            wandb_run.finish()
        if is_distributed:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.barrier()
                dist.destroy_process_group()

def _build_loader(
    dataset: StEDDataset,
    train_cfg: dict,
    image_names,
    image_size,
    epoch: int,
    prefix: str = "",
    shuffle_without_sampling: bool = True,
    distributed: bool = False,
    local_rank: int = 0,
    world_size: int = 1,
):
    from torch.utils.data import DataLoader

    batch_size = int(train_cfg.get(f"{prefix}batch_size", train_cfg.get("batch_size", 4)))
    num_workers = int(train_cfg.get(f"{prefix}num_workers", train_cfg.get("num_workers", 0)))
    sample_cfg = train_cfg.get(f"{prefix}depth_sampling")
    if prefix == "val_" and sample_cfg is None:
        sample_cfg = train_cfg.get("depth_sampling")
    source_sample_cfg = _source_sampling_config(train_cfg, prefix)

    sampler = None
    batch_sampler = None
    shuffle = bool(shuffle_without_sampling)
    if distributed and (sample_cfg or source_sample_cfg):
        raise ValueError("DDP training does not support depth_sampling or source_sampling; remove them from the config.")
    if sample_cfg and source_sample_cfg:
        raise ValueError(f"{prefix or 'train_'}loader cannot use depth_sampling and source_sampling together.")
    if prefix == "" and train_cfg.get("balance_candidate_costs", False):
        if sample_cfg or source_sample_cfg:
            raise ValueError("Candidate cost balancing requires full epoch sampling.")
        batch_sampler = BalancedCandidateBatchSampler(
            dataset.candidate_counts, batch_size,
            world_size if distributed else 1, local_rank if distributed else 0,
            seed=int(train_cfg.get("sampling_seed", 0)), epoch=epoch,
        )
        shuffle = False
    elif distributed:
        from torch.utils.data.distributed import DistributedSampler

        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=local_rank,
            shuffle=shuffle,
            seed=int(train_cfg.get("sampling_seed", 0)),
            drop_last=False,
        )
        sampler.set_epoch(epoch)
        shuffle = False
    elif source_sample_cfg:
        sample_count = _source_sample_count(train_cfg, source_sample_cfg, prefix, batch_size, len(dataset))
        sampler = _sample_source_indices(
            dataset.records,
            source_sample_cfg,
            sample_count=sample_count,
            seed=int(train_cfg.get("sampling_seed", 0)),
            epoch=epoch + (100000 if prefix == "val_" else 0),
        )
        shuffle = False
        print(f"{prefix or 'train_'}epoch={epoch} sampled {len(sampler)} records by source")
    elif sample_cfg:
        sample_count = _sample_count(train_cfg, prefix, batch_size)
        sampler = _sample_depth_indices(
            dataset.records,
            ratios=sample_cfg,
            sample_count=sample_count,
            seed=int(train_cfg.get("sampling_seed", 0)),
            epoch=epoch + (100000 if prefix == "val_" else 0),
        )
        shuffle = False
        print(f"{prefix or 'train_'}epoch={epoch} sampled {len(sampler)} records by depth")

    batching = {"batch_sampler": batch_sampler} if batch_sampler is not None else {
        "batch_size": batch_size, "shuffle": shuffle, "sampler": sampler,
    }
    return DataLoader(
        dataset,
        **batching,
        num_workers=num_workers,
        pin_memory=bool(train_cfg.get("pin_memory", False)),
        collate_fn=partial(collate_sted, image_names=image_names, image_size=image_size),
    )

def _mid_epoch_checkpoint_steps(num_batches: int, saves_per_epoch: int) -> dict[int, int]:
    num_batches = int(num_batches)
    saves_per_epoch = int(saves_per_epoch)
    if num_batches <= 1 or saves_per_epoch <= 1:
        return {}
    checkpoints: dict[int, int] = {}
    for mid_index in range(1, saves_per_epoch):
        batch_number = int(math.ceil(num_batches * mid_index / saves_per_epoch))
        if 0 < batch_number < num_batches and batch_number not in checkpoints:
            checkpoints[batch_number] = int(mid_index)
    return checkpoints

def _save_checkpoint(
    output_dir: Path,
    model,
    model_cfg: QNetworkConfig,
    *,
    epoch: int,
    global_step: int,
    checkpoint_name: str,
    checkpoint_type: str,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    import torch

    state_model = getattr(model, "module", model)
    ckpt = {
        "model": state_model.state_dict(),
        "model_config": model_cfg.__dict__,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "checkpoint_type": str(checkpoint_type),
    }
    if extra_metadata:
        ckpt.update(extra_metadata)
    ckpt_path = output_dir / checkpoint_name
    tmp_ckpt_path = ckpt_path.with_name(f"{ckpt_path.name}.tmp")
    print(f"Saving checkpoint: {ckpt_path}")
    torch.save(ckpt, tmp_ckpt_path)
    tmp_ckpt_path.replace(ckpt_path)
    print(f"Saved checkpoint: {ckpt_path} size_bytes={ckpt_path.stat().st_size}")
    return ckpt_path

def _resolve_dataset_roots(args_dataset, train_cfg: dict, cfg: dict):
    if args_dataset:
        return args_dataset
    if train_cfg.get("dataset_dirs"):
        return train_cfg["dataset_dirs"]
    dataset_dir = train_cfg.get("dataset_dir") or cfg.get("collect", {}).get("output_dir")
    if dataset_dir is None:
        raise ValueError("Dataset directory must be provided via --dataset, train.dataset_dir, or train.dataset_dirs.")
    return dataset_dir

def _format_dataset_roots(dataset_roots) -> str:
    if isinstance(dataset_roots, (list, tuple)):
        return ", ".join(str(item) for item in dataset_roots)
    return str(dataset_roots)

def _filter_records_in_place(dataset: StEDDataset, train_cfg: dict, prefix: str = "") -> None:
    records = dataset.records
    episode_start = train_cfg.get(f"{prefix}episode_start")
    episode_end = train_cfg.get(f"{prefix}episode_end")
    include_tasks = _task_set(train_cfg.get(f"{prefix}include_tasks"))
    exclude_tasks = _task_set(train_cfg.get(f"{prefix}exclude_tasks"))
    if episode_start is None and episode_end is None and not include_tasks and not exclude_tasks:
        return
    filtered = []
    for record in records:
        episode_id = int(record.get("episode_id", -1))
        task_name = _task_name(record)
        if episode_start is not None and episode_id < int(episode_start):
            continue
        if episode_end is not None and episode_id >= int(episode_end):
            continue
        if include_tasks and task_name not in include_tasks:
            continue
        if exclude_tasks and task_name in exclude_tasks:
            continue
        filtered.append(record)
    dataset.records = filtered
    print(f"Filtered {prefix or 'train_'}dataset: {len(records)} -> {len(filtered)} records")

def _sample_depth_indices(records: list[dict], ratios: dict, sample_count: int, seed: int, epoch: int) -> list[int]:
    buckets: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        bucket = _depth_bucket(_record_depth(record))
        buckets.setdefault(bucket, []).append(index)

    counts = _ratio_counts(ratios, sample_count)
    rng = random.Random(seed + epoch)
    sampled: list[int] = []
    for bucket, count in counts.items():
        choices = buckets.get(str(bucket), [])
        if not choices:
            print(f"Warning: depth bucket {bucket!r} is empty; skipping {count} requested samples")
            continue
        replace = count > len(choices)
        if replace:
            sampled.extend(rng.choice(choices) for _ in range(count))
        else:
            sampled.extend(rng.sample(choices, count))
    rng.shuffle(sampled)
    return sampled

def _ratio_counts(ratios: dict, sample_count: int) -> dict[str, int]:
    normalized = {str(key): float(value) for key, value in ratios.items()}
    total = sum(normalized.values())
    if total <= 0:
        raise ValueError("depth_sampling ratios must sum to a positive value.")
    raw = {key: value / total * int(sample_count) for key, value in normalized.items()}
    counts = {key: int(math.floor(value)) for key, value in raw.items()}
    remainder = int(sample_count) - sum(counts.values())
    for key, _ in sorted(raw.items(), key=lambda item: item[1] - math.floor(item[1]), reverse=True)[:remainder]:
        counts[key] += 1
    return counts

def _depth_bucket(depth: int) -> str:
    depth = int(depth)
    if depth >= 8:
        return ">=8"
    return str(depth)

def _steps_per_epoch(dataset: StEDDataset, train_cfg: dict, batch_size: int, world_size: int = 1) -> int:
    source_sample_cfg = _source_sampling_config(train_cfg, "")
    if source_sample_cfg:
        sample_count = _source_sample_count(train_cfg, source_sample_cfg, "", batch_size, len(dataset))
    elif train_cfg.get("depth_sampling"):
        sample_count = _sample_count(train_cfg, "", batch_size)
    else:
        sample_count = len(dataset)
    return int(math.ceil(sample_count / max(batch_size * world_size, 1)))

def _source_sampling_config(train_cfg: dict, prefix: str) -> dict | None:
    cfg = train_cfg.get(f"{prefix}source_sampling")
    if prefix == "val_" and cfg is None:
        cfg = train_cfg.get("val_source_sampling")
    if not cfg or not bool(cfg.get("enabled", True)):
        return None
    if not cfg.get("groups"):
        raise ValueError(f"{prefix or 'train_'}source_sampling requires groups.")
    return cfg

def _source_sample_count(
    train_cfg: dict,
    source_sample_cfg: dict,
    prefix: str,
    batch_size: int,
    default_count: int,
) -> int:
    if source_sample_cfg.get("samples_per_epoch") is not None:
        return int(source_sample_cfg["samples_per_epoch"])
    if prefix == "val_":
        if source_sample_cfg.get("sample_steps") is not None:
            return int(source_sample_cfg["sample_steps"]) * int(batch_size)
        if source_sample_cfg.get("samples_per_eval") is not None:
            return int(source_sample_cfg["samples_per_eval"])
    if train_cfg.get(f"{prefix}samples_per_epoch") is not None:
        return int(train_cfg[f"{prefix}samples_per_epoch"])
    if train_cfg.get("samples_per_epoch") is not None:
        return int(train_cfg["samples_per_epoch"])
    return int(default_count)

def _sample_source_indices(records: list[dict], cfg: dict, sample_count: int, seed: int, epoch: int) -> list[int]:
    groups = _normalize_source_groups(cfg.get("groups"))
    buckets: dict[str, list[int]] = {group["name"]: [] for group in groups}
    unmatched: list[int] = []
    for index, record in enumerate(records):
        group_name = _source_group_name(record, groups)
        if group_name is None:
            unmatched.append(index)
            continue
        buckets[group_name].append(index)

    ratios = {group["name"]: float(group.get("ratio", group.get("weight", 1.0))) for group in groups}
    counts = _ratio_counts(ratios, sample_count)
    rng = random.Random(seed + epoch)
    sampled: list[int] = []
    for group in groups:
        name = group["name"]
        choices = buckets.get(name, [])
        count = int(counts.get(name, 0))
        if not choices:
            print(f"Warning: source group {name!r} is empty; skipping {count} requested samples")
            continue
        replace = count > len(choices)
        if replace:
            sampled.extend(rng.choice(choices) for _ in range(count))
        else:
            sampled.extend(rng.sample(choices, count))
    rng.shuffle(sampled)
    bucket_sizes = {name: len(items) for name, items in buckets.items()}
    sampled_counts = {name: int(counts.get(name, 0)) for name in buckets}
    print(
        "source_sampling "
        f"available={bucket_sizes} sampled={sampled_counts} unmatched={len(unmatched)}"
    )
    if unmatched:
        unmatched_preview = sorted({_record_manifest_root(records[index]) for index in unmatched})[:5]
        print(f"Warning: source_sampling unmatched manifest roots preview={unmatched_preview}")
    return sampled

def _normalize_source_groups(groups_cfg) -> list[dict]:
    if isinstance(groups_cfg, dict):
        groups_iter = [dict(value, name=str(key)) for key, value in groups_cfg.items()]
    else:
        groups_iter = [dict(item) for item in groups_cfg]
    groups: list[dict] = []
    for group in groups_iter:
        name = str(group.get("name") or "").strip()
        if not name:
            raise ValueError("source_sampling groups must each have a name.")
        roots = group.get("roots", group.get("dataset_dirs", group.get("dataset_dir")))
        if roots is None:
            raise ValueError(f"source_sampling group {name!r} requires roots.")
        if isinstance(roots, (str, Path)):
            roots = [roots]
        resolved_roots = [_resolve_source_root(root) for root in roots]
        if not resolved_roots:
            raise ValueError(f"source_sampling group {name!r} has no roots.")
        group["name"] = name
        group["roots"] = resolved_roots
        groups.append(group)
    return groups

def _source_group_name(record: dict, groups: list[dict]) -> str | None:
    manifest_root = _resolve_source_root(_record_manifest_root(record))
    for group in groups:
        for root in group["roots"]:
            if _path_is_relative_to(manifest_root, root):
                return str(group["name"])
    return None

def _record_manifest_root(record: dict) -> str:
    return str(record.get("_manifest_root", ""))

def _resolve_source_root(path_value) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()

def _path_is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True

def _sample_count(train_cfg: dict, prefix: str, batch_size: int) -> int:
    if prefix == "val_":
        if train_cfg.get("val_sample_steps") is not None:
            return int(train_cfg["val_sample_steps"]) * int(batch_size)
        if train_cfg.get("val_samples_per_eval") is not None:
            return int(train_cfg["val_samples_per_eval"])
    if train_cfg.get(f"{prefix}samples_per_epoch") is not None:
        return int(train_cfg[f"{prefix}samples_per_epoch"])
    if train_cfg.get("samples_per_epoch") is not None:
        return int(train_cfg["samples_per_epoch"])
    raise ValueError(f"{prefix or 'train_'}depth_sampling requires samples_per_epoch or val_sample_steps.")

def _build_scheduler(optimizer, train_cfg: dict, total_steps: int):
    scheduler_name = str(train_cfg.get("scheduler", "none")).lower()
    if scheduler_name in {"", "none", "constant"}:
        return None
    if scheduler_name != "cosine":
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    base_lr = float(train_cfg.get("lr", 1e-4))
    min_lr = float(train_cfg.get("min_lr", 0.0))
    min_factor = min_lr / base_lr if base_lr > 0 else 0.0
    warmup_steps = train_cfg.get("warmup_steps")
    if warmup_steps is None:
        warmup_steps = int(round(float(train_cfg.get("warmup_ratio", 0.0)) * int(total_steps)))
    warmup_steps = max(int(warmup_steps), 0)
    total_steps = max(int(total_steps), 1)
    print(f"Using cosine scheduler: total_steps={total_steps} warmup_steps={warmup_steps} min_lr={min_lr}")

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(float(step + 1) / float(warmup_steps), 1e-8)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_factor + (1.0 - min_factor) * cosine

    from torch.optim.lr_scheduler import LambdaLR

    return LambdaLR(optimizer, lr_lambda)

def _print_depth_counts(name: str, records: list[dict]) -> None:
    counts: dict[str, int] = {}
    for record in records:
        bucket = _depth_bucket(_record_depth(record))
        counts[bucket] = counts.get(bucket, 0) + 1
    print(f"{name} depth buckets: {dict(sorted(counts.items()))}")

def _task_set(value) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        value = [value]
    return {_normalize_task_name(str(item)) for item in value}

def _task_name(record: dict) -> str:
    return _normalize_task_name(str(record.get("task_id") or record.get("task_name") or ""))

def _normalize_task_name(name: str) -> str:
    return name.split(":")[-1]

def _to_device(batch, device, non_blocking: bool = False):
    import torch

    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device, non_blocking=non_blocking) if isinstance(value, torch.Tensor) else value
    return moved

def _interval_metrics(
    device: Any, start: float, batches: int, nodes: int,
    valid: int, computed: int, distributed: bool,
) -> dict[str, float]:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = torch.tensor(time.perf_counter() - start, dtype=torch.float64, device=device)
    counts = torch.tensor([nodes, valid, computed], dtype=torch.float64, device=device)
    if distributed:
        import torch.distributed as dist

        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    seconds = max(float(elapsed.cpu()), 1e-9)
    node_count, valid_count, computed_count = counts.cpu().tolist()
    return {
        "interval_batches": float(batches),
        "interval_wall_time_sec": seconds,
        "interval_step_time_sec": seconds / batches,
        "interval_samples_per_sec": node_count / seconds,
        "interval_valid_candidates": valid_count,
        "interval_computed_candidates": computed_count,
    }

def _evaluate_loss(
    model,
    loader,
    device,
    model_cfg: QNetworkConfig,
    processor,
    weights: StEDLossWeights,
    amp_enabled: bool,
    amp_dtype,
    train_cfg: dict,
    max_batches: int | None = None,
) -> dict[str, float]:
    import torch

    was_training = model.training
    model.eval()
    totals: dict[str, float] = {}
    num_batches = 0
    with torch.no_grad():
        for batch in loader:
            cpu_mask = batch["candidate_mask"]
            batch = _to_device(batch, device)
            batch["actions"] = _pad_or_trim_last_dim(batch["actions"], model_cfg.action_dim)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                if processor is None:
                    pred_q = model(
                        actions=batch["actions"],
                        image=batch["image"],
                        languages=batch["languages"],
                        candidate_mask=batch["candidate_mask"],
                    )
                else:
                    vlm_inputs = build_vlm_inputs(
                        processor,
                        batch["languages"],
                        batch["raw_images"],
                        device,
                        sa_tokens=(
                            getattr(model, "module", model).sa_token_strings()
                            if uses_qwen_soft_tokens(model)
                            else None
                        ),
                        sa_token_ids=getattr(model, "module", model).sa_token_ids,
                        num_candidates=vlm_num_candidates(model, int(batch["actions"].shape[1])),
                        candidate_mask=cpu_mask if packs_q_candidates(model) else None,
                    )
                    pred_q = model(
                        actions=batch["actions"],
                        vlm_inputs=vlm_inputs,
                        candidate_mask=batch["candidate_mask"],
                    )
            _, logs = sted_q_loss(
                pred_q.float(),
                batch["mcts_q"],
                batch["visit_counts"],
                batch["candidate_mask"],
                weights=weights,
                policy_tau=float(train_cfg.get("policy_tau", 1.0)),
                rank_margin=float(train_cfg.get("rank_margin", 0.05)),
                target_mask=batch.get("target_mask"),
            )
            for key, value in logs.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach().cpu())
            num_batches += 1
            if max_batches is not None and num_batches >= max_batches:
                break
    if was_training:
        model.train()
    denom = max(num_batches, 1)
    return {f"val/{key}": value / denom for key, value in totals.items()} | {"val/batches": float(num_batches)}

def _init_wandb(cfg: dict, train_cfg: dict, model_cfg: QNetworkConfig, dataset_dir: str, output_dir: Path):
    wandb_cfg = train_cfg.get("wandb", {})
    if not bool(wandb_cfg.get("enabled", False)):
        return None
    try:
        import wandb
    except ImportError as exc:
        raise ImportError("train.wandb.enabled=true requires wandb. Install wandb in the training environment.") from exc

    run_config = {
        "seed": cfg.get("seed", 0),
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "train": _jsonable(train_cfg),
        "model": _jsonable(model_cfg.__dict__),
    }
    return wandb.init(
        entity=wandb_cfg.get("entity"),
        project=wandb_cfg.get("project", "sted-robotwin-q"),
        name=wandb_cfg.get("name"),
        group=wandb_cfg.get("group"),
        tags=wandb_cfg.get("tags"),
        mode=wandb_cfg.get("mode"),
        config=run_config,
    )

def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value

def _pad_or_trim_last_dim(tensor, dim: int):
    import torch.nn.functional as F

    current = tensor.shape[-1]
    if current == dim:
        return tensor
    if current > dim:
        return tensor[..., :dim]
    return F.pad(tensor, (0, dim - current))

def _populate_action_quantile_stats(model_cfg: QNetworkConfig, dataset: StEDDataset) -> None:
    if model_cfg.action_q01 is None and model_cfg.action_q99 is None and model_cfg.action_norm_stats_path is None:
        q01, q99 = _compute_dataset_action_quantiles(dataset, int(model_cfg.action_dim))
        model_cfg.action_q01 = q01.tolist()
        model_cfg.action_q99 = q99.tolist()
        print(
            "Computed Q-model action quantile stats: "
            f"q01={q01.tolist()} q99={q99.tolist()}"
        )
        return

    q01, q99 = resolve_action_quantile_stats(model_cfg)
    model_cfg.action_q01 = _to_float_list(q01)
    model_cfg.action_q99 = _to_float_list(q99)

def _compute_dataset_action_quantiles(dataset: StEDDataset, action_dim: int):
    import numpy as np

    chunks = []
    for record in dataset.records:
        manifest_root = Path(record.get("_manifest_root", dataset.root))
        with np.load(manifest_root / record["array_path"]) as arrays:
            actions = np.asarray(arrays["actions"], dtype=np.float32)
            if getattr(dataset, "candidate_filter", "all") == "visited":
                visit_counts = np.asarray(arrays["visit_counts"])
                keep = visit_counts > 0
                if not np.any(keep):
                    best_index = int(record.get("best_index", 0))
                    best_index = int(np.clip(best_index, 0, max(len(visit_counts) - 1, 0)))
                    keep = np.zeros_like(visit_counts, dtype=bool)
                    if keep.size:
                        keep[best_index] = True
                actions = actions[keep]
        actions = _pad_or_trim_np(actions, int(action_dim))
        chunks.append(actions.reshape(-1, int(action_dim)))
    if not chunks:
        raise ValueError("Cannot compute action quantile stats from an empty Q-model dataset.")
    flat_actions = np.concatenate(chunks, axis=0)
    q01 = np.quantile(flat_actions, 0.01, axis=0).astype(np.float32)
    q99 = np.quantile(flat_actions, 0.99, axis=0).astype(np.float32)
    return q01, q99

def _pad_or_trim_np(array, dim: int):
    import numpy as np

    current = array.shape[-1]
    if current == dim:
        return array
    if current > dim:
        return array[..., :dim]
    padded = np.zeros(array.shape[:-1] + (dim,), dtype=np.float32)
    padded[..., :current] = array
    return padded

def _to_float_list(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [float(item) for item in value]

def _resolve_amp_dtype(torch, dtype_name: str | None):
    if dtype_name is None:
        return torch.bfloat16
    normalized = str(dtype_name).lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported amp dtype: {dtype_name}")
    return mapping[normalized]

def _build_processor(model_cfg: QNetworkConfig):
    try:
        from transformers import AutoProcessor
    except ImportError as exc:
        raise ImportError("train.model.use_qwen=true requires transformers and a Qwen-VL processor.") from exc
    return AutoProcessor.from_pretrained(model_cfg.vlm_model_name, trust_remote_code=True)

if __name__ == "__main__":
    main()
