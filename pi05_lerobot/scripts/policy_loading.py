from __future__ import annotations
import torch
from pathlib import Path

def promote_expert_parameters(
    policy: torch.nn.Module, checkpoint: Path | None = None,
) -> int:
    count = 0
    for parameter in policy.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.to(torch.float32)
            count += parameter.numel()
    if checkpoint is not None:
        from safetensors import safe_open

        with safe_open(str(checkpoint / "model.safetensors"), framework="pt") as saved:
            keys = set(saved.keys())
            for name, parameter in policy.named_parameters():
                if parameter.requires_grad:
                    if name not in keys:
                        raise ValueError(f"Trainable parameter missing from checkpoint: {name}")
                    if saved.get_slice(name).get_dtype() == "F32":
                        with torch.no_grad():
                            parameter.copy_(saved.get_tensor(name).to(parameter.device))
    return count

ACTION_MARKERS = (
    "gemma_expert",
    "action_in_proj",
    "action_out_proj",
    "time_mlp_in",
    "time_mlp_out",
)
