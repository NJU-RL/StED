from __future__ import annotations

import math

import torch

def source_flow_loss(
    errors: torch.Tensor, valid: torch.Tensor, source: torch.Tensor,
    *, tree_lambda: float = 0.3, action_dim: int = 14,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (errors.ndim != 3 or valid.shape != errors.shape[:2]
            or source.shape != errors.shape[:1] or valid.dtype != torch.bool
            or not 0 < action_dim <= errors.shape[-1]
            or not math.isfinite(tree_lambda) or tree_lambda < 0):
        raise ValueError("Invalid source flow-loss shapes or coefficients")
    if (not bool(((source == 0) | (source == 1)).all())
            or not bool(valid.any(dim=1).all())):
        raise ValueError("Invalid source ID or sample with no valid action")
    physical = errors[..., :action_dim]
    masked = torch.where(valid.unsqueeze(-1), physical, 0.0)
    if not bool(torch.isfinite(masked).all()):
        raise ValueError("Nonfinite flow error in valid physical actions")
    means = []
    for kind in (0, 1):
        selected = source == kind
        if not bool(selected.any()):
            if kind == 0 or tree_lambda > 0:
                raise ValueError("Each active source must be present on every rank")
            means.append(masked.sum() * 0)
        else:
            denominator = valid[selected].sum() * action_dim
            means.append(masked[selected].sum() / denominator)
    losses = torch.stack(means)
    total = (losses[0] + tree_lambda * losses[1]) / (1 + tree_lambda)
    return total, losses
