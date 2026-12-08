from __future__ import annotations

from dataclasses import dataclass

@dataclass
class StEDLossWeights:
    value: float = 1.0
    policy: float = 0.2
    rank: float = 0.1
    td: float = 0.0

def masked_mean(values, mask, eps: float = 1e-6):
    import torch

    values = values * mask.to(values.dtype)
    return values.sum() / mask.to(values.dtype).sum().clamp_min(eps)

def value_loss(pred_q, target_q, mask):
    import torch.nn.functional as F

    loss = F.huber_loss(pred_q, target_q, reduction="none")
    return masked_mean(loss, mask)

def policy_kl_loss(pred_q, visit_counts, mask, tau: float = 1.0):
    import torch
    import torch.nn.functional as F

    masked_counts = torch.where(mask, visit_counts.clamp_min(0.0), torch.zeros_like(visit_counts))
    target = masked_counts.pow(1.0 / max(float(tau), 1e-6))
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    logits = pred_q / max(float(tau), 1e-6)
    logits = torch.where(mask, logits, torch.full_like(logits, -1e9))
    log_probs = F.log_softmax(logits, dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()

def pairwise_rank_loss(pred_q, target_q, mask, margin: float = 0.05):
    import torch
    import torch.nn.functional as F

    diff_target = target_q.unsqueeze(-1) - target_q.unsqueeze(-2)
    diff_pred = pred_q.unsqueeze(-1) - pred_q.unsqueeze(-2)
    pair_mask = mask.unsqueeze(-1) & mask.unsqueeze(-2) & (diff_target > 0)
    if not pair_mask.any():
        return pred_q.sum() * 0.0
    return F.relu(float(margin) - diff_pred[pair_mask]).mean()

def chunk_td_loss(q_taken, reward, next_q, done, gamma_h):
    import torch.nn.functional as F

    target = reward + gamma_h * (1.0 - done.to(reward.dtype)) * next_q.detach()
    return F.mse_loss(q_taken, target)

def sted_q_loss(
    pred_q,
    target_q,
    visit_counts,
    mask,
    weights: StEDLossWeights | None = None,
    policy_tau: float = 1.0,
    rank_margin: float = 0.05,
    td_inputs: dict | None = None,
    target_mask=None,
):
    weights = weights or StEDLossWeights()
    visited_mask = visit_counts > 0
    value_mask = mask & visited_mask
    if target_mask is not None:
        value_mask = value_mask & target_mask
    losses = {
        "value": value_loss(pred_q, target_q, value_mask),
        "policy": policy_kl_loss(pred_q, visit_counts, mask, tau=policy_tau),
        "rank": pairwise_rank_loss(pred_q, target_q, value_mask, margin=rank_margin),
    }
    total = weights.value * losses["value"] + weights.policy * losses["policy"] + weights.rank * losses["rank"]
    if td_inputs is not None and weights.td > 0.0:
        losses["td"] = chunk_td_loss(**td_inputs)
        total = total + weights.td * losses["td"]
    else:
        losses["td"] = pred_q.sum() * 0.0
    losses["total"] = total
    return total, losses
