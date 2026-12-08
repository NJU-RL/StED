#!/usr/bin/env python
from __future__ import annotations


import torch

from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

_DBG_SHAPES = True

def _install_action_pad_mask() -> None:
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    original_forward = PI05Policy.forward
    globals()["_ORIGINAL_PI05_FORWARD"] = original_forward
    globals()["_PATCHED_PI05_FORWARD"] = None

    def forward_with_action_pad_mask(
        self,
        batch: dict[str, torch.Tensor],
        reduction: str = "mean",
    ):
        action_is_pad = batch.get("action_is_pad")
        if _DBG_SHAPES:
            import os as _os
            if not _os.path.exists("/tmp/batch_shapes.txt"):
                with open("/tmp/batch_shapes.txt", "w") as f:
                    for k, v in sorted(batch.items()):
                        if isinstance(v, torch.Tensor):
                            f.write(f"{k}: {tuple(v.shape)}\n")
        if action_is_pad is None:
            return original_forward(self, batch, reduction=reduction)

        if action_is_pad.ndim != 2:
            return original_forward(self, batch, reduction=reduction)

        images, img_masks = self._preprocess_images(batch)
        has_memory_api = hasattr(self, "_prepare_memory_states")
        states, state_masks = self._prepare_memory_states(batch) if has_memory_api else (None, None)
        tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        actions = self.prepare_action(batch)
        if _DBG_SHAPES:
            with open("/tmp/batch_shapes.txt", "a") as _f:
                _f.write(f"actions={tuple(actions.shape)} ep={batch.get('episode_index')} idx={batch.get('index')} pad={None if action_is_pad is None else tuple(action_is_pad.shape)}\n")

        noise = self.model.sample_noise(actions.shape, actions.device)
        time = self.model.sample_time(actions.shape[0], actions.device)
        model_args = (images, img_masks, tokens, masks, actions, noise, time)
        if has_memory_api:
            losses = self.model.forward(*model_args, states=states, state_masks=state_masks)
        else:
            losses = self.model.forward(*model_args)

        original_action_dim = self.config.output_features[ACTION].shape[0]
        losses = losses[:, :, :original_action_dim]

        pad = action_is_pad.to(device=losses.device)
        if pad.shape[1] < losses.shape[1]:
            losses = losses[:, : pad.shape[1], :]
        elif pad.shape[1] > losses.shape[1]:
            pad = pad[:, : losses.shape[1]]

        valid = (~pad).unsqueeze(-1).to(dtype=losses.dtype)
        losses = losses * valid
        action_dim = losses.shape[2]
        valid_counts = (valid.sum(dim=(1, 2)) * action_dim).clamp(min=1.0)

        loss_dict = {
            "loss_per_dim": losses.mean(dim=[0, 1]).detach().cpu().numpy().tolist(),
        }

        if reduction == "none":
            per_sample_loss = losses.sum(dim=(1, 2)) / valid_counts
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict

        loss = losses.sum() / (valid.sum().clamp(min=1.0) * action_dim)
        loss_dict["loss"] = loss.item()
        return loss, loss_dict

    PI05Policy.forward = forward_with_action_pad_mask
    globals()["_PATCHED_PI05_FORWARD"] = forward_with_action_pad_mask
    print("[train_pi05] installed PI05Policy action_is_pad loss masking", flush=True)

def main() -> None:
    _install_action_pad_mask()

    from lerobot.scripts.lerobot_train import main as lerobot_train_main

    lerobot_train_main()

if __name__ == "__main__":
    main()
