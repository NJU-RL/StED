#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from lerobot_pi05_policy_server import LeRobotPi05Policy, WebsocketPolicyServer
from pi05_checkpoint import load_source

class VerifiedLeRobotPolicy(LeRobotPi05Policy):
    def __init__(self, checkpoint: Path, suffix: str, tokenizer: Path | None = None) -> None:
        self.ckpt_path = checkpoint.resolve()
        self.device = "cuda:0"
        self.pi0_step = 50
        self.suffix = suffix
        self.policy, self.preprocessor, self.postprocessor = load_source(
            self.ckpt_path, self.device, "source", tokenizer,
        )
        self.policy.config.num_inference_steps = 10
        self._state_dim = self.policy.config.input_features["observation.state"].shape[0]
        self._action_dim = self.policy.config.output_features["action"].shape[0]
        self._state_input_dim = self._state_dim
        self._action_output_dim = self._action_dim
        self._official_base_adapter = False
        self._adapter_stats = None

    def _example_to_lerobot_observation(self, example: dict) -> dict:
        example = dict(example, lang=str(example.get("lang", "")) + self.suffix)
        return super()._example_to_lerobot_observation(example)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--instruction-suffix", default="")
    parser.add_argument("--tokenizer-path", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    policy = VerifiedLeRobotPolicy(args.checkpoint, args.instruction_suffix, args.tokenizer_path)
    manifest = {
        "backend": "lerobot_pi05", "native_lerobot_network_loaded": True,
        "checkpoint": str(args.checkpoint.resolve()), "strict_load": True,
        "tokenizer_path": str((args.tokenizer_path or args.checkpoint / "tokenizer").resolve()),
        "instruction_suffix": args.instruction_suffix, "denoising_steps": 10,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    server = WebsocketPolicyServer(
        policy=policy, host="127.0.0.1", port=args.port, idle_timeout=-1,
        metadata={**manifest, "env": "robotwin", "action_format": "absolute",
                  "action_steps": policy.pi0_step, "num_inference_steps": 10},
    )
    server.serve_forever()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
