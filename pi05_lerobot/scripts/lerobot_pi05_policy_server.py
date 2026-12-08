#!/usr/bin/env python
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_PI05_LEROBOT_ROOT = _HERE.parent
_RELEASE_ROOT = _PI05_LEROBOT_ROOT.parent
BRIDGE_ROOT = _RELEASE_ROOT / "vla_eval_bridge"
if str(BRIDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(BRIDGE_ROOT))

from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

torch._dynamo.config.disable = True

torch.compile = lambda f, **kw: f

class LeRobotPi05Policy:

    def __init__(
        self,
        ckpt_path: str,
        pi0_step: int = 50,
        device: str = "cuda",
    ) -> None:
        self.ckpt_path = Path(ckpt_path).expanduser().resolve()
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {self.ckpt_path}")
        self.pi0_step = int(pi0_step)
        self.device = device
        self.robotwin_stats_path = None

        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05 import PI05Policy
        from lerobot.policies.pi05.configuration_pi05 import PI05Config

        def compatible_view(source: Path, label: str) -> tuple[Path, tempfile.TemporaryDirectory | None]:
            config_path = source / "config.json"
            with config_path.open() as f:
                raw_config = json.load(f)
            supported = {field.name for field in dataclasses.fields(PI05Config)}
            unknown = sorted(set(raw_config) - supported - {"type"})
            needs_device_override = str(raw_config.get("device", "")) != self.device
            if not unknown and not needs_device_override:
                return source, None
            tmpdir = tempfile.TemporaryDirectory(prefix="pi05_config_")
            compat_path = Path(tmpdir.name)
            for artifact in source.iterdir():
                if artifact.name != "config.json":
                    (compat_path / artifact.name).symlink_to(artifact)
            sanitized_config = {
                key: value for key, value in raw_config.items() if key in supported or key == "type"
            }
            if "device" in supported:
                sanitized_config["device"] = self.device
            (compat_path / "config.json").write_text(json.dumps(sanitized_config, indent=2))
            logging.warning(
                "Using compatible PI05 config view for %s: ignored=%s device=%s",
                label,
                unknown,
                self.device,
            )
            return compat_path, tmpdir

        load_path, self._compat_tmpdir = compatible_view(self.ckpt_path, "checkpoint")
        adapter_path = self.ckpt_path / "adapter_model.safetensors"
        if adapter_path.is_file():
            adapter_config_path = self.ckpt_path / "adapter_config.json"
            adapter_config = json.loads(adapter_config_path.read_text())
            base_name = raw_base = adapter_config.get("base_model_name_or_path")
            if not base_name:
                with (self.ckpt_path / "config.json").open() as f:
                    base_name = json.load(f).get("pretrained_path")
            if not base_name:
                raise RuntimeError(f"LoRA checkpoint has no base_model_name_or_path: {self.ckpt_path}")
            base_path = Path(str(base_name)).expanduser()
            if not base_path.is_absolute():
                base_path = (self.ckpt_path / base_path).resolve()
            if not (base_path / "config.json").is_file():
                raise FileNotFoundError(f"LoRA base checkpoint not found: {base_path} (from {raw_base})")
            base_load_path, self._base_compat_tmpdir = compatible_view(base_path, "base")
            base_policy = PI05Policy.from_pretrained(base_load_path)
            from peft import PeftModel

            self.policy = PeftModel.from_pretrained(
                base_policy,
                str(self.ckpt_path),
                is_trainable=False,
                local_files_only=True,
            )
            logging.info(
                "Loaded LoRA adapter: adapter=%s base=%s trainable=False",
                self.ckpt_path,
                base_path,
            )
        else:
            self._base_compat_tmpdir = None
            from transformers.initialization import no_init_weights

            with no_init_weights():
                self.policy = PI05Policy.from_pretrained(load_path, local_files_only=True, strict=True)
        self.policy.eval()
        if self.device != "cuda":
            self.policy.to(self.device)

        preprocessor_overrides = {
            "device_processor": {"device": self.device},
        }
        tokenizer_path = self.ckpt_path / "tokenizer"
        tokenizer_override = os.environ.get("PI05_TOKENIZER_PATH", "")
        if tokenizer_override:
            tokenizer_path = Path(tokenizer_override).expanduser().resolve()
        if tokenizer_path.exists():
            preprocessor_overrides["tokenizer_processor"] = {
                "tokenizer_name": str(tokenizer_path)
            }
        else:
            logging.info(
                "No checkpoint-local tokenizer at %s; using serialized tokenizer path",
                tokenizer_path,
            )

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=self.ckpt_path,
            preprocessor_overrides=preprocessor_overrides,
        )
        logging.info(
            "Loaded LeRobot pi0.5 policy: ckpt=%s chunk=%s pi0_step=%s device=%s",
            self.ckpt_path,
            self.policy.config.chunk_size,
            self.pi0_step,
            self.device,
        )
        state_feature = self.policy.config.input_features.get("observation.state")
        action_feature = self.policy.config.output_features.get("action")
        self._state_dim = int(state_feature.shape[0]) if state_feature is not None else 14
        self._action_dim = int(action_feature.shape[0]) if action_feature is not None else 14
        self._state_input_dim = self._state_dim
        normalizer_path = self.ckpt_path / "policy_preprocessor_step_3_normalizer_processor.safetensors"
        if normalizer_path.exists():
            try:
                from safetensors.torch import load_file

                normalizer_tensors = load_file(str(normalizer_path), device="cpu")
                state_q01 = normalizer_tensors.get("observation.state.q01")
                if state_q01 is not None and state_q01.numel() > 0:
                    self._state_input_dim = int(state_q01.numel())
            except Exception as exc:
                logging.warning("Could not inspect state normalizer at %s: %s", normalizer_path, exc)
        if self._state_input_dim != self._state_dim:
            logging.info(
                "Using preprocessor state dim=%s (policy max_state_dim=%s); PI05 will pad internally",
                self._state_input_dim,
                self._state_dim,
            )
        self._action_output_dim = self._action_dim
        unnormalizer_path = self.ckpt_path / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
        if unnormalizer_path.exists():
            try:
                from safetensors.torch import load_file

                unnormalizer_tensors = load_file(str(unnormalizer_path), device="cpu")
                action_q01 = unnormalizer_tensors.get("action.q01")
                if action_q01 is not None and action_q01.numel() > 0:
                    self._action_output_dim = int(action_q01.numel())
            except Exception as exc:
                logging.warning("Could not inspect action unnormalizer at %s: %s", unnormalizer_path, exc)
        if self._action_output_dim != self._action_dim:
            logging.info(
                "Using postprocessor action dim=%s (wrapped policy action dim=%s)",
                self._action_output_dim,
                self._action_dim,
            )
        self._official_base_adapter = self._state_dim > 14 or self._action_dim > 14
        self._adapter_stats = None
        self._adapter_stats_source = None

    def set_robotwin_stats(self, stats_path: str | Path) -> None:
        path = Path(stats_path).expanduser().resolve()
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            tensors = load_file(str(path))

            def read(prefix: str) -> dict[str, np.ndarray]:
                values = {}
                for key in ("min", "max"):
                    values[key] = tensors[f"{prefix}.{key}"].detach().cpu().numpy().astype(np.float32)
                values["q01"] = values["min"]
                values["q99"] = values["max"]
                return values

            self._adapter_stats = {"state": read("observation.state"), "action": read("action")}
        else:
            with path.open() as f:
                payload = json.load(f)
            self._adapter_stats = payload.get("norm_stats", payload)
        self._adapter_stats_source = str(path)
        logging.info("Using RoboTwin qpos adapter stats: %s", path)

    def _example_to_lerobot_observation(self, example: dict) -> dict:
        images = example["image"]
        if len(images) < 3:
            raise ValueError(f"pi0.5 Robotwin expects 3 camera images, got {len(images)}")

        camera_features = [
            key
            for key, feature in self.policy.config.input_features.items()
            if str(getattr(feature.type, "value", feature.type)).upper().endswith("VISUAL")
        ]
        source_images = {}
        for key in camera_features:
            lowered = key.lower()
            if "left" in lowered:
                source_images[key] = images[2]
            elif "right" in lowered:
                source_images[key] = images[1]
            else:
                source_images[key] = images[0]

        state = np.array(example["state"], dtype=np.float32, copy=True).reshape(-1)
        if self._official_base_adapter and self._adapter_stats is not None:
            stats = self._adapter_stats["state"]
            q01 = np.asarray(stats["q01"], dtype=np.float32)
            q99 = np.asarray(stats["q99"], dtype=np.float32)
            state = 2.0 * (state - q01) / (q99 - q01 + 1e-6) - 1.0
        if state.size < self._state_input_dim:
            state = np.pad(state, (0, self._state_input_dim - state.size))
        else:
            state = state[: self._state_input_dim]

        obs = {
            key: self._prepare_image(image).unsqueeze(0)
            for key, image in source_images.items()
        }
        obs["observation.state"] = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        obs["task"] = str(example.get("lang", ""))
        return obs

    @staticmethod
    def _prepare_image(img: np.ndarray) -> torch.Tensor:
        img = np.asarray(img)
        if img.ndim == 3 and img.shape[2] == 3:
            img = np.transpose(img, (2, 0, 1))
        img = np.array(img, copy=True, order="C")
        t = torch.from_numpy(img)
        if t.dtype == torch.uint8:
            t = t.to(torch.float32) / 255.0
        return t.contiguous()

    @torch.no_grad()
    def _infer_chunk(self, obs: dict) -> np.ndarray:
        processed = self.preprocessor(obs)

        chunk = self.policy.predict_action_chunk(processed)

        if chunk.ndim != 3:
            chunk = chunk.unsqueeze(0)
        bsize, chunk_size, action_dim = chunk.shape

        processed_actions = []
        for i in range(chunk_size):
            single = chunk[:, i, : self._action_output_dim]
            processed_actions.append(self.postprocessor(single))
        chunk = torch.stack(processed_actions, dim=1).squeeze(0)
        chunk = chunk.detach().cpu().numpy()
        if self._official_base_adapter and self._adapter_stats is not None:
            stats = self._adapter_stats["action"]
            q01 = np.asarray(stats["q01"], dtype=np.float32)
            q99 = np.asarray(stats["q99"], dtype=np.float32)
            chunk = (chunk[:, : q01.size] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
        return chunk

    def predict_action(
        self,
        examples: list[dict],
        sampling_seed: Optional[int] = None,
        num_samples: int = 1,
        sampling_mode: str = "sequential",
        **_: object,
    ) -> dict:
        num_samples = int(num_samples)
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")

        if num_samples > 1:
            if len(examples) != 1:
                raise ValueError(
                    "LeRobot pi0.5 candidate sampling expects exactly one example when num_samples > 1"
                )
            mode = str(sampling_mode or "sequential").lower()
            if mode not in {"sequential", "batched", "shared_prefix"}:
                raise ValueError(f"Unknown sampling_mode: {mode}")
            if mode != "sequential":
                raise NotImplementedError(
                    "Native LeRobot server implements only sampling_mode='sequential' candidate sampling. "
                    "Use 'sequential' in request_kwargs."
                )
            return {
                "actions": self._infer_candidates_sequential(examples[0], num_samples, sampling_seed),
                "num_samples": num_samples,
                "sampling_mode": "sequential",
                "timing": {"total_ms": 0.0},
            }

        if sampling_seed is not None:
            seed = int(sampling_seed) % (2**32)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        actions = []
        for example in examples:
            obs = self._example_to_lerobot_observation(example)
            chunk = self._infer_chunk(obs)
            actions.append(chunk[: self.pi0_step])
        return {"actions": np.stack(actions, axis=0)}

    @torch.no_grad()
    def _infer_candidates_sequential(
        self, example: dict, num_samples: int, sampling_seed: Optional[int]
    ) -> np.ndarray:
        actions = []
        start = time.monotonic()
        for sample_idx in range(num_samples):
            if sampling_seed is not None:
                seed = (int(sampling_seed) + sample_idx) % (2**32)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            obs = self._example_to_lerobot_observation(example)
            chunk = self._infer_chunk(obs)
            actions.append(chunk[: self.pi0_step])
        actions = np.stack(actions, axis=0).astype(np.float32)
        logging.info(
            "candidate infer: samples=%s horizon=%s elapsed_ms=%.1f",
            num_samples,
            self.pi0_step,
            (time.monotonic() - start) * 1000,
        )
        return actions

def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--port", type=int, default=5820)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--idle_timeout", type=int, default=1800)
    parser.add_argument("--pi0_step", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--robotwin_stats",
        type=str,
        default=None,
        help="Optional RoboTwin normalizer safetensors/JSON for official base adaptation.",
    )
    return parser

def main(args: argparse.Namespace) -> None:
    policy = LeRobotPi05Policy(
        ckpt_path=args.ckpt_path,
        pi0_step=args.pi0_step,
        device=args.device,
    )
    if args.robotwin_stats:
        policy.set_robotwin_stats(args.robotwin_stats)
    server = WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        idle_timeout=args.idle_timeout,
        metadata={"env": "robotwin", "backend": "lerobot_pi05", "action_format": "absolute"},
    )
    logging.info("LeRobot pi0.5 websocket policy server running on %s:%s", args.host, args.port)
    server.serve_forever()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(build_argparser().parse_args())
