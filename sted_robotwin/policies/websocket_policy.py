from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from time import monotonic

from sted_robotwin.data_types import CandidateAction, Observation
from sted_robotwin.utils import stable_hash

def _action_key(actions: Any) -> bytes:
    import numpy as np

    return np.asarray(actions, dtype=np.float32).round(decimals=6).tobytes()

class VLAProposalGenerator(Protocol):
    def propose(self, observation: Observation, num_samples: int, temperature: float = 1.0) -> list[CandidateAction]:
        ...

@dataclass
class RandomProposalGenerator:

    action_horizon: int
    action_dim: int
    scale: float = 0.05
    seed: int = 0

    def __post_init__(self) -> None:
        import numpy as np

        self.rng = np.random.default_rng(self.seed)

    def propose(self, observation: Observation, num_samples: int, temperature: float = 1.0) -> list[CandidateAction]:
        import numpy as np

        std = float(self.scale) * max(float(temperature), 1e-6)
        candidates = []
        for index in range(int(num_samples)):
            actions = self.rng.normal(0.0, std, size=(self.action_horizon, self.action_dim)).astype(np.float32)
            candidates.append(
                CandidateAction(
                    actions=actions,
                    prior=1.0 / max(int(num_samples), 1),
                    source="random",
                    candidate_id=stable_hash(["random", observation.step_index, index, actions.tolist()]),
                )
            )
        return candidates

@dataclass
class WebsocketVLAProposalGenerator:

    host: str = "127.0.0.1"
    port: int = 10093
    bridge_path: str | None = None
    request_kwargs: dict[str, Any] = field(default_factory=dict)
    batch_size: int = 8
    deduplicate_candidates: bool = True

    def __post_init__(self) -> None:
        if self.bridge_path:
            sys.path.insert(0, str(Path(self.bridge_path).resolve()))

        try:
            from vla_eval_bridge.deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
        except ImportError:
            from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

        self.client = WebsocketClientPolicy(host=self.host, port=self.port)
        self._request_count = 0

    def propose(self, observation: Observation, num_samples: int, temperature: float = 1.0) -> list[CandidateAction]:
        import numpy as np

        chunks: list[np.ndarray] = []
        sources: list[str] = []
        metadata: list[dict[str, Any]] = []
        request_kwargs = dict(self.request_kwargs)
        inference_seed = int(request_kwargs.pop("inference_seed", 0))
        if request_kwargs.pop("sampling_seed_from_observation", False):
            import hashlib

            digest = hashlib.sha256(observation.language.encode())
            digest.update(str(observation.step_index).encode())
            if observation.proprio is not None:
                digest.update(np.asarray(observation.proprio, dtype=np.float32).tobytes())
            for image in observation.image_list():
                digest.update(np.asarray(image).tobytes())
            if inference_seed:
                digest.update(f"inference_seed:{inference_seed}".encode())
            request_kwargs["sampling_seed"] = int.from_bytes(digest.digest()[:4], "little")
        server_sampling_mode = str(request_kwargs.get("sampling_mode", "")).lower()
        use_server_candidates = server_sampling_mode in {"sequential", "batched", "shared_prefix"}
        remaining = int(num_samples)
        while remaining > 0:
            batch = min(self.batch_size, remaining)
            example = {
                "image": observation.image_list(),
                "lang": observation.language,
            }
            if observation.proprio is not None:
                example["state"] = np.asarray(observation.proprio, dtype=np.float32)

            payload = {
                "examples": [example] if use_server_candidates else [example for _ in range(batch)],
                "do_sample": True,
                "temperature": float(temperature),
            }
            payload.update(request_kwargs)
            if use_server_candidates:
                payload["num_samples"] = int(batch)
                payload["sampling_mode"] = server_sampling_mode
                if payload.get("sampling_seed") is not None:
                    payload["sampling_seed"] = int(payload["sampling_seed"]) + len(chunks)

            self._request_count += 1
            request_index = self._request_count
            start_time = monotonic()
            response = self.client.predict_action(payload)
            elapsed_ms = (monotonic() - start_time) * 1000
            data = response.get("data", response) if isinstance(response, dict) else response
            if isinstance(response, dict) and response.get("ok") is False:
                raise RuntimeError(f"VLA websocket server returned error: {response}")
            if "actions" not in data:
                raise KeyError(f"Expected websocket VLA response to contain 'actions', got keys: {data.keys()}")

            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim == 2:
                actions = actions[None]
            if request_index <= 8 or request_index % 16 == 0:
                server_timing = data.get("timing") if isinstance(data, dict) else None
                total_ms = server_timing.get("total_ms") if isinstance(server_timing, dict) else None
                timing = "" if total_ms is None else f" server_total_ms={float(total_ms):.1f}"
                print(
                    "[vla-proposal] "
                    f"request={request_index} mode={server_sampling_mode or 'repeated_examples'} "
                    f"num_samples={batch} actions_shape={tuple(actions.shape)} "
                    f"client_ms={elapsed_ms:.1f}{timing}",
                    flush=True,
                )
            q_scores = data.get("q_scores")
            best_indices = data.get("best_indices")
            raw_best_indices = data.get("raw_best_indices")
            candidate_actions = data.get("candidate_actions")
            candidate_sources = data.get("candidate_sources")
            baseline_fallback_margin = data.get("baseline_fallback_margin")

            for local_index, chunk in enumerate(actions[:batch]):
                item_metadata = {"local_index": local_index}
                if q_scores is not None and local_index < len(q_scores):
                    item_metadata["q_scores"] = np.asarray(q_scores[local_index], dtype=np.float32).tolist()
                if best_indices is not None and local_index < len(best_indices):
                    item_metadata["q_best_index"] = int(best_indices[local_index])
                if raw_best_indices is not None and local_index < len(raw_best_indices):
                    item_metadata["q_raw_best_index"] = int(raw_best_indices[local_index])
                if q_scores is not None:
                    item_metadata["q_num_candidates"] = int(len(q_scores[local_index]))
                if candidate_actions is not None and local_index < len(candidate_actions):
                    item_metadata["q_candidate_actions"] = np.asarray(
                        candidate_actions[local_index],
                        dtype=np.float32,
                    ).tolist()
                if candidate_sources is not None and local_index < len(candidate_sources):
                    item_metadata["q_candidate_sources"] = list(candidate_sources[local_index])
                if baseline_fallback_margin is not None:
                    item_metadata["q_baseline_fallback_margin"] = float(baseline_fallback_margin)
                chunks.append(chunk)
                sources.append("websocket_vla")
                metadata.append(item_metadata)
            remaining -= batch

        chunks = chunks[: int(num_samples)]
        return self._candidates_from_action_frequencies(
            chunks=chunks,
            sources=sources,
            metadata=metadata,
            observation=observation,
        )

    def _candidates_from_action_frequencies(
        self,
        chunks: list[Any],
        sources: list[str],
        metadata: list[dict[str, Any]],
        observation: Observation,
    ) -> list[CandidateAction]:
        if not chunks:
            return []

        if not self.deduplicate_candidates:
            return [
                CandidateAction(
                    actions=chunk, prior=1.0 / len(chunks), source=sources[index],
                    candidate_id=stable_hash(["websocket_vla", observation.step_index, index, chunk.tolist()]),
                    metadata={**metadata[index], "num_action_samples": len(chunks)},
                )
                for index, chunk in enumerate(chunks)
            ]

        grouped: dict[bytes, dict[str, Any]] = {}
        for index, chunk in enumerate(chunks):
            key = _action_key(chunk)
            if key not in grouped:
                grouped[key] = {
                    "chunk": chunk,
                    "source": sources[index],
                    "metadata": dict(metadata[index]),
                    "indices": [],
                }
            grouped[key]["indices"].append(index)

        total = float(len(chunks))
        candidates: list[CandidateAction] = []
        for item in grouped.values():
            indices = item["indices"]
            chunk = item["chunk"]
            item_metadata = dict(item["metadata"])
            item_metadata.update(
                {
                    "prior_source": "action_frequency",
                    "action_frequency": len(indices),
                    "num_action_samples": int(len(chunks)),
                    "merged_indices": list(indices),
                }
            )
            candidates.append(
                CandidateAction(
                    actions=chunk,
                    prior=float(len(indices) / total),
                    source=item["source"],
                    candidate_id=stable_hash(
                        ["websocket_vla", observation.step_index, tuple(chunk.shape), chunk.tolist()]
                    ),
                    metadata=item_metadata,
                )
            )
        return candidates

@dataclass
class CandidateSamplerConfig:
    num_candidates: int = 16
    num_vla_samples: int = 8
    perturbations_per_sample: int = 1
    gaussian_mode: str = "per_candidate"
    gaussian_samples: int | None = None
    gaussian_std: float = 0.02
    gaussian_std_floor: float = 0.01
    gaussian_std_scale: float = 1.0
    temperature: float = 1.0
    deduplicate_candidates: bool = True
    prior_weight: float = 0.05
    seed: int = 0
    action_low: float | None = None
    action_high: float | None = None
    gripper_indices: tuple[int, ...] | None = None

class CandidateSampler:

    def __init__(self, proposal_generator: VLAProposalGenerator, config: CandidateSamplerConfig) -> None:
        import numpy as np

        self.proposal_generator = proposal_generator
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    def generate(self, observation: Observation, num_candidates: int | None = None) -> list[CandidateAction]:
        import numpy as np

        cfg = self.config
        target = int(num_candidates or cfg.num_candidates)
        base = self.proposal_generator.propose(observation, cfg.num_vla_samples, temperature=cfg.temperature)
        if not base:
            raise RuntimeError("Proposal generator returned no action chunks.")
        if cfg.deduplicate_candidates:
            base = self._merge_duplicate_candidates_by_prior(base)

        candidates = list(base)
        gaussian_mode = str(cfg.gaussian_mode).lower()
        if gaussian_mode == "per_candidate":
            for parent_index, candidate in enumerate(base):
                for perturb_index in range(cfg.perturbations_per_sample):
                    candidates.append(
                        self._perturb_candidate(
                            candidate,
                            observation=observation,
                            parent_index=parent_index,
                            perturb_index=perturb_index,
                            source_suffix="gaussian",
                        )
                    )
        elif gaussian_mode == "fitted_diag":
            gaussian_samples = cfg.gaussian_samples
            if gaussian_samples is None:
                gaussian_samples = max(0, target - len(base))
            candidates.extend(
                self._fit_and_sample_diag_gaussian(
                    base,
                    observation=observation,
                    num_samples=int(gaussian_samples),
                )
            )
        else:
            raise ValueError(f"Unknown gaussian_mode={cfg.gaussian_mode!r}.")

        if cfg.deduplicate_candidates:
            candidates = self._merge_duplicate_candidates_by_prior(candidates)
        return self._diverse_select(candidates, target)

    def _perturb_candidate(
        self,
        candidate: CandidateAction,
        observation: Observation,
        parent_index: int,
        perturb_index: int,
        source_suffix: str,
    ) -> CandidateAction:
        import numpy as np

        parent_actions = np.asarray(candidate.actions, dtype=np.float32)
        noise = self.rng.normal(0.0, self.config.gaussian_std, size=parent_actions.shape).astype(np.float32)
        actions = parent_actions + noise
        if self.config.action_low is not None or self.config.action_high is not None:
            low = -np.inf if self.config.action_low is None else self.config.action_low
            high = np.inf if self.config.action_high is None else self.config.action_high
            actions = np.clip(actions, low, high)
        actions = actions.astype(np.float32)
        return CandidateAction(
            actions=actions,
            prior=max(float(candidate.prior), 1e-8) * 0.5,
            source=f"{candidate.source}+{source_suffix}",
            candidate_id=stable_hash(
                ["perturb", observation.step_index, parent_index, perturb_index, source_suffix, actions.tolist()]
            ),
            metadata={"parent_id": candidate.candidate_id, "perturbation_source": source_suffix},
        )

    def _fit_and_sample_diag_gaussian(
        self,
        base: list[CandidateAction],
        observation: Observation,
        num_samples: int,
    ) -> list[CandidateAction]:
        import numpy as np

        if num_samples <= 0:
            return []

        base_actions = np.stack([np.asarray(candidate.actions, dtype=np.float32) for candidate in base], axis=0)
        mean = base_actions.mean(axis=0)
        std = base_actions.std(axis=0)
        std = np.maximum(std * float(self.config.gaussian_std_scale), float(self.config.gaussian_std_floor))

        gripper_indices = self._resolve_gripper_indices(base_actions.shape[-1])
        if gripper_indices:
            std[..., list(gripper_indices)] = 0.0

        noise = self.rng.normal(0.0, 1.0, size=(int(num_samples),) + mean.shape).astype(np.float32)
        sampled = mean[None] + noise * std[None]

        if gripper_indices:
            parent_indices = self.rng.integers(0, len(base), size=int(num_samples))
            sampled[..., list(gripper_indices)] = base_actions[parent_indices][..., list(gripper_indices)]
        else:
            parent_indices = np.full((int(num_samples),), -1, dtype=np.int64)

        if self.config.action_low is not None or self.config.action_high is not None:
            low = -np.inf if self.config.action_low is None else self.config.action_low
            high = np.inf if self.config.action_high is None else self.config.action_high
            sampled = np.clip(sampled, low, high)

        base_ids = [candidate.candidate_id for candidate in base]
        gaussian_prior = 0.5 / max(int(num_samples), 1)
        candidates: list[CandidateAction] = []
        for sample_index, actions in enumerate(sampled.astype(np.float32)):
            parent_index = int(parent_indices[sample_index])
            parent_id = None if parent_index < 0 else base[parent_index].candidate_id
            candidates.append(
                CandidateAction(
                    actions=actions,
                    prior=gaussian_prior,
                    source="fitted_gaussian",
                    candidate_id=stable_hash(
                        ["fitted_gaussian", observation.step_index, sample_index, actions.tolist()]
                    ),
                    metadata={
                        "gaussian_mode": "fitted_diag",
                        "base_candidate_ids": list(base_ids),
                        "copied_gripper_parent_id": parent_id,
                        "gripper_indices": list(gripper_indices),
                    },
                )
            )
        return candidates

    def _resolve_gripper_indices(self, action_dim: int) -> tuple[int, ...]:
        if self.config.gripper_indices is not None:
            return tuple(index for index in self.config.gripper_indices if 0 <= int(index) < int(action_dim))
        if int(action_dim) == 14:
            return (6, 13)
        if int(action_dim) == 7:
            return (6,)
        return ()

    @staticmethod
    def _merge_duplicate_candidates_by_prior(candidates: list[CandidateAction]) -> list[CandidateAction]:
        grouped: dict[bytes, CandidateAction] = {}
        merged_ids: dict[bytes, list[str | None]] = {}
        for candidate in candidates:
            key = _action_key(candidate.actions)
            if key not in grouped:
                grouped[key] = candidate
                grouped[key].metadata = dict(candidate.metadata)
                grouped[key].metadata.setdefault("merged_count", 1)
                merged_ids[key] = [candidate.candidate_id]
                continue
            grouped[key].prior += float(candidate.prior)
            grouped[key].metadata["merged_count"] = int(grouped[key].metadata.get("merged_count", 1)) + 1
            merged_ids[key].append(candidate.candidate_id)

        for key, candidate in grouped.items():
            if len(merged_ids[key]) > 1:
                candidate.metadata["merged_candidate_ids"] = list(merged_ids[key])
        return list(grouped.values())

    def _diverse_select(self, candidates: list[CandidateAction], target: int) -> list[CandidateAction]:
        import numpy as np

        if len(candidates) <= target:
            return self._renormalize_priors(candidates)

        flat = np.stack([np.asarray(candidate.actions, dtype=np.float32).reshape(-1) for candidate in candidates])
        scale = flat.std(axis=0, keepdims=True)
        flat = flat / np.maximum(scale, 1e-6)
        priors = np.asarray([max(float(candidate.prior), 1e-8) for candidate in candidates], dtype=np.float32)

        selected: list[int] = [int(np.argmax(priors))]
        remaining = set(range(len(candidates)))
        remaining.remove(selected[0])

        while len(selected) < target and remaining:
            selected_vecs = flat[selected]
            best_index = None
            best_score = -math.inf
            for index in remaining:
                min_dist = float(np.linalg.norm(flat[index][None, :] - selected_vecs, axis=1).min())
                score = min_dist + self.config.prior_weight * float(math.log(priors[index]))
                if score > best_score:
                    best_score = score
                    best_index = index
            selected.append(int(best_index))
            remaining.remove(int(best_index))

        return self._renormalize_priors([candidates[index] for index in selected])

    @staticmethod
    def _renormalize_priors(candidates: list[CandidateAction]) -> list[CandidateAction]:
        total = sum(max(float(candidate.prior), 0.0) for candidate in candidates)
        if total <= 0.0:
            total = float(len(candidates))
            for candidate in candidates:
                candidate.prior = 1.0 / total
        else:
            for candidate in candidates:
                candidate.prior = max(float(candidate.prior), 0.0) / total
        return candidates

def make_proposal_generator(config: dict[str, Any]) -> VLAProposalGenerator:
    kind = str(config.get("type", "websocket")).lower()
    if kind == "random":
        return RandomProposalGenerator(
            action_horizon=int(config["action_horizon"]),
            action_dim=int(config["action_dim"]),
            scale=float(config.get("scale", 0.05)),
            seed=int(config.get("seed", 0)),
        )
    if kind == "websocket":
        return WebsocketVLAProposalGenerator(
            host=str(config.get("host", "127.0.0.1")),
            port=int(config.get("port", 10093)),
            bridge_path=config.get("bridge_path"),
            request_kwargs=dict(config.get("request_kwargs", {})),
            batch_size=int(config.get("batch_size", 8)),
            deduplicate_candidates=bool(config.get("deduplicate_candidates", True)),
        )
    raise ValueError(f"Unknown proposal generator type: {kind}")

def make_candidate_sampler(config: dict[str, Any], proposal_generator: VLAProposalGenerator) -> CandidateSampler:
    gripper_indices = config.get("gripper_indices")
    if gripper_indices is not None:
        gripper_indices = tuple(int(index) for index in gripper_indices)
    sampler_cfg = CandidateSamplerConfig(
        num_candidates=int(config.get("num_candidates", 16)),
        num_vla_samples=int(config.get("num_vla_samples", 8)),
        perturbations_per_sample=int(config.get("perturbations_per_sample", 1)),
        gaussian_mode=str(config.get("gaussian_mode", "per_candidate")),
        gaussian_samples=None if config.get("gaussian_samples") is None else int(config.get("gaussian_samples")),
        gaussian_std=float(config.get("gaussian_std", 0.02)),
        gaussian_std_floor=float(config.get("gaussian_std_floor", config.get("gaussian_std", 0.02))),
        gaussian_std_scale=float(config.get("gaussian_std_scale", 1.0)),
        temperature=float(config.get("temperature", 1.0)),
        deduplicate_candidates=bool(config.get("deduplicate_candidates", True)),
        prior_weight=float(config.get("prior_weight", 0.05)),
        seed=int(config.get("seed", 0)),
        action_low=config.get("action_low"),
        action_high=config.get("action_high"),
        gripper_indices=gripper_indices,
    )
    return CandidateSampler(proposal_generator, sampler_cfg)
