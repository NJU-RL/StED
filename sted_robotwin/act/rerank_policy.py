from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sted_robotwin.data_types import CandidateAction, Observation
from sted_robotwin.policies.websocket_policy import CandidateSampler
from sted_robotwin.value.q_utils import QBatchScorer
from sted_robotwin.value.q_utils import (
    build_vlm_inputs,
    prepare_processor_for_soft_tokens,
    raw_images_from_observation,
    uses_qwen_soft_tokens,
    vlm_num_candidates,
)

@dataclass
class QSelectionResult:
    action_chunk: Any
    scores: Any
    best_index: int
    raw_best_index: int
    baseline_margin: float | None
    candidates: list[Any]

class QSelector:

    def __init__(
        self,
        candidate_sampler: CandidateSampler,
        q_network: Any,
        device: str = "cuda",
        processor: Any | None = None,
        image_names: list[str] | None = None,
        baseline_fallback_margin: float | None = None,
    ) -> None:
        import torch

        self.candidate_sampler = candidate_sampler
        self.q_network = q_network.to(device)
        self.q_network.eval()
        self.device = torch.device(device)
        self.processor = processor
        self.image_names = image_names
        self.baseline_fallback_margin = baseline_fallback_margin
        if getattr(self.q_network.config, "use_qwen", False):
            if self.processor is None:
                try:
                    from transformers import AutoProcessor
                except ImportError as exc:
                    raise ImportError("QSelector with use_qwen=true requires transformers.") from exc
                self.processor = AutoProcessor.from_pretrained(
                    self.q_network.config.vlm_model_name,
                    trust_remote_code=True,
                )
            prepare_processor_for_soft_tokens(self.processor, self.q_network)

    def select(self, observation: Observation, num_candidates: int | None = None) -> QSelectionResult:
        import numpy as np
        import torch

        candidates = self.candidate_sampler.generate(observation, num_candidates=num_candidates)
        actions = np.stack([np.asarray(candidate.actions, dtype=np.float32) for candidate in candidates], axis=0)
        actions = _pad_or_trim_actions(actions, int(self.q_network.config.action_dim))
        image = _first_image_tensor(observation)
        with torch.no_grad():
            if self.processor is None:
                scores = self.q_network(
                    actions=torch.from_numpy(actions[None]).to(self.device),
                    image=image.to(self.device) if image is not None else None,
                    languages=[observation.language],
                )[0]
            else:
                raw_images = raw_images_from_observation(observation, image_names=self.image_names)
                vlm_inputs = build_vlm_inputs(
                    self.processor,
                    [observation.language],
                    [raw_images[0] if self.image_names is None else raw_images],
                    self.device,
                    sa_tokens=self.q_network.sa_token_strings() if uses_qwen_soft_tokens(self.q_network) else None,
                    sa_token_ids=self.q_network.sa_token_ids,
                    num_candidates=vlm_num_candidates(self.q_network, int(actions.shape[0])),
                )
                scores = self.q_network(
                    actions=torch.from_numpy(actions[None]).to(self.device),
                    vlm_inputs=vlm_inputs,
                )[0]
        scores_np = scores.detach().cpu().numpy()
        raw_best_index = int(scores_np.argmax())
        best_index = raw_best_index
        if self.baseline_fallback_margin is not None and scores_np.shape[0] > 0:
            margin = float(scores_np[raw_best_index] - scores_np[0])
            if margin < float(self.baseline_fallback_margin):
                best_index = 0
        return QSelectionResult(
            action_chunk=candidates[best_index].actions,
            scores=scores_np,
            best_index=best_index,
            raw_best_index=raw_best_index,
            baseline_margin=self.baseline_fallback_margin,
            candidates=candidates,
        )

class RemoteQSelector:

    def __init__(
        self,
        candidate_sampler: CandidateSampler,
        server_url: str,
        image_names: list[str] | None = None,
        baseline_fallback_margin: float | None = None,
    ) -> None:
        from sted_robotwin.value.q_utils import RemoteQScorer

        self.candidate_sampler = candidate_sampler
        self.scorer = RemoteQScorer(server_url, image_names=image_names)
        self.baseline_fallback_margin = baseline_fallback_margin

    def select(self, observation: Observation, num_candidates: int | None = None) -> QSelectionResult:
        import numpy as np

        candidates = self.candidate_sampler.generate(observation, num_candidates=num_candidates)
        scores_np = np.asarray(
            self.scorer.score_candidates(observation, candidates), dtype=np.float32
        ).reshape(-1)
        raw_best_index = int(scores_np.argmax())
        best_index = raw_best_index
        if self.baseline_fallback_margin is not None and scores_np.shape[0] > 0:
            margin = float(scores_np[raw_best_index] - scores_np[0])
            if margin < float(self.baseline_fallback_margin):
                best_index = 0
        return QSelectionResult(
            action_chunk=candidates[best_index].actions,
            scores=scores_np,
            best_index=best_index,
            raw_best_index=raw_best_index,
            baseline_margin=self.baseline_fallback_margin,
            candidates=candidates,
        )

class DirectPolicySelector:

    def __init__(self, proposal_generator: Any, num_samples: int = 1) -> None:
        self.proposal_generator = proposal_generator
        self.num_samples = int(num_samples)

    def select(self, observation: Observation, num_candidates: int | None = None) -> QSelectionResult:
        import numpy as np

        candidates = self.proposal_generator.propose(observation, self.num_samples)
        if not candidates:
            raise RuntimeError("Proposal generator returned no action chunks.")
        return QSelectionResult(
            action_chunk=candidates[0].actions,
            scores=np.zeros(1, dtype=np.float32),
            best_index=0,
            raw_best_index=0,
            baseline_margin=None,
            candidates=candidates,
        )

class QSelectionPolicy:

    def __init__(self, selector: QSelector, image_names: list[str] | None = None) -> None:
        self.selector = selector
        self.image_names = image_names

    def predict_action(self, examples: list[dict[str, Any]], num_candidates: int | None = None, **_: Any) -> dict[str, Any]:
        import numpy as np

        action_chunks = []
        scores = []
        best_indices = []
        raw_best_indices = []
        candidate_actions = []
        candidate_sources = []
        for example in examples:
            observation = _example_to_observation(example, image_names=self.image_names)
            result = self.selector.select(observation, num_candidates=num_candidates)
            action_chunks.append(np.asarray(result.action_chunk, dtype=np.float32))
            scores.append(np.asarray(result.scores, dtype=np.float32))
            best_indices.append(result.best_index)
            raw_best_indices.append(result.raw_best_index)
            candidate_actions.append(
                np.stack([np.asarray(candidate.actions, dtype=np.float32) for candidate in result.candidates], axis=0)
            )
            candidate_sources.append([candidate.source for candidate in result.candidates])
        return {
            "actions": np.stack(action_chunks, axis=0),
            "q_scores": scores,
            "best_indices": np.asarray(best_indices, dtype=np.int64),
            "raw_best_indices": np.asarray(raw_best_indices, dtype=np.int64),
            "candidate_actions": candidate_actions,
            "candidate_sources": candidate_sources,
            "baseline_fallback_margin": self.selector.baseline_fallback_margin,
        }

class QScoringPolicy:

    def __init__(self, scorer: QBatchScorer, image_names: list[str] | None = None) -> None:
        self.scorer = scorer
        self.image_names = image_names

    def predict_action(
        self,
        examples: list[dict[str, Any]],
        candidate_actions: Any,
        **_: Any,
    ) -> dict[str, Any]:
        import numpy as np

        if len(examples) != len(candidate_actions):
            raise ValueError(
                f"examples and candidate_actions batch mismatch: {len(examples)} != {len(candidate_actions)}"
            )
        scores = []
        for example, actions in zip(examples, candidate_actions):
            observation = _example_to_observation(example, image_names=self.image_names)
            action_array = np.asarray(actions, dtype=np.float32)
            candidates = [
                CandidateAction(actions=action_array[index], prior=1.0, source="remote_candidate")
                for index in range(int(action_array.shape[0]))
            ]
            scores.append(np.asarray(self.scorer.score_candidates(observation, candidates), dtype=np.float32))
        return {"q_scores": scores}

def _first_image_tensor(observation: Observation):
    import numpy as np
    import torch

    if not observation.images:
        return None
    image = np.asarray(observation.images[sorted(observation.images.keys())[0]])
    if image.ndim == 2:
        image = image[..., None]
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    image = image[..., :3].astype(np.float32) / 255.0
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)

def _example_to_observation(example: dict[str, Any], image_names: list[str] | None = None) -> Observation:
    import numpy as np

    raw_images = example.get("image", [])
    metadata = {"source": "websocket_example"}
    if isinstance(raw_images, dict):
        images = raw_images
        if image_names is not None:
            metadata["image_order"] = [name for name in image_names if name in images]
    else:
        names = image_names or [f"image_{index}" for index in range(len(raw_images))]
        images = {name: image for name, image in zip(names, raw_images)}
        metadata["image_order"] = [name for name in names if name in images]
    proprio = example.get("state", None)
    if proprio is not None:
        proprio = np.asarray(proprio, dtype=np.float32)
    return Observation(
        images=images,
        language=str(example.get("lang", example.get("language", ""))),
        proprio=proprio,
        metadata=metadata,
    )

def _first_raw_image(observation: Observation):
    import numpy as np

    if not observation.images:
        return np.zeros((64, 64, 3), dtype=np.uint8)
    image = np.asarray(observation.images[sorted(observation.images.keys())[0]])
    if image.ndim == 2:
        image = image[..., None]
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    return image[..., :3].astype(np.uint8)

def _pad_or_trim_actions(actions, dim: int):
    import numpy as np

    current = actions.shape[-1]
    if current == dim:
        return actions
    if current > dim:
        return actions[..., :dim]
    padded = np.zeros(actions.shape[:-1] + (dim,), dtype=np.float32)
    padded[..., :current] = actions
    return padded
