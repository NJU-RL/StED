from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from sted_robotwin.data_types import CandidateAction, Observation

@dataclass
class TensorBatch:
    actions: Any
    image: Any | None
    raw_images: list[Any]
    languages: list[str]
    mask: Any | None = None

class QBatchScorer:

    def __init__(
        self,
        q_network: Any,
        device: str = "cuda",
        processor: Any | None = None,
        image_names: list[str] | None = None,
    ) -> None:
        import torch

        self.q_network = q_network.to(device)
        self.q_network.eval()
        self.device = torch.device(device)
        self.processor = processor
        self.image_names = image_names
        if self.processor is None and getattr(self.q_network.config, "use_qwen", False):
            try:
                from transformers import AutoProcessor
            except ImportError as exc:
                raise ImportError("QBatchScorer with use_qwen=true requires transformers.") from exc
            self.processor = AutoProcessor.from_pretrained(
                self.q_network.config.vlm_model_name,
                trust_remote_code=True,
            )
        if self.processor is not None and getattr(self.q_network.config, "use_qwen", False):
            prepare_processor_for_soft_tokens(self.processor, self.q_network)

    def score_candidates(self, observation: Observation, candidates: list[CandidateAction]) -> Any:
        import numpy as np
        import torch

        actions = np.stack([np.asarray(candidate.actions, dtype=np.float32) for candidate in candidates], axis=0)
        batch = make_single_observation_batch(observation, actions, self.q_network.config, image_names=self.image_names)
        batch = tensor_batch_to_device(batch, self.device)
        with torch.no_grad():
            scores = forward_q(self.q_network, batch, processor=self.processor)[0]
        return scores.detach().cpu().numpy()

    def score_batch(self, batch: TensorBatch) -> Any:
        import torch

        batch = tensor_batch_to_device(batch, self.device)
        with torch.no_grad():
            return forward_q(self.q_network, batch, processor=self.processor)

def make_single_observation_batch(
    observation: Observation,
    actions: Any,
    model_config: Any,
    image_names: list[str] | None = None,
) -> TensorBatch:
    import numpy as np
    import torch

    actions = _pad_or_trim_np(np.asarray(actions, dtype=np.float32), int(model_config.action_dim))
    if actions.ndim == 3:
        actions = actions[None]
    raw_images = raw_images_from_observation(observation, image_names=image_names)
    raw_image = raw_images[0]
    image = torch.from_numpy(raw_image.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return TensorBatch(
        actions=torch.from_numpy(actions),
        image=image,
        raw_images=[raw_image if image_names is None else raw_images],
        languages=[observation.language],
    )

def tensor_batch_to_device(batch: TensorBatch, device: Any) -> TensorBatch:
    import torch

    return TensorBatch(
        actions=batch.actions.to(device) if isinstance(batch.actions, torch.Tensor) else batch.actions,
        image=batch.image.to(device) if isinstance(batch.image, torch.Tensor) else batch.image,
        raw_images=batch.raw_images,
        languages=batch.languages,
        mask=batch.mask.to(device) if isinstance(batch.mask, torch.Tensor) else batch.mask,
    )

def forward_q(q_network: Any, batch: TensorBatch, processor: Any | None = None) -> Any:
    if processor is None:
        return q_network(
            actions=batch.actions,
            image=batch.image,
            languages=batch.languages,
            candidate_mask=batch.mask,
        )
    num_candidates = int(batch.actions.shape[1]) if getattr(batch.actions, "dim", lambda: 0)() == 4 else 1
    vlm_inputs = build_vlm_inputs(
        processor,
        batch.languages,
        batch.raw_images,
        batch.actions.device,
        sa_tokens=q_network.sa_token_strings() if uses_qwen_soft_tokens(q_network) else None,
        sa_token_ids=getattr(q_network, "sa_token_ids", None),
        num_candidates=vlm_num_candidates(q_network, num_candidates),
        candidate_mask=batch.mask if packs_q_candidates(q_network) else None,
    )
    return q_network(
        actions=batch.actions,
        vlm_inputs=vlm_inputs,
        candidate_mask=batch.mask,
    )

def build_vlm_inputs(
    processor: Any,
    languages: list[str],
    raw_images: list[Any],
    device: Any,
    sa_tokens: list[str] | None = None,
    sa_token_ids: list[int] | None = None,
    num_candidates: int = 1,
    candidate_mask: Any | None = None,
) -> dict[str, Any]:
    sa_suffix = "" if not sa_tokens else "\n" + " ".join(sa_tokens)
    flat_languages: list[str] = []
    processor_images: list[Any] = []
    prompt_image_counts: list[int] = []
    mask_rows = None
    if candidate_mask is not None:
        if hasattr(candidate_mask, "detach"):
            candidate_mask = candidate_mask.detach().cpu()
        mask_rows = candidate_mask.tolist()
        if len(mask_rows) != len(languages) or any(len(row) != num_candidates for row in mask_rows):
            raise ValueError("candidate_mask must match the language batch and num_candidates.")
    for row, (language, image) in enumerate(zip(languages, raw_images)):
        sample_images = _as_image_list(image)
        for candidate in range(int(num_candidates)):
            if mask_rows is not None and not mask_rows[row][candidate]:
                continue
            flat_languages.append(language)
            processor_images.extend(sample_images)
            prompt_image_counts.append(len(sample_images))
    prompts = [
        _build_prompt(processor, text, sa_suffix, num_images=image_count)
        for text, image_count in zip(flat_languages, prompt_image_counts)
    ]
    inputs = processor(text=prompts, images=processor_images, return_tensors="pt", padding=True)
    moved = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    moved["_prompt_image_counts"] = prompt_image_counts
    if sa_token_ids is not None:
        moved["sa_token_ids"] = [int(token_id) for token_id in sa_token_ids]
    if mask_rows is not None:
        moved["_packed_candidates"] = True
    return moved

def packs_q_candidates(q_network: Any) -> bool:
    q_network = getattr(q_network, "module", q_network)
    config = getattr(q_network, "config", None)
    return bool(
        getattr(config, "pack_valid_candidates", False)
        and getattr(config, "qwen_candidate_mode", "soft_token_full") != "shared_obs"
    )

def prepare_processor_for_soft_tokens(processor: Any, q_network: Any) -> list[int]:
    if not uses_qwen_soft_tokens(q_network):
        return []
    tokenizer = getattr(processor, "tokenizer", processor)
    sa_tokens = q_network.sa_token_strings()
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    missing = [token for token in sa_tokens if token not in vocab]
    if missing:
        tokenizer.add_special_tokens({"additional_special_tokens": missing})
        if hasattr(q_network, "resize_token_embeddings"):
            q_network.resize_token_embeddings(len(tokenizer))
    token_ids = [int(tokenizer.convert_tokens_to_ids(token)) for token in sa_tokens]
    if any(token_id < 0 for token_id in token_ids):
        raise ValueError(f"Failed to register action soft tokens: {list(zip(sa_tokens, token_ids))}")
    q_network.set_sa_token_ids(token_ids)
    return token_ids

def uses_qwen_soft_tokens(q_network: Any) -> bool:
    q_network = getattr(q_network, "module", q_network)
    config = getattr(q_network, "config", None)
    return bool(
        getattr(config, "use_qwen", False)
        and getattr(config, "qwen_candidate_mode", "soft_token_full") == "soft_token_full"
    )

def vlm_num_candidates(q_network: Any, num_candidates: int) -> int:
    q_network = getattr(q_network, "module", q_network)
    return int(num_candidates) if uses_qwen_soft_tokens(q_network) else 1

def _build_prompt(processor: Any, instruction: str, sa_suffix: str, num_images: int = 1) -> str:
    text = f"Instruction: {instruction}"
    if sa_suffix:
        text = f"{text}\nAction tokens:{sa_suffix}"
    image_count = max(int(num_images), 1)
    if hasattr(processor, "apply_chat_template"):
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"} for _ in range(image_count)] + [{"type": "text", "text": text}],
            }
        ]
        try:
            return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except Exception:
            pass
    image_tokens = "<|vision_start|><|image_pad|><|vision_end|>" * image_count
    return f"{image_tokens}\n{text}"

def first_raw_image(observation: Observation) -> Any:
    return raw_images_from_observation(observation)[0]

def raw_images_from_observation(observation: Observation, image_names: list[str] | None = None) -> list[Any]:
    import numpy as np

    if not observation.images:
        if image_names is not None:
            raise KeyError(f"Missing image(s) {list(image_names)} in observation. Available images: []")
        return [np.zeros((64, 64, 3), dtype=np.uint8)]
    if image_names is None:
        keys = [sorted(observation.images.keys())[0]]
    else:
        missing = [name for name in image_names if name not in observation.images]
        if missing:
            available = sorted(observation.images.keys())
            raise KeyError(f"Missing image(s) {missing} in observation. Available images: {available}")
        keys = list(image_names)
    return [_normalize_raw_image(observation.images[key]) for key in keys]

def _normalize_raw_image(image: Any) -> Any:
    import numpy as np

    image = np.asarray(image)
    if image.ndim == 2:
        image = image[..., None]
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    return image[..., :3].astype(np.uint8)

def _as_image_list(image_or_images: Any) -> list[Any]:
    if isinstance(image_or_images, (list, tuple)):
        return list(image_or_images)
    return [image_or_images]

def clone_target_network(q_network: Any) -> Any:
    target = copy.deepcopy(q_network)
    target.load_state_dict(q_network.state_dict())
    for param in target.parameters():
        param.requires_grad_(False)
    target.eval()
    return target

def hard_update(target: Any, source: Any) -> None:
    target.load_state_dict(source.state_dict())
    target.eval()

def soft_update(target: Any, source: Any, tau: float) -> None:
    with _torch_no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.mul_(1.0 - float(tau)).add_(source_param.data, alpha=float(tau))
    target.eval()

def _torch_no_grad():
    import torch

    return torch.no_grad()

def _pad_or_trim_np(array: Any, dim: int) -> Any:
    import numpy as np

    current = array.shape[-1]
    if current == dim:
        return array
    if current > dim:
        return array[..., :dim]
    padded = np.zeros(array.shape[:-1] + (dim,), dtype=np.float32)
    padded[..., :current] = array
    return padded

class RemoteQScorer:

    def __init__(
        self,
        server_url: str,
        image_names: list[str] | None = None,
        timeout: float = 300.0,
        retries: int = 3,
    ) -> None:
        import requests

        self.server_url = str(server_url).rstrip("/")
        self.score_url = self.server_url + "/score"
        self.image_names = list(image_names) if image_names else None
        self.timeout = float(timeout)
        self.retries = int(retries)
        self._session = requests.Session()

    def score_candidates(self, observation: Observation, candidates: list[CandidateAction]) -> Any:
        import base64

        import numpy as np

        images: dict[str, Any] = {}
        for name, image in observation.images.items():
            array = np.asarray(image)
            images[str(name)] = {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "data": base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii"),
            }
        actions = np.stack(
            [np.asarray(candidate.actions, dtype=np.float32) for candidate in candidates], axis=0
        )
        payload = {
            "language": observation.language or "",
            "images": images,
            "image_names": self.image_names or list(images.keys()),
            "actions": {
                "shape": list(actions.shape),
                "data": base64.b64encode(np.ascontiguousarray(actions).tobytes()).decode("ascii"),
            },
        }

        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                response = self._session.post(self.score_url, json=payload, timeout=self.timeout)
                response.raise_for_status()
                scores = np.asarray(response.json()["scores"], dtype=np.float32).reshape(-1)
                if scores.shape[0] != len(candidates):
                    raise ValueError(
                        f"Remote Q server returned {scores.shape[0]} scores for {len(candidates)} candidates."
                    )
                return scores
            except Exception as exc:
                last_error = exc
                if attempt >= self.retries - 1:
                    raise
        raise RuntimeError(f"Remote Q scoring failed after {self.retries} attempts: {last_error}")
