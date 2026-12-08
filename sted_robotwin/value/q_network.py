from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

@dataclass
class QNetworkConfig:
    action_dim: int
    action_horizon: int
    proprio_dim: int = 0
    hidden_size: int = 256
    vl_token_dim: int = 256
    fast_model_id: str = "physical-intelligence/fast"
    fast_vocab_size: int | None = None
    action_q01: Any | None = None
    action_q99: Any | None = None
    action_norm_stats_path: str | None = None
    action_norm_key: str | None = None
    action_norm_clip: bool = True
    action_norm_eps: float = 1e-6
    warn_if_actions_outside_unit_range: bool = True
    num_action_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    use_qwen: bool = False
    vlm_model_name: str = "Qwen/Qwen3-VL-2B-Instruct"
    qwen_torch_dtype: str = "bfloat16"
    freeze_vlm: bool = True
    lora_r: int = 0
    lora_alpha: int | None = None
    lora_dropout: float = 0.0
    target_modules: Any = "all-linear"
    gradient_checkpointing: bool = False
    qwen_candidate_mode: str = "soft_token_full"
    qwen_forward_chunk_size: int | None = None
    pack_valid_candidates: bool = False
    num_soft_tokens: int = 256
    num_proprio_tokens: int = 0
    sa_token_prefix: str = "<|sa_"
    sa_token_suffix: str = "|>"

def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError("Q-network requires PyTorch. Install torch in the training environment.") from exc
    return torch, nn

def _infer_fast_vocab_size(processor: Any, default: int = 65536) -> int:
    candidates = [processor, getattr(processor, "tokenizer", None), getattr(processor, "bpe", None)]
    for obj in candidates:
        if obj is None:
            continue
        for name in ("vocab_size", "n_vocab", "num_tokens"):
            value = getattr(obj, name, None)
            if isinstance(value, int) and value > 0:
                return value
        try:
            value = len(obj)
            if isinstance(value, int) and value > 0:
                return value
        except TypeError:
            pass
    return int(default)

def normalize_action_quantile(actions, q01, q99, clip: bool = True, eps: float = 1e-6):
    x = 2.0 * (actions - q01) / (q99 - q01 + float(eps)) - 1.0
    if clip:
        x = x.clamp(-1.0, 1.0)
    return x

def resolve_action_quantile_stats(config: QNetworkConfig) -> tuple[Any, Any]:
    q01 = config.action_q01
    q99 = config.action_q99
    if (q01 is None or q99 is None) and config.action_norm_stats_path is not None:
        q01, q99 = _load_action_quantile_stats(config.action_norm_stats_path, config.action_norm_key)
    if q01 is None and q99 is None:
        q01 = [-1.0] * int(config.action_dim)
        q99 = [1.0] * int(config.action_dim)
    elif q01 is None or q99 is None:
        raise ValueError("Both action_q01 and action_q99 must be provided for FAST action normalization.")
    return (
        _as_action_stat_array(q01, int(config.action_dim), "action_q01"),
        _as_action_stat_array(q99, int(config.action_dim), "action_q99"),
    )

def _as_action_stat_array(value: Any, action_dim: int, name: str):
    if hasattr(value, "detach"):
        value = value.detach().cpu().reshape(-1).tolist()
    elif hasattr(value, "reshape") and hasattr(value, "tolist"):
        value = value.reshape(-1).tolist()
    elif isinstance(value, (int, float)):
        value = [value]

    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a sequence with shape [{action_dim}], got {type(value)}.")
    array = [float(item) for item in value]
    if len(array) != int(action_dim):
        raise ValueError(f"{name} must have shape [{action_dim}], got [{len(array)}].")
    if not all(math.isfinite(item) for item in array):
        raise ValueError(f"{name} contains non-finite values.")
    return array

def _load_action_quantile_stats(path: str, action_norm_key: str | None) -> tuple[Any, Any]:
    import numpy as np

    stats_path = Path(path).expanduser()
    if not stats_path.exists():
        raise FileNotFoundError(f"Action normalization stats not found: {stats_path}")

    if stats_path.suffix.lower() == ".npz":
        data = np.load(stats_path)
        for q01_key, q99_key in (("action_q01", "action_q99"), ("q01", "q99")):
            if q01_key in data.files and q99_key in data.files:
                return data[q01_key], data[q99_key]
        raise KeyError(f"Could not find q01/q99 arrays in {stats_path}; available keys: {data.files}")

    loaded = json.loads(stats_path.read_text(encoding="utf-8"))
    action_stats = _select_action_stats(loaded, action_norm_key)
    if "q01" not in action_stats or "q99" not in action_stats:
        raise KeyError(f"Action normalization stats in {stats_path} must contain q01 and q99.")
    return action_stats["q01"], action_stats["q99"]

def _select_action_stats(stats: Any, action_norm_key: str | None) -> Mapping[str, Any]:
    if not isinstance(stats, Mapping):
        raise TypeError(f"Expected action normalization stats to be a mapping, got {type(stats)}")

    if "q01" in stats and "q99" in stats:
        return stats
    if "action" in stats and isinstance(stats["action"], Mapping):
        action = stats["action"]
        if "q01" in action and "q99" in action:
            return action

    if action_norm_key is not None:
        if action_norm_key not in stats:
            raise KeyError(f"action_norm_key={action_norm_key!r} not found in action stats.")
        selected = stats[action_norm_key]
    elif len(stats) == 1:
        selected = next(iter(stats.values()))
    else:
        raise KeyError(
            "Could not infer action stats key. Set QNetworkConfig.action_norm_key for nested norm_stats files."
        )

    if isinstance(selected, Mapping) and "action" in selected and isinstance(selected["action"], Mapping):
        selected = selected["action"]
    if not isinstance(selected, Mapping):
        raise TypeError(f"Selected action stats must be a mapping, got {type(selected)}")
    return selected

class FASTActionTokenEncoder:

    def __new__(
        cls,
        fast_model_id: str,
        num_tokens: int,
        backbone_dim: int,
        action_dim: int,
        action_q01: Any,
        action_q99: Any,
        fast_vocab_size: int | None = None,
        action_norm_clip: bool = True,
        action_norm_eps: float = 1e-6,
        warn_if_actions_outside_unit_range: bool = True,
    ):
        torch, nn = _require_torch()

        class _FASTActionTokenEncoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fast_processor = _load_fast_processor(fast_model_id)
                _freeze_fast_processor(self.fast_processor)
                self.num_tokens = int(num_tokens)
                self.action_dim = int(action_dim)
                self.action_norm_clip = bool(action_norm_clip)
                self.action_norm_eps = float(action_norm_eps)
                self.warn_if_actions_outside_unit_range = bool(warn_if_actions_outside_unit_range)
                self.fast_vocab_size = int(fast_vocab_size or _infer_fast_vocab_size(self.fast_processor))
                self.register_buffer(
                    "action_q01",
                    torch.as_tensor(
                        _as_action_stat_array(action_q01, self.action_dim, "action_q01"),
                        dtype=torch.float32,
                    ),
                    persistent=True,
                )
                self.register_buffer(
                    "action_q99",
                    torch.as_tensor(
                        _as_action_stat_array(action_q99, self.action_dim, "action_q99"),
                        dtype=torch.float32,
                    ),
                    persistent=True,
                )

                self.embedding = nn.Embedding(self.fast_vocab_size + 1, backbone_dim, padding_idx=0)
                self.type_embedding = nn.Parameter(torch.zeros(1, 1, backbone_dim))
                self._reset_parameters()

            def _reset_parameters(self) -> None:
                nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
                with torch.no_grad():
                    self.embedding.weight[0].zero_()

            def forward(self, actions):
                device = actions.device if torch.is_tensor(actions) else self.embedding.weight.device
                token_ids, token_mask, value_indices = self.tokenize_actions(actions, device=device)
                tokens = self.embedding(token_ids)
                tokens = tokens + self.type_embedding.to(device=tokens.device, dtype=tokens.dtype)
                tokens = tokens * token_mask.unsqueeze(-1).to(tokens.dtype)
                return tokens, token_mask, value_indices

            def tokenize_actions(self, actions, device):
                import numpy as np

                if torch.is_tensor(actions):
                    raw = actions.detach().to(dtype=torch.float32)
                    normalized = normalize_action_quantile(
                        raw,
                        self.action_q01.to(raw.device),
                        self.action_q99.to(raw.device),
                        clip=self.action_norm_clip,
                        eps=self.action_norm_eps,
                    )
                    arr = normalized.to(device="cpu").numpy()
                else:
                    raw = torch.as_tensor(actions, dtype=torch.float32)
                    normalized = normalize_action_quantile(
                        raw,
                        self.action_q01.detach().cpu(),
                        self.action_q99.detach().cpu(),
                        clip=self.action_norm_clip,
                        eps=self.action_norm_eps,
                    )
                    arr = normalized.numpy()

                if arr.ndim == 1:
                    arr = arr[None, None, :]
                elif arr.ndim == 2:
                    arr = arr[:, None, :]
                elif arr.ndim != 3:
                    raise ValueError(f"actions must have shape [D], [B, D], or [B, H, D], got {arr.shape}")
                if arr.shape[-1] != self.action_dim:
                    raise ValueError(
                        f"Expected action dim {self.action_dim} before FAST tokenization, got {arr.shape[-1]}."
                    )

                if self.warn_if_actions_outside_unit_range and arr.size > 0:
                    amin, amax = float(np.nanmin(arr)), float(np.nanmax(arr))
                    if amin < -1.05 or amax > 1.05:
                        warnings.warn(
                            (
                                "FAST is usually used on normalized actions in [-1, 1], "
                                f"but got range [{amin:.3f}, {amax:.3f}]."
                            ),
                            RuntimeWarning,
                            stacklevel=2,
                        )

                token_lists = []
                with torch.no_grad():
                    for row in range(arr.shape[0]):
                        output = self.fast_processor(arr[row : row + 1])
                        token_lists.append(_parse_fast_tokens(output))

                token_ids = torch.zeros(arr.shape[0], self.num_tokens, dtype=torch.long, device=device)
                token_mask = torch.zeros(arr.shape[0], self.num_tokens, dtype=torch.long, device=device)
                value_indices = torch.zeros(arr.shape[0], dtype=torch.long, device=device)

                for row, seq in enumerate(token_lists):
                    if len(seq) > self.num_tokens:
                        warnings.warn(
                            (
                                f"FAST produced {len(seq)} action tokens but config.num_soft_tokens="
                                f"{self.num_tokens}; truncating the action token sequence."
                            ),
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    kept = seq[: self.num_tokens]
                    seq_plus_one = [int(token_id) + 1 for token_id in kept]
                    max_id = max(seq_plus_one)
                    if max_id >= self.embedding.num_embeddings:
                        raise ValueError(
                            f"FAST token id {max_id - 1} exceeds configured fast_vocab_size={self.fast_vocab_size}. "
                            "Increase QNetworkConfig.fast_vocab_size."
                        )
                    token_ids[row, : len(seq_plus_one)] = torch.tensor(seq_plus_one, dtype=torch.long, device=device)
                    token_mask[row, : len(seq_plus_one)] = 1
                    value_indices[row] = max(len(seq_plus_one) - 1, 0)

                return token_ids, token_mask, value_indices

        return _FASTActionTokenEncoder()

class TinySoftTokenBackbone:

    def __new__(cls, backbone_dim: int, num_heads: int, dropout: float):
        torch, nn = _require_torch()

        class _TinySoftTokenBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone_dim = backbone_dim
                self.image_encoder = nn.Sequential(
                    nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
                    nn.GELU(),
                    nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                    nn.GELU(),
                    nn.AdaptiveAvgPool2d((4, 4)),
                )
                self.image_proj = nn.Linear(64, backbone_dim)
                self.text_embedding = nn.Embedding(4096, backbone_dim)
                self.text_proj = nn.Linear(backbone_dim, backbone_dim)
                layer = nn.TransformerEncoderLayer(
                    d_model=backbone_dim,
                    nhead=num_heads,
                    dim_feedforward=4 * backbone_dim,
                    dropout=dropout,
                    batch_first=True,
                    activation="gelu",
                )
                self.backbone = nn.TransformerEncoder(layer, num_layers=2)

            def forward(self, soft_tokens, image=None, languages: list[str] | None = None, action_value_indices=None, **_: Any):
                if image is None:
                    batch = soft_tokens.shape[0]
                    image_tokens = soft_tokens.new_zeros(batch, 16, self.backbone_dim)
                else:
                    features = self.image_encoder(image)
                    batch, channels, height, width = features.shape
                    features = features.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
                    image_tokens = self.image_proj(features)

                if languages is None:
                    text_tokens = soft_tokens.new_zeros(soft_tokens.shape[0], 1, self.backbone_dim)
                else:
                    ids = [_hash_text(text) for text in languages]
                    text_ids = torch.tensor(ids, dtype=torch.long, device=soft_tokens.device)
                    text_tokens = self.text_proj(self.text_embedding(text_ids)).unsqueeze(1)

                tokens = torch.cat([image_tokens, text_tokens, soft_tokens], dim=1)
                hidden = self.backbone(tokens)
                action_offset = image_tokens.shape[1] + text_tokens.shape[1]
                if action_value_indices is None:
                    value_positions = torch.full(
                        (hidden.shape[0],),
                        action_offset + soft_tokens.shape[1] - 1,
                        dtype=torch.long,
                        device=hidden.device,
                    )
                else:
                    value_positions = action_offset + action_value_indices.to(hidden.device)
                rows = torch.arange(hidden.shape[0], device=hidden.device)
                return hidden[rows, value_positions, :]

        return _TinySoftTokenBackbone()

class QwenSoftTokenBackbone:

    def __new__(
        cls,
        model_name: str,
        freeze: bool = True,
        lora_r: int = 0,
        lora_alpha: int | None = None,
        lora_dropout: float = 0.0,
        target_modules: Any = "all-linear",
        torch_dtype: str = "bfloat16",
        gradient_checkpointing: bool = False,
    ):
        torch, nn = _require_torch()

        class _QwenSoftTokenBackbone(nn.Module):
            def __init__(
                self,
                model_name: str,
                freeze: bool,
                lora_r: int,
                lora_alpha: int | None,
                lora_dropout: float,
                target_modules: Any,
                torch_dtype: str,
                gradient_checkpointing: bool,
            ) -> None:
                super().__init__()
                try:
                    from transformers import AutoConfig, AutoModel
                except ImportError as exc:
                    raise ImportError("QwenSoftTokenBackbone requires transformers.") from exc

                load_kwargs = {"trust_remote_code": True}
                resolved_dtype = _resolve_torch_dtype(torch, torch_dtype)
                if resolved_dtype is not None:
                    load_kwargs["torch_dtype"] = resolved_dtype
                self.torch_dtype = resolved_dtype
                backbone_config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
                if backbone_config.model_type == "qwen3_5":
                    from transformers import Qwen3_5ForConditionalGeneration

                    # Load through the checkpoint's original wrapper so that
                    # Transformers applies its text/vision key conversion.
                    pretrained = Qwen3_5ForConditionalGeneration.from_pretrained(
                        model_name, **load_kwargs
                    )
                    self.model = pretrained.model
                else:
                    self.model = AutoModel.from_pretrained(model_name, **load_kwargs)
                self.gradient_checkpointing = bool(gradient_checkpointing)
                text_config = getattr(self.model.config, "text_config", None)
                self.hidden_size = getattr(self.model.config, "hidden_size", None) or getattr(text_config, "hidden_size", None)
                if self.hidden_size is None:
                    raise ValueError(f"Could not infer hidden size for VLM config: {self.model.config}")
                self.hidden_size = int(self.hidden_size)
                self.frozen_without_lora = bool(freeze and lora_r <= 0)

                if freeze:
                    for param in self.model.parameters():
                        param.requires_grad_(False)
                if lora_r > 0:
                    try:
                        from peft import LoraConfig, get_peft_model
                    except ImportError as exc:
                        raise ImportError("lora_r > 0 requires peft.") from exc
                    lora_cfg = LoraConfig(
                        r=int(lora_r),
                        lora_alpha=int(lora_alpha if lora_alpha is not None else 2 * lora_r),
                        lora_dropout=float(lora_dropout),
                        target_modules=_normalize_lora_target_modules(target_modules),
                    )
                    self.model = get_peft_model(self.model, lora_cfg)
                if self.gradient_checkpointing:
                    _enable_gradient_checkpointing(self.model)
                if self.frozen_without_lora:
                    self.model.eval()
                self.sa_token_ids: list[int] | None = None

            def set_sa_token_ids(self, token_ids: list[int]) -> None:
                self.sa_token_ids = [int(token_id) for token_id in token_ids]

            def resize_token_embeddings(self, vocab_size: int) -> None:
                if hasattr(self.model, "resize_token_embeddings"):
                    self.model.resize_token_embeddings(int(vocab_size))

            def encode_observation(self, vlm_inputs: dict[str, Any]):
                import torch

                model_inputs = dict(vlm_inputs)
                model_inputs.pop("sa_token_ids", None)
                model_inputs.pop("sa_value_indices", None)
                model_inputs.pop("_prompt_image_counts", None)
                model_inputs["use_cache"] = False
                if "input_ids" not in model_inputs:
                    raise ValueError("Qwen observation forward requires input_ids from the processor.")
                if self.frozen_without_lora:
                    self.model.eval()
                input_ids = model_inputs["input_ids"]
                autocast_enabled = (
                    self.torch_dtype in {torch.bfloat16, torch.float16}
                    and input_ids.device.type == "cuda"
                )
                if autocast_enabled:
                    with torch.autocast(device_type=input_ids.device.type, dtype=self.torch_dtype):
                        outputs = self.model(**model_inputs, return_dict=True)
                else:
                    outputs = self.model(**model_inputs, return_dict=True)
                hidden = _last_hidden_state(outputs)
                positions = _last_nonpad_positions(input_ids, model_inputs.get("attention_mask"))
                rows = torch.arange(hidden.shape[0], device=hidden.device)
                return hidden[rows, positions.to(hidden.device), :]

            def forward(self, vlm_inputs: dict[str, Any], soft_tokens, action_value_indices=None):
                import torch

                model_inputs = dict(vlm_inputs)
                sa_token_ids = model_inputs.pop("sa_token_ids", None) or self.sa_token_ids
                model_inputs.pop("_prompt_image_counts", None)
                model_inputs["use_cache"] = False
                if action_value_indices is None:
                    action_value_indices = model_inputs.pop("sa_value_indices", None)
                else:
                    model_inputs.pop("sa_value_indices", None)
                if sa_token_ids is None:
                    raise ValueError("Qwen soft-token forward requires sa_token_ids.")
                sa_token_ids = [int(token_id) for token_id in sa_token_ids]
                if len(sa_token_ids) != soft_tokens.shape[1]:
                    raise ValueError(f"Got {len(sa_token_ids)} SA token ids for {soft_tokens.shape[1]} soft tokens.")
                if "input_ids" not in model_inputs:
                    raise ValueError("Qwen soft-token forward requires input_ids from the processor.")

                input_ids = model_inputs["input_ids"]
                if input_ids.shape[0] != soft_tokens.shape[0]:
                    raise ValueError(
                        f"Qwen input batch ({input_ids.shape[0]}) must match flattened candidate batch "
                        f"({soft_tokens.shape[0]})."
                    )
                value_positions = _find_value_positions(input_ids, sa_token_ids, action_value_indices)

                embedding = self.model.get_input_embeddings()
                hook = embedding.register_forward_hook(_make_soft_token_hook(input_ids, soft_tokens, sa_token_ids))
                try:
                    if self.frozen_without_lora:
                        self.model.eval()
                    autocast_enabled = (
                        self.torch_dtype in {torch.bfloat16, torch.float16}
                        and soft_tokens.device.type == "cuda"
                    )
                    if autocast_enabled:
                        with torch.autocast(device_type=soft_tokens.device.type, dtype=self.torch_dtype):
                            outputs = self.model(**model_inputs, return_dict=True)
                    else:
                        outputs = self.model(**model_inputs, return_dict=True)
                finally:
                    hook.remove()

                hidden = _last_hidden_state(outputs)
                rows = torch.arange(hidden.shape[0], device=hidden.device)
                return hidden[rows, value_positions.to(hidden.device), :]

        return _QwenSoftTokenBackbone(
            model_name,
            freeze,
            lora_r,
            lora_alpha,
            lora_dropout,
            target_modules,
            torch_dtype,
            gradient_checkpointing,
        )

class MultimodalQNetwork:
    def __new__(cls, config: QNetworkConfig):
        torch, nn = _require_torch()

        class _MultimodalQNetwork(nn.Module):
            def __init__(self, config: QNetworkConfig) -> None:
                super().__init__()
                self.config = config
                if config.num_soft_tokens <= 0:
                    raise ValueError("num_soft_tokens must be positive.")
                if config.qwen_candidate_mode not in {"soft_token_full", "shared_obs"}:
                    raise ValueError(
                        "qwen_candidate_mode must be either 'soft_token_full' or 'shared_obs', "
                        f"got {config.qwen_candidate_mode!r}."
                    )
                self.num_action_tokens = int(config.num_soft_tokens)
                action_q01, action_q99 = resolve_action_quantile_stats(config)

                if config.use_qwen:
                    self.backbone = QwenSoftTokenBackbone(
                        config.vlm_model_name,
                        freeze=config.freeze_vlm,
                        lora_r=config.lora_r,
                        lora_alpha=config.lora_alpha,
                        lora_dropout=config.lora_dropout,
                        target_modules=config.target_modules,
                        torch_dtype=config.qwen_torch_dtype,
                        gradient_checkpointing=config.gradient_checkpointing,
                    )
                    self.backbone_dim = int(self.backbone.hidden_size)
                else:
                    self.backbone_dim = int(config.vl_token_dim)
                    self.backbone = TinySoftTokenBackbone(
                        backbone_dim=self.backbone_dim,
                        num_heads=config.num_heads,
                        dropout=config.dropout,
                    )

                self.action_encoder = FASTActionTokenEncoder(
                    fast_model_id=config.fast_model_id,
                    num_tokens=self.num_action_tokens,
                    backbone_dim=self.backbone_dim,
                    action_dim=config.action_dim,
                    action_q01=action_q01,
                    action_q99=action_q99,
                    fast_vocab_size=config.fast_vocab_size,
                    action_norm_clip=config.action_norm_clip,
                    action_norm_eps=config.action_norm_eps,
                    warn_if_actions_outside_unit_range=config.warn_if_actions_outside_unit_range,
                )
                self.value_head = nn.Sequential(
                    nn.LayerNorm(self.backbone_dim),
                    nn.Linear(self.backbone_dim, config.hidden_size),
                    nn.GELU(),
                    nn.Linear(config.hidden_size, 1),
                )
                self.shared_value_head = None
                if config.use_qwen and config.qwen_candidate_mode == "shared_obs":
                    self.shared_value_head = nn.Sequential(
                        nn.LayerNorm(3 * self.backbone_dim),
                        nn.Linear(3 * self.backbone_dim, config.hidden_size),
                        nn.GELU(),
                        nn.Linear(config.hidden_size, 1),
                    )
                self.sa_token_ids: list[int] | None = None

            def sa_token_strings(self) -> list[str]:
                return [
                    f"{self.config.sa_token_prefix}{index}{self.config.sa_token_suffix}"
                    for index in range(int(self.config.num_soft_tokens))
                ]

            def set_sa_token_ids(self, token_ids: list[int]) -> None:
                self.sa_token_ids = [int(token_id) for token_id in token_ids]
                if hasattr(self.backbone, "set_sa_token_ids"):
                    self.backbone.set_sa_token_ids(self.sa_token_ids)

            def resize_token_embeddings(self, vocab_size: int) -> None:
                if hasattr(self.backbone, "resize_token_embeddings"):
                    self.backbone.resize_token_embeddings(vocab_size)

            def forward(
                self,
                actions,
                image=None,
                languages: list[str] | None = None,
                vlm_inputs: dict[str, Any] | None = None,
                candidate_mask=None,
                **_: Any,
            ):
                batched_candidates = actions.dim() == 4
                if batched_candidates:
                    batch, num_candidates, horizon, action_dim = actions.shape
                    flat_actions = actions.reshape(batch * num_candidates, horizon, action_dim)
                else:
                    batch = actions.shape[0]
                    num_candidates = 1
                    flat_actions = actions

                packed_indices = None
                if (
                    batched_candidates
                    and candidate_mask is not None
                    and self.config.pack_valid_candidates
                    and self.config.qwen_candidate_mode != "shared_obs"
                ):
                    if tuple(candidate_mask.shape) != (batch, num_candidates):
                        raise ValueError("candidate_mask must match the batch and candidate dimensions.")
                    packed_indices = candidate_mask.reshape(-1).nonzero(as_tuple=True)[0]
                    if packed_indices.numel() == 0:
                        raise ValueError("A packed candidate batch must contain at least one valid candidate.")
                    flat_actions = flat_actions.index_select(0, packed_indices)

                soft_tokens, action_token_mask, action_value_indices = self._action_tokens(flat_actions)

                if self.config.use_qwen:
                    if vlm_inputs is None:
                        raise ValueError("Qwen-backed Q-network requires vlm_inputs with <|sa_i|> tokens.")
                    if self.config.qwen_candidate_mode == "shared_obs":
                        obs_vlm_inputs = _match_observation_vlm_inputs(vlm_inputs, batch)
                        obs_state = self.backbone.encode_observation(obs_vlm_inputs)
                        value_state = self._shared_obs_value_state(
                            obs_state,
                            soft_tokens,
                            action_token_mask,
                            batch=batch,
                            num_candidates=num_candidates,
                        )
                    else:
                        if vlm_inputs.get("_packed_candidates", False):
                            if packed_indices is None:
                                raise ValueError("Packed VLM inputs require candidate packing and a candidate_mask.")
                            flat_vlm_inputs = dict(vlm_inputs)
                            flat_vlm_inputs.pop("_packed_candidates")
                            if flat_vlm_inputs["input_ids"].shape[0] != packed_indices.numel():
                                raise ValueError("Packed VLM inputs must match the valid candidate count.")
                        else:
                            flat_vlm_inputs = (
                                _match_vlm_inputs(vlm_inputs, batch, num_candidates) if batched_candidates else vlm_inputs
                            )
                            if packed_indices is not None:
                                flat_vlm_inputs = _select_vlm_inputs(flat_vlm_inputs, packed_indices)
                        if "sa_token_ids" not in flat_vlm_inputs and self.sa_token_ids is not None:
                            flat_vlm_inputs = dict(flat_vlm_inputs)
                            flat_vlm_inputs["sa_token_ids"] = self.sa_token_ids
                        value_state = self._qwen_soft_token_value_state(
                            flat_vlm_inputs,
                            soft_tokens,
                            action_value_indices,
                        )
                else:
                    flat_image = image.repeat_interleave(num_candidates, dim=0) if image is not None and batched_candidates else image
                    flat_languages = _repeat_languages(languages, num_candidates) if batched_candidates else languages
                    if packed_indices is not None:
                        if flat_image is not None:
                            flat_image = flat_image.index_select(0, packed_indices)
                        if flat_languages is not None:
                            flat_languages = [flat_languages[index] for index in packed_indices.tolist()]
                    value_state = self.backbone(
                        soft_tokens,
                        image=flat_image,
                        languages=flat_languages,
                        action_value_indices=action_value_indices,
                    )

                if self.config.use_qwen and self.config.qwen_candidate_mode == "shared_obs":
                    value_head = self.shared_value_head
                    if value_head is None:
                        raise RuntimeError("shared_obs mode requires shared_value_head.")
                    value_dtype = next(value_head.parameters()).dtype
                    q = value_head(value_state.to(dtype=value_dtype)).squeeze(-1)
                else:
                    value_dtype = next(self.value_head.parameters()).dtype
                    q = self.value_head(value_state.to(dtype=value_dtype)).squeeze(-1)
                if packed_indices is not None:
                    q = q.new_full((batch * num_candidates,), -1e9).index_copy(0, packed_indices, q)
                if batched_candidates and q.dim() == 1:
                    q = q.reshape(batch, num_candidates)
                if not batched_candidates and q.dim() == 2 and q.shape[1] == 1:
                    q = q.squeeze(1)
                if batched_candidates and candidate_mask is not None:
                    q = torch.where(candidate_mask, q, torch.full_like(q, -1e9))
                return q

            def _action_tokens(self, actions):
                return self.action_encoder(actions)

            def _qwen_soft_token_value_state(self, flat_vlm_inputs, soft_tokens, action_value_indices):
                chunk_size = self.config.qwen_forward_chunk_size
                if chunk_size is None or int(chunk_size) <= 0 or soft_tokens.shape[0] <= int(chunk_size):
                    return self.backbone(
                        flat_vlm_inputs,
                        soft_tokens,
                        action_value_indices=action_value_indices,
                    )

                states = []
                chunk_size = int(chunk_size)
                for start in range(0, soft_tokens.shape[0], chunk_size):
                    end = min(start + chunk_size, soft_tokens.shape[0])
                    chunk_inputs = _slice_vlm_inputs(flat_vlm_inputs, start, end)
                    chunk_value_indices = (
                        None
                        if action_value_indices is None
                        else action_value_indices[start:end]
                    )
                    states.append(
                        self.backbone(
                            chunk_inputs,
                            soft_tokens[start:end],
                            action_value_indices=chunk_value_indices,
                        )
                    )
                return torch.cat(states, dim=0)

            def _shared_obs_value_state(self, obs_state, soft_tokens, action_token_mask, batch: int, num_candidates: int):
                if self.shared_value_head is None:
                    raise RuntimeError("shared_obs mode requires shared_value_head.")
                if soft_tokens.shape[0] != batch * num_candidates:
                    raise ValueError(
                        f"Expected {batch * num_candidates} action token rows, got {soft_tokens.shape[0]}."
                    )
                weights = action_token_mask.unsqueeze(-1).to(dtype=soft_tokens.dtype)
                denom = weights.sum(dim=1).clamp(min=1.0)
                action_state = (soft_tokens * weights).sum(dim=1) / denom
                action_state = action_state.reshape(batch, num_candidates, self.backbone_dim)
                obs_state = obs_state.reshape(batch, self.backbone_dim)
                expanded_obs = obs_state[:, None, :].expand(batch, num_candidates, self.backbone_dim)
                return torch.cat([expanded_obs, action_state, expanded_obs * action_state], dim=-1)

        return _MultimodalQNetwork(config)

def _make_soft_token_hook(input_ids: Any, soft_tokens: Any, sa_token_ids: list[int]):
    def hook(_module: Any, _inputs: tuple[Any, ...], output: Any):
        replaced = output.clone()
        soft = soft_tokens.to(device=replaced.device, dtype=replaced.dtype)
        ids = input_ids.to(replaced.device)
        for token_index, token_id in enumerate(sa_token_ids):
            rows, cols = (ids == int(token_id)).nonzero(as_tuple=True)
            if rows.numel() > 0:
                replaced[rows, cols] = soft[rows, token_index]
        return replaced

    return hook

def _parse_fast_tokens(output: Any) -> list[int]:
    import numpy as np
    import torch

    if isinstance(output, Mapping):
        for key in ("input_ids", "tokens", "token_ids"):
            if key in output:
                output = output[key]
                break

    if torch.is_tensor(output):
        output = output.detach().cpu().tolist()
    elif isinstance(output, np.ndarray):
        output = output.tolist()

    if isinstance(output, (list, tuple)) and len(output) == 1 and isinstance(output[0], (list, tuple, np.ndarray)):
        output = output[0]
    if not isinstance(output, (list, tuple)):
        raise TypeError(f"Unsupported FAST tokenizer output type: {type(output)}")
    if len(output) == 0:
        raise ValueError("FAST tokenizer returned an empty token sequence.")
    if isinstance(output[0], (list, tuple)):
        if len(output) != 1:
            raise ValueError("Expected one FAST token sequence, got a nested batch with length > 1.")
        output = output[0]
    return [int(token_id) for token_id in output]

def _freeze_fast_processor(processor: Any) -> None:
    if hasattr(processor, "eval"):
        processor.eval()
    if hasattr(processor, "parameters"):
        for parameter in processor.parameters():
            parameter.requires_grad_(False)

def _load_fast_processor(fast_model_id: str) -> Any:
    try:
        from transformers import AutoProcessor
    except ImportError as exc:
        raise ImportError("FASTActionTokenEncoder requires transformers.") from exc

    try:
        return AutoProcessor.from_pretrained(fast_model_id, trust_remote_code=True)
    except (OSError, ValueError) as exc:
        message = str(exc)
        can_fallback = (
            "Couldn't instantiate the backend tokenizer" in message
            or "Can't load processor" in message
            or "couldn't connect to" in message.lower()
            or "couldn't find them in the cached files" in message.lower()
            or "cannot find the requested files in the disk cache" in message.lower()
        )
        if not can_fallback:
            raise
        snapshot_path = _resolve_hf_snapshot(fast_model_id)
        if snapshot_path is None:
            raise
        return _load_fast_processor_from_snapshot(snapshot_path)

def _resolve_hf_snapshot(model_id_or_path: str) -> Path | None:
    path = Path(model_id_or_path).expanduser()
    if (path / "processor_config.json").exists() and (path / "processing_action_tokenizer.py").exists():
        return path
    if "/" not in model_id_or_path:
        return None
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    model_cache = cache_root / f"models--{model_id_or_path.replace('/', '--')}"
    ref_path = model_cache / "refs" / "main"
    if ref_path.exists():
        snapshot = model_cache / "snapshots" / ref_path.read_text(encoding="utf-8").strip()
        if snapshot.exists():
            return snapshot
    snapshots = sorted((model_cache / "snapshots").glob("*")) if (model_cache / "snapshots").exists() else []
    return snapshots[-1] if snapshots else None

def _load_fast_processor_from_snapshot(snapshot_path: Path) -> Any:
    try:
        from transformers import PreTrainedTokenizerFast
    except ImportError as exc:
        raise ImportError("FAST fallback loader requires transformers.") from exc

    processor_config_path = snapshot_path / "processor_config.json"
    processor_code_path = snapshot_path / "processing_action_tokenizer.py"
    tokenizer_path = snapshot_path / "tokenizer.json"
    if not processor_config_path.exists() or not processor_code_path.exists() or not tokenizer_path.exists():
        missing = [
            str(path)
            for path in (processor_config_path, processor_code_path, tokenizer_path)
            if not path.exists()
        ]
        raise FileNotFoundError(f"FAST processor snapshot is incomplete; missing {missing}")

    spec = importlib.util.spec_from_file_location("_fast_action_processor", processor_code_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load FAST processor module from {processor_code_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    config = json.loads(processor_config_path.read_text(encoding="utf-8"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_path),
        clean_up_tokenization_spaces=False,
    )
    return module.UniversalActionProcessor(
        tokenizer,
        scale=config.get("scale", 10),
        vocab_size=config.get("vocab_size", 2048),
        min_token=config.get("min_token", 0),
        action_dim=config.get("action_dim"),
        time_horizon=config.get("time_horizon"),
    )

def _find_value_positions(input_ids: Any, sa_token_ids: list[int], action_value_indices: Any | None):
    import torch

    if action_value_indices is None:
        indices = torch.full(
            (input_ids.shape[0],),
            len(sa_token_ids) - 1,
            dtype=torch.long,
            device=input_ids.device,
        )
    elif torch.is_tensor(action_value_indices):
        indices = action_value_indices.to(device=input_ids.device, dtype=torch.long).reshape(-1)
    else:
        indices = torch.tensor(action_value_indices, dtype=torch.long, device=input_ids.device).reshape(-1)
    if indices.numel() != input_ids.shape[0]:
        raise ValueError(
            f"Got {indices.numel()} action value indices for Qwen batch size {input_ids.shape[0]}."
        )
    indices = indices.clamp(min=0, max=len(sa_token_ids) - 1)

    positions = []
    for row in range(input_ids.shape[0]):
        value_token_id = int(sa_token_ids[int(indices[row].item())])
        cols = (input_ids[row] == value_token_id).nonzero(as_tuple=True)[0]
        if cols.numel() == 0:
            raise ValueError(
                f"Prompt is missing final action token id {value_token_id}. "
                "Make sure build_vlm_inputs appends all <|sa_i|> tokens after image and instruction."
            )
        positions.append(cols[-1])
    return torch.stack(positions, dim=0)

def _last_hidden_state(outputs: Any):
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        return outputs.last_hidden_state
    if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
        return outputs.hidden_states[-1]
    if isinstance(outputs, tuple):
        for item in outputs:
            if hasattr(item, "dim") and item.dim() == 3:
                return item
    raise ValueError("Could not find a token-level hidden state in Qwen outputs.")

def _last_nonpad_positions(input_ids: Any, attention_mask: Any | None):
    import torch

    if attention_mask is None:
        return torch.full(
            (input_ids.shape[0],),
            input_ids.shape[1] - 1,
            dtype=torch.long,
            device=input_ids.device,
        )
    mask = attention_mask.to(device=input_ids.device, dtype=torch.long)
    has_token = mask.sum(dim=1) > 0
    reversed_index = torch.flip(mask, dims=[1]).argmax(dim=1)
    positions = mask.shape[1] - 1 - reversed_index
    fallback = torch.full_like(positions, input_ids.shape[1] - 1)
    return torch.where(has_token, positions, fallback)

def _normalize_lora_target_modules(target_modules: Any) -> Any:
    if target_modules is None:
        return None
    if isinstance(target_modules, str):
        value = target_modules.strip()
        if not value:
            raise ValueError("LoRA target_modules cannot be an empty string.")
        if "," in value:
            modules = [module.strip() for module in value.split(",") if module.strip()]
            if not modules:
                raise ValueError("LoRA target_modules did not contain any module names.")
            return modules
        return value
    if isinstance(target_modules, (list, tuple, set)):
        modules = [str(module).strip() for module in target_modules if str(module).strip()]
        if not modules:
            raise ValueError("LoRA target_modules list cannot be empty.")
        return modules
    raise TypeError(f"Unsupported LoRA target_modules type: {type(target_modules)}")

def _enable_gradient_checkpointing(model: Any) -> None:
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        return
    raise AttributeError(f"{type(model).__name__} does not support gradient checkpointing.")

def _resolve_torch_dtype(torch: Any, dtype_name: str | None):
    if dtype_name is None:
        return None
    if hasattr(dtype_name, "is_floating_point"):
        return dtype_name
    normalized = str(dtype_name).lower()
    if normalized in {"auto", "none"}:
        return None
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    return mapping[normalized]

def _match_vlm_inputs(vlm_inputs: dict[str, Any], batch: int, num_candidates: int) -> dict[str, Any]:
    input_ids = vlm_inputs.get("input_ids")
    if input_ids is None:
        return vlm_inputs
    if input_ids.shape[0] == batch * num_candidates:
        return vlm_inputs
    if input_ids.shape[0] == batch:
        return _repeat_vlm_inputs(vlm_inputs, num_candidates)
    raise ValueError(
        f"Qwen inputs batch ({input_ids.shape[0]}) must be either B={batch} or B*N={batch * num_candidates}."
    )

def _repeat_vlm_inputs(vlm_inputs: dict[str, Any], num_candidates: int) -> dict[str, Any]:
    repeated: dict[str, Any] = {}
    input_ids = vlm_inputs.get("input_ids")
    batch = None if input_ids is None else input_ids.shape[0]
    for key, value in vlm_inputs.items():
        if key == "sa_token_ids":
            repeated[key] = value
        elif key == "_prompt_image_counts" and batch is not None:
            counts = list(value)
            if len(counts) == batch:
                repeated[key] = [count for count in counts for _ in range(int(num_candidates))]
            else:
                repeated[key] = value
        elif hasattr(value, "repeat_interleave") and batch is not None and value.shape[0] == batch:
            repeated[key] = value.repeat_interleave(num_candidates, dim=0)
        else:
            repeated[key] = value
    return repeated

def _slice_vlm_inputs(vlm_inputs: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    input_ids = vlm_inputs.get("input_ids")
    if input_ids is None:
        return vlm_inputs
    batch = int(input_ids.shape[0])
    counts = vlm_inputs.get("_prompt_image_counts")
    image_start = image_end = None
    patch_start = patch_end = None
    image_grid = vlm_inputs.get("image_grid_thw")
    if counts is not None:
        counts = [int(count) for count in counts]
        image_start = sum(counts[:start])
        image_end = sum(counts[:end])
        if image_grid is not None and hasattr(image_grid, "shape"):
            selected_grid = image_grid[image_start:image_end]
            prefix_grid = image_grid[:image_start]
            patch_start = int(prefix_grid.prod(dim=1).sum().item()) if prefix_grid.numel() else 0
            patch_end = patch_start + (int(selected_grid.prod(dim=1).sum().item()) if selected_grid.numel() else 0)

    sliced: dict[str, Any] = {}
    for key, value in vlm_inputs.items():
        if key == "sa_token_ids":
            sliced[key] = value
        elif key == "_prompt_image_counts" and counts is not None:
            sliced[key] = counts[start:end]
        elif key == "image_grid_thw" and image_start is not None and image_end is not None:
            sliced[key] = value[image_start:image_end]
        elif key == "pixel_values" and patch_start is not None and patch_end is not None:
            sliced[key] = value[patch_start:patch_end]
        elif hasattr(value, "shape") and len(value.shape) > 0 and value.shape[0] == batch:
            sliced[key] = value[start:end]
        else:
            sliced[key] = value
    return sliced

def _select_vlm_inputs(vlm_inputs: dict[str, Any], indices: Any) -> dict[str, Any]:
    import torch

    batch = int(vlm_inputs["input_ids"].shape[0])
    rows = indices.detach().cpu().tolist()
    counts = vlm_inputs.get("_prompt_image_counts")
    grid = vlm_inputs.get("image_grid_thw")
    image_indices: list[int] = []
    patch_ranges: list[tuple[int, int]] = []
    if grid is not None:
        if counts is None:
            if grid.shape[0] != batch:
                raise ValueError("Selecting multi-image prompts requires _prompt_image_counts.")
            counts = [1] * batch
        image_offsets = [0]
        for count in counts:
            image_offsets.append(image_offsets[-1] + int(count))
        patch_offsets = [0]
        for patches in grid.prod(dim=1).detach().cpu().tolist():
            patch_offsets.append(patch_offsets[-1] + int(patches))
        for row in rows:
            start, end = image_offsets[row], image_offsets[row + 1]
            image_indices.extend(range(start, end))
            patch_ranges.append((patch_offsets[start], patch_offsets[end]))

    selected: dict[str, Any] = {}
    for key, value in vlm_inputs.items():
        if key == "sa_token_ids":
            selected[key] = value
        elif key == "_prompt_image_counts":
            selected[key] = [value[row] for row in rows]
        elif key == "image_grid_thw":
            selected[key] = value.index_select(0, torch.tensor(image_indices, device=value.device))
        elif key == "pixel_values" and grid is not None:
            selected[key] = torch.cat([value[start:end] for start, end in patch_ranges], dim=0)
        elif torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == batch:
            selected[key] = value.index_select(0, indices.to(value.device))
        else:
            selected[key] = value
    return selected

def _match_observation_vlm_inputs(vlm_inputs: dict[str, Any], batch: int) -> dict[str, Any]:
    input_ids = vlm_inputs.get("input_ids")
    if input_ids is None:
        return vlm_inputs
    if input_ids.shape[0] != batch:
        raise ValueError(
            f"shared_obs Qwen inputs batch ({input_ids.shape[0]}) must match B={batch}; "
            "build VLM inputs with num_candidates=1."
        )
    return vlm_inputs

def _repeat_languages(languages: list[str] | None, num_candidates: int) -> list[str] | None:
    if languages is None:
        return None
    repeated = []
    for text in languages:
        repeated.extend([text] * int(num_candidates))
    return repeated

def _hash_text(text: str) -> int:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 4096
