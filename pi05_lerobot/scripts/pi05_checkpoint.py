from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any


def resolve_tokenizer(
    source: Path, override: Path | None = None
) -> tuple[Path, dict[str, Any]]:
    tokenizer = (override if override is not None else source / "tokenizer").resolve()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not (tokenizer / name).is_file():
            raise FileNotFoundError(
                f"Missing {tokenizer / name}; supply --tokenizer-path with the "
                "checkpoint's original tokenizer (no automatic substitution)"
            )
    pre = json.loads((source / "policy_preprocessor.json").read_text())
    step = next(s for s in pre["steps"] if s["registry_name"] == "tokenizer_processor")
    files = {
        str(p.relative_to(tokenizer)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(tokenizer.rglob("*"))
        if p.is_file() and ".cache" not in p.relative_to(tokenizer).parts
    }
    return tokenizer, {
        "source_path": str(tokenizer),
        "explicit_override": override is not None,
        "processor_tokenizer_name": step["config"]["tokenizer_name"],
        "files_sha256": files,
    }


def load_source(
    path: Path, device: str, precision: str, tokenizer_path: Path | None = None
) -> tuple[Any, Any, Any]:
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05 import PI05Policy
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from transformers.initialization import no_init_weights

    tokenizer, _ = resolve_tokenizer(path, tokenizer_path)
    raw = json.loads((path / "config.json").read_text())
    fields = {f.name for f in dataclasses.fields(PI05Config)} | {"type"}
    for name in ("use_visual_memory", "use_proprioceptive_memory"):
        if raw.get(name, False):
            raise ValueError(f"Unsupported enabled feature: {name}")
    raw = {k: v for k, v in raw.items() if k in fields}
    raw["device"] = device
    raw["gradient_checkpointing"] = False
    raw["compile_model"] = False
    if precision == "float32":
        raw["dtype"] = "float32"
    with tempfile.TemporaryDirectory(prefix="pi05-config-") as temp:
        Path(temp, "config.json").write_text(json.dumps(raw))
        config = PreTrainedConfig.from_pretrained(temp)
    with no_init_weights():
        policy = PI05Policy.from_pretrained(str(path), config=config, strict=True)
    policy = policy.eval().to(device)
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=str(path),
        preprocessor_overrides={
            "device_processor": {"device": device},
            "tokenizer_processor": {"tokenizer_name": str(tokenizer)},
        },
    )
    return policy, pre, post
