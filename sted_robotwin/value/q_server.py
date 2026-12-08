from __future__ import annotations

import argparse
import base64
from pathlib import Path
from typing import Any
import threading

import numpy as np
from flask import Flask, jsonify, request

from sted_robotwin.data_types import CandidateAction, Observation
from sted_robotwin.value.q_utils import QBatchScorer

_SCORER: QBatchScorer | None = None
_APP = Flask(__name__)
_SCORE_LOCK = threading.Lock()

@_APP.post("/health")
def health() -> Any:
    return jsonify({"status": "ok", "scorer_ready": _SCORER is not None})

@_APP.post("/score")
def score() -> Any:
    import time

    start = time.monotonic()
    if _SCORER is None:
        return jsonify({"error": "scorer not ready"}), 503
    data = request.get_json(force=True)

    images: dict[str, Any] = {}
    for name, blob in (data.get("images") or {}).items():
        array = np.frombuffer(
            base64.b64decode(blob["data"]), dtype=np.dtype(blob["dtype"])
        ).reshape(blob["shape"])
        images[str(name)] = array

    action_blob = data["actions"]
    actions = np.frombuffer(
        base64.b64decode(action_blob["data"]), dtype=np.float32
    ).reshape(action_blob["shape"])

    observation = Observation(images=images, language=data.get("language", ""))
    candidates = [
        CandidateAction(actions=actions[index], prior=1.0)
        for index in range(actions.shape[0])
    ]
    with _SCORE_LOCK:
        scores = _SCORER.score_candidates(observation, candidates)
    print(
        f"[serve-q-score] n_candidates={len(candidates)} elapsed_s={time.monotonic() - start:.2f}",
        flush=True,
    )
    return jsonify({"scores": [float(value) for value in scores]})

def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve Q-score HTTP endpoint for search guidance.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5900)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--qwen-forward-chunk-size", type=int, default=None)
    parser.add_argument(
        "--image-names",
        default="head_camera,right_camera,left_camera",
        help="Comma-separated camera names used by the Q network.",
    )
    return parser

def main(args: argparse.Namespace | None = None) -> None:
    import torch

    from sted_robotwin.value.q_network import MultimodalQNetwork, QNetworkConfig
    from sted_robotwin.value.q_utils import prepare_processor_for_soft_tokens

    global _SCORER

    args = build_argparser().parse_args() if args is None else args
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path
    payload = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = QNetworkConfig(**payload["model_config"])
    chunk_size = getattr(args, "qwen_forward_chunk_size", None)
    if chunk_size is not None:
        if chunk_size <= 0:
            raise ValueError("qwen_forward_chunk_size must be positive")
        model_cfg.qwen_forward_chunk_size = chunk_size
    model = MultimodalQNetwork(model_cfg)
    processor = None
    if model_cfg.use_qwen:
        try:
            from transformers import AutoProcessor
        except ImportError as exc:
            raise ImportError("serve-q-score with use_qwen=true requires transformers.") from exc
        processor = AutoProcessor.from_pretrained(model_cfg.vlm_model_name, trust_remote_code=True)
        prepare_processor_for_soft_tokens(processor, model)
    model.load_state_dict(payload["model"])
    image_names = [name.strip() for name in args.image_names.split(",") if name.strip()]
    _SCORER = QBatchScorer(
        model,
        device=args.device,
        processor=processor,
        image_names=image_names,
    )
    print(
        f"[serve-q-score] checkpoint={checkpoint_path} device={_SCORER.device} "
        f"image_names={image_names} listening on {args.host}:{args.port}",
        flush=True,
    )
    _APP.run(host=args.host, port=args.port, threaded=True)

if __name__ == "__main__":
    main()
