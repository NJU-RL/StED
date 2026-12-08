"""Create a RoboTwin policy training plan from a completed tree index."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sted_robotwin.policy_learning.tree_dataset import validated_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-root", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--output-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU indices or UUIDs.")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--global-batch", type=int, default=32)
    args = parser.parse_args()
    index = args.index_root.resolve()
    manifest = validated_manifest(index)
    spec = json.loads((index / "experiment_spec.json").read_text())
    gpus = [value.strip() for value in args.gpus.split(",")]
    if any(not value or not (value.isdigit() or value.startswith("GPU-")) for value in gpus):
        parser.error("gpus must contain GPU indices or GPU UUIDs")
    if args.steps < 1 or args.global_batch < 1 or args.global_batch % (2 * len(gpus)):
        parser.error("Positive steps and a batch divisible by 2 * GPU count are required")
    if not (args.tokenizer_path / "tokenizer_config.json").is_file():
        parser.error("tokenizer-path must contain tokenizer_config.json")
    plan = dict(
        index_root=str(index), index_content_sha256=manifest["content_sha256"],
        initial_checkpoint=spec["checkpoint"]["initial_checkpoint"],
        tokenizer_path=str(args.tokenizer_path.resolve()),
        training_python=sys.executable, gpus=gpus,
        training_output=str(args.output.resolve()),
        training=dict(steps=args.steps, global_batch=args.global_batch,
                      lr=2.5e-5, minimum_lr=2.5e-6, warmup_steps=1000,
                      weight_decay=1e-10, tree_lambda=0.3,
                      temperature=manifest["options"]["temperature"],
                      mode="q_weighted", seed=42, workers_per_rank=0,
                      save_every=min(1000, args.steps), log_every=20),
    )
    args.output_plan.parent.mkdir(parents=True, exist_ok=True)
    args.output_plan.write_text(json.dumps(plan, indent=2) + "\n")
    print(args.output_plan)


if __name__ == "__main__":
    main()
