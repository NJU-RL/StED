"""Generate a direct-policy evaluation config for one RoboTwin task."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sted_robotwin.config import load_config


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--port", type=int, default=6990)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed-offset", type=int, required=True)
    parser.add_argument("--inference-seed", type=int, default=0)
    args = parser.parse_args()
    config = load_config(ROOT / "configs/pi05_mcts_11task_formal.yaml")
    for key in ("suite", "mcts", "collect"):
        config.pop(key, None)
    config["seed"] = args.inference_seed
    config["env"].update(task_name=args.task, seed=args.seed_offset, episode_index=0)
    config["proposal"].update(port=args.port, batch_size=1)
    config["proposal"]["request_kwargs"]["inference_seed"] = args.inference_seed
    config["candidate"].update(num_candidates=1, num_vla_samples=1)
    config["eval"] = dict(
        episodes=args.episodes, max_decision_steps=args.max_steps,
        seed_offset=args.seed_offset, unstable_seed_retries=0,
        summary_output=str(args.summary_dir / f"{args.task}_summary.json"),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"pi05_lerobot_{args.task}.yaml"
    output.write_text(yaml.safe_dump(config, sort_keys=False))
    print(output)


if __name__ == "__main__":
    main()
