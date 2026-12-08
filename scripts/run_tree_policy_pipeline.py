"""Launch RoboTwin tree-policy training from a prepared plan."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def training_command(plan: dict, plan_path: Path, output: Path,
                     resume: Path | None = None) -> list[str]:
    command = [plan.get("training_python", sys.executable), "-m", "torch.distributed.run",
               "--standalone", f"--nproc_per_node={len(plan['gpus'])}",
               str(ROOT / "pi05_lerobot/scripts/train_tree_policy_lerobot.py"),
               "--plan", str(plan_path), "--output", str(output)]
    if resume is not None:
        command += ["--resume-from", str(resume.resolve())]
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    output = args.output or Path(plan["training_output"])
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, plan["gpus"])))
    subprocess.run(training_command(plan, plan_path, output.resolve(), args.resume_from),
                   cwd=ROOT, env=environment, check=True)


if __name__ == "__main__":
    main()
