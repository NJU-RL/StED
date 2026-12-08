from __future__ import annotations

import argparse

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StED: Structured Experience Distillation search, value guidance and evaluation for RoboTwin.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    search = subparsers.add_parser("search", help="Collect RoboTwin MCTS-backed value samples.")
    search.add_argument("--config", required=True)
    search.add_argument("--episodes", type=int, default=None)
    search.add_argument("--episode-start", type=int, default=None)
    search.add_argument("--max-decision-steps", type=int, default=None)
    search.add_argument("--proposal-port", type=int, default=None)
    search.add_argument("--output-dir", "--output", dest="output_dir", default=None)
    search.add_argument("--q-guidance-checkpoint", default=None)
    search.add_argument("--q-guidance-server", default=None)
    search.add_argument("--search-workers", type=int, default=None)
    search.add_argument("--num-simulations", type=int, default=None)
    search.add_argument("--suite-task-names", default=None)
    search.add_argument("--stop-on-first-success", action=argparse.BooleanOptionalAction, default=None)
    search.add_argument("--seed-offset", type=int, default=None)
    search.add_argument("--round-id", default=None)
    search.add_argument("--max-success-seeds", type=int, default=0)
    search.add_argument("--dense-success", action=argparse.BooleanOptionalAction, default=None)
    search.add_argument("--require-dense-success", dest="dense_required", action=argparse.BooleanOptionalAction, default=None)

    train = subparsers.add_parser("train-value", help="Train the multimodal Q-value network.")
    train.add_argument("--config", required=True)
    train.add_argument("--dataset", default=None)
    train.add_argument("--output", default=None)

    qscore = subparsers.add_parser("serve-q-score", help="Serve Q-score HTTP endpoint for search guidance.")
    qscore.add_argument("--checkpoint", required=True)
    qscore.add_argument("--host", default="0.0.0.0")
    qscore.add_argument("--port", type=int, default=5900)
    qscore.add_argument("--device", default="cuda")
    qscore.add_argument("--image-names", default="head_camera,right_camera,left_camera")

    act = subparsers.add_parser("act", help="Run policy reranking evaluation in RoboTwin.")
    act.add_argument("--config", required=True)
    act.add_argument("--checkpoint", "--q-checkpoint", dest="checkpoint", default=None)
    act.add_argument("--episodes", type=int, default=None)
    act.add_argument("--episode-start", type=int, default=None)
    act.add_argument("--summary-output", default=None)
    act.add_argument("--q-server-url", default=None)
    act.add_argument(
        "--no-q",
        action="store_true",
        help="Bypass Q reranking: execute the raw pi0.5 proposal directly.",
    )

    return parser

def main() -> None:
    args = build_parser().parse_args()
    if args.command == "search":
        from sted_robotwin.search.collect_mcts import main as search_main

        search_main(args)
    elif args.command == "train-value":
        from sted_robotwin.value.train_q import main as train_main

        train_main(args)
    elif args.command == "serve-q-score":
        from sted_robotwin.value.q_server import main as q_score_main

        q_score_main(args)
    elif args.command == "act":
        from sted_robotwin.act.evaluate_policy import main as act_main

        act_main(args)
    else:
        raise ValueError(args.command)

if __name__ == "__main__":
    main()
