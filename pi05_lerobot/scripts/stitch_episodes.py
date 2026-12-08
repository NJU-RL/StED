#!/usr/bin/env python

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

DEFAULT_FEATURE_NAMES = {
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
}

def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records

def read_episode_frames(dataset_root: Path, episode_index: int) -> tuple[dict[str, np.ndarray], dict]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    info = json.loads((dataset_root / "meta" / "info.json").read_text(encoding="utf-8"))
    features = info["features"]
    shards = sorted(dataset_root.glob("data/chunk-*/file-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under {dataset_root}")
    tables = [pq.read_table(path) for path in shards]
    table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    ep_values = table.column("episode_index").to_pylist()
    mask = [value == int(episode_index) or (isinstance(value, list) and value and value[0] == int(episode_index)) for value in ep_values]
    sub = table.filter(np.asarray(mask))

    frames: dict[str, np.ndarray] = {}
    for feature, spec in features.items():
        column = sub.column(feature)
        if spec.get("dtype") == "image":
            imgs = []
            for item in column:
                payload = item["bytes"].as_py()
                imgs.append(np.asarray(Image.open(io.BytesIO(payload)).convert("RGB")))
            frames[feature] = np.stack(imgs, axis=0)
        else:
            rows = [np.asarray(value.as_py(), dtype=np.float32) for value in column]
            frames[feature] = np.stack(rows, axis=0)
    return frames, features

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-root", required=True, help="Directory containing worker_*/ outputs")
    parser.add_argument("--out-dir", required=True, help="Output lerobot dataset directory")
    parser.add_argument("--fps", type=int, default=30, help="fps metadata for the output dataset")
    parser.add_argument(
        "--min-depth",
        type=int,
        default=1,
        help="Drop successful paths with fewer segments than this",
    )
    args = parser.parse_args()

    dense_root = Path(args.dense_root)
    worker_dirs = sorted(
        path for path in dense_root.iterdir() if path.is_dir() and path.name.startswith("worker_")
    )
    if not worker_dirs:
        raise SystemExit(f"no worker_* directories under {dense_root}")

    from sted_robotwin.lerobot_v30_writer import LeRobotV30Writer

    out_writer: LeRobotV30Writer | None = None
    summary: list[dict] = []
    total_paths = 0
    total_frames = 0

    for worker_dir in worker_dirs:
        seg_records = load_jsonl(worker_dir / "success_segments.jsonl")
        path_records = load_jsonl(worker_dir / "success_paths.jsonl")
        if not path_records:
            continue
        complete_path = worker_dir / "success_episodes.jsonl"
        if complete_path.exists():
            complete_by_episode: dict[tuple[int, int], dict] = {}
            for marker in load_jsonl(complete_path):
                key = (int(marker["episode_id"]), int(marker.get("seed", -1)))
                complete_by_episode[key] = marker
            path_records = [
                record
                for record in path_records
                if bool(
                    complete_by_episode.get(
                        (int(record["episode_id"]), int(record.get("seed", -1))), {}
                    ).get("complete", False)
                )
            ]
            if not path_records:
                continue
        latest_by_path: dict[tuple[int, int], dict] = {}
        for record in path_records:
            key = (int(record["episode_id"]), int(record.get("path_id", 0)))
            latest_by_path[key] = record
        path_records = list(latest_by_path.values())
        seg_by_key_src: dict[tuple[int, int, int], dict] = {}
        for record in seg_records:
            key = (
                int(record["episode_id"]),
                int(record["node_id"]),
                int(record["edge_index"]),
            )
            seg_by_key_src[key] = record
        seg_records = list(seg_by_key_src.values())
        dataset_root = worker_dir / "segments_lerobot"
        seg_by_key: dict[tuple[int, int, int], dict] = {}
        for record in seg_records:
            key = (
                int(record["episode_id"]),
                int(record["node_id"]),
                int(record["edge_index"]),
            )
            seg_by_key[key] = record

        for record in path_records:
            episode_id = int(record["episode_id"])
            keys = [
                (episode_id, int(node_id), int(edge_index))
                for node_id, edge_index in record["segments"]
            ]
            missing = [key for key in keys if key not in seg_by_key]
            if missing:
                print(
                    f"[stitch] worker={worker_dir.name} episode={episode_id} "
                    f"path={record.get('path_id')}: drop (missing segments: {missing})",
                    flush=True,
                )
                continue
            if int(record.get("depth", len(keys))) < int(args.min_depth):
                continue

            chunk_frames = [
                read_episode_frames(dataset_root, int(seg_by_key[key]["lerobot_ep"]))
                for key in keys
            ]
            features = chunk_frames[0][1]
            merged = {
                feature: np.concatenate([cf[0][feature] for cf in chunk_frames], axis=0)
                for feature in chunk_frames[0][0]
                if feature not in DEFAULT_FEATURE_NAMES
            }
            length = int(merged["action"].shape[0])
            task = str(seg_by_key[keys[0]].get("task") or "robotwin task")

            if out_writer is None:
                out_features = {
                    feature: {
                        "dtype": spec["dtype"],
                        "shape": list(spec["shape"]),
                        "names": spec.get("names"),
                    }
                    for feature, spec in features.items()
                    if feature not in DEFAULT_FEATURE_NAMES
                }
                out_writer = LeRobotV30Writer(
                    args.out_dir, fps=int(args.fps), features=out_features
                )
            out_ep = out_writer.add_episode(merged, task=task)
            total_paths += 1
            total_frames += length
            summary.append(
                {
                    "out_ep": int(out_ep),
                    "worker": worker_dir.name,
                    "episode_id": episode_id,
                    "path_id": int(record.get("path_id", -1)),
                    "seed": int(record.get("seed", -1)),
                    "segments": [int(seg_by_key[key]["lerobot_ep"]) for key in keys],
                    "num_frames": length,
                    "final_reward": float(record.get("final_reward", 0.0)),
                    "task": task,
                }
            )
            print(
                f"[stitch] worker={worker_dir.name} episode={episode_id} "
                f"path={record.get('path_id')} -> out_ep={out_ep} frames={length}",
                flush=True,
            )

    if out_writer is None:
        print("[stitch] nothing to stitch: no complete successful paths found", flush=True)
        return
    out_writer.finalize()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "stitched_summary.json").write_text(
        json.dumps(
            {"episodes": summary, "total_episodes": total_paths, "total_frames": total_frames},
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"[stitch] done: episodes={total_paths} frames={total_frames} -> {args.out_dir}",
        flush=True,
    )

if __name__ == "__main__":
    main()
