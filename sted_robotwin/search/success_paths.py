from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

CAMERA_FEATURE_MAP = {
    "head_camera": "observation.images.cam_high",
    "left_camera": "observation.images.cam_left_wrist",
    "right_camera": "observation.images.cam_right_wrist",
}
STATE_DIM = 14

@dataclass
class SuccessPath:

    segments: list[tuple[int, int]] = field(default_factory=list)
    final_reward: float = 0.0
    depth: int = 0

def collect_tree_index(root: Any) -> dict[int, Any]:
    index: dict[int, Any] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        node_id = int(node.node_id)
        if node_id in index:
            continue
        index[node_id] = node
        for edge in getattr(node, "edges", ()) or ():
            if edge.child is not None:
                stack.append(edge.child)
    return index

def extract_success_paths(root: Any) -> list[SuccessPath]:

    def dfs(
        node: Any,
        trail: list[tuple[int, int]],
        out: list[SuccessPath],
    ) -> None:
        for edge_index, edge in enumerate(getattr(node, "edges", ()) or ()):
            child = edge.child
            if child is None:
                continue
            step = trail + [(int(node.node_id), int(edge_index))]
            if child.terminal and float(child.incoming_reward) > 0.0:
                out.append(
                    SuccessPath(
                        segments=step,
                        final_reward=float(child.incoming_reward),
                        depth=len(step),
                    )
                )
            elif not child.terminal:
                dfs(child, step, out)

    paths: list[SuccessPath] = []
    dfs(root, [], paths)
    return paths

def unique_segment_chunks(
    paths: list[SuccessPath],
    index: dict[int, Any],
) -> dict[tuple[int, int], Any]:
    ordered: dict[tuple[int, int], Any] = {}
    for path in paths:
        for node_id, edge_index in path.segments:
            key = (int(node_id), int(edge_index))
            if key not in ordered:
                node = index[int(node_id)]
                ordered[key] = node.edges[int(edge_index)].candidate.actions
    return ordered

def replay_segment_frames(
    env: Any,
    state: Any,
    chunk: Any,
) -> tuple[dict[str, np.ndarray] | None, bool, bool]:
    if state is None:
        return None, False, False
    try:
        env.set_state(state)
        actions_full = np.asarray(chunk, dtype=np.float32)
        if actions_full.ndim == 1:
            actions_full = actions_full[None]
        images: dict[str, list[np.ndarray]] = {cam: [] for cam in CAMERA_FEATURE_MAP}
        states: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        image_shape: tuple[int, ...] | None = None
        replay_done = False
        replay_success = False
        for t in range(actions_full.shape[0]):
            obs = env.current_observation()
            if image_shape is None:
                image_shape = np.asarray(obs.images["head_camera"]).shape
            for camera_name, feature_name in CAMERA_FEATURE_MAP.items():
                if camera_name not in obs.images:
                    raise KeyError(
                        f"missing camera {camera_name!r}; available: {sorted(obs.images)}"
                    )
                img = np.asarray(obs.images[camera_name])
                if img.shape != image_shape:
                    raise ValueError(f"camera {camera_name} shape {img.shape} != {image_shape}")
                images[camera_name].append(img)
            proprio = np.asarray(obs.proprio, dtype=np.float32).reshape(-1)
            if proprio.shape[0] != STATE_DIM:
                raise ValueError(f"proprio shape {proprio.shape}, expected {(STATE_DIM,)}")
            states.append(proprio)
            actions.append(np.asarray(actions_full[t], dtype=np.float32))
            transition = env.step_chunk(actions_full[t : t + 1])
            if bool(getattr(transition, "done", False)):
                replay_done = True
                replay_success = float(getattr(transition, "reward", 0.0)) > 0.0
                break
        if not states:
            return None, False, False
        frames: dict[str, np.ndarray] = {
            "observation.state": np.stack(states, axis=0),
            "action": np.stack(actions, axis=0),
        }
        for camera_name, feature_name in CAMERA_FEATURE_MAP.items():
            frames[feature_name] = np.stack(images[camera_name], axis=0)
        return frames, replay_done, replay_success
    except Exception as exc:
        print(
            f"[success-paths] segment replay failed ({type(exc).__name__}: {exc}); dropping segment",
            flush=True,
        )
        return None, False, False
