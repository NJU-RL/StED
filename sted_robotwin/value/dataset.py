from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sted_robotwin.data_types import SearchTarget
from sted_robotwin.utils import sanitize_npz_key, stable_hash

class StEDShardWriter:

    def __init__(
        self,
        root: str | Path,
        manifest_name: str = "manifest.jsonl",
        candidate_filter: str = "all",
    ) -> None:
        self.root = Path(root)
        self.arrays_dir = self.root / "arrays"
        self.arrays_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / manifest_name
        self._manifest = self.manifest_path.open("a", encoding="utf-8")
        self.candidate_filter = str(candidate_filter or "all")
        if self.candidate_filter not in {"all", "visited"}:
            raise ValueError("candidate_filter must be either 'all' or 'visited'.")

    def write(
        self,
        target: SearchTarget,
        env_name: str,
        episode_id: int,
        step_index: int,
        outcome: dict[str, Any] | None = None,
        target_mask: Any | None = None,
        extra_arrays: dict[str, Any] | None = None,
    ) -> str | None:
        import numpy as np

        obs = target.observation
        candidates = list(target.candidates)
        q_values = np.asarray(target.q_values, dtype=np.float32)
        visit_counts = np.asarray(target.visit_counts, dtype=np.int64)
        priors = np.asarray(target.priors, dtype=np.float32)
        best_index = int(target.best_index)
        target_mask_array = None if target_mask is None else np.asarray(target_mask, dtype=bool)

        original_num_candidates = len(candidates)
        if self.candidate_filter == "visited":
            keep = visit_counts > 0
            if not np.any(keep):
                return None
            kept_indices = np.flatnonzero(keep)
            candidates = [candidate for candidate, keep_candidate in zip(candidates, keep) if bool(keep_candidate)]
            q_values = q_values[keep]
            visit_counts = visit_counts[keep]
            priors = priors[keep]
            target_mask_array = None if target_mask_array is None else target_mask_array[keep]
            if best_index in set(int(index) for index in kept_indices):
                best_index = int(np.where(kept_indices == best_index)[0][0])
            else:
                best_index = int(np.argmax(visit_counts))

        actions = np.stack([np.asarray(candidate.actions, dtype=np.float32) for candidate in candidates], axis=0)
        metadata = dict(target.metadata)
        if self.candidate_filter != "all":
            metadata["saved_candidate_filter"] = self.candidate_filter
            metadata["original_num_candidates"] = int(original_num_candidates)
            metadata["saved_num_candidates"] = int(len(candidates))
        sample_id = stable_hash(
            [
                env_name,
                obs.task_id,
                episode_id,
                step_index,
                actions.shape,
                float(q_values.sum()),
                int(visit_counts.sum()),
                [candidate.candidate_id for candidate in candidates],
                metadata.get("round_id"),
                metadata.get("selected_index"),
            ],
            length=24,
        )
        npz_name = f"{sample_id}.npz"
        arrays: dict[str, Any] = {
            "actions": actions,
            "mcts_q": q_values,
            "visit_counts": visit_counts,
            "priors": priors,
        }
        if target_mask_array is not None:
            arrays["target_mask"] = target_mask_array
        for name, value in dict(extra_arrays or {}).items():
            arrays[str(name)] = np.asarray(value)
        if obs.proprio is not None:
            arrays["proprio"] = np.asarray(obs.proprio, dtype=np.float32)
        for name, image in obs.images.items():
            arrays[f"image__{sanitize_npz_key(name)}"] = image

        np.savez_compressed(self.arrays_dir / npz_name, **arrays)
        manifest = {
            "sample_id": sample_id,
            "array_path": str(Path("arrays") / npz_name),
            "env": env_name,
            "task_id": obs.task_id,
            "language": obs.language,
            "episode_id": int(episode_id),
            "step_index": int(step_index),
            "best_index": int(best_index),
            "candidate_sources": [candidate.source for candidate in candidates],
            "candidate_ids": [candidate.candidate_id for candidate in candidates],
            "candidate_metadata": [candidate.metadata for candidate in candidates],
            "mcts": metadata,
            "outcome": outcome or {},
            "has_target_mask": target_mask_array is not None,
        }
        self._manifest.write(json.dumps(manifest, ensure_ascii=False, default=_json_default) + "\n")
        self._manifest.flush()
        return sample_id

    def close(self) -> None:
        self._manifest.close()

    def __enter__(self) -> "StEDShardWriter":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

class StEDDataset:

    def __init__(
        self,
        root: str | Path | list[str | Path] | tuple[str | Path, ...],
        manifest_name: str = "manifest.jsonl",
        max_depth: int | None = None,
        candidate_filter: str = "all",
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("StEDDataset requires torch. Install PyTorch in the training environment.") from exc

        self._torch = torch
        if isinstance(root, (list, tuple)):
            root_paths = [Path(item) for item in root]
        else:
            root_paths = [Path(root)]
        if not root_paths:
            raise ValueError("StEDDataset requires at least one dataset root.")
        self.root = root_paths[0]
        self.roots = root_paths
        self.manifest_path = self.root / manifest_name
        self.max_depth = max_depth
        self.candidate_filter = str(candidate_filter or "all")
        if self.candidate_filter not in {"all", "visited"}:
            raise ValueError("candidate_filter must be either 'all' or 'visited'.")
        manifest_paths = []
        for root_path in root_paths:
            manifest_path = root_path / manifest_name
            if manifest_path.exists():
                manifest_paths.append(manifest_path)
            else:
                manifest_paths.extend(sorted(root_path.rglob(manifest_name)))
        if not manifest_paths:
            roots = ", ".join(str(path) for path in root_paths)
            raise FileNotFoundError(f"Could not find {manifest_name!r} under {roots}")
        self.records = []
        for manifest_path in manifest_paths:
            manifest_root = manifest_path.parent
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                record["_manifest_root"] = str(manifest_root)
                if max_depth is not None and _record_depth(record) > max_depth:
                    continue
                self.records.append(record)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import numpy as np

        record = self.records[index]
        manifest_root = Path(record.get("_manifest_root", self.root))
        arrays = np.load(manifest_root / record["array_path"])
        images = {key.replace("image__", "", 1): arrays[key] for key in arrays.files if key.startswith("image__")}
        actions = arrays["actions"]
        mcts_q = arrays["mcts_q"]
        visit_counts = arrays["visit_counts"]
        priors = arrays["priors"]
        target_mask = arrays["target_mask"] if "target_mask" in arrays.files else None
        best_index = int(record.get("best_index", 0))
        if self.candidate_filter == "visited":
            actions, mcts_q, visit_counts, priors, target_mask, best_index = _filter_visited_candidates(
                actions,
                mcts_q,
                visit_counts,
                priors,
                target_mask,
                best_index,
            )
        return {
            "record": record,
            "language": record.get("language", ""),
            "images": images,
            "proprio": arrays["proprio"] if "proprio" in arrays.files else None,
            "actions": actions,
            "mcts_q": mcts_q,
            "visit_counts": visit_counts,
            "priors": priors,
            "target_mask": target_mask,
            "best_index": best_index,
        }

def _record_depth(record: dict[str, Any]) -> int:
    outcome = record.get("outcome") or {}
    mcts = record.get("mcts") or {}
    return int(outcome.get("depth", mcts.get("depth", 0)) or 0)

def _filter_visited_candidates(
    actions: Any,
    mcts_q: Any,
    visit_counts: Any,
    priors: Any,
    target_mask: Any | None,
    best_index: int,
) -> tuple[Any, Any, Any, Any, Any | None, int]:
    import numpy as np

    visits = np.asarray(visit_counts)
    keep = visits > 0
    if not np.any(keep):
        fallback = int(np.clip(best_index, 0, max(len(visits) - 1, 0)))
        keep = np.zeros_like(visits, dtype=bool)
        if keep.size:
            keep[fallback] = True
    kept_indices = np.flatnonzero(keep)
    filtered_target_mask = None if target_mask is None else np.asarray(target_mask)[keep]
    if kept_indices.size == 0:
        new_best_index = 0
    elif int(best_index) in set(int(index) for index in kept_indices):
        new_best_index = int(np.where(kept_indices == int(best_index))[0][0])
    else:
        filtered_visits = np.asarray(visit_counts)[keep]
        new_best_index = int(np.argmax(filtered_visits)) if filtered_visits.size else 0
    return (
        np.asarray(actions)[keep],
        np.asarray(mcts_q)[keep],
        visits[keep],
        np.asarray(priors)[keep],
        filtered_target_mask,
        new_best_index,
    )

def collate_sted(
    batch: list[dict[str, Any]],
    image_names: list[str] | None = None,
    image_size: tuple[int, int] | list[int] | int | None = None,
) -> dict[str, Any]:
    import numpy as np
    import torch

    batch_size = len(batch)
    max_candidates = max(item["actions"].shape[0] for item in batch)
    horizon = max(item["actions"].shape[1] for item in batch)
    action_dim = max(item["actions"].shape[2] for item in batch)

    actions = np.zeros((batch_size, max_candidates, horizon, action_dim), dtype=np.float32)
    q = np.zeros((batch_size, max_candidates), dtype=np.float32)
    visits = np.zeros((batch_size, max_candidates), dtype=np.float32)
    priors = np.zeros((batch_size, max_candidates), dtype=np.float32)
    mask = np.zeros((batch_size, max_candidates), dtype=bool)
    target_mask = np.zeros((batch_size, max_candidates), dtype=bool)

    image_tensors = []
    raw_images = []
    for row, item in enumerate(batch):
        num_candidates, item_horizon, item_dim = item["actions"].shape
        actions[row, :num_candidates, :item_horizon, :item_dim] = item["actions"]
        q[row, :num_candidates] = item["mcts_q"]
        visits[row, :num_candidates] = item["visit_counts"]
        priors[row, :num_candidates] = item["priors"]
        mask[row, :num_candidates] = True
        if item.get("target_mask") is None:
            target_mask[row, :num_candidates] = True
        else:
            item_target_mask = np.asarray(item["target_mask"], dtype=bool).reshape(-1)
            target_mask[row, : min(num_candidates, item_target_mask.shape[0])] = item_target_mask[:num_candidates]

        item_raw_images = _select_raw_images(item["images"], image_names=image_names, image_size=image_size)
        if item_raw_images:
            raw_images.append(item_raw_images[0] if image_names is None else item_raw_images)
            image = item_raw_images[0].astype(np.float32) / 255.0
            image_tensors.append(torch.from_numpy(image).permute(2, 0, 1))
        else:
            raw_image = np.zeros((64, 64, 3), dtype=np.uint8)
            raw_images.append(raw_image)
            image_tensors.append(torch.zeros(3, 64, 64))

    shapes = {tuple(tensor.shape[-2:]) for tensor in image_tensors}
    if len(shapes) > 1:
        import torch.nn.functional as F

        image_tensors = [
            F.interpolate(tensor.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False).squeeze(0)
            for tensor in image_tensors
        ]

    return {
        "actions": torch.from_numpy(actions),
        "mcts_q": torch.from_numpy(q),
        "visit_counts": torch.from_numpy(visits),
        "priors": torch.from_numpy(priors),
        "candidate_mask": torch.from_numpy(mask),
        "target_mask": torch.from_numpy(target_mask),
        "image": torch.stack(image_tensors, dim=0),
        "raw_images": raw_images,
        "languages": [item["language"] for item in batch],
        "records": [item["record"] for item in batch],
    }

def _select_raw_images(
    images: dict[str, Any],
    image_names: list[str] | None = None,
    image_size: tuple[int, int] | list[int] | int | None = None,
) -> list[Any]:
    import numpy as np

    if not images:
        if image_names is not None:
            raise KeyError(f"Missing image(s) {list(image_names)} in StED sample. Available images: []")
        return []
    if image_names is None:
        keys = [sorted(images.keys())[0]]
    else:
        missing = [name for name in image_names if name not in images]
        if missing:
            available = sorted(images.keys())
            raise KeyError(f"Missing image(s) {missing} in StED sample. Available images: {available}")
        keys = list(image_names)
    return [_resize_raw_image(_normalize_raw_image(images[key]), image_size=image_size) for key in keys]

def _normalize_raw_image(image: Any) -> Any:
    import numpy as np

    image = np.asarray(image)
    if image.ndim == 2:
        image = image[..., None]
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    return image[..., :3].astype(np.uint8)

def _resize_raw_image(image: Any, image_size: tuple[int, int] | list[int] | int | None = None) -> Any:
    if image_size is None:
        return image
    import torch
    import torch.nn.functional as F

    if isinstance(image_size, int):
        height = width = int(image_size)
    else:
        height, width = [int(value) for value in image_size]
    tensor = torch.from_numpy(image.astype("float32")).permute(2, 0, 1).unsqueeze(0)
    resized = F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)
    return resized.squeeze(0).permute(1, 2, 0).clamp(0, 255).to(torch.uint8).numpy()

def _json_default(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    except ImportError:
        pass
    return str(value)
