from __future__ import annotations

import glob
import io
import json
import shutil
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image as PILImage

CODEBASE_VERSION = "v3.0"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_DATA_FILE_SIZE_IN_MB = 100

INFO_PATH = "meta/info.json"
STATS_PATH = "meta/stats.json"
TASKS_PATH = "meta/tasks.parquet"
DATA_PATH_TEMPLATE = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
EPISODES_PATH_TEMPLATE = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"

DEFAULT_QUANTILES = [0.01, 0.10, 0.50, 0.90, 0.99]
QUANTILE_KEYS = [f"q{int(q * 100):02d}" for q in DEFAULT_QUANTILES]
NUM_QUANTILE_BINS = 5000

DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
}

class EncodedPngFrames(list[bytes]):
    pass

def _running_quantile_stats(array: np.ndarray) -> dict[str, np.ndarray]:
    batch = array.astype(np.result_type(array.dtype, np.float32), copy=False)
    num_elements, vector_length = batch.shape
    mean = np.mean(batch, axis=0)
    mean_of_squares = np.mean(batch**2, axis=0)
    minimum = np.min(batch, axis=0)
    maximum = np.max(batch, axis=0)

    bin_edges = [
        np.linspace(minimum[i] - 1e-10, maximum[i] + 1e-10, NUM_QUANTILE_BINS + 1)
        for i in range(vector_length)
    ]
    histograms = [np.histogram(batch[:, i], bins=bin_edges[i])[0] for i in range(vector_length)]

    def single_quantile(hist: np.ndarray, edges: np.ndarray, target_count: float) -> float:
        cumsum = np.cumsum(hist)
        idx = int(np.searchsorted(cumsum, target_count))
        idx = max(0, min(idx, len(edges) - 2))
        count_before = float(cumsum[idx - 1]) if idx > 0 else 0.0
        count_in_bin = float(cumsum[idx]) - count_before
        if count_in_bin == 0:
            return float(edges[idx])
        fraction = (target_count - count_before) / count_in_bin
        return float(edges[idx] + fraction * (edges[idx + 1] - edges[idx]))

    stats = {
        "min": minimum,
        "max": maximum,
        "mean": mean,
        "std": np.sqrt(np.maximum(0.0, mean_of_squares - mean**2)),
        "count": np.array([num_elements]),
    }
    for key, q in zip(QUANTILE_KEYS, DEFAULT_QUANTILES):
        target = q * num_elements
        stats[key] = np.array(
            [single_quantile(histograms[i], bin_edges[i], target) for i in range(vector_length)]
        )
    return stats

def auto_downsample_height_width(img: np.ndarray, target_size: int = 150, max_size_threshold: int = 300):
    _, height, width = img.shape
    if max(width, height) < max_size_threshold:
        return img
    downsample_factor = int(width / target_size) if width > height else int(height / target_size)
    return img[:, ::downsample_factor, ::downsample_factor]

def estimate_num_samples(
    dataset_len: int, min_num_samples: int = 100, max_num_samples: int = 10_000, power: float = 0.75
) -> int:
    if dataset_len < min_num_samples:
        min_num_samples = dataset_len
    return max(min_num_samples, min(int(dataset_len**power), max_num_samples))

def _basic_stats(reshaped: np.ndarray, sample_count: int | None = None) -> dict[str, np.ndarray]:
    stats = {
        "min": np.min(reshaped, axis=0),
        "max": np.max(reshaped, axis=0),
        "mean": np.mean(reshaped, axis=0),
        "std": np.std(reshaped, axis=0),
        "count": np.array([reshaped.shape[0] if sample_count is None else sample_count]),
    }
    for key in QUANTILE_KEYS:
        stats[key] = stats["mean"].copy()
    return stats

def _vector_stats(array: np.ndarray) -> dict[str, np.ndarray]:
    reshaped = array if array.ndim == 2 else array.reshape(-1, 1)
    if reshaped.shape[0] < 2:
        return _basic_stats(reshaped)
    return _running_quantile_stats(reshaped)

def _image_stats_single(image_hwc: np.ndarray, frame_count: int) -> dict[str, np.ndarray]:
    img = np.asarray(image_hwc).transpose(2, 0, 1)
    img = auto_downsample_height_width(img)
    channels = img.shape[0]
    reshaped = np.ascontiguousarray(img).transpose(1, 2, 0).reshape(-1, channels)

    if reshaped.shape[0] < 2:
        stats = _basic_stats(reshaped)
    else:
        stats = _running_quantile_stats(reshaped)

    return {
        k: (
            v
            if k == "count"
            else np.squeeze(v.reshape(1, -1, 1, 1), axis=0) / 255.0
        )
        for k, v in stats.items()
    } | {"count": np.array([frame_count])}

def _image_stats(images_hwc: list[np.ndarray]) -> dict[str, np.ndarray]:
    num_samples = estimate_num_samples(len(images_hwc))
    indices = np.round(np.linspace(0, len(images_hwc) - 1, num_samples)).astype(int).tolist()

    stacked = []
    for idx in indices:
        img = np.asarray(images_hwc[idx]).transpose(2, 0, 1)
        stacked.append(auto_downsample_height_width(img))
    array = np.stack(stacked, axis=0)
    batch_size, channels = array.shape[0], array.shape[1]
    reshaped = array.transpose(0, 2, 3, 1).reshape(-1, channels)

    if reshaped.shape[0] < 2:
        stats = _basic_stats(reshaped, sample_count=batch_size)
    else:
        stats = _running_quantile_stats(reshaped)
        stats["count"] = np.array([batch_size])

    return {
        k: (
            v
            if k == "count"
            else np.squeeze(v.reshape(1, -1, 1, 1), axis=0) / 255.0
        )
        for k, v in stats.items()
    }

def _placeholder_image_stats(frame_count: int, channels: int = 3) -> dict[str, np.ndarray]:
    shape = (channels, 1, 1)
    result = {
        "min": np.zeros(shape, dtype=np.float32),
        "max": np.ones(shape, dtype=np.float32),
        "mean": np.full(shape, 0.5, dtype=np.float32),
        "std": np.full(shape, 0.5, dtype=np.float32),
        "count": np.array([frame_count]),
    }
    for key in QUANTILE_KEYS:
        result[key] = result["mean"].copy()
    return result

def _aggregate_feature_stats(stats_ft_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    means = np.stack([s["mean"] for s in stats_ft_list])
    variances = np.stack([s["std"] ** 2 for s in stats_ft_list])
    counts = np.stack([s["count"].astype(np.float64) for s in stats_ft_list])
    total_count = counts.sum(axis=0)

    expanded_counts = counts
    while expanded_counts.ndim < means.ndim:
        expanded_counts = np.expand_dims(expanded_counts, axis=-1)

    total_mean = (means * expanded_counts).sum(axis=0) / total_count
    delta_means = means - total_mean
    total_variance = ((variances + delta_means**2) * expanded_counts).sum(axis=0) / total_count

    aggregated = {
        "min": np.min(np.stack([s["min"] for s in stats_ft_list]), axis=0),
        "max": np.max(np.stack([s["max"] for s in stats_ft_list]), axis=0),
        "mean": total_mean,
        "std": np.sqrt(total_variance),
        "count": total_count.astype(np.int64),
    }
    quantile_keys = [k for k in stats_ft_list[0] if k.startswith("q") and k[1:].isdigit()]
    for q_key in quantile_keys:
        values = np.stack([s[q_key] for s in stats_ft_list])
        aggregated[q_key] = np.min(values, axis=0) if int(q_key[1:]) <= 50 else np.max(values, axis=0)
    return aggregated

def merge_stats(base: dict[str, dict] | None, episode_stats: dict[str, dict]) -> dict[str, dict]:
    if base is None:
        return episode_stats
    merged: dict[str, list] = {}
    for stats in [base, episode_stats]:
        for key, value in stats.items():
            merged.setdefault(key, []).append(value)
    return {key: _aggregate_feature_stats(entries) for key, entries in merged.items()}

def _encode_png(image_hwc: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    PILImage.fromarray(np.ascontiguousarray(image_hwc)).save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()

def _fixed_float32_list(values_flat: np.ndarray, width: int) -> pa.Array:
    value_array = pa.array(np.asarray(values_flat).astype(np.float32).reshape(-1), type=pa.float32())
    return pa.FixedSizeListArray.from_arrays(value_array, width)

class LeRobotV30Writer:

    def __init__(
        self,
        root: str | Path,
        fps: int,
        features: dict[str, dict],
        robot_type: str | None = "aloha",
        chunks_size: int = DEFAULT_CHUNK_SIZE,
        data_files_size_in_mb: int = DEFAULT_DATA_FILE_SIZE_IN_MB,
        compute_image_stats: bool = True,
        compute_vector_quantiles: bool = True,
    ) -> None:
        self.root = Path(root)
        self.fps = int(fps)
        self.chunks_size = int(chunks_size)
        self.data_files_size_in_mb = float(data_files_size_in_mb)
        self.compute_image_stats = bool(compute_image_stats)
        self.compute_vector_quantiles = bool(compute_vector_quantiles)

        self.user_features: OrderedDict[str, dict] = OrderedDict(features)
        self.features: OrderedDict[str, dict] = OrderedDict(self.user_features)
        for key, spec in DEFAULT_FEATURES.items():
            if key not in self.features:
                self.features[key] = dict(spec)

        resumed = (self.root / INFO_PATH).exists()
        if not resumed:
            if self.root.exists():
                shutil.rmtree(self.root)
            self.root.mkdir(parents=True, exist_ok=True)
            self.info = {
                "codebase_version": CODEBASE_VERSION,
                "fps": self.fps,
                "features": {
                    key: {
                        "dtype": spec["dtype"],
                        "shape": list(spec["shape"]),
                        "names": spec.get("names"),
                    }
                    for key, spec in self.features.items()
                },
                "total_episodes": 0,
                "total_frames": 0,
                "total_tasks": 0,
                "chunks_size": self.chunks_size,
                "data_files_size_in_mb": int(self.data_files_size_in_mb),
                "video_files_size_in_mb": 200,
                "data_path": DATA_PATH_TEMPLATE,
                "video_path": None,
                "robot_type": robot_type,
                "splits": {},
            }
            self.tasks_df: pd.DataFrame | None = None
            self.stats: dict[str, dict] | None = None
            self._data_chunk, self._data_file = 0, 0
            self._ep_chunk, self._ep_file = 0, 0
            self._global_frame_index = 0
            self._write_info()
        else:
            self.info = json.loads((self.root / INFO_PATH).read_text(encoding="utf-8"))
            self.info["fps"] = self.fps
            tasks_path = self.root / TASKS_PATH
            self.tasks_df = pd.read_parquet(tasks_path) if tasks_path.exists() else None
            if self.tasks_df is not None:
                self.tasks_df.index.name = "task"
            stats_path = self.root / STATS_PATH
            self.stats = (
                {
                    feature: {stat: np.array(values) for stat, values in entry.items()}
                    for feature, entry in json.loads(stats_path.read_text(encoding="utf-8")).items()
                }
                if stats_path.exists()
                else None
            )
            if self.info["total_episodes"] > 0:
                last = self._load_last_episode_row()
                self._data_chunk, self._data_file = self._next_indices(
                    int(last["data/chunk_index"]), int(last["data/file_index"])
                )
                self._ep_chunk, self._ep_file = self._next_indices(
                    int(last["meta/episodes/chunk_index"]),
                    int(last["meta/episodes/file_index"]),
                )
                self._global_frame_index = int(last["dataset_to_index"])
            else:
                self._data_chunk, self._data_file = 0, 0
                self._ep_chunk, self._ep_file = 0, 0
                self._global_frame_index = 0

        self._pq_writer: pq.ParquetWriter | None = None
        self._ep_writer: pq.ParquetWriter | None = None
        self._latest_data_loc: tuple[int, int] | None = None
        self._latest_ep_loc: tuple[int, int] | None = None
        self._current_file_start_frame = self._global_frame_index
        self._finalized = False

    def _data_path(self, chunk: int, file: int) -> Path:
        return self.root / DATA_PATH_TEMPLATE.format(chunk_index=chunk, file_index=file)

    def _episodes_path(self, chunk: int, file: int) -> Path:
        return self.root / EPISODES_PATH_TEMPLATE.format(chunk_index=chunk, file_index=file)

    def _next_indices(self, chunk: int, file: int) -> tuple[int, int]:
        if file == self.chunks_size - 1:
            return chunk + 1, 0
        return chunk, file + 1

    def _load_last_episode_row(self) -> dict:
        files = sorted(glob.glob(str(self.root / "meta/episodes/chunk-*/*.parquet")))
        if not files:
            raise RuntimeError("resume requested but no episode metadata found")
        table = pq.read_table(files[-1])
        return {name: table.column(name)[-1].as_py() for name in table.column_names}

    @property
    def num_episodes(self) -> int:
        return int(self.info["total_episodes"])

    @property
    def num_frames(self) -> int:
        return int(self.info["total_frames"])

    def get_task_index(self, task: str) -> int:
        if self.tasks_df is None:
            self.tasks_df = pd.DataFrame(
                {"task_index": [0]}, index=pd.Index([task], name="task")
            )
            self.tasks_df.to_parquet(self.root / TASKS_PATH)
            return 0
        if task in self.tasks_df.index:
            return int(self.tasks_df.loc[task, "task_index"])
        index = len(self.tasks_df)
        self.tasks_df.loc[task] = index
        self.tasks_df.to_parquet(self.root / TASKS_PATH)
        return index

    def add_episode(self, frames: dict[str, np.ndarray], task: str) -> int:
        lengths = {
            np.asarray(value).shape[0]
            for key, value in frames.items()
            if self.features[key]["dtype"] != "image"
        }
        if len(lengths) != 1:
            raise ValueError(f"inconsistent frame counts across vector features: {lengths}")
        episode_length = int(lengths.pop())
        episode_index = self.num_episodes

        timestamps = (np.arange(episode_length, dtype=np.float64) / self.fps).astype(np.float32)
        frame_indices = np.arange(episode_length, dtype=np.int64)
        global_indices = np.arange(
            self._global_frame_index, self._global_frame_index + episode_length, dtype=np.int64
        )

        task_index_value = self.get_task_index(task)
        ep_stats: dict[str, dict] = {}
        single_frame_images: dict[str, np.ndarray] = {}
        for key, spec in self.user_features.items():
            raw_value = frames[key]
            if spec["dtype"] == "image" and isinstance(raw_value, EncodedPngFrames):
                if len(raw_value) != episode_length:
                    raise ValueError(
                        f"image feature {key} has {len(raw_value)} encoded frames, expected {episode_length}"
                    )
                if self.compute_image_stats:
                    raise ValueError("EncodedPngFrames requires compute_image_stats=False")
                ep_stats[key] = _placeholder_image_stats(episode_length)
                continue
            array = np.asarray(raw_value)
            if spec["dtype"] == "image":
                if not self.compute_image_stats:
                    ep_stats[key] = _placeholder_image_stats(episode_length, int(array.shape[-1]))
                elif array.ndim == 3:
                    ep_stats[key] = _image_stats_single(array, episode_length)
                    single_frame_images[key] = array
                elif array.ndim == 4:
                    if array.shape[0] != episode_length:
                        raise ValueError(
                            f"image feature {key} has {array.shape[0]} frames, expected {episode_length}"
                        )
                    ep_stats[key] = _image_stats(list(array))
                else:
                    raise ValueError(f"image feature {key} must be (H,W,C) or (L,H,W,C), got {array.shape}")
            else:
                reshaped = array if array.ndim == 2 else array.reshape(-1, 1)
                ep_stats[key] = (
                    _vector_stats(array) if self.compute_vector_quantiles else _basic_stats(reshaped)
                )

        stat_fn = _vector_stats if self.compute_vector_quantiles else lambda x: _basic_stats(
            x if x.ndim == 2 else x.reshape(-1, 1)
        )
        ep_stats["timestamp"] = stat_fn(timestamps)
        ep_stats["frame_index"] = stat_fn(frame_indices)
        ep_stats["episode_index"] = stat_fn(np.full(episode_length, episode_index, dtype=np.int64))
        ep_stats["index"] = stat_fn(global_indices)
        ep_stats["task_index"] = stat_fn(np.full(episode_length, task_index_value, dtype=np.int64))

        columns: OrderedDict[str, pa.Array] = OrderedDict()
        for key, spec in self.features.items():
            if key in self.user_features:
                if spec["dtype"] == "image":
                    raw_value = frames[key]
                    if isinstance(raw_value, EncodedPngFrames):
                        png_frames = list(raw_value)
                    else:
                        image_array = np.asarray(raw_value)
                        if image_array.ndim == 3:
                            png_frames = [_encode_png(image_array)] * episode_length
                        else:
                            png_frames = [
                                _encode_png(image_array[t]) for t in range(image_array.shape[0])
                            ]
                            if len(png_frames) != episode_length:
                                raise ValueError(
                                    f"image feature {key} has {len(png_frames)} frames, "
                                    f"expected {episode_length}"
                                )
                    columns[key] = pa.StructArray.from_arrays(
                        [
                            pa.array(png_frames, type=pa.binary()),
                            pa.array(
                                [f"frame-{episode_index:06d}.png"] * episode_length,
                                type=pa.string(),
                            ),
                        ],
                        names=["bytes", "path"],
                    )
                else:
                    columns[key] = _fixed_float32_list(frames[key], int(spec["shape"][0]))
            elif key == "timestamp":
                columns[key] = pa.array(timestamps, type=pa.float32())
            elif key == "frame_index":
                columns[key] = pa.array(frame_indices, type=pa.int64())
            elif key == "episode_index":
                columns[key] = pa.array(
                    np.full(episode_length, episode_index, dtype=np.int64), type=pa.int64()
                )
            elif key == "index":
                columns[key] = pa.array(global_indices, type=pa.int64())
            elif key == "task_index":
                columns[key] = pa.array(
                    np.full(episode_length, task_index_value, dtype=np.int64), type=pa.int64()
                )
            else:
                raise KeyError(key)

        schema = pa.schema([pa.field(name, columns[name].type) for name in self.features])
        table = pa.Table.from_arrays(list(columns.values()), schema=schema)

        if self._latest_data_loc is None:
            data_chunk, data_file = self._data_chunk, self._data_file
            self._current_file_start_frame = self._global_frame_index
        else:
            data_chunk, data_file = self._latest_data_loc
            latest_path = self._data_path(data_chunk, data_file)
            latest_size_mb = (
                latest_path.stat().st_size / (1024**2) if latest_path.exists() else 0.0
            )
            frames_in_file = max(1, self._global_frame_index - self._current_file_start_frame)
            projected = latest_size_mb + (latest_size_mb / frames_in_file) * episode_length
            if latest_size_mb > 0 and projected >= self.data_files_size_in_mb:
                data_chunk, data_file = self._next_indices(data_chunk, data_file)
                self._close_data_writer()
                self._current_file_start_frame = self._global_frame_index

        data_path = self._data_path(data_chunk, data_file)
        if self._pq_writer is None:
            if data_path.exists():
                data_chunk, data_file = self._next_indices(data_chunk, data_file)
                data_path = self._data_path(data_chunk, data_file)
            data_path.parent.mkdir(parents=True, exist_ok=True)
            self._pq_writer = pq.ParquetWriter(
                str(data_path), schema, compression="snappy", use_dictionary=True
            )
        self._pq_writer.write_table(table)
        self._latest_data_loc = (data_chunk, data_file)
        self._data_chunk, self._data_file = data_chunk, data_file

        episode_row: OrderedDict[str, object] = OrderedDict()
        episode_row["episode_index"] = episode_index
        episode_row["tasks"] = [task]
        episode_row["length"] = episode_length
        episode_row["data/chunk_index"] = data_chunk
        episode_row["data/file_index"] = data_file
        episode_row["dataset_from_index"] = int(self._global_frame_index)
        episode_row["dataset_to_index"] = int(self._global_frame_index + episode_length)
        for key in self.features:
            for stat_name, value in ep_stats[key].items():
                episode_row[f"stats/{key}/{stat_name}"] = np.asarray(value).tolist()

        if self._latest_ep_loc is None:
            ep_chunk, ep_file = self._ep_chunk, self._ep_file
        else:
            ep_chunk, ep_file = self._latest_ep_loc
            ep_path = self._episodes_path(ep_chunk, ep_file)
            ep_size_mb = ep_path.stat().st_size / (1024**2) if ep_path.exists() else 0.0
            avg_per_ep = ep_size_mb / max(1, self.num_episodes)
            if ep_size_mb > 0 and ep_size_mb + avg_per_ep >= self.data_files_size_in_mb:
                ep_chunk, ep_file = self._next_indices(ep_chunk, ep_file)
                self._close_ep_writer()

        ep_path = self._episodes_path(ep_chunk, ep_file)
        episode_row["meta/episodes/chunk_index"] = ep_chunk
        episode_row["meta/episodes/file_index"] = ep_file
        if self._ep_writer is None:
            if ep_path.exists():
                ep_chunk, ep_file = self._next_indices(ep_chunk, ep_file)
                ep_path = self._episodes_path(ep_chunk, ep_file)
            ep_path.parent.mkdir(parents=True, exist_ok=True)
            ep_schema = pa.schema(_infer_episode_schema(episode_row))
            self._ep_writer = pq.ParquetWriter(
                str(ep_path), ep_schema, compression="snappy", use_dictionary=True
            )
        arrays = []
        for field in self._ep_writer.schema:
            arrays.append(pa.array([episode_row[field.name]], type=field.type))
        self._ep_writer.write_table(
            pa.Table.from_arrays(arrays, schema=self._ep_writer.schema)
        )
        self._latest_ep_loc = (ep_chunk, ep_file)
        self._ep_chunk, self._ep_file = ep_chunk, ep_file

        self.info["total_episodes"] = episode_index + 1
        self.info["total_frames"] = int(self._global_frame_index + episode_length)
        self.info["total_tasks"] = 0 if self.tasks_df is None else len(self.tasks_df)
        self.info["splits"] = {"train": f"0:{self.info['total_episodes']}"}
        self._write_info()

        self.stats = merge_stats(self.stats, ep_stats)
        serialized = {
            feature: {stat: np.asarray(value).tolist() for stat, value in entry.items()}
            for feature, entry in self.stats.items()
        }
        (self.root / STATS_PATH).write_text(json.dumps(serialized, indent=4))

        self._global_frame_index += episode_length

        self._close_data_writer()
        self._data_chunk, self._data_file = self._next_indices(self._data_chunk, self._data_file)
        self._latest_data_loc = None
        self._close_ep_writer()
        self._ep_chunk, self._ep_file = self._next_indices(self._ep_chunk, self._ep_file)
        self._latest_ep_loc = None
        return episode_index

    def finalize(self) -> None:
        if self._finalized:
            return
        self._close_data_writer()
        self._close_ep_writer()
        self._finalized = True

    def __enter__(self) -> "LeRobotV30Writer":
        return self

    def __exit__(self, *_: object) -> None:
        self.finalize()

    def _close_data_writer(self) -> None:
        if self._pq_writer is not None:
            self._pq_writer.close()
            self._pq_writer = None

    def _close_ep_writer(self) -> None:
        if self._ep_writer is not None:
            self._ep_writer.close()
            self._ep_writer = None

    def _write_info(self) -> None:
        path = self.root / INFO_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.info, indent=4))

def _infer_episode_schema(row: OrderedDict) -> list[pa.Field]:
    fields: list[pa.Field] = []
    for key, value in row.items():
        if isinstance(value, (bool, np.bool_)):
            fields.append(pa.field(key, pa.bool_()))
        elif isinstance(value, int):
            fields.append(pa.field(key, pa.int64()))
        elif isinstance(value, float):
            fields.append(pa.field(key, pa.float64()))
        elif isinstance(value, str):
            fields.append(pa.field(key, pa.string()))
        elif isinstance(value, list):
            array = np.asarray(value)
            base = pa.from_numpy_dtype(array.dtype)
            for _ in range(array.ndim):
                base = pa.list_(base)
            fields.append(pa.field(key, base))
        else:
            raise TypeError(f"unsupported episode metadata type for {key}: {type(value)}")
    return fields
