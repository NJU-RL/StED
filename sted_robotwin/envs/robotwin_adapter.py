from __future__ import annotations

import copy
import importlib
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sted_robotwin.data_types import Observation, Transition

from .base import EnvAdapter, ReplaySnapshot

@dataclass
class RoboTwinEnvConfig:
    robotwin_root: str = "RoboTwin"
    task_name: str = "pick_dual_bottles"
    task_config: str = "demo_clean"
    instruction_type: str = "seen"
    instruction: str | None = None
    instruction_suffix: str | None = None
    seed: int = 0
    episode_index: int = 0
    action_type: str = "qpos"
    state_mode: str = "auto"
    replay_reset_clear_cache: bool = False
    args_overrides: dict[str, Any] = field(default_factory=dict)

@dataclass
class RoboTwinState:

    seed: int
    sim_state: dict[str, Any] | None
    action_history: list[Any] = field(default_factory=list)
    step_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

class RoboTwinEnvAdapter(EnvAdapter):

    name = "robotwin"
    _SCENE_STATE_APIS = (
        ("pack", "unpack"),
        ("get_state", "set_state"),
        ("get_sim_state", "set_sim_state"),
    )
    _TASK_RUNTIME_ATTRS = (
        "FRAME_IDX",
        "take_action_cnt",
        "eval_success",
        "plan_success",
        "left_cnt",
        "right_cnt",
        "stage_success_tag",
        "fix_gripper",
        "step_lim",
        "need_plan",
        "world_pcd",
    )
    _DRIVE_TARGET_GETTERS = {
        "drive_target": ("get_drive_target", "set_drive_target"),
        "drive_velocity_target": ("get_drive_velocity_target", "set_drive_velocity_target"),
    }
    _VELOCITY_GETTERS = {
        "linear_velocity": ("get_linear_velocity", "set_linear_velocity"),
        "angular_velocity": ("get_angular_velocity", "set_angular_velocity"),
        "velocity": ("get_velocity", "set_velocity"),
    }

    def __init__(self, config: RoboTwinEnvConfig) -> None:
        self.config = config
        self.root = Path(config.robotwin_root).resolve()
        sys.path.insert(0, str(self.root))
        sys.path.insert(0, str(self.root / "script"))
        sys.path.insert(0, str(self.root / "description" / "utils"))

        try:
            import yaml
        except ImportError as exc:
            raise ImportError("RoboTwin adapter requires PyYAML because RoboTwin task configs are YAML.") from exc

        self.yaml = yaml
        self.env = None
        self._args = self._load_task_args()
        self._seed = int(config.seed)
        self._history: list[Any] = []
        self._obs: Observation | None = None
        self._raw_obs = None
        self._reported_state_kinds: set[str] = set()
        self._video_process = None
        self._reset_count = 0
        self._clear_cache_next_close = False
        self._observation_record_interval = 0
        self._recorded_observations: list[tuple[int, Observation]] = []

    def configure_observation_recording(self, interval: int) -> None:
        if interval < 0:
            raise ValueError("observation recording interval must be non-negative")
        self._observation_record_interval = int(interval)
        self._recorded_observations = []

    def recorded_observations(self) -> list[tuple[int, Observation]]:
        return self._recorded_observations

    def _record_observation(self, obs: Observation) -> None:
        if not self._observation_record_interval:
            return
        step = int(obs.step_index)
        if self._recorded_observations and self._recorded_observations[-1][0] == step:
            return
        import numpy as np

        frozen = Observation(
            images={
                key: np.asarray(obs.images[key], dtype=np.uint8).copy()
                for key in ("head_camera", "left_camera", "right_camera")
            },
            language=obs.language,
            proprio=None if obs.proprio is None else np.asarray(obs.proprio, dtype=np.float32).copy(),
            step_index=step,
            task_id=obs.task_id,
            metadata=dict(obs.metadata),
        )
        self._recorded_observations.append((step, frozen))

    def reset(self, seed: int | None = None) -> Observation:
        clear_cache_freq = int(self._args.get("clear_cache_freq", 0) or 0)
        self._clear_cache_next_close = bool(
            self.config.replay_reset_clear_cache
            or (clear_cache_freq > 0 and self._reset_count > 0 and self._reset_count % clear_cache_freq == 0)
        )
        self._reset_count += 1
        self._seed = int(self.config.seed if seed is None else seed)
        self._history = []
        self._setup_episode(self._seed)
        self._recorded_observations = []
        self._record_observation(self.current_observation())
        return self.current_observation()

    def current_observation(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("RoboTwin env has not been reset.")
        return self._obs

    def step_chunk(self, actions: Any) -> Transition:
        import numpy as np

        chunk = np.asarray(actions, dtype=np.float32)
        if chunk.ndim == 1:
            chunk = chunk[None]
        reward = 0.0
        done = False
        for action in chunk:
            self.env.take_action(action, action_type=self.config.action_type)
            done = bool(getattr(self.env, "eval_success", False)) or (
                getattr(self.env, "step_lim", None) is not None
                and int(self.env.take_action_cnt) >= int(self.env.step_lim)
            )
            reward = 1.0 if bool(getattr(self.env, "eval_success", False)) else 0.0
            if self._observation_record_interval and int(self.env.take_action_cnt) % self._observation_record_interval == 0:
                self._record_observation(self._refresh_observation())
            if done:
                break

        self._history.append(chunk.copy())
        if (
            self._observation_record_interval
            and self._recorded_observations
            and self._recorded_observations[-1][0] == int(self.env.take_action_cnt)
        ):
            obs = self.current_observation()
        else:
            obs = self._refresh_observation()
        self._record_observation(obs)
        return Transition(obs, reward, done, {"eval_success": bool(getattr(self.env, "eval_success", False))})

    def get_state(self) -> RoboTwinState | ReplaySnapshot:
        replay_state = self._make_replay_snapshot()
        state_mode = self.config.state_mode.lower()
        if state_mode == "replay":
            self._report_state_kind("replay_config")
            return replay_state

        try:
            sim_state = self._capture_direct_state()
        except Exception as exc:
            if state_mode == "direct":
                raise RuntimeError("RoboTwin direct state capture failed.") from exc
            self._report_state_kind(f"replay_capture_error:{type(exc).__name__}")
            return replay_state

        if sim_state is None:
            if state_mode == "direct":
                raise NotImplementedError("RoboTwin direct state capture is not available in this environment.")
            self._report_state_kind("replay_no_direct_state")
            return replay_state

        self._report_state_kind(str(sim_state.get("kind", "direct_unknown")))
        return RoboTwinState(
            seed=int(self._seed),
            action_history=[copy.deepcopy(chunk) for chunk in self._history],
            step_index=int(getattr(self.env, "take_action_cnt", len(self._history))),
            sim_state=sim_state,
            metadata={
                "task_name": self.config.task_name,
                "state_kind": sim_state.get("kind"),
            },
        )

    def set_state(self, state: RoboTwinState | ReplaySnapshot, *, refresh: bool = True) -> Observation:
        if isinstance(state, RoboTwinState) and state.sim_state is not None:
            self._seed = int(state.seed)
            self._history = [copy.deepcopy(chunk) for chunk in state.action_history]
            try:
                self._restore_direct_state(state.sim_state)
            except Exception as exc:
                if self.config.state_mode.lower() == "auto":
                    return self._restore_replay_snapshot(
                        ReplaySnapshot(
                            seed=int(state.seed),
                            action_history=[copy.deepcopy(chunk) for chunk in state.action_history],
                            step_index=int(state.step_index),
                            metadata=copy.deepcopy(state.metadata),
                        )
                    )
                raise RuntimeError("RoboTwin direct state restore failed.") from exc
            if not refresh:
                if self._obs is None:
                    return self._refresh_observation()
                return self._obs
            return self._refresh_observation()

        return self._restore_replay_snapshot(state)

    def _report_state_kind(self, kind: str) -> None:
        if kind in self._reported_state_kinds:
            return
        self._reported_state_kinds.add(kind)
        print(
            f"[robotwin-state] task={self.config.task_name} state_mode={self.config.state_mode} state_kind={kind}",
            flush=True,
        )

    def _make_replay_snapshot(self) -> ReplaySnapshot:
        return ReplaySnapshot(
            seed=int(self._seed),
            action_history=[copy.deepcopy(chunk) for chunk in self._history],
            step_index=len(self._history),
            metadata={"task_name": self.config.task_name},
        )

    def _restore_replay_snapshot(self, state: ReplaySnapshot) -> Observation:
        self._seed = int(state.seed)
        self._history = []
        self._setup_episode(self._seed)
        for chunk in state.action_history:
            self.step_chunk(chunk)
        self._history = [copy.deepcopy(chunk) for chunk in state.action_history]
        return self.current_observation()

    def _capture_direct_state(self) -> dict[str, Any] | None:
        if self.env is None:
            raise RuntimeError("RoboTwin env has not been reset.")

        task_state = self._capture_task_runtime_state()
        robot_state = self._capture_robot_runtime_state()
        rng_state = self._capture_rng_state()

        scene_state = self._capture_scene_api_state()
        if scene_state is not None:
            return {
                "kind": "scene_api",
                "scene_state": scene_state,
                "articulation_state": [
                    self._capture_articulation_state(articulation)
                    for articulation in self._iter_articulation_objects()
                ],
                "task_state": task_state,
                "robot_state": robot_state,
                "rng_state": rng_state,
            }

        physics_state = self._capture_manual_physics_state()
        if not physics_state["actors"] and not physics_state["articulations"]:
            return None
        return {
            "kind": "manual_physics",
            "physics_state": physics_state,
            "task_state": task_state,
            "robot_state": robot_state,
            "rng_state": rng_state,
        }

    def _restore_direct_state(self, state: dict[str, Any]) -> None:
        kind = state.get("kind")
        if kind == "scene_api":
            self._restore_scene_api_state(state["scene_state"])
            for articulation_state in state.get("articulation_state", []):
                self._restore_articulation_state(articulation_state)
        elif kind == "manual_physics":
            self._restore_manual_physics_state(state["physics_state"])
        else:
            raise ValueError(f"Unsupported RoboTwin state kind: {kind!r}")

        self._restore_task_runtime_state(state.get("task_state", {}))
        self._restore_robot_runtime_state(state.get("robot_state", {}))
        self._restore_rng_state(state.get("rng_state", {}))

    def _capture_scene_api_state(self) -> dict[str, Any] | None:
        scene = getattr(self.env, "scene", None)
        if scene is None:
            return None
        for getter_name, setter_name in self._SCENE_STATE_APIS:
            getter = getattr(scene, getter_name, None)
            setter = getattr(scene, setter_name, None)
            if not callable(getter) or not callable(setter):
                continue
            try:
                payload = getter()
            except Exception:
                continue
            return {
                "getter": getter_name,
                "setter": setter_name,
                "payload": self._copy_state_value(payload),
            }
        return None

    def _restore_scene_api_state(self, state: dict[str, Any]) -> None:
        scene = getattr(self.env, "scene", None)
        if scene is None:
            raise RuntimeError("RoboTwin scene is not available for state restore.")
        setter = getattr(scene, state["setter"], None)
        if not callable(setter):
            raise RuntimeError(f"RoboTwin scene restore API {state['setter']!r} is not available.")
        setter(state["payload"])

    def _capture_manual_physics_state(self) -> dict[str, Any]:
        actors = [self._capture_rigid_actor_state(actor) for actor in self._iter_scene_actors()]
        articulations = [
            self._capture_articulation_state(articulation)
            for articulation in self._iter_articulation_objects()
        ]
        return {"actors": actors, "articulations": articulations}

    def _restore_manual_physics_state(self, state: dict[str, Any]) -> None:
        for actor_state in state.get("actors", []):
            self._restore_rigid_actor_state(actor_state)
        for articulation_state in state.get("articulations", []):
            self._restore_articulation_state(articulation_state)

    def _iter_scene_actors(self):
        scene = getattr(self.env, "scene", None)
        get_all_actors = getattr(scene, "get_all_actors", None)
        if not callable(get_all_actors):
            return
        seen: set[int] = set()
        for actor in get_all_actors():
            if actor is None or id(actor) in seen:
                continue
            seen.add(id(actor))
            yield actor

    def _iter_articulation_objects(self):
        seen: set[int] = set()

        def maybe_yield(obj):
            if obj is None:
                return
            obj = getattr(obj, "actor", obj)
            if not self._looks_like_articulation(obj) or id(obj) in seen:
                return
            seen.add(id(obj))
            yield obj

        scene = getattr(self.env, "scene", None)
        for method_name in ("get_all_articulations", "get_articulations"):
            method = getattr(scene, method_name, None)
            if callable(method):
                try:
                    for articulation in method():
                        yield from maybe_yield(articulation)
                except Exception:
                    pass

        robot = getattr(self.env, "robot", None)
        for attr in ("left_entity", "right_entity", "_entity"):
            yield from maybe_yield(getattr(robot, attr, None))

        for value in getattr(self.env, "__dict__", {}).values():
            for candidate in self._flatten_task_value(value):
                yield from maybe_yield(candidate)

    def _flatten_task_value(self, value: Any):
        if isinstance(value, dict):
            for item in value.values():
                yield from self._flatten_task_value(item)
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                yield from self._flatten_task_value(item)
            return
        yield value

    def _looks_like_articulation(self, obj: Any) -> bool:
        return callable(getattr(obj, "get_qpos", None)) and callable(getattr(obj, "set_qpos", None))

    def _capture_rigid_actor_state(self, actor: Any) -> dict[str, Any]:
        actor_state = {
            "object": actor,
            "name": self._safe_get_name(actor),
            "pose": self._capture_pose(actor),
            "velocities": self._capture_velocity_state(actor),
            "components": [],
        }
        get_components = getattr(actor, "get_components", None)
        if callable(get_components):
            for component in get_components():
                velocities = self._capture_velocity_state(component)
                if velocities:
                    actor_state["components"].append({"object": component, "velocities": velocities})
        return actor_state

    def _restore_rigid_actor_state(self, state: dict[str, Any]) -> None:
        actor = state["object"]
        self._restore_pose(actor, state.get("pose"))
        self._restore_velocity_state(actor, state.get("velocities", {}))
        for component_state in state.get("components", []):
            self._restore_velocity_state(component_state["object"], component_state.get("velocities", {}))

    def _capture_articulation_state(self, articulation: Any) -> dict[str, Any]:
        articulation_state = {
            "object": articulation,
            "name": self._safe_get_name(articulation),
            "pose": self._capture_pose(articulation),
            "qpos": self._call_and_copy(articulation, "get_qpos"),
            "qvel": self._call_and_copy(articulation, "get_qvel"),
            "qacc": self._call_and_copy(articulation, "get_qacc"),
            "velocities": self._capture_velocity_state(articulation),
            "joints": [],
        }
        joints = self._get_articulation_joints(articulation)
        for joint in joints:
            joint_state = {"object": joint, "name": self._safe_get_name(joint)}
            for key, (getter_name, _) in self._DRIVE_TARGET_GETTERS.items():
                value = self._call_and_copy(joint, getter_name)
                if value is not None:
                    joint_state[key] = self._normalize_drive_value(value)
            articulation_state["joints"].append(joint_state)
        return articulation_state

    def _restore_articulation_state(self, state: dict[str, Any]) -> None:
        articulation = state["object"]
        self._restore_pose(articulation, state.get("pose"))
        self._call_setter(articulation, "set_qpos", state.get("qpos"))
        self._call_setter(articulation, "set_qvel", state.get("qvel"))
        self._call_setter(articulation, "set_qacc", state.get("qacc"))
        self._restore_velocity_state(articulation, state.get("velocities", {}))
        for joint_state in state.get("joints", []):
            joint = joint_state["object"]
            for key, (_, setter_name) in self._DRIVE_TARGET_GETTERS.items():
                if key in joint_state:
                    self._call_setter(joint, setter_name, joint_state[key])

    def _get_articulation_joints(self, articulation: Any) -> list[Any]:
        for method_name in ("get_active_joints", "get_joints"):
            method = getattr(articulation, method_name, None)
            if callable(method):
                try:
                    return list(method())
                except Exception:
                    continue
        return []

    def _capture_task_runtime_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for attr in self._TASK_RUNTIME_ATTRS:
            if hasattr(self.env, attr):
                state[attr] = self._copy_state_value(getattr(self.env, attr))
        return state

    def _restore_task_runtime_state(self, state: dict[str, Any]) -> None:
        for attr, value in state.items():
            setattr(self.env, attr, self._copy_state_value(value))

    def _capture_robot_runtime_state(self) -> dict[str, Any]:
        robot = getattr(self.env, "robot", None)
        if robot is None:
            return {}
        state = {}
        for attr in ("left_gripper_val", "right_gripper_val", "left_js", "right_js"):
            if hasattr(robot, attr):
                state[attr] = self._copy_state_value(getattr(robot, attr))
        return state

    def _restore_robot_runtime_state(self, state: dict[str, Any]) -> None:
        robot = getattr(self.env, "robot", None)
        if robot is None:
            return
        for attr, value in state.items():
            setattr(robot, attr, self._copy_state_value(value))

    def _capture_rng_state(self) -> dict[str, Any]:
        import random
        import numpy as np

        state: dict[str, Any] = {
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        }
        torch = sys.modules.get("torch")
        if torch is not None:
            try:
                state["torch"] = torch.random.get_rng_state()
            except Exception:
                pass
        return state

    def _restore_rng_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        import random
        import numpy as np

        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "python" in state:
            random.setstate(state["python"])
        torch = sys.modules.get("torch")
        if torch is not None and "torch" in state:
            try:
                torch.random.set_rng_state(state["torch"])
            except Exception:
                pass

    def _capture_pose(self, obj: Any) -> dict[str, Any] | None:
        get_pose = getattr(obj, "get_pose", None)
        if not callable(get_pose):
            get_pose = getattr(obj, "get_root_pose", None)
        if not callable(get_pose):
            return None
        try:
            pose = get_pose()
        except Exception:
            return None
        return self._pose_to_state(pose)

    def _restore_pose(self, obj: Any, pose_state: dict[str, Any] | None) -> None:
        if pose_state is None:
            return
        pose = self._state_to_pose(pose_state)
        for setter_name in ("set_pose", "set_root_pose"):
            setter = getattr(obj, setter_name, None)
            if callable(setter):
                setter(pose)
                return

    def _pose_to_state(self, pose: Any) -> dict[str, Any]:
        import numpy as np

        return {
            "p": np.asarray(pose.p, dtype=np.float64).copy(),
            "q": np.asarray(pose.q, dtype=np.float64).copy(),
        }

    def _state_to_pose(self, state: dict[str, Any]) -> Any:
        try:
            import sapien.core as sapien
        except ImportError:
            import sapien

        return sapien.Pose(state["p"], state["q"])

    def _capture_velocity_state(self, obj: Any) -> dict[str, Any]:
        state = {}
        for key, (getter_name, _) in self._VELOCITY_GETTERS.items():
            value = self._call_and_copy(obj, getter_name)
            if value is not None:
                state[key] = value
        return state

    def _restore_velocity_state(self, obj: Any, state: dict[str, Any]) -> None:
        for key, (_, setter_name) in self._VELOCITY_GETTERS.items():
            if key in state:
                self._call_setter(obj, setter_name, state[key])

    def _call_and_copy(self, obj: Any, method_name: str) -> Any:
        method = getattr(obj, method_name, None)
        if not callable(method):
            return None
        try:
            return self._copy_state_value(method())
        except Exception:
            return None

    def _call_setter(self, obj: Any, method_name: str, value: Any) -> None:
        if value is None:
            return
        setter = getattr(obj, method_name, None)
        if callable(setter):
            setter(self._copy_state_value(value))

    def _copy_state_value(self, value: Any) -> Any:
        try:
            import numpy as np

            if isinstance(value, np.ndarray):
                return value.copy()
        except Exception:
            pass
        try:
            return copy.deepcopy(value)
        except Exception:
            return value

    def _normalize_drive_value(self, value: Any) -> Any:
        try:
            import numpy as np

            array = np.asarray(value)
            if array.shape == (1,):
                return float(array[0])
        except Exception:
            pass
        return value

    def _safe_get_name(self, obj: Any) -> str | None:
        get_name = getattr(obj, "get_name", None)
        if not callable(get_name):
            return None
        try:
            return str(get_name())
        except Exception:
            return None

    def _refresh_observation(self) -> Observation:
        self._raw_obs = self.env.get_obs()
        self._obs = self._convert_obs(self._raw_obs)
        return self._obs

    def close(self) -> None:
        if self.env is not None:
            self._stop_eval_video()
            try:
                self.env.close_env(
                    clear_cache=bool(
                        self.config.replay_reset_clear_cache or self._clear_cache_next_close
                    )
                )
            except AttributeError:
                self.env.close()
            self.env = None
            self._clear_cache_next_close = False

    def _setup_episode(self, seed: int) -> None:
        with self._robotwin_cwd():
            self.close()
            is_piperx = (self.root / "env_cfg" / "task_config").is_dir()
            if is_piperx:
                self._install_piperx_mplib_planner()
            env_module = importlib.import_module(f"envs.{self.config.task_name}")
            env_cls = getattr(env_module, self.config.task_name)
            args = copy.deepcopy(self._args)
            args["eval_mode"] = True
            args["render_freq"] = int(self.config.args_overrides.get("render_freq", 0) or 0)

            episode_info: dict[str, Any] | None = None
            if not self.config.instruction and not is_piperx:
                demo_env = env_cls()
                try:
                    print(
                        f"[robotwin-reset] task={self.config.task_name} seed={seed} "
                        "play_once_start",
                        flush=True,
                    )
                    demo_env.setup_demo(now_ep_num=self.config.episode_index, seed=seed, is_test=True, **args)
                    demo_info = demo_env.play_once()
                    print(
                        f"[robotwin-reset] task={self.config.task_name} seed={seed} "
                        "play_once_done",
                        flush=True,
                    )
                    episode_info = demo_info.get("info") if demo_info else None
                except Exception:
                    episode_info = None
                finally:
                    try:
                        demo_env.close_env()
                    except AttributeError:
                        demo_env.close()

            print(
                f"[robotwin-reset] task={self.config.task_name} seed={seed} "
                "setup_demo_start",
                flush=True,
            )
            self.env = env_cls()
            self.env.setup_demo(now_ep_num=self.config.episode_index, seed=seed, is_test=True, **args)
            if "eval_step_limit" in self.config.args_overrides:
                self.env.step_lim = int(self.config.args_overrides["eval_step_limit"])
            print(
                f"[robotwin-reset] task={self.config.task_name} seed={seed} "
                "setup_demo_done",
                flush=True,
            )
            if self.config.instruction:
                instruction = self.config.instruction
            elif is_piperx:
                instruction = self._resolve_piperx_instruction()
            else:
                instruction = self._resolve_instruction(args, episode_info=episode_info)
            suffix = str(self.config.instruction_suffix or "").strip()
            if suffix and suffix not in instruction:
                instruction = f"{instruction}; {suffix}"
            self.env.set_instruction(instruction=instruction)
            self._start_eval_video(args, seed)
            self._raw_obs = self.env.get_obs()
            self._obs = self._convert_obs(self._raw_obs)

    def _start_eval_video(self, args: dict[str, Any], seed: int) -> None:
        if not args.get("eval_video_log"):
            return
        video_dir = args.get("eval_video_save_dir")
        if not video_dir:
            return
        video_dir = Path(video_dir)
        video_dir.mkdir(parents=True, exist_ok=True)
        video_size = f"{int(args['head_camera_w'])}x{int(args['head_camera_h'])}"
        episode_id = int(seed) - 100000 if int(seed) >= 100000 else int(seed)
        output_path = video_dir / f"episode{episode_id}.mp4"
        framerate = str(int(args.get("eval_video_framerate", 10) or 10))
        ffmpeg = subprocess.Popen(
            [
                self._ffmpeg_binary(),
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                video_size,
                "-framerate",
                framerate,
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                "-vcodec",
                "libx264",
                "-crf",
                "23",
                str(output_path),
            ],
            stdin=subprocess.PIPE,
        )
        self.env._set_eval_video_ffmpeg(ffmpeg)
        self._video_process = ffmpeg

    def _ffmpeg_binary(self) -> str:
        configured = os.environ.get("ROBOTWIN_FFMPEG")
        if configured:
            return configured
        discovered = shutil.which("ffmpeg")
        if discovered:
            return discovered
        raise FileNotFoundError("ffmpeg not found; set ROBOTWIN_FFMPEG to an ffmpeg binary.")

    def _stop_eval_video(self) -> None:
        if self._video_process is None:
            return
        try:
            self.env._del_eval_video_ffmpeg()
        finally:
            self._video_process = None

    def _load_task_args(self) -> dict[str, Any]:
        with self._robotwin_cwd():
            return self._load_task_args_impl()

    def _load_task_args_impl(self) -> dict[str, Any]:
        config_path = self.root / "task_config" / f"{self.config.task_config}.yml"
        if not config_path.is_file():
            config_path = self.root / "env_cfg" / "task_config" / f"{self.config.task_config}.yml"
        with config_path.open("r", encoding="utf-8") as f:
            args = self.yaml.safe_load(f)
        args["task_name"] = self.config.task_name
        args["task_config"] = self.config.task_config
        args["ckpt_setting"] = "sted_robotwin"
        args.update(self.config.args_overrides)
        self._resolve_embodiment_and_camera_args(args)
        args.setdefault("eval_video_log", False)
        args.setdefault("collect_data", False)
        args.setdefault("save_freq", None)
        return args

    def _install_piperx_mplib_planner(self) -> None:
        os.environ["ROBOTWIN_SKIP_CUROBO_IMPORT"] = "1"
        import sapien
        from envs.robot.planner import MplibPlanner
        from envs.robot.robot import Robot

        def create_cuda_scene(engine, config=None):
            if config is None:
                config = sapien.SceneConfig()
            sapien.physx.set_scene_config(config)
            return sapien.Scene([
                sapien.physx.PhysxCpuSystem(),
                sapien.render.RenderSystem("cuda:0"),
            ])

        sapien.Engine.create_scene = create_cuda_scene

        if getattr(Robot, "_sted_piperx_mplib_planner", False):
            return

        def set_joint_policy_planners(robot, scene=None):
            robot.communication_flag = False
            for arm in ("left", "right"):
                planner = MplibPlanner(
                    getattr(robot, f"{arm}_urdf_path"),
                    getattr(robot, f"{arm}_srdf_path"),
                    getattr(robot, f"{arm}_move_group"),
                    getattr(robot, f"{arm}_entity_origion_pose"),
                    getattr(robot, f"{arm}_entity"),
                    getattr(robot, f"{arm}_planner_type"),
                    scene,
                )
                setattr(robot, f"{arm}_mplib_planner", planner)
                setattr(robot, f"{arm}_planner", planner)

        Robot.set_planner = set_joint_policy_planners
        Robot._sted_piperx_mplib_planner = True

    def _resolve_piperx_instruction(self) -> str:
        task = self.config.task_name
        env = self.env
        side = lambda actor: "right" if actor.get_pose().p[0] > 0 else "left"
        if task == "handover_mic":
            parameters = {
                "{A}": f"018_microphone/base{env.microphone_id}",
                "{a}": str(env.grasp_arm_tag),
                "{b}": str(env.handover_arm_tag),
            }
        elif task == "move_pillbottle_pad":
            parameters = {"{A}": f"080_pillbottle/base{env.pillbottle_id}",
                          "{a}": side(env.pillbottle)}
        elif task == "pick_dual_bottles":
            parameters = {"{A}": "001_bottle/base13", "{B}": "001_bottle/base16"}
        elif task == "place_mouse_pad":
            parameters = {"{A}": f"047_mouse/base{env.mouse_id}",
                          "{B}": env.color_name, "{a}": side(env.mouse)}
        elif task == "press_stapler":
            parameters = {"{A}": f"048_stapler/base{env.stapler_id}",
                          "{a}": side(env.stapler)}
        elif task == "shake_bottle":
            parameters = {"{A}": f"001_bottle/base{env.bottle_id}",
                          "{a}": side(env.bottle)}
        elif task == "stack_blocks_two":
            parameters = {"{A}": "red block", "{B}": "green block",
                          "{a}": side(env.block1), "{b}": side(env.block2)}
        else:
            raise ValueError(f"No PiperX prompt mapping is defined for {task!r}")

        from generate_episode_instructions import generate_episode_descriptions

        descriptions = generate_episode_descriptions(task, [parameters], 1)
        prompt = descriptions[0].get(self.config.instruction_type, [])
        if not prompt:
            raise ValueError(f"PiperX task {task!r} produced no {self.config.instruction_type!r} prompt")
        return str(prompt[0])

    @contextmanager
    def _robotwin_cwd(self):
        previous_cwd = os.getcwd()
        os.chdir(self.root)
        try:
            yield
        finally:
            os.chdir(previous_cwd)

    def _resolve_embodiment_and_camera_args(self, args: dict[str, Any]) -> None:
        from envs import CONFIGS_PATH

        camera_config_path = os.path.join(CONFIGS_PATH, "_camera_config.yml")
        with open(camera_config_path, "r", encoding="utf-8") as f:
            camera_config = self.yaml.load(f.read(), Loader=self.yaml.FullLoader)
        head_camera_type = args["camera"]["head_camera_type"]
        args["head_camera_h"] = camera_config[head_camera_type]["h"]
        args["head_camera_w"] = camera_config[head_camera_type]["w"]

        embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")
        with open(embodiment_config_path, "r", encoding="utf-8") as f:
            embodiment_types = self.yaml.load(f.read(), Loader=self.yaml.FullLoader)

        def get_embodiment_file(embodiment_type: str) -> str:
            robot_file = embodiment_types[embodiment_type]["file_path"]
            if robot_file is None:
                raise ValueError(f"No embodiment file configured for {embodiment_type}")
            return robot_file

        def get_embodiment_config(robot_file: str) -> dict[str, Any]:
            with open(os.path.join(robot_file, "config.yml"), "r", encoding="utf-8") as f:
                return self.yaml.load(f.read(), Loader=self.yaml.FullLoader)

        embodiment = args.get("embodiment")
        if len(embodiment) == 1:
            args["left_robot_file"] = get_embodiment_file(embodiment[0])
            args["right_robot_file"] = get_embodiment_file(embodiment[0])
            args["dual_arm_embodied"] = True
        elif len(embodiment) == 3:
            args["left_robot_file"] = get_embodiment_file(embodiment[0])
            args["right_robot_file"] = get_embodiment_file(embodiment[1])
            args["embodiment_dis"] = embodiment[2]
            args["dual_arm_embodied"] = False
        else:
            raise ValueError("RoboTwin embodiment must contain either 1 item or 3 items.")

        args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
        args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    def _resolve_instruction(self, args: dict[str, Any], episode_info: dict[str, Any] | None = None) -> str:
        try:
            from generate_episode_instructions import generate_episode_descriptions

            if episode_info is None:
                episode_info = getattr(self.env, "info", {}).get("info", {})
            results = generate_episode_descriptions(self.config.task_name, [episode_info], 1)
            if results and results[0].get(self.config.instruction_type):
                return str(results[0][self.config.instruction_type][0])
        except Exception:
            pass
        return self.config.task_name.replace("_", " ")

    def _convert_obs(self, raw_obs: dict[str, Any]) -> Observation:
        import numpy as np

        images: dict[str, Any] = {}
        obs = raw_obs.get("observation", {})
        for camera_name, camera_payload in obs.items():
            if isinstance(camera_payload, dict) and "rgb" in camera_payload:
                images[camera_name] = camera_payload["rgb"]
        if "third_view_rgb" in raw_obs:
            third = raw_obs["third_view_rgb"]
            if isinstance(third, dict):
                for key, value in third.items():
                    images[f"third_{key}"] = value
            else:
                images["third_view"] = third

        joint_action = raw_obs.get("joint_action", {})
        proprio = None
        if "vector" in joint_action:
            proprio = np.asarray(joint_action["vector"], dtype=np.float32).reshape(-1)

        return Observation(
            images=images,
            language=str(self.env.get_instruction() or self.config.task_name),
            proprio=proprio,
            step_index=int(getattr(self.env, "take_action_cnt", 0)),
            task_id=f"robotwin:{self.config.task_name}",
            metadata={
                "seed": self._seed,
                "image_order": ["head_camera", "right_camera", "left_camera"],
            },
        )
