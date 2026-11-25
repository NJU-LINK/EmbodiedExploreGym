#!/usr/bin/env python3
"""Browser-based scene recorder for remote UnrealZoo demos.

This tool replaces cv2.imshow-based demo visualization with a small HTTP
service. Run it on the remote machine that can start UnrealZoo, then view and
control the environment from a local browser through SSH port forwarding.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import sys
import threading
import time
import zlib
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np


TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parents[1]
STATIC_DIR = TOOL_DIR / "static"
DEFAULT_RECORD_DIR = TOOL_DIR / "records"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.scene_recorder.runtime_health import EnvironmentUnavailable
from tools.scene_recorder.dummy_parking import park_dummy
from tools.scene_recorder.navigation_safety import valid_path
from tools.scene_recorder.camera_binding import bind_agent_cameras, validate_ego_camera_pose


class SceneRecorder:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.record_root = Path(args.record_dir).resolve()
        self.record_root.mkdir(parents=True, exist_ok=True)
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.record_root / args.env_id
        self.image_dir = self.session_dir / "images"
        self.image_dir.mkdir(parents=True, exist_ok=True)

        self.lock = threading.RLock()
        self.frame_cond = threading.Condition(self.lock)
        self.key_state: Dict[str, bool] = {}
        self.pending_events = set()
        self.points = []
        self.loaded_record_path: Optional[Path] = None
        self.loaded_record_dir: Optional[Path] = None
        self._load_record(args.load_record)
        if not self.points:
            auto_json = self.session_dir / f"{args.env_id}.json"
            if auto_json.exists():
                self._load_record(str(auto_json))

        self.last_state: Dict[str, Any] = {
            "ready": False,
            "env_id": args.env_id,
            "agent_category": args.agent_category,
            "session_id": self.session_id,
            "step": 0,
            "pose": None,
            "collision": None,
            "fps": 0.0,
            "error": None,
        }
        self.player_frame: Optional[np.ndarray] = None
        self.top_frame: Optional[np.ndarray] = None
        self.player_jpeg: Optional[bytes] = None
        self.top_jpeg: Optional[bytes] = None
        self.frame_seq = 0
        self.frame_updated_at = None
        self.running = False
        self.env = None
        self.player_name = None
        self.controlled_player_name = None
        self.ego_player_name = None
        self.player_names = []
        self.task_setup = []
        self.loop_thread: Optional[threading.Thread] = None
        self.command_seq = 0
        self.pending_commands: List[Dict[str, Any]] = []
        self.pending_agent_actions: Dict[int, Any] = {}
        self.head_pitch_overrides: Dict[int, float] = {}
        self._applied_head_pitch: Dict[int, float] = {}
        self.dummy_parking = None
        self.nav_control_agents: set[int] = set()
        self.agent_thread: Optional[threading.Thread] = None
        self.agent_lock = threading.RLock()
        self.agent_runtime: Dict[str, Any] = {
            "enabled": args.operation_mode == "agent",
            "status": "idle",
            "task_id": None,
            "run_dir": None,
            "result_path": None,
            "error": None,
            "started_at": None,
            "finished_at": None,
        }

    def start(self) -> None:
        self.running = True
        self.loop_thread = threading.Thread(target=self._run_loop, name="scene-recorder-loop", daemon=True)
        self.loop_thread.start()

    def stop(self) -> None:
        self.running = False
        if self.loop_thread:
            self.loop_thread.join(timeout=5)
        if self.agent_thread:
            self.agent_thread.join(timeout=5)
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass

    def set_keys(self, keys: Dict[str, bool]) -> None:
        self._set_keys(keys, require_browser_control=True)

    def _set_keys(self, keys: Dict[str, bool], require_browser_control: bool) -> None:
        if require_browser_control and not self.browser_control_enabled():
            raise RuntimeError("Browser control is disabled in agent operation mode.")
        one_shot = {"space", "ctrl", "e", "f", "h"}
        with self.lock:
            for key, value in keys.items():
                normalized = self._normalize_key(key)
                if not normalized:
                    continue
                old = self.key_state.get(normalized, False)
                new = bool(value)
                self.key_state[normalized] = new
                if new and not old and normalized in one_shot:
                    self.pending_events.add(normalized)

    def record_point(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        name = str(payload.get("name") or f"point_{len(self.points) + 1:03d}").strip()
        if not name:
            name = f"point_{len(self.points) + 1:03d}"
        note = str(payload.get("note") or "")

        with self.lock:
            pose = self.last_state.get("pose")
            collision = self.last_state.get("collision")
            if pose is None:
                raise RuntimeError("Environment pose is not ready yet.")
            point_id = len(self.points) + 1
            existing_ids = [p.get("id") for p in self.points if isinstance(p.get("id"), int)]
            point_id = (max(existing_ids) + 1) if existing_ids else point_id
            safe_name = self._safe_name(name)
            player_img = f"images/{point_id:03d}_{safe_name}_player.jpg"
            top_img = f"images/{point_id:03d}_{safe_name}_top.jpg"
            player_frame = None if self.player_frame is None else self.player_frame.copy()
            top_frame = None if self.top_frame is None else self.top_frame.copy()

            point = {
                "id": point_id,
                "name": name,
                "type": self._normalize_point_type(payload.get("type")),
                "note": note,
                "env_id": self.args.env_id,
                "agent_category": self.args.agent_category,
                "agent_index": self._ego_index(),
                "agent_name": self.ego_player_name or self.player_name,
                "pose": pose,
                "location": pose[:3],
                "rotation": pose[3:],
                "collision": collision,
                "step": self.last_state.get("step"),
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "player_image": player_img if player_frame is not None else None,
                "top_image": top_img if top_frame is not None else None,
            }

        if player_frame is not None:
            cv2.imwrite(str(self.session_dir / player_img), player_frame)
        if top_frame is not None:
            cv2.imwrite(str(self.session_dir / top_img), top_frame)

        with self.lock:
            self.points.append(point)
        self._auto_save()
        return point

    def _auto_save(self) -> None:
        try:
            self.save_points()
        except Exception:
            pass

    def _delete_point_images(self, point: Dict[str, Any]) -> None:
        for key in ("player_image", "top_image"):
            rel = point.get(key)
            if not rel:
                continue
            path = self.session_dir / rel
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass

    def update_point(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        point = self._find_point(payload)
        with self.lock:
            if "name" in payload:
                point["name"] = str(payload.get("name") or point.get("name") or "").strip() or point.get("name")
            if "type" in payload:
                point["type"] = self._normalize_point_type(payload.get("type"))
            if "note" in payload:
                point["note"] = str(payload.get("note") or "")
            point["updated_at"] = datetime.now().isoformat(timespec="seconds")
            result = dict(point)
        self._auto_save()
        return result

    def delete_point(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        point = self._find_point(payload)
        with self.lock:
            self.points = [p for p in self.points if p is not point]
        self._delete_point_images(point)
        self._auto_save()
        return dict(point)

    def delete_last_point(self) -> Optional[Dict[str, Any]]:
        with self.lock:
            if not self.points:
                return None
            removed = self.points.pop()
        self._delete_point_images(removed)
        self._auto_save()
        return removed

    def save_points(self, name: Optional[str] = None) -> Dict[str, Any]:
        filename = f"{self.args.env_id}.json"
        output_path = self.session_dir / filename
        with self.lock:
            data = {
                "env_id": self.args.env_id,
                "agent_category": self.args.agent_category,
                "num_agents": self.args.num_agents,
                "controlled_agent": self.args.controlled_agent,
                "ego_agent_index": self._ego_index(),
                "session_id": self.session_id,
                "loaded_record": str(self.loaded_record_path) if self.loaded_record_path else None,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "points": list(self.points),
            }
        output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"path": str(output_path), "count": len(data["points"])}

    def check_path(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        loc = payload.get("location")
        point = None
        agent_index, player_name = self._resolve_player(payload.get("agent_index"), default="ego")
        with self.lock:
            if loc is None:
                point = self._find_point(payload, raise_missing=False)
                if point:
                    loc = point.get("location")
            env = self.env
        if loc is None:
            raise ValueError("Provide location or point_name.")
        if env is None or player_name is None:
            raise RuntimeError("Environment is not ready.")
        result = self.submit_loop_command("check_path", {"location": list(loc), "agent_name": player_name})
        path = result.get("path")
        reachable = bool(path and len(path) > 1)
        return {"reachable": reachable, "path_points": len(path or []), "path": path, "agent_index": agent_index, "agent_name": player_name}

    def rgbd_snapshot(self) -> Dict[str, Any]:
        """Capture aligned ego RGB/depth and pose inside the environment loop."""
        return self.submit_loop_command("rgbd_snapshot", {}, timeout=60.0)

    def teleport(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.browser_control_enabled():
            raise RuntimeError("Teleport is disabled in agent operation mode.")
        loc = payload.get("location")
        pose = payload.get("pose")
        agent_index = payload.get("agent_index", self._ego_index())
        point = None
        with self.lock:
            if loc is None:
                point = self._find_point(payload, raise_missing=False)
                if point:
                    loc = point.get("location")
                    pose = point.get("pose") or pose
            player_names = list(self.player_names)
            env = self.env
        if loc is None:
            raise ValueError("Provide location or point_name.")
        if env is None or not player_names:
            raise RuntimeError("Environment is not ready.")
        try:
            agent_index = int(agent_index)
        except (TypeError, ValueError):
            agent_index = int(self.args.controlled_agent)
        if agent_index < 0 or agent_index >= len(player_names):
            raise ValueError(f"agent_index must be in [0, {len(player_names) - 1}], got {agent_index}.")
        player_name = player_names[agent_index]
        result = self.submit_loop_command(
            "teleport",
            {
                "location": list(loc),
                "pose": list(pose) if isinstance(pose, (list, tuple)) else None,
                "agent_name": player_name,
            },
        )
        return {"ok": True, "agent_index": agent_index, "agent_name": player_name, "location": loc, "rotation": result.get("rotation")}

    def set_agent_appearance(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.browser_control_enabled():
            raise RuntimeError("Appearance editing is disabled in agent operation mode.")
        agent_index, player_name = self._resolve_player(payload.get("agent_index"), default="ego")
        appearance_id = int(payload.get("appearance_id"))
        with self.lock:
            env = self.env
        if env is None:
            raise RuntimeError("Environment is not ready.")
        self.submit_loop_command("set_appearance", {"agent_name": player_name, "appearance_id": appearance_id})
        return {"ok": True, "agent_index": agent_index, "agent_name": player_name, "appearance_id": appearance_id}

    def navigate_agent(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.browser_control_enabled():
            raise RuntimeError("Direct HTTP navigation is disabled in agent operation mode.")
        loc = payload.get("location")
        mode = str(payload.get("mode") or "auto")
        point = None
        agent_index, player_name = self._resolve_player(payload.get("agent_index"), default="ego")
        with self.lock:
            if loc is None:
                point = self._find_point(payload, raise_missing=False)
                if point:
                    loc = point.get("location")
            env = self.env
        if loc is None:
            raise ValueError("Provide location or point_name.")
        if env is None:
            raise RuntimeError("Environment is not ready.")
        result = self.submit_loop_command("navigate", {"location": list(loc), "agent_name": player_name, "mode": mode}, timeout=30.0)
        if result.get("started"):
            with self.lock:
                self.nav_control_agents.add(agent_index)
                self.key_state.clear()
        path = result.get("path")
        return {
            "ok": bool(result.get("started")),
            "started": bool(result.get("started")),
            "error": result.get("error"),
            "agent_index": agent_index,
            "agent_name": player_name,
            "location": list(loc),
            "mode": result.get("mode", mode),
            "command_result": result.get("command_result"),
            "path_points": len(path or []),
            "path": path,
        }

    def stop_agent_nav(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.browser_control_enabled():
            raise RuntimeError("Direct HTTP navigation is disabled in agent operation mode.")
        agent_index, player_name = self._resolve_player(payload.get("agent_index"), default="ego")
        with self.lock:
            env = self.env
        if env is None:
            raise RuntimeError("Environment is not ready.")
        if payload.get("hard_stop") is True:
            result = self.submit_loop_command("stop_nav_at_pose", {"agent_name": player_name})
            with self.lock:
                self.nav_control_agents.discard(agent_index)
                self.pending_agent_actions.pop(agent_index, None)
                if agent_index == int(self.args.controlled_agent):
                    self.key_state.clear()
            return {"ok": True, "agent_index": agent_index, "agent_name": player_name, **result}
        with self.lock:
            self.nav_control_agents.discard(agent_index)
        return {"ok": True, "agent_index": agent_index, "agent_name": player_name, "mode": "recorder_release_only"}

    def set_agent_yaw(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        agent_index, player_name = self._resolve_player(payload.get("agent_index"), default="ego")
        yaw = float(payload.get("yaw"))
        with self.lock:
            env = self.env
        if env is None:
            raise RuntimeError("Environment is not ready.")
        result = self.submit_loop_command("set_rotation", {"agent_name": player_name, "yaw": yaw})
        return {"ok": True, "agent_index": agent_index, "agent_name": player_name, "pose": result.get("pose")}

    def set_agent_pitch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Set persistent signed camera pitch; intentionally not a React tool."""
        agent_index, player_name = self._resolve_player(payload.get("agent_index"), default="ego")
        reset = bool(payload.get("reset")) or str(payload.get("action", "")).strip().lower() in {"reset", "reset_view"}
        if reset:
            pitch = 0.0
        else:
            try:
                delta = float(payload.get("delta_degrees"))
            except (TypeError, ValueError):
                raise ValueError("delta_degrees must be a finite number")
            if not math.isfinite(delta):
                raise ValueError("delta_degrees must be finite")
            pitch = max(-89.0, min(89.0, float(self.head_pitch_overrides.get(agent_index, 0.0)) + delta))
        with self.lock:
            if self.env is None:
                raise RuntimeError("Environment is not ready.")
            self.head_pitch_overrides[agent_index] = pitch
        return {"ok": True, "agent_index": agent_index, "agent_name": player_name, "pitch_degrees": pitch}

    def agent_interact(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        agent_index, player_name = self._resolve_player(payload.get("agent_index"), default="ego")
        anim = int(payload.get("anim", 3))
        head = int(payload.get("head", 0))
        move = payload.get("move", [0.0, 0.0])
        if not isinstance(move, (list, tuple)) or len(move) < 2:
            move = [0.0, 0.0]
        action = self._coerce_action_to_space((tuple([float(move[0]), float(move[1])]), head, anim), agent_index=agent_index)
        with self.lock:
            if self.env is None:
                raise RuntimeError("Environment is not ready.")
            self.pending_agent_actions[agent_index] = action
            self.nav_control_agents.discard(agent_index)
        return {"ok": True, "agent_index": agent_index, "agent_name": player_name, "action": self._jsonable(action)}

    def reset_task(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.browser_control_enabled():
            raise RuntimeError("Direct HTTP reset is disabled in agent operation mode.")
        timeout = float(payload.get("timeout", 30.0))
        result = self.submit_loop_command("reset_task", {}, timeout=timeout)
        return {"ok": True, "result": result}

    def set_agent_color(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.browser_control_enabled():
            raise RuntimeError("Color editing is disabled in agent operation mode.")
        agent_index, player_name = self._resolve_player(payload.get("agent_index"), default="ego")
        color = payload.get("color")
        if not isinstance(color, list) or len(color) != 3:
            raise ValueError("color must be [r, g, b].")
        color = [int(max(0, min(255, c))) for c in color]
        with self.lock:
            env = self.env
        if env is None:
            raise RuntimeError("Environment is not ready.")
        self.submit_loop_command("set_color", {"agent_name": player_name, "color": color})
        return {"ok": True, "agent_index": agent_index, "agent_name": player_name, "color": color}

    def _resolve_player(self, agent_index: Any = None, default: str = "controlled"):
        with self.lock:
            player_names = list(self.player_names)
        if not player_names:
            raise RuntimeError("Environment is not ready.")
        try:
            if agent_index is None:
                agent_index = self._ego_index() if default == "ego" else int(self.args.controlled_agent)
            else:
                agent_index = int(agent_index)
        except (TypeError, ValueError):
            agent_index = self._ego_index() if default == "ego" else int(self.args.controlled_agent)
        if agent_index < 0 or agent_index >= len(player_names):
            raise ValueError(f"agent_index must be in [0, {len(player_names) - 1}], got {agent_index}.")
        return agent_index, player_names[agent_index]

    def _ego_index(self) -> int:
        idx = int(getattr(self.args, "ego_agent_index", -1))
        if idx < 0:
            idx = int(self.args.controlled_agent)
        if self.player_names:
            idx = min(max(0, idx), len(self.player_names) - 1)
        return idx

    def _ego_name(self) -> Optional[str]:
        with self.lock:
            if not self.player_names:
                return None
            return self.player_names[self._ego_index()]

    def _reserved_agent_indices(self) -> set[int]:
        return {int(self.args.controlled_agent), self._ego_index()}

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            state = dict(self.last_state)
            state.update(
                loop_alive=bool(self.loop_thread and self.loop_thread.is_alive()),
                frame_seq=self.frame_seq,
                frame_age_seconds=(time.monotonic() - self.frame_updated_at
                                   if self.frame_updated_at is not None else None),
            )
            return {
                "state": state,
                "points": list(self.points),
                "agent_runtime": dict(self.agent_runtime),
            }

    def agent_pose(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        agent_index, player_name = self._resolve_player(payload.get("agent_index"), default="ego")
        with self.lock:
            env = self.env
        if env is None:
            raise RuntimeError("Environment is not ready.")
        result = self.submit_loop_command("get_agent_pose", {"agent_name": player_name})
        return {"ok": True, "agent_index": agent_index, "agent_name": player_name, "pose": result.get("pose")}

    def browser_control_enabled(self) -> bool:
        with self.agent_lock:
            return self.args.operation_mode == "annotation" and self.agent_runtime.get("status") not in {"starting", "running"}

    def submit_loop_command(self, op: str, payload: Dict[str, Any], timeout: float = 10.0) -> Dict[str, Any]:
        event = threading.Event()
        with self.lock:
            self._require_live_loop()
            self.command_seq += 1
            command = {
                "id": self.command_seq,
                "op": op,
                "payload": dict(payload),
                "event": event,
                "result": None,
                "error": None,
            }
            self.pending_commands.append(command)
        event.wait(timeout=timeout)
        with self.lock:
            self._require_live_loop()
            if not event.is_set() and command in self.pending_commands:
                # Do not execute a queued action after its caller already timed out.
                self.pending_commands.remove(command)
        if not event.is_set():
            raise TimeoutError(f"Loop command timed out: {op}")
        if command["error"] is not None:
            raise RuntimeError(str(command["error"]))
        return dict(command["result"] or {})

    def _require_live_loop(self) -> None:
        if self.last_state.get("error"):
            raise EnvironmentUnavailable(str(self.last_state["error"]))
        if not self.running or (self.loop_thread is not None and not self.loop_thread.is_alive()):
            raise EnvironmentUnavailable("Recorder environment loop is not running")

    def get_jpeg(self, view: str, last_seq: int = -1, timeout: float = 2.0):
        deadline = time.time() + timeout
        with self.frame_cond:
            self._require_live_loop()
            while self.running and self.frame_seq == last_seq and time.time() < deadline:
                self.frame_cond.wait(timeout=0.2)
            self._require_live_loop()
            jpeg = self.top_jpeg if view == "top" else self.player_jpeg
            return self.frame_seq, jpeg

    def _run_loop(self) -> None:
        try:
            self._init_env()
            self._loop_env()
        except Exception as exc:
            with self.frame_cond:
                self.last_state["error"] = f"{type(exc).__name__}: {exc}"
                self.last_state["ready"] = False
                self.running = False
                self.player_jpeg = self.top_jpeg = None
                self.player_frame = self.top_frame = None
                for command in self.pending_commands:
                    command["error"] = self.last_state["error"]
                    command["event"].set()
                self.pending_commands.clear()
                self.frame_cond.notify_all()
            raise

    def _init_env(self) -> None:
        import gym
        import gym_unrealcv  # noqa: F401 - registers env ids
        from gym_unrealcv.envs.wrappers import augmentation, configUE

        if self.args.unreal_env:
            os.environ["UnrealEnv"] = self.args.unreal_env

        env = gym.make(self.args.env_id)
        env.unwrapped.startup_timeout = float(getattr(self.args, 'startup_timeout', 600))
        env = configUE.ConfigUEWrapper(
            env,
            offscreen=self.args.offscreen,
            resolution=(self.args.width, self.args.height),
            sleep_time=self.args.sleep_time,
            gpu_id=self.args.gpu_id,
            # ConfigUEWrapper defaults to TCP and overrides the base env's mode.
            # Isolated runs must use their private Unix socket end to end.
            comm_mode='unix' if os.environ.get('UNREALCV_REQUIRE_UNIX') == '1' else 'tcp',
        )
        env.unwrapped.agents_category = self._agent_categories()
        env = augmentation.RandomPopulationWrapper(env, self.args.num_agents, self.args.num_agents, random_target=False)
        if self.args.fast_track_annotation:
            setattr(env.unwrapped, "fast_track_annotation", True)
        env.seed(int(self.args.seed))
        self.env = env  # Retain ownership so failed initialization can be closed.
        obs = env.reset()

        player_names = list(env.unwrapped.player_list)
        if not player_names:
            raise RuntimeError("Environment did not create any controllable agents.")
        controlled_agent = min(max(0, int(self.args.controlled_agent)), len(player_names) - 1)
        self.args.controlled_agent = controlled_agent
        ego_agent = min(max(0, self._ego_index()), len(player_names) - 1)
        self.args.ego_agent_index = ego_agent
        player_name = player_names[controlled_agent]
        ego_player_name = player_names[ego_agent]
        self.env = env
        self.player_name = player_name
        self.controlled_player_name = player_name
        self.ego_player_name = ego_player_name
        self.player_names = player_names
        self.task_setup = self._apply_task_setup()
        dummy_failures = [entry for entry in self.task_setup if entry.get("type") == "dummy_spawn" and not entry.get("ok")]
        if dummy_failures:
            raise RuntimeError(f"Failed to park controlled dummy agent: {dummy_failures[0].get('error')}")
        self._wait_for_ego_frame(obs)
        with self.frame_cond:
            self.last_state.update(
                {
                    "ready": True,
                    "player_name": ego_player_name,
                    "ego_player_name": ego_player_name,
                    "controlled_player_name": player_name,
                    "player_names": player_names,
                    "controlled_agent": controlled_agent,
                    "ego_agent_index": ego_agent,
                    "num_agents": len(player_names),
                    "env_name": getattr(env.unwrapped, "env_name", None),
                    "task_file": self.args.task_file,
                    "task_id": self.args.task_id,
                    "task_setup": list(self.task_setup),
                    "dummy_parking": self.dummy_parking,
                    "error": None,
                }
            )
            self.frame_cond.notify_all()

    def _loop_env(self) -> None:
        frame_interval = 1.0 / max(1.0, float(self.args.fps))
        step_count = 0
        fps_t0 = time.time()
        fps_steps = 0

        while self.running:
            t0 = time.time()
            self._drain_loop_commands()
            action = self._current_action()
            actions = [None] * max(1, len(self.player_names))
            with self.lock:
                nav_controlled = int(self.args.controlled_agent) in self.nav_control_agents
                pending_agent_actions = dict(self.pending_agent_actions)
                self.pending_agent_actions.clear()
            if not nav_controlled and self.dummy_parking is None:
                actions[self.args.controlled_agent] = action
            for agent_index, agent_action in pending_agent_actions.items():
                if 0 <= int(agent_index) < len(actions):
                    actions[int(agent_index)] = agent_action
            with self.lock:
                pitch_overrides = dict(self.head_pitch_overrides)
            for agent_index, pitch in pitch_overrides.items():
                idx = int(agent_index)
                if 0 <= idx < len(actions):
                    if actions[idx] is not None:
                        actions[idx] = self._with_pitch(actions[idx], pitch)
                        self._applied_head_pitch[idx] = float(pitch)
                    elif self._applied_head_pitch.get(idx) != float(pitch):
                        # In split ego/control mode the ego often has no action for
                        # this frame. Apply the persistent pitch directly so the
                        # camera does not silently reset to level on every tick.
                        if self._set_idle_agent_pitch(idx, pitch):
                            self._applied_head_pitch[idx] = float(pitch)
            obs, reward, done, info = self.env.step(actions)
            step_count += 1
            fps_steps += 1
            update_top = step_count % max(1, int(round(self.args.fps / max(1.0, self.args.top_fps)))) == 0
            self._update_frames(obs, force_top=update_top)

            pose = self._read_pose(info, index=self._ego_index(), player_name=self.ego_player_name)
            collision = self._read_collision(info, index=self._ego_index(), player_name=self.ego_player_name)
            controlled_pose = None
            if int(self.args.controlled_agent) != self._ego_index() and self.dummy_parking is None:
                controlled_pose = self._read_pose(info, index=int(self.args.controlled_agent), player_name=self.controlled_player_name)
            now = time.time()
            if now - fps_t0 >= 1.0:
                fps = fps_steps / max(1e-6, now - fps_t0)
                fps_t0 = now
                fps_steps = 0
            else:
                fps = self.last_state.get("fps", 0.0)

            with self.frame_cond:
                self.last_state.update(
                    {
                        "ready": True,
                        "step": step_count,
                        "pose": pose,
                        "controlled_pose": controlled_pose,
                        "controlled_pose_source": "parked_auxiliary_not_sampled" if self.dummy_parking else "live",
                        "collision": collision,
                        "reward": self._jsonable(reward),
                        "done": self._truthy(done),
                        "success": bool(info.get("Success", False)) if isinstance(info, dict) else False,
                        "fps": round(float(fps), 2),
                        "action": self._jsonable(action),
                        "actions": self._jsonable(actions),
                        "player_name": self.ego_player_name or self.player_name,
                        "ego_player_name": self.ego_player_name,
                        "controlled_player_name": self.controlled_player_name or self.player_name,
                        "player_names": list(self.player_names),
                        "controlled_agent": self.args.controlled_agent,
                        "ego_agent_index": self._ego_index(),
                        "task_setup": list(self.task_setup),
                        "updated_at": datetime.now().isoformat(timespec="seconds"),
                    }
                )
                self.frame_cond.notify_all()

            if self._truthy(done) and self.args.auto_reset:
                with self.lock:
                    self.head_pitch_overrides.clear()
                    self._applied_head_pitch.clear()
                obs = self.env.reset()
                self.task_setup = self._apply_task_setup()
                self._wait_for_ego_frame(obs)

            elapsed = time.time() - t0
            sleep_time = max(0.0, frame_interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    @staticmethod
    def _with_pitch(action: Any, pitch: float) -> Any:
        if not isinstance(action, (tuple, list)) or len(action) < 3:
            return action
        updated = list(action)
        updated[1] = (0.0, float(pitch), 0.0)
        return tuple(updated)

    def _set_idle_agent_pitch(self, agent_index: int, pitch: float) -> bool:
        """Apply pitch for an agent whose current Gym action is None."""
        try:
            player_name = self.player_names[int(agent_index)]
            agent_info = self.env.unwrapped.agents.get(player_name, {})
            relative_location = agent_info.get("relative_location", [0.0, 30.0, 70.0])
            self.env.unwrapped.unrealcv.set_cam(
                player_name,
                relative_location,
                (0.0, float(pitch), 0.0),
            )
            return True
        except Exception:
            # Retry on the next frame; a transient camera command must not kill
            # the recorder loop.
            return False

    def _drain_loop_commands(self) -> None:
        while self.running:
            with self.lock:
                if not self.pending_commands:
                    return
                command = self.pending_commands.pop(0)
            try:
                command["result"] = self._execute_loop_command(command["op"], command["payload"])
            except Exception as exc:
                command["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                command["event"].set()

    def _execute_loop_command(self, op: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.env is None:
            raise RuntimeError("Environment is not ready.")
        if op == "reset_task":
            with self.lock:
                self.key_state.clear()
                self.pending_events.clear()
                self.nav_control_agents.clear()
                self.head_pitch_overrides.clear()
                self._applied_head_pitch.clear()
            obs = self.env.reset()
            self.task_setup = self._apply_task_setup()
            self._wait_for_ego_frame(obs)
            with self.frame_cond:
                self.last_state.update(
                    {
                        "ready": True,
                        "task_setup": list(self.task_setup),
                        "dummy_parking": self.dummy_parking,
                        "error": None,
                        "updated_at": datetime.now().isoformat(timespec="seconds"),
                    }
                )
                self.frame_cond.notify_all()
            return {"ok": True, "task_setup": list(self.task_setup)}
        unrealcv = self.env.unwrapped.unrealcv
        agent_name = str(payload.get("agent_name") or self.ego_player_name or self.player_name)

        if op == "rgbd_snapshot":
            cam_list = list(getattr(self.env.unwrapped, "cam_list", []) or [])
            ego_index = self._ego_index()
            if ego_index < 0 or ego_index >= len(cam_list):
                raise RuntimeError(
                    f"Ego camera index {ego_index} is outside cam_list with {len(cam_list)} entries."
                )
            cam_id = int(cam_list[ego_index])
            if cam_id < 0:
                raise RuntimeError(f"Ego agent has no usable camera id: {cam_id}")

            pose_before = list(unrealcv.get_pose(cam_id, newest=True) or [])
            hfov = float(unrealcv.get_cam_fov(cam_id))
            mappings = json.loads(str(unrealcv.client.request("vget /cameras/ids")))
            fusion = next(
                (
                    item for item in mappings
                    if str(item.get("sensor_name") or "") == "FusionCameraSensor"
                ),
                None,
            )
            if fusion is None:
                raise RuntimeError(f"No FusionCameraSensor found: {mappings}")
            fusion_id = str(fusion["camera_id"])
            fusion_location = unrealcv.decoder.string2floats(
                unrealcv.client.request(f"vget /camera/{fusion_id}/location")
            )
            fusion_rotation = unrealcv.decoder.string2floats(
                unrealcv.client.request(f"vget /camera/{fusion_id}/rotation")
            )
            fusion_fov = float(unrealcv.client.request(f"vget /camera/{fusion_id}/fov"))
            try:
                location_text = " ".join(str(float(value)) for value in pose_before[:3])
                rotation_text = " ".join(str(float(value)) for value in pose_before[3:6])
                unrealcv.client.request(f"vset /camera/{fusion_id}/location {location_text}")
                unrealcv.client.request(f"vset /camera/{fusion_id}/rotation {rotation_text}")
                unrealcv.client.request(
                    f"vset /camera/{fusion_id}/size {int(self.args.width)} {int(self.args.height)}"
                )
                unrealcv.client.request(f"vset /camera/{fusion_id}/fov {hfov}")
                rgb = unrealcv.decoder.decode_png(
                    unrealcv.client.request(f"vget /camera/{fusion_id}/lit png")
                )
                pano_depth = np.squeeze(
                    unrealcv.decoder.decode_npy(
                        unrealcv.client.request(
                            f"vget /camera/{fusion_id}/panoramic/depth npy"
                        )
                    )
                ).astype(np.float32, copy=False)
            finally:
                old_location = " ".join(str(float(value)) for value in fusion_location)
                old_rotation = " ".join(str(float(value)) for value in fusion_rotation)
                try:
                    unrealcv.client.request(
                        f"vset /camera/{fusion_id}/location {old_location}"
                    )
                    unrealcv.client.request(
                        f"vset /camera/{fusion_id}/rotation {old_rotation}"
                    )
                    unrealcv.client.request(f"vset /camera/{fusion_id}/fov {fusion_fov}")
                except Exception:
                    pass

            if pano_depth.ndim != 2:
                raise RuntimeError(f"Panoramic depth has invalid shape: {pano_depth.shape}")
            height, width = rgb.shape[:2]
            tan_half_h = math.tan(math.radians(hfov) / 2.0)
            tan_half_v = tan_half_h * height / width
            px = (
                2.0 * (np.arange(width, dtype=np.float32) + 0.5) / width - 1.0
            ) * tan_half_h
            py = (
                1.0 - 2.0 * (np.arange(height, dtype=np.float32) + 0.5) / height
            ) * tan_half_v
            right, up = np.meshgrid(px, py)
            forward = np.ones_like(right)
            longitude = np.arctan2(right, forward)
            latitude = np.arctan2(up, np.sqrt(forward * forward + right * right))
            map_x = (
                (longitude / (2.0 * math.pi) + 0.5) * pano_depth.shape[1] - 0.5
            ).astype(np.float32)
            map_y = (
                (0.5 - latitude / math.pi) * pano_depth.shape[0] - 0.5
            ).astype(np.float32)
            depth = cv2.remap(
                pano_depth,
                map_x,
                map_y,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_WRAP,
            ).astype(np.float32, copy=False)
            pose_after = list(unrealcv.get_pose(cam_id, newest=True) or [])
            agent_pose = list(unrealcv.get_obj_pose(agent_name) or [])

            if len(pose_before) < 6 or len(pose_after) < 6:
                raise RuntimeError(
                    f"Camera pose is incomplete: before={pose_before}, after={pose_after}"
                )
            translation_delta = float(
                np.linalg.norm(
                    np.asarray(pose_after[:3], dtype=np.float64)
                    - np.asarray(pose_before[:3], dtype=np.float64)
                )
            )
            yaw_delta = abs(
                ((float(pose_after[4]) - float(pose_before[4]) + 180.0) % 360.0) - 180.0
            )
            if translation_delta > 5.0 or yaw_delta > 1.0:
                raise RuntimeError(
                    "Ego camera moved during RGBD capture; stop navigation and retry: "
                    f"translation_delta_cm={translation_delta:.3f}, yaw_delta_degrees={yaw_delta:.3f}"
                )

            if rgb.shape[:2] != depth.shape:
                raise RuntimeError(f"RGB/depth shape mismatch: {rgb.shape[:2]} != {depth.shape}")
            encoded_ok, encoded_rgb = cv2.imencode(
                ".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            )
            if not encoded_ok:
                raise RuntimeError("Failed to encode ego RGB snapshot")
            depth_buffer = io.BytesIO()
            np.save(depth_buffer, depth, allow_pickle=False)
            compressed_depth = zlib.compress(depth_buffer.getvalue(), level=3)
            return {
                "snapshot_id": f"{self.session_id}:{self.last_state.get('step', 0)}:{time.time_ns()}",
                "step": int(self.last_state.get("step", 0) or 0),
                "agent_name": agent_name,
                "camera_id": cam_id,
                "capture_camera_id": fusion_id,
                "depth_source": "FusionCameraSensor panoramic/depth remapped to perspective",
                "image_size_wh": [int(rgb.shape[1]), int(rgb.shape[0])],
                "rgb_jpeg_base64": base64.b64encode(encoded_rgb.tobytes()).decode("ascii"),
                "depth_npy_zlib_base64": base64.b64encode(compressed_depth).decode("ascii"),
                "depth_dtype": str(depth.dtype),
                "depth_shape": list(depth.shape),
                "depth_unit": "centimetres (Unreal units)",
                "camera_pose": [float(value) for value in pose_after[:6]],
                "agent_pose": [float(value) for value in agent_pose[:6]],
                "hfov_degrees": hfov,
                "capture_motion": {
                    "translation_delta_cm": translation_delta,
                    "yaw_delta_degrees": yaw_delta,
                },
            }

        if op == "stop_nav_at_pose":
            # The asset exposes navigation-goal replacement, not a portable
            # StopMovement endpoint. Use acknowledged (not fire-and-forget)
            # commands, then let the caller verify fresh pose/frame stability.
            pose = list(unrealcv.get_obj_pose(agent_name))
            if len(pose) < 6 or not all(math.isfinite(float(v)) for v in pose[:6]):
                raise RuntimeError("Cannot stop navigation without a valid ego pose")
            xyz = " ".join(str(float(v)) for v in pose[:3])
            replies = []
            for command in (f"vbp {agent_name} nav_to_goal_bypath {xyz}", f"vbp {agent_name} set_move 0 0"):
                reply = unrealcv.client.request(command)
                if reply is None or "error" in str(reply).lower() or "unknown" in str(reply).lower():
                    raise RuntimeError(f"UE rejected navigation stop command: {reply}")
                replies.append(reply)
            return {"mode": "goal_replaced_with_current_pose", "pose": pose, "replies": self._jsonable(replies)}

        if op == "teleport":
            loc = list(payload.get("location") or [])
            if len(loc) < 3:
                raise ValueError("teleport requires a 3D location")
            unrealcv.set_obj_location(agent_name, loc)
            rotation = None
            pose = payload.get("pose") or []
            if isinstance(pose, (list, tuple)) and len(pose) >= 6:
                rotation = list(pose[3:6])
                try:
                    unrealcv.set_obj_rotation(agent_name, rotation)
                except Exception:
                    rotation = None
            return {"location": loc, "rotation": rotation}

        if op == "check_path":
            loc = list(payload.get("location") or [])
            path = unrealcv.find_path(agent_name, loc)
            return {"path": path, "path_points": len(path or [])}

        if op == "get_agent_pose":
            pose = unrealcv.get_obj_pose(agent_name)
            return {"pose": self._jsonable(pose)}

        if op == "set_rotation":
            pose = list(unrealcv.get_obj_pose(agent_name) or [])
            if len(pose) < 6:
                raise RuntimeError(f"Cannot read 6D pose for {agent_name}: {pose}")
            yaw = float(payload.get("yaw"))
            rotation = [float(pose[3]), yaw, float(pose[5])]
            unrealcv.set_obj_rotation(agent_name, rotation)
            updated = unrealcv.get_obj_pose(agent_name)
            return {"rotation": rotation, "pose": self._jsonable(updated)}

        if op == "navigate":
            loc = list(payload.get("location") or [])
            mode = str(payload.get("mode") or "auto")
            if len(loc) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in loc):
                raise ValueError("navigate requires three finite coordinates")
            speed = float(getattr(self.args, 'nav_speed', 100.0))
            if not math.isfinite(speed) or speed <= 0:
                raise ValueError('nav_speed must be finite and positive')
            path = unrealcv.find_path(agent_name, loc)
            if not valid_path(path):
                return {"ok": False, "started": False, "error": "no_reachable_navmesh_path",
                        "path": path, "path_points": len(path or []), "mode": mode,
                        "command_result": None}
            try:
                # set_move 0 0 also zeros the UE character's navigation speed.
                # Install/acknowledge the NEW goal before restoring speed: doing
                # this in reverse order can resume an old, still pending goal.
                command_result = self._start_nav_command(unrealcv, agent_name, loc, mode)
                speed_reply = self._request_ue_ack(unrealcv, f'vbp {agent_name} set_speed {speed}')
                try:
                    speed_info = json.loads(speed_reply) if isinstance(speed_reply, str) else speed_reply
                except (ValueError, TypeError):
                    speed_info = None
                if isinstance(speed_info, dict) and 'currentspeed' in speed_info:
                    actual_speed = float(speed_info['currentspeed'])
                    if not math.isfinite(actual_speed) or not math.isclose(actual_speed, speed, abs_tol=0.01):
                        raise RuntimeError(f'UE did not restore navigation speed: {speed_reply!r}')
            except Exception as exc:
                # A failed/lost acknowledgement may still have started movement.
                try:
                    self._execute_loop_command('stop_nav_at_pose', {'agent_name': agent_name})
                except Exception as stop_exc:
                    raise RuntimeError(f'Navigation failed: {exc}; stop also failed: {stop_exc}') from exc
                raise
            return {"ok": True, "started": True, "path": path, "path_points": len(path),
                    "mode": command_result.get("mode"), "command_result": command_result,
                    "nav_speed": speed, "speed_reply": self._jsonable(speed_reply)}

        if op == "set_appearance":
            appearance_id = int(payload.get("appearance_id"))
            unrealcv.set_appearance(agent_name, appearance_id)
            return {"appearance_id": appearance_id}

        if op == "set_color":
            color = list(payload.get("color") or [])
            unrealcv.set_obj_color(agent_name, color)
            return {"color": color}

        raise ValueError(f"Unknown loop command: {op}")

    @staticmethod
    def _request_ue_ack(unrealcv: Any, command: str) -> Any:
        reply = unrealcv.client.request(command)
        text = str(reply).strip().lower()
        if reply is None or reply is False or text in {'false', 'failed'} or 'error' in text or 'unknown' in text:
            raise RuntimeError(f'UE rejected command {command!r}: {reply!r}')
        return reply

    def _start_nav_command(self, unrealcv: Any, agent_name: str, loc: List[float], mode: str) -> Dict[str, Any]:
        mode = str(mode or "auto")
        attempts = []

        def call(method_name: str, *args: Any) -> Dict[str, Any]:
            method = getattr(unrealcv, method_name, None)
            if method is None:
                raise AttributeError(f"{type(unrealcv).__name__} has no attribute {method_name!r}")
            if method_name in {'nav_to_goal_bypath', 'nav_to_goal'}:
                # Both Character_API methods send this same blueprint command;
                # the bypath wrapper is fire-and-forget, so request its ack here.
                xyz = ' '.join(str(float(value)) for value in args[0])
                result = self._request_ue_ack(unrealcv, f'vbp {agent_name} nav_to_goal_bypath {xyz}')
            else:
                result = method(agent_name, *args)
            return {"mode": method_name, "result": result}

        if mode in {"auto", "nav_to_goal_bypath"}:
            try:
                return call("nav_to_goal_bypath", loc)
            except Exception as exc:
                attempts.append({"mode": "nav_to_goal_bypath", "error": f"{type(exc).__name__}: {exc}"})
                if mode != "auto":
                    raise
        if mode in {"auto", "nav_to_goal"}:
            try:
                return call("nav_to_goal", loc)
            except Exception as exc:
                attempts.append({"mode": "nav_to_goal", "error": f"{type(exc).__name__}: {exc}"})
                if mode != "auto":
                    raise
        if mode in {"auto", "move_goal"}:
            try:
                return call("move_goal", loc)
            except Exception as exc:
                attempts.append({"mode": "move_goal", "error": f"{type(exc).__name__}: {exc}"})
                if mode != "auto":
                    raise
        if mode in {"move_to"}:
            try:
                return call("move_to", loc)
            except Exception:
                raise
        raise RuntimeError(f"No usable navigation command for mode={mode!r}: {attempts}")

    def _update_frames(self, obs: Any, force_top: bool = False) -> None:
        obs_index = min(max(0, self._ego_index()), len(obs) - 1)
        player_frame = self._to_uint8_frame(np.asarray(obs[obs_index]))
        player_frame = self._resize_stream_frame(player_frame)
        top_frame = None
        if force_top:
            try:
                pose = self.env.unwrapped.unrealcv.get_obj_pose(self.ego_player_name or self.player_name)
                self._set_follow_view(pose, self.env.unwrapped.cam_id[0])
                top_frame = self.env.unwrapped.unrealcv.get_observation(self.env.unwrapped.cam_id[0], "Color", "bmp")
                top_frame = self._to_uint8_frame(top_frame)
                top_frame = self._resize_stream_frame(top_frame)
            except Exception:
                top_frame = None

        player_jpeg = self._encode_jpeg(player_frame)
        top_jpeg = self._encode_jpeg(top_frame) if top_frame is not None else None
        with self.frame_cond:
            self.player_frame = player_frame
            self.player_jpeg = player_jpeg
            if top_frame is not None:
                self.top_frame = top_frame
                self.top_jpeg = top_jpeg
            self.frame_seq += 1
            self.frame_updated_at = time.monotonic()
            self.frame_cond.notify_all()

    def _resize_stream_frame(self, frame: np.ndarray) -> np.ndarray:
        target_w = int(self.args.width)
        target_h = int(self.args.height)
        if target_w <= 0 or target_h <= 0:
            return frame
        height, width = frame.shape[:2]
        if width == target_w and height == target_h:
            return frame
        interpolation = cv2.INTER_AREA if width > target_w or height > target_h else cv2.INTER_LINEAR
        return cv2.resize(frame, (target_w, target_h), interpolation=interpolation)

    def _current_action(self):
        with self.lock:
            keys = dict(self.key_state)
            events = set(self.pending_events)
            self.pending_events.clear()

        move = [0.0, 0.0]
        head = 0
        anim = 0

        move_speed = float(self.args.move_speed)
        turn_speed = float(self.args.turn_speed)

        if keys.get("w") or keys.get("i") or keys.get("arrowup"):
            move[1] = move_speed
        if keys.get("s") or keys.get("k") or keys.get("arrowdown"):
            move[1] = -move_speed
        if keys.get("a") or keys.get("j") or keys.get("arrowleft"):
            move[0] = -turn_speed
        if keys.get("d") or keys.get("l") or keys.get("arrowright"):
            move[0] = turn_speed

        if keys.get("pageup"):
            head = 1
        if keys.get("pagedown"):
            head = 2

        if "space" in events:
            anim = 1
        elif "ctrl" in events:
            anim = 2
        elif "f" in events:
            anim = 3
        elif "h" in events:
            anim = 4
        elif "e" in events:
            anim = 5
        return self._coerce_action_to_space((tuple(move), head, anim))

    def _coerce_action_to_space(self, action, agent_index: Optional[int] = None):
        if self.env is None:
            return action
        coerced = list(action)
        if agent_index is None:
            agent_index = int(self.args.controlled_agent)
        agent_info = self._agent_info(agent_index)
        if agent_info is not None:
            if len(coerced) > 1 and isinstance(coerced[1], int):
                coerced[1] = self._coerce_discrete_index(coerced[1], agent_info.get("head_action"))
            if len(coerced) > 2 and isinstance(coerced[2], int):
                coerced[2] = self._coerce_discrete_index(coerced[2], agent_info.get("animation_action"))

        action_spaces = getattr(self.env.unwrapped, "action_space", [])
        agent_idx = min(max(0, int(agent_index)), len(action_spaces) - 1)
        if agent_idx < 0:
            return tuple(coerced)
        action_space = action_spaces[agent_idx]
        subspaces = getattr(action_space, "spaces", None)
        if not subspaces:
            return tuple(coerced)

        for i, subspace in enumerate(subspaces):
            if i >= len(coerced):
                break
            n = getattr(subspace, "n", None)
            if n is None or n <= 0 or not isinstance(coerced[i], int):
                continue
            if coerced[i] < 0 or coerced[i] >= n:
                coerced[i] = 0
        return tuple(coerced)

    def _agent_info(self, agent_index: int):
        if self.env is None:
            return None
        player_names = list(getattr(self.env.unwrapped, "player_list", []) or [])
        if not player_names:
            return None
        idx = min(max(0, int(agent_index)), len(player_names) - 1)
        agent_name = player_names[idx]
        agents = getattr(self.env.unwrapped, "agents", {}) or {}
        agent_info = agents.get(agent_name)
        return agent_info if isinstance(agent_info, dict) else None

    def _controlled_agent_info(self):
        return self._agent_info(int(self.args.controlled_agent))

    @staticmethod
    def _coerce_discrete_index(index: int, choices) -> int:
        if not choices:
            return 0
        return index if 0 <= index < len(choices) else 0

    def _agent_categories(self):
        categories = [x.strip() for x in str(self.args.agent_category).split(",") if x.strip()]
        if not categories:
            categories = ["player"]
        if len(categories) == 1:
            return categories
        return categories[: self.args.num_agents]

    def _apply_task_setup(self):
        task = self._load_task_spec() or {}
        if self.env is None:
            return []

        setup = []
        reserved = self._reserved_agent_indices()
        used_agent_indices = set(reserved)
        next_agent_index = max(reserved) + 1
        dummy_point = str(getattr(self.args, "dummy_agent_point", "") or "").strip()
        if int(self.args.controlled_agent) != self._ego_index():
            if not dummy_point:
                raise RuntimeError("--dummy-agent-point is required when --ego-agent-index differs from --controlled-agent.")
            dummy_entry = self._place_reserved_agent(
                agent_index=int(self.args.controlled_agent),
                point_selector={"point_name": dummy_point},
                role="dummy_controlled",
                setup_type="dummy_spawn",
            )
            setup.append(dummy_entry)
            if not dummy_entry.get("ok"):
                raise RuntimeError(f"Failed to park controlled dummy agent at {dummy_point!r}: {dummy_entry.get('error')}")
        start = task.get("start")
        if isinstance(start, dict) and start.get("point_name"):
            setup.append(
                self._place_reserved_agent(
                    agent_index=self._ego_index(),
                    point_selector=start,
                    role="ego",
                    setup_type="ego_start",
                )
            )
        for npc in task.get("npc_setup", []):
            agent_index = int(npc.get("agent_index", next_agent_index))
            while agent_index in used_agent_indices:
                agent_index += 1
            used_agent_indices.add(agent_index)
            next_agent_index = max(next_agent_index, agent_index + 1)
            entry = self._place_task_agent(
                agent_index=agent_index,
                point_name=npc.get("spawn_point"),
                role=npc.get("role"),
                setup_type="npc_spawn",
                npc=npc,
            )
            setup.append(entry)

        target_setup = task.get("target_setup")
        if isinstance(target_setup, dict):
            agent_index = int(target_setup.get("agent_index", next_agent_index))
            while agent_index in used_agent_indices:
                agent_index += 1
            used_agent_indices.add(agent_index)
            entry = self._place_task_agent(
                agent_index=agent_index,
                point_name=target_setup.get("spawn_point"),
                role=target_setup.get("role", "target"),
                setup_type="target_spawn",
                npc=target_setup,
            )
            setup.append(entry)

        return setup

    def _place_reserved_agent(self, agent_index: int, point_selector: Dict[str, Any], role: Optional[str], setup_type: str) -> Dict[str, Any]:
        point_name = str(point_selector.get("point_name") or point_selector.get("name") or "")
        entry = {
            "type": setup_type,
            "role": role,
            "point_name": point_name,
            "agent_index": agent_index,
        }
        try:
            if agent_index < 0 or agent_index >= len(self.player_names):
                raise ValueError(f"agent_index must be in [0, {len(self.player_names) - 1}], got {agent_index}")
            point = self._find_point(point_selector)
            loc = list(point.get("location") or [])
            pose = point.get("pose") or []
            if len(loc) < 3:
                raise ValueError(f"point has no valid location: {point_name}")
            agent_name = self.player_names[agent_index]
            rotation = list(pose[3:6]) if pose and len(pose) >= 6 else None
            if setup_type == "dummy_spawn":
                previous = self.dummy_parking or {}
                parked = park_dummy(self.env.unwrapped.unrealcv, agent_name, loc, rotation,
                                    support_name=previous.get('support_name'))
                parked['capture_excluded'] = bool(getattr(self.args, 'fast_track_annotation', False))
                if parked['capture_excluded']:
                    self.env.unwrapped.exclude_auxiliary_agent(agent_name, parked['verified_pose'])
                self.dummy_parking = parked
                entry['parking'] = parked
            else:
                self._execute_loop_command("teleport", {"agent_name": agent_name, "location": loc, "pose": pose})
            entry.update({"agent_name": agent_name, "location": loc, "rotation": rotation, "ok": True})
        except Exception as exc:
            entry.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return entry

    def _wait_for_ego_frame(self, obs, timeout=30.0):
        """Publish ready only after a fresh, decodable post-setup ego frame."""
        from gym_unrealcv.envs.agent.startup import StartupNotReady
        api = self.env.unwrapped.unrealcv
        deadline = time.monotonic() + timeout
        old_deadline = getattr(api.client, 'deadline', None)
        api.client.deadline = min(old_deadline, deadline) if old_deadline is not None else deadline
        last_error = None
        try:
            while time.monotonic() < deadline:
                try:
                    bind_agent_cameras(self.env.unwrapped)
                    cam_id = self.env.unwrapped.cam_list[self._ego_index()]
                    validate_ego_camera_pose(
                        api, self.env.unwrapped.player_list[self._ego_index()], cam_id
                    )
                    if cam_id < 0:
                        raise RuntimeError('Ego camera has no valid id')
                    frame = api.get_observation(cam_id, 'Color', 'bmp')
                    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
                        raise ValueError('Ego image is not a decoded RGB frame')
                    fresh_obs = list(obs)
                    fresh_obs[self._ego_index()] = frame
                    self._update_frames(fresh_obs, force_top=False)
                    if not self.player_jpeg:
                        raise ValueError('Ego JPEG encoding failed')
                    return
                except (OSError, ValueError, StartupNotReady) as exc:
                    last_error = exc
                    if not api.client.isconnected():
                        raise
                    time.sleep(0.2)
            raise TimeoutError(f'Ego camera did not become ready: {last_error}') from last_error
        finally:
            api.client.deadline = old_deadline

    def _load_task_spec(self) -> Optional[Dict[str, Any]]:
        if not self.args.task_file or not self.args.task_id:
            return None
        path = Path(self.args.task_file).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Task file does not exist: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        for task in data.get("tasks", []):
            if task.get("task_id") == self.args.task_id:
                return task
        raise ValueError(f"Task id not found in {path}: {self.args.task_id}")

    def _place_task_agent(self, agent_index: int, point_name: str, role: Optional[str], setup_type: str, npc: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        entry = {
            "type": setup_type,
            "role": role,
            "point_name": point_name,
            "agent_index": agent_index,
        }
        try:
            if agent_index in self._reserved_agent_indices():
                raise ValueError("task setup cannot place reserved controlled/ego agents")
            if agent_index < 0 or agent_index >= len(self.player_names):
                raise ValueError(f"agent_index must be in [0, {len(self.player_names) - 1}], got {agent_index}")
            point = self._find_point({"point_name": point_name})
            loc = list(point.get("location") or [])
            pose = point.get("pose") or []
            if len(loc) < 3:
                raise ValueError(f"point has no valid location: {point_name}")
            agent_name = self.player_names[agent_index]
            self._execute_loop_command("teleport", {"agent_name": agent_name, "location": loc, "pose": pose})
            rotation = None
            if pose and len(pose) >= 6:
                rotation = list(pose[3:6])
            if isinstance(npc, dict):
                alias = npc.get("alias")
                if alias:
                    entry["alias"] = alias
                appearance_id = npc.get("appearance_id")
                if appearance_id is not None:
                    try:
                        self._execute_loop_command("set_appearance", {"agent_name": agent_name, "appearance_id": int(appearance_id)})
                        entry["appearance_id"] = int(appearance_id)
                    except Exception as exc:
                        entry["appearance_error"] = f"{type(exc).__name__}: {exc}"
            entry.update({"agent_name": agent_name, "location": loc, "rotation": rotation, "ok": True})
        except Exception as exc:
            entry.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return entry

    def _load_record(self, path_value: Optional[str]) -> None:
        if not path_value:
            return
        path = Path(path_value).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Load record does not exist: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        points = data.get("points", [])
        if not isinstance(points, list):
            raise ValueError(f"Load record has no points list: {path}")
        self.loaded_record_path = path
        self.loaded_record_dir = path.parent
        loaded = []
        for i, raw_point in enumerate(points, start=1):
            if not isinstance(raw_point, dict):
                continue
            point = dict(raw_point)
            point.setdefault("id", i)
            point.setdefault("type", self._infer_point_type(point))
            point.setdefault("note", "")
            point.setdefault("loaded_from", str(path))
            loaded.append(point)
        self.points = loaded

    def _find_point(self, payload: Dict[str, Any], raise_missing: bool = True) -> Optional[Dict[str, Any]]:
        point_id = payload.get("point_id", payload.get("id"))
        point_name = payload.get("point_name", payload.get("name"))
        note_contains = str(payload.get("note_contains") or "").strip()
        if point_id is not None:
            for point in self.points:
                try:
                    if int(point.get("id")) == int(point_id):
                        return point
                except (TypeError, ValueError):
                    pass
            if raise_missing:
                raise ValueError("Point not found.")
            return None
        for point in self.points:
            if point_name is not None and point.get("name") == point_name:
                if note_contains and note_contains not in str(point.get("note") or ""):
                    continue
                return point
        if raise_missing:
            raise ValueError("Point not found.")
        return None

    @staticmethod
    def _normalize_point_type(value: Any) -> str:
        raw = str(value or "point").strip().lower().replace(" ", "_").replace("-", "_")
        allowed = {
            "point",
            "place",
            "entrance",
            "interaction_door",
            "room_center",
            "room_corner",
            "object",
            "observation",
            "npc_spawn",
            "static_or_facade",
            "blocked",
        }
        return raw if raw in allowed else "point"

    @classmethod
    def _infer_point_type(cls, point: Dict[str, Any]) -> str:
        if point.get("type"):
            return cls._normalize_point_type(point.get("type"))
        name = str(point.get("name", "")).lower()
        note = str(point.get("note", "")).lower()
        text = f"{name} {note}"
        if "corner" in text:
            return "room_corner"
        if "npc" in text and "spawn" in text:
            return "npc_spawn"
        if "interaction_door" in text or "interactive_door" in text or "interactive door" in text:
            return "interaction_door"
        if "entrance" in text or "door" in text:
            return "entrance"
        if "facade" in text or "static" in text:
            return "static_or_facade"
        return "point"

    def _read_pose(self, info: Dict[str, Any], index: Optional[int] = None, player_name: Optional[str] = None):
        pose = info.get("Pose") if isinstance(info, dict) else None
        pose = self._select_agent_pose(pose, index=index)
        if pose is not None:
            return self._jsonable(pose)
        try:
            pose = self.env.unwrapped.unrealcv.get_obj_pose(player_name or self.ego_player_name or self.player_name)
        except Exception:
            pose = None
        return self._jsonable(pose)

    def _read_collision(self, info: Dict[str, Any], index: Optional[int] = None, player_name: Optional[str] = None) -> Optional[bool]:
        collision = info.get("Collision") if isinstance(info, dict) else None
        collision = self._select_agent_value(collision, index=index)
        if collision is not None:
            try:
                return bool(collision)
            except Exception:
                pass
        try:
            return bool(self.env.unwrapped.unrealcv.get_hit(player_name or self.ego_player_name or self.player_name))
        except Exception:
            return None

    def _select_agent_pose(self, pose: Any, index: Optional[int] = None):
        if pose is None:
            return None
        if isinstance(pose, np.ndarray):
            pose = pose.tolist()
        if isinstance(pose, (list, tuple)):
            if len(pose) >= 6 and all(isinstance(x, (int, float, np.integer, np.floating)) for x in pose[:6]):
                requested = self._ego_index() if index is None else int(index)
                if requested == int(self.args.controlled_agent):
                    return list(pose[:6])
                return None
            idx = self._ego_index() if index is None else int(index)
            idx = min(max(0, idx), len(pose) - 1)
            if len(pose) > idx:
                selected = pose[idx]
                if isinstance(selected, np.ndarray):
                    selected = selected.tolist()
                if isinstance(selected, (list, tuple)) and len(selected) >= 6:
                    return list(selected[:6])
        return None

    def _select_agent_value(self, value: Any, index: Optional[int] = None):
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            if not value:
                return None
            idx = self._ego_index() if index is None else int(index)
            idx = min(max(0, idx), len(value) - 1)
            return value[idx]
        requested = self._ego_index() if index is None else int(index)
        if requested != int(self.args.controlled_agent):
            return None
        return value

    def _set_follow_view(self, pose: Any, cam_id: int) -> None:
        if isinstance(pose, np.ndarray):
            pose = pose.tolist()
        if isinstance(pose, (list, tuple)) and len(pose) >= 6 and all(isinstance(x, (int, float, np.integer, np.floating)) for x in pose[:6]):
            pose = list(pose[:6])
        else:
            pose = self._select_agent_pose(pose)
        if pose is None or len(pose) < 5:
            return
        yaw = float(pose[4])
        yaw_rad = np.deg2rad(yaw)
        follow_distance = 320.0
        follow_height = 135.0
        cam_loc = [
            float(pose[0]) - follow_distance * float(np.cos(yaw_rad)),
            float(pose[1]) - follow_distance * float(np.sin(yaw_rad)),
            float(pose[2]) + follow_height,
        ]
        cam_rot = [-12.0, yaw, 0.0]
        self.env.unwrapped.unrealcv.set_cam_location(cam_id, cam_loc)
        self.env.unwrapped.unrealcv.set_cam_rotation(cam_id, cam_rot)

    @staticmethod
    def _encode_jpeg(frame: Optional[np.ndarray]) -> Optional[bytes]:
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        return bytes(buf) if ok else None

    @staticmethod
    def _to_uint8_frame(frame: np.ndarray) -> np.ndarray:
        img = np.asarray(frame)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[-1] == 4:
            img = img[:, :, :3]
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        return img

    @staticmethod
    def _jsonable(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, tuple):
            return [SceneRecorder._jsonable(x) for x in value]
        if isinstance(value, list):
            return [SceneRecorder._jsonable(x) for x in value]
        if isinstance(value, dict):
            return {k: SceneRecorder._jsonable(v) for k, v in value.items()}
        return value

    @staticmethod
    def _truthy(value) -> bool:
        if isinstance(value, np.ndarray):
            return bool(value.any())
        if isinstance(value, (list, tuple)):
            return any(SceneRecorder._truthy(x) for x in value)
        return bool(value)

    @staticmethod
    def _safe_name(name: str) -> str:
        keep = []
        for ch in str(name):
            if ch.isalnum() or ch in ("-", "_"):
                keep.append(ch)
            else:
                keep.append("_")
        return "".join(keep).strip("_") or "record"

    @staticmethod
    def _normalize_key(key: str) -> Optional[str]:
        key = str(key).lower()
        mapping = {
            "control": "ctrl",
            "controlleft": "ctrl",
            "controlright": "ctrl",
            " ": "space",
            "arrowup": "arrowup",
            "arrowdown": "arrowdown",
            "arrowleft": "arrowleft",
            "arrowright": "arrowright",
        }
        if key in mapping:
            return mapping[key]
        if len(key) == 1 and key.isalnum():
            return key
        if key in {"space", "ctrl", "pageup", "pagedown"}:
            return key
        return None

    def start_internal_agent(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError(
            "Internal agent runner has been removed. "
            "Start the recorder normally and run tools/scene_recorder/agents/embodied_llm_agent.py externally."
        )


class LocalRecorderClient:
    def __init__(self, recorder: SceneRecorder):
        self.recorder = recorder

    def state(self) -> Dict[str, Any]:
        return self.recorder.snapshot()["state"]

    def pose(self) -> List[float]:
        pose = self.state().get("pose")
        if pose is None:
            raise RuntimeError("Recorder state does not have a pose yet.")
        return list(pose)

    def keys(self, **keys: bool) -> None:
        self.recorder._set_keys(keys, require_browser_control=False)

    def stop(self) -> None:
        self.keys(w=False, a=False, s=False, d=False, pageup=False, pagedown=False)

    def tap(self, key: str, hold_s: float = 0.2) -> None:
        self.keys(**{key: True})
        time.sleep(hold_s)
        self.keys(**{key: False})

    def teleport(self, location) -> Dict[str, Any]:
        return self.recorder.submit_loop_command("teleport", {"location": list(location)})

    def navigate(self, location, agent_index: Optional[int] = None) -> Dict[str, Any]:
        _, player_name = self.recorder._resolve_player(agent_index, default="ego")
        return {"ok": True, "result": self.recorder.submit_loop_command("navigate", {"location": list(location), "agent_name": player_name}, timeout=30.0)}

    def stop_nav(self, agent_index: Optional[int] = None) -> Dict[str, Any]:
        _, player_name = self.recorder._resolve_player(agent_index, default="ego")
        resolved_index, _ = self.recorder._resolve_player(agent_index, default="ego")
        with self.recorder.lock:
            self.recorder.nav_control_agents.discard(resolved_index)
        return {"ok": True, "mode": "recorder_release_only", "agent_index": resolved_index, "agent_name": player_name}

    def set_yaw(self, yaw: float, agent_index: Optional[int] = None) -> Dict[str, Any]:
        _, player_name = self.recorder._resolve_player(agent_index, default="ego")
        return {
            "ok": True,
            "result": self.recorder.submit_loop_command(
                "set_rotation",
                {"agent_name": player_name, "yaw": float(yaw)},
            ),
        }

    def agent_interact(
        self,
        agent_index: Optional[int] = None,
        *,
        anim: int = 3,
        head: int = 0,
        move: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"agent_index": agent_index, "anim": anim, "head": head}
        if move is not None:
            payload["move"] = list(move)
        return {"ok": True, "result": self.recorder.agent_interact(payload)}

    def read_stream_jpeg(self, view: str, timeout: float = 4.0) -> Optional[bytes]:
        _, jpeg = self.recorder.get_jpeg(view, last_seq=-1, timeout=timeout)
        return jpeg


class RecorderHandler(BaseHTTPRequestHandler):
    recorder: SceneRecorder = None  # type: ignore

    def do_GET(self):
        try:
            return self._do_GET()
        except EnvironmentUnavailable as exc:
            self._send_json({"ok": False, "error": str(exc), "error_kind": "environment_error"}, status=503)

    def _do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            return self._serve_static("index.html")
        if parsed.path.startswith("/static/"):
            return self._serve_static(parsed.path[len("/static/") :])
        if parsed.path == "/api/state":
            return self._send_json(self.recorder.snapshot())
        if parsed.path == "/api/rgbd_snapshot":
            return self._send_json({"ok": True, "result": self.recorder.rgbd_snapshot()})
        if parsed.path == "/api/agent_pose":
            query = parse_qs(parsed.query)
            payload = {"agent_index": query.get("agent_index", [self.recorder._ego_index()])[0]}
            return self._send_json({"ok": True, "result": self.recorder.agent_pose(payload)})
        if parsed.path == "/api/agent_status":
            return self._send_json({"ok": True, "agent_runtime": dict(self.recorder.agent_runtime)})
        if parsed.path == "/api/save":
            name = parse_qs(parsed.query).get("name", [None])[0]
            return self._send_json({"ok": True, "result": self.recorder.save_points(name)})
        if parsed.path == "/stream/player":
            return self._stream("player")
        if parsed.path == "/stream/top":
            return self._stream("top")
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            payload = self._read_json()
            if parsed.path == "/api/control":
                self.recorder.set_keys(payload.get("keys", {}))
                return self._send_json({"ok": True})
            if parsed.path == "/api/run_internal_agent":
                return self._send_json({"ok": True, "result": self.recorder.start_internal_agent(payload)})
            if parsed.path == "/api/record":
                return self._send_json({"ok": True, "point": self.recorder.record_point(payload)})
            if parsed.path == "/api/update_point":
                return self._send_json({"ok": True, "point": self.recorder.update_point(payload)})
            if parsed.path == "/api/delete_last":
                return self._send_json({"ok": True, "point": self.recorder.delete_last_point()})
            if parsed.path == "/api/delete_point":
                return self._send_json({"ok": True, "point": self.recorder.delete_point(payload)})
            if parsed.path == "/api/check_path":
                return self._send_json({"ok": True, "result": self.recorder.check_path(payload)})
            if parsed.path == "/api/teleport":
                return self._send_json({"ok": True, "result": self.recorder.teleport(payload)})
            if parsed.path == "/api/set_agent_appearance":
                return self._send_json({"ok": True, "result": self.recorder.set_agent_appearance(payload)})
            if parsed.path == "/api/set_agent_color":
                return self._send_json({"ok": True, "result": self.recorder.set_agent_color(payload)})
            if parsed.path == "/api/navigate":
                return self._send_json({"ok": True, "result": self.recorder.navigate_agent(payload)})
            if parsed.path == "/api/stop_agent_nav":
                return self._send_json({"ok": True, "result": self.recorder.stop_agent_nav(payload)})
            if parsed.path == "/api/set_agent_yaw":
                return self._send_json({"ok": True, "result": self.recorder.set_agent_yaw(payload)})
            if parsed.path == "/api/set_agent_pitch":
                return self._send_json({"ok": True, "result": self.recorder.set_agent_pitch(payload)})
            if parsed.path == "/api/agent_interact":
                return self._send_json({"ok": True, "result": self.recorder.agent_interact(payload)})
            if parsed.path == "/api/reset_task":
                return self._send_json({"ok": True, "result": self.recorder.reset_task(payload)})
            if parsed.path == "/api/save":
                return self._send_json({"ok": True, "result": self.recorder.save_points(payload.get("name"))})
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
        except EnvironmentUnavailable as exc:
            self._send_json({"ok": False, "error": str(exc), "error_kind": "environment_error"}, status=503)
        except Exception as exc:
            self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status=500)

    def log_message(self, fmt, *args):
        if not self.recorder.args.quiet:
            super().log_message(fmt, *args)

    def _stream(self, view: str):
        with self.recorder.lock:
            self.recorder._require_live_loop()
        boundary = "frame"
        self.send_response(HTTPStatus.OK)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
        self.end_headers()

        seq = -1
        while self.recorder.running:
            try:
                seq, jpeg = self.recorder.get_jpeg(view, seq, timeout=2.0)
            except EnvironmentUnavailable:
                break  # Headers were already sent; close instead of serving a stale frame.
            if not jpeg:
                time.sleep(0.1)
                continue
            try:
                self.wfile.write(f"--{boundary}\r\n".encode("ascii"))
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                break

    def _serve_static(self, rel_path: str):
        rel_path = rel_path.strip("/") or "index.html"
        path = (STATIC_DIR / rel_path).resolve()
        if STATIC_DIR.resolve() not in path.parents and path != STATIC_DIR.resolve():
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        content_type = "text/plain"
        if path.suffix == ".html":
            content_type = "text/html; charset=utf-8"
        elif path.suffix == ".css":
            content_type = "text/css; charset=utf-8"
        elif path.suffix == ".js":
            content_type = "application/javascript; charset=utf-8"
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _send_json(self, data: Dict[str, Any], status: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Remote browser UI for UnrealZoo scene exploration and point recording.")
    parser.add_argument("--env_id", default="UnrealTrack-CommandCenter-MixedColor-v0")
    parser.add_argument("--agent-category", default="player", help="Agent category, or comma-separated categories for multi-agent scenes.")
    parser.add_argument("--num-agents", type=int, default=1, help="Number of agents to spawn. Only one agent is controlled by the browser.")
    parser.add_argument("--controlled-agent", type=int, default=0, help="Index of the browser-controlled agent in player_list.")
    parser.add_argument("--ego-agent-index", type=int, default=-1, help="Task ego agent index. -1 means use --controlled-agent for backward compatibility.")
    parser.add_argument("--dummy-agent-point", default=None, help="Required point_name where the controlled dummy agent is parked when ego differs from controlled.")
    parser.add_argument("--unreal-env", default=os.environ.get("UnrealEnv"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--top-fps", type=float, default=5)
    parser.add_argument("--move-speed", type=float, default=100.0, help="Forward/backward movement speed for browser keyboard control.")
    parser.add_argument("--nav-speed", type=float, default=100.0,
                        help="Positive UE walking speed restored after each acknowledged navigation goal (cm/s).")
    parser.add_argument("--turn-speed", type=float, default=30.0, help="Left/right turn speed for browser keyboard control.")
    parser.add_argument("--fast-track-annotation", action="store_true", help="Skip expensive Track reward/visibility/reset decoration while annotating.")
    parser.add_argument("--sleep-time", type=int, default=300)
    parser.add_argument("--startup-timeout", type=float,
                        default=float(os.environ.get('UE_STARTUP_TIMEOUT', os.environ.get('READY_TIMEOUT', '600'))),
                        help="Bounded UE connection and scene API initialization deadline in seconds.")
    parser.add_argument("--gpu-id", type=int, default=None)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--record-dir", default=str(DEFAULT_RECORD_DIR))
    parser.add_argument("--load-record", default=None, help="Load an existing scene-recorder JSON and continue annotating it.")
    parser.add_argument("--task-file", default=None, help="Optional task JSON used to place NPC/target agents during environment startup.")
    parser.add_argument("--task-id", default=None, help="Task id to load from --task-file for NPC/target setup.")
    parser.add_argument("--operation-mode", choices=["annotation", "agent"], default="annotation", help="annotation keeps browser control enabled; agent makes the page read-only and enables the internal agent runner.")
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument("--auto-reset", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        parser.error('--startup-timeout must be finite and positive')
    if not math.isfinite(args.nav_speed) or args.nav_speed <= 0:
        parser.error('--nav-speed must be finite and positive')
    controlled_agent = max(0, int(args.controlled_agent))
    ego_agent_index = int(args.ego_agent_index)
    if ego_agent_index >= 0 and ego_agent_index != controlled_agent and not str(args.dummy_agent_point or "").strip():
        parser.error("--dummy-agent-point is required when --ego-agent-index differs from --controlled-agent. Create a fixed scene point such as dummy_park_corner and pass --dummy-agent-point dummy_park_corner.")
    return args


def main() -> int:
    args = parse_args()
    args.num_agents = max(1, int(args.num_agents))
    args.controlled_agent = max(0, int(args.controlled_agent))
    args.ego_agent_index = int(args.ego_agent_index)
    args.move_speed = max(0.0, float(args.move_speed))
    args.turn_speed = max(0.0, float(args.turn_speed))
    recorder = SceneRecorder(args)
    RecorderHandler.recorder = recorder
    server = ThreadingHTTPServer((args.host, args.port), RecorderHandler)
    recorder.start()

    print(f"Scene recorder running at http://{args.host}:{args.port}")
    print(f"Env: {args.env_id}")
    print(f"Records: {recorder.session_dir}")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nStopping scene recorder...")
    finally:
        server.shutdown()
        recorder.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
