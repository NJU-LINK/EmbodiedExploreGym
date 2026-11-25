"""Recorder client, task loading, and trajectory evidence collection."""
from __future__ import annotations

import argparse

import json

import math

import threading

import time

import urllib.error

import urllib.request

from dataclasses import dataclass

from datetime import datetime

from pathlib import Path

from typing import Any, Dict, Iterable, List, Optional

import cv2

import numpy as np

TOOL_DIR = Path(__file__).resolve().parent

DEFAULT_TASKS = TOOL_DIR / "tasks" / "house_scene_tasks.json"

DEFAULT_RECORD = TOOL_DIR / "records" / "20260615_002201" / "20260615_002201_UnrealNavigation-SuburbNeighborhood_Day-MixedColor-v0.json"

DEFAULT_RUN_ROOT = TOOL_DIR / "runs"

@dataclass
class Point:
    name: str
    note: str
    location: List[float]
    rotation: List[float]

class RecorderClient:
    def __init__(self, base_url: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get_json(self, path: str) -> Dict[str, Any]:
        with self.opener.open(self.base_url + path, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_bytes(self, path: str, timeout: Optional[float] = None):
        return self.opener.open(self.base_url + path, timeout=timeout or self.timeout)

    def post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def state(self) -> Dict[str, Any]:
        return self.get_json("/api/state")["state"]

    def pose(self) -> List[float]:
        pose = self.state().get("pose")
        if pose is None:
            raise RuntimeError("Recorder state does not have a pose yet.")
        return pose

    def keys(self, **keys: bool) -> None:
        self.post_json("/api/control", {"keys": keys})

    def stop(self) -> None:
        self.keys(w=False, a=False, s=False, d=False, pageup=False, pagedown=False)

    def tap(self, key: str, hold_s: float = 0.2) -> None:
        self.keys(**{key: True})
        time.sleep(hold_s)
        self.keys(**{key: False})

    def teleport(self, location: Iterable[float], pose: Optional[Iterable[float]] = None) -> None:
        payload: Dict[str, Any] = {"location": list(location)}
        if pose is not None:
            payload["pose"] = list(pose)
        self.post_json("/api/teleport", payload)

    def record(self, name: str, note: str = "") -> Dict[str, Any]:
        return self.post_json("/api/record", {"name": name, "note": note})

    def navigate(self, location: Iterable[float], agent_index: Optional[int] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"location": list(location)}
        if agent_index is not None:
            payload["agent_index"] = agent_index
        return self.post_json("/api/navigate", payload)

    def stop_nav(self, agent_index: Optional[int] = None, hard_stop: bool = False) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if agent_index is not None:
            payload["agent_index"] = agent_index
        if hard_stop:
            payload["hard_stop"] = True
        return self.post_json("/api/stop_agent_nav", payload)

    def set_yaw(self, yaw: float, agent_index: Optional[int] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"yaw": float(yaw)}
        if agent_index is not None:
            payload["agent_index"] = agent_index
        return self.post_json("/api/set_agent_yaw", payload)

    def agent_interact(
        self,
        agent_index: Optional[int] = None,
        *,
        anim: int = 3,
        head: int = 0,
        move: Optional[Iterable[float]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"anim": int(anim), "head": int(head)}
        if agent_index is not None:
            payload["agent_index"] = agent_index
        if move is not None:
            payload["move"] = list(move)
        return self.post_json("/api/agent_interact", payload)

    def reset_task(self) -> Dict[str, Any]:
        return self.post_json("/api/reset_task", {})

    def read_stream_jpeg(self, view: str, timeout: float = 4.0) -> Optional[bytes]:
        """Read one JPEG frame from the recorder MJPEG stream."""
        start = time.time()
        buf = b""
        try:
            with self.get_bytes(f"/stream/{view}", timeout=timeout) as resp:
                while time.time() - start < timeout:
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    buf += chunk
                    soi = buf.find(b"\xff\xd8")
                    eoi = buf.find(b"\xff\xd9", soi + 2)
                    if soi >= 0 and eoi >= 0:
                        return buf[soi : eoi + 2]
                    if len(buf) > 2_000_000:
                        buf = buf[-200_000:]
        except Exception:
            return None
        return None

class EvidenceRecorder:
    def __init__(self, client: RecorderClient, run_dir: Path, args: argparse.Namespace):
        self.client = client
        self.run_dir = run_dir
        self.args = args
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.video_thread: Optional[threading.Thread] = None
        self.trajectory_path = run_dir / "trajectory.jsonl"
        self.video_status: Dict[str, Any] = {
            "enabled": bool(args.record_video),
            "player_frames": 0,
            "top_frames": 0,
            "errors": [],
        }
        self.writers: Dict[str, Any] = {}

    def __enter__(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if getattr(self.args, "route_return_evidence", False):
            # Synchronous: establish actual spawn before the first agent action.
            state = self.client.state()
            with self.trajectory_path.open("w", encoding="utf-8") as traj:
                traj.write(json.dumps({"time": time.time(), "state": state,
                                       "route_initial": True}, ensure_ascii=False) + "\n")
            if self.args.record_video or getattr(self.args, "save_live_frames", False):
                self.video_thread = threading.Thread(target=self._run_route_video, daemon=True)
                self.video_thread.start()
        self.thread = threading.Thread(target=self._run, name="baseline-evidence-recorder", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=10)
        if self.video_thread:
            self.video_thread.join(timeout=10)
        for writer in self.writers.values():
            writer.release()

    def _run(self) -> None:
        route = getattr(self.args, "route_return_evidence", False)
        interval = 1.0 / max(10.0 if route else 0.1, float(self.args.evidence_fps))
        next_t = 0.0
        with self.trajectory_path.open("a", encoding="utf-8") as traj:
            while not self.stop_event.is_set():
                now = time.time()
                if now < next_t:
                    time.sleep(min(0.1, next_t - now))
                    continue
                next_t = now + interval
                try:
                    state = self.client.state()
                    traj.write(json.dumps({"time": time.time() if route else now, "state": state}, ensure_ascii=False) + "\n")
                    traj.flush()
                except Exception as exc:
                    self._error(f"trajectory: {type(exc).__name__}: {exc}")
                if not route and (self.args.record_video or getattr(self.args, "save_live_frames", False)):
                    self._sample_video_frame("player", now)
                    if self.args.record_top_video:
                        self._sample_video_frame("top", now)

    def _run_route_video(self):
        # Image IO must not block dense route sampling.
        interval = 1.0 / max(0.1, float(self.args.evidence_fps))
        while not self.stop_event.is_set():
            try:
                self._sample_video_frame("player", time.time())
                if self.args.record_top_video:
                    self._sample_video_frame("top", time.time())
            except Exception as exc:
                self._error(f"video: {type(exc).__name__}: {exc}")
            self.stop_event.wait(interval)

    def _sample_video_frame(self, view: str, now: float) -> None:
        jpeg = self.client.read_stream_jpeg(view, timeout=self.args.stream_timeout)
        if not jpeg:
            self._error(f"{view}: no jpeg frame")
            return
        if getattr(self.args, "save_live_frames", False):
            live_path = self.run_dir / f"latest_{view}.jpg"
            live_path.write_bytes(jpeg)
            self.video_status[f"{view}_latest_jpg"] = str(live_path)
            if not self.args.record_video:
                self.video_status[f"{view}_frames"] += 1
                return
        arr = np.frombuffer(jpeg, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            self._error(f"{view}: cv2 decode failed")
            return
        writer = self.writers.get(view)
        if writer is None:
            h, w = frame.shape[:2]
            out_path = self.run_dir / f"{view}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, float(self.args.evidence_fps), (w, h))
            if not writer.isOpened():
                self._error(f"{view}: failed to open video writer")
                return
            self.writers[view] = writer
            self.video_status[f"{view}_path"] = str(out_path)
        writer.write(frame)
        self.video_status[f"{view}_frames"] += 1

    def _error(self, message: str) -> None:
        errors = self.video_status.setdefault("errors", [])
        if len(errors) < 20:
            errors.append(message)

def load_tasks(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

def load_record_points(path: Path) -> List[Point]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        Point(
            name=str(item["name"]),
            note=str(item.get("note", "")),
            location=list(item["location"]),
            rotation=list(item.get("rotation", [0.0, 0.0, 0.0])),
        )
        for item in data["points"]
    ]

def resolve_point(points: List[Point], name: str, note_contains: Optional[str] = None) -> Point:
    matches = [p for p in points if p.name == name]
    if note_contains:
        matches = [p for p in matches if note_contains in p.note]
    if not matches:
        suffix = f" with note containing {note_contains!r}" if note_contains else ""
        raise KeyError(f"No record point named {name!r}{suffix}.")
    return matches[0]

def dist2d(a: Iterable[float], b: Iterable[float]) -> float:
    ax, ay = list(a)[:2]
    bx, by = list(b)[:2]
    return math.hypot(ax - bx, ay - by)

def wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0

def heading_error_deg(pose: List[float], target: List[float]) -> float:
    x, y = pose[:2]
    yaw = pose[4]
    tx, ty = target[:2]
    desired = math.degrees(math.atan2(ty - y, tx - x))
    return wrap_deg(desired - yaw)

def select_task(tasks_doc: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    for task in tasks_doc["tasks"]:
        if task["task_id"] == task_id:
            return task
    raise KeyError(f"Unknown task_id: {task_id}")
