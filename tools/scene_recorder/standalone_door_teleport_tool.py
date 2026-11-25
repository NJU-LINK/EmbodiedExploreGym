#!/usr/bin/env python3
"""Paired door crossing shared by the agents and the manual-test CLI.

Manual configuration example::

    {
      "door_teleports": [
        {
          "name": "main_door_outside",
          "pair_id": "main_door",
          "side": "outside",
          "location": [100.0, 200.0, 30.0],
          "rotation": [0.0, 90.0, 0.0]
        },
        {
          "name": "main_door_inside",
          "pair_id": "main_door",
          "side": "inside",
          "location": [180.0, 200.0, 30.0],
          "rotation": [0.0, 90.0, 0.0]
        }
      ]
    }

Recorder-style ``{"points": [...]}`` JSON is also accepted.  In that form,
``pair_id`` and ``side`` may live in a nested ``door_teleport`` object.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence


@dataclass(frozen=True)
class DoorEndpoint:
    name: str
    pair_id: str
    side: str
    location: tuple[float, float, float]
    rotation: tuple[float, float, float] | None = None


class TeleportClient(Protocol):
    def pose(self) -> list[float]: ...

    def state(self) -> dict[str, Any]: ...

    def stop_nav(self, *, hard_stop: bool = False) -> dict[str, Any]: ...

    def teleport(self, location: Sequence[float], pose: Sequence[float] | None = None) -> dict[str, Any]: ...


class RecorderHttpClient:
    """Small HTTP client using only the recorder's existing public endpoints."""

    def __init__(self, base_url: str, timeout: float = 10.0):
        self.base_url = str(base_url).rstrip("/")
        self.timeout = float(timeout)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _get_json(self, path: str) -> dict[str, Any]:
        with self.opener.open(self.base_url + path, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def pose(self) -> list[float]:
        state = self.state()
        pose = list(state.get("pose") or [])
        if len(pose) < 3:
            raise RuntimeError(f"Recorder state has no valid ego pose: {pose}")
        return pose

    def state(self) -> dict[str, Any]:
        return self._get_json("/api/state").get("state", {})

    def stop_nav(self, *, hard_stop: bool = False) -> dict[str, Any]:
        return self._post_json("/api/stop_agent_nav", {"hard_stop": hard_stop})

    def teleport(self, location: Sequence[float], pose: Sequence[float] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"location": list(location)}
        if pose is not None:
            payload["pose"] = list(pose)
        response = self._post_json("/api/teleport", payload)
        if not response.get("ok"):
            raise RuntimeError(f"Recorder teleport failed: {response}")
        return response


def distance3d(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) < 3 or len(right) < 3:
        return float("inf")
    return math.sqrt(sum((float(left[index]) - float(right[index])) ** 2 for index in range(3)))


def _triple(value: Any, field: str, *, required: bool) -> tuple[float, float, float] | None:
    if value is None and not required:
        return None
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"{field} must contain at least three numbers")
    result = tuple(float(value[index]) for index in range(3))
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{field} contains a non-finite number: {result}")
    return result


def suffix_pair(name: str) -> tuple[str, str] | None:
    for suffix, side in (("door_in", "inside"), ("door_out", "outside")):
        if name.endswith(suffix):
            return name[:-len(suffix)].rstrip("_ "), side
    return None


def _parse_endpoint(raw: dict[str, Any], index: int) -> DoorEndpoint:
    metadata = raw.get("door_teleport") if isinstance(raw.get("door_teleport"), dict) else {}
    name = str(raw.get("name") or raw.get("endpoint") or "").strip()
    pair_id = str(metadata.get("pair_id") or raw.get("pair_id") or "").strip()
    side = str(metadata.get("side") or raw.get("side") or "").strip()
    inferred = suffix_pair(name)
    if inferred:
        inferred_pair, inferred_side = inferred
        if pair_id and pair_id != inferred_pair:
            raise ValueError(f"Conflicting pair_id and door suffix: {name}")
        if side and side not in {inferred_side, {"inside": "in", "outside": "out"}[inferred_side]}:
            raise ValueError(f"Conflicting side and door suffix: {name}")
        pair_id, side = inferred_pair, inferred_side
    pose = raw.get("pose")
    location_value = raw.get("location")
    if location_value is None and isinstance(pose, (list, tuple)):
        location_value = pose[:3]
    rotation_value = raw.get("rotation")
    if rotation_value is None and isinstance(pose, (list, tuple)) and len(pose) >= 6:
        rotation_value = pose[3:6]
    if not name:
        raise ValueError(f"door endpoint #{index} has no name")
    if not pair_id:
        raise ValueError(f"door endpoint {name!r} has no pair_id")
    if not side:
        raise ValueError(f"door endpoint {name!r} has no side")
    location = _triple(location_value, f"{name}.location", required=True)
    rotation = _triple(rotation_value, f"{name}.rotation", required=False)
    assert location is not None
    return DoorEndpoint(name=name, pair_id=pair_id, side=side, location=location, rotation=rotation)


def load_endpoints(path: Path, *, allow_empty: bool = False, env_id: str | None = None) -> list[DoorEndpoint]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("Door teleport configuration must be a JSON object")
    if env_id and document.get("env_id") and document["env_id"] != env_id:
        raise ValueError("Door configuration env_id does not match the running scene")
    if isinstance(document.get("door_teleports"), list):
        raw_items = document["door_teleports"]
    elif isinstance(document.get("points"), list):
        raw_items = [
            item
            for item in document["points"]
            if isinstance(item, dict)
            and (item.get("type") == "door_teleport" or isinstance(item.get("door_teleport"), dict)
                 or suffix_pair(str(item.get("name") or "").strip()) is not None)
        ]
    else:
        raise ValueError("Expected a 'door_teleports' list or recorder-style 'points' list")
    endpoints = [_parse_endpoint(item, index) for index, item in enumerate(raw_items) if isinstance(item, dict)]
    if not endpoints and allow_empty:
        return []
    validate_endpoints(endpoints)
    return endpoints


def validate_endpoints(endpoints: Iterable[DoorEndpoint]) -> None:
    endpoints = list(endpoints)
    if not endpoints:
        raise ValueError("No door teleport endpoints found")
    names = [endpoint.name for endpoint in endpoints]
    if len(names) != len(set(names)):
        raise ValueError("Door endpoint names must be unique")
    pairs: dict[str, list[DoorEndpoint]] = {}
    for endpoint in endpoints:
        pairs.setdefault(endpoint.pair_id, []).append(endpoint)
    errors = []
    for pair_id, pair in sorted(pairs.items()):
        if len(pair) != 2:
            errors.append(f"pair {pair_id!r} has {len(pair)} endpoints instead of 2")
        elif pair[0].side == pair[1].side:
            errors.append(f"pair {pair_id!r} uses the same side {pair[0].side!r} twice")
    if errors:
        raise ValueError("; ".join(errors))


class StandaloneDoorTeleportTool:
    """Cross a nearby pair; diagnostic names/poses are internal evidence."""

    def __init__(
        self,
        endpoints: Iterable[DoorEndpoint],
        client: TeleportClient,
        *,
        activation_radius_cm: float = 250.0,
        arrival_tolerance_cm: float = 100.0,
        settle_seconds: float = 0.5,
        settle_timeout: float = 4.0,
    ):
        self.endpoints = list(endpoints)
        validate_endpoints(self.endpoints)
        self.client = client
        self.activation_radius_cm = float(activation_radius_cm)
        self.arrival_tolerance_cm = float(arrival_tolerance_cm)
        # Keep legacy constructor arguments for existing callers. No stability
        # window is used; the timeout only bounds fresh arrival-pose reads.
        self.arrival_timeout = float(settle_timeout)
        values = [self.activation_radius_cm, self.arrival_tolerance_cm, self.arrival_timeout]
        if any(not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError("Door distance limits and arrival timeout must be finite/positive")

    @staticmethod
    def tool_schema() -> dict[str, Any]:
        """No hidden identifiers or arbitrary destinations in the LLM API."""

        return {
            "type": "function",
            "function": {
                "name": "cross_nearby_door",
                "description": (
                    "Cross a supported paired doorway by moving directly from the current side to the other side of the same door. "
                    "Call when near the target door; opening the door or navigating inside first is unnecessary. "
                    "The tool checks activation distance and destination arrival distance; it does not require a particular heading or a stop. "
                    "No arguments are accepted. Success means arrival on the other side; observe and continue the task. "
                    "Calling again may return to the original side; do not repeat it merely to confirm arrival. "
                    "On failure, distinguish no execution from execution with unverified arrival. "
                    "If no supported door is nearby, approach the target or find a supported doorway; if multiple doors are in range, approach the intended one. "
                    "After execution with unverified arrival, inspect position and image before continuing."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        }

    def search_nearby(self) -> dict[str, Any]:
        pose = self.client.pose()
        nearest_by_pair: dict[str, tuple[float, DoorEndpoint]] = {}
        for endpoint in self.endpoints:
            distance = distance3d(pose, endpoint.location)
            current = nearest_by_pair.get(endpoint.pair_id)
            if distance <= self.activation_radius_cm and (
                current is None or distance < current[0] or (math.isclose(distance, current[0]) and endpoint.name < current[1].name)
            ):
                nearest_by_pair[endpoint.pair_id] = (distance, endpoint)
        candidates = [
            {
                "endpoint": endpoint.name,
                "pair_id": endpoint.pair_id,
                "side": endpoint.side,
                "distance_cm": round(distance, 2),
            }
            for distance, endpoint in nearest_by_pair.values()
        ]
        candidates.sort(key=lambda item: (item["distance_cm"], item["endpoint"]))
        return {
            "ok": True,
            "pose": pose,
            "activation_radius_cm": self.activation_radius_cm,
            "candidates": candidates,
        }

    def cross_nearby_door(self, endpoint: str | None = None, *, dry_run: bool = False) -> dict[str, Any]:
        search = self.search_nearby()
        candidates = list(search["candidates"])
        if endpoint:
            matches = [item for item in candidates if item["endpoint"] == endpoint]
            if len(matches) != 1:
                return {
                    **search,
                    "ok": False,
                    "executed": False,
                    "error": "requested_endpoint_is_not_nearby",
                    "requested_endpoint": endpoint,
                }
            selected_name = endpoint
        elif len(candidates) == 1:
            selected_name = str(candidates[0]["endpoint"])
        elif not candidates:
            return {**search, "ok": False, "executed": False, "error": "no_nearby_door_endpoint"}
        else:
            return {**search, "ok": False, "executed": False, "error": "multiple_nearby_door_endpoints"}

        source = next(item for item in self.endpoints if item.name == selected_name)
        destination = next(
            item for item in self.endpoints if item.pair_id == source.pair_id and item.name != source.name
        )
        plan = {
            "source": asdict(source),
            "destination": asdict(destination),
            "dry_run": bool(dry_run),
        }
        if dry_run:
            return {"ok": True, "executed": False, "plan": plan, "search": search}

        # Read the current position again because navigation may still be active.
        before_state = self.client.state()
        before = before_state.get("pose")
        if not self._valid_location(before):
            return {"ok": False, "executed": False, "error": "invalid_pose", "plan": plan}
        if distance3d(before, source.location) > self.activation_radius_cm:
            return {"ok": False, "executed": False, "error": "door_out_of_range", "plan": plan}
        destination_pose = None
        if destination.rotation is not None:
            destination_pose = [*destination.location, *destination.rotation]
        response = self.client.teleport(destination.location, destination_pose)
        if isinstance(response, dict) and response.get("ok") is False:
            return {"ok": False, "executed": None, "error": "teleport_rejected", "plan": plan,
                    "before": before, "recorder_response": response}
        try:
            arrival = self._wait_for_arrival(destination, previous_step=before_state.get("step"))
        except Exception as exc:
            return {"ok": False, "executed": True, "error": "arrival_read_exception", "plan": plan,
                    "before": before, "detail": f"{type(exc).__name__}: {exc}"}
        after = arrival.get("pose")
        arrival_error = distance3d(after, destination.location) if after is not None else None
        return {
            "ok": arrival["arrived"],
            "executed": True,
            "error": None if arrival["arrived"] else arrival["error"],
            "before": before,
            "after": after,
            "arrival_error_cm": round(arrival_error, 2) if arrival_error is not None else None,
            "arrival_tolerance_cm": self.arrival_tolerance_cm,
            "activation_radius_cm": self.activation_radius_cm,
            "arrival_check": "distance_only",
            "plan": plan,
            "recorder_response": response,
            "arrival": arrival,
        }

    @staticmethod
    def _valid_location(pose):
        return isinstance(pose, (list, tuple)) and len(pose) >= 3 and all(
            not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
            for v in pose[:3]
        )

    def _wait_for_arrival(self, destination: DoorEndpoint, *, previous_step):
        """Accept one fresh in-range position; no stopping or yaw requirement."""
        started = time.monotonic()
        samples = []
        pose = None
        while time.monotonic() - started < self.arrival_timeout:
            state = self.client.state()
            step = state.get("step")
            candidate = state.get("pose")
            if state.get("ready") and isinstance(step, int) and step != previous_step:
                previous_step = step
                if not self._valid_location(candidate):
                    return {"arrived": False, "error": "invalid_pose", "samples": samples}
                pose = list(candidate)
                arrived = distance3d(pose, destination.location) <= self.arrival_tolerance_cm
                samples.append({"step": step, "pose": pose, "at_target": arrived})
                samples = samples[-8:]
                if arrived:
                    return {"arrived": True, "pose": pose, "samples": samples,
                            "elapsed_s": round(time.monotonic() - started, 3)}
            time.sleep(0.05)
        return {"arrived": False, "pose": pose, "samples": samples,
                "error": "arrival_out_of_range" if pose is not None else "arrival_pose_unavailable",
                "elapsed_s": round(time.monotonic() - started, 3)}


def configure_agent_doors(args: Any, client: Any, tasks_doc: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    selection = str(getattr(args, "door_teleport_config", "auto") or "off")
    info: dict[str, Any] = {"enabled": False, "selection": selection}
    if selection.lower() in {"off", "none", "disabled"}:
        return None, info
    state = client.state()
    env_id = str(state.get("env_id") or "")
    if not env_id or Path(env_id).name != env_id:
        raise ValueError("Cannot determine a safe scene env_id for door configuration")
    if tasks_doc.get("env_id") and tasks_doc["env_id"] != env_id:
        raise ValueError("Task scene and running recorder scene differ")
    # Localized task collections can carry equivalent door annotations with
    # translated identifiers. An explicit CLI selection still takes precedence.
    task_config = tasks_doc.get("door_teleport_config") if selection == "auto" else None
    if task_config:
        path = (Path(args.tasks).resolve().parent / task_config).resolve()
    else:
        path = (Path(__file__).resolve().parent / "door_teleport_annotations" / env_id / f"{env_id}.json"
                if selection == "auto" else Path(selection))
    info["config"] = str(path)
    if selection == "auto" and not task_config and not path.exists():
        info["reason"] = "no_scene_annotation"
        return None, info
    endpoints = load_endpoints(path, allow_empty=selection == "auto", env_id=env_id)
    info["config_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    info["pair_count"] = len(endpoints) // 2
    if not endpoints:
        info["reason"] = "no_door_pairs"
        return None, info
    tool = StandaloneDoorTeleportTool(
        endpoints, client,
        activation_radius_cm=getattr(args, "door_teleport_activation_radius_cm", 250.0),
        arrival_tolerance_cm=getattr(args, "door_teleport_arrival_tolerance_cm", 100.0),
        settle_seconds=getattr(args, "door_teleport_settle_seconds", 0.5),
        settle_timeout=getattr(args, "door_teleport_settle_timeout", 4.0),
    )
    info.update(enabled=True, activation_radius_cm=tool.activation_radius_cm,
                arrival_tolerance_cm=tool.arrival_tolerance_cm, arrival_check="distance_only",
                arrival_timeout=tool.arrival_timeout)
    return tool, info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired door crossing using an existing scene_recorder server."
    )
    parser.add_argument("action", choices=["validate", "search", "cross"])
    parser.add_argument("--config", type=Path, required=True, help="Manual door teleport JSON or recorder points JSON.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8095")
    parser.add_argument("--endpoint", default=None, help="Endpoint name; optional when exactly one endpoint is nearby.")
    parser.add_argument("--activation-radius-cm", type=float, default=250.0)
    parser.add_argument("--arrival-tolerance-cm", type=float, default=100.0)
    parser.add_argument("--settle-seconds", type=float, default=0.5, help="Deprecated compatibility option; ignored.")
    parser.add_argument("--arrival-timeout", "--settle-timeout", dest="settle_timeout", type=float, default=4.0,
                        help="Timeout for a fresh position within arrival distance; no stability wait.")
    parser.add_argument("--http-timeout", type=float, default=10.0)
    parser.add_argument("--dry-run", action="store_true", help="Resolve the crossing but do not call /api/teleport.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        endpoints = load_endpoints(args.config)
        if args.action == "validate":
            result = {
                "ok": True,
                "endpoint_count": len(endpoints),
                "pair_count": len({endpoint.pair_id for endpoint in endpoints}),
                "endpoints": [asdict(endpoint) for endpoint in endpoints],
            }
        else:
            client = RecorderHttpClient(args.base_url, timeout=args.http_timeout)
            tool = StandaloneDoorTeleportTool(
                endpoints,
                client,
                activation_radius_cm=args.activation_radius_cm,
                arrival_tolerance_cm=args.arrival_tolerance_cm,
                settle_seconds=args.settle_seconds,
                settle_timeout=args.settle_timeout,
            )
            result = (
                tool.search_nearby()
                if args.action == "search"
                else tool.cross_nearby_door(args.endpoint, dry_run=args.dry_run)
            )
    except Exception as exc:
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
