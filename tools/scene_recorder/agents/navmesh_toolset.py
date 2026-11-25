"""NavMesh-first toolset for ego-agent experiments.

This module keeps the existing embodied agent stack but removes keyboard
movement tools from the LLM surface. Movement defaults to the recorder server's
ego agent, which may be a non-controlled player.
"""

from __future__ import annotations

import base64
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from toolset import SceneToolset, ToolResult, format_pose, tool_schemas
from navigation_safety import live_pose, stop_and_settle, valid_path, wait_for_stable_pose


KEYBOARD_TOOLS = {
    "move_forward",
    "move_back",
    "move_back_small",
    "turn_left",
    "turn_right",
    "micro_turn_left",
    "micro_turn_right",
    "shift_left",
    "shift_right",
}

YAW_MAX_TOLERANCE_DEGREES = 0.5
YAW_NUMERICAL_TOLERANCE_DEGREES = 1e-9
# UE yaw increases toward camera-right: forward(yaw + 90) == right(yaw).
# Keep signed yaw tools, sweep labels and visual direction offsets consistent.
SWEEP_DIRECTIONS = [
    ("front", 0.0, "front"),
    ("front_left", -45.0, "front left"),
    ("left", -90.0, "left"),
    ("back_left", -135.0, "back left"),
    ("back", 180.0, "back"),
    ("back_right", 135.0, "back right"),
    ("right", 90.0, "right"),
    ("front_right", 45.0, "front right"),
]
PERCEPTION_DIRECTION_OFFSETS = {
    "front": 0.0,
    "front_left": -45.0,
    "left": -90.0,
    "back_left": -135.0,
    "back": 180.0,
    "back_right": 135.0,
    "right": 90.0,
    "front_right": 45.0,
    "unknown": 0.0,
}

REPO_ROOT = Path(__file__).resolve().parents[3]
SAM2_TOOL_DIR = REPO_ROOT / "sam3" / "tools"


def _sam2_depth_nav_enabled() -> bool:
    return str(os.environ.get("EWB_ENABLE_SAM2_DEPTH_NAV", "1")).strip().lower() in {
        "1", "true", "yes", "on"
    }


def _load_sam2_depth_nav():
    if str(SAM2_TOOL_DIR) not in sys.path:
        sys.path.insert(0, str(SAM2_TOOL_DIR))
    from sam2_depth_nav_tool import (
        Sam2DepthNavigationTool,
        navigation_tool_schema,
        snapshot_from_recorder,
    )

    return Sam2DepthNavigationTool, navigation_tool_schema, snapshot_from_recorder


def navmesh_tool_schemas(*, enable_door_teleport: bool = False) -> list[dict[str, Any]]:
    schemas = []
    for schema in tool_schemas(enable_door_teleport=enable_door_teleport, include_visual_tools=False):
        name = schema.get("function", {}).get("name")
        if name in KEYBOARD_TOOLS:
            continue
        if name == "go_to":
            schema = dict(schema)
            function = dict(schema["function"])
            function["description"] = (
                "Travel to a task-visible or recorded semantic point. Known-point travel defaults to teleportation; "
                "--semantic-go-to-mode=navmesh selects continuous UE/NavMesh navigation."
            )
            schema["function"] = function
        elif name == "go_to_route_anchor":
            schema = dict(schema)
            function = dict(schema["function"])
            function["description"] = "Return to a RouteMemory anchor using continuous UE/NavMesh navigation."
            schema["function"] = function
        elif name == "open_door":
            schema = dict(schema)
            function = dict(schema["function"])
            function["description"] = "Send door interaction actions to the ego agent while facing and close to the door."
            schema["function"] = function
        schemas.append(schema)
    schemas.extend(
        [
            _schema(
                "turn_left",
                "Turn left in place relative to the current yaw. Repeated calls accumulate. Any finite angle is supported, including fractional degrees; zero leaves the view unchanged. Angles wrap at 360 degrees and specify the final orientation.",
                {"angle_degrees": {"type": "number", "description": "Left turn relative to current yaw in degrees, e.g. 12, 27.5, 68. The absolute value is used."}},
                ["angle_degrees"],
            ),
            _schema(
                "turn_right",
                "Turn right in place relative to the current yaw. Repeated calls accumulate. Any finite angle is supported, including fractional degrees; zero leaves the view unchanged. Angles wrap at 360 degrees and specify the final orientation.",
                {"angle_degrees": {"type": "number", "description": "Right turn relative to current yaw in degrees, e.g. 12, 27.5, 68. The absolute value is used."}},
                ["angle_degrees"],
            ),
            _schema("look_left", "Look 90 degrees left relative to the latest movement heading, without moving. Subsequent navigate_forward follows the new direction. Repeated calls use the same reference heading.", {}),
            _schema("look_right", "Look 90 degrees right relative to the latest movement heading, without moving.", {}),
            _schema("look_back", "Look 180 degrees behind the latest movement heading, without moving.", {}),
            _schema("look_forward", "Restore the viewing direction to the latest movement heading, without moving.", {}),
            _schema(
                "adjust_view",
                "Adjust camera pitch by a relative increment: positive looks up and negative looks down. Accumulated pitch is clamped to -89..89 degrees.",
                {"degrees": {"type": "number", "description": "Relative pitch increment in degrees; positive looks up and negative looks down."}},
                ["degrees"],
            ),
            _schema("reset_view", "Restore camera pitch to zero without changing position or yaw.", {}),
            _schema(
                "set_yaw",
                "Rotate the view in place relative to current yaw. Any finite angle is supported. Positive turns right and negative turns left. Zero leaves the view unchanged. Angles wrap at 360 degrees and specify the final orientation.",
                {"relative_degrees": {"type": "number", "description": "Relative yaw in degrees, e.g. +12, -27.5, 68."}},
                ["relative_degrees"],
            ),
            _schema(
                "observe_sweep",
                (
                    "Look around in place in eight directions: front, front left, left, back left, back, back right, right, and front right. "
                    "Capture one first-person image after each turn and append the images to the next model input. "
                    "The tool captures views; the model determines whether a target is visible."
                ),
                {"query": {"type": "string", "description": "Purpose of the sweep, such as locating people, doors, targets, or traversable directions; used to label visual context."}},
            ),
        ]
    )
    if _sam2_depth_nav_enabled():
        _, navigation_schema, _ = _load_sam2_depth_nav()
        schema = navigation_schema()
        schema["function"]["description"] += (
            "Use a target box from the latest image: box_xyxy_normalized=[x0,y0,x1,y1], each in 0..1. "
            "The executor verifies stable XYZ for 10 seconds before acquiring RGB/depth and calling the SAM2 service. "
            "Navigation starts only with a reachable path. After failure, inspect the latest view and select a new box."
        )
        schemas.append(schema)
    return schemas


def _schema(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


class NavmeshEgoToolset(SceneToolset):
    """SceneToolset variant that avoids browser keyboard control."""

    def __init__(self, *, shared_scene: SceneToolset | None = None, **kwargs: Any):
        if shared_scene is None:
            super().__init__(**kwargs)
        else:
            # A legacy embodied agent borrows only the three visual tools.
            # Do not reload points/doors, create an episode, or replace its
            # keyboard handlers. Mutable memory/evidence remain shared.
            self.__dict__.update(shared_scene.__dict__)
            self._handlers = dict(shared_scene._handlers)
        self._look_forward_yaw = self._current_yaw()
        self._last_observed_target: dict[str, Any] | None = None
        self._nav_may_be_active = False
        self._sam2_depth_nav_tool = None
        if _sam2_depth_nav_enabled():
            tool_class, _, snapshot_from_recorder = _load_sam2_depth_nav()
            self._sam2_depth_nav_tool = tool_class(
                snapshot_provider=lambda: snapshot_from_recorder(self.client),
                recorder_client=self.client,
                service_url=os.environ.get("EWB_SAM2_SERVICE_URL", "http://127.0.0.1:7862"),
                output_root=Path(
                    os.environ.get(
                        "EWB_SAM2_DEPTH_NAV_OUTPUT_ROOT",
                        str(REPO_ROOT / "sam3" / "outputs" / "sam2_depth_nav_live"),
                    )
                ),
                timeout=float(os.environ.get("EWB_SAM2_TIMEOUT", "120")),
            )
        for name in KEYBOARD_TOOLS:
            self._handlers[name] = lambda _args, tool=name: self._keyboard_disabled(tool)
        self._handlers["go_to"] = lambda a: self.go_to(str(a.get("point", "")))
        self._handlers["go_to_route_anchor"] = lambda a: self.go_to_route_anchor(str(a.get("anchor_id", "")))
        self._handlers["turn_left"] = lambda a: self.turn_left(float(a.get("angle_degrees", 90.0)))
        self._handlers["turn_right"] = lambda a: self.turn_right(float(a.get("angle_degrees", 90.0)))
        self._handlers["look_left"] = lambda a: self.look_left()
        self._handlers["look_right"] = lambda a: self.look_right()
        self._handlers["look_back"] = lambda a: self.look_back()
        self._handlers["look_forward"] = lambda a: self.look_forward()
        self._handlers["adjust_view"] = lambda a: self.adjust_view(a.get("degrees"))
        self._handlers["reset_view"] = lambda a: self.reset_view()
        self._handlers["set_yaw"] = lambda a: self.set_yaw(float(a.get("relative_degrees", 0.0)))
        self._handlers["observe_sweep"] = lambda a: self.observe_sweep(str(a.get("query") or "Inspect people, doors, target objects, obstacles, and traversable directions."))
        self._handlers["open_door"] = lambda a: self.open_door()
        if self._sam2_depth_nav_tool is not None:
            self._handlers["navigate_to_segmented_target"] = self.navigate_to_segmented_target

    def navigate_to_segmented_target(self, arguments: dict[str, Any]) -> ToolResult:
        if self._sam2_depth_nav_tool is None:
            return ToolResult(False, "SAM2 depth navigation is disabled.")
        if self._nav_may_be_active:
            stopped = self._stop_nav_and_wait_settled("rgbd:cancel_previous_navigation")
            return ToolResult(False, "Requested a stop to the previous navigation. Inspect the latest image and select a new target box before retrying.",
                              {"settle": stopped, "refresh_visual_input": True})
        settle = self._wait_for_rgbd_stability()
        if not settle.get("settled"):
            return ToolResult(
                False,
                "XYZ stability for 10 seconds was not confirmed. RGB/depth acquisition and SAM2 were skipped; wait and retry.",
                {"settle": settle},
            )
        try:
            located = self._sam2_depth_nav_tool.locate(arguments)
        except Exception as exc:
            return ToolResult(
                False,
                f"SAM2/depth localization failed: {type(exc).__name__}: {exc}. "
                "Navigation was not started. Check the SAM2 service and recorder RGBD endpoint, then retry with the latest image.",
                {"arguments": arguments, "settle": settle},
            )
        target = list(located["navigation_target_world_cm"])
        label = f"visual:{arguments.get('target') or 'target'}"
        nav_result = self._navmesh_to_location(
            target,
            label=label,
            mode="navigate_to_segmented_target",
        )
        located["navigation"] = nav_result.data
        located["settle_before_snapshot"] = settle
        return ToolResult(
            nav_result.success,
            (
                f"SAM2/depth localized {arguments.get('target') or 'target'}; "
                f"target={target}; {nav_result.output}"
            ),
            located,
        )

    def _keyboard_disabled(self, tool_name: str) -> ToolResult:
        return ToolResult(
            False,
            f"{tool_name} is disabled in the NavMesh ego agent; use go_to, navigate_forward, or an available route tool.",
            {"disabled_tool": tool_name, "mode": "navmesh_ego"},
        )

    def go_to(self, point_name: str) -> ToolResult:
        point = self.memory.get_point(point_name)
        if point is None:
            return ToolResult(False, f"Unknown point: {point_name}. Select a task-visible or available recorded point.")
        mode = str(getattr(self.args, "semantic_go_to_mode", "teleport") or "teleport").strip().lower()
        if mode == "teleport":
            result = super().go_to(point_name)
            self._nav_may_be_active = not bool(result.data.get("after_settle", result.data.get("settle", {})).get("settled"))
            if result.success:
                self._sync_look_forward_yaw()
                result.data["navmesh_ego_go_to_mode"] = "teleport"
            return result
        return self._navmesh_to_location(point.location, label=point.name, mode="go_to")

    def go_to_route_anchor(self, anchor_id: str = "") -> ToolResult:
        node = self.memory.get_route_node(anchor_id or None)
        if node is None:
            return ToolResult(False, "No return anchor in RouteMemory; record an anchor first if the tool is available.")
        result = self._navmesh_to_location(node.pose[:3], label=node.id, mode="go_to_route_anchor")
        if result.success:
            self.memory.set_current_route_node(node.id)
            result.data["anchor_id"] = node.id
            result.data["route_memory"] = self.memory.to_dict().get("route_memory", {})
        return result

    def navigate_forward(self, distance_cm: float) -> ToolResult:
        pre_settle = self._ensure_not_navigating("navigate_forward:pre")
        if not pre_settle.get("settled"):
            return ToolResult(False, "navigate_forward: failed to stop previous navigation; new navigation was not started.", {"settle": pre_settle})
        before = live_pose(self.client)
        if len(before) < 5:
            return ToolResult(False, f"Current pose lacks yaw; cannot navigate_forward: {before}")
        yaw = math.radians(float(before[4]))
        distance_cm = max(100.0, min(float(distance_cm), float(self.args.navigate_forward_max_cm)))
        forward = (math.cos(yaw), math.sin(yaw))
        right = (-math.sin(yaw), math.cos(yaw))
        candidates: list[dict[str, Any]] = []
        selected: dict[str, Any] | None = None
        distance_scales = [1.0, 0.85, 0.7, 0.55, 0.4, 0.25]
        lateral_offsets = [0.0, -100.0, 100.0, -200.0, 200.0]
        for scale in distance_scales:
            candidate_distance = max(100.0, distance_cm * scale)
            for offset in lateral_offsets:
                loc = [
                    float(before[0]) + forward[0] * candidate_distance + right[0] * offset,
                    float(before[1]) + forward[1] * candidate_distance + right[1] * offset,
                    float(before[2]),
                ]
                try:
                    check = self.client.post_json("/api/check_path", {"location": loc})
                    path_info = check.get("result", check) if isinstance(check, dict) else {}
                    path_points = int(path_info.get("path_points") or 0) if isinstance(path_info, dict) else 0
                except Exception as exc:
                    path_points = 0
                    check = {"error": f"{type(exc).__name__}: {exc}"}
                candidate = {
                    "distance_cm": candidate_distance,
                    "offset_cm": offset,
                    "target": loc,
                    "path_points": path_points,
                    "check": check,
                }
                candidates.append(candidate)
                path_info = check.get("result", check) if isinstance(check, dict) else {}
                if (isinstance(path_info, dict) and valid_path(path_info.get("path"))
                        and check.get("ok") is not False and path_info.get("reachable") is not False
                        and selected is None):
                    selected = candidate
            if selected is not None:
                break
        if selected is None:
            return ToolResult(
                False,
                f"navigate_forward: no reachable NavMesh target ahead; requested={distance_cm:.1f}cm, pose={format_pose(before)}",
                {"before": before, "requested_distance_cm": distance_cm, "candidates": candidates, "collision_or_blocked": True},
            )

        target = list(selected["target"])
        selected_distance = float(selected["distance_cm"])
        selected_offset = float(selected["offset_cm"])
        nav_result, nav_wait, settle, nav_error = self._navigate_with_stop(before, target, "navigate_forward")
        after = settle.get("pose") or nav_wait.get("pose") or self.client.pose()
        moved = self.dist2d(before, after)
        remaining = self.dist2d(after, target)
        self.move_step_count += 1
        self.memory.update_pose(after)
        if settle.get("settled") and moved >= float(self.args.auto_route_anchor_min_move_cm):
            self.memory.record_route_anchor(after, kind="auto_route", label="navmesh forward pose", stable=True)
        path_info = nav_result.get("result", nav_result) if isinstance(nav_result, dict) else {}
        path_points = path_info.get("path_points") if isinstance(path_info, dict) else None
        arrival_radius = self._nav_arrival_radius(before, target, "navigate_forward")
        arrived = remaining <= arrival_radius
        stalled = bool(nav_wait.get("stalled"))
        settled = bool(settle.get("settled"))
        self._nav_may_be_active = not settled
        self._sync_look_forward_yaw()
        success = (settled and (arrived or moved >= float(self.args.navigate_min_success_cm)) and not stalled
                   and not nav_error and not nav_wait.get("timeout"))
        return ToolResult(
            success,
            (
                f"navigate_forward: target_distance={selected_distance:.1f}cm, lateral_offset={selected_offset:.1f}cm, moved={moved:.1f}cm, "
                f"remaining={remaining:.1f}cm, arrived={arrived}, stalled={stalled}, settled={settled}, path_points={path_points}, "
                f"target={format_pose(target)}, pose={format_pose(after)}, error={nav_error}"
            ),
            {
                "before": before,
                "after": after,
                "target": target,
                "requested_distance_cm": distance_cm,
                "target_distance_cm": selected_distance,
                "navigation_mode": "navmesh",
                "target_lateral_offset_cm": selected_offset,
                "moved_cm": moved,
                "remaining_cm": remaining,
                "arrival_radius_cm": arrival_radius,
                "arrived": arrived,
                "stalled": stalled,
                "settled": settled,
                "path_points": path_points,
                "nav_result": nav_result,
                "nav_error": nav_error,
                "settle_before": pre_settle,
                "candidates": candidates,
                "nav_wait": nav_wait,
                "settle": settle,
                "samples": nav_wait.get("samples", [])[-10:],
                "collision_or_blocked": stalled or not settled or (not arrived and moved < float(self.args.navigate_min_success_cm)),
                "move_step_count": self.move_step_count,
            },
        )

    def cross_nearby_door(self, arguments: dict[str, Any] | None = None) -> ToolResult:
        result = super().cross_nearby_door(arguments)
        if result.success:
            # Distance-only crossing does not stop or verify old navigation.
            self._nav_may_be_active = True
            self._look_forward_yaw = float(result.data["after"][4])
        elif result.data.get("executed") or result.data.get("error") not in {
            None, "no_nearby_door_endpoint", "multiple_nearby_door_endpoints",
        }:
            self._nav_may_be_active = True
        return result

    def open_door(self) -> ToolResult:
        settle = self._ensure_not_navigating("open_door:pre")
        if settle.get("settled") is False:
            return ToolResult(False, "open_door: navigation has not settled; interaction skipped. Retry later.", {"settle": settle})
        before = self.client.pose()
        attempts = []
        for attempt in range(1, int(self.args.door_open_taps) + 1):
            result = self.client.agent_interact(anim=3)
            time.sleep(0.25)
            pose = self.client.pose()
            attempts.append({"attempt": attempt, "result": result, "pose": pose})
        time.sleep(float(self.args.post_action_pause))
        after = self.client.pose()
        moved = self.dist2d(before, after)
        self.memory.update_pose(after)
        self._record_event({"type": "ego_door_attempt", "distance_moved": round(moved, 2), "attempts": len(attempts)})
        return ToolResult(
            True,
            (
                f"open_door: sent {len(attempts)} door interaction actions to the ego agent; "
                f"pose={format_pose(after)}. Inspect the next first-person image to decide whether the door is open and traversable before navigating forward."
            ),
            {"before": before, "after": after, "moved_cm": moved, "attempts": attempts, "settle": settle},
        )

    def observation(self, query: str) -> ToolResult:
        settle = self._ensure_not_navigating("observation:pre")
        if settle.get("settled") is False:
            return ToolResult(False, "observation: navigation has not settled; observation skipped. Retry later.", {"settle": settle})
        primary = self._observation_once(query)
        base_yaw = self._current_yaw()
        self._remember_observation_target(primary, base_yaw, "observation", query)
        return self._with_current_yaw(primary)

    def _observation_once(self, query: str) -> ToolResult:
        return super().observation(query)

    def align_to_observed_target(self, query: str) -> ToolResult:
        target = self._last_observed_target
        if not target:
            return ToolResult(False, "No recently observed target to align with. Observe the scene first.")
        target_yaw = float(target["target_yaw"])
        turn = self._set_absolute_yaw(
            "align_to_observed_target",
            target_yaw,
            {"observed_target": target},
        )
        if not turn.success:
            return ToolResult(
                False,
                "align_to_observed_target: turn failed; confirmation observation skipped.\n" + turn.output,
                {"turn": turn.data, "observed_target": target},
            )
        obs = self._with_current_yaw(self._observation_once(query))
        self._remember_observation_target(obs, self._current_yaw(), "align_to_observed_target:confirm", query)
        confirmed = self._perception_has_target(obs.data.get("perception"))
        return ToolResult(
            confirmed,
            (
                "Turned toward the last observed target and completed the confirmation observation."
                if confirmed
                else "Turned toward the last observed target, but the confirmation observation did not find it."
            )
            + "\n"
            + turn.output
            + "\n"
            + obs.output,
            {"turn": turn.data, "confirmation": obs.data, "observed_target": target},
        )

    def look_left(self) -> ToolResult:
        return self._look_at_base_offset("look_left", -90.0)

    def look_right(self) -> ToolResult:
        return self._look_at_base_offset("look_right", 90.0)

    def look_back(self) -> ToolResult:
        return self._look_at_base_offset("look_back", 180.0)

    def look_forward(self) -> ToolResult:
        return self._look_at_base_offset("look_forward", 0.0)

    def adjust_view(self, degrees: float) -> ToolResult:
        """Apply a signed cumulative camera pitch through the recorder API."""
        try:
            degrees = float(degrees)
        except (TypeError, ValueError):
            return ToolResult(False, "adjust_view: degrees must be numeric.")
        if not math.isfinite(degrees):
            return ToolResult(False, "adjust_view: degrees must be finite.")
        settle = self._ensure_not_navigating("adjust_view:pre")
        if settle.get("settled") is False:
            return ToolResult(False, "adjust_view: navigation has not settled; view adjustment skipped.", {"settle": settle})
        try:
            response = self.client.post_json("/api/set_agent_pitch", {"delta_degrees": degrees})
        except Exception as exc:
            return ToolResult(False, f"adjust_view: recorder view endpoint failed: {type(exc).__name__}: {exc}")
        result = response.get("result", response) if isinstance(response, dict) else {}
        pitch = result.get("pitch_degrees") if isinstance(result, dict) else None
        if response.get("ok") is False or result.get("ok") is False or pitch is None:
            return ToolResult(False, "adjust_view: recorder did not confirm the pitch adjustment.", {"server_result": response})
        time.sleep(max(0.0, float(self.args.post_action_pause)))
        return ToolResult(
            True,
            f"adjust_view: requested {degrees:+.1f} degrees; accumulated pitch={pitch} degrees (positive up, negative down; limit +/-89 degrees).",
            {"degrees": degrees, "pitch_degrees": pitch, "server_result": response, "settle": settle},
        )

    def reset_view(self) -> ToolResult:
        """Reset camera pitch to horizontal without changing location/yaw."""
        settle = self._ensure_not_navigating("reset_view:pre")
        if settle.get("settled") is False:
            return ToolResult(False, "reset_view: navigation has not settled; view reset skipped.", {"settle": settle})
        try:
            response = self.client.post_json("/api/set_agent_pitch", {"reset": True})
        except Exception as exc:
            return ToolResult(False, f"reset_view: recorder view endpoint failed: {type(exc).__name__}: {exc}")
        result = response.get("result", response) if isinstance(response, dict) else {}
        if not isinstance(result, dict):
            result = {}
        if response.get("ok") is False or result.get("ok") is False or result.get("pitch_degrees") != 0.0:
            return ToolResult(False, "reset_view: recorder did not confirm the view reset.", {"server_result": response})
        time.sleep(max(0.0, float(self.args.post_action_pause)))
        return ToolResult(
            True,
            "reset_view: restored ego camera pitch to zero.",
            {"pitch_degrees": 0.0, "server_result": response, "settle": settle},
        )

    def turn_left(self, angle_degrees: float) -> ToolResult:
        return self._set_relative_yaw("turn_left", -abs(float(angle_degrees)))

    def turn_right(self, angle_degrees: float) -> ToolResult:
        return self._set_relative_yaw("turn_right", abs(float(angle_degrees)))

    def set_yaw(self, relative_degrees: float) -> ToolResult:
        return self._set_relative_yaw("set_yaw", float(relative_degrees))

    def _set_relative_yaw(self, action: str, requested_relative_degrees: float) -> ToolResult:
        relative = float(requested_relative_degrees)
        if not math.isfinite(relative):
            raise ValueError("Turn angle must be finite.")
        # Resolve relative targets after stop/settle, using the live ego pose.
        return self._set_absolute_yaw(
            action,
            None,
            {"requested_relative_degrees": requested_relative_degrees, "relative_degrees": relative},
            relative_degrees=relative,
        )

    def observe_sweep(self, query: str) -> ToolResult:
        settle = self._ensure_not_navigating("observe_sweep:pre")
        if settle.get("settled") is False:
            return ToolResult(False, "observe_sweep: navigation has not settled; eight-direction sweep skipped. Retry later.", {"settle": settle})
        try:
            base_yaw = live_pose(self.client)[4]
        except Exception as exc:
            return ToolResult(False, f"observe_sweep: cannot read valid live yaw; sweep skipped: {exc}")
        records = []
        visual_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": "\n".join(
                    [
                        "== observe_sweep visual input ==",
                        f"Purpose: {query}",
                        f"Initial yaw={base_yaw:.1f}. Images follow the direction order; each is captured after turning to that direction.",
                        "Use these images to identify people, doors, targets, obstacles, and traversable directions.",
                    ]
                ),
            }
        ]
        image_count = 0
        for key, offset, label in SWEEP_DIRECTIONS:
            target_yaw = self._wrap_yaw(base_yaw + offset)
            turn_result = self._set_absolute_yaw(f"observe_sweep:{key}", target_yaw, {"base_yaw": base_yaw, "offset_degrees": offset})
            pose = turn_result.data.get("after") or []
            image_meta: dict[str, Any] = {"provided": False}
            visual_parts.append(
                {
                    "type": "text",
                    "text": f"[{label} / {key}] target_yaw={target_yaw:.1f}, turn_success={turn_result.success}, pose={format_pose(pose)}",
                }
            )
            try:
                if not turn_result.success:
                    raise RuntimeError("Turn completion was not confirmed; no image captured or labeled for this direction.")
                jpeg = self.client.read_stream_jpeg("player", timeout=float(self.args.stream_timeout))
                if jpeg:
                    image_b64 = base64.b64encode(jpeg).decode("ascii")
                    visual_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
                    image_count += 1
                    image_meta.update({"provided": True, "mime": "image/jpeg", "bytes": len(jpeg)})
                else:
                    image_meta["error"] = "empty_image"
                    visual_parts.append({"type": "text", "text": f"[{label} / {key}] Empty image."})
            except Exception as exc:
                image_meta["error"] = f"{type(exc).__name__}: {exc}"
                visual_parts.append({"type": "text", "text": f"[{label} / {key}] Image acquisition failed: {image_meta['error']}"})
            records.append(
                {
                    "direction": key,
                    "label": label,
                    "target_yaw": target_yaw,
                    "turn_success": turn_result.success,
                    "turn": turn_result.data,
                    "pose": pose,
                    "image": image_meta,
                }
            )
        restore = self._set_absolute_yaw("observe_sweep:restore", base_yaw, {"base_yaw": base_yaw, "offset_degrees": 0.0})
        if restore.success:
            self._look_forward_yaw = base_yaw
        if image_count > 0:
            self.push_visual_context_message({"role": "user", "content": visual_parts})
        direction_lines = [
            f"{item['label']}({item['direction']}): yaw={float(item['target_yaw']):.1f}, turn_success={item['turn_success']}, image={item['image'].get('provided')}"
            for item in records
        ]
        return ToolResult(
            image_count == len(SWEEP_DIRECTIONS) and restore.success,
            (
                "observe_sweep: "
                + ("Restored the initial sweep heading. " if restore.success else "Restoration of the initial sweep heading was not confirmed. ")
                + f"Captured {image_count}/{len(SWEEP_DIRECTIONS)} first-person images and appended them to the next model input."
                "\n"
                + "\n".join(direction_lines)
            ),
            {
                "base_yaw": base_yaw,
                "directions": records,
                "restore": restore.data,
                "restored": restore.success,
                "image_count": image_count,
                "visual_context_messages_added": 1 if image_count > 0 else 0,
            },
        )

    def _look_at_base_offset(self, action: str, offset_degrees: float) -> ToolResult:
        if self._look_forward_yaw is None:
            self._sync_look_forward_yaw()
        if self._look_forward_yaw is None:
            return ToolResult(False, f"{action}: current pose lacks yaw; cannot turn.")
        target_yaw = self._wrap_yaw(float(self._look_forward_yaw) + float(offset_degrees))
        return self._set_absolute_yaw(action, target_yaw, {"base_yaw": self._look_forward_yaw, "offset_degrees": offset_degrees})

    def _set_absolute_yaw(
        self, action: str, target_yaw: float | None, extra: dict[str, Any],
        *, relative_degrees: float | None = None,
    ) -> ToolResult:
        if relative_degrees is None:
            if target_yaw is None or not math.isfinite(float(target_yaw)):
                return ToolResult(False, f"{action}: target yaw must be finite.")
            target_yaw = self._wrap_yaw(target_yaw)
        elif not math.isfinite(float(relative_degrees)):
            return ToolResult(False, f"{action}: relative angle must be finite.")
        settle_before_turn = self._ensure_not_navigating(f"{action}:pre_turn")
        if not settle_before_turn.get("settled"):
            return ToolResult(
                False,
                f"{action}: navigation has not settled; turn skipped.",
                {"settle_before_turn": settle_before_turn, "target_yaw": target_yaw, **extra},
            )
        try:
            before = live_pose(self.client)
        except Exception as exc:
            return ToolResult(False, f"{action}: cannot read valid live yaw; turn skipped: {exc}",
                              {"settle_before_turn": settle_before_turn, "error": str(exc), **extra})
        if relative_degrees is not None:
            target_yaw = self._wrap_yaw(before[4] + self._wrap_yaw(relative_degrees))
        # A tiny requested turn must not count as successful if UE did not turn.
        # Use the circular displacement so 360 + epsilon is also checked tightly.
        turn_magnitude = abs(self._yaw_error(target_yaw, before[4]))
        yaw_tolerance = (min(YAW_MAX_TOLERANCE_DEGREES, turn_magnitude * 0.1)
                         if turn_magnitude > 0.0 else YAW_MAX_TOLERANCE_DEGREES)
        # Wrapping an unchanged yaw can introduce ~1e-14 degrees of error.
        # Do not turn that round-off into an even smaller arrival tolerance.
        yaw_tolerance = max(YAW_NUMERICAL_TOLERANCE_DEGREES, yaw_tolerance)
        attempts = []
        result: dict[str, Any] | None = None
        after: list[float] = []
        yaw_error: float | None = None
        error = None
        for attempt in range(1, 4):
            after, yaw_error = [], None
            try:
                result = self.client.set_yaw(target_yaw)
                detail = result.get("result", result) if isinstance(result, dict) else None
                if (not isinstance(result, dict) or result.get("ok") is not True
                        or not isinstance(detail, dict) or detail.get("ok") is False):
                    raise RuntimeError("Recorder did not confirm the turn request.")
                time.sleep(max(0.0, float(self.args.post_action_pause)))
                after = live_pose(self.client)
                yaw_error = self._yaw_error(after[4], target_yaw)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                attempts.append({"attempt": attempt, "pose": after, "yaw_error_degrees": None,
                                 "server_result": result, "error": error})
                break
            attempts.append({"attempt": attempt, "pose": after, "yaw_error_degrees": yaw_error, "server_result": result})
            if abs(yaw_error) <= yaw_tolerance:
                break
        if after:
            self.memory.update_pose(after)
        before_yaw = before[4]
        after_text = f"{after[4]:.3f}" if after else "unknown"
        error_text = f"{yaw_error:.3f}" if yaw_error is not None else "unknown"
        success = error is None and yaw_error is not None and abs(yaw_error) <= yaw_tolerance
        return ToolResult(
            success,
            f"{action}: yaw {before_yaw:.3f} -> {after_text}, target={target_yaw:.3f}, "
            f"error={error_text}, tolerance={yaw_tolerance:.6g}, pose={format_pose(after)}" + (f", failure={error}" if error else ""),
            {
                "before": before,
                "after": after,
                "target_yaw": target_yaw,
                "yaw_error_degrees": yaw_error,
                "yaw_tolerance_degrees": yaw_tolerance,
                "error": error,
                "attempts": attempts,
                "server_result": result,
                "settle_before_turn": settle_before_turn,
                **extra,
            },
        )

    def _stop_nav_and_wait_settled(self, reason: str) -> dict[str, Any]:
        result = stop_and_settle(self.client, **self._settle_options())
        result["reason"] = reason
        self._nav_may_be_active = not bool(result.get("settled"))
        return result

    def _wait_for_rgbd_stability(self) -> dict[str, Any]:
        """Require fresh, stationary 3D poses for 10 s before RGBD/SAM work."""
        stable_required = 10.0
        threshold_cm = 1.0  # physics/numerical jitter tolerance, not a travel radius
        poll_seconds = 0.5
        timeout = 60.0
        started = time.monotonic()
        stable_since = None
        previous_sample_at = None
        window: list[list[float]] = []
        samples: list[dict[str, Any]] = []
        pose: list[float] = []
        initial_pose: list[float] | None = None
        settled = False
        error = None
        while time.monotonic() - started < timeout:
            try:
                response = self.client.get_json("/api/agent_pose")
                result = response.get("result", response)
                if response.get("ok") is False or result.get("ok") is False:
                    raise RuntimeError("Recorder refused the live ego pose read")
                raw_pose = result.get("pose")
                if not isinstance(raw_pose, (list, tuple)) or len(raw_pose) < 3:
                    raise ValueError("Recorder returned an incomplete ego pose")
                pose = [float(v) for v in raw_pose]
                if not all(math.isfinite(v) for v in pose):
                    raise ValueError("Recorder returned non-finite ego coordinates")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                break  # Fail closed: no snapshot, segmentation or navigation.
            now = time.monotonic()
            if initial_pose is None:
                initial_pose = list(pose)
            drift = max((math.dist(pose[:3], p[:3]) for p in window), default=0.0)
            if (stable_since is None or drift > threshold_cm
                    or (previous_sample_at is not None and now - previous_sample_at > 2.0)):
                stable_since = now
                window = []
            window.append(pose)
            previous_sample_at = now
            stable_for = now - stable_since
            samples.append({"t": round(now - started, 3), "pose": pose,
                            "window_drift_cm": round(drift, 3),
                            "stable_for_seconds": round(stable_for, 3)})
            if stable_for >= stable_required:
                displacement_from_start = math.dist(pose[:3], initial_pose[:3]) if initial_pose else 0.0
                if displacement_from_start > 5.0:
                    error = (
                        "The ego position changed after the stability window began. This bounding box was discarded; "
                        "inspect the latest image before calling the tool again."
                    )
                    settled = False
                else:
                    settled = True
                break
            time.sleep(poll_seconds)
        self._nav_may_be_active = not settled
        return {
            "reason": "navigate_to_segmented_target:before_snapshot",
            "settled": settled, "pose": pose, "initial_pose": initial_pose, "error": error,
            "displacement_from_start_cm": (
                round(math.dist(pose[:3], initial_pose[:3]), 3)
                if pose and initial_pose else None
            ),
            "mode": "live_xyz_window_stability", "stable_required_seconds": stable_required,
            "threshold_cm": threshold_cm, "timeout_seconds": timeout,
            "elapsed_seconds": round(time.monotonic() - started, 3), "samples": samples,
        }

    def _settle_options(self) -> dict[str, float]:
        poll_seconds = max(0.1, float(self.args.navigate_poll_seconds))
        stable_required = max(float(self.args.post_action_pause), poll_seconds * 2.0)
        return {"seconds": stable_required, "poll": poll_seconds,
                "timeout": max(5.0, stable_required + poll_seconds, float(self.args.navigate_stall_seconds)),
                "threshold_cm": min(2.0, max(1.0, float(self.args.navigate_stall_progress_cm)))}

    def _wait_until_pose_stable(self, reason: str) -> dict[str, Any]:
        result = wait_for_stable_pose(self.client, **self._settle_options())
        result.update(reason=reason, stop_result=None, stop_error=None)
        self._nav_may_be_active = not bool(result.get("settled"))
        return result

    def _ensure_not_navigating(self, reason: str) -> dict[str, Any]:
        if self._nav_may_be_active:
            return self._stop_nav_and_wait_settled(reason)
        result = self._stop_nav_light(reason)
        if not result.get("settled"):
            return self._stop_nav_and_wait_settled(reason)
        return result

    def _stop_nav_light(self, reason: str) -> dict[str, Any]:
        return self._wait_until_pose_stable(reason)

    def _sync_look_forward_yaw(self) -> None:
        self._look_forward_yaw = self._current_yaw()

    def _current_yaw(self) -> float | None:
        try:
            pose = self.client.pose()
        except Exception:
            return None
        if len(pose) < 6:
            return None
        return float(pose[4])

    @staticmethod
    def _wrap_yaw(yaw: float) -> float:
        return (float(yaw) + 180.0) % 360.0 - 180.0

    @classmethod
    def _yaw_error(cls, actual: float, target: float) -> float:
        return cls._wrap_yaw(float(actual) - float(target))

    def _with_current_yaw(self, result: ToolResult) -> ToolResult:
        pose = result.data.get("pose") or self.client.pose()
        yaw_text = f"Current yaw: {float(pose[4]):.1f}" if len(pose) >= 6 else "Current yaw: unknown"
        output = result.output
        if "Current yaw:" not in output:
            output = output + "\n" + yaw_text
        data = dict(result.data)
        data["yaw"] = float(pose[4]) if len(pose) >= 6 else None
        return ToolResult(result.success, output, data)

    @staticmethod
    def _perception_has_target(perception: Any) -> bool:
        if not isinstance(perception, dict):
            return False
        if str(perception.get("target_visible") or "").lower() == "yes":
            return True
        visible_people = str(perception.get("visible_people") or "").strip()
        return bool(visible_people)

    def _remember_observation_target(self, result: ToolResult, observed_yaw: float | None, source: str, query: str) -> None:
        perception = result.data.get("perception")
        if observed_yaw is None or not self._perception_has_target(perception):
            return
        direction = str(perception.get("target_direction") or "unknown").lower()
        target_yaw = self._wrap_yaw(float(observed_yaw) + PERCEPTION_DIRECTION_OFFSETS.get(direction, 0.0))
        self._last_observed_target = {
            "source": source,
            "query": query,
            "observed_yaw": float(observed_yaw),
            "target_yaw": target_yaw,
            "target_direction": direction,
            "target_distance": perception.get("target_distance"),
            "target_description": perception.get("target_description"),
            "visible_people": perception.get("visible_people"),
            "pose": result.data.get("pose"),
            "time": time.time(),
        }

    def _extract_target_info(
        self,
        perception: Any,
        observed_yaw: float,
        direction_key: str,
        label: str,
    ) -> dict[str, Any] | None:
        if not self._perception_has_target(perception):
            return None
        assert isinstance(perception, dict)
        target_direction = str(perception.get("target_direction") or "unknown").lower()
        target_yaw = self._wrap_yaw(float(observed_yaw) + PERCEPTION_DIRECTION_OFFSETS.get(target_direction, 0.0))
        distance = str(perception.get("target_distance") or "unknown").lower()
        score = {"near": 4, "middle": 3, "far": 2, "unknown": 1}.get(distance, 1)
        if str(perception.get("target_visible") or "").lower() == "yes":
            score += 2
        if str(perception.get("visible_people") or "").strip():
            score += 1
        summary = str(perception.get("summary") or perception.get("target_description") or perception.get("visible_people") or "")
        return {
            "score": score,
            "direction": direction_key,
            "label": label,
            "observed_yaw": float(observed_yaw),
            "target_yaw": target_yaw,
            "target_direction": target_direction,
            "target_distance": distance,
            "target_description": perception.get("target_description"),
            "visible_people": perception.get("visible_people"),
            "summary": summary[:220],
        }

    @staticmethod
    def _format_sweep_summary(label: str, yaw: float, perception: Any, turn_ok: bool) -> str:
        if not isinstance(perception, dict) or not perception:
            return f"[{label} yaw={yaw:.1f}] turn_ok={turn_ok} perception=none"
        fields = {
            "target_visible": perception.get("target_visible"),
            "target_direction": perception.get("target_direction"),
            "target_distance": perception.get("target_distance"),
            "walkable_direction": perception.get("walkable_direction"),
            "path_clear": perception.get("path_clear"),
            "visible_people": perception.get("visible_people"),
            "summary": perception.get("summary"),
        }
        text = ", ".join(f"{k}={v}" for k, v in fields.items() if v not in (None, ""))
        return f"[{label} yaw={yaw:.1f}] turn_ok={turn_ok} {text[:420]}"

    def _navmesh_to_location(self, target: list[float], *, label: str, mode: str) -> ToolResult:
        pre_settle = self._ensure_not_navigating(f"{mode}:pre")
        if not pre_settle.get("settled"):
            return ToolResult(False, f"{mode}: failed to stop previous navigation; new navigation was not started.", {"settle": pre_settle})
        before = live_pose(self.client)
        try:
            check = self.client.post_json("/api/check_path", {"location": target})
            path_info = check.get("result", check)
            if (check.get("ok") is False or path_info.get("reachable") is False
                    or not valid_path(path_info.get("path"))):
                return ToolResult(False, f"{mode}: no reachable NavMesh path to the target; navigation was not started.",
                                  {"before": before, "target": target, "path_check": check,
                                   "settle_before": pre_settle, "navigation_started": False})
        except Exception as exc:
            return ToolResult(False, f"{mode}: path check failed; navigation was not started: {exc}",
                              {"target": target, "navigation_started": False})
        nav_result, nav_wait, settle, nav_error = self._navigate_with_stop(before, target, mode)
        after = settle.get("pose") or nav_wait.get("pose") or self.client.pose()
        self._look_forward_yaw = float(after[4]) if len(after) >= 6 else self._look_forward_yaw
        moved = self.dist2d(before, after)
        remaining = self.dist2d(after, target)
        self.memory.update_pose(after)
        if settle.get("settled") and moved >= float(self.args.auto_route_anchor_min_move_cm):
            self.memory.record_route_anchor(after, kind="auto_route", label=f"{mode} pose", stable=True)

        path_info = nav_result.get("result", nav_result) if isinstance(nav_result, dict) else {}
        path_points = path_info.get("path_points") if isinstance(path_info, dict) else None
        requested_arrival_radius = float(self.args.navigate_arrival_radius_cm)
        success_radius = float(self.args.success_radius)
        path_end_remaining = self._path_end_remaining(after, path_info)
        reached_requested_target = remaining <= success_radius
        reached_path_end = path_end_remaining is not None and path_end_remaining <= success_radius
        arrived = remaining <= requested_arrival_radius
        stalled = bool(nav_wait.get("stalled"))
        settled = bool(settle.get("settled"))
        self._nav_may_be_active = not settled
        success = settled and reached_requested_target and not nav_error and not nav_wait.get("timeout")
        if stalled and not (reached_requested_target or reached_path_end):
            success = False
        if success:
            self._record_arrival(label, remaining)
        else:
            self._record_event(
                {
                    "type": "arrival_attempt",
                    "label": label,
                    "distance": round(remaining, 2),
                    "path_end_distance": round(path_end_remaining, 2) if path_end_remaining is not None else None,
                    "success": False,
                }
            )
        path_end_text = f", path_end_remaining={path_end_remaining:.1f}cm" if path_end_remaining is not None else ""
        return ToolResult(
            success,
            (
                f"{mode}: label={label}, moved={moved:.1f}cm, remaining={remaining:.1f}cm{path_end_text}, "
                f"arrived={arrived}, reached_requested_target={reached_requested_target}, reached_path_end={reached_path_end}, "
                f"stalled={stalled}, settled={settled}, path_points={path_points}, pose={format_pose(after)}, error={nav_error}"
            ),
            {
                "mode": mode,
                "label": label,
                "navigation_mode": "navmesh",
                "before": before,
                "after": after,
                "target": target,
                "moved_cm": moved,
                "remaining_cm": remaining,
                "path_end_remaining_cm": path_end_remaining,
                "arrived": arrived,
                "reached_requested_target": reached_requested_target,
                "reached_path_end": reached_path_end,
                "stalled": stalled,
                "settled": settled,
                "path_points": path_points,
                "nav_result": nav_result,
                "nav_error": nav_error,
                "settle_before": pre_settle,
                "nav_wait": nav_wait,
                "settle": settle,
                "samples": nav_wait.get("samples", [])[-10:],
                "collision_or_blocked": (stalled and remaining > float(self.args.success_radius)) or not settled,
            },
        )

    def _navigate_with_stop(self, before: list[float], target: list[float], mode: str):
        """Even a failed HTTP call may have started UE movement: always cancel it."""
        nav_result, nav_wait, error = {}, {}, None
        self._nav_may_be_active = True
        try:
            nav_result = self.client.navigate(target)
            detail = nav_result.get("result", nav_result)
            if (nav_result.get("ok") is False or detail.get("ok") is False
                    or detail.get("started") is False or not valid_path(detail.get("path"))):
                error = "navigation_rejected_or_no_path"
            else:
                nav_wait = self._wait_for_nav_target(before, target, mode)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            settle = self._stop_nav_and_wait_settled(f"{mode}:after_navigation")
        return nav_result, nav_wait, settle, error

    def _path_end_remaining(self, pose: list[float], path_info: Any) -> float | None:
        if not isinstance(path_info, dict):
            return None
        path = path_info.get("path")
        if not isinstance(path, list) or not path:
            return None
        last = path[-1]
        if not isinstance(last, list) or len(last) < 2:
            return None
        return self.dist2d(pose, last)

    def _nav_arrival_radius(self, before: list[float], target: list[float], mode: str) -> float:
        radius = float(self.args.navigate_arrival_radius_cm)
        if mode == "navigate_forward":
            # Fix this tolerance at navigation start, including any shortened
            # candidate target. Recomputing from remaining distance cannot arrive.
            radius = min(radius, self.dist2d(before, target) / 3.0)
        return radius

    def _wait_for_nav_target(self, before: list[float], target: list[float], mode: str) -> dict[str, Any]:
        arrival_radius = self._nav_arrival_radius(before, target, mode)
        started = time.time()
        last_pose = before
        last_progress_time = started
        samples: list[dict[str, Any]] = []
        arrived = False
        stalled = False
        timeout = False
        pose = before

        while time.time() - started < float(self.args.navigate_forward_timeout):
            time.sleep(float(self.args.navigate_poll_seconds))
            pose = live_pose(self.client)
            moved_total = self.dist2d(before, pose)
            moved_since_last = self.dist2d(last_pose, pose)
            remaining = self.dist2d(pose, target)
            samples.append(
                {
                    "t": round(time.time() - started, 2),
                    "pose": pose,
                    "moved_total_cm": round(moved_total, 1),
                    "moved_since_last_cm": round(moved_since_last, 1),
                    "remaining_cm": round(remaining, 1),
                }
            )
            if remaining <= arrival_radius:
                arrived = True
                break
            if moved_since_last >= float(self.args.navigate_stall_progress_cm):
                last_progress_time = time.time()
                last_pose = pose
            elif time.time() - last_progress_time >= float(self.args.navigate_stall_seconds):
                stalled = True
                break
        else:
            timeout = True

        return {
            "mode": mode,
            "arrived": arrived,
            "stalled": stalled,
            "timeout": timeout,
            "pose": pose,
            "target": target,
            "remaining_cm": self.dist2d(pose, target),
            "arrival_radius_cm": arrival_radius,
            "elapsed_seconds": round(time.time() - started, 2),
            "samples": samples,
        }
