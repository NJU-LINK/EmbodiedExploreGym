"""Tool definitions and recorder API executor for the new embodied LLM agent."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Iterable

from memory import MapMemory
from standalone_door_teleport_tool import StandaloneDoorTeleportTool, configure_agent_doors
from navigation_safety import stop_and_settle
from task_runtime_options import is_route_return, is_grounded_route, task_tool_schemas, ROUTE_RETURN_TOOLS


@dataclass
class ToolResult:
    success: bool
    output: str
    data: dict[str, Any] = field(default_factory=dict)


def format_pose(pose: Iterable[float]) -> str:
    values = list(pose)
    return "[" + ", ".join(f"{float(v):.1f}" for v in values[:3]) + "]"


VISUAL_TOOL_NAMES = frozenset({"adjust_view", "reset_view", "navigate_to_segmented_target"})


def tool_schemas(*, enable_door_teleport: bool = False, include_visual_tools: bool = True) -> list[dict[str, Any]]:
    schemas = [
        _schema(
            "start_skill",
            "Start a local skill in an isolated context.",
            {
                "skill_name": {"type": "string", "description": "Skill name."},
                "target": {"type": "string", "description": "Skill target."},
            },
            ["skill_name"],
        ),
        _schema(
            "end_skill",
            "End the current local skill.",
            {"reason": {"type": "string", "description": "Reason for ending the skill."}},
            ["reason"],
        ),
        _schema("move_forward", "Move forward with closed-loop movement feedback.", {}),
        _schema("move_back", "Move backward with closed-loop movement feedback.", {}),
        _schema("move_back_small", "Take a short backward step to leave a nearby obstacle.", {}),
        _schema("turn_left", "Turn left by the configured angle.", {}),
        _schema("turn_right", "Turn right by the configured angle.", {}),
        _schema("micro_turn_left", "Make a small left turn.", {}),
        _schema("micro_turn_right", "Make a small right turn.", {}),
        _schema("shift_left", "Shift left by turning left, moving forward briefly, and turning right.", {}),
        _schema("shift_right", "Shift right by turning right, moving forward briefly, and turning left.", {}),
        _schema(
            "navigate_forward",
            "Navigate toward a point projected ahead of the current heading using the shortest reachable NavMesh path. The path can turn or detour around obstacles.",
            {"distance_cm": {"type": "number", "description": "Target distance projected along the current heading in cm; default 1200."}},
        ),
        _schema("open_door", "Try opening a door while facing it at close range.", {}),
        _schema(
            "go_to",
            "Travel to a task-visible or recorded point. Default known-point travel uses teleportation.",
            {"point": {"type": "string", "description": "Destination point name."}},
            ["point"],
        ),
        _schema(
            "record_point",
            "Record the current location in memory.",
            {"point_name": {"type": "string", "description": "Point name."}, "note": {"type": "string", "description": "Note."}},
            ["point_name"],
        ),
        _schema(
            "record_route_anchor",
            "Record a reliable return anchor at the current location.",
            {
                "kind": {"type": "string", "description": "Anchor type, e.g. start, corridor_anchor, doorway_anchor, room_anchor, or last_stable."},
                "label": {"type": "string", "description": "Optional short label."},
            },
        ),
        _schema(
            "go_to_route_anchor",
            "Return to a reliable RouteMemory anchor. Use start_001 to return to the initial anchor; otherwise the latest stable anchor is used.",
            {"anchor_id": {"type": "string", "description": "RouteMemory anchor ID, e.g. start_001; defaults to the latest stable anchor."}},
        ),
        _schema("list_route_anchors", "List reliable RouteMemory anchors.", {}),
        _schema("get_pos", "Get position, nearest known points, and memory summary.", {}),
        _schema(
            "talk_to_npc",
            "Talk to a nearby NPC to obtain information. Both horizontal distance and height difference are checked; approach the person on the same floor.",
            {"message": {"type": "string"}, "target": {"type": "string"}},
            ["message"],
        ),
        _schema(
            "report_to_npc",
            "Report task results to a nearby NPC. Both horizontal distance and height difference are checked. A report counts only when the message is successfully delivered; finish_task does not deliver it.",
            {"message": {"type": "string"}, "target": {"type": "string"}},
            ["message", "target"],
        ),
        _schema(
            "finish_task",
            "Declare task completion and provide the final report.",
            {"summary": {"type": "string"}},
            ["summary"],
        ),
    ]
    if enable_door_teleport:
        schemas.append(StandaloneDoorTeleportTool.tool_schema())
    if include_visual_tools:
        # The NavMesh builder calls us with include_visual_tools=False. Reuse
        # its schemas without changing the legacy movement tool definitions.
        from navmesh_toolset import navmesh_tool_schemas
        schemas.extend(schema for schema in navmesh_tool_schemas()
                       if schema["function"]["name"] in VISUAL_TOOL_NAMES)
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
            },
        },
    }


class SceneToolset:
    """Executes LLM tools through scene_recorder APIs."""

    def __init__(
        self,
        *,
        client: Any,
        task: dict[str, Any],
        tasks_doc: dict[str, Any],
        record_points: list[Any],
        memory: MapMemory,
        dialogue: Any,
        vision: Any | None,
        args: Any,
        dist2d: Callable[[Iterable[float], Iterable[float]], float],
        resolve_point: Callable[..., Any],
    ):
        self.client = client
        self.task = task
        self.tasks_doc = tasks_doc
        self.record_points = record_points
        self.memory = memory
        self.dialogue = dialogue
        self.vision = vision
        self.args = args
        args.route_return_evidence = is_route_return(task)
        if is_grounded_route(task):
            args.door_teleport_config = "off"
        if args.route_return_evidence:
            if not getattr(self, "supports_route_return", False):
                raise ValueError("spatial_memory_return_v2 requires basic_navmesh_llm_agent (route evidence and restricted tools)")
            args.door_teleport_config = "off"
            args.semantic_go_to_mode = "navmesh"
        self.dist2d = dist2d
        self.resolve_point = resolve_point
        self.events: list[dict[str, Any]] = []
        self.tool_events: list[dict[str, Any]] = []
        self.pending_visual_context_messages: list[dict[str, Any]] = []
        self.hidden_npcs: dict[str, dict[str, Any]] = {}
        self.move_step_count = 0
        self.door_teleport_tool, self.door_teleport_info = configure_agent_doors(args, client, tasks_doc)
        self._handlers: dict[str, Callable[[dict[str, Any]], ToolResult]] = {
            "move_forward": lambda a: self._move("move_forward", "w", "move_step_seconds", "forward_step_target_cm"),
            "move_back": lambda a: self._move("move_back", "s", "move_step_seconds", "back_step_target_cm"),
            "move_back_small": lambda a: self._move("move_back_small", "s", "back_step_seconds", "back_small_step_target_cm"),
            "turn_left": lambda a: self._turn("turn_left", "a", "turn_step_seconds"),
            "turn_right": lambda a: self._turn("turn_right", "d", "turn_step_seconds"),
            "micro_turn_left": lambda a: self._turn("micro_turn_left", "a", "micro_turn_step_seconds"),
            "micro_turn_right": lambda a: self._turn("micro_turn_right", "d", "micro_turn_step_seconds"),
            "shift_left": lambda a: self._shift("shift_left", "left"),
            "shift_right": lambda a: self._shift("shift_right", "right"),
            "navigate_forward": lambda a: self.navigate_forward(float(a.get("distance_cm") or self.args.navigate_forward_default_cm)),
            "open_door": lambda a: self.open_door(),
            "go_to": lambda a: self.go_to(str(a.get("point", ""))),
            "record_point": lambda a: self.record_point(str(a.get("point_name", "")), str(a.get("note", ""))),
            "record_route_anchor": lambda a: self.record_route_anchor(str(a.get("kind", "anchor")), str(a.get("label", ""))),
            "go_to_route_anchor": lambda a: self.go_to_route_anchor(str(a.get("anchor_id", ""))),
            "list_route_anchors": lambda a: self.list_route_anchors(),
            "get_pos": lambda a: self.get_pos(),
            "talk_to_npc": lambda a: self.talk_to_npc(str(a.get("message", "")), str(a.get("target", "")), report=False),
            "report_to_npc": lambda a: self.talk_to_npc(str(a.get("message", "")), str(a.get("target", "")), report=True),
            "finish_task": lambda a: self.finish_task(str(a.get("summary", ""))),
            "confirm_station": lambda a: self.confirm_station(str(a.get("station", ""))),
        }
        self._load_visible_points()
        self._initialize_route_memory()
        if self.door_teleport_tool is not None:
            self._handlers["cross_nearby_door"] = self.cross_nearby_door
        self._visual_toolset = None
        from navmesh_toolset import _sam2_depth_nav_enabled
        for name in VISUAL_TOOL_NAMES:
            if name != "navigate_to_segmented_target" or _sam2_depth_nav_enabled():
                self._handlers[name] = lambda a, tool=name: self._execute_visual_tool(tool, a)

    def _execute_visual_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Compose only the visual tools; retain this agent's movement handlers.

        Reuse the tested NavMesh executor and its stop/stability guards. Share
        memory and evidence lists, but keep tool dispatch dictionaries separate.
        """
        if self._visual_toolset is None:
            from navmesh_toolset import NavmeshEgoToolset
            self._visual_toolset = NavmeshEgoToolset(shared_scene=self)
        executor = self._visual_toolset
        executor.move_step_count = self.move_step_count
        try:
            # execute() on the outer toolset records this call exactly once.
            return executor._handlers[name](arguments)
        finally:
            self.move_step_count = executor.move_step_count

    def cross_nearby_door(self, arguments: dict[str, Any] | None = None) -> ToolResult:
        if self.door_teleport_tool is None:
            return ToolResult(False, "Door crossing was not performed: this scene has no active crossing tool. Use the available navigation tools.")
        if arguments:
            return ToolResult(False, "Door crossing was not performed: this tool accepts no arguments. Call with {} near the target door.")
        try:
            result = self.door_teleport_tool.cross_nearby_door()
        except Exception as exc:
            # Detailed exceptions may contain hidden destination coordinates.
            return ToolResult(False, "Door crossing or pose reading failed; arrival is unknown. Inspect the position and image before retrying. Repeated crossing can return to the original side.",
                              {"error": f"{type(exc).__name__}: {exc}"})
        if result.get("after"):
            self.memory.update_pose(result["after"])
        if result.get("ok"):
            self._record_event({"type": "door_crossed", "pair_id": result["plan"]["source"]["pair_id"]})
            return ToolResult(True, "Door crossing succeeded: updated position confirms arrival on the other side of the same door. Observe the surroundings and continue. No additional open_door or crossing call is needed; another crossing can return to the original side.", result)
        explanations = {
            "no_nearby_door_endpoint": "Door crossing was not performed: no supported door is within range. A visible door may still exist. Move closer to the target or find a supported doorway; turning does not reduce the distance.",
            "multiple_nearby_door_endpoints": "Door crossing was not performed: multiple supported doors are in range. Move closer to the intended door and call with empty arguments.",
            "door_out_of_range": "Door crossing was not performed: you left the activation range before execution. Approach the door again.",
            "requested_endpoint_is_not_nearby": "Door crossing was not performed: the selected door is outside activation range. Move closer.",
            "teleport_rejected": "The server rejected the crossing request; displacement was not confirmed. Inspect position and image before continuing.",
            "arrival_out_of_range": "Crossing displacement occurred, but the updated pose is outside the destination tolerance. Inspect position and image before continuing; repeating the crossing may return to the original side.",
            "arrival_pose_unavailable": "Crossing displacement occurred, but no updated pose is available to verify arrival. Call get_pos and inspect the scene before continuing.",
            "arrival_read_exception": "Crossing displacement occurred, but pose reading failed. Call get_pos and inspect the scene before continuing.",
        }
        fallback = (
            "Crossing displacement occurred but arrival was not verified. Inspect position and image before continuing."
            if result.get("executed") is True else
            "Door crossing was not performed: valid pose or activation conditions were unavailable. Inspect position and image."
            if result.get("executed") is False else
            "Door crossing outcome was not confirmed. Inspect position and image before continuing."
        )
        return ToolResult(False, explanations.get(result.get("error"), fallback), result)

    def push_visual_context_message(self, message: dict[str, Any]) -> None:
        """Queue a multimodal message produced by a tool for the next model turn."""

        self.pending_visual_context_messages.append(message)

    def pop_visual_context_messages(self) -> list[dict[str, Any]]:
        """Return and clear pending tool-produced visual messages."""

        messages = self.pending_visual_context_messages[:]
        self.pending_visual_context_messages.clear()
        return messages

    @property
    def visible_point_names(self) -> list[str]:
        return [name for name, point in self.memory.points.items() if point.source == "task_visible"]

    def refresh_hidden_npcs(self) -> None:
        state = self.client.state()
        setup_by_alias = {str(item.get("alias")): item for item in state.get("task_setup", []) if item.get("alias")}
        hidden: dict[str, dict[str, Any]] = {}
        for npc in self.task.get("npc_setup", []):
            alias = str(npc.get("alias") or npc.get("role") or npc.get("spawn_point") or "")
            if not alias:
                continue
            setup = setup_by_alias.get(alias, {})
            loc = list(setup.get("location") or [])
            if len(loc) < 3 and npc.get("spawn_point"):
                loc = list(self.resolve_point(self.record_points, str(npc["spawn_point"])).location)
            hidden[alias] = {"spec": npc, "setup": setup, "location": loc}
        self.hidden_npcs = hidden

    def execute(self, name: str, tool_args: dict[str, Any]) -> ToolResult:
        started = time.time()
        handler = self._handlers.get(name)
        if is_route_return(getattr(self, "task", {})) and name not in ROUTE_RETURN_TOOLS:
            result = ToolResult(False, "This task permits local movement and observation only; the tool was not executed.", {
                "blocked_by_task_profile": "spatial_memory_return_v2"})
        elif handler is None:
            result = ToolResult(False, f"Unknown tool: {name}")
        else:
            try:
                result = handler(tool_args)
            except Exception as exc:
                result = ToolResult(False, f"{type(exc).__name__}: {exc}", {"error": str(exc)})
        self.tool_events.append(
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "tool": name,
                "args": tool_args,
                "success": result.success,
                "output": result.output,
                "data": result.data,
                "duration_s": round(time.time() - started, 3),
            }
        )
        return result

    def _move(self, action: str, key: str, seconds_attr: str, target_attr: str | None = None) -> ToolResult:
        before = self.client.pose()
        before_state = self.client.state()
        target_cm = float(getattr(self.args, target_attr, 0.0)) if target_attr else 0.0
        max_seconds = max(float(getattr(self.args, seconds_attr)), float(getattr(self.args, "move_max_seconds", 0.0)))
        pulse_seconds = max(0.05, float(getattr(self.args, "move_pulse_seconds", max_seconds)))
        held_seconds = 0.0
        self.client.keys(**{key: True})
        try:
            while held_seconds < max_seconds:
                hold = min(pulse_seconds, max_seconds - held_seconds)
                time.sleep(hold)
                held_seconds += hold
                current = self.client.pose()
                moved_so_far = self.dist2d(before, current)
                state = self.client.state()
                if target_cm > 0.0 and moved_so_far >= target_cm:
                    break
                if bool(state.get("collision")):
                    break
                if target_cm <= 0.0 and held_seconds >= float(getattr(self.args, seconds_attr)):
                    break
        finally:
            self.client.keys(**{key: False})
            time.sleep(float(self.args.post_action_pause))
        after = self.client.pose()
        after_state = self.client.state()
        moved = self.dist2d(before, after)
        ue_collision = bool(before_state.get("collision")) or bool(after_state.get("collision"))
        hard_blocked = ue_collision or moved < float(getattr(self.args, "hard_block_min_progress_cm", 5.0))
        short_step = moved < float(self.args.collision_move_threshold_cm)
        self.move_step_count += 1
        self.memory.update_pose(after)
        if hard_blocked:
            self.memory.record_blocked(before, after, action, moved)
        elif action == "move_forward" and moved >= float(self.args.auto_route_anchor_min_move_cm):
            self.memory.record_route_anchor(after, kind="auto_route", label="stable forward pose", stable=True)
        return ToolResult(
            not hard_blocked,
            (
                f"{action}: moved={moved:.1f}cm, target={target_cm:.1f}cm, held={held_seconds:.2f}s, "
                f"collision_or_blocked={hard_blocked}, ue_collision={ue_collision}, short_step={short_step}, "
                f"pose={format_pose(after)}"
            ),
            {
                "before": before,
                "after": after,
                "moved_cm": moved,
                "target_cm": target_cm,
                "held_seconds": held_seconds,
                "collision_or_blocked": hard_blocked,
                "ue_collision": ue_collision,
                "short_step": short_step,
                "move_step_count": self.move_step_count,
            },
        )

    def _turn(self, action: str, key: str, seconds_attr: str) -> ToolResult:
        before = self.client.pose()
        self.client.keys(**{key: True})
        time.sleep(float(getattr(self.args, seconds_attr)))
        self.client.keys(**{key: False})
        time.sleep(float(self.args.post_action_pause))
        after = self.client.pose()
        self.move_step_count += 1
        self.memory.update_pose(after)
        return ToolResult(
            True,
            f"{action}: fixed turn completed, collision_or_blocked=False, pose={format_pose(after)}",
            {"before": before, "after": after, "collision_or_blocked": False, "move_step_count": self.move_step_count},
        )

    def _tap_turn_key(self, key: str) -> None:
        self.client.keys(**{key: True})
        time.sleep(float(self.args.turn_step_seconds))
        self.client.keys(**{key: False})
        time.sleep(float(self.args.post_action_pause))
        self.move_step_count += 1

    def _shift(self, action: str, side: str) -> ToolResult:
        before = self.client.pose()
        if side == "left":
            first_key, second_key = "a", "d"
        else:
            first_key, second_key = "d", "a"
        for _ in range(3):
            self._tap_turn_key(first_key)
        move_before = self.client.pose()
        self.client.keys(w=True)
        time.sleep(float(self.args.shift_step_seconds))
        self.client.keys(w=False)
        time.sleep(float(self.args.post_action_pause))
        move_after = self.client.pose()
        lateral_moved = self.dist2d(move_before, move_after)
        blocked = lateral_moved < float(self.args.collision_move_threshold_cm)
        self.move_step_count += 1
        for _ in range(3):
            self._tap_turn_key(second_key)
        after = self.client.pose()
        self.memory.update_pose(after)
        if blocked:
            self.memory.record_blocked(move_before, move_after, action, lateral_moved)
        total_moved = self.dist2d(before, after)
        return ToolResult(
            not blocked,
            (
                f"{action}: lateral_moved={lateral_moved:.1f}cm, total_pose_delta={total_moved:.1f}cm, "
                f"collision_or_blocked={blocked}, pose={format_pose(after)}"
            ),
            {
                "before": before,
                "move_before": move_before,
                "move_after": move_after,
                "after": after,
                "moved_cm": lateral_moved,
                "total_moved_cm": total_moved,
                "collision_or_blocked": blocked,
                "move_step_count": self.move_step_count,
            },
        )

    def navigate_forward(self, distance_cm: float) -> ToolResult:
        before = self.client.pose()
        if len(before) < 5:
            return ToolResult(False, f"Current pose lacks yaw; cannot navigate_forward: {before}")
        yaw = math.radians(float(before[4]))
        distance_cm = max(100.0, min(float(distance_cm), float(self.args.navigate_forward_max_cm)))
        forward = (math.cos(yaw), math.sin(yaw))
        right = (-math.sin(yaw), math.cos(yaw))
        target = [
            float(before[0]) + forward[0] * distance_cm,
            float(before[1]) + forward[1] * distance_cm,
            float(before[2]),
        ]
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
                if path_points > 0 and selected is None:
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
        nav_result = self.client.navigate(target)
        started = time.time()
        last_pose = before
        last_progress_time = started
        samples: list[dict[str, Any]] = []
        arrived = False
        stalled = False
        while time.time() - started < float(self.args.navigate_forward_timeout):
            time.sleep(float(self.args.navigate_poll_seconds))
            pose = self.client.pose()
            moved_total = self.dist2d(before, pose)
            moved_since_last = self.dist2d(last_pose, pose)
            remaining = self.dist2d(pose, target)
            samples.append(
                {
                    "t": round(time.time() - started, 2),
                    "pose": pose,
                    "moved_total_cm": round(moved_total, 1),
                    "remaining_cm": round(remaining, 1),
                }
            )
            if remaining <= float(self.args.navigate_arrival_radius_cm):
                arrived = True
                break
            if moved_since_last >= float(self.args.navigate_stall_progress_cm):
                last_progress_time = time.time()
                last_pose = pose
            elif time.time() - last_progress_time >= float(self.args.navigate_stall_seconds):
                stalled = True
                break
        self.client.stop_nav()
        time.sleep(float(self.args.post_action_pause))
        after = self.client.pose()
        moved = self.dist2d(before, after)
        self.move_step_count += 1
        self.memory.update_pose(after)
        if moved >= float(self.args.auto_route_anchor_min_move_cm):
            self.memory.record_route_anchor(after, kind="auto_route", label="navmesh forward pose", stable=True)
        path_info = nav_result.get("result", nav_result) if isinstance(nav_result, dict) else {}
        path_points = path_info.get("path_points") if isinstance(path_info, dict) else None
        success = moved >= float(self.args.navigate_min_success_cm) and not stalled
        return ToolResult(
            success,
            (
                f"navigate_forward: target_distance={selected_distance:.1f}cm, lateral_offset={selected_offset:.1f}cm, moved={moved:.1f}cm, "
                f"arrived={arrived}, stalled={stalled}, path_points={path_points}, "
                f"target={format_pose(target)}, pose={format_pose(after)}"
            ),
            {
                "before": before,
                "after": after,
                "target": target,
                "requested_distance_cm": distance_cm,
                "target_distance_cm": selected_distance,
                "target_lateral_offset_cm": selected_offset,
                "moved_cm": moved,
                "arrived": arrived,
                "stalled": stalled,
                "path_points": path_points,
                "nav_result": nav_result,
                "candidates": candidates,
                "samples": samples[-10:],
                "collision_or_blocked": stalled or moved < float(self.args.navigate_min_success_cm),
                "move_step_count": self.move_step_count,
            },
        )

    def open_door(self) -> ToolResult:
        before = self.client.pose()
        self.client.keys(w=True)
        time.sleep(float(self.args.door_press_forward_seconds))
        self.client.keys(w=False)
        for _ in range(int(self.args.door_open_taps)):
            self.client.tap("f", 0.25)
            time.sleep(0.2)
        after = self.client.pose()
        moved = self.dist2d(before, after)
        self.memory.update_pose(after)
        self._record_event({"type": "door_attempt", "distance_moved": round(moved, 2)})
        return ToolResult(
            True,
            f"Approached the door and tried {int(self.args.door_open_taps)} interaction actions; current pose {format_pose(after)}. Inspect the next image to determine whether the door is open and traversable.",
            {"before": before, "after": after},
        )

    def go_to(self, point_name: str) -> ToolResult:
        point = self.memory.get_point(point_name)
        if point is None:
            return ToolResult(False, f"Unknown point: {point_name}. Select a task-visible or available recorded point.")
        settle = stop_and_settle(self.client)
        if not settle.get("settled"):
            return ToolResult(False, "go_to: failed to stop previous navigation; teleportation was not performed.", {"settle": settle})
        pose_arg = point.location + point.rotation if point.rotation else None
        error = None
        try:
            self.client.teleport(point.location, pose=pose_arg)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            after_settle = stop_and_settle(self.client)
        pose = after_settle.get("pose")
        distance = math.dist(pose[:3], point.location[:3]) if pose else None
        tolerance = min(float(self.args.success_radius), float(getattr(self.args, "reset_start_tolerance_cm", 100.0)))
        success = (error is None and bool(after_settle.get("settled"))
                   and distance is not None and distance <= tolerance)
        if pose:
            self.memory.update_pose(pose)
        if success:
            self._record_arrival(point.name, distance)
        distance_text = f"{distance:.1f}cm" if distance is not None else "unknown"
        return ToolResult(
            success,
            (f"Reached {point.name} by go_to/teleport; distance to target approximately {distance_text}; position settled." if success
             else f"go_to: arrival at {point.name} and settling were not confirmed; distance approximately {distance_text}."),
            {"point": point.name, "distance": distance, "pose": pose, "mode": "teleport",
             "settle": settle, "after_settle": after_settle, "error": error},
        )

    def record_point(self, point_name: str, note: str = "") -> ToolResult:
        pose = self.client.pose()
        self.memory.add_point(point_name, pose[:3], pose[3:6], source="memory", note=note)
        recorder_result: dict[str, Any] = {}
        if bool(self.args.write_recorder_points):
            recorder_result = self.client.record(point_name, note=note)
        self.memory.update_pose(pose)
        return ToolResult(True, f"Recorded memory point {point_name}: {format_pose(pose)}.", {"pose": pose, "recorder_result": recorder_result})

    def record_route_anchor(self, kind: str = "anchor", label: str = "") -> ToolResult:
        pose = self.client.pose()
        self.memory.update_pose(pose)
        previous_id = self.memory.current_route_node
        node = self.memory.record_route_anchor(pose, kind=kind or "anchor", label=label, stable=True)
        reused = previous_id == node.id and (node.kind != (kind or "anchor") or (label and node.label != label))
        verb = "Reused nearby RouteMemory anchor" if reused else "Recorded RouteMemory anchor"
        return ToolResult(
            True,
            f"{verb} {node.id}: kind={node.kind}, label={node.label or '-'}, pose={format_pose(node.pose)}.",
            {"node": {"id": node.id, "pose": node.pose, "kind": node.kind, "label": node.label, "reused": reused}, "route_memory": self.memory.to_dict().get("route_memory", {})},
        )

    def go_to_route_anchor(self, anchor_id: str = "") -> ToolResult:
        node = self.memory.get_route_node(anchor_id or None)
        if node is None:
            return ToolResult(False, "No return anchor in RouteMemory; record an anchor first if the tool is available.")
        pose_arg = node.pose if len(node.pose) >= 6 else None
        self.client.teleport(node.pose[:3], pose=pose_arg)
        time.sleep(float(self.args.post_action_pause))
        pose = self.client.pose()
        self.memory.update_pose(pose)
        self.memory.set_current_route_node(node.id)
        distance = self.dist2d(pose, node.pose[:3])
        return ToolResult(
            distance <= float(self.args.success_radius),
            f"Returned to RouteMemory anchor {node.id}({node.kind}/{node.label or '-'}); distance approximately {distance:.1f}cm.",
            {"anchor_id": node.id, "distance": distance, "pose": pose, "route_memory": self.memory.to_dict().get("route_memory", {})},
        )

    def list_route_anchors(self) -> ToolResult:
        return ToolResult(True, self.memory.route_summary(), {"route_memory": self.memory.to_dict().get("route_memory", {})})

    def get_pos(self) -> ToolResult:
        pose = self.client.pose()
        self.memory.update_pose(pose)
        nearest = sorted(
            ((self.dist2d(pose, point.location), name) for name, point in self.memory.points.items()),
            key=lambda item: item[0],
        )[:6]
        return ToolResult(
            True,
            f"Current position {format_pose(pose)}; nearest points: "
            + json.dumps([{"name": name, "distance": round(distance, 1)} for distance, name in nearest], ensure_ascii=False)
            + "\n"
            + self.memory.summary(),
            {"pose": pose, "nearest": nearest, "memory": self.memory.to_dict()},
        )

    def observation(self, query: str) -> ToolResult:
        pose = self.client.pose()
        self.memory.update_pose(pose)
        nearby_points = [
            {"name": point.name, "distance": round(self.dist2d(pose, point.location), 1)}
            for point in self.memory.points.values()
            if self.dist2d(pose, point.location) <= float(self.args.observe_radius)
        ]
        output_parts = [f"Observation query: {query}", f"Current position: {format_pose(pose)}"]
        if nearby_points:
            output_parts.append("Nearby points: " + json.dumps(nearby_points, ensure_ascii=False))
        output_parts.append("Use the first-person image supplied to the main model on each decision to inspect the scene.")
        output = "\n".join(output_parts)
        return ToolResult(
            False,
            output,
            {"pose": pose, "nearby_points": nearby_points, "perception": {}, "disabled_tool": "observation"},
        )

    def talk_to_npc(self, message: str, target: str, *, report: bool) -> ToolResult:
        evidence = {}
        if is_route_return(self.task):
            settle = stop_and_settle(self.client)
            if not settle.get("settled"):
                return ToolResult(False, "Movement has not settled; NPC dialogue was not started.", {"settle": settle})
            pose = settle["pose"]
            evidence = {"settled": True, "pose_observed_at": time.time()}
        else:
            pose = self.client.pose()
        interaction_radius = float(self.args.npc_interaction_radius)
        height_tolerance = float(getattr(self.args, "npc_interaction_height_tolerance", 200.0))
        if is_route_return(self.task) or (self.task.get("task_family") == "npc_search" and self.task.get("evaluator", {}).get("profile") == "npc_search_v1"):
            check = self.task["evaluator"]["evaluation_units"][0]["check"]
            interaction_radius = float(check["interaction_radius_cm"])
            height_tolerance = float(check["height_tolerance_cm"])
        if not all(math.isfinite(v) and v > 0 for v in (interaction_radius, height_tolerance)):
            return ToolResult(False, "Invalid NPC interaction range configuration.")

        def valid_position(value):
            try:
                return len(value) >= 3 and all(math.isfinite(float(v)) for v in value[:3])
            except (TypeError, ValueError):
                return False

        if not valid_position(pose):
            return ToolResult(False, "Invalid current position; cannot verify proximity to the person.")

        def within_range(distance, location):
            return distance <= interaction_radius and abs(float(pose[2]) - float(location[2])) <= height_tolerance

        candidates = []
        for alias, item in self.hidden_npcs.items():
            if target and not self._npc_matches_target(alias, item, target):
                continue
            loc = item.get("location", [])
            if valid_position(loc):
                distance = self.dist2d(pose, loc)
                if within_range(distance, loc):
                    candidates.append((distance, alias))
        if not candidates and target:
            # If only one NPC is nearby, allow interaction even when the LLM used
            
            nearby = []
            for alias, item in self.hidden_npcs.items():
                loc = item.get("location", [])
                if valid_position(loc):
                    distance = self.dist2d(pose, loc)
                    if within_range(distance, loc):
                        nearby.append((distance, alias))
            if len(nearby) == 1:
                candidates = nearby
        candidates.sort()
        if not candidates:
            return ToolResult(False, "No NPC is within the required horizontal and vertical interaction range. Approach the person on the same floor before interacting.")
        distance, alias = candidates[0]
        response = self.dialogue.ask(alias, question=message)
        answer = str(response.get("answer") or "")
        self.memory.record_npc_interaction(alias, message, answer, pose)
        self._record_event({"type": "report" if report else "ask_npc", "target": alias, "distance": round(distance, 2)})
        self._reveal_dialogue_location(response.get("knowledge"))
        return ToolResult(True, f"{alias} replied: {answer}", {
            "alias": alias, "distance": distance, "response": response,
            "pose": list(pose),
            "height_difference_cm": abs(float(pose[2]) - float(self.hidden_npcs[alias]["location"][2])),
            "height_tolerance_cm": height_tolerance,
            "interaction_radius_cm": interaction_radius,
            **evidence,
        })

    def _npc_matches_target(self, alias: str, item: dict[str, Any], target: str) -> bool:
        target_l = target.lower()
        labels = [alias]
        spec = item.get("spec", {}) if isinstance(item.get("spec"), dict) else {}
        for key in ["target_description", "role", "spawn_point", "name"]:
            value = spec.get(key)
            if value:
                labels.append(str(value))
        return any(target_l in label.lower() or label.lower() in target_l for label in labels)

    def confirm_station(self, station: str) -> ToolResult:
        if not is_grounded_route(self.task):
            return ToolResult(False, "This task does not provide inspection station registration.")
        if station not in self.task.get("agent_input", {}).get("station_names", []):
            return ToolResult(False, "Use an inspection station name from the instructions.")
        settle = stop_and_settle(self.client)
        if not settle.get("settled") or not settle.get("pose"):
            return ToolResult(False, "Movement has not settled; registration was not recorded.", {"settle": settle})
        pose = settle["pose"]
        self.memory.update_pose(pose)
        # No hidden station geometry or evaluator success signal is exposed.
        return ToolResult(True, f"Recorded your arrival claim for inspection station {station}; you are responsible for identifying the station and location.", {
            "station": station, "pose": pose, "settled": True,
            "pose_observed_at": time.time(), "profile": "constraint_route_v2"})

    def finish_task(self, summary: str) -> ToolResult:
        evidence = {}
        if is_route_return(self.task):
            settle = stop_and_settle(self.client)
            if not settle.get("settled"):
                return ToolResult(False, "Movement has not settled; task completion was not submitted.", {"settle": settle})
            pose = settle["pose"]
            evidence = {"settled": True, "pose_observed_at": time.time()}
        else:
            pose = self.client.pose()
        self.memory.update_pose(pose)
        self._record_event({"type": "finish_task", "summary": summary, "pose": pose[:3]})
        return ToolResult(
            True,
            summary or "The agent declares task completion based on the instructions and collected evidence.",
            {"finished": True, "mode": "agent_declared", "pose": pose, **evidence},
        )

    def _load_visible_points(self) -> None:
        specs = list(self.task.get("agent_input", {}).get("map_points", []))
        if not specs:
            specs = list(self.task.get("agent_input", {}).get("semantic_map", {}).get("points", []))
        for spec in specs:
            name = spec.get("name")
            if not name:
                continue
            point = self.resolve_point(self.record_points, str(name))
            self.memory.add_point(point.name, point.location, point.rotation, source="task_visible", note=point.note)

    def _initialize_route_memory(self) -> None:
        if self.memory.route_nodes:
            return
        try:
            pose = self.client.pose()
        except Exception:
            return
        self.memory.update_pose(pose)
        self.memory.record_route_anchor(pose, kind="start", label="episode_start", stable=True)

    def _record_event(self, event: dict[str, Any]) -> None:
        item = dict(event)
        item.setdefault("time", datetime.now().isoformat(timespec="seconds"))
        self.events.append(item)

    def _record_arrival(self, label: str, distance: float) -> None:
        self._record_event({"type": "arrived", "label": label, "distance": round(distance, 2)})

    def _reveal_dialogue_location(self, knowledge: Any) -> None:
        if not isinstance(knowledge, str) or not knowledge.endswith("_location"):
            return
        target = knowledge[: -len("_location")]
        if self.memory.get_point(target):
            return
        try:
            point = self.resolve_point(self.record_points, target)
            self.memory.add_point(point.name, point.location, point.rotation, source="dialogue", note=point.note)
        except Exception:
            return

    def _safe_stop_nav(self) -> None:
        try:
            self.client.stop_nav()
        except Exception:
            pass
