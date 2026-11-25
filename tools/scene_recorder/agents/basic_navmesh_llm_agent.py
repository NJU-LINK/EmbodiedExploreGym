#!/usr/bin/env python3
"""Basic NavMesh visual-input LLM agent for ablation experiments.

This entrypoint keeps the NavMesh ego tool surface and first-person visual input, but
removes runtime memory planning, LLM verifier, initial task-plan analysis, and
isolated skill subagents. The LLM may use task-visible semantic points, but it
cannot create new memory points or route anchors through exposed tools.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
import urllib.error
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from textwrap import wrap
from typing import Any

AGENT_DIR = Path(__file__).resolve().parent
TOOL_DIR = AGENT_DIR.parent

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

import embodied_llm_agent as base  # noqa: E402
from memory import MapMemory  # noqa: E402
from navmesh_toolset import NavmeshEgoToolset, navmesh_tool_schemas, _sam2_depth_nav_enabled, _schema  # noqa: E402
from npc_dialogue import ScriptedNpcDialogue  # noqa: E402
from runtime_health import EnvironmentUnavailable, RecorderWatchdog, require_healthy_state  # noqa: E402
from toolset import ToolResult, format_pose  # noqa: E402


HIDDEN_TOOLS = {
    "start_skill",
    "end_skill",
    "record_point",
    "record_route_anchor",
    "go_to_route_anchor",
    "list_route_anchors",
    "observation",
    "align_to_observed_target",
}

# Deliberately limited to optional helpers; task-essential interactions stay available.
ABLATION_TOOLS = frozenset({"go_to", "observe_sweep", "navigate_to_segmented_target", "get_pos"})


def disabled_ablation_tools() -> set[str]:
    names = {x.strip() for x in os.environ.get("EWB_GYM_DISABLED_TOOLS", "").split(",") if x.strip()}
    if names - ABLATION_TOOLS:
        raise ValueError(f"Unsupported Gym ablation tools: {sorted(names - ABLATION_TOOLS)}")
    return names


def target_pos_enabled() -> bool:
    return (os.environ.get("EWB_ENABLE_GET_TARGET_POS") == "1"
            and "go_to" in disabled_ablation_tools())


BASIC_SYSTEM_PROMPT = "You are a NavMesh ego robot executing tasks in an UnrealZoo/UE scene.\n\nUse visual input to make decisions and NavMesh/yaw tools to move and turn. Each decision receives the current first-person image. Previously supplied images remain in the conversation for tracking visual changes and recent movement.\n\n1. Tool results are environment evidence. Do not claim actions that were not executed.\n2. Use go_to for known semantic points visible in the task.\n3. You cannot create runtime memory points, route anchors, or persistent observation and blockage records.\n4. To inspect another direction, call look_left, look_right, look_back, turn_left, turn_right, set_yaw, or observe_sweep. Describing a turn does not execute it.\n5. After navigation, wait for the tool to confirm that movement has settled and inspect the next image. If navigation has not settled, retry later or use get_pos.\n6. To find people, doors, or objects, visit known areas or change the viewing direction, then inspect the next image.\n7. NPC interactions require actual talk_to_npc or report_to_npc calls.\n8. When finished, call finish_task with a summary of executed actions and evidence.\n9. If navigation repeatedly fails or produces little movement, stop repeating the action. Once settled, use adjust_view to inspect obstacles: negative degrees look down and positive degrees look up. Choose the relative angle as needed. Inspect the next image before changing direction, shortening movement, or choosing another route. Use reset_view to restore a level view. Camera adjustment does not move the robot or prove reachability.\n10. When navigate_to_segmented_target is available, select a target in the latest image and supply target, box_xyxy_normalized=[x0,y0,x1,y1] in 0..1, and optional stop_distance_cm. The tool verifies 10 seconds of stability, localizes with SAM2 and depth, and checks the NavMesh path. Failure does not establish arrival. Inspect the latest image and select a new box instead of repeatedly using an old box.\n"


def basic_navmesh_tool_schemas(*, enable_door_teleport: bool = False) -> list[dict[str, Any]]:
    schemas: list[dict[str, Any]] = []
    disabled = disabled_ablation_tools()
    for schema in navmesh_tool_schemas(enable_door_teleport=enable_door_teleport):
        name = schema.get("function", {}).get("name")
        if name in HIDDEN_TOOLS or name in disabled:
            continue
        if name == "go_to":
            schema = _copy_schema_with_description(
                schema,
                "Travel to a known semantic point visible at task initialization. This baseline cannot create new memory points.",
            )
        elif name == "get_pos":
            schema = _copy_schema_with_description(schema, "Get the current position and nearest task-visible known points.")
        elif name == "finish_task":
            schema = _copy_schema_with_description(schema, "Declare task completion and provide the final report. This baseline has no final verifier or planning reflection.")
        schemas.append(schema)
    if target_pos_enabled():
        schemas.append(_schema(
            "get_target_pos",
            "Query coordinates of a task-visible known semantic point; returns [x, y, z] in cm. "
            "This tool does not move the robot. Use movement tools to reach the position.",
            {"point": {"type": "string", "description": "Task-visible known point name."}},
            ["point"],
        ))
    return schemas


def _copy_schema_with_description(schema: dict[str, Any], description: str) -> dict[str, Any]:
    copied = dict(schema)
    function = dict(copied["function"])
    function["description"] = description
    copied["function"] = function
    return copied


class BasicNavmeshToolset(NavmeshEgoToolset):
    """NavMesh toolset with known-point access but no exposed memory growth."""

    supports_route_return = True

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._handlers["get_target_pos"] = lambda a: self.get_target_pos(str(a.get("point", "")))

    def get_target_pos(self, point_name: str) -> ToolResult:
        if not target_pos_enabled():
            return ToolResult(False, "get_target_pos is unavailable.")
        # Exact lookup in the visible map only: never consult hidden record/NPC points.
        point = self.memory.points.get(point_name)
        if point is None or point.source != "task_visible":
            return ToolResult(False, "This point is not in the task-visible map.")
        coordinates = list(point.location[:3])
        return ToolResult(True, json.dumps(coordinates), {"coordinates": coordinates})

    def get_pos(self) -> ToolResult:
        pose = self.client.pose()
        self.memory.update_pose(pose)
        visible_points = [point for point in self.memory.points.values() if point.source == "task_visible"]
        nearest = sorted(
            ((self.dist2d(pose, point.location), point.name) for point in visible_points),
            key=lambda item: item[0],
        )[:6]
        return ToolResult(
            True,
            "Current position "
            + format_pose(pose)
            + "; nearest task-visible points: "
            + json.dumps([{"name": name, "distance": round(distance, 1)} for distance, name in nearest], ensure_ascii=False),
            {"pose": pose, "nearest_visible_points": nearest},
        )

    def _reveal_dialogue_location(self, knowledge: Any) -> None:
        return None


class BasicNavmeshLLMAgent:
    def __init__(
        self,
        llm: base.OpenAICompatibleLLM,
        toolset: BasicNavmeshToolset,
        args: argparse.Namespace,
        agent_events_path: Path | None = None,
    ):
        self.llm = llm
        self.toolset = toolset
        self.args = args
        self.agent_events_path = agent_events_path
        self.step_images_dir = agent_events_path.parent / "step_images" if agent_events_path is not None else None
        self._step_image_index = 0
        self.messages: list[dict[str, Any]] = []
        self.steps: list[base.AgentStep] = []
        self.llm_events: list[dict[str, Any]] = []
        self.final_status = "not_started"

    def run(self, task_language: str) -> str:
        self.environment_error = None
        self.health = RecorderWatchdog(
            disconnect_seconds=float(os.environ.get("ENV_DISCONNECT_TIMEOUT", "30")),
            stale_seconds=float(os.environ.get("ENV_STALE_TIMEOUT", "120")))
        self.health.seen_ready = True  # Agent entry is after recorder readiness/reset.
        self.health_session_initialized = False
        try:
            return self._run(task_language)
        except EnvironmentUnavailable as exc:
            self.environment_error = str(exc)
            self.final_status = "environment_error"
            # Do not ask the model to recover from a dead environment.
            return ""

    def _check_environment(self):
        try:
            state = self.toolset.client.state()
        except (OSError, ValueError) as exc:
            self.health.observe(error=exc)
            return
        if not self.health_session_initialized:
            self.health.session_id = state.get("session_id")
            self.health_session_initialized = True
        self.health.observe(state=state)

    def _run(self, task_language: str) -> str:
        self.messages = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": self._build_task_message(task_language)},
        ]

        idle_turns = 0
        final_answer = ""
        schemas = base.task_tool_schemas(self.toolset.task, basic_navmesh_tool_schemas(
            enable_door_teleport=self.toolset.door_teleport_tool is not None))
        for step in range(int(self.args.max_steps)):
            self._check_environment()
            self.messages[0]["content"] = self._build_system_prompt()
            visual_message, visual_meta = base.build_visual_input_message(
                self.toolset.client,
                self.args,
                f"== Basic NavMesh visual input ==\nStep: {step}\nChoose the next tool or finish the task based on the current first-person image.",
            )
            response = self.llm.chat([*self.messages, visual_message], schemas)
            self._check_environment()
            self.llm_events.append(
                {
                    "step": step,
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "content": response["content"],
                    "tool_calls": response["tool_calls"],
                    "usage": response["usage"],
                    "finish_reason": response["finish_reason"],
                    "timeout_retries": response.get("timeout_retries", 0),
                    "visual_input": visual_meta,
                }
            )
            self._print_event(
                {
                    "step": step,
                    "phase": "llm",
                    "content": response["content"],
                    "tools": [call["function"]["name"] for call in response["tool_calls"]],
                    "timeout_retries": response.get("timeout_retries", 0),
                    "visual_input": visual_meta,
                }
            )
            self.messages.append(visual_message)

            if not response["tool_calls"]:
                idle_turns += 1
                final_answer = response["content"]
                self.messages.append(base.assistant_message(response))
                if idle_turns >= int(self.args.max_idle_turns):
                    self.final_status = "idle_no_tool_call"
                    return final_answer
                self.messages.append({"role": "user", "content": "Choose a tool to continue the task, or call finish_task if it is complete."})
                continue

            idle_turns = 0
            self.messages.append(base.assistant_message(response))
            pending_visual_context: list[dict[str, Any]] = []
            for call in response["tool_calls"]:
                name, tool_args = self._parse_tool_call(call)
                if (name in HIDDEN_TOOLS or name in disabled_ablation_tools()
                        or (name == "get_target_pos" and not target_pos_enabled())):
                    result = ToolResult(False, f"Tool {name} is unavailable in basic_navmesh_llm_agent.")
                else:
                    result = self.toolset.execute(name, tool_args)
                    self._check_environment()
                    pending_visual_context.extend(base.bind_visuals(self.toolset.pop_visual_context_messages(), call["id"],
                                                                   getattr(self.args, "llm_api_mode", "responses") == "responses"))
                self.steps.append(base.AgentStep(len(self.steps), name, tool_args, result.output[:500], result.success))
                self._print_event(
                    {
                        "step": step,
                        "phase": "tool",
                        "tool": name,
                        "args": tool_args,
                        "success": result.success,
                        "output": result.output,
                    }
                )
                self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": result.output})
                if name == "finish_task" and result.success:
                    self.final_status = "success"
                    return result.output
            if pending_visual_context:
                self.messages.extend(pending_visual_context)
                self._print_event(
                    {
                        "step": step,
                        "phase": "visual_context",
                        "source": "tool_pending_visual_context",
                        **base.visual_context_summary(pending_visual_context),
                    }
                )

        self.final_status = "max_steps_exceeded"
        return final_answer or f"Reached the limit of {self.args.max_steps} decision rounds; task unfinished."

    def _build_system_prompt(self) -> str:
        visible = ", ".join(self.toolset.visible_point_names) if self.toolset.visible_point_names else "none"
        system_prompt = BASIC_SYSTEM_PROMPT
        disabled = disabled_ablation_tools()
        if not _sam2_depth_nav_enabled() or "navigate_to_segmented_target" in disabled:
            system_prompt = "".join(line for line in system_prompt.splitlines(keepends=True)
                                    if "navigate_to_segmented_target" not in line)
        if "go_to" in disabled:
            system_prompt = system_prompt.replace(
                "Use go_to for known semantic points visible in the task.",
                "Use the known semantic points visible in the task and approach them with the available movement tools.")
            system_prompt = system_prompt.replace("visit known areas or change the viewing direction", "change the viewing direction")
        if "observe_sweep" in disabled:
            system_prompt = system_prompt.replace(" / observe_sweep", "").replace("/observe_sweep", "")
        if "get_pos" in disabled:
            system_prompt = system_prompt.replace(" or use get_pos", "")
        if target_pos_enabled():
            system_prompt += (
                "\nDirect travel with go_to is disabled. Use get_target_pos to query task-visible point "
                "coordinates [x, y, z] in cm, then reach them with movement tools. A coordinate query does not count as a visit.\n")
            if os.environ.get("SCENE_RECORDER_EVAL_TRAJECTORY_VISITS") == "1":
                system_prompt += (
                    "For this ablation, instructions referring to go_to visits or registration require moving within 200 cm horizontally and 50 cm vertically of a point, "
                    "then remaining settled for at least 2 seconds. The nearest visible point is registered; passing through does not count. "
                    "The initial spawn does not count as a visit. Remaining at one point registers once; leave its range and return to register another visit. "
                    "Receiving updated instructions while stationary does not create another registration. Visit order, cancellation, and prohibited actions still apply.\n")
        return "\n\n".join(
            [
                ("You are an embodied navigation robot. Follow the instructions using navigate_forward for local movement. "
                 "Stop to observe turns and intersections and retain observations along the route. Use camera tools to change direction. "
                 "Approach the target person, talk to them, carry out their instructions, then stop and call finish_task. "
                 "This task has no direct point travel, route anchors, or teleportation tools."
                 if getattr(self.args, "route_return_evidence", False) else system_prompt),
                "== Current state ==",
                f"Movement steps: {self.toolset.move_step_count}; maximum LLM rounds: {self.args.max_steps}",
                f"Task-visible known points: {visible}",
                *(["Unavailable tools in this experiment: " + ", ".join(sorted(disabled)) + ". Use the remaining available tools to complete the task."]
                  if disabled else []),
            ]
        )

    def _build_task_message(self, task_language: str) -> str:
        opening = "Begin from the current first-person image. Previous images remain in the conversation. You may first query get_pos, adjust the view, or visit a known task-visible point."
        if "get_pos" in disabled_ablation_tools():
            opening = opening.replace("get_pos, ", "")
        return "\n\n".join(
            [
                f"Task: {task_language}",
                opening,
            ]
        )

    @staticmethod
    def _parse_tool_call(call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        func = call.get("function", {})
        name = str(func.get("name") or "")
        try:
            args = json.loads(func.get("arguments") or "{}")
            if not isinstance(args, dict):
                args = {}
        except json.JSONDecodeError:
            args = {}
        return name, args

    def _print_event(self, event: dict[str, Any]) -> None:
        item = dict(event)
        item.setdefault("time", datetime.now().isoformat(timespec="seconds"))
        if self.args.save_step_images:
            image_path = self._save_step_image(item)
            if image_path is not None:
                item["image_path"] = str(image_path)
        line = json.dumps(item, ensure_ascii=False)
        print(line, flush=True)
        if self.agent_events_path is not None:
            with self.agent_events_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def _save_step_image(self, event: dict[str, Any]) -> Path | None:
        if self.step_images_dir is None:
            return None
        jpeg = self.toolset.client.read_stream_jpeg("player", timeout=float(self.args.stream_timeout))
        if not jpeg:
            return None
        self.step_images_dir.mkdir(parents=True, exist_ok=True)
        self._step_image_index += 1
        path = self.step_images_dir / f"{self._step_image_index:04d}_step{event.get('step')}_{event.get('phase')}.jpg"
        annotated = base.EmbodiedLLMAgent._annotate_jpeg(jpeg, self._event_overlay_text(event))
        path.write_bytes(annotated or jpeg)
        return path

    @staticmethod
    def _event_overlay_text(event: dict[str, Any]) -> str:
        if event.get("phase") == "tool":
            return "\n".join(
                [
                    f"step={event.get('step')} tool={event.get('tool')} success={event.get('success')}",
                    f"args={json.dumps(event.get('args', {}), ensure_ascii=False)}",
                    str(event.get("output", ""))[:500],
                ]
            )
        lines: list[str] = []
        for line in str(event.get("content", "")).splitlines():
            lines.extend(wrap(line, width=58) or [""])
        return "\n".join([f"step={event.get('step')} phase={event.get('phase')}", f"tools={event.get('tools')}", *lines[:10]])


def redact_result_messages(messages: Any, evidence_dir: Path) -> Any:
    """Support the pinned legacy client and clients that archive inline images."""
    redact = base.redact_inline_images_for_log
    if "evidence_dir" in inspect.signature(redact).parameters:
        return redact(messages, evidence_dir=evidence_dir)
    return redact(messages)


def run(args: argparse.Namespace) -> dict[str, Any]:
    tasks_doc = base.load_tasks(args.tasks)
    record_points = base.load_record_points(args.record)
    task = base.select_task(tasks_doc, args.task_id)
    client = base.RecorderClient(args.base_url, timeout=args.http_timeout)

    if args.reset_task:
        try:
            reset_result = client.reset_task()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise RuntimeError("Recorder server does not provide /api/reset_task. Restart server.py.") from exc
            raise
        if not reset_result.get("ok"):
            raise RuntimeError(f"Recorder task reset failed: {reset_result}")
        base.wait_until_ready(client, args.ready_timeout)

        start = base.resolve_point(record_points, task["start"]["point_name"], task["start"].get("note_contains"))
        if args.teleport_after_reset:
            client.teleport(start.location, pose=start.location + start.rotation if start.rotation else None)
        time.sleep(float(args.reset_settle_seconds))
        pose = client.pose()
        distance = base.dist2d(pose, start.location)
        if distance > float(args.reset_start_tolerance_cm):
            setup = client.state().get("task_setup", [])
            action = "reset+teleport" if args.teleport_after_reset else "reset"
            raise RuntimeError(
                f"Recorder {action} did not place ego near task start: "
                f"pose={pose}, start={start.location}, distance_cm={distance:.1f}, task_setup={setup}"
            )

    run_dir = args.run_dir or args.run_root / datetime.now().strftime("%Y%m%d") / base.safe_name(task["task_id"])
    run_dir.mkdir(parents=True, exist_ok=True)
    args.visual_evidence_dir = run_dir / "model_input_images"
    if args.clean_run_dir:
        base.clean_run_outputs(run_dir)

    memory = MapMemory(region_radius_cm=args.memory_region_radius_cm)
    toolset = BasicNavmeshToolset(
        client=client,
        task=task,
        tasks_doc=tasks_doc,
        record_points=record_points,
        memory=memory,
        dialogue=ScriptedNpcDialogue(task),
        vision=None,
        args=args,
        dist2d=base.dist2d,
        resolve_point=base.resolve_point,
    )
    toolset.refresh_hidden_npcs()
    agent_events_path = run_dir / "agent_events.jsonl"
    agent = BasicNavmeshLLMAgent(base.OpenAICompatibleLLM.for_llm(args), toolset, args, agent_events_path)

    with base.EvidenceRecorder(client, run_dir, args) as evidence:
        answer = agent.run(str(task.get("language", "")))
        if args.min_evidence_seconds > 0 and agent.final_status != "environment_error":
            time.sleep(float(args.min_evidence_seconds))

    # Never issue tail queries against a failed environment or label cached pose
    # as the final state. Preserve partial traces for infrastructure debugging.
    final_state = {}
    if not agent.environment_error:
        try:
            final_state = client.state()
            require_healthy_state(final_state, float(os.environ.get("ENV_STALE_TIMEOUT", "120")))
        except (EnvironmentUnavailable, OSError, ValueError) as exc:
            agent.environment_error = str(exc)
            agent.final_status = "environment_error"
            answer, final_state = "", {}
    result = {
        "task_id": task["task_id"],
        "agent_name": getattr(args, "agent_name", "basic_navmesh_llm_agent"),
        "status": agent.final_status,
        "environment_error": agent.environment_error,
        "answer": answer,
        "model": args.llm_model,
        "visual_input": bool(args.visual_input),
        "door_teleport": toolset.door_teleport_info,
        "vlm_model": None,
        "base_url": args.base_url,
        "environment_setup": final_state.get("task_setup", []),
        "evaluator": task.get("evaluator", {}),
        "events": toolset.events,
        "react_trace": [asdict(step) for step in agent.steps],
        "tool_events": toolset.tool_events,
        "llm_events": agent.llm_events,
        "messages": redact_result_messages(agent.messages, run_dir / "model_input_images"),
        "internal_toolset_memory": memory.to_dict(),
        "skill_runs": [],
        "verifier_events": [],
        "visible_points": toolset.visible_point_names,
        "final_pose": final_state.get("pose"),
        "trajectory_path": str(evidence.trajectory_path),
        "agent_events_path": str(agent_events_path),
        "step_images_dir": str(agent.step_images_dir) if agent.step_images_dir is not None else None,
        "video": dict(evidence.video_status),
        "run_dir": str(run_dir),
        "ablation": {
            "disabled_tools": sorted(disabled_ablation_tools()),
            "enabled_tools": ["get_target_pos"] if target_pos_enabled() else [],
            "uses_known_visible_points": True,
            "uses_runtime_memory_in_prompt": False,
            "uses_skill_subagent": False,
            "uses_llm_verifier": False,
            "uses_initial_environment_plan": False,
        },
    }
    result_path = run_dir / "result.json"
    result["result_path"] = str(result_path)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    args = base.parse_args()
    old_default = TOOL_DIR / "runs" / "embodied_llm_agent"
    if Path(args.run_root) == old_default:
        args.run_root = TOOL_DIR / "runs" / "basic_navmesh_llm_agent"
    args.agent_name = "basic_navmesh_llm_agent"
    args.use_llm_verifier = False
    args.reflect_every_move_steps = 0
    return args


def main() -> int:
    result = run(parse_args())
    if result.get("status") == "environment_error":
        return 3
    return 0 if result.get("answer") else 2


if __name__ == "__main__":
    raise SystemExit(main())
