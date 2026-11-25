"""Resolve per-task agent options without importing UE or exposing task truth."""
import argparse
import json
import math
from pathlib import Path

ROUTE_RETURN_PROFILE = "spatial_memory_return_v2"
GROUNDED_ROUTE_PROFILE = "constraint_route_v2"
ROUTE_RETURN_TOOLS = frozenset({
    "navigate_forward", "turn_left", "turn_right", "look_left", "look_right",
    "look_back", "look_forward", "adjust_view", "reset_view", "set_yaw",
    "observe_sweep", "observation", "get_pos", "talk_to_npc", "report_to_npc", "finish_task",
})


def is_route_return(task):
    return task.get("evaluator", {}).get("profile") == ROUTE_RETURN_PROFILE


def is_grounded_route(task):
    return task.get("evaluator", {}).get("profile") == GROUNDED_ROUTE_PROFILE


def task_tool_schemas(task, schemas):
    if is_route_return(task):
        return [s for s in schemas if s["function"]["name"] in ROUTE_RETURN_TOOLS]
    if is_grounded_route(task):
        labels = task.get("agent_input", {}).get("station_names", [])
        schema = {"type": "function", "function": {
            "name": "confirm_station",
            "description": "Stop at the inspection station you believe you have reached and register arrival. Judge the station identity and location visually. The tool records the actual pose without revealing correctness. Passing through a station does not register a visit; the first registration is used for ordering constraints.",
            "parameters": {"type": "object", "properties": {
                "station": {"type": "string", "enum": labels,
                            "description": "Inspection station name from the instructions."}},
                "required": ["station"], "additionalProperties": False}}}
        output = [s for s in schemas if s["function"]["name"] not in {"confirm_station", "cross_nearby_door"}]
        return output + [schema]
    return schemas


def agent_options(task, *, navigation_mode="teleport", interaction_radius="400", door_config="auto"):
    evaluator = task.get("evaluator", {})
    if is_grounded_route(task):
        door_config = "off"
    if is_route_return(task) or (task.get("task_family") == "npc_search" and evaluator.get("profile") == "npc_search_v1"):
        profile = evaluator["profile"]
        units = evaluator.get("evaluation_units", [])
        if len(units) != 1 or not isinstance(units[0], dict):
            raise ValueError(f"{profile} requires exactly one evaluation unit")
        check = units[0].get("check", {})
        radius = check.get("interaction_radius_cm")
        if check.get("type") != ("route_return" if is_route_return(task) else "npc_search") or isinstance(radius, bool) or not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius <= 0:
            raise ValueError(f"{profile} requires a positive finite interaction radius")
        navigation_mode, interaction_radius, door_config = "navmesh", str(radius), "off"
    if navigation_mode not in {"teleport", "navmesh"}:
        raise ValueError("SEMANTIC_GO_TO_MODE must be teleport or navmesh")
    return ["--semantic-go-to-mode", navigation_mode,
            "--npc-interaction-radius", str(interaction_radius),
            "--door-teleport-config", door_config]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--navigation-mode", default="teleport")
    parser.add_argument("--interaction-radius", default="400")
    parser.add_argument("--door-config", default="auto")
    args = parser.parse_args()
    tasks = json.loads(args.tasks.read_text(encoding="utf-8")).get("tasks", [])
    matches = [task for task in tasks if task.get("task_id") == args.task_id]
    if len(matches) != 1:
        parser.error("task id must select exactly one task")
    try:
        options = agent_options(matches[0], navigation_mode=args.navigation_mode,
                                interaction_radius=args.interaction_radius, door_config=args.door_config)
    except ValueError as exc:
        parser.error(str(exc))
    print("\n".join(options))


if __name__ == "__main__":
    main()
