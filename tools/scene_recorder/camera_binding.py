"""Recorder-side ownership binding for UE5.7 character cameras."""
from __future__ import annotations

import json
import math
import re


def bind_agent_cameras(env):
    """Resolve actor-owned sensors; spatial proximity cannot establish ownership.

    UE5.7 exposes camera indices and stable CID-<actor>-<sensor> identifiers.
    Dummy and ego can overlap during reset, so nearest-camera assignment can
    otherwise select the parked dummy as the agent's first-person view.
    """
    entries = json.loads(env.unrealcv.client.request("vget /cameras/ids"))
    if not isinstance(entries, list):
        raise ValueError("Expected a list of UnrealCV camera identities")
    bindings = {}
    for player in env.player_list:
        pattern = re.compile(r"CID-" + re.escape(player) + r"-[0-9]+")
        matches = [
            item for item in entries
            if isinstance(item, dict)
            and pattern.fullmatch(str(item.get("camera_id", "")))
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one owned camera for {player}, found {len(matches)}"
            )
        camera_index = matches[0].get("index")
        if not isinstance(camera_index, int) or isinstance(camera_index, bool) or camera_index < 0:
            raise ValueError(f"Invalid camera index for {player}: {camera_index!r}")
        if camera_index not in env.unrealcv.cam:
            raise ValueError(f"Camera {camera_index} is missing from the initialized camera map")
        bindings[player] = camera_index
    if len(set(bindings.values())) != len(bindings):
        raise ValueError("Multiple actors resolve to the same camera index")
    # Publish only after every actor has an unambiguous mapping.
    for index, player in enumerate(env.player_list):
        env.cam_list[index] = bindings[player]
        env.agents[player]["cam_id"] = bindings[player]
    return bindings


def validate_ego_camera_pose(api, player, camera_id, max_distance_cm=300.0):
    """Reject detached or parked cameras before exposing a ready ego image."""
    camera_pose = list(api.get_pose(camera_id, newest=True))
    agent_pose = list(api.get_obj_pose(player))
    if any(len(pose) != 6 or not all(math.isfinite(float(x)) for x in pose)
           for pose in (camera_pose, agent_pose)):
        raise ValueError("Camera and ego must have finite six-dimensional poses")
    distance = math.dist(camera_pose[:3], agent_pose[:3])
    if distance > max_distance_cm:
        raise ValueError(
            f"Ego camera {camera_id} is {distance:.1f} cm from {player}; "
            f"expected an attached first-person camera within {max_distance_cm:.1f} cm"
        )
    return {"camera_id": camera_id, "distance_cm": distance}
