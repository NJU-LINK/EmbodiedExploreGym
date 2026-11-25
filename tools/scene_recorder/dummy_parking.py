"""Stable reserved-pawn parking without changing ego/NPC physics or indices."""
import math
import time
import uuid


def park_dummy(api, agent_name, location, rotation=None, support_name=None, timeout=15.0):
    """Give the reserved pawn its own hidden floor, then verify actual stability.

    Current UE player assets keep CharacterMovement gravity with set_phy 0;
    set_phy 1 can relocate the pawn to a safepoint. Neither is a freeze API.
    The support is outside task space at the internal dummy point, not annotated,
    and reused on reset. Collision stays enabled; hide only removes rendering.
    """
    if len(location) < 3 or not all(math.isfinite(float(x)) for x in location[:3]):
        raise ValueError('Invalid dummy parking location')
    deadline = time.monotonic() + timeout
    client = api.client
    old_deadline = getattr(client, 'deadline', None)
    client.deadline = min(old_deadline, deadline) if old_deadline is not None else deadline
    replies = []

    def request(command):
        reply = client.request(command)
        replies.append({'command': command, 'reply': reply})
        if reply is None or str(reply).lower().startswith(('error', 'unknown')):
            raise RuntimeError(f'Dummy parking command rejected: {command}: {reply!r}')
        return reply

    try:
        if support_name is None:
            support_name = 'recorder_dummy_support_' + uuid.uuid4().hex[:12]
            request(f'vset /objects/spawn_cube_wo_annotation {support_name}')
        # Engine cube is 100 cm on each side; top sits 98.15 cm below
        # the recorded capsule centre, matching the player used by this recorder.
        x, y, z = map(float, location[:3])
        request(f'vset /object/{support_name}/scale 4 4 1')
        request(f'vset /object/{support_name}/location {x} {y} {z - 148.15}')
        request(f'vset /object/{support_name}/hide')
        # The reserved controlled pawn has no autonomous NPC controller. Do not
        # call the legacy set_random wrapper: this UE asset rejects its argument.
        request(f'vbp {agent_name} set_move 0 0')
        request(f'vset /object/{agent_name}/hide')
        request(f'vset /object/{agent_name}/location {x} {y} {z}')
        if rotation and len(rotation) == 3:
            request(f'vset /object/{agent_name}/rotation ' + ' '.join(map(str, rotation)))
        samples = []
        stable_since = None
        origin = None
        while time.monotonic() < deadline:
            pose = list(api.get_obj_pose(agent_name))
            if len(pose) != 6 or not all(math.isfinite(float(v)) for v in pose):
                raise RuntimeError(f'Dummy returned invalid pose: {pose!r}')
            samples.append(pose)
            near = math.dist(pose[:3], [x, y, z]) <= 15
            if not near or origin is None or stable_since is None or math.dist(pose[:3], origin) > 1:
                origin, stable_since = pose[:3], time.monotonic() if near else None
            elif stable_since is not None and time.monotonic() - stable_since >= 2:
                return dict(mode='hidden_support', support_name=support_name, verified_pose=pose,
                            samples=samples, replies=replies)
            time.sleep(0.2)
        raise TimeoutError(f'Dummy did not remain at its parking point; last pose={samples[-1:]}')
    finally:
        client.deadline = old_deadline
