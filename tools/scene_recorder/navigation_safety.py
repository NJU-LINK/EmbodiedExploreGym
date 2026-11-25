"""Navigation acknowledgement and live-pose checks shared by recorder tools."""

import math
import time


def valid_path(path):
    return (isinstance(path, (list, tuple)) and len(path) >= 2
            and all(isinstance(p, (list, tuple)) and len(p) >= 3
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in p[:3])
                    for p in path))


def live_pose(client):
    response = client.get_json('/api/agent_pose')
    detail = response.get('result', response)
    pose = detail.get('pose')
    if (response.get('ok') is False or detail.get('ok') is False
            or not isinstance(pose, (list, tuple)) or len(pose) < 6
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose[:6])):
        raise RuntimeError('Recorder returned no valid live ego pose')
    return [float(v) for v in pose[:6]]


def wait_for_stable_pose(client, *, seconds=1.0, timeout=5.0, poll=0.2, threshold_cm=2.0):
    """Compare against a window anchor, including Z; never accept cached state."""
    started = time.monotonic()
    anchor = None
    since = None
    pose = None
    samples = []
    error = None
    settled = False
    while time.monotonic() - started < timeout:
        try:
            pose = live_pose(client)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            break
        now = time.monotonic()
        if now - started >= timeout:
            error = 'Live pose query exceeded the settle deadline'
            break
        displacement = math.dist(pose[:3], anchor[:3]) if anchor is not None else 0.0
        yaw_delta = abs((pose[4] - anchor[4] + 180) % 360 - 180) if anchor is not None else 0.0
        if anchor is None or displacement > threshold_cm or yaw_delta > 2.0:
            anchor, since = pose, now
        samples.append({'t': round(now - started, 3), 'pose': pose,
                        'delta_cm': round(displacement, 3)})
        samples = samples[-12:]
        if now - since >= seconds:
            settled = True
            break
        time.sleep(poll)
    return {'settled': settled, 'pose': pose, 'samples': samples,
            'mode': 'live_xyz_window_stability', 'error': error,
            'elapsed_seconds': round(time.monotonic() - started, 3),
            'stable_required_seconds': seconds, 'threshold_cm': threshold_cm}


def stop_and_settle(client, **kwargs):
    """Require the real stop endpoint, then verify movement actually ended."""
    stop = None
    try:
        stop = client.stop_nav(hard_stop=True)
        detail = stop.get('result', stop)
        if (stop.get('ok') is not True or detail.get('ok') is False
                or detail.get('mode') != 'goal_replaced_with_current_pose'):
            raise RuntimeError('Hard navigation stop unavailable; restart the updated recorder')
    except Exception as exc:
        return {'settled': False, 'pose': None, 'samples': [], 'stop_result': stop,
                'stop_error': f'{type(exc).__name__}: {exc}', 'mode': 'hard_stop_failed'}
    result = wait_for_stable_pose(client, **kwargs)
    result.update(stop_result=stop, stop_error=None)
    return result
