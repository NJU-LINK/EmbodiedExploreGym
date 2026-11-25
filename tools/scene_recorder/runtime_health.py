"""Recorder liveness checks, independent of model/tool success or agent motion."""
from __future__ import annotations

import json
import time
import urllib.request


class EnvironmentUnavailable(RuntimeError):
    """Fatal infrastructure failure; must not be retried as an agent action."""


def require_healthy_state(state, stale_seconds=120.0):
    if state.get('error'):
        raise EnvironmentUnavailable(str(state['error']))
    if state.get('loop_alive') is False:
        raise EnvironmentUnavailable('Recorder environment loop is not alive')
    if state.get('ready') is not True:
        raise EnvironmentUnavailable('Recorder environment is no longer ready')
    age = state.get('frame_age_seconds')
    if age is not None and float(age) >= stale_seconds:
        raise EnvironmentUnavailable(f'Recorder frames have not updated for {float(age):.1f}s')


def read_state(base_url, timeout=2.0):
    # Local recorder traffic must not go through an HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(base_url.rstrip('/') + '/api/state', timeout=timeout) as response:
        state = json.loads(response.read().decode('utf-8'))['state']
    if not isinstance(state, dict):
        raise ValueError('Recorder returned a non-object state')
    return state


class RecorderWatchdog:
    """Allow startup/transient disconnects, but never accept a dead/stale worker.

    Progress means a new environment step/frame, not a changed pose or JPEG.
    Older recorders without heartbeat fields are supported via their step count.
    """
    def __init__(self, startup_seconds=600.0, disconnect_seconds=30.0,
                 stale_seconds=120.0):
        self.started = time.monotonic()
        self.startup_seconds = startup_seconds
        self.disconnect_seconds = disconnect_seconds
        self.stale_seconds = stale_seconds
        self.seen_ready = False
        self.disconnected_since = None
        self.progress = None
        self.progress_at = self.started
        self.session_id = None

    def observe(self, state=None, error=None):
        now = time.monotonic()
        if error is not None:
            if self.disconnected_since is None:
                self.disconnected_since = now
            if self.seen_ready and now - self.disconnected_since >= self.disconnect_seconds:
                raise EnvironmentUnavailable(f'Recorder HTTP unavailable: {error}')
        else:
            self.disconnected_since = None
            if state.get('error') or state.get('loop_alive') is False:
                raise EnvironmentUnavailable(str(state.get('error') or 'Recorder environment loop exited'))
            if state.get('ready'):
                require_healthy_state(state, self.stale_seconds)
                session = state.get('session_id')
                if self.seen_ready and session != self.session_id:
                    raise EnvironmentUnavailable('Recorder session changed during episode')
                self.session_id = session
                progress = (state.get('frame_seq'), state.get('step'))
                if not self.seen_ready or progress != self.progress:
                    self.progress, self.progress_at = progress, now
                elif now - self.progress_at >= self.stale_seconds:
                    raise EnvironmentUnavailable('Recorder environment step/frame stopped advancing')
                self.seen_ready = True
            elif self.seen_ready:
                raise EnvironmentUnavailable('Recorder lost ready state during episode')
        if not self.seen_ready and now - self.started >= self.startup_seconds:
            raise EnvironmentUnavailable('Recorder startup health deadline exceeded')
