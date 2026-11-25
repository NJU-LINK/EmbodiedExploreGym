"""Stop only processes tagged by one capture/evaluation, including detached UE.

RunUnreal starts UE with start_new_session=True, so killing the recorder's
process group does not stop it. An inherited per-capture token survives that
session change and remains available even after the recorder exits.
"""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import time


TOKEN_KEY = "SCENE_APPEARANCE_PROCESS_TOKEN"
RECORDER_TOKEN_KEY = "SCENE_RECORDER_PROCESS_TOKEN"


def validate_token(token, token_key):
    if token_key not in (TOKEN_KEY, RECORDER_TOKEN_KEY):
        raise ValueError('unsupported process token key')
    if not re.fullmatch(r'[0-9a-f]{32}', token):
        raise ValueError('expected a nonempty UUID hex process token')


def process_identity(pid):
    try:
        fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        # State and starttime; ignore zombies which already released resources.
        return None if fields[0] == 'Z' else fields[19]
    except (OSError, IndexError):
        return None


def find_tagged(token, token_key=TOKEN_KEY):
    validate_token(token, token_key)
    marker = f'{token_key}={token}'.encode()
    found = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdecimal() or int(path.name) == os.getpid():
            continue
        try:
            if path.stat().st_uid != os.getuid():
                continue
            pid = int(path.name)
            identity = process_identity(pid)
            if identity and marker in (path / 'environ').read_bytes().split(b'\0'):
                found[pid] = identity
        except (OSError, ValueError):
            continue
    return found


def send_signal(processes, signum):
    for pid, identity in processes.items():
        if process_identity(pid) == identity:
            try:
                os.kill(pid, signum)
            except ProcessLookupError:
                pass


def cleanup(token, grace=5.0, token_key=TOKEN_KEY):
    validate_token(token, token_key)
    seen = {}
    deadline = time.monotonic() + grace
    pending = find_tagged(token, token_key)
    while pending:
        fresh = {pid: identity for pid, identity in pending.items() if seen.get(pid) != identity}
        send_signal(fresh, signal.SIGTERM)
        seen.update(pending)
        if time.monotonic() >= deadline:
            break
        time.sleep(0.1)
        pending = find_tagged(token, token_key)
    forced = sorted(pending)
    send_signal(pending, signal.SIGKILL)
    deadline = time.monotonic() + 3
    while pending and time.monotonic() < deadline:
        time.sleep(0.1)
        pending = find_tagged(token, token_key)
        # Include children forked while shutdown was in progress.
        seen.update(pending)
        send_signal(pending, signal.SIGKILL)
    return {'terminated_pids': sorted(seen), 'forced_pids': forced, 'remaining_pids': sorted(pending)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--token', required=True)
    parser.add_argument('--token-key', choices=[TOKEN_KEY, RECORDER_TOKEN_KEY], default=TOKEN_KEY)
    args = parser.parse_args()
    result = cleanup(args.token, token_key=args.token_key)
    print(json.dumps(result), flush=True)
    return 1 if result['remaining_pids'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
