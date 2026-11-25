# Adapted from UnrealZoo/unrealzoo-gym for EmbodiedExploreGym.
# Modified for benchmark scene registration, runtime isolation, and release packaging.
# See gym_unrealcv/LICENSE for the upstream license.
"""Bounded startup support for UnrealCV versions that ignore request timeouts."""
import math
import os
from pathlib import Path
import queue
import re
import socket
import threading
import time

import unrealcv


class StartupNotReady(RuntimeError):
    pass


def verify_tcp_listener(pid, port, proc_root='/proc'):
    """Fail closed unless this UE process owns the listening IPv4 socket."""
    root = Path(proc_root)
    listeners = set()
    for line in (root / str(pid) / 'net/tcp').read_text().splitlines()[1:]:
        fields = line.split()
        address, number = fields[1].split(':')
        if fields[3] == '0A' and int(number, 16) == port and address in ('00000000', '0100007F'):
            listeners.add(fields[9])
    if not listeners:
        raise StartupNotReady(f'UE pid={pid} has not started TCP port={port}')
    owned = set()
    for fd in (root / str(pid) / 'fd').iterdir():
        try:
            link = os.readlink(fd)
        except FileNotFoundError:
            continue  # UE may close unrelated descriptors during enumeration.
        if link.startswith('socket:['):
            owned.add(link[8:-1])
    if not listeners <= owned:
        raise RuntimeError(f'Refusing UnrealCV TCP port={port}: listener is not owned by UE pid={pid}')


class StartupClient(unrealcv.Client):
    """Keep the installed protocol, but bound connect/receive during startup.

    After the startup deadline is cleared, normal runtime requests are delegated
    unchanged. A timeout closes this connection: late replies must never be
    mistaken for the next request's response.
    """
    def __init__(self, endpoint, deadline, request_timeout=15.0):
        super().__init__(endpoint)
        self.deadline = deadline
        self.request_timeout = request_timeout
        self.last_command = None
        self.last_reply = None

    def remaining(self):
        left = self.request_timeout if self.deadline is None else min(
            self.request_timeout, self.deadline - time.monotonic())
        if left <= 0:
            raise TimeoutError('UnrealCV startup deadline exceeded')
        return left

    def connect(self, timeout=None):
        if self.isconnected():
            return True
        sock = socket.socket(socket.AF_UNIX if isinstance(self.endpoint, str) else socket.AF_INET,
                             socket.SOCK_STREAM)
        self.sock = sock
        try:
            sock.settimeout(self.remaining())
            if not isinstance(self.endpoint, str):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.connect(self.endpoint)
            reply = unrealcv.SocketMessage.ReceivePayload(sock)
            if not reply or not reply.startswith(b'connected'):
                raise ConnectionError(f'Invalid UnrealCV handshake: {reply!r}')
            sock.settimeout(None)
            self.t = threading.Thread(target=self.receive_loop_queue, daemon=True)
            self.t.start()
            return True
        except BaseException:
            self.disconnect()
            raise

    def request(self, message, timeout=5, *, allow_missing_colors=False):
        messages = message if isinstance(message, list) else [message]
        if allow_missing_colors:
            # Only the optional scene-wide startup palette may tolerate absent
            # entries. Pose/image requests and ordinary color callers stay strict.
            if self.deadline is None or any(
                    not isinstance(item, str) or not re.fullmatch(r'vget /object/[^/\s]+/color', item)
                    for item in messages):
                raise ValueError('Optional colors require startup object-color queries only')
        if self.deadline is None:
            return super().request(message, timeout)
        if timeout < 0:
            raise ValueError('Startup commands must request an acknowledgement')
        if not messages:
            return []
        # This API is used by the single environment worker during startup.
        try:
            if not self.isconnected():
                raise ConnectionError('UnrealCV startup socket is closed')
            self.sock.settimeout(self.remaining())
            for item in messages:
                self.last_command = str(item)
                self.last_reply = None
                encoded = item if isinstance(item, bytes) else item.encode('utf-8')
                if not self.send(b'%d:%s' % (self.send_message_id, encoded)):
                    raise ConnectionError(f'Failed to send {self.last_command}')
                self.send_message_id += 1
            self.recv_num_q.put(-len(messages))
            replies = []
            for item in messages:
                self.last_command = str(item)
                reply = self.recv_data_q.get(timeout=self.remaining())
                self.last_reply = reply
                if reply is None:
                    raise ConnectionError(f'No reply for {item}')
                replies.append(reply)
            # Drain all replies before raising, so a retry cannot consume the
            # tail of a previous batch. Preserve the offending command verbatim.
            for i, (item, reply) in enumerate(zip(messages, replies)):
                if isinstance(reply, str) and reply.lower().startswith('error'):
                    self.last_command, self.last_reply = str(item), reply
                    if allow_missing_colors and reply.strip().lower() == 'error can not find object':
                        # The reply was received; this is not a transport timeout.
                        # Preserve its slot so later colors cannot shift objects.
                        replies[i] = None
                        continue
                    if any(word in reply.lower() for word in ('unknown command', 'unrecognized command', 'not supported')):
                        raise RuntimeError(f'Unsupported UnrealCV command: {item}: {reply}')
                    raise StartupNotReady(f'{item}: {reply}')
            return replies if isinstance(message, list) else replies[0]
        except (OSError, queue.Empty):
            self.disconnect()
            raise TimeoutError(f'UnrealCV startup request failed: {self.last_command}; reply={self.last_reply!r}')
        finally:
            if self.sock is not None:
                self.sock.settimeout(None)


def valid_pose(values, count):
    return (isinstance(values, (list, tuple)) and len(values) == count
            and all(math.isfinite(float(value)) for value in values))
