"""Run a recorder with a private UnrealCV config/socket and a host port lease."""
import argparse
import configparser
import errno
import fcntl
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import tempfile


def reserve_port(lock_dir, ports=None):
    """Keep an advisory lease until bwrap exits; also reject occupied TCP ports.

    Four-digit ports are required by the installed RunUnreal.read_port(). Locks
    live outside the private /tmp namespace and must never be unlinked.
    """
    lock_dir = Path(lock_dir)
    lock_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if ports is None:
        ports = list(range(9000, 10000))
        random.SystemRandom().shuffle(ports)
    for port in ports:
        lease = (lock_dir / f'{port}.lock').open('a+')
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lease.close()
            continue
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(('0.0.0.0', port))
        except OSError as exc:
            lease.close()
            # Permission/configuration errors must not look like port exhaustion.
            if exc.errno != errno.EADDRINUSE:
                raise
            continue
        return port, lease
    raise RuntimeError('No free UnrealCV port in the reserved range')


def prepare_runtime(source_ini, private_tmp, port):
    source_ini = Path(source_ini).resolve(strict=True)
    config = configparser.ConfigParser(interpolation=None)
    config.optionxform = str
    config.read_string(source_ini.read_text(encoding='utf-8'))
    section = 'UnrealCV.Core'
    if section not in config:
        raise ValueError(f'Missing [{section}] in {source_ini}')
    settings = dict(config[section])
    # The installed launcher reads/writes Port, Width, Height by line number.
    private_config = configparser.ConfigParser(interpolation=None)
    private_config.optionxform = str
    private_config[section] = {
        'Port': str(port), 'Width': settings.pop('Width', '640'),
        'Height': settings.pop('Height', '480'),
    }
    settings.pop('Port', None)
    private_config[section].update(settings)
    for name in config.sections():
        if name != section:
            private_config[name] = dict(config[name])
    parent = Path(private_tmp).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix='unrealcv-', dir=parent))
    socket_dir = runtime / 'tmp'
    socket_dir.mkdir()
    destination = runtime / 'unrealcv.ini'
    with destination.open('w', encoding='utf-8') as output:
        private_config.write(output, space_around_delimiters=False)
    return destination, socket_dir


def sandbox_command(source_ini, private_ini, socket_dir, command):
    return [
        'bwrap', '--bind', '/', '/', '--dev-bind', '/dev', '/dev',
        '--proc', '/proc', '--bind', str(socket_dir), '/tmp',
        '--bind', str(private_ini), str(source_ini),
        '--setenv', 'UNREALCV_REQUIRE_UNIX', '0',
        '--setenv', 'UNREALCV_VERIFY_TCP_OWNER', '1',
        '--setenv', 'TMPDIR', '/tmp', '--setenv', 'TMP', '/tmp',
        '--setenv', 'TEMP', '/tmp', '--', *command,
    ]


def run_sandbox(argv):
    # Keep the lease in this supervisor, independent of bwrap's FD handling.
    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    child = None
    try:
        child = subprocess.Popen(argv)
        return child.wait()
    finally:
        # The task-token cleanup also handles UE processes with their own session.
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        try:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unrealcv-ini', required=True)
    parser.add_argument('--private-tmp', required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ['--']:
        command = command[1:]
    if not command:
        parser.error('a recorder command is required after --')
    source_ini = Path(args.unrealcv_ini).resolve(strict=True)
    port, lease = reserve_port(Path('/tmp') / f'unrealzoo-unrealcv-ports-{os.getuid()}')
    with lease:
        private_ini, socket_dir = prepare_runtime(source_ini, args.private_tmp, port)
        argv = sandbox_command(source_ini, private_ini, socket_dir, command)
        print(f'Isolated UnrealCV: port={port}, config={private_ini}, '
              f'private_tmp={socket_dir}; TCP listener ownership verification required', flush=True)
        return run_sandbox(argv)


if __name__ == '__main__':
    raise SystemExit(main())
