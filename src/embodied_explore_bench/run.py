"""Generate benchmark trajectories with the EmbodiedExploreGym runtime."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import urllib.request
import uuid

from .data import load_manifest, task_path
from .paths import benchmark_root, configure_root

RUNNER = Path('tools/visualize/scripts/run_basic_navmesh_visualize.sh')
NORMAL = {'success', 'max_steps_exceeded', 'idle_no_tool_call'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_env(path):
    env = dict(os.environ)
    if path:
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('export '):
                line = line[7:]
            key, sep, value = line.partition('=')
            if not sep or not key.strip().isidentifier():
                raise ValueError('Invalid environment configuration entry')
            env[key.strip()] = ' '.join(shlex.split(value, comments=True))
    return env


def resource(task_file, relative):
    path = (task_file.parent / relative).resolve(strict=True)
    if not path.is_relative_to(benchmark_root() / 'envs'):
        raise ValueError('Task resource must be inside envs/')
    return path


def jobs_for(args):
    rows = load_manifest(scene=args.scene, task_type=args.task_type)
    requested = set(args.task_id or [])
    known = {Path(row['task_file']).stem for row in rows}
    if requested - known:
        raise ValueError('Unknown or filtered task IDs: ' + ', '.join(sorted(requested - known)))
    jobs = []
    for row in sorted(rows, key=lambda r: int(r['index'])):
        file = task_path(row)
        if requested and file.stem not in requested:
            continue
        document = read(file)
        if len(document['tasks']) != 1:
            raise ValueError('Each task file must contain one task')
        task = document['tasks'][0]
        if task['task_id'] != file.stem:
            raise ValueError('Task ID does not match filename')
        setup = task['environment_setup']
        if setup.get('controlled_agent') != 0 or setup.get('ego_agent_index') != 1:
            raise ValueError('The baseline requires controlled agent 0 and ego agent 1')
        record = resource(file, document['source_record'])
        dummy = setup['dummy_agent_point']
        if sum(p['name'] == dummy for p in read(record)['points']) != 1:
            raise ValueError('Dummy parking point must be unique in the scene record')
        doors = resource(file, document['door_teleport_config']) if document.get('door_teleport_config') else None
        signature = {'task': digest(file), 'record': digest(record), 'doors': digest(doors) if doors else None}
        jobs.append(dict(task_id=file.stem, task_file=file, env_id=document['env_id'],
                         record=record, doors=doors, dummy=dummy, signature=signature))
    return jobs[args.shard_index::args.num_shards]


def runtime_signature(gym):
    required = [RUNNER, Path('tools/scene_recorder/server.py'),
                Path('tools/scene_recorder/isolated_unrealcv.py'),
                Path('tools/scene_recorder/task_runtime_options.py'),
                Path('tools/scene_recorder/agents/basic_navmesh_llm_agent.py'),
                Path('tools/visualize/run_agent_with_trace.py')]
    for path in required:
        if not (gym / path).is_file():
            raise ValueError(f'EmbodiedExploreGym runtime is missing {path}')
    files = {gym / p for p in required}
    for directory in ('tools/scene_recorder', 'tools/scene_recorder/agents',
                      'tools/visualize', 'sam3/tools'):
        files.update((gym / directory).glob('*.py'))
    files.update((gym / 'gym_unrealcv').rglob('*.py'))
    files.update((gym / 'gym_unrealcv/envs/setting').rglob('*.json'))
    return {str(p.relative_to(gym)): digest(p) for p in sorted(files)}


def completed(attempt, job):
    try:
        result = read(attempt / 'result.json')
        record = read(attempt / 'execution.json')
        return (record['returncode'] == 0 and record['inputs'] == job['signature']
                and result.get('task_id') == job['task_id']
                and result.get('status') in NORMAL and not result.get('environment_error')
                and digest(attempt / 'task.json') == job['signature']['task']
                and (attempt / 'trajectory.jsonl').stat().st_size > 0)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def worker_env(args, env, job, attempt):
    child = dict(env)
    child.update(PYTHON_BIN=sys.executable, LOAD_TOOLS_ENV='0',
                 HOST='127.0.0.1', PORT=str(args.port), GPU_ID=str(args.gpu_id),
                 TASKS_FILE=str(job['task_file']), RECORD_FILE=str(job['record']),
                 ENV_ID=job['env_id'], TASK_ID=job['task_id'],
                 DUMMY_AGENT_POINT=job['dummy'],
                 DOOR_TELEPORT_CONFIG=str(job['doors']) if job['doors'] else 'off',
                 RUN_DIR=str(attempt), RUN_ROOT=str(args.output),
                 PRIVATE_TMP=str(attempt / 'private_tmp'),
                 TRACE_AGENT='basic_navmesh', VISUAL_INPUT='1',
                 WIDTH=str(args.width), HEIGHT=str(args.height), MAX_STEPS=str(args.max_steps),
                 FPS='6', TOP_FPS='1', READY_TIMEOUT='600',
                 SEMANTIC_GO_TO_MODE='teleport', NPC_INTERACTION_RADIUS='400',
                 DOOR_TELEPORT_ACTIVATION_RADIUS_CM='250',
                 DOOR_TELEPORT_ARRIVAL_TOLERANCE_CM='100',
                 DOOR_TELEPORT_SETTLE_SECONDS='0.5', DOOR_TELEPORT_SETTLE_TIMEOUT='4',
                 EWB_ENABLE_SAM2_DEPTH_NAV='1',
                 EWB_GYM_DISABLED_TOOLS='', EWB_ENABLE_GET_TARGET_POS='0',
                 EWB_SAM2_DEPTH_NAV_OUTPUT_ROOT=str(attempt / 'sam2_depth_nav'),
                 NUMPY_MADVISE_HUGEPAGE='0', PYTHONUNBUFFERED='1')
    child.setdefault('LLM_API_MODE', 'responses')
    return child


def preflight(env):
    if sys.platform != 'linux':
        raise ValueError('Live episodes require Linux; use --dry-run for offline checks')
    for name in ('EMBODIED_LLM_MODEL', 'EMBODIED_LLM_API_BASE', 'EMBODIED_LLM_API_KEY', 'UnrealEnv'):
        if not env.get(name):
            raise ValueError(f'Set {name} in the environment or --env-file')
    if not Path(env['UnrealEnv']).is_dir():
        raise ValueError('UnrealEnv must be an existing extracted UE5.7 package directory')
    for program in ('bash', 'bwrap', 'setsid'):
        if not shutil.which(program):
            raise ValueError(f'Required program not found: {program}')
    endpoint = env.get('EWB_SAM2_SERVICE_URL', 'http://127.0.0.1:7862').rstrip('/') + '/health'
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(endpoint, timeout=10) as response:
            health = json.load(response)
        if not health.get('ready') or not health.get('ok'):
            raise ValueError('SAM2 is not ready')
    except Exception:
        raise ValueError('SAM2 health check failed; start the service and check EWB_SAM2_SERVICE_URL') from None


def run_child(command, cwd, env, log):
    child = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    def stop(signum, _frame):
        child.send_signal(signal.SIGTERM)
        child.wait()
        raise SystemExit(128 + signum)
    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        return child.wait()
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gym-root', type=Path, default=os.environ.get('EEB_GYM_ROOT'))
    parser.add_argument('--benchmark-root', type=Path)
    parser.add_argument('--env-file', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-id', type=int, required=True, help='UE/Vulkan adapter index.')
    parser.add_argument('--port', type=int, default=8103, help='Recorder HTTP port.')
    parser.add_argument('--task-id', action='append', help='Exact task filename without .json; repeatable.')
    parser.add_argument('--scene')
    parser.add_argument('--task-type')
    parser.add_argument('--max-steps', type=int, default=100)
    parser.add_argument('--width', type=int, default=480)
    parser.add_argument('--height', type=int, default=360)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--resume', action='store_true', help='Keep complete episodes; retry execution errors and missing tasks.')
    parser.add_argument('--dry-run', action='store_true', help='Validate selection and runtime files without UE or API calls.')
    args = parser.parse_args()
    try:
        configure_root(args.benchmark_root)
        if not args.gym_root:
            args.gym_root = benchmark_root()
        args.gym_root = args.gym_root.expanduser().resolve()
        args.output = args.output.expanduser().resolve()
        if not 0 <= args.shard_index < args.num_shards:
            raise ValueError('Require 0 <= shard-index < num-shards')
        if min(args.width, args.height, args.max_steps) <= 0 or args.gpu_id < 0 or not 1024 <= args.port <= 65535:
            raise ValueError('Invalid resolution, step limit, GPU index, or port')
        jobs = jobs_for(args)
        if not jobs:
            raise ValueError('No tasks selected')
        runtime = runtime_signature(args.gym_root)
        env = load_env(args.env_file)
        if env.get('LLM_API_MODE', 'responses') not in {'chat', 'responses'}:
            raise ValueError('LLM_API_MODE must be chat or responses')
        if args.dry_run:
            print(json.dumps(dict(selected=len(jobs), task_ids=[j['task_id'] for j in jobs],
                                  resolution=[args.width, args.height], max_steps=args.max_steps), indent=2))
            return
        preflight(env)
        import fcntl
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / '.run.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            config = dict(model=env['EMBODIED_LLM_MODEL'], api_mode=env.get('LLM_API_MODE', 'responses'),
                          max_steps=args.max_steps, width=args.width, height=args.height, runtime=runtime,
                          output_budget=int(env.get('LLM_MAX_TOKENS', '4096')),
                          reasoning_effort=env.get('LLM_REASONING_EFFORT', ''),
                          temperature_sent=env.get('LLM_SEND_TEMPERATURE', '0'),
                          temperature=env.get('LLM_TEMPERATURE', '0.2'))
            config_file = args.output / 'run_config.json'
            if config_file.exists():
                if not args.resume:
                    raise ValueError('Output already exists; use --resume or a new --output')
                if read(config_file) != config:
                    raise ValueError('Model, runtime, or settings changed; choose a new --output')
            elif any(p.name != '.run.lock' for p in args.output.iterdir()):
                raise ValueError('Choose an empty output directory for a new run')
            write(config_file, config)
            errors = 0
            for job in jobs:
                task_root = args.output / 'episodes' / job['task_id']
                previous = sorted(task_root.glob('*/execution.json'))
                if args.resume and previous and completed(previous[-1].parent, job):
                    print(f"KEEP {job['task_id']}", flush=True)
                    continue
                stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:6]
                attempt = task_root / stamp
                attempt.mkdir(parents=True)
                shutil.copy2(job['task_file'], attempt / 'task.json')
                child_env = worker_env(args, env, job, attempt)
                print(f"RUN {job['task_id']}", flush=True)
                with (attempt / 'runner.log').open('w') as log:
                    rc = run_child(['bash', str(args.gym_root / RUNNER), 'run', job['task_id']],
                                   args.gym_root, child_env, log)
                write(attempt / 'execution.json', dict(returncode=rc, inputs=job['signature']))
                ok = completed(attempt, job)
                errors += not ok
                print(f"{'COMPLETE' if ok else 'EXECUTION_ERROR'} {job['task_id']}", flush=True)
                if rc == 6:
                    raise RuntimeError('Gym process cleanup failed; inspect runner.log before continuing')
            if errors:
                raise SystemExit(1)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    main()
