#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

TOOLS_ENV_FILE="${TOOLS_ENV_FILE:-$REPO_ROOT/tools/.env}"
LOAD_TOOLS_ENV="${LOAD_TOOLS_ENV:-1}"
if [ "$LOAD_TOOLS_ENV" = "1" ] && [ -f "$TOOLS_ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$TOOLS_ENV_FILE"
  set +a
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
UnrealEnv="${UnrealEnv:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18905}"
GPU_ID="${GPU_ID:-0}"
VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/etc/vulkan/icd.d/nvidia_icd.json}"
ENV_ID="${ENV_ID:-UnrealTrack-Hospital-MixedColor-v0}"
TASKS_FILE="${TASKS_FILE:-}"
RECORD_FILE="${RECORD_FILE:-}"
RUN_ROOT="${RUN_ROOT:-tools/visualize/runs/model}"
DUMMY_AGENT_POINT="${DUMMY_AGENT_POINT:-controlled_dummy_corner}"
PRIVATE_TMP="${PRIVATE_TMP:-$REPO_ROOT/outputs/private_tmp}"
WIDTH="${WIDTH:-480}"
HEIGHT="${HEIGHT:-360}"
FPS="${FPS:-20}"
TOP_FPS="${TOP_FPS:-1}"
MAX_STEPS="${MAX_STEPS:-100}"
LLM_TIMEOUT="${LLM_TIMEOUT:-180}"
LLM_MAX_TOKENS="${LLM_MAX_TOKENS:-4096}"
LLM_API_MODE="${LLM_API_MODE:-responses}"
LLM_SDK_MAX_RETRIES="${LLM_SDK_MAX_RETRIES:-5}"
LLM_STEP_TIMEOUT_RETRIES="${LLM_STEP_TIMEOUT_RETRIES:-1}"
LLM_STEP_TIMEOUT_RETRY_DELAY="${LLM_STEP_TIMEOUT_RETRY_DELAY:-2}"
NPC_INTERACTION_RADIUS="${NPC_INTERACTION_RADIUS:-400}"
SEMANTIC_GO_TO_MODE="${SEMANTIC_GO_TO_MODE:-teleport}"
READY_TIMEOUT="${READY_TIMEOUT:-180}"
TRACE_AGENT="${TRACE_AGENT:-basic_navmesh}"
DOOR_TELEPORT_CONFIG="${DOOR_TELEPORT_CONFIG:-auto}"
DOOR_TELEPORT_ACTIVATION_RADIUS_CM="${DOOR_TELEPORT_ACTIVATION_RADIUS_CM:-250}"
DOOR_TELEPORT_ARRIVAL_TOLERANCE_CM="${DOOR_TELEPORT_ARRIVAL_TOLERANCE_CM:-100}"
DOOR_TELEPORT_SETTLE_SECONDS="${DOOR_TELEPORT_SETTLE_SECONDS:-0.5}"
DOOR_TELEPORT_SETTLE_TIMEOUT="${DOOR_TELEPORT_SETTLE_TIMEOUT:-4}"
TASK_ID="${TASK_ID:-}"
TASK_IDS="${TASK_IDS:-}"
CONTINUE_ON_FAIL="${CONTINUE_ON_FAIL:-1}"
PORT_RELEASE_TIMEOUT="${PORT_RELEASE_TIMEOUT:-60}"

export UnrealEnv

usage() {
  cat <<'EOF'
Usage:
  tools/visualize/scripts/run_basic_navmesh_visualize.sh
  tools/visualize/scripts/run_basic_navmesh_visualize.sh batch
  tools/visualize/scripts/run_basic_navmesh_visualize.sh list
  tools/visualize/scripts/run_basic_navmesh_visualize.sh check
  tools/visualize/scripts/run_basic_navmesh_visualize.sh run [task_id]
  tools/visualize/scripts/run_basic_navmesh_visualize.sh agent <task_id> <trace_dir>

With no arguments, the script sequentially runs every task in TASKS_FILE. Each
task gets an independent recorder process, result directory, and visual trace.
It does not open a visualization port. Use visualize_trace.sh afterwards.

Important overrides:
  GPU_ID       Required UE/Vulkan adapter index.
  TASK_ID      Task used by `run` when no explicit task id is given.
  TASK_IDS     Optional comma-separated task filter for batch/list.
  CONTINUE_ON_FAIL  1 continues with later tasks after failure; 0 stops.
  TRACE_AGENT  basic_navmesh (default) or navmesh_ego.
  SEMANTIC_GO_TO_MODE  teleport (default) or navmesh for ordinary tasks.
  npc_search_v1 uses navmesh, its evaluator interaction radius, and doors off.
  DOOR_TELEPORT_CONFIG  auto (scene annotations, default), off, or JSON path.
  DOOR_TELEPORT_ACTIVATION_RADIUS_CM / DOOR_TELEPORT_ARRIVAL_TOLERANCE_CM
  DOOR_TELEPORT_SETTLE_SECONDS / DOOR_TELEPORT_SETTLE_TIMEOUT
  TOOLS_ENV_FILE  Dotenv file loaded and exported before running agents.
  LOAD_TOOLS_ENV  1 loads tools/.env (default); 0 disables automatic loading.
  TASKS_FILE, RECORD_FILE, RUN_ROOT, PORT, MAX_STEPS, VISUAL_INPUT
  LLM_MAX_TOKENS              Output token budget per request (default: 4096).
  LLM_TIMEOUT                 Per-attempt LLM read timeout in seconds (default: 180).
  LLM_API_MODE                responses (default, images in function outputs) or chat.
  LLM_SDK_MAX_RETRIES         OpenAI SDK retries per logical request (default: 5; plus initial attempt).
  LLM_STEP_TIMEOUT_RETRIES    Same-step retries after SDK timeouts (default: 1).
  LLM_STEP_TIMEOUT_RETRY_DELAY  Delay before a same-step retry (default: 2 seconds).
EOF
}

task_info() {
  local task_id="$1"
  "$PYTHON_BIN" - "$TASKS_FILE" "$task_id" <<'PY'
import json, sys
from pathlib import Path
doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
task_id = sys.argv[2]
matches = [task for task in doc.get("tasks", []) if task.get("task_id") == task_id]
if len(matches) != 1:
    raise SystemExit(f"task_id must match exactly once: {task_id!r}; matches={len(matches)}")
task = matches[0]
configured = int(task.get("environment_setup", {}).get("num_agents") or 0)
num_agents = max(configured, len(task.get("npc_setup", [])) + 2, 2)
print(num_agents)
PY
}

list_tasks() {
  task_plan_tsv
}

task_plan_tsv() {
  "$PYTHON_BIN" - "$TASKS_FILE" "$TASK_IDS" <<'PY'
import json, sys
from pathlib import Path
tasks = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")).get("tasks", [])
wanted = {item.strip() for item in sys.argv[2].split(",") if item.strip()}
if wanted:
    known = {str(task.get("task_id") or "") for task in tasks}
    missing = sorted(wanted - known)
    if missing:
        raise SystemExit(f"TASK_IDS not found: {missing}")
    tasks = [task for task in tasks if task.get("task_id") in wanted]
for task in tasks:
    configured = int(task.get("environment_setup", {}).get("num_agents") or 0)
    count = max(configured, len(task.get("npc_setup", [])) + 2, 2)
    print(f"{task.get('task_id')}\tNUM_AGENTS={count}\t{task.get('language', '')}")
PY
}

check_runtime() {
  if ! [[ "$GPU_ID" =~ ^[0-9]+$ ]]; then
    echo "GPU_ID is required and must be a numeric UE/Vulkan adapter index." >&2
    return 1
  fi
  if [ ! -r "$VK_ICD_FILENAMES" ]; then
    echo "Vulkan ICD is not readable: $VK_ICD_FILENAMES" >&2
    return 1
  fi
  local env_bin_rel expected_binary
  if ! env_bin_rel="$("$PYTHON_BIN" - "$ENV_ID" "$REPO_ROOT" <<'PY'
import json
import sys
from pathlib import Path

env_id = sys.argv[1]
repo_root = Path(sys.argv[2])
parts = env_id.split("-")
scene = parts[1] if len(parts) > 1 else ""
if not scene:
    raise SystemExit(f"cannot determine scene name from ENV_ID={env_id!r}")

setting_root = repo_root / "gym_unrealcv" / "envs" / "setting"
directory_by_prefix = {
    "UnrealTrack": "Track",
    "UnrealNavigation": "Navigation",
    "UnrealNavigationMulti": "NavigationMulti",
}
candidates = []
prefix = env_id.split("-", 1)[0]
if prefix in directory_by_prefix:
    candidates.append(setting_root / directory_by_prefix[prefix] / f"{scene}.json")
candidates.extend(setting_root.rglob(f"{scene}.json"))

seen = set()
for path in candidates:
    if path in seen:
        continue
    seen.add(path)
    if not path.is_file():
        continue
    setting = json.loads(path.read_text(encoding="utf-8"))
    env_bin = setting.get("env_bin")
    if env_bin:
        print(env_bin)
        raise SystemExit(0)
raise SystemExit(f"cannot resolve env_bin for ENV_ID={env_id!r}")
PY
  )"; then
    echo "Unable to resolve env_bin for ENV_ID=$ENV_ID." >&2
    return 1
  fi
  expected_binary="${UnrealEnv%/}/${env_bin_rel}"
  UNREALCV_INI="$(dirname "$expected_binary")/unrealcv.ini"
  if [ ! -x "$expected_binary" ]; then
    cat >&2 <<EOF
UE binary preflight failed; recorder was not started.

UnrealEnv=$UnrealEnv
env_bin=$env_bin_rel
expected_binary=$expected_binary

EOF
    if [[ -f "$expected_binary" ]]; then
      echo "The binary exists, but this account cannot execute it." >&2
      id >&2
      ls -l "$expected_binary" >&2
      echo "Ask the file owner to grant this account read/execute access; also check parent-directory permissions and noexec mount options." >&2
    else
      echo "The binary is missing or a parent directory is inaccessible." >&2
      echo "Set UnrealEnv to the package root containing: $env_bin_rel" >&2
      echo "Detected default package root: $DEFAULT_UNREAL_ENV" >&2
    fi
    return 1
  fi
  "$PYTHON_BIN" - "$RECORD_FILE" "$DUMMY_AGENT_POINT" <<'PY'
import json, sys
from pathlib import Path
points = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")).get("points", [])
matches = [p for p in points if p.get("name") == sys.argv[2]]
if len(matches) != 1:
    raise SystemExit(f"DUMMY_AGENT_POINT must exist exactly once; matches={len(matches)}")
PY
  echo "Runtime check passed: ENV_ID=$ENV_ID UnrealEnv=$UnrealEnv"
  echo "UE binary: $expected_binary"
}

port_is_free() {
  local host="$1" port="$2"
  "$PYTHON_BIN" - "$host" "$port" <<'PY'
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind((sys.argv[1], int(sys.argv[2])))
except OSError:
    raise SystemExit(1)
finally:
    s.close()
PY
}

wait_port_free() {
  local deadline=$((SECONDS + PORT_RELEASE_TIMEOUT))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if port_is_free "$HOST" "$PORT"; then
      return 0
    fi
    sleep 1
  done
  return 1
}

wait_ready() {
  local task_id="$1"
  "$PYTHON_BIN" - "$HOST" "$PORT" "$READY_TIMEOUT" "$task_id" <<'PY'
import json, sys, time, urllib.request
host, port, timeout_s, task_id = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
deadline = time.time() + timeout_s
last = None
while time.time() < deadline:
    try:
        with opener.open(f"http://{host}:{port}/api/state", timeout=3) as response:
            state = json.load(response).get("state", {})
        last = state
        if state.get("ready") and state.get("task_id") == task_id:
            print(json.dumps({"ready": True, "task_id": task_id, "players": state.get("player_names")}, ensure_ascii=False))
            raise SystemExit(0)
    except Exception as exc:
        last = f"{type(exc).__name__}: {exc}"
    time.sleep(1)
raise SystemExit(f"recorder not ready: {last}")
PY
}

start_recorder() {
  local task_id="$1" num_agents="$2" log_file="$3"
  mkdir -p "$PRIVATE_TMP" "$(dirname "$log_file")"
  RECORDER_TASK_TOKEN="$("$PYTHON_BIN" -c 'import uuid; print(uuid.uuid4().hex)')"
  RECORDER_CLEANUP_LOG="$(dirname "$log_file")/recorder_cleanup.json"
  setsid env SCENE_RECORDER_PROCESS_TOKEN="$RECORDER_TASK_TOKEN" \
    "$PYTHON_BIN" tools/scene_recorder/isolated_unrealcv.py \
    --unrealcv-ini "$UNREALCV_INI" --private-tmp "$PRIVATE_TMP" \
    -- \
    env -u DISPLAY TMPDIR=/tmp TMP=/tmp TEMP=/tmp \
      SCENE_RECORDER_PROCESS_TOKEN="$RECORDER_TASK_TOKEN" \
      UnrealEnv="$UnrealEnv" VK_ICD_FILENAMES="$VK_ICD_FILENAMES" \
      "$PYTHON_BIN" tools/scene_recorder/server.py \
        --env_id "$ENV_ID" \
        --host "$HOST" --port "$PORT" \
        --width "$WIDTH" --height "$HEIGHT" --fps "$FPS" --top-fps "$TOP_FPS" \
        --sleep-time 120 --gpu-id "$GPU_ID" \
        --num-agents "$num_agents" --controlled-agent 0 --ego-agent-index 1 \
        --fast-track-annotation --offscreen --quiet \
        --record-dir "$(dirname "$log_file")/recorder" \
        --operation-mode agent --load-record "$RECORD_FILE" --task-file "$TASKS_FILE" --task-id "$task_id" \
        --dummy-agent-point "$DUMMY_AGENT_POINT" >"$log_file" 2>&1 &
  RECORDER_PID="$!"
}

run_hooked_agent() {
  local task_id="$1" trace_dir="$2" run_dir="$3"
  local resolved_options
  resolved_options="$("$PYTHON_BIN" tools/scene_recorder/task_runtime_options.py \
    --tasks "$TASKS_FILE" --task-id "$task_id" \
    --navigation-mode "$SEMANTIC_GO_TO_MODE" --interaction-radius "$NPC_INTERACTION_RADIUS" \
    --door-config "$DOOR_TELEPORT_CONFIG")" || return 2
  local -a task_options
  mapfile -t task_options <<< "$resolved_options"
  local visual_flag="--visual-input"
  if [ "${VISUAL_INPUT:-1}" = "0" ]; then
    visual_flag="--no-visual-input"
  fi
  env SCENE_RECORDER_PROCESS_TOKEN="${RECORDER_TASK_TOKEN:-}" \
    "$PYTHON_BIN" tools/visualize/run_agent_with_trace.py \
    --trace-dir "$trace_dir" --trace-agent "$TRACE_AGENT" \
    --base-url "http://${HOST}:${PORT}" \
    --tasks "$TASKS_FILE" --record "$RECORD_FILE" --task-id "$task_id" \
    --run-dir "$run_dir" --run-root "$RUN_ROOT" \
    --max-steps "$MAX_STEPS" "${task_options[@]}" \
    --door-teleport-activation-radius-cm "$DOOR_TELEPORT_ACTIVATION_RADIUS_CM" \
    --door-teleport-arrival-tolerance-cm "$DOOR_TELEPORT_ARRIVAL_TOLERANCE_CM" \
    --door-teleport-settle-seconds "$DOOR_TELEPORT_SETTLE_SECONDS" \
    --door-teleport-settle-timeout "$DOOR_TELEPORT_SETTLE_TIMEOUT" \
    --llm-max-tokens "${LLM_MAX_TOKENS:-4096}" \
    --llm-timeout "$LLM_TIMEOUT" --llm-api-mode "$LLM_API_MODE" --llm-sdk-max-retries "$LLM_SDK_MAX_RETRIES" \
    --llm-step-timeout-retries "$LLM_STEP_TIMEOUT_RETRIES" \
    --llm-step-timeout-retry-delay "$LLM_STEP_TIMEOUT_RETRY_DELAY" \
    --save-step-images --no-record-video --no-record-top-video "$visual_flag"
}

stop_recorder_task() {
  [ -n "$RECORDER_TASK_TOKEN" ] || return 0
  # UE starts its own session: recorder process-group shutdown is insufficient.
  # The shell itself has no recorder token and cannot kill itself through this call.
  if ! "$PYTHON_BIN" tools/scene_recorder/appearance_process_cleanup.py \
      --token-key SCENE_RECORDER_PROCESS_TOKEN --token "$RECORDER_TASK_TOKEN" \
      > "$RECORDER_CLEANUP_LOG"; then
    echo "Task process cleanup failed; refusing to start another UE. See $RECORDER_CLEANUP_LOG" >&2
    return 6
  fi
  # The bwrap supervisor exits when its recorder child exits; do not block on an
  # unbounded wait here. The tagged recorder/UE/agent processes are already gone.
  RECORDER_PID=""
  RECORDER_TASK_TOKEN=""
}

RECORDER_PID=""
RECORDER_TASK_TOKEN=""
RECORDER_CLEANUP_LOG=""
cleanup() {
  local status=$?
  trap - EXIT
  trap '' INT TERM
  stop_recorder_task || status=6
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_one_task() {
  local task_id="$1"
  local num_agents="$2"
  local run_dir="$3"
  local trace_dir="$run_dir/visual_trace"
  local log_file="$run_dir/server.log"
  mkdir -p "$run_dir"

  if ! port_is_free "$HOST" "$PORT"; then
    echo "Recorder PORT $PORT is already in use; refusing to start $task_id." >&2
    return 1
  fi

  echo "Trace directory: $trace_dir"
  start_recorder "$task_id" "$num_agents" "$log_file"
  local task_status=0
  if ! wait_ready "$task_id"; then
    echo "Recorder failed for $task_id; see $log_file" >&2
    task_status=1
  elif ! run_hooked_agent "$task_id" "$trace_dir" "$run_dir"; then
    echo "Agent failed for $task_id" >&2
    task_status=1
  fi

  stop_recorder_task || return 6
  if ! wait_port_free; then
    echo "Recorder PORT $PORT was not released after $task_id." >&2
    return 1
  fi
  echo "Task $task_id finished with status $task_status. Trace: $trace_dir"
  return "$task_status"
}

run_batch() {
  check_runtime
  local batch_stamp
  batch_stamp="$(date +%Y%m%d_%H%M%S)"
  local batch_root="$RUN_ROOT/$batch_stamp"
  mkdir -p "$batch_root"

  local -a plan
  mapfile -t plan < <(task_plan_tsv)
  if [ "${#plan[@]}" -eq 0 ]; then
    echo "No tasks selected." >&2
    return 1
  fi
  echo "Running ${#plan[@]} tasks sequentially. Batch root: $batch_root"

  local index=0 failures=0 line task_id agents_field num_agents language
  for line in "${plan[@]}"; do
    IFS=$'\t' read -r task_id agents_field language <<< "$line"
    num_agents="${agents_field#NUM_AGENTS=}"
    index=$((index + 1))
    echo "===== [$index/${#plan[@]}] $task_id NUM_AGENTS=$num_agents ====="
    local task_rc=0
    run_one_task "$task_id" "$num_agents" "$batch_root/$task_id" || task_rc=$?
    if [ "$task_rc" -ne 0 ]; then
      failures=$((failures + 1))
      if [ "$task_rc" -eq 6 ]; then
        return 6
      fi
      if [ "$CONTINUE_ON_FAIL" != "1" ]; then
        echo "Stopping batch after failure: $task_id" >&2
        return 1
      fi
    fi
  done
  echo "Batch complete: total=${#plan[@]} failures=$failures root=$batch_root"
  [ "$failures" -eq 0 ]
}

mode="${1:-batch}"
case "$mode" in
  batch)
    run_batch
    ;;
  list)
    list_tasks
    ;;
  check)
    check_runtime
    ;;
  agent)
    task_id="${2:?agent requires task_id}"
    trace_dir="${3:?agent requires trace_dir}"
    run_dir="${RUN_DIR:-$(dirname "$trace_dir")}"
    run_hooked_agent "$task_id" "$trace_dir" "$run_dir"
    ;;
  run)
    task_id="${2:-$TASK_ID}"
    check_runtime
    num_agents="$(task_info "$task_id")"
    session_stamp="$(date +%Y%m%d_%H%M%S)"
    run_dir="${RUN_DIR:-$RUN_ROOT/${session_stamp}_${task_id}}"
    run_one_task "$task_id" "$num_agents" "$run_dir"
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
