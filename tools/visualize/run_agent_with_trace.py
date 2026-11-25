#!/usr/bin/env python3
"""Run a scene-recorder agent with non-invasive model/action trace hooks."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = REPO_ROOT / "tools" / "scene_recorder" / "agents"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import basic_navmesh_llm_agent as basic  # noqa: E402
import embodied_llm_agent as base  # noqa: E402
from trace_hooks import TraceWriter, install_hooks  # noqa: E402


def redact_arguments(arguments: list[str]) -> list[str]:
    redacted = list(arguments)
    secret_flags = {"--llm-api-key-env", "--vlm-api-key-env"}
    for index, value in enumerate(redacted[:-1]):
        if value in secret_flags:
            redacted[index + 1] = "<redacted>"
    return redacted


def parse_wrapper_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--trace-agent", choices=["basic_navmesh"], default="basic_navmesh")
    return parser.parse_known_args(argv)


def main() -> int:
    wrapper_args, agent_argv = parse_wrapper_args(sys.argv[1:])
    writer = TraceWriter(wrapper_args.trace_dir)
    writer.append(
        "session",
        state="starting",
        agent=wrapper_args.trace_agent,
        command_arguments=redact_arguments(agent_argv),
    )
    restore = install_hooks(base, writer)
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0], *agent_argv]
        args = basic.parse_args()
        writer.set_status("running", task_id=args.task_id, agent=wrapper_args.trace_agent)
        result = basic.run(args)
        if result.get("status") == "environment_error":
            writer.append("session_error", error=result.get("environment_error"), result=result)
            writer.set_status("error", task_id=args.task_id, error=result.get("environment_error"),
                              result_path=result.get("result_path"))
            return 3
        writer.append("session", state="complete", result=result)
        writer.set_status("complete", task_id=args.task_id, result_path=result.get("result_path"))
        return 0 if result.get("answer") else 2
    except BaseException as exc:
        writer.append(
            "session_error",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
        writer.set_status("error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        sys.argv = old_argv
        restore()


if __name__ == "__main__":
    raise SystemExit(main())
