"""Model transport, argument parsing, and visual evidence helpers."""
from __future__ import annotations

import argparse

import base64

import io

import json

import math

import os

import random

import re

import shutil

import sys

import time

import urllib.error

from dataclasses import asdict, dataclass

from datetime import datetime

from pathlib import Path

from textwrap import wrap

from typing import Any, Callable

import httpx

AGENT_DIR = Path(__file__).resolve().parent

TOOL_DIR = AGENT_DIR.parent

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))

from visual_evidence import archive_input_image, archive_inline_image

from responses_transport import assistant_message, bind_visuals

from baseline_agent import (  # noqa: E402
    EvidenceRecorder,
    RecorderClient,
    dist2d,
    load_record_points,
    load_tasks,
    resolve_point,
    select_task,
)

from toolset import SceneToolset, ToolResult, tool_schemas, task_tool_schemas  # noqa: E402

from navigation_safety import stop_and_settle, live_pose

@dataclass
class AgentStep:
    step_id: int
    tool_name: str
    tool_args: dict[str, Any]
    result_summary: str
    success: bool

class OpenAICompatibleLLM:
    def __init__(
        self,
        *,
        model: str,
        api_base: str,
        api_key_env: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        timeout: float,
        sdk_max_retries: int,
        step_timeout_retries: int,
        step_timeout_retry_delay: float,
        trust_env_proxy: bool,
        api_mode: str = "chat",
        send_temperature: bool = False,
        reasoning_effort: str | None = None,
        connection_retries: int = 5,
        connection_retry_delay: float = 5.0,
    ):
        try:
            from openai import APIConnectionError, APITimeoutError, OpenAI
        except ImportError as exc:
            raise RuntimeError("This agent requires the `openai` Python package.") from exc

        api_key = os.environ.get(api_key_env, "").strip()
        if not api_key:
            raise ValueError(f"Missing API key: set environment variable {api_key_env}")
        self.model = model
        if api_mode not in ("chat", "responses"):
            raise ValueError(f"Unsupported LLM API mode: {api_mode}")
        self.api_mode = api_mode
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.send_temperature = send_temperature
        self.reasoning_effort = (reasoning_effort or "").strip() or None
        self.top_p = top_p
        self._api_timeout_error = APITimeoutError
        self._api_connection_error = APIConnectionError
        self.connection_retries = max(0, int(connection_retries))
        self.connection_retry_delay = max(0.0, float(connection_retry_delay))
        self.step_timeout_retries = max(0, int(step_timeout_retries))
        self.step_timeout_retry_delay = max(0.0, float(step_timeout_retry_delay))
        self.client = OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=timeout,
            max_retries=max(0, int(sdk_max_retries)),
            http_client=httpx.Client(timeout=timeout, trust_env=bool(trust_env_proxy)),
        )

    @classmethod
    def for_llm(cls, args: argparse.Namespace) -> "OpenAICompatibleLLM":
        return cls(
            model=args.llm_model,
            api_mode=getattr(args, "llm_api_mode", "responses"),
            api_base=args.llm_api_base,
            api_key_env=args.llm_api_key_env,
            max_tokens=args.llm_max_tokens,
            temperature=args.llm_temperature,
            send_temperature=getattr(args, "llm_send_temperature", False),
            reasoning_effort=getattr(args, "llm_reasoning_effort", None),
            top_p=args.llm_top_p,
            timeout=args.llm_timeout,
            sdk_max_retries=args.llm_sdk_max_retries,
            step_timeout_retries=args.llm_step_timeout_retries,
            step_timeout_retry_delay=args.llm_step_timeout_retry_delay,
            trust_env_proxy=args.llm_trust_env_proxy,
            connection_retries=getattr(args, "llm_connection_retries", 5),
            connection_retry_delay=getattr(args, "llm_connection_retry_delay", 5.0),
        )

    @classmethod
    def for_vlm(cls, args: argparse.Namespace) -> "OpenAICompatibleLLM":
        return cls(
            model=args.vlm_model,
            api_base=args.vlm_api_base,
            api_key_env=args.vlm_api_key_env,
            max_tokens=args.vlm_max_tokens,
            temperature=args.vlm_temperature,
            top_p=args.llm_top_p,
            timeout=args.vlm_timeout,
            sdk_max_retries=args.llm_sdk_max_retries,
            step_timeout_retries=args.llm_step_timeout_retries,
            step_timeout_retry_delay=args.llm_step_timeout_retry_delay,
            trust_env_proxy=args.llm_trust_env_proxy,
            connection_retries=getattr(args, "llm_connection_retries", 5),
            connection_retry_delay=getattr(args, "llm_connection_retry_delay", 5.0),
        )

    def _request_with_retries(self, create: Callable[[], Any]) -> tuple[Any, dict[str, int]]:
        """Retry only the model request; never repeat tools or advance the agent step."""
        counts = {"timeout_retries": 0, "connection_retries": 0}
        while True:
            try:
                response = create()
                return response, dict(counts, request_retries=sum(counts.values()))
            except self._api_timeout_error:
                # APITimeoutError subclasses APIConnectionError; preserve its own budget.
                if counts["timeout_retries"] >= self.step_timeout_retries:
                    raise
                counts["timeout_retries"] += 1
                delay = self.step_timeout_retry_delay
                kind, used, limit = "timeout", counts["timeout_retries"], self.step_timeout_retries
            except self._api_connection_error:
                if counts["connection_retries"] >= self.connection_retries:
                    raise
                counts["connection_retries"] += 1
                used, limit = counts["connection_retries"], self.connection_retries
                delay = min(60.0, self.connection_retry_delay * 2 ** min(used - 1, 20))
                delay *= random.uniform(0.8, 1.0)
                kind = "connection error"
            print(f"LLM request {kind} after SDK retries; retrying same step "
                  f"({used}/{limit}) after {delay:.1f}s.", file=sys.stderr, flush=True)
            if delay > 0:
                time.sleep(delay)

    def _create_chat_completion(self, **kwargs: Any) -> tuple[Any, dict[str, int]]:
        """Issue one logical model call with bounded transport retries."""
        # Provider defaults unless the experiment explicitly opts in.
        if not self.send_temperature:
            kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return self._request_with_retries(lambda: self.client.chat.completions.create(**kwargs))

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if self.api_mode == "responses":
            from responses_transport import build_request, normalize
            request = build_request(self.model, messages, tools, self.max_tokens, self.reasoning_effort)
            if self.send_temperature:
                request["temperature"] = self.temperature
            def create():
                if os.environ.get("EWB_RESPONSES_DIRECT_HTTP") == "1":
                    from responses_http_transport import create_response
                    return create_response(self.client, request)
                return self.client.responses.create(**request)

            native_response, retries = self._request_with_retries(create)
            result = normalize(native_response, retries["timeout_retries"])
            result.update(retries)
            return result
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        response, retries = self._create_chat_completion(**kwargs)
        choice = response.choices[0]
        message = choice.message
        calls = []
        for tc in message.tool_calls or []:
            calls.append(
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
            )
        usage = {}
        if response.usage:
            usage = {"prompt_tokens": response.usage.prompt_tokens, "completion_tokens": response.usage.completion_tokens}
        return {
            "content": message.content or "",
            "tool_calls": calls,
            "finish_reason": choice.finish_reason,
            "usage": usage,
            **retries,
        }

    def judge_image(self, prompt: str, jpeg: bytes) -> dict[str, Any]:
        image_b64 = base64.b64encode(jpeg).decode("ascii")
        response, _ = self._create_chat_completion(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    ],
                }
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        return parse_jsonish(response.choices[0].message.content or "")

def parse_jsonish(content: str) -> dict[str, Any]:
    text = (content or "").strip()
    candidates = [text]
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.insert(0, fence.group(1).strip())
    obj = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if obj:
        candidates.append(obj.group(0).strip())
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                parsed["_raw"] = content
                return parsed
        except json.JSONDecodeError:
            continue
    return {"raw": content}

def redact_inline_images_for_log(value: Any, *, evidence_dir: Path | None = None) -> Any:
    """Return a JSON-safe copy with inline base64 images removed from logs/results."""

    if isinstance(value, dict):
        if value.get("type") == "image_url" and isinstance(value.get("image_url"), dict):
            image_url = dict(value["image_url"])
            url = str(image_url.get("url") or "")
            prefix, separator, encoded = url.partition(",")
            if separator and prefix.lower().startswith("data:image/") and ";base64" in prefix.lower():
                copied = {str(key): redact_inline_images_for_log(item, evidence_dir=evidence_dir) for key, item in value.items() if key != "image_url"}
                image_url["url"] = f"{prefix},<redacted_inline_image>"
                copied["image_url"] = image_url
                copied["inline_image_redacted"] = True
                copied["inline_image_base64_chars"] = len(encoded)
                if evidence_dir is not None:
                    copied.update(archive_inline_image(url, evidence_dir))
                return copied
        return {str(key): redact_inline_images_for_log(item, evidence_dir=evidence_dir) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_inline_images_for_log(item, evidence_dir=evidence_dir) for item in value]
    if isinstance(value, tuple):
        return [redact_inline_images_for_log(item, evidence_dir=evidence_dir) for item in value]
    return value

def build_visual_input_message(client: Any, args: argparse.Namespace, context: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a multimodal user message with the current ego view."""

    enabled = bool(getattr(args, "visual_input", True))
    prompt = "\n".join(
        [
            context,
            "The attached first-person image is the visual input for this decision.",
            "Previously supplied images remain in the conversation as recent visual history.",
            "Choose the next action using the image, task instructions, and tool results.",
            "Use yaw/look/turn tools to inspect other directions; the next decision receives the updated image.",
        ]
    )
    meta: dict[str, Any] = {"enabled": enabled, "provided": False, "context": context}
    if not enabled:
        meta["reason"] = "disabled"
        return {"role": "user", "content": prompt + "\nVisual input is disabled."}, meta
    try:
        if getattr(args, "route_return_evidence", False):
            settle = stop_and_settle(client)
            if not settle.get("settled"):
                raise RuntimeError("Navigation has not settled; route observation was not recorded.")
        jpeg = client.read_stream_jpeg("player", timeout=float(getattr(args, "stream_timeout", 4.0)))
        if getattr(args, "route_return_evidence", False):
            pose = live_pose(client)
            if math.dist(pose[:3], settle["pose"][:3]) > 2:
                raise RuntimeError("Movement occurred during image acquisition; route observation was not recorded.")
            meta.update(settled=True, pose=pose, observed_at=time.time())
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
        return {"role": "user", "content": prompt + f"\nWarning: failed to read the current image: {meta['error']}"}, meta
    if not jpeg:
        meta["error"] = "empty_image"
        return {"role": "user", "content": prompt + "\nWarning: the current image is empty."}, meta
    image_b64 = base64.b64encode(jpeg).decode("ascii")
    meta.update({"provided": True, "mime": "image/jpeg", "bytes": len(jpeg)})
    meta.setdefault("observed_at", time.time())
    meta.update(archive_input_image(jpeg, getattr(args, "visual_evidence_dir", None)))
    return (
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            ],
        },
        meta,
    )

def visual_context_summary(messages: list[dict[str, Any]]) -> dict[str, Any]:
    image_count = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        image_count += sum(1 for part in content if isinstance(part, dict) and part.get("type") == "image_url")
    return {"message_count": len(messages), "image_count": image_count}

class EmbodiedLLMAgent:
    """Image annotation helpers used by the baseline trace writer."""
    @staticmethod
    def _annotate_jpeg(jpeg: bytes, text: str) -> bytes | None:
        try:
            from PIL import Image, ImageDraw, ImageFont
        except Exception:
            return None
        try:
            image = Image.open(io.BytesIO(jpeg)).convert("RGB")
            draw = ImageDraw.Draw(image, "RGBA")
            font = EmbodiedLLMAgent._load_font(18)
            lines: list[str] = []
            for line in text.splitlines():
                lines.extend(wrap(line, width=58) or [""])
            lines = lines[:12]
            line_h = 24
            box_h = min(image.height, line_h * len(lines) + 16)
            draw.rectangle([0, 0, image.width, box_h], fill=(0, 0, 0, 176))
            y = 8
            for line in lines:
                draw.text((10, y), line, fill=(255, 255, 255, 255), font=font)
                y += line_h
            out = io.BytesIO()
            image.save(out, format="JPEG", quality=90)
            return out.getvalue()
        except Exception:
            return None
    @staticmethod
    def _load_font(size: int):
        from PIL import ImageFont

        candidates = [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        for candidate in candidates:
            try:
                if Path(candidate).exists():
                    return ImageFont.truetype(candidate, size)
            except Exception:
                continue
        return ImageFont.load_default()

def wait_until_ready(client: RecorderClient, timeout: float) -> None:
    deadline = time.time() + float(timeout)
    last: Any = None
    while time.time() < deadline:
        try:
            state = client.state()
            last = state
            if state.get("ready"):
                return
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(1.0)
    raise TimeoutError(f"Recorder is not ready after {timeout}s. Last state: {last}")

def clean_run_outputs(run_dir: Path) -> None:
    for name in ["result.json", "trajectory.jsonl", "agent_events.jsonl", "player.mp4", "top.mp4"]:
        path = run_dir / name
        if path.exists():
            path.unlink()
    step_images = run_dir / "step_images"
    if step_images.exists() and step_images.is_dir():
        shutil.rmtree(step_images)
    for pattern in ["look_*.jpg", "sweep_*.jpg"]:
        for path in run_dir.glob(pattern):
            if path.is_file():
                path.unlink()

def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value)).strip("_") or "run"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run scene_recorder agent with first-person visual input.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8095")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--run-root", type=Path, default=TOOL_DIR / "runs" / "embodied_llm_agent")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--clean-run-dir", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reset-task", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--teleport-after-reset", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reset-settle-seconds", type=float, default=1.0)
    parser.add_argument("--reset-start-tolerance-cm", type=float, default=120.0)
    parser.add_argument("--ready-timeout", type=float, default=120.0)
    parser.add_argument("--http-timeout", type=float, default=60.0)
    parser.add_argument("--success-radius", type=float, default=220.0)
    parser.add_argument("--observe-radius", type=float, default=450.0)
    parser.add_argument("--npc-interaction-radius", type=float, default=400.0)
    parser.add_argument("--npc-interaction-height-tolerance", type=float, default=200.0,
                        help="NPC interaction maximum height difference in cm; task profile limits take precedence")
    parser.add_argument("--move-step-seconds", type=float, default=0.6)
    parser.add_argument("--move-max-seconds", type=float, default=1.2)
    parser.add_argument("--move-pulse-seconds", type=float, default=0.12)
    parser.add_argument("--forward-step-target-cm", type=float, default=55.0)
    parser.add_argument("--back-step-target-cm", type=float, default=40.0)
    parser.add_argument("--back-small-step-target-cm", type=float, default=20.0)
    parser.add_argument("--back-step-seconds", type=float, default=0.35)
    parser.add_argument("--shift-step-seconds", type=float, default=0.35)
    parser.add_argument("--navigate-forward-default-cm", type=float, default=1200.0)
    parser.add_argument("--navigate-forward-max-cm", type=float, default=1800.0)
    parser.add_argument("--navigate-forward-timeout", type=float, default=20.0)
    parser.add_argument("--navigate-poll-seconds", type=float, default=0.5)
    parser.add_argument("--navigate-arrival-radius-cm", type=float, default=120.0)
    parser.add_argument("--navigate-stall-progress-cm", type=float, default=5.0)
    parser.add_argument("--navigate-stall-seconds", type=float, default=3.0)
    parser.add_argument("--navigate-min-success-cm", type=float, default=150.0)
    parser.add_argument(
        "--semantic-go-to-mode",
        choices=["teleport", "navmesh"],
        default="teleport",
        help="NavMesh ego agent go_to mode for known semantic/memory points. navigate_forward always uses UE/NavMesh.",
    )
    parser.add_argument("--turn-step-seconds", type=float, default=1.0)
    parser.add_argument("--micro-turn-step-seconds", type=float, default=0.25)
    parser.add_argument("--post-action-pause", type=float, default=0.2)
    parser.add_argument("--collision-move-threshold-cm", type=float, default=20.0)
    parser.add_argument("--hard-block-min-progress-cm", type=float, default=5.0)
    parser.add_argument("--door-press-forward-seconds", type=float, default=0.7)
    parser.add_argument("--door-open-taps", type=int, default=3)
    parser.add_argument("--door-teleport-config", default="auto", help="auto: load scene door annotations; off: legacy tools; or an explicit JSON path.")
    parser.add_argument("--door-teleport-activation-radius-cm", type=float, default=250.0)
    parser.add_argument("--door-teleport-arrival-tolerance-cm", type=float, default=100.0)
    parser.add_argument("--door-teleport-settle-seconds", type=float, default=0.5,
                        help="Deprecated compatibility option; door crossing no longer waits for stability.")
    parser.add_argument("--door-teleport-arrival-timeout", "--door-teleport-settle-timeout",
                        dest="door_teleport_settle_timeout", type=float, default=4.0,
                        help="Timeout for a fresh position within door arrival distance; no stability wait.")
    parser.add_argument("--memory-region-radius-cm", type=float, default=200.0)
    parser.add_argument("--auto-route-anchor-min-move-cm", type=float, default=60.0)
    parser.add_argument("--reflect-every-move-steps", type=int, default=20)
    parser.add_argument("--write-recorder-points", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--llm-model", default=os.environ.get("EMBODIED_LLM_MODEL", ""))
    parser.add_argument("--llm-api-base", default=os.environ.get("EMBODIED_LLM_API_BASE", ""))
    parser.add_argument("--llm-api-key-env", default="EMBODIED_LLM_API_KEY")
    parser.add_argument("--llm-max-tokens", type=int, default=4096)
    parser.add_argument("--llm-temperature", type=float, default=float(os.environ.get("LLM_TEMPERATURE", "0.2")))
    parser.add_argument("--llm-reasoning-effort", default=os.environ.get("LLM_REASONING_EFFORT", ""),
                        help="Reasoning effort passed to the provider; empty/unset omits it. Use a value supported by the selected model.")
    parser.add_argument("--llm-send-temperature", action=argparse.BooleanOptionalAction,
                        default=os.environ.get("LLM_SEND_TEMPERATURE", "0") == "1",
                        help="Explicitly send --llm-temperature to the provider (default: omit).")
    parser.add_argument("--llm-top-p", type=float, default=0.9)
    parser.add_argument("--llm-timeout", type=float, default=180.0)
    parser.add_argument("--llm-api-mode", choices=("chat", "responses"),
                        default=os.environ.get("LLM_API_MODE", "responses"),
                        help="responses sends post-action images as multimodal function outputs; chat preserves legacy transport")
    parser.add_argument("--llm-connection-retries", type=int,
                        default=int(os.environ.get("LLM_CONNECTION_RETRIES", "5")),
                        help="Extra same-step retries after SDK connection retries are exhausted.")
    parser.add_argument("--llm-connection-retry-delay", type=float,
                        default=float(os.environ.get("LLM_CONNECTION_RETRY_DELAY", "5")),
                        help="Initial connection retry delay; doubles up to 60s with jitter.")
    parser.add_argument(
        "--llm-sdk-max-retries",
        type=int,
        default=5,
        help="Retries performed internally by the OpenAI SDK for each logical LLM request (default: 5, excluding the initial attempt).",
    )
    parser.add_argument(
        "--llm-step-timeout-retries",
        type=int,
        default=1,
        help="Retry the unchanged current model step after the SDK exhausts APITimeoutError retries.",
    )
    parser.add_argument(
        "--llm-step-timeout-retry-delay",
        type=float,
        default=2.0,
        help="Delay in seconds before retrying the unchanged model step after APITimeoutError.",
    )
    parser.add_argument("--llm-trust-env-proxy", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--visual-input",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Attach the current first-person JPEG frame to each agent LLM decision call.",
    )
    parser.add_argument("--use-vlm", dest="use_vlm", action="store_true", default=False, help=argparse.SUPPRESS)
    parser.add_argument("--no-use-vlm", dest="use_vlm", action="store_false", help=argparse.SUPPRESS)
    parser.add_argument("--vlm-model", default=os.environ.get("EMBODIED_VLM_MODEL", ""), help=argparse.SUPPRESS)
    parser.add_argument(
        "--vlm-api-base",
        default=os.environ.get("EMBODIED_VLM_API_BASE", os.environ.get("EMBODIED_LLM_API_BASE", "")),
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--vlm-api-key-env", default="EMBODIED_VLM_API_KEY", help=argparse.SUPPRESS)
    parser.add_argument("--vlm-max-tokens", type=int, default=2048, help=argparse.SUPPRESS)
    parser.add_argument("--vlm-temperature", type=float, default=0.3, help=argparse.SUPPRESS)
    parser.add_argument("--vlm-timeout", type=float, default=60.0, help=argparse.SUPPRESS)
    parser.add_argument("--stream-timeout", type=float, default=4.0)
    parser.add_argument("--max-steps", type=int, default=int(os.environ.get("MAX_STEPS", "100")))
    parser.add_argument("--max-idle-turns", type=int, default=2)
    parser.add_argument("--max-skill-steps", type=int, default=100)
    parser.add_argument("--skill-verifier-every-steps", type=int, default=5)
    parser.add_argument("--use-llm-verifier", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-step-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--record-video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--record-top-video", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--evidence-fps", type=float, default=1.0)
    parser.add_argument("--min-evidence-seconds", type=float, default=2.0)
    return parser.parse_args()
