#!/usr/bin/env python3
"""Agent-facing SAM2 tool client for an image or recorder's current ego view."""

from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any


SAM_ROOT = Path(__file__).resolve().parents[1]


def tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "segment_current_view",
            "description": (
                "Use SAM2 to segment a target localized in the current first-person image. "
                "Supply an approximate normalized bounding box; text alone is not used for detection."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Target name, used for logging."},
                    "box_xyxy_normalized": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Target box [x0,y0,x1,y1], normalized by image width and height to 0..1.",
                    },
                },
                "required": ["target", "box_xyxy_normalized"],
                "additionalProperties": False,
            },
        },
    }


def get_json(url: str, timeout: float) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def read_stream_jpeg(base_url: str, timeout: float) -> bytes:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    started = time.monotonic()
    buffer = b""
    with opener.open(base_url.rstrip("/") + "/stream/player", timeout=timeout) as response:
        while time.monotonic() - started < timeout:
            chunk = response.read(4096)
            if not chunk:
                break
            buffer += chunk
            start = buffer.find(b"\xff\xd8")
            end = buffer.find(b"\xff\xd9", start + 2)
            if start >= 0 and end >= 0:
                return buffer[start : end + 2]
            if len(buffer) > 4_000_000:
                buffer = buffer[-400_000:]
    raise RuntimeError("failed to read one JPEG from recorder /stream/player")


def call_segment_service(
    service_url: str,
    image_bytes: bytes,
    target: str,
    box: list[float],
    timeout: float,
) -> dict[str, Any]:
    return post_json(
        service_url.rstrip("/") + "/segment",
        {
            "image_base64": base64.b64encode(image_bytes).decode("ascii"),
            "target": target,
            "box_xyxy_normalized": box,
        },
        timeout,
    )


def save_result(
    image_bytes: bytes,
    result: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = output_root / stamp
    output_dir.mkdir(parents=True, exist_ok=False)
    input_path = output_dir / "input.jpg"
    mask_path = output_dir / "mask.png"
    overlay_path = output_dir / "overlay.png"
    input_path.write_bytes(image_bytes)
    mask_path.write_bytes(base64.b64decode(result.pop("mask_png_base64")))
    overlay_path.write_bytes(base64.b64decode(result.pop("overlay_png_base64")))
    result["artifacts"] = {
        "input_image": str(input_path.resolve()),
        "mask_png": str(mask_path.resolve()),
        "overlay_png": str(overlay_path.resolve()),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    result["artifacts"]["result_json"] = str((output_dir / "result.json").resolve())
    return result


class Sam2CurrentViewTool:
    """Small adapter suitable for registration in SceneToolset."""

    def __init__(
        self,
        *,
        recorder_client: Any,
        service_url: str = "http://127.0.0.1:7862",
        output_root: Path = SAM_ROOT / "outputs" / "sam2_tool",
        timeout: float = 120.0,
    ):
        self.recorder_client = recorder_client
        self.service_url = service_url
        self.output_root = output_root
        self.timeout = timeout

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        image_bytes = self.recorder_client.read_stream_jpeg("player", timeout=8.0)
        if not image_bytes:
            raise RuntimeError("recorder returned no current player frame")
        box = [float(value) for value in arguments["box_xyxy_normalized"]]
        result = call_segment_service(
            self.service_url,
            image_bytes,
            str(arguments.get("target") or ""),
            box,
            self.timeout,
        )
        if not result.get("ok"):
            raise RuntimeError(str(result.get("error") or result))
        return save_result(image_bytes, result, self.output_root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Call the segment_current_view SAM2 tool.")
    parser.add_argument("--service-url", default="http://127.0.0.1:7862")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=SAM_ROOT / "outputs" / "sam2_tool",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("schema")
    subparsers.add_parser("health")
    for name in ("image", "recorder"):
        command = subparsers.add_parser(name)
        if name == "image":
            command.add_argument("--image", type=Path, required=True)
        else:
            command.add_argument("--base-url", required=True)
        command.add_argument("--target", required=True)
        command.add_argument("--box", nargs=4, type=float, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "schema":
        print(json.dumps(tool_schema(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "health":
        print(json.dumps(get_json(args.service_url.rstrip("/") + "/health", args.timeout), ensure_ascii=False, indent=2))
        return 0
    if args.command == "image":
        image_bytes = args.image.read_bytes()
    else:
        image_bytes = read_stream_jpeg(args.base_url, timeout=min(args.timeout, 10.0))
    result = call_segment_service(
        args.service_url,
        image_bytes,
        args.target,
        list(args.box),
        args.timeout,
    )
    if not result.get("ok"):
        raise RuntimeError(str(result.get("error") or result))
    result = save_result(image_bytes, result, args.output_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
