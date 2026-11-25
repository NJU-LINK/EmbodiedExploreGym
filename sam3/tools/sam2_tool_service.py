#!/usr/bin/env python3
"""Loopback HTTP service that keeps one SAM2 image model resident on GPU."""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


SAM_ROOT = Path(__file__).resolve().parents[1]
MAX_REQUEST_BYTES = 32 * 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local SAM2 segmentation service.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=SAM_ROOT / "checkpoints" / "sam2" / "sam2.1_hiera_large.pt",
    )
    parser.add_argument(
        "--model-config",
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
    )
    return parser.parse_args()


def encode_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def representative_pixel(mask: np.ndarray, *, bottom: bool = False) -> list[int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise RuntimeError("SAM2 returned an empty mask")
    if bottom:
        keep = ys >= np.quantile(ys, 0.85)
        ys, xs = ys[keep], xs[keep]
    target_x = float(np.median(xs))
    target_y = float(np.median(ys))
    index = int(np.argmin((xs - target_x) ** 2 + (ys - target_y) ** 2))
    return [int(xs[index]), int(ys[index])]


class Sam2Engine:
    def __init__(self, args: argparse.Namespace):
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint does not exist: {args.checkpoint}")
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        self.args = args
        self.lock = threading.Lock()
        self.started_at = time.time()
        self.inference_count = 0
        self.model = build_sam2(
            args.model_config,
            str(args.checkpoint.resolve()),
            device=args.device,
            apply_postprocessing=False,
        )
        self.predictor = SAM2ImagePredictor(self.model)

    def health(self) -> dict[str, Any]:
        gpu_name = None
        if self.args.device.startswith("cuda"):
            gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
        return {
            "ok": True,
            "ready": True,
            "device": self.args.device,
            "gpu_name": gpu_name,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "model_config": self.args.model_config,
            "checkpoint": str(self.args.checkpoint.resolve()),
            "inference_count": self.inference_count,
            "uptime_s": round(time.time() - self.started_at, 3),
        }

    def segment(self, payload: dict[str, Any]) -> dict[str, Any]:
        encoded = payload.get("image_base64")
        if not isinstance(encoded, str) or not encoded:
            raise ValueError("image_base64 is required")
        try:
            image_bytes = base64.b64decode(encoded, validate=True)
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as exc:
            raise ValueError(f"invalid image_base64: {exc}") from exc
        image = np.array(pil_image, copy=True)
        height, width = image.shape[:2]

        box_norm = payload.get("box_xyxy_normalized")
        if not isinstance(box_norm, list) or len(box_norm) != 4:
            raise ValueError("box_xyxy_normalized must be [x0,y0,x1,y1]")
        box_norm = [float(value) for value in box_norm]
        x0, y0, x1, y1 = box_norm
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError("normalized box must satisfy 0<=x0<x1<=1 and 0<=y0<y1<=1")
        box = np.asarray(
            [x0 * width, y0 * height, x1 * width, y1 * height],
            dtype=np.float32,
        )

        started = time.perf_counter()
        with self.lock, torch.inference_mode():
            autocast = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if self.args.device.startswith("cuda")
                else None
            )
            if autocast is None:
                self.predictor.set_image(image)
                masks, scores, _ = self.predictor.predict(
                    box=box, multimask_output=False
                )
            else:
                with autocast:
                    self.predictor.set_image(image)
                    masks, scores, _ = self.predictor.predict(
                        box=box, multimask_output=False
                    )
            if self.args.device.startswith("cuda"):
                torch.cuda.synchronize()
            self.inference_count += 1

        best = int(np.argmax(scores))
        mask = np.asarray(masks[best], dtype=bool)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            raise RuntimeError("SAM2 returned an empty mask")
        center = representative_pixel(mask)
        bottom = representative_pixel(mask, bottom=True)

        blended = image.astype(np.float32)
        red = np.asarray([255.0, 45.0, 45.0], dtype=np.float32)
        blended[mask] = blended[mask] * 0.45 + red * 0.55
        overlay = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(overlay)
        draw.rectangle(tuple(float(value) for value in box), outline=(255, 230, 0), width=max(3, width // 400))
        for (px, py), fill in ((center, (0, 255, 255)), (bottom, (0, 255, 0))):
            radius = max(5, width // 250)
            draw.ellipse(
                (px - radius, py - radius, px + radius, py + radius),
                fill=fill,
                outline=(0, 0, 0),
                width=2,
            )

        return {
            "ok": True,
            "target": str(payload.get("target") or ""),
            "image_size_wh": [width, height],
            "box_xyxy_normalized": box_norm,
            "box_xyxy_pixels": [float(value) for value in box],
            "sam_score": float(scores[best]),
            "mask_pixel_count": int(mask.sum()),
            "mask_fraction": float(mask.mean()),
            "mask_bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "center_pixel_xy": center,
            "bottom_pixel_xy": bottom,
            "inference_s": round(time.perf_counter() - started, 3),
            "mask_png_base64": encode_png(Image.fromarray(mask.astype(np.uint8) * 255)),
            "overlay_png_base64": encode_png(overlay),
        }


class Sam2Handler(BaseHTTPRequestHandler):
    engine: Sam2Engine

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}", flush=True)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(HTTPStatus.OK, self.engine.health())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/segment":
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                raise ValueError(f"invalid Content-Length: {length}")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            result = self.engine.segment(payload)
            self._send_json(HTTPStatus.OK, result)
        except ValueError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
            )

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    args = parse_args()
    engine = Sam2Engine(args)
    Sam2Handler.engine = engine
    server = ThreadingHTTPServer((args.host, args.port), Sam2Handler)
    print(
        json.dumps(
            {"event": "ready", "url": f"http://{args.host}:{args.port}", **engine.health()},
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
