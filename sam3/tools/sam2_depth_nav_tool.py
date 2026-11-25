#!/usr/bin/env python3
"""SAM2-mask + aligned depth + camera pose -> UE/NavMesh target.

The file intentionally lives outside the recorder/agent implementation.  Its
core can be tested from saved aligned RGB/depth data, while the
``Sam2DepthNavigationTool`` adapter can later be registered in a ReAct
toolset once the recorder supplies one synchronized RGB/depth/pose snapshot.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import zlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


import numpy as np
from PIL import Image, ImageFilter

from sam2_current_view_tool import call_segment_service


SAM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE = SAM_ROOT / "outputs" / "20260904_192008_aligned_rgb_depth"


def navigation_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "navigate_to_segmented_target",
            "description": (
                "Select a target in the current first-person image. Use SAM2 and synchronized depth to filter background and glass artifacts, "
                "estimate a position in front of the target, and approach it using NavMesh."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Target to approach."},
                    "box_xyxy_normalized": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Approximate target box [x0,y0,x1,y1], normalized to 0..1.",
                    },
                    "stop_distance_cm": {
                        "type": "number",
                        "minimum": 50.0,
                        "maximum": 500.0,
                        "description": "Stopping distance before the target surface, default 120 cm.",
                    },
                },
                "required": ["target", "box_xyxy_normalized"],
                "additionalProperties": False,
            },
        },
    }


@dataclass
class AlignedSnapshot:
    image_bytes: bytes
    depth_cm: np.ndarray
    camera_location_cm: list[float]
    camera_rotation_degrees: list[float]
    hfov_degrees: float
    navigation_z_cm: float | None = None
    snapshot_id: str = ""


def snapshot_from_recorder(recorder_client: Any) -> AlignedSnapshot:
    """Decode the recorder's atomic /api/rgbd_snapshot response."""
    response = recorder_client.get_json("/api/rgbd_snapshot")
    body = response.get("result", response) if isinstance(response, dict) else {}
    if not isinstance(body, dict) or not body.get("rgb_jpeg_base64"):
        raise RuntimeError(f"Recorder returned no RGBD snapshot: {response}")
    image_bytes = base64.b64decode(body["rgb_jpeg_base64"], validate=True)
    compressed = base64.b64decode(body["depth_npy_zlib_base64"], validate=True)
    depth = np.load(io.BytesIO(zlib.decompress(compressed)), allow_pickle=False)
    expected_shape = tuple(int(value) for value in body.get("depth_shape", []))
    if expected_shape and depth.shape != expected_shape:
        raise RuntimeError(f"Decoded depth shape mismatch: {depth.shape} != {expected_shape}")
    camera_pose = list(body.get("camera_pose") or [])
    agent_pose = list(body.get("agent_pose") or [])
    if len(camera_pose) < 6:
        raise RuntimeError(f"Recorder returned incomplete camera pose: {camera_pose}")
    navigation_z = float(agent_pose[2]) if len(agent_pose) >= 3 else float(camera_pose[2])
    return AlignedSnapshot(
        image_bytes=image_bytes,
        depth_cm=np.asarray(depth, dtype=np.float32),
        camera_location_cm=[float(value) for value in camera_pose[:3]],
        camera_rotation_degrees=[float(value) for value in camera_pose[3:6]],
        hfov_degrees=float(body["hfov_degrees"]),
        navigation_z_cm=navigation_z,
        snapshot_id=str(body.get("snapshot_id") or ""),
    )


def _validate_box(box: list[float]) -> list[float]:
    if len(box) != 4:
        raise ValueError("box_xyxy_normalized must contain four values")
    values = [float(value) for value in box]
    x0, y0, x1, y1 = values
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("box must satisfy 0<=x0<x1<=1 and 0<=y0<y1<=1")
    return values


def _decode_mask(encoded: str, shape: tuple[int, int]) -> np.ndarray:
    payload = base64.b64decode(encoded, validate=True)
    mask = np.asarray(Image.open(io.BytesIO(payload)).convert("L")) > 0
    if mask.shape != shape:
        raise ValueError(f"SAM2 mask/depth shape mismatch: {mask.shape} != {shape}")
    return mask


def _erode_or_fallback(mask: np.ndarray, erosion_px: int) -> tuple[np.ndarray, bool]:
    if erosion_px <= 0:
        return mask, False
    size = erosion_px * 2 + 1
    eroded = np.asarray(
        Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(size))
    ) > 0
    minimum = max(32, int(mask.sum() * 0.20))
    if int(eroded.sum()) < minimum:
        return mask, False
    return eroded, True


def dominant_depth_cluster(
    mask: np.ndarray,
    depth_cm: np.ndarray,
    *,
    erosion_px: int = 2,
    max_depth_cm: float = 65000.0,
    gap_abs_cm: float = 80.0,
    gap_rel: float = 0.08,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the largest continuous 1-D depth cluster inside a SAM mask.

    A transparent window or a hole may contain the background depth even when
    it lies inside the semantic object mask.  Splitting sorted mask depths at
    large absolute/relative gaps and selecting the largest cluster rejects
    those minority surfaces without trusting the box centre pixel.
    """

    if depth_cm.ndim != 2 or depth_cm.shape != mask.shape:
        raise ValueError("depth must be HxW and aligned with the SAM2 mask")
    work_mask, eroded = _erode_or_fallback(mask, erosion_px)
    valid = (
        work_mask
        & np.isfinite(depth_cm)
        & (depth_cm > 0.0)
        & (depth_cm < float(max_depth_cm))
    )
    ys, xs = np.nonzero(valid)
    if len(xs) < 16:
        raise RuntimeError(f"SAM2 mask contains too few valid depth pixels: {len(xs)}")

    values = depth_cm[ys, xs].astype(np.float64, copy=False)
    order = np.argsort(values)
    sorted_values = values[order]
    gaps = np.diff(sorted_values)
    thresholds = np.maximum(float(gap_abs_cm), sorted_values[:-1] * float(gap_rel))
    split_at = (np.flatnonzero(gaps > thresholds) + 1).tolist()
    boundaries = [0, *split_at, len(sorted_values)]
    clusters: list[dict[str, Any]] = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        part = sorted_values[start:end]
        clusters.append(
            {
                "start": int(start),
                "end": int(end),
                "count": int(end - start),
                "fraction": float((end - start) / len(sorted_values)),
                "min_cm": float(part[0]),
                "median_cm": float(np.median(part)),
                "max_cm": float(part[-1]),
            }
        )
    selected_index = max(
        range(len(clusters)),
        key=lambda index: (clusters[index]["count"], -clusters[index]["median_cm"]),
    )
    selected = clusters[selected_index]
    chosen_sorted = order[selected["start"] : selected["end"]]
    foreground = np.zeros(mask.shape, dtype=bool)
    foreground[ys[chosen_sorted], xs[chosen_sorted]] = True
    diagnostics = {
        "sam_mask_pixels": int(mask.sum()),
        "depth_candidate_pixels": int(len(values)),
        "erosion_px": int(erosion_px),
        "erosion_applied": eroded,
        "gap_abs_cm": float(gap_abs_cm),
        "gap_rel": float(gap_rel),
        "clusters": [
            {key: value for key, value in item.items() if key not in {"start", "end"}}
            for item in clusters
        ],
        "selected_cluster_index": int(selected_index),
        "selected_fraction": float(selected["fraction"]),
        "rejected_depth_pixels": int(len(values) - selected["count"]),
    }
    return foreground, diagnostics


def _camera_axes(rotation_degrees: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(rotation_degrees) != 3:
        raise ValueError("camera rotation must be [pitch,yaw,roll]")
    pitch, yaw, roll = (math.radians(float(value)) for value in rotation_degrees)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    forward = np.asarray([cp * cy, cp * sy, sp], dtype=np.float64)
    right = np.asarray(
        [sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp],
        dtype=np.float64,
    )
    up = np.asarray(
        [-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp],
        dtype=np.float64,
    )
    return forward, right, up


def backproject_mask_to_world(
    foreground: np.ndarray,
    depth_cm: np.ndarray,
    *,
    camera_location_cm: list[float],
    camera_rotation_degrees: list[float],
    hfov_degrees: float,
    depth_mode: str = "range",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Backproject foreground pixels using Unreal X-forward/Y-right/Z-up axes."""

    height, width = depth_cm.shape
    ys, xs = np.nonzero(foreground)
    if len(xs) == 0:
        raise RuntimeError("foreground depth cluster is empty")
    tan_half_h = math.tan(math.radians(float(hfov_degrees)) / 2.0)
    tan_half_v = tan_half_h * height / width
    local_right = (2.0 * (xs.astype(np.float64) + 0.5) / width - 1.0) * tan_half_h
    local_up = (1.0 - 2.0 * (ys.astype(np.float64) + 0.5) / height) * tan_half_v
    rays = np.column_stack((np.ones(len(xs)), local_right, local_up))
    distances = depth_cm[ys, xs].astype(np.float64)
    if depth_mode == "range":
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        local_points = rays * distances[:, None]
    elif depth_mode == "axial":
        local_points = rays * distances[:, None]
    else:
        raise ValueError("depth_mode must be 'range' or 'axial'")

    forward, right, up = _camera_axes(camera_rotation_degrees)
    rotation = np.column_stack((forward, right, up))
    camera = np.asarray(camera_location_cm, dtype=np.float64)
    if camera.shape != (3,):
        raise ValueError("camera location must contain X,Y,Z")
    world_points = camera[None, :] + local_points @ rotation.T
    surface = np.median(world_points, axis=0)
    closest = int(np.argmin(np.linalg.norm(world_points - surface[None, :], axis=1)))
    representative = {
        "pixel_xy": [int(xs[closest]), int(ys[closest])],
        "depth_cm": float(distances[closest]),
        "world_cm": [float(value) for value in world_points[closest]],
    }
    return surface, representative


def _single_pixel_world(
    x: int,
    y: int,
    depth_value_cm: float,
    shape: tuple[int, int],
    camera_location_cm: list[float],
    camera_rotation_degrees: list[float],
    hfov_degrees: float,
    depth_mode: str,
) -> list[float] | None:
    if not math.isfinite(depth_value_cm) or depth_value_cm <= 0.0:
        return None
    one = np.zeros(shape, dtype=bool)
    one[y, x] = True
    point, _ = backproject_mask_to_world(
        one,
        np.where(one, depth_value_cm, 0.0).astype(np.float32),
        camera_location_cm=camera_location_cm,
        camera_rotation_degrees=camera_rotation_degrees,
        hfov_degrees=hfov_degrees,
        depth_mode=depth_mode,
    )
    return [float(value) for value in point]


def locate_navigation_target(
    *,
    mask: np.ndarray,
    depth_cm: np.ndarray,
    box_xyxy_normalized: list[float],
    camera_location_cm: list[float],
    camera_rotation_degrees: list[float],
    hfov_degrees: float,
    stop_distance_cm: float = 120.0,
    navigation_z_cm: float | None = None,
    depth_mode: str = "range",
    erosion_px: int = 2,
    min_cluster_fraction: float = 0.35,
) -> tuple[dict[str, Any], np.ndarray]:
    box = _validate_box(box_xyxy_normalized)
    foreground, depth_filter = dominant_depth_cluster(
        mask,
        depth_cm,
        erosion_px=erosion_px,
    )
    if depth_filter["selected_fraction"] < float(min_cluster_fraction):
        raise RuntimeError(
            "No dominant target-surface depth cluster: "
            f"fraction={depth_filter['selected_fraction']:.3f} < {min_cluster_fraction:.3f}"
        )
    surface, representative = backproject_mask_to_world(
        foreground,
        depth_cm,
        camera_location_cm=camera_location_cm,
        camera_rotation_degrees=camera_rotation_degrees,
        hfov_degrees=hfov_degrees,
        depth_mode=depth_mode,
    )
    camera = np.asarray(camera_location_cm, dtype=np.float64)
    toward_camera = camera[:2] - surface[:2]
    horizontal_distance = float(np.linalg.norm(toward_camera))
    if horizontal_distance < 1e-6:
        raise RuntimeError("target surface has no horizontal displacement from camera")
    safe_stop = min(float(stop_distance_cm), max(0.0, horizontal_distance - 50.0))
    approach_xy = surface[:2] + toward_camera / horizontal_distance * safe_stop
    approach_z = float(camera[2] if navigation_z_cm is None else navigation_z_cm)
    approach = [float(approach_xy[0]), float(approach_xy[1]), approach_z]

    height, width = depth_cm.shape
    x0, y0, x1, y1 = box
    center_x = min(width - 1, max(0, int(round(((x0 + x1) * 0.5) * width - 0.5))))
    center_y = min(height - 1, max(0, int(round(((y0 + y1) * 0.5) * height - 0.5))))
    naive_depth = float(depth_cm[center_y, center_x])
    naive_world = _single_pixel_world(
        center_x,
        center_y,
        naive_depth,
        depth_cm.shape,
        camera_location_cm,
        camera_rotation_degrees,
        hfov_degrees,
        depth_mode,
    )
    result = {
        "ok": True,
        "depth_mode": depth_mode,
        "camera_location_cm": [float(value) for value in camera_location_cm],
        "camera_rotation_degrees": [float(value) for value in camera_rotation_degrees],
        "hfov_degrees": float(hfov_degrees),
        "depth_filter": depth_filter,
        "representative_foreground_sample": representative,
        "surface_world_cm": [float(value) for value in surface],
        "horizontal_surface_distance_cm": horizontal_distance,
        "stop_distance_cm": safe_stop,
        "navigation_target_world_cm": approach,
        "naive_box_center": {
            "pixel_xy": [center_x, center_y],
            "depth_cm": naive_depth,
            "world_cm": naive_world,
        },
    }
    return result, foreground


def _save_artifacts(
    output_root: Path,
    image_bytes: bytes,
    mask_png: bytes,
    overlay_png: bytes,
    foreground: np.ndarray,
    result: dict[str, Any],
) -> dict[str, Any]:
    output_dir = output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=False)
    input_suffix = ".jpg" if image_bytes.startswith(b"\xff\xd8") else ".png"
    paths = {
        "input_image": output_dir / f"input{input_suffix}",
        "sam_mask_png": output_dir / "sam_mask.png",
        "sam_overlay_png": output_dir / "sam_overlay.png",
        "foreground_depth_mask_png": output_dir / "foreground_depth_mask.png",
        "result_json": output_dir / "result.json",
    }
    paths["input_image"].write_bytes(image_bytes)
    paths["sam_mask_png"].write_bytes(mask_png)
    paths["sam_overlay_png"].write_bytes(overlay_png)
    Image.fromarray(foreground.astype(np.uint8) * 255).save(paths["foreground_depth_mask_png"])
    result["artifacts"] = {key: str(path.resolve()) for key, path in paths.items()}
    paths["result_json"].write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def segment_and_locate(
    snapshot: AlignedSnapshot,
    *,
    service_url: str,
    target: str,
    box_xyxy_normalized: list[float],
    stop_distance_cm: float,
    output_root: Path,
    timeout: float = 120.0,
    depth_mode: str = "range",
) -> dict[str, Any]:
    box = _validate_box(box_xyxy_normalized)
    depth = np.asarray(snapshot.depth_cm, dtype=np.float32)
    with Image.open(io.BytesIO(snapshot.image_bytes)) as image:
        image_shape = (image.height, image.width)
    if depth.shape != image_shape:
        raise ValueError(f"RGB/depth shape mismatch: {image_shape} != {depth.shape}")
    sam_result = call_segment_service(
        service_url,
        snapshot.image_bytes,
        target,
        box,
        timeout,
    )
    if not sam_result.get("ok"):
        raise RuntimeError(str(sam_result.get("error") or sam_result))
    mask_png = base64.b64decode(sam_result["mask_png_base64"], validate=True)
    overlay_png = base64.b64decode(sam_result["overlay_png_base64"], validate=True)
    mask = _decode_mask(sam_result["mask_png_base64"], depth.shape)
    located, foreground = locate_navigation_target(
        mask=mask,
        depth_cm=depth,
        box_xyxy_normalized=box,
        camera_location_cm=snapshot.camera_location_cm,
        camera_rotation_degrees=snapshot.camera_rotation_degrees,
        hfov_degrees=snapshot.hfov_degrees,
        stop_distance_cm=stop_distance_cm,
        navigation_z_cm=snapshot.navigation_z_cm,
        depth_mode=depth_mode,
    )
    located.update(
        {
            "target": target,
            "snapshot_id": snapshot.snapshot_id,
            "box_xyxy_normalized": box,
            "sam_score": float(sam_result["sam_score"]),
            "sam_mask_pixel_count": int(sam_result["mask_pixel_count"]),
        }
    )
    return _save_artifacts(
        output_root,
        snapshot.image_bytes,
        mask_png,
        overlay_png,
        foreground,
        located,
    )


class Sam2DepthNavigationTool:
    """Integration-ready adapter; snapshot_provider must be RGB/depth/pose atomic."""

    def __init__(
        self,
        *,
        snapshot_provider: Callable[[], AlignedSnapshot],
        recorder_client: Any,
        service_url: str = "http://127.0.0.1:7862",
        output_root: Path = SAM_ROOT / "outputs" / "sam2_depth_nav",
        timeout: float = 120.0,
    ):
        self.snapshot_provider = snapshot_provider
        self.recorder_client = recorder_client
        self.service_url = service_url
        self.output_root = output_root
        self.timeout = timeout

    def locate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return segment_and_locate(
            self.snapshot_provider(),
            service_url=self.service_url,
            target=str(arguments.get("target") or ""),
            box_xyxy_normalized=list(arguments["box_xyxy_normalized"]),
            stop_distance_cm=float(arguments.get("stop_distance_cm") or 120.0),
            output_root=self.output_root,
            timeout=self.timeout,
        )

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self.locate(arguments)
        target = result["navigation_target_world_cm"]
        check = self.recorder_client.post_json("/api/check_path", {"location": target})
        check_body = check.get("result", check) if isinstance(check, dict) else {}
        path_points = int(check_body.get("path_points") or 0)
        result["path_check"] = check
        if path_points <= 1:
            result["ok"] = False
            result["navigation"] = {"executed": False, "reason": "NavMesh path is not reachable"}
            return result
        result["navigation"] = {
            "executed": True,
            "response": self.recorder_client.navigate(target),
        }
        return result


def _snapshot_from_files(args: argparse.Namespace) -> AlignedSnapshot:
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    camera_location = args.camera_location or metadata.get("location_cm")
    camera_rotation = args.camera_rotation or metadata.get("rotation_degrees")
    hfov = args.hfov if args.hfov is not None else metadata.get("hfov_degrees")
    if camera_location is None or camera_rotation is None or hfov is None:
        raise ValueError("camera location, rotation and hfov are required")
    return AlignedSnapshot(
        image_bytes=args.image.read_bytes(),
        depth_cm=np.load(args.depth),
        camera_location_cm=list(camera_location),
        camera_rotation_degrees=list(camera_rotation),
        hfov_degrees=float(hfov),
        navigation_z_cm=args.navigation_z,
        snapshot_id=str(args.image.resolve()),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SAM2 mask + aligned depth -> robust UE/NavMesh target"
    )
    parser.add_argument("--service-url", default="http://127.0.0.1:7862")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=SAM_ROOT / "outputs" / "sam2_depth_nav",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schema")
    locate = sub.add_parser("locate")
    locate.add_argument("--image", type=Path, default=DEFAULT_SAMPLE / "rgb.png")
    locate.add_argument("--depth", type=Path, default=DEFAULT_SAMPLE / "depth_cm.npy")
    locate.add_argument("--metadata", type=Path, default=DEFAULT_SAMPLE / "metrics.json")
    locate.add_argument("--target", required=True)
    locate.add_argument("--box", nargs=4, type=float, required=True)
    locate.add_argument("--stop-distance-cm", type=float, default=120.0)
    locate.add_argument("--camera-location", nargs=3, type=float)
    locate.add_argument("--camera-rotation", nargs=3, type=float)
    locate.add_argument("--hfov", type=float)
    locate.add_argument("--navigation-z", type=float)
    locate.add_argument("--depth-mode", choices=("range", "axial"), default="range")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "schema":
        print(json.dumps(navigation_tool_schema(), ensure_ascii=False, indent=2))
        return 0
    result = segment_and_locate(
        _snapshot_from_files(args),
        service_url=args.service_url,
        target=args.target,
        box_xyxy_normalized=list(args.box),
        stop_distance_cm=args.stop_distance_cm,
        output_root=args.output_root,
        timeout=args.timeout,
        depth_mode=args.depth_mode,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
