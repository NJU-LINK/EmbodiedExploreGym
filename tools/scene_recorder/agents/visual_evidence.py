"""Archive exact model-input bytes without changing the model's input or actions."""
from __future__ import annotations

import base64
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any


def archive_input_image(data: bytes, directory: Path | None, mime: str = "image/jpeg") -> dict[str, Any]:
    if directory is None:
        return {"image_archive_error": "run evidence directory not configured"}
    try:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data).hexdigest()
        suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(mime, ".bin")
        path = directory / (digest + suffix)
        if not path.exists():
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(dir=directory, prefix=".input-", delete=False) as f:
                    temp_path = Path(f.name)
                    f.write(data)
                os.replace(temp_path, path)
            finally:
                if temp_path is not None and temp_path.exists():
                    temp_path.unlink()
        return {"image_path": str(Path(directory.name) / path.name), "image_sha256": digest,
                "image_bytes": len(data), "image_provenance": "exact_model_input_bytes"}
    except OSError as exc:
        return {"image_archive_error": type(exc).__name__ + ": " + str(exc)}


def archive_inline_image(url: str, directory: Path | None) -> dict[str, Any]:
    prefix, separator, encoded = url.partition(",")
    if not separator or "<redacted" in encoded:
        return {"image_archive_error": "original inline image unavailable"}
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError:
        return {"image_archive_error": "invalid inline image base64"}
    return archive_input_image(data, directory, prefix[5:].split(";")[0])
