#!/usr/bin/env python3
"""Runtime hooks for recording model I/O and post-action observations."""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return _jsonable(value.model_dump())
        except Exception:
            pass
    return repr(value)


def _materialize_message_images(writer: "TraceWriter", messages: list[dict[str, Any]], stem: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Copy messages and store inline data-url images as trace files."""

    copied_messages: list[dict[str, Any]] = []
    image_paths: list[str] = []
    for message in messages:
        copied = dict(message)
        content = copied.get("content")
        if isinstance(content, list):
            new_content: list[Any] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    image_url = part.get("image_url") if isinstance(part.get("image_url"), dict) else {}
                    url = str(image_url.get("url") or "")
                    prefix, separator, encoded = url.partition(",")
                    if separator and prefix.lower().startswith("data:image/") and ";base64" in prefix.lower():
                        redacted_part = dict(part)
                        try:
                            image_path = writer.save_inline_image(encoded, f"{stem}_{len(image_paths) + 1}")
                            image_paths.append(image_path)
                            redacted_part["image_url"] = {"url": image_path}
                            redacted_part["trace_image_path"] = image_path
                        except Exception as exc:
                            redacted_part["image_url"] = {"url": "<invalid_inline_image>"}
                            redacted_part["image_error"] = f"{type(exc).__name__}: {exc}"
                        new_content.append(redacted_part)
                        continue
                new_content.append(part)
            copied["content"] = new_content
        copied_messages.append(copied)
    return copied_messages, image_paths


class TraceWriter:
    """Append-only trace writer whose files can be consumed while the agent runs."""

    def __init__(self, trace_dir: Path):
        self.trace_dir = trace_dir.resolve()
        self.image_dir = self.trace_dir / "images"
        self.trace_path = self.trace_dir / "trace.jsonl"
        self.status_path = self.trace_dir / "status.json"
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._inline_image_cache: dict[str, str] = {}
        self._sequence = self._last_sequence()
        self.set_status("starting")

    def _last_sequence(self) -> int:
        if not self.trace_path.exists():
            return 0
        last = 0
        with self.trace_path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    last = max(last, int(json.loads(line).get("sequence") or 0))
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
        return last

    def append(self, kind: str, **payload: Any) -> dict[str, Any]:
        with self._lock:
            self._sequence += 1
            item = {
                "sequence": self._sequence,
                "time": datetime.now().isoformat(timespec="milliseconds"),
                "kind": kind,
                **_jsonable(payload),
            }
            with self.trace_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                stream.flush()
            return item

    def save_image(self, jpeg: bytes, stem: str) -> str:
        safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
        relative = Path("images") / f"{self._sequence + 1:05d}_{safe_stem}.jpg"
        (self.trace_dir / relative).write_bytes(jpeg)
        return relative.as_posix()

    def save_inline_image(self, encoded: str, stem: str) -> str:
        digest = hashlib.sha256(encoded.encode("ascii", errors="ignore")).hexdigest()
        cached = self._inline_image_cache.get(digest)
        if cached is not None:
            return cached
        image_bytes = base64.b64decode(encoded)
        image_path = self.save_image(image_bytes, f"{stem}_{digest[:12]}")
        self._inline_image_cache[digest] = image_path
        return image_path

    def set_status(self, state: str, **extra: Any) -> None:
        value = {
            "state": state,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            **_jsonable(extra),
        }
        temporary = self.status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.status_path)


def install_hooks(base_module: Any, writer: TraceWriter) -> Callable[[], None]:
    """Install hooks and return a function that restores the original methods."""

    llm_cls = base_module.OpenAICompatibleLLM
    toolset_cls = base_module.SceneToolset
    originals = {
        "for_llm": llm_cls.for_llm.__func__,
        "for_vlm": llm_cls.for_vlm.__func__,
        "chat": llm_cls.chat,
        "judge_image": llm_cls.judge_image,
        "execute": toolset_cls.execute,
    }

    def tagged_factory(role: str, original: Callable[..., Any]):
        def factory(cls: Any, args: Any):
            instance = original(cls, args)
            instance._visualize_role = role
            return instance

        return classmethod(factory)

    def chat(self: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None):
        call_id = uuid.uuid4().hex
        role = getattr(self, "_visualize_role", "llm")
        safe_messages, input_images = _materialize_message_images(writer, messages, f"{role}_chat_input")
        wire = {}
        if getattr(self, "api_mode", "chat") == "responses":
            from responses_transport import build_request

            def materialize(value):
                if isinstance(value, list):
                    return [materialize(v) for v in value]
                if isinstance(value, dict):
                    copied = {k: materialize(v) for k, v in value.items()}
                    url = value.get("image_url")
                    if value.get("type") == "input_image" and isinstance(url, str) and url.startswith("data:image/"):
                        copied["image_url"] = writer.save_inline_image(url.split(",", 1)[1], "responses_input")
                    return copied
                return value

            wire = {"wire_request": materialize(build_request(
                self.model, messages, tools, self.max_tokens, getattr(self, "reasoning_effort", None)))}
        writer.append(
            "model_request",
            call_id=call_id,
            role=role,
            model=self.model,
            api_mode=getattr(self, "api_mode", "chat"),
            reasoning_effort=getattr(self, "reasoning_effort", None),
            messages=safe_messages,
            input_images=input_images,
            tools=tools or [],
            **wire,
        )
        started = time.time()
        try:
            result = originals["chat"](self, messages, tools)
        except Exception as exc:
            writer.append(
                "model_error",
                call_id=call_id,
                role=role,
                duration_s=round(time.time() - started, 3),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        writer.append(
            "model_response",
            call_id=call_id,
            role=role,
            duration_s=round(time.time() - started, 3),
            response=result,
        )
        return result

    def judge_image(self: Any, prompt: str, jpeg: bytes):
        call_id = uuid.uuid4().hex
        role = getattr(self, "_visualize_role", "vlm")
        image_path = writer.save_image(jpeg, f"{role}_input")
        writer.append(
            "model_request",
            call_id=call_id,
            role=role,
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            input_images=[image_path],
            tools=[],
        )
        started = time.time()
        try:
            # Reproduce the original method so both the raw text and parsed value are retained.
            image_b64 = base64.b64encode(jpeg).decode("ascii")
            response = self.client.chat.completions.create(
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
            raw_content = response.choices[0].message.content or ""
            parsed = base_module.parse_jsonish(raw_content)
        except Exception as exc:
            writer.append(
                "model_error",
                call_id=call_id,
                role=role,
                duration_s=round(time.time() - started, 3),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        writer.append(
            "model_response",
            call_id=call_id,
            role=role,
            duration_s=round(time.time() - started, 3),
            response={"raw_content": raw_content, "parsed": parsed},
        )
        return parsed

    def execute(self: Any, name: str, tool_args: dict[str, Any]):
        action_id = uuid.uuid4().hex
        writer.append("action_request", action_id=action_id, tool=name, arguments=tool_args)
        started = time.time()
        try:
            result = originals["execute"](self, name, tool_args)
        except Exception as exc:
            writer.append(
                "action_error",
                action_id=action_id,
                tool=name,
                duration_s=round(time.time() - started, 3),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        image_path = None
        image_error = None
        try:
            jpeg = self.client.read_stream_jpeg("player", timeout=float(self.args.stream_timeout))
            if jpeg:
                image_path = writer.save_image(jpeg, f"after_{name}")
        except Exception as exc:
            image_error = f"{type(exc).__name__}: {exc}"
        writer.append(
            "action_result",
            action_id=action_id,
            tool=name,
            duration_s=round(time.time() - started, 3),
            success=result.success,
            output=result.output,
            data=result.data,
            after_image=image_path,
            image_error=image_error,
        )
        return result

    llm_cls.for_llm = tagged_factory("llm", originals["for_llm"])
    llm_cls.for_vlm = tagged_factory("vlm", originals["for_vlm"])
    llm_cls.chat = chat
    llm_cls.judge_image = judge_image
    toolset_cls.execute = execute

    def restore() -> None:
        llm_cls.for_llm = classmethod(originals["for_llm"])
        llm_cls.for_vlm = classmethod(originals["for_vlm"])
        llm_cls.chat = originals["chat"]
        llm_cls.judge_image = originals["judge_image"]
        toolset_cls.execute = originals["execute"]

    return restore
