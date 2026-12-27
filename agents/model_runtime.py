"""One shared, serialized ChemLLM runtime with independent per-agent sessions.

Agent 1 (retrieval strategy, tools) and Agent 2 (scientific interpretation, no
tools) use the *same configured ChemLLM model* through one ``OllamaClient``, so
the model is loaded once and never reloaded between agents.  Each agent works in
its own ``ChemLLMSession``: its own system prompt, its own message transcript,
its own output schema.  Sessions never share mutable state with each other.

Inference calls are serialized by default (one process-wide lock per Ollama
endpoint) to avoid local resource contention on large generations.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from agents.ollama_client import CHEMLLM_MODEL, OllamaChatResponse, OllamaClient, OllamaError

_ENDPOINT_LOCKS: dict[str, threading.RLock] = {}
_ENDPOINT_LOCKS_GUARD = threading.Lock()


def _endpoint_lock(base_url: str) -> threading.RLock:
    with _ENDPOINT_LOCKS_GUARD:
        return _ENDPOINT_LOCKS.setdefault(base_url, threading.RLock())


def serialization_enabled() -> bool:
    return os.getenv("COSIN_SERIALIZE_INFERENCE", "true").strip().casefold() not in {"0", "false", "no", "off"}


class SerializedOllamaClient(OllamaClient):
    """``OllamaClient`` whose ``chat`` holds a per-endpoint lock for the whole generation."""

    def __init__(self, *args: Any, serialize: bool | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.serialize = serialization_enabled() if serialize is None else bool(serialize)
        self.inference_calls = 0
        self.max_concurrent_observed = 0
        self._active = 0
        self._counter_lock = threading.Lock()

    def chat(self, *args: Any, **kwargs: Any) -> OllamaChatResponse:
        lock = _endpoint_lock(self.base_url) if self.serialize else None
        if lock is not None:
            lock.acquire()
        try:
            with self._counter_lock:
                self._active += 1
                self.inference_calls += 1
                self.max_concurrent_observed = max(self.max_concurrent_observed, self._active)
            try:
                return super().chat(*args, **kwargs)
            finally:
                with self._counter_lock:
                    self._active -= 1
        finally:
            if lock is not None:
                lock.release()


class ModelOutputInvalid(ValueError):
    """The model answered, but not with usable JSON for the requested schema."""

    def __init__(self, message: str, *, raw_content: str = "") -> None:
        super().__init__(message)
        self.raw_content = raw_content


def parse_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating code fences and surrounding prose."""
    text = (content or "").strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    raise ModelOutputInvalid("model output was not a JSON object", raw_content=content[:1000])


@dataclass
class ChemLLMSession:
    """An agent-private conversation context on the shared model."""

    runtime: "ChemLLMRuntime"
    role: str
    system_prompt: str
    transcript: list[dict[str, str]] = field(default_factory=list)  # audit only; never shared
    calls: int = 0
    attempts: int = 0
    total_ms: int = 0
    call_metrics: list[dict[str, Any]] = field(default_factory=list)

    def generate_json(
        self,
        user_content: str,
        schema: Mapping[str, Any],
        *,
        max_tokens: int = 600,
        num_ctx: int | None = None,
        temperature: float = 0.0,
        read_timeout: float | None = None,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]
        started = time.perf_counter()
        self.attempts += 1
        # Send the action union as self-contained alternatives. An object
        # grammar built only from the shared properties allowed empty arguments.
        output_format = dict(schema)
        if "action" in schema.get("properties", {}) and schema.get("oneOf"):
            output_format = {"oneOf": schema["oneOf"]}
        try:
            chat_kwargs: dict[str, Any] = {}
            if read_timeout is not None:
                chat_kwargs["read_timeout"] = read_timeout
            response = self.runtime.client.chat(
                self.runtime.model, messages, temperature=temperature, max_tokens=max_tokens,
                num_ctx=num_ctx or self.runtime.num_ctx, format=output_format, **chat_kwargs,
            )
        except Exception as exc:
            wall_ms = round((time.perf_counter() - started) * 1000)
            self.call_metrics.append({"wall_ms": wall_ms, "error_class": type(exc).__name__})
            raise
        wall_ms = round((time.perf_counter() - started) * 1000)
        self.calls += 1
        self.total_ms += wall_ms
        raw = response.raw if isinstance(response.raw, dict) else {}

        def duration_ms(name: str) -> int | None:
            value = raw.get(name)
            return round(value / 1_000_000) if isinstance(value, (int, float)) and value >= 0 else None

        self.call_metrics.append({
            "wall_ms": wall_ms,
            "done_reason": raw.get("done_reason"),
            "output_tokens": raw.get("eval_count"),
            "response_chars": len(response.content or ""),
            "ollama_total_ms": duration_ms("total_duration"),
            "ollama_load_ms": duration_ms("load_duration"),
            "ollama_prompt_eval_ms": duration_ms("prompt_eval_duration"),
            "ollama_eval_ms": duration_ms("eval_duration"),
        })
        self.transcript.append({"role": "user", "content": user_content[:4000]})
        self.transcript.append({"role": "assistant", "content": response.content[:4000]})
        if raw.get("done") is False or raw.get("done_reason") in {"length", "max_tokens"}:
            raise ModelOutputInvalid("model output was truncated", raw_content=response.content[:1000])
        return parse_json_object(response.content)


class ChemLLMRuntime:
    """Shared model handle. Creates independent sessions; never reloads the model itself."""

    def __init__(self, client: OllamaClient | None = None, *, model: str = CHEMLLM_MODEL, num_ctx: int = 6144) -> None:
        self.client = client or SerializedOllamaClient()
        self.model = model
        self.num_ctx = num_ctx

    def session(self, role: str, system_prompt: str) -> ChemLLMSession:
        return ChemLLMSession(runtime=self, role=role, system_prompt=system_prompt)

    def describe(self) -> dict[str, Any]:
        return {"configured_model": self.model, "num_ctx": self.num_ctx,
                "serialized_inference": bool(getattr(self.client, "serialize", False))}


__all__ = [
    "ChemLLMRuntime", "ChemLLMSession", "ModelOutputInvalid", "OllamaError",
    "SerializedOllamaClient", "parse_json_object", "serialization_enabled",
]
