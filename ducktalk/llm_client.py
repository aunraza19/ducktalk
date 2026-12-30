"""Client for llama.cpp's `llama-server` (OpenAI-compatible HTTP API). Standard library only."""
import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Iterator, Protocol

from . import config


@dataclass
class Completion:
    text: str
    tokens: int
    secs: float
    tok_s: float


class LLM(Protocol):
    """What the orchestrator needs from a model. Tests supply a fake with the same shape."""
    def healthy(self) -> bool: ...
    def stream(self, messages: list[dict], max_tokens: int = ..., sample: bool = ...) -> Iterator[tuple]: ...


class LlamaClient:
    def __init__(self, base_url: str = config.LLAMA_URL, timeout: int = config.MODEL_TIMEOUT_S):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def stream(self, messages: list[dict], max_tokens: int = config.MAX_NEW_TOKENS,
               sample: bool = False) -> Iterator[tuple]:
        """Yield ("token", text) for each chunk, then ("done", Completion). Greedy unless `sample`."""
        body = {"messages": messages, "max_tokens": max_tokens, "stream": True, "cache_prompt": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},      # thinking mode is off, as in training
                "temperature": 0.7 if sample else 0.0, "top_p": 0.95 if sample else 1.0}
        req = urllib.request.Request(self.base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        parts: list[str] = []
        chunks = 0
        usage_tokens, server_tps = 0, 0.0
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # closing this stops generation
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                for ch in obj.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        parts.append(piece)
                        chunks += 1
                        yield ("token", piece)
                usage_tokens = (obj.get("usage") or {}).get("completion_tokens") or usage_tokens
                server_tps = (obj.get("timings") or {}).get("predicted_per_second") or server_tps
        secs = time.time() - t0
        tokens = usage_tokens or chunks
        yield ("done", Completion("".join(parts), tokens, secs, server_tps or tokens / max(secs, 1e-6)))

    def chat(self, messages: list[dict], max_tokens: int = config.MAX_NEW_TOKENS,
             sample: bool = False) -> Completion:
        """Non-streaming convenience for scripts: runs the stream to the end."""
        for kind, value in self.stream(messages, max_tokens, sample):
            if kind == "done":
                return value
        raise RuntimeError("model stream ended without a result")
