"""OpenAI-compatible local LLM provider (llama.cpp server, vLLM, LocalAI, etc.)."""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable, Iterator

from ..config import LlmCfg
from .base import LLMError, LLMResult, ModelInfo, ServerUnavailable, SetupError, ThinkTagFilter, make_opener


class OpenAICompatProvider:
    """Connects to any OpenAI-compatible `/v1` local server."""

    name = "openai"

    def __init__(self, cfg: LlmCfg):
        self.cfg = cfg
        opts = cfg.provider_options("openai")
        self.base = str(opts.get("base_url") or "http://localhost:8000").rstrip("/")
        if not self.base.endswith("/v1"):
            self.base += "/v1"
        self.api_key = str(opts.get("api_key") or os.environ.get("BLAAH_API_KEY", "")).strip()
        self.extra_body = opts.get("extra_body") if isinstance(opts.get("extra_body"), dict) else {}
        self.last_stats: dict = {}
        self._opener = make_opener()

    def ensure_loaded(self, on_status: Callable[[str], None] = lambda _s: None) -> None:
        on_status(f"connecting to {self.base}…")
        models = self.list_models()
        if models and self.cfg.model not in {m.key for m in models}:
            fallback = models[0].key
            on_status(f"{self.cfg.model} not listed — using {fallback}")
            self.cfg.model = fallback
        on_status("warming up…")
        self.complete("", "Reply with OK.", max_tokens=3)
        on_status("ready")

    def list_models(self) -> list[ModelInfo]:
        with self._request("GET", "/models", timeout=10) as r:
            data = json.loads(r.read().decode("utf-8")).get("data", [])
        return [ModelInfo(key=m["id"], name=m["id"], size_gb=0.0, loaded=True) for m in data if "id" in m]

    def download(self, key: str, on_line: Callable[[str], None] = print) -> None:
        raise LLMError("models are managed on the OpenAI-compatible server")

    def complete(
        self, system: str, prompt: str, *, max_tokens: int = 512, temperature: float | None = None
    ) -> LLMResult:
        body = self._body(system, prompt, max_tokens, temperature, stream=False)
        t0 = time.perf_counter()
        with self._request("POST", "/chat/completions", body, timeout=300) as r:
            try:
                data = json.loads(r.read().decode("utf-8"))
            except (OSError, http.client.HTTPException, ValueError) as e:
                raise ServerUnavailable(f"LLM server stopped mid-reply: {e or type(e).__name__}") from None
        elapsed = max(time.perf_counter() - t0, 1e-6)
        raw_text = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        filt = ThinkTagFilter()
        text = filt.feed(raw_text) + filt.flush()
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or max(1, len(text.split())))
        tps = out_tok / elapsed
        self.last_stats = {
            "input_tokens": in_tok,
            "total_output_tokens": out_tok,
            "tokens_per_second": tps,
            "time_to_first_token_seconds": elapsed,
        }
        return LLMResult(text=text, input_tokens=in_tok, output_tokens=out_tok, tokens_per_second=tps, ttft=elapsed)

    def stream(
        self, system: str, prompt: str, *, max_tokens: int = 512, temperature: float | None = None
    ) -> Iterator[str]:
        body = self._body(system, prompt, max_tokens, temperature, stream=True)
        filt = ThinkTagFilter()
        t0 = time.perf_counter()
        first_at: float | None = None
        words = 0
        ended = False
        with self._request("POST", "/chat/completions", body, timeout=300) as r:
            try:
                for raw in r:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        ended = True
                        break
                    try:
                        ev = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    choices = ev.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = str((choice.get("delta") or {}).get("content") or "")
                    if delta:
                        cleaned = filt.feed(delta)
                        if cleaned:
                            if first_at is None:
                                first_at = time.perf_counter()
                            words += len(cleaned.split())
                            yield cleaned
                    if choice.get("finish_reason") is not None:
                        ended = True
            except (OSError, http.client.HTTPException) as e:
                raise ServerUnavailable(f"LLM server stopped mid-reply: {e or type(e).__name__}") from None
        if not ended:
            raise ServerUnavailable("LLM server closed the stream before completion")
        tail = filt.flush()
        if tail:
            words += len(tail.split())
            yield tail
        elapsed = max(time.perf_counter() - t0, 1e-6)
        self.last_stats = {
            "tokens_per_second": words * 1.3 / elapsed,
            "time_to_first_token_seconds": (first_at - t0) if first_at else elapsed,
        }

    def _body(self, system: str, prompt: str, max_tokens: int, temperature: float | None, stream: bool) -> dict:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body: dict = {
            "model": self.cfg.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        body.update(self.extra_body)
        return body

    def _request(self, method: str, path: str, body: dict | None = None, timeout: float = 10):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            return self._opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            if e.code in (400, 401, 403, 404):
                raise SetupError(f"Server HTTP {e.code}: {detail}", status=e.code) from None
            raise ServerUnavailable(f"Server HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, OSError) as e:
            raise ServerUnavailable(f"cannot reach LLM server at {self.base}: {e}") from None
