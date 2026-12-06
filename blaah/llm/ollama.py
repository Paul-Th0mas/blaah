"""Built-in Ollama provider using native `/api/chat`, `/api/tags`, and `/api/pull`."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from typing import Callable, Iterator

from ..config import LlmCfg
from .base import LLMError, LLMResult, ModelInfo, ServerUnavailable, SetupError, ThinkTagFilter, make_opener


class OllamaProvider:
    """Native Ollama REST API provider (cross-platform, works on Windows & macOS)."""

    name = "ollama"

    def __init__(self, cfg: LlmCfg):
        self.cfg = cfg
        opts = cfg.provider_options("ollama")
        self.base = str(opts.get("base_url") or "http://localhost:11434").rstrip("/")
        self.context_length = int(opts.get("context_length", 4096))
        self.keep_alive = str(opts.get("keep_alive") or "10m")
        self.last_stats: dict = {}
        self._opener = make_opener()

    def ensure_loaded(self, on_status: Callable[[str], None] = lambda _s: None) -> None:
        on_status("checking Ollama…")
        models = self.list_models()
        if not models:
            raise SetupError("no Ollama models found — download one with `blaah models get qwen3:4b`")
        if self.cfg.model not in {m.key for m in models}:
            fallback = models[0].key
            on_status(f"{self.cfg.model} isn't pulled — using {fallback} (change with `blaah models`)")
            self.cfg.model = fallback
        on_status(f"warming up {self.cfg.model}…")
        self.complete("", "Reply with OK.", max_tokens=3)
        on_status("ready")

    def list_models(self) -> list[ModelInfo]:
        with self._request("GET", "/api/tags", timeout=10) as r:
            tags = json.loads(r.read().decode("utf-8")).get("models", [])
        loaded: set[str] = set()
        try:
            with self._request("GET", "/api/ps", timeout=5) as r:
                loaded = {m.get("name", "") for m in json.loads(r.read().decode("utf-8")).get("models", [])}
        except LLMError:
            pass
        return [
            ModelInfo(
                key=m["name"],
                name=m["name"],
                size_gb=round(m.get("size", 0) / 1e9, 1),
                loaded=m["name"] in loaded,
                params=str((m.get("details") or {}).get("parameter_size") or ""),
            )
            for m in tags
        ]

    def download(self, key: str, on_line: Callable[[str], None] = print) -> None:
        last_status = ""
        with self._request("POST", "/api/pull", {"name": key, "stream": True}, timeout=1800) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                ev = json.loads(line)
                if ev.get("error"):
                    raise LLMError(str(ev["error"]))
                status = str(ev.get("status") or "")
                total = ev.get("total") or 0
                done = ev.get("completed") or 0
                msg = f"{status} ({int(done * 100 / total)}%)" if total else status
                if msg and msg != last_status:
                    last_status = msg
                    on_line(msg)

    def complete(
        self, system: str, prompt: str, *, max_tokens: int = 512, temperature: float | None = None
    ) -> LLMResult:
        body = self._body(system, prompt, max_tokens, temperature, stream=False)
        t0 = time.perf_counter()
        with self._request("POST", "/api/chat", body, timeout=300) as r:
            try:
                data = json.loads(r.read().decode("utf-8"))
            except (OSError, http.client.HTTPException, ValueError) as e:
                raise ServerUnavailable(f"Ollama stopped mid-reply: {e or type(e).__name__}") from None
        elapsed = max(time.perf_counter() - t0, 1e-6)
        raw_text = str((data.get("message") or {}).get("content") or "")
        filt = ThinkTagFilter()
        text = filt.feed(raw_text) + filt.flush()
        in_tok = int(data.get("prompt_eval_count") or 0)
        out_tok = int(data.get("eval_count") or 0)
        eval_ns = int(data.get("eval_duration") or 0)
        tps = (out_tok / (eval_ns / 1e9)) if eval_ns > 0 and out_tok else (out_tok / elapsed if out_tok else 0.0)
        self.last_stats = {
            "input_tokens": in_tok,
            "total_output_tokens": out_tok,
            "tokens_per_second": tps,
            "time_to_first_token_seconds": float(data.get("prompt_eval_duration") or 0) / 1e9,
        }
        return LLMResult(text=text, input_tokens=in_tok, output_tokens=out_tok, tokens_per_second=tps, ttft=self.last_stats["time_to_first_token_seconds"])

    def stream(
        self, system: str, prompt: str, *, max_tokens: int = 512, temperature: float | None = None
    ) -> Iterator[str]:
        body = self._body(system, prompt, max_tokens, temperature, stream=True)
        filt = ThinkTagFilter()
        t0 = time.perf_counter()
        first_at: float | None = None
        ended = False
        with self._request("POST", "/api/chat", body, timeout=300) as r:
            try:
                for raw in r:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    ev = json.loads(line)
                    if ev.get("error"):
                        raise LLMError(str(ev["error"]))
                    delta = str((ev.get("message") or {}).get("content") or "")
                    if delta:
                        cleaned = filt.feed(delta)
                        if cleaned:
                            if first_at is None:
                                first_at = time.perf_counter()
                            yield cleaned
                    if ev.get("done"):
                        tail = filt.flush()
                        if tail:
                            yield tail
                        in_tok = int(ev.get("prompt_eval_count") or 0)
                        out_tok = int(ev.get("eval_count") or 0)
                        eval_ns = int(ev.get("eval_duration") or 0)
                        elapsed = max(time.perf_counter() - t0, 1e-6)
                        tps = (out_tok / (eval_ns / 1e9)) if eval_ns > 0 and out_tok else (out_tok / elapsed if out_tok else 0.0)
                        self.last_stats = {
                            "input_tokens": in_tok,
                            "total_output_tokens": out_tok,
                            "tokens_per_second": tps,
                            "time_to_first_token_seconds": (first_at - t0) if first_at else elapsed,
                        }
                        ended = True
            except (OSError, http.client.HTTPException) as e:
                raise ServerUnavailable(f"Ollama stopped mid-reply: {e or type(e).__name__}") from None
        if not ended:
            raise ServerUnavailable("Ollama closed the connection before the reply was complete")

    def _body(self, system: str, prompt: str, max_tokens: int, temperature: float | None, stream: bool) -> dict:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return {
            "model": self.cfg.model,
            "messages": messages,
            "stream": stream,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.cfg.temperature if temperature is None else temperature,
                "num_predict": max_tokens,
                "num_ctx": self.context_length,
            },
        }

    def _request(self, method: str, path: str, body: dict | None = None, timeout: float = 10):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            self.base + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            return self._opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            if e.code in (400, 401, 403, 404):
                raise SetupError(f"Ollama HTTP {e.code}: {detail}", status=e.code) from None
            raise ServerUnavailable(f"Ollama HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, OSError) as e:
            raise ServerUnavailable(f"cannot reach Ollama at {self.base}: {e}") from None
