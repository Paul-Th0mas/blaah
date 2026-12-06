"""Built-in LM Studio provider using native `/api/v1/chat` and cross-platform `lms` CLI."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

from ..config import LlmCfg
from .base import RECOMMENDED, LLMError, LLMResult, ModelInfo, ServerUnavailable, SetupError, make_opener

LMS_MISSING = (
    "LM Studio's `lms` CLI wasn't found — install LM Studio (https://lmstudio.ai), "
    "open it once, and enable CLI integration (macOS: ~/.lmstudio/bin/lms bootstrap; "
    "Windows: %USERPROFILE%\\.lmstudio\\bin\\lms.exe)"
)
PROGRESS_SECONDS = 2.0


def find_lms_executable() -> str | None:
    found = shutil.which("lms")
    if found:
        return found
    home = Path.home()
    candidates = (
        [home / ".lmstudio" / "bin" / "lms.exe", home / ".lmstudio" / "bin" / "lms.cmd"]
        if sys.platform == "win32"
        else [home / ".lmstudio" / "bin" / "lms"]
    )
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


class LMStudioProvider:
    """LM Studio native REST API (`/api/v1`)."""

    name = "lmstudio"

    def __init__(self, cfg: LlmCfg):
        self.cfg = cfg
        opts = cfg.provider_options("lmstudio")
        self.base = str(opts.get("base_url") or "http://localhost:1234").rstrip("/")
        self.context_length = int(opts.get("context_length", 4096))
        self.parallel = int(opts.get("parallel", 1))
        self.auto_load = bool(opts.get("auto_load", True))
        self.unload_others = bool(opts.get("unload_others", True))
        self.reasoning_off = True
        self.last_stats: dict = {}
        self._opener = make_opener()

    def ensure_server(self, on_status: Callable[[str], None] = lambda _s: None) -> None:
        if self.server_up():
            return
        on_status("starting LM Studio server…")
        self._lms("server", "start", timeout=60)
        for _ in range(30):
            if self.server_up():
                return
            time.sleep(1)
        raise ServerUnavailable(f"LM Studio server not reachable at {self.base}; start it with `lms server start`")

    def ensure_loaded(self, on_status: Callable[[str], None] = lambda _s: None) -> None:
        self.ensure_server(on_status)
        models = self.models()
        info = next((m for m in models if m.get("key") == self.cfg.model), None)
        if info is None:
            fallback = pick_fallback(models)
            if fallback is None:
                raise SetupError(f"no chat model in LM Studio — download one: blaah models get {RECOMMENDED[0][0]}")
            on_status(f"{self.cfg.model} isn't downloaded — using {fallback['key']} (change with `blaah models`)")
            self.cfg.model, info = fallback["key"], fallback

        if self.unload_others and self.auto_load:
            for other in models:
                if other.get("type") == "llm" and other.get("key") != self.cfg.model:
                    for inst in other.get("loaded_instances") or []:
                        on_status(f"unloading {other['key']}…")
                        self._lms("unload", inst.get("id", other["key"]), timeout=120)

        reasoning = (info.get("capabilities") or {}).get("reasoning") or {}
        self.reasoning_off = "off" in (reasoning.get("allowed_options") or [])

        instances = info.get("loaded_instances") or []
        if instances and self.auto_load and self._needs_reload(instances[0]):
            on_status("reloading model with the app's settings…")
            self._lms("unload", instances[0].get("id", self.cfg.model), timeout=120)
            instances = []

        if not instances:
            if not self.auto_load:
                raise SetupError(f"{self.cfg.model} is not loaded; run `lms load {self.cfg.model}`")
            on_status(f"loading {self.cfg.model} into LM Studio…")
            proc = self._lms(
                "load",
                self.cfg.model,
                "--context-length",
                str(self.context_length),
                "--parallel",
                str(self.parallel),
                "-y",
                timeout=900,
            )
            if proc.returncode != 0:
                raise LLMError(f"lms load failed: {(proc.stderr or proc.stdout).strip()[-300:]}")

        on_status("warming up…")
        self.complete("", "Reply with OK.", max_tokens=3)
        on_status("ready")

    def _needs_reload(self, instance: dict) -> bool:
        loaded = instance.get("config") or {}
        return int(loaded.get("context_length") or 0) < self.context_length or int(loaded.get("parallel") or 1) > self.parallel

    def _lms(self, *args: str, timeout: float) -> subprocess.CompletedProcess:
        exe = find_lms_executable()
        if not exe:
            raise SetupError(LMS_MISSING)
        kwargs: dict = {"capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace", "timeout": timeout}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            return subprocess.run([exe, *args], **kwargs)
        except FileNotFoundError:
            raise SetupError(LMS_MISSING) from None
        except subprocess.TimeoutExpired:
            raise ServerUnavailable(f"`lms {' '.join(args[:2])}` didn't finish within {timeout:.0f} s") from None

    def server_up(self) -> bool:
        try:
            with self._request("GET", "/api/v1/models", timeout=3) as r:
                r.read()
            return True
        except LLMError:
            return False

    def models(self) -> list[dict]:
        with self._request("GET", "/api/v1/models", timeout=10) as r:
            return json.loads(r.read().decode("utf-8")).get("models", [])

    def list_models(self) -> list[ModelInfo]:
        self.ensure_server()
        return [
            ModelInfo(
                key=m["key"],
                name=m.get("display_name") or m["key"],
                size_gb=round(m.get("size_bytes", 0) / 1e9, 1),
                loaded=bool(m.get("loaded_instances")),
                params=m.get("params_string") or "",
            )
            for m in self.models()
            if m.get("type") == "llm"
        ]

    def download(self, key: str, on_line: Callable[[str], None] = print) -> None:
        exe = find_lms_executable()
        if not exe:
            raise SetupError(LMS_MISSING)
        kwargs: dict = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen([exe, "get", key, "-y"], **kwargs)
        assert proc.stdout is not None
        last, shown, shown_at = "", "", 0.0
        for line in proc.stdout:
            line = line.strip().replace("\x1b", "")
            if not line or line == last:
                continue
            last = line
            if time.monotonic() - shown_at >= PROGRESS_SECONDS:
                on_line(line)
                shown, shown_at = line, time.monotonic()
        if last != shown:
            on_line(last)
        if proc.wait() != 0:
            raise LLMError(f"`lms get {key}` failed: {last}")

    def complete(
        self, system: str, prompt: str, *, max_tokens: int = 512, temperature: float | None = None
    ) -> LLMResult:
        body = self._body(system, prompt, max_tokens, temperature, stream=False)
        with self._request("POST", "/api/v1/chat", body, timeout=300) as r:
            try:
                return self._result(json.loads(r.read().decode("utf-8")))
            except (OSError, http.client.HTTPException, ValueError) as e:
                raise ServerUnavailable(f"LM Studio stopped mid-reply: {e or type(e).__name__}") from None

    def stream(
        self, system: str, prompt: str, *, max_tokens: int = 512, temperature: float | None = None
    ) -> Iterator[str]:
        body = self._body(system, prompt, max_tokens, temperature, stream=True)
        ended = False
        with self._request("POST", "/api/v1/chat", body, timeout=300) as r:
            try:
                for raw in r:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        event = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    kind = event.get("type")
                    if kind == "message.delta":
                        yield event.get("content", "")
                    elif kind == "chat.end":
                        self.last_stats = (event.get("result") or {}).get("stats") or {}
                        ended = True
                    elif kind == "error":
                        raise LLMError(str(event.get("error") or event))
            except (OSError, http.client.HTTPException) as e:
                raise ServerUnavailable(f"LM Studio stopped mid-reply: {e or type(e).__name__}") from None
        if not ended:
            raise ServerUnavailable("LM Studio closed the connection before the reply was complete")

    def _body(self, system: str, prompt: str, max_tokens: int, temperature: float | None, stream: bool) -> dict:
        body: dict = {
            "model": self.cfg.model,
            "input": prompt,
            "max_output_tokens": max_tokens,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "stream": stream,
        }
        if system:
            body["system_prompt"] = system
        if self.reasoning_off:
            body["reasoning"] = "off"
        return body

    def _result(self, data: dict) -> LLMResult:
        parts = []
        for item in data.get("output", []):
            if item.get("type") != "message":
                continue
            content = item.get("content", "")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            parts.append(content)
        stats = data.get("stats") or {}
        self.last_stats = stats
        return LLMResult(
            text="".join(parts),
            input_tokens=int(stats.get("input_tokens", 0)),
            output_tokens=int(stats.get("total_output_tokens", 0)),
            tokens_per_second=float(stats.get("tokens_per_second", 0.0)),
            ttft=float(stats.get("time_to_first_token_seconds", 0.0)),
        )

    def _request(self, method: str, path: str, body: dict | None = None, timeout: float = 10):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            self.base + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            return self._opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            try:
                detail = json.loads(detail)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                pass
            if e.code in (400, 401, 403, 404):
                raise SetupError(f"LM Studio HTTP {e.code}: {detail}", status=e.code) from None
            raise ServerUnavailable(f"LM Studio HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, OSError) as e:
            raise ServerUnavailable(f"cannot reach LM Studio at {self.base}: {e}") from None


def pick_fallback(models: list[dict]) -> dict | None:
    llms = [m for m in models if m.get("type") == "llm"]
    loaded = [m for m in llms if m.get("loaded_instances")]
    if loaded:
        return loaded[0]
    for key, _ in RECOMMENDED:
        match = next((m for m in llms if m.get("key") == key), None)
        if match:
            return match
    return min(llms, key=lambda m: m.get("size_bytes", float("inf")), default=None)
