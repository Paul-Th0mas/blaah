"""Shared LLM provider types, error classes, proxy-free HTTP helper, and <think> tag filter."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from typing import Callable, Iterator, Protocol, runtime_checkable

from ..config import LlmCfg

RECOMMENDED = [
    ("qwen/qwen3.5-4b", "3 GB — fast (~4 s briefs), strong Q&A accuracy"),
    ("qwen/qwen3.5-9b", "6.5 GB — better judgement, heavier on 16 GB machines"),
]


class LLMError(RuntimeError):
    pass


class ServerUnavailable(LLMError):
    pass


class SetupError(LLMError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class ModelInfo:
    key: str
    name: str
    size_gb: float
    loaded: bool
    params: str = ""


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_per_second: float = 0.0
    ttft: float = 0.0


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    cfg: LlmCfg
    last_stats: dict

    def ensure_loaded(self, on_status: Callable[[str], None] = ...) -> None: ...

    def complete(self, system: str, prompt: str, *, max_tokens: int = ..., temperature: float | None = None) -> LLMResult: ...

    def stream(self, system: str, prompt: str, *, max_tokens: int = ..., temperature: float | None = None) -> Iterator[str]: ...

    def list_models(self) -> list[ModelInfo]: ...

    def download(self, key: str, on_line: Callable[[str], None] = ...) -> None: ...


def make_opener() -> urllib.request.OpenerDirector:
    """Proxy-free HTTP opener so local LLM calls never route through system proxies."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def make_llm(cfg: LlmCfg) -> LLMProvider:
    from ..plugins import load

    return load("blaah.llm", cfg.provider, cfg)


class ThinkTagFilter:
    """Streaming filter that removes <think>...</think> blocks across chunk boundaries."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False
        self._emitted_any = False

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []
        while self._buf:
            if self._in_think:
                idx = self._buf.find(self._CLOSE)
                if idx != -1:
                    self._buf = self._buf[idx + len(self._CLOSE) :]
                    if not self._emitted_any:
                        self._buf = self._buf.lstrip()
                    self._in_think = False
                    continue
                keep = _partial_suffix(self._buf, self._CLOSE)
                self._buf = self._buf[-keep:] if keep else ""
                break
            else:
                idx = self._buf.find(self._OPEN)
                if idx != -1:
                    if idx > 0:
                        part = self._buf[:idx]
                        out.append(part)
                        self._emitted_any = True
                    self._buf = self._buf[idx + len(self._OPEN) :]
                    self._in_think = True
                    continue
                keep = _partial_suffix(self._buf, self._OPEN)
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    part = self._buf[:emit_len]
                    out.append(part)
                    self._emitted_any = True
                    self._buf = self._buf[emit_len:]
                break
        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            return ""
        rest = self._buf
        self._buf = ""
        return rest


def _partial_suffix(text: str, tag: str) -> int:
    max_check = min(len(text), len(tag) - 1)
    for k in range(max_check, 0, -1):
        if tag.startswith(text[-k:]):
            return k
    return 0
