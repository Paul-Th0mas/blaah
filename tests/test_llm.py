from __future__ import annotations

import io
import json
import urllib.error

import pytest

from blaah.config import LlmCfg
from blaah.llm.base import ServerUnavailable, SetupError, ThinkTagFilter
from blaah.llm.lmstudio import LMStudioProvider
from blaah.llm.ollama import OllamaProvider
from blaah.llm.openai_compat import OpenAICompatProvider


class FakeHTTPResponse:
    def __init__(self, lines: list[bytes]):
        self._lines = lines
        self._buf = io.BytesIO(b"".join(lines))

    def read(self):
        return self._buf.read()

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        pass


def test_think_tag_filter_across_chunk_boundaries():
    f = ThinkTagFilter()
    chunks = ["<th", "ink>hidden reasoning", "</th", "ink>\n  Hello ", "<think>skip2</think>world", "<think>unclosed"]
    out = "".join(f.feed(c) for c in chunks) + f.flush()
    assert out == "Hello world"


def test_lmstudio_stream_and_stats():
    cfg = LlmCfg(provider="lmstudio", model="qwen/qwen3.5-4b")
    p = LMStudioProvider(cfg)
    events = [
        b'data: {"type":"message.delta","content":"Hello "}\n',
        b'data: {"type":"message.delta","content":"Paul"}\n',
        b'data: {"type":"chat.end","result":{"stats":{"tokens_per_second":25.0,"time_to_first_token_seconds":0.4}}}\n',
    ]

    class FakeOpener:
        def open(self, req, timeout=10):
            body = json.loads(req.data.decode("utf-8"))
            assert body["reasoning"] == "off"
            return FakeHTTPResponse(events)

    p._opener = FakeOpener()
    out = "".join(p.stream("sys", "hi"))
    assert out == "Hello Paul"
    assert p.last_stats["tokens_per_second"] == pytest.approx(25.0)


def test_ollama_stream_strips_think_and_reports_stats():
    cfg = LlmCfg(provider="ollama", model="qwen3:4b")
    p = OllamaProvider(cfg)
    lines = [
        (json.dumps({"message": {"content": "<think>secret</think>Yes"}, "done": False}) + "\n").encode("utf-8"),
        (json.dumps({"message": {"content": " indeed."}, "done": True, "eval_count": 4, "eval_duration": 200_000_000}) + "\n").encode("utf-8"),
    ]

    class FakeOpener:
        def open(self, req, timeout=10):
            body = json.loads(req.data.decode("utf-8"))
            assert body["think"] is False
            return FakeHTTPResponse(lines)

    p._opener = FakeOpener()
    out = "".join(p.stream("sys", "hi"))
    assert out == "Yes indeed."
    assert p.last_stats["tokens_per_second"] == pytest.approx(20.0)


def test_openai_compat_sse_and_errors():
    cfg = LlmCfg(provider="openai", model="local-model", extra={"openai": {"base_url": "http://localhost:8000", "api_key": "k"}})
    p = OpenAICompatProvider(cfg)
    lines = [
        b'data: {"choices":[{"delta":{"content":"<think>a</think>Answer"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"!"},"finish_reason":"stop"}]}\n',
        b"data: [DONE]\n",
    ]

    class FakeOpener:
        def open(self, req, timeout=10):
            assert req.full_url.endswith("/v1/chat/completions")
            assert req.headers.get("Authorization") == "Bearer k"
            return FakeHTTPResponse(lines)

    p._opener = FakeOpener()
    assert "".join(p.stream("sys", "hi")) == "Answer!"

    class BadOpener:
        def open(self, req, timeout=10):
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"bad key"))

    p._opener = BadOpener()
    with pytest.raises(SetupError):
        p.list_models()

    class DownOpener:
        def open(self, req, timeout=10):
            raise OSError("connection refused")

    p._opener = DownOpener()
    with pytest.raises(ServerUnavailable):
        p.list_models()


def test_ollama_and_openai_complete_mid_reply_drop_raises_server_unavailable():
    class DropResp:
        def read(self):
            raise OSError("connection reset")

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

    class DropOpener:
        def open(self, _req, timeout=10):
            return DropResp()

    o = OllamaProvider(LlmCfg(provider="ollama", model="qwen3:4b"))
    o._opener = DropOpener()
    with pytest.raises(ServerUnavailable):
        o.complete("sys", "hi")

    oa = OpenAICompatProvider(LlmCfg(provider="openai", model="m"))
    oa._opener = DropOpener()
    with pytest.raises(ServerUnavailable):
        oa.complete("sys", "hi")
