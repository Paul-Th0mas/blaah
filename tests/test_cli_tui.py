from __future__ import annotations

import queue
from pathlib import Path

import pytest

from blaah import cli
from blaah.config import LlmCfg, Settings
from blaah.core.meeting import MeetingRecord
from blaah.core.session import Session
from blaah.core.transcript import Segment, TranscriptStore
from blaah.llm.base import LLMResult
from blaah.stt.base import SpeechCapabilities, Update
from blaah.ui.app import MeetingApp


def test_cli_help_doctor_and_list(capsys, tmp_path: Path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0

    cfg = tmp_path / "cfg.toml"
    cfg.write_text(f'[storage]\nmeetings_dir = "{tmp_path.as_posix()}/meetings"\n', encoding="utf-8")
    assert cli.main(["--config", str(cfg), "doctor"]) == 0
    out = capsys.readouterr().out
    assert "Blaah doctor" in out
    assert "parakeet_onnx" in out

    assert cli.main(["--config", str(cfg), "list"]) == 0
    assert "No meetings yet" in capsys.readouterr().out


def test_cli_show_name_relabel(capsys, tmp_path: Path):
    meetings = tmp_path / "meetings"
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(
        f'[user]\nnames = ["Paul"]\n[storage]\nmeetings_dir = "{meetings.as_posix()}"\n',
        encoding="utf-8",
    )
    rec = MeetingRecord.create(meetings, title="Planning")
    store = TranscriptStore(rec.dir)
    store.add(Segment(start=1000.0, end=1003.0, text="Hi all, Dev here.", speaker="S1"))
    store.add(Segment(start=1004.0, end=1007.0, text="Thanks Dev.", speaker="S2"))
    store.close()
    rec.path("summary.md").write_text("# Planning\nAll good.\n", encoding="utf-8")
    rec.path("speakers.json").write_text('{"S1": {"name": "Dev"}, "S2": {"name": ""}}\n', encoding="utf-8")

    assert cli.main(["--config", str(cfg), "show"]) == 0
    assert "All good." in capsys.readouterr().out

    assert cli.main(["--config", str(cfg), "name", "S2", "Shaun"]) == 0
    assert "Shaun" in rec.path("transcript.md").read_text(encoding="utf-8")

    assert cli.main(["--config", str(cfg), "relabel", "--people", "Dev, Shaun"]) == 0
    assert "attendees" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_textual_meeting_app_smoke(tmp_path: Path):
    cfg_file = tmp_path / "cfg.toml"
    cfg_file.write_text(
        f'[user]\nnames = ["Paul"]\n[audio]\nsystem_audio = ""\n[speakers]\nenabled = false\n'
        f'[calendar]\nenabled = false\n[storage]\nmeetings_dir = "{tmp_path.as_posix()}/meetings"\n',
        encoding="utf-8",
    )
    settings = Settings.load(path=cfg_file)

    class FakeAudio:
        sample_rate = 16000
        chunk_frames = 16000
        device_name = "fake-mic"
        level = 0.0
        paused = False
        dropped = 0
        chunks: queue.Queue = queue.Queue()

        def start(self):
            pass

        def stop(self):
            pass

    class FakeStream:
        def add(self, _a, _d):
            return Update(final=[], draft="")

        def flush(self):
            return Update(final=[], draft="")

        def close(self):
            pass

    class FakeSpeech:
        name = "fake-stt"
        finalize_lag_seconds = 0.5
        capabilities = SpeechCapabilities(True, True, True)

        def load(self, _cb):
            pass

        def open_stream(self):
            return FakeStream()

    class FakeLLM:
        name = "fake"
        cfg = LlmCfg(provider="fake", model="fake-4b")
        last_stats = {}

        def ensure_loaded(self, _cb=lambda _m: None):
            pass

        def complete(self, *_a, **_kw):
            return LLMResult("OK")

        def stream(self, *_a, **_kw):
            yield "**Right now:** Testing UI"

        def list_models(self):
            return []

        def download(self, *_a, **_kw):
            pass

    sess = Session(settings, audio=FakeAudio(), speech_model=FakeSpeech(), llm=FakeLLM())
    app = MeetingApp(sess, ask_attendees=False, auto_start=False)
    async with app.run_test() as pilot:
        await pilot.press("p")
        assert sess.audio.paused is True
        await pilot.press("p")
        assert sess.audio.paused is False
        sess.discard()
