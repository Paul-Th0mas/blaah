from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from blaah.config import LlmCfg, Settings, TrackerCfg
from blaah.core.ask import ask, relevant_excerpt
from blaah.core.brief import brief_stream, question_excerpt
from blaah.core.meeting import MeetingRecord
from blaah.core.session import Session
from blaah.core.summary import Line, check_commitment, parse_commitments, render_actions, write_summary
from blaah.core.tracker import Tracker
from blaah.core.transcript import Segment, TranscriptStore
from blaah.core.triggers import NameDetector
from blaah.llm.base import LLMResult
from blaah.platform.filelock import SessionLock
from blaah.stt.base import FinalPiece, SpeechCapabilities, Update


class FakeLLM:
    name = "fake"

    def __init__(self, reply: str = "OK"):
        self.cfg = LlmCfg(provider="fake", model="fake-4b")
        self.last_stats = {"tokens_per_second": 42.0, "time_to_first_token_seconds": 0.1}
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def ensure_loaded(self, on_status=lambda _m: None):
        on_status("ready")

    def complete(self, system, prompt, *, max_tokens=512, temperature=None):
        self.calls.append((system, prompt))
        if callable(self.reply):
            return LLMResult(text=self.reply(system, prompt))
        return LLMResult(text=self.reply)

    def stream(self, system, prompt, *, max_tokens=512, temperature=None):
        self.calls.append((system, prompt))
        text = self.reply(system, prompt) if callable(self.reply) else self.reply
        for tok in text.split(" "):
            yield tok + " "

    def list_models(self):
        return []

    def download(self, key, on_line=print):
        pass


def test_name_detector_exact_fuzzy_intro_and_cooldown():
    det = NameDetector(["Paul"], cooldown_seconds=30.0)
    assert det.check("Hi all, Paul here.", now=100.0) is None
    assert det.check("I'm Paul from platform.", now=101.0) is None
    assert det.check("Paulo, can you handle the cutover?", now=102.0) == "Paulo"
    assert det.check("Paul, second mention in cooldown", now=110.0) is None
    assert det.check("Paul, after cooldown", now=135.0) == "Paul"
    assert det.count("Paul and Paulo asked") == 2


def test_meeting_record_prune_and_rename_with_lock(tmp_path: Path):
    old_empty = MeetingRecord.create(tmp_path)
    TranscriptStore(old_empty.dir).close()
    old_empty.started = time.time() - 24 * 3600
    old_empty.save()

    locked_empty = MeetingRecord.create(tmp_path)
    TranscriptStore(locked_empty.dir).close()
    locked_empty.started = time.time() - 24 * 3600
    locked_empty.save()
    lock = SessionLock(locked_empty.dir)

    removed = MeetingRecord.prune_empty(tmp_path)
    assert old_empty.dir in removed
    assert locked_empty.dir.exists()
    lock.close()

    # Non-empty folder finishes and renames cleanly
    rec = MeetingRecord.create(tmp_path)
    store = TranscriptStore(rec.dir)
    store.add(Segment(start=1000.0, end=1002.0, text="Hello world."))
    store.close()
    finished = rec.finish("Weekly Sync")
    assert finished.dir.name.endswith("_weekly-sync")
    assert finished.words == 2


def test_tracker_yields_to_brief_and_updates(tmp_path: Path):
    store = TranscriptStore(tmp_path)
    store.add(Segment(start=1000.0, end=1003.0, text=" ".join(["word"] * 45)))
    llm = FakeLLM("## Now discussing\nCutover plan")
    tracker = Tracker(TrackerCfg(min_new_words=10), llm, store, ["Paul"], max_tokens=200, session_dir=tmp_path)

    tracker.yield_to_brief.set()
    assert tracker.update(force=True) is False
    tracker.yield_to_brief.clear()

    assert tracker.update(force=True) is False  # single batch consumed all
    assert "Cutover plan" in tracker.notes
    assert (tmp_path / "notes.md").exists()
    store.close()


def test_summary_commitment_verification_and_ask(tmp_path: Path):
    lines = [
        Line("10:00:01", "Dev", "We need to migrate the database."),
        Line("10:00:10", "Paul", "I'll send the migration plan by Friday."),
        Line("10:00:20", "Shaun", "The cache looks slow."),
    ]
    parsed = parse_commitments(
        "10:00:10 | Paul | send migration plan | Friday | I'll send the migration plan by Friday\n"
        "10:00:20 | Shaun | fix the cache | - | The cache looks slow\n"
        "10:00:30 | Dev | fake quote | - | this quote was never said\n"
    )
    checked = [c for c in (check_commitment(c, lines) for c in parsed) if c is not None]
    assert len(checked) == 2
    assert checked[0].owner == "Paul"
    assert checked[1].owner == ""  # Shaun raised a problem, did not commit!
    md = render_actions(checked, ["Paul"])
    assert "⚠ Paul — send migration plan — Friday" in md
    assert "Raised, no owner" in md

    rec = MeetingRecord.create(tmp_path, title="DB Sync")
    store = TranscriptStore(rec.dir)
    store.add(Segment(start=1000.0, end=1005.0, text="The cutover is on Friday.", speaker="Dev"))
    store.close()

    def reply(sys_p, _user_p):
        if "### Commitments" in sys_p:
            return "### Notes\n- Cutover discussed\n### Commitments\nnone"
        if "wrap-up" in sys_p:
            return "# DB Sync\n**TL;DR:** Cutover on Friday.\n## Decisions\n- Friday cutover\n## Open questions\n- none\n## Topics covered\n- Cutover"
        return "Cutover is on Friday [10:00:00]."

    llm = FakeLLM(reply)
    title = write_summary(llm, rec, [Line("10:00:00", "Dev", "The cutover is on Friday.")], ["Paul"])
    assert title == "DB Sync"
    assert rec.path("summary.md").exists()
    assert "Friday" in ask(llm, rec, "when is cutover?")

    # relevant_excerpt
    segs = [Segment(start=float(i), end=float(i + 1), text=f"Line {i} about {'pricing' if i == 5 else 'stuff'}") for i in range(10)]
    excerpt = relevant_excerpt(segs, "pricing?", max_words=50)
    assert "Line 5 about pricing" in excerpt


def test_brief_stream_question_mode(tmp_path: Path):
    llm = FakeLLM("**They asked:** Status?\n**You could say:**\n- On track.")
    lines = ["[10:00:01] Dev: Paul, what is the status?"]
    q = question_excerpt(lines, NameDetector(["Paul"], 30).count)
    assert "Paul, what is the status?" in q
    out = "".join(
        brief_stream(
            llm,
            user_names=["Paul"],
            notes="notes",
            recent="\n".join(lines),
            window_seconds=180,
            reason='heard "Paul"',
            max_tokens=200,
            session_dir=tmp_path,
            question=q,
        )
    )
    assert "They asked:" in out
    assert (tmp_path / "briefs.md").exists()


def test_session_end_to_end_and_brief(tmp_path: Path):
    cfg_file = tmp_path / "cfg.toml"
    cfg_file.write_text(
        f'[user]\nnames = ["Paul"]\n[audio]\nsystem_audio = ""\n[speakers]\nenabled = false\n'
        f'[storage]\nmeetings_dir = "{tmp_path.as_posix()}/meetings"\n',
        encoding="utf-8",
    )
    settings = Settings.load(path=cfg_file)

    class FakeAudio:
        sample_rate = 16000
        chunk_frames = 16000
        device_name = "fake-mic"
        level = 0.1
        paused = False
        dropped = 0
        chunks: queue.Queue = queue.Queue()

        def start(self):
            self.chunks.put(np.ones(16000, dtype=np.float32) * 0.1)

        def stop(self):
            pass

    class FakeStream:
        def __init__(self):
            self.done = False

        def add(self, audio, want_draft):
            if not self.done:
                self.done = True
                return Update(final=[FinalPiece("Paul, what is the ETA?", 0.1, 0.8)], draft="")
            return Update(final=[], draft="")

        def flush(self):
            return Update(final=[], draft="")

        def close(self):
            pass

    class FakeSpeech:
        name = "fake-stt"
        finalize_lag_seconds = 0.5
        capabilities = SpeechCapabilities(True, True, True)

        def load(self, on_status):
            on_status("listening")

        def open_stream(self):
            return FakeStream()

    triggered = threading.Event()
    reasons: list[str] = []
    llm = FakeLLM("# Sync\n**TL;DR:** Quick test.")
    sess = Session(settings, audio=FakeAudio(), speech_model=FakeSpeech(), llm=llm)
    sess.on_trigger = lambda r: (reasons.append(r), triggered.set())
    sess.start()
    assert triggered.wait(timeout=5.0)
    assert any("Paul" in r for r in reasons)

    brief_out = "".join(sess.brief(reasons[0]))
    assert brief_out.strip()
    sess.wrap_up()
    with pytest.raises(Exception):
        list(sess.brief("late"))
    rec = sess.complete("Test Sync")
    assert rec is not None
    assert rec.dir.exists()


def test_wrap_up_before_transcriber_started_does_not_crash(tmp_path: Path):
    cfg_file = tmp_path / "cfg.toml"
    cfg_file.write_text(
        f'[user]\nnames = ["Paul"]\n[audio]\nsystem_audio = ""\n[speakers]\nenabled = false\n'
        f'[storage]\nmeetings_dir = "{tmp_path.as_posix()}/meetings"\n',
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

    class FakeSpeech:
        name = "fake-stt"
        finalize_lag_seconds = 0.5
        capabilities = SpeechCapabilities(True, True, True)

        def load(self, _cb):
            pass

        def open_stream(self):
            raise AssertionError("not started")

    sess = Session(settings, audio=FakeAudio(), speech_model=FakeSpeech(), llm=FakeLLM())
    assert sess.wrap_up() == ""
    assert sess.complete("Empty") is None


def test_relevant_excerpt_fallback_on_no_keyword_match():
    segs = [Segment(start=float(i), end=float(i + 1), text=f"Discussion item {i}") for i in range(5)]
    excerpt = relevant_excerpt(segs, "zzznonexistent", max_words=20)
    assert "Discussion item 4" in excerpt


def test_prompts_forbid_guessing_unnamed_speakers_from_third_person_mentions():
    from blaah.core.summary import PART_SYSTEM
    from blaah.core.tracker import NOTES_SYSTEM

    assert "prefer names said in the words themselves" not in NOTES_SYSTEM
    assert "third person" in " ".join(NOTES_SYSTEM.split())
    assert "third person" in " ".join(PART_SYSTEM.split())
