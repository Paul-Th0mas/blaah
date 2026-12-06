"""UI-agnostic meeting session orchestrator."""

from __future__ import annotations

import json
import shutil
import threading
import time
from typing import Callable, Iterator

from ..audio.capture import FileCapture, MicCapture, MixedCapture, make_capture
from ..config import Settings
from ..llm.base import LLMError, LLMProvider, make_llm
from ..platform.notify import notify
from ..plugins import load as load_plugin
from ..stt.base import SpeechModel
from ..voices.base import VoiceModel
from ..voices.tracker import SpeakerTracker, load_voiceprints, save_voiceprint
from .brief import brief_stream, question_excerpt
from .meeting import MeetingRecord
from .summary import Line, write_summary
from .tracker import Tracker
from .transcriber import Transcriber
from .transcript import Segment, TranscriptStore
from .triggers import NameDetector

BEHIND_DEFER_SECONDS = 5.0
QUESTION_LOOKBACK = 60.0
QUESTION_SETTLE = 1.2
OWN_WORDS_MAX = 200
BRIEF_WAIT_SECONDS = 60.0


class Session:
    """Wires audio -> STT -> transcript -> name detector / tracker -> briefs for one meeting."""

    def __init__(
        self,
        settings: Settings,
        audio: MicCapture | FileCapture | None = None,
        title: str = "",
        attendees: list[str] | None = None,
        *,
        speech_model: SpeechModel | None = None,
        voice_model: VoiceModel | None = None,
        llm: LLMProvider | None = None,
    ):
        self.settings = settings
        MeetingRecord.prune_empty(settings.meetings_dir)
        self.speech_model = speech_model or load_plugin(
            "blaah.stt", settings.stt.provider, settings.stt, settings.models_dir
        )
        self.llm = llm or make_llm(settings.llm)
        self.record = MeetingRecord.create(
            settings.meetings_dir,
            title=title,
            stt_provider=settings.stt.provider,
            stt_model=getattr(self.speech_model, "name", settings.stt.provider),
            llm_provider=settings.llm.provider,
            llm_model=settings.llm.model,
        )
        self.session_dir = self.record.dir
        self._claim = self.record.claim()

        self.store = TranscriptStore(self.session_dir)
        self.audio = audio or make_capture(settings.audio)
        self.llm_ready = False
        self._closed = False
        self.detector = NameDetector(settings.user.names, settings.triggers.name_cooldown_seconds)
        self._live_hits = 0
        self._briefs = 0
        self._briefs_done = threading.Condition()
        self._llm_lock = threading.Lock()

        self.on_segment: Callable[[Segment], None] = lambda _s: None
        self.on_live: Callable[[str], None] = lambda _t: None
        self.on_notes: Callable[[str], None] = lambda _n: None
        self.on_status: Callable[[str, str], None] = lambda _c, _m: None
        self.on_trigger: Callable[[str], None] = lambda _r: None
        self.on_speakers: Callable[[dict[str, str]], None] = lambda _names: None

        self.voice_model: VoiceModel | None = voice_model
        self.speakers: SpeakerTracker | None = None
        if settings.speakers.enabled:
            if self.voice_model is None:
                self.voice_model = load_plugin(
                    "blaah.voices", settings.speakers.provider, settings.speakers, settings.models_dir
                )
            self.speakers = SpeakerTracker(
                settings.speakers,
                settings.user.names,
                voice_model=self.voice_model,
                on_change=self._speakers_changed,
            )
            self.store.namer = self.speakers.display
        self._speakers_lock = threading.Lock()

        self.transcriber = Transcriber(
            self.speech_model,
            self.audio,
            self.store,
            on_status=lambda m: self.on_status("stt", m),
            on_live=self._live,
            speakers=self.speakers,
        )
        self.tracker = Tracker(
            settings.tracker,
            self.llm,
            self.store,
            user_names=settings.user.names,
            max_tokens=settings.llm.max_notes_tokens,
            session_dir=self.session_dir,
            on_update=lambda n: self.on_notes(n),
            on_status=lambda m: self.on_status("notes", m),
            defer=self._notes_wait,
            llm_lock=self._llm_lock,
        )
        self.store.on_segment(self._segment)
        if attendees:
            self.set_attendees(attendees)

    def start(self) -> None:
        try:
            self.audio.start()
        except RuntimeError as e:
            if not isinstance(self.audio, MixedCapture):
                raise
            self.on_status("stt", f"system audio off: {e}")
            self.audio = MicCapture(self.settings.audio)
            self.transcriber.audio = self.audio
            self.audio.start()
        if hasattr(self.audio, "on_switch"):
            self.audio.on_switch = lambda message: self.on_status("audio", message)
            if getattr(self.audio, "choice_note", ""):
                self.on_status("audio", self.audio.choice_note)
        self._load_voice_model()
        if self._closed:
            return
        self.transcriber.start()
        if self._closed:
            return
        self._bring_up_llm()

    def _bring_up_llm(self) -> str | None:
        try:
            self.llm.ensure_loaded(lambda m: self.on_status("llm", m))
        except Exception as e:
            self.on_status("llm", f"error: {e}")
            return str(e)
        if self._closed:
            return "the meeting has ended"
        self.record.llm_model = self.llm.cfg.model
        self.record.save()
        self.llm_ready = True
        if not self.tracker.is_alive() and not self.tracker.ident:
            self.tracker.start()
        return None

    def switch_model(self, key: str) -> bool:
        old = self.llm.cfg.model
        self.llm_ready = False
        self.llm.cfg.model = key
        error = self._bring_up_llm()
        if error is None or self._closed:
            return error is None
        self.llm.cfg.model = old
        if self._bring_up_llm() is None:
            self.on_status("llm", f"ready — {key} didn't load ({error}), still using {old}")
        return False

    def _notes_wait(self) -> str:
        if not self.llm_ready:
            return "model loading"
        if self.transcriber.behind_seconds > BEHIND_DEFER_SECONDS:
            return "transcription catching up"
        return ""

    def set_user_names(self, names: list[str]) -> None:
        names = [n.strip() for n in names if n.strip()]
        self.settings.user.names = names
        self.detector = NameDetector(names, self.settings.triggers.name_cooldown_seconds)
        self._live_hits = 0
        self.tracker.set_user_names(names)
        if self.speakers is not None:
            self.speakers.set_user_names(names)
        if self.record.attendees or names:
            self.set_attendees(list(self.record.attendees))

    def stop(self) -> None:
        self._closed = True
        self.tracker.stop()
        self.transcriber.stop()
        self.audio.stop()
        self.store.close()

    def discard(self) -> None:
        self.tracker.yield_to_brief.set()
        self.stop()
        for thread in (self.transcriber, self.tracker):
            if thread.is_alive():
                thread.join(timeout=30)
        self._claim.close()
        shutil.rmtree(self.record.dir, ignore_errors=True)

    def wrap_up(self) -> str:
        self._closed = True
        self.audio.stop()
        self.on_status("stt", "finishing the last words…")
        self.transcriber.finish()
        self._save_speakers()
        self.store.rewrite_markdown()
        self._remember_voices()
        self.tracker.stop()
        if self.tracker.is_alive():
            self.tracker.join(timeout=120)
        with self._briefs_done:
            self._briefs_done.wait_for(lambda: not self._briefs, timeout=BRIEF_WAIT_SECONDS)
        if not (self.llm_ready and len(self.store)):
            self.store.close()
            return ""
        if self._briefs:
            self.on_status("llm", "a brief is still running — final notes skipped")
        else:
            self.on_status("llm", "final notes…")
            for _ in range(20):
                if not self.tracker.update(force=True):
                    break
        self.on_status("llm", "writing summary…")
        try:
            lines = [Line(s.clock, self.store.who(s), s.text) for s in self.store.segments()]
            with self._llm_lock:
                title = write_summary(
                    self.llm,
                    self.record,
                    lines,
                    self.settings.user.names,
                    on_progress=lambda m: self.on_status("llm", m),
                )
        except Exception as e:
            self.on_status("llm", f"summary failed: {e}")
            self.store.close()
            return ""
        self.store.close()
        self.on_status("llm", "summary written")
        return title

    def complete(self, title: str | None = None) -> MeetingRecord | None:
        self.store.close()
        self._claim.close()
        if len(self.store) == 0:
            shutil.rmtree(self.record.dir, ignore_errors=True)
            return None
        return self.record.finish(title)

    def brief(self, reason: str) -> Iterator[str]:
        if not self.llm_ready:
            raise LLMError("the model is not ready yet")
        with self._briefs_done:
            if self._closed:
                raise LLMError("the meeting has ended")
            self._briefs += 1
            self.tracker.yield_to_brief.set()
        try:
            question = own_words = ""
            if reason.startswith("heard"):
                self._await_question(self.settings.triggers.question_wait_seconds)
                if self._closed:
                    raise LLMError("the meeting has ended")
                question = question_excerpt(self.store.recent(QUESTION_LOOKBACK).splitlines(), self.detector.count)
                own_words = self._own_words()
            with self._llm_lock:
                yield from brief_stream(
                    self.llm,
                    user_names=self.settings.user.names,
                    attendees=self.attendees,
                    notes=self.tracker.notes,
                    recent=self.store.recent(self.settings.tracker.recent_window_seconds),
                    window_seconds=self.settings.tracker.recent_window_seconds,
                    reason=reason,
                    max_tokens=self.settings.llm.max_brief_tokens,
                    session_dir=self.session_dir,
                    question=question,
                    own_words=own_words,
                )
        finally:
            with self._briefs_done:
                self._briefs -= 1
                if not self._briefs:
                    self.tracker.yield_to_brief.clear()
                    self._briefs_done.notify_all()

    def _await_question(self, max_wait: float) -> None:
        deadline = time.monotonic() + max_wait
        last, since = self.store.live, time.monotonic()
        while time.monotonic() < deadline and not last.rstrip().endswith("?"):
            time.sleep(0.1)
            live = self.store.live
            if live != last:
                last, since = live, time.monotonic()
            elif time.monotonic() - since >= QUESTION_SETTLE:
                break

    def _own_words(self) -> str:
        names = {n.lower() for n in self.settings.user.names}
        mine = [self.store.line(s) for s in self.store.segments() if self.store.who(s).lower() in names]
        picked: list[str] = []
        for line in reversed(mine):
            if sum(len(l.split()) for l in picked) + len(line.split()) > OWN_WORDS_MAX:
                break
            picked.insert(0, line)
        return "\n".join(picked)

    def trigger(self, reason: str) -> None:
        if self._closed:
            return
        if self.settings.triggers.notify:
            notify("Blaah", f"{reason} — brief on its way")
        self.on_trigger(reason)

    @property
    def attendees(self) -> list[str]:
        return list(self.record.attendees)

    def set_attendees(self, names: list[str]) -> None:
        names = _with_user(names, self.settings.user.names)
        self.record.attendees = names
        self.record.save()
        self.tracker.attendees = names
        if self.speakers is not None:
            self.speakers.set_attendees(names)

    def set_speaker_name(self, voice_id: str, name: str) -> None:
        if self.speakers is None:
            return
        if name.strip() and name.strip().lower() not in {a.lower() for a in self.record.attendees}:
            self.set_attendees(self.record.attendees + [name.strip()])
        self.speakers.set_name(voice_id, name)

    def _load_voice_model(self) -> None:
        if self.speakers is None or self.voice_model is None:
            return
        cfg = self.settings.speakers
        try:
            self.on_status("voices", "loading voice model…")
            self.voice_model.load(lambda m: self.on_status("voices", m))
            model_id = getattr(self.voice_model, "model_id", "titanet")
            self.speakers.voiceprints = load_voiceprints(
                self.settings.meetings_dir,
                None if cfg.remember_voices else [self.speakers.user],
                model_id=model_id,
            )
            known = f", {len(self.speakers.voiceprints)} known" if self.speakers.voiceprints else ""
            self.on_status("voices", f"ready{known}")
        except Exception as e:
            self.on_status("voices", f"off: {e}")

    def _speakers_changed(self, names: dict[str, str]) -> None:
        self._save_speakers()
        self.store.rewrite_markdown()
        self.on_speakers(names)

    def _save_speakers(self) -> None:
        if self.speakers is None or not self.speakers.voices:
            return
        with self._speakers_lock:
            (self.session_dir / "speakers.json").write_text(
                json.dumps(self.speakers.snapshot(), indent=1) + "\n", encoding="utf-8"
            )

    def _remember_voices(self) -> None:
        if self.speakers is None or not self.settings.speakers.remember_voices:
            return
        model_id = getattr(self.voice_model, "model_id", "titanet") if self.voice_model else "titanet"
        for name, emb in self.speakers.named_prints().items():
            save_voiceprint(self.settings.meetings_dir, name, emb, model_id=model_id)

    def _segment(self, seg: Segment) -> None:
        self.on_segment(seg)
        if self.detector.last_fired < seg.start - 1.0:
            self._check(seg.text)

    def _live(self, text: str) -> None:
        self.on_live(text)
        hits = self.detector.count(text)
        if hits > self._live_hits:
            self._check(text)
        self._live_hits = hits

    def _check(self, text: str) -> None:
        hit = self.detector.check(text)
        if hit:
            self.trigger(f'heard "{hit}"')


def _with_user(names: list[str], user_names: list[str]) -> list[str]:
    out: list[str] = []
    for n in list(names) + user_names[:1]:
        n = n.strip()
        if n and n.lower() not in {o.lower() for o in out} and n.lower() not in {u.lower() for u in user_names[1:]}:
            out.append(n)
    return out
