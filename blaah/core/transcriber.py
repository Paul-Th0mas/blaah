"""Model-agnostic streaming transcription thread driving any `SpeechModel` plugin."""

from __future__ import annotations

import collections
import queue
import threading
import time
from typing import TYPE_CHECKING, Callable

import numpy as np

from ..stt.base import FinalPiece, SpeechModel, SpeechStream
from .transcript import Segment, TranscriptStore

if TYPE_CHECKING:
    from ..voices.tracker import SpeakerTracker

SENTENCE_END = (".", "?", "!")
STALL_SECONDS = 4.0
MAX_PENDING_WORDS = 60
RING_SECONDS = 120.0
MAX_VOICE_SECONDS = 15.0
MAX_BATCH_SECONDS = 30.0


class Transcriber(threading.Thread):
    """Pulls audio chunks from capture, drives a `SpeechModel`, and commits sentences."""

    def __init__(
        self,
        speech_model: SpeechModel,
        audio,
        store: TranscriptStore,
        on_status: Callable[[str], None] | None = None,
        on_live: Callable[[str], None] | None = None,
        speakers: SpeakerTracker | None = None,
    ):
        super().__init__(name="transcriber", daemon=True)
        self.speech_model = speech_model
        self.audio = audio
        self.store = store
        self.speakers = speakers
        self.on_status = on_status or (lambda _s: None)
        self.on_live = on_live or (lambda _t: None)
        self._stopped = threading.Event()
        self._flush = threading.Event()
        self.last_chunk_ms = 0.0
        self.speed = 0.0
        self.fed_seconds = 0.0
        self.ready = threading.Event()
        self.error: Exception | None = None
        self.stream_start: float | None = None
        self._ring: collections.deque[np.ndarray] = collections.deque()
        self._ring_start = 0
        self._sr = 16000

    def stop(self) -> None:
        self._stopped.set()

    @property
    def behind_seconds(self) -> float:
        queued = self.audio.chunks.qsize() * getattr(self.audio, "chunk_frames", self._sr) / self._sr
        return max(0.0, queued)

    def finish(self, timeout: float = 90.0) -> None:
        self._flush.set()
        if self.ident is not None:
            self.join(timeout=timeout)

    def run(self) -> None:
        try:
            self._run()
        except Exception as e:
            self.error = e
            self.on_status(f"error: {e}")

    def _remember(self, chunk: np.ndarray) -> None:
        self._ring.append(chunk)
        limit = int(RING_SECONDS * self._sr)
        while self._ring and sum(len(c) for c in self._ring) - len(self._ring[0]) > limit:
            self._ring_start += len(self._ring.popleft())

    def audio_between(self, t0: float, t1: float) -> np.ndarray:
        a, b = int(max(t0, 0) * self._sr), int(t1 * self._sr)
        out, pos = [], self._ring_start
        for chunk in self._ring:
            lo, hi = max(a, pos), min(b, pos + len(chunk))
            if lo < hi:
                out.append(chunk[lo - pos : hi - pos])
            pos += len(chunk)
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def _segment(self, t0: float, t1: float, text: str) -> Segment:
        assert self.stream_start is not None
        seg = Segment(start=self.stream_start + t0, end=self.stream_start + t1, text=text)
        try:
            hint = getattr(self.audio, "source_hint", lambda _a, _b: None)(t0, t1)
            levels = getattr(self.audio, "levels", lambda _a, _b: None)(t0, t1)
            seg.source = hint or ""
            seg.levels = [round(levels[0], 4), round(levels[1], 4)] if levels else None
            if self.speakers is not None:
                mid = (t0 + t1) / 2
                half = min(t1 - t0, MAX_VOICE_SECONDS) / 2
                audio = self.audio_between(max(t0 - 0.1, mid - half), min(t1 + 0.1, mid + half))
                seg.speaker = self.speakers.assign(audio, text, hint)
        except Exception as e:
            self.on_status(f"speaker id error: {e}")
        return seg

    def _run(self) -> None:
        self.speech_model.load(self.on_status)
        if getattr(self.audio, "sample_rate", self._sr) != self._sr:
            raise RuntimeError(f"STT pipeline requires {self._sr} Hz, got {self.audio.sample_rate} Hz")

        caps = self.speech_model.capabilities
        if not caps.punctuates:
            self.on_status("listening (no punctuation — pause splitting only)")
        elif not caps.has_drafts or self.speech_model.finalize_lag_seconds > 5.0:
            self.on_status("listening (delayed drafts)")
        else:
            self.on_status("listening")
        self.ready.set()

        stream: SpeechStream = self.speech_model.open_stream()
        try:
            fed_seconds = 0.0
            pending: list[FinalPiece] = []
            last_final_at = 0.0

            def emit_update(finals: list[FinalPiece], draft: str, force_flush: bool = False) -> None:
                nonlocal pending, last_final_at
                if finals:
                    pending.extend(finals)
                    last_final_at = fed_seconds
                sentences = _split_sentences(pending)
                if sentences:
                    last = sentences[-1]
                    stalled = force_flush or (fed_seconds - last_final_at > STALL_SECONDS)
                    too_long = len(_text(last).split()) >= MAX_PENDING_WORDS
                    if _text(last).endswith(SENTENCE_END) or stalled or too_long:
                        pending = []
                    else:
                        sentences = sentences[:-1]
                        pending = last
                    for group in sentences:
                        t_start = group[0].start
                        t_end = max(group[-1].start + group[-1].duration, t_start)
                        text = _text(group)
                        if any(ch.isalnum() for ch in text):
                            self.store.add(self._segment(t_start, t_end, text))

                live = (_text(pending) + (" " + draft if draft else "")).strip()
                self.store.set_live(live)
                self.on_live(live)

            def process(chunk: np.ndarray, want_draft: bool) -> None:
                nonlocal fed_seconds
                if self.stream_start is None:
                    self.stream_start = time.time() - len(chunk) / self._sr
                self._remember(chunk)
                t0 = time.perf_counter()
                upd = stream.add(chunk, want_draft)
                took = time.perf_counter() - t0
                self.last_chunk_ms = took * 1000
                dur = max(len(chunk) / self._sr, 1e-6)
                per_second = took / dur
                self.speed = per_second if self.speed == 0 else 0.8 * self.speed + 0.2 * per_second
                fed_seconds += dur
                self.fed_seconds = fed_seconds
                emit_update(upd.final, upd.draft)

            max_batch = int(MAX_BATCH_SECONDS * self._sr)
            while not self._stopped.is_set():
                try:
                    chunk = self.audio.chunks.get(timeout=0.25)
                except queue.Empty:
                    if self._flush.is_set():
                        break
                    continue
                batch = [chunk]
                size = len(chunk)
                while size < max_batch:
                    try:
                        more = self.audio.chunks.get_nowait()
                    except queue.Empty:
                        break
                    batch.append(more)
                    size += len(more)
                caught_up = len(batch) == 1 and self.audio.chunks.empty() and not self._flush.is_set()
                process(batch[0] if len(batch) == 1 else np.concatenate(batch), want_draft=caught_up)

            if self._flush.is_set() and not self._stopped.is_set() and self.stream_start is not None:
                upd = stream.flush()
                emit_update(upd.final, "", force_flush=True)
                self.store.set_live("")
                self.on_live("")
        finally:
            stream.close()


def _text(items: list[FinalPiece]) -> str:
    return "".join(d.text for d in items).strip()


def _split_sentences(items: list[FinalPiece]) -> list[list[FinalPiece]]:
    groups: list[list[FinalPiece]] = []
    current: list[FinalPiece] = []
    for d in items:
        current.append(d)
        if d.text.strip().endswith(SENTENCE_END):
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups
