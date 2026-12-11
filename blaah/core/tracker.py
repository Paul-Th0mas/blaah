"""Background running-notes summariser that yields cleanly to live briefs."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

from ..config import TrackerCfg
from ..llm.base import LLMProvider
from .meeting import attendee_note
from .transcript import TranscriptStore

NOTES_SYSTEM = """You are a silent note-taker following a live meeting through an automatic transcript.
You maintain one compact set of running notes. Each time you are given the current notes plus
new transcript, rewrite the notes so they stay current: merge, update or drop stale items,
keep what still matters. The transcript is machine-generated and may contain mis-heard words;
infer the likely meaning and never comment on transcription quality.

Rules:
- Output ONLY the notes in exactly this markdown structure, no preamble or commentary.
- Be concrete: names, numbers, dates, systems. No filler.
- Keep the whole thing under 250 words.
- Lines start with the speaker label ("Dev: …", or "Speaker 4: …" when unnamed). Use the
  speaker label as written so notes match the transcript — NEVER guess a person's name for an
  unnamed "Speaker N" from someone mentioned in the third person ("used by John Hope", "Jay
  looked at …"), and never write redundant tags like "Speaker 1 (Speaker 1)" or invent speaker
  numbers.
- Talking about a problem or a piece of work is not owning it. Write "X raised …", never "X is
  working on …" unless they said so.
- An action item needs an owner who took it on: they said they will do it ("I'll …", "let me …"),
  or were asked by name and agreed. Anything else that needs doing goes under action items as
  "unassigned". Never guess that something is for {names}.
- Prefix ⚠ only to an action item {names} took on or was asked by name to do — never an unassigned one.

## Now discussing
<one line: the current topic and where the discussion is heading>
## Key points
- <3-7 bullets, most recent last>
## Decisions
- <or "none yet">
## Open questions & asks
- <who asked what; unanswered first>
## Action items
- <owner — task — when>
"""

NOTES_PROMPT = """CURRENT NOTES:
{notes}

NEW TRANSCRIPT ({span}):
{transcript}

Rewrite the notes."""

EMPTY_NOTES = "(no notes yet — the meeting has just started)"
MAX_TRANSCRIPT_WORDS = 1200


class Tracker(threading.Thread):
    """Background summariser: every interval, folds new transcript into running notes."""

    def __init__(
        self,
        cfg: TrackerCfg,
        llm: LLMProvider,
        store: TranscriptStore,
        user_names: list[str],
        max_tokens: int,
        session_dir: Path | None = None,
        on_update: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        defer: Callable[[], str] | None = None,
        llm_lock: threading.Lock | None = None,
    ):
        super().__init__(name="tracker", daemon=True)
        self.cfg = cfg
        self.llm = llm
        self.store = store
        self.max_tokens = max_tokens
        self.set_user_names(user_names)
        self.attendees: list[str] = []
        self.session_dir = session_dir
        self.on_update = on_update or (lambda _n: None)
        self.on_status = on_status or (lambda _s: None)
        self.defer = defer or (lambda: "")
        self.notes = EMPTY_NOTES
        self.updated_at: float | None = None
        self.last_latency = 0.0
        self._cursor = 0
        self._backlog = False
        self._kick = threading.Event()
        self._stopped = threading.Event()
        self._busy = threading.Lock()
        self._llm_lock = llm_lock or threading.Lock()
        self.yield_to_brief = threading.Event()

    def set_user_names(self, user_names: list[str]) -> None:
        self.system = NOTES_SYSTEM.format(names=" / ".join(user_names) or "the user")
        self.user = user_names[0] if user_names else ""

    def stop(self) -> None:
        self._stopped.set()
        self._kick.set()

    def refresh_now(self) -> None:
        self._kick.set()

    def run(self) -> None:
        while not self._stopped.is_set():
            forced = self._kick.wait(1.0 if self._backlog else self.cfg.interval_seconds)
            self._kick.clear()
            if self._stopped.is_set():
                break
            self.update(force=forced)

    def update(self, force: bool = False) -> bool:
        if self.yield_to_brief.is_set():
            return False
        wait = "" if force else self.defer()
        if wait:
            self.on_status(f"notes waiting — {wait}")
            return False
        if not self._busy.acquire(blocking=force):
            return False
        try:
            new, _ = self.store.since_index(self._cursor)
            batch: list = []
            words = 0
            for seg in new:
                n = len(seg.text.split())
                if batch and words + n > MAX_TRANSCRIPT_WORDS:
                    break
                batch.append(seg)
                words += n
            if not batch or (words < self.cfg.min_new_words and not force):
                self._backlog = False
                return False
            new, cursor, more = batch, self._cursor + len(batch), len(batch) < len(new)
            transcript = self.store.render(new)
            if words > MAX_TRANSCRIPT_WORDS:
                transcript = "… " + " ".join(transcript.split()[-MAX_TRANSCRIPT_WORDS:])
            span = f"{new[0].clock}–{new[-1].clock}, {words} words"
            prompt = attendee_note(self.attendees, self.user) + NOTES_PROMPT.format(
                notes=self.notes, span=span, transcript=transcript
            )

            if not self._llm_lock.acquire(blocking=force):
                return False
            try:
                if self.yield_to_brief.is_set():
                    return False
                self.on_status("updating notes…")
                t0 = time.perf_counter()
                parts: list[str] = []
                gen = self.llm.stream(self.system, prompt, max_tokens=self.max_tokens)
                try:
                    for delta in gen:
                        if self.yield_to_brief.is_set():
                            self.on_status("notes paused for brief")
                            return False
                        parts.append(delta)
                except Exception as e:
                    self.on_status(f"notes failed: {e}")
                    return False
                finally:
                    gen.close()
            finally:
                self._llm_lock.release()

            self.last_latency = time.perf_counter() - t0
            text = "".join(parts).strip()
            if not text:
                return False
            self.notes = text
            self.updated_at = time.time()
            self._cursor = cursor
            self._backlog = more
            self._save()
            self.on_update(self.notes)
            tps = float(self.llm.last_stats.get("tokens_per_second", 0.0))
            self.on_status(
                f"notes updated in {self.last_latency:.1f}s ({tps:.0f} tok/s)"
                + (", more to fold in" if more else "")
            )
            return more
        finally:
            self._busy.release()

    def _save(self) -> None:
        if self.session_dir:
            (self.session_dir / "notes.md").write_text(self.notes + "\n", encoding="utf-8")
