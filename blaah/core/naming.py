"""Post-meeting speaker relabelling and hand naming."""

from __future__ import annotations

import json

from ..config import Settings
from ..voices.tracker import SpeakerTracker
from .ask import load_segments
from .meeting import MeetingRecord
from .transcript import Segment, TranscriptStore


def load_naming(record: MeetingRecord, settings: Settings) -> tuple[SpeakerTracker, list[Segment], dict]:
    segments = load_segments(record)
    f = record.path("speakers.json")
    saved = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    tracker = SpeakerTracker.from_meeting(settings.speakers, settings.user.names, segments, saved)
    if record.attendees and not tracker.attendees:
        tracker.set_attendees(record.attendees)
    return tracker, segments, saved


def save_naming(record: MeetingRecord, tracker: SpeakerTracker, segments: list[Segment], saved: dict) -> None:
    snap = tracker.snapshot()
    for vid, info in snap.items():
        if not vid.startswith("_") and isinstance(saved.get(vid), dict):
            info["seconds"] = saved[vid].get("seconds", info["seconds"])
            info["sentences"] = saved[vid].get("sentences", info["sentences"])
    record.path("speakers.json").write_text(json.dumps(snap, indent=1) + "\n", encoding="utf-8")
    store = TranscriptStore()
    store.namer = tracker.display
    record.path("transcript.md").write_text(store.render(segments) + "\n", encoding="utf-8")
    record.attendees = list(tracker.attendees)
    record.save()


def describe(tracker: SpeakerTracker, width: int = 90) -> str:
    lines = []
    for vid, name, count, latest in tracker.voice_summary():
        tag = " (set by hand)" if vid in tracker.manual else ""
        example = latest if len(latest) <= width else latest[: width - 1] + "…"
        lines.append(f"  {vid:4s} {name + tag:24s} {count:4d} sentences   “{example}”")
    return "\n".join(lines)
