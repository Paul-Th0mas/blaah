from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from blaah.config import SpeakersCfg
from blaah.voices.tracker import (
    SpeakerTracker,
    attendee_match,
    extract_cues,
    is_backchannel,
    load_voiceprints,
    save_voiceprint,
)


class FakeVoiceModel:
    name = "fake"
    model_id = "titanet"

    def __init__(self):
        from blaah.voices.base import VoiceTuning

        self.tuning = VoiceTuning()

    def load(self, _on_status):
        pass

    def embed(self, audio: np.ndarray) -> np.ndarray:
        val = float(np.mean(audio))
        v = np.array([1.0, 0.0, 0.0] if val > 0 else [0.0, 1.0, 0.0], dtype=np.float32)
        return v


def test_speaker_tracker_clustering_and_cues():
    cfg = SpeakersCfg(enabled=True, people=["Shaun"])
    tracker = SpeakerTracker(cfg, ["Paul"], voice_model=FakeVoiceModel())
    tracker.set_attendees(["Dev", "Shaun"])

    v1_audio = np.ones(16000 * 3, dtype=np.float32) * 0.1
    v2_audio = np.ones(16000 * 3, dtype=np.float32) * -0.1

    s1 = tracker.assign(v1_audio, "Hi all, Paul here.")
    assert tracker.display(s1) == "Paul"

    # Hand-off from Paul to next voice -> Dev
    tracker.assign(v1_audio, "Dev, over to you.")
    s2 = tracker.assign(v2_audio, "Thanks! The migration is on track.")
    assert s2 != s1
    assert tracker.display(s2) == "Dev"

    # Manual override wins
    tracker.set_name(s2, "Shaun")
    assert tracker.display(s2) == "Shaun"


def test_sound_alike_attendee_and_everyday_words():
    assert attendee_match("given", ["Gavin", "Shaun"]) == "Gavin"
    assert attendee_match("shown", ["Gavin", "Shaun"]) == "Shaun"
    # Everyday capitalized words at sentence start must not become speaker names
    assert extract_cues("Great, let us begin.") == []
    assert extract_cues("Actually, I agree.") == []
    assert is_backchannel("Sounds good, yeah.")


def test_voiceprints_save_and_load_cross_platform(tmp_path: Path):
    emb = np.array([1.0, 2.0, 0.0], dtype=np.float32)
    path = save_voiceprint(tmp_path, "José", emb)
    assert path.exists()
    loaded = load_voiceprints(tmp_path)
    assert "José" in loaded
    assert np.linalg.norm(loaded["José"]) == pytest.approx(1.0, abs=1e-5)
