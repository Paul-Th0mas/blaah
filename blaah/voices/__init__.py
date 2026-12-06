"""Pluggable voice identification and speaker-name tracking."""

from .base import VoiceModel, VoiceTuning
from .tracker import (
    SpeakerTracker,
    attendee_match,
    extract_cues,
    is_backchannel,
    load_namer,
    load_voiceprints,
    proper_nouns,
    save_voiceprint,
    sound_key,
    voice_file,
    voices_dir,
)

__all__ = [
    "SpeakerTracker",
    "VoiceModel",
    "VoiceTuning",
    "attendee_match",
    "extract_cues",
    "is_backchannel",
    "load_namer",
    "load_voiceprints",
    "proper_nouns",
    "save_voiceprint",
    "sound_key",
    "voice_file",
    "voices_dir",
]
