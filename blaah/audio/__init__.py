"""Audio capture sources (microphone, mixed mic + system audio, and file playback)."""

from .capture import FileCapture, MicCapture, MixedCapture, make_capture

__all__ = ["FileCapture", "MicCapture", "MixedCapture", "make_capture"]
