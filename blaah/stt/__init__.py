"""Pluggable speech-to-text backends."""

from .base import FinalPiece, SpeechCapabilities, SpeechModel, SpeechStream, Update

__all__ = ["FinalPiece", "SpeechCapabilities", "SpeechModel", "SpeechStream", "Update"]
