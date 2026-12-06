"""Speech-to-text plugin protocol and shared data structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

SAMPLE_RATE = 16000


@dataclass
class FinalPiece:
    text: str
    start: float
    duration: float


@dataclass
class Update:
    final: list[FinalPiece]
    draft: str = ""


@dataclass(frozen=True)
class SpeechCapabilities:
    punctuates: bool
    cased: bool
    has_drafts: bool


class SpeechStream(Protocol):
    def add(self, audio: np.ndarray, want_draft: bool) -> Update: ...

    def flush(self) -> Update: ...

    def close(self) -> None: ...


class SpeechModel(Protocol):
    name: str
    finalize_lag_seconds: float
    capabilities: SpeechCapabilities

    def load(self, on_status: Callable[[str], None]) -> None: ...

    def open_stream(self) -> SpeechStream: ...
