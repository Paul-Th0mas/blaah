"""Voice identification plugin protocol and tuning parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np


@dataclass(frozen=True)
class VoiceTuning:
    threshold: float = 0.35
    merge_similarity: float = 0.60
    print_match: float = 0.50
    short_margin: float = 0.10
    found_seconds: float = 2.0
    min_embed_seconds: float = 0.5


class VoiceModel(Protocol):
    name: str
    model_id: str
    tuning: VoiceTuning

    def load(self, on_status: Callable[[str], None]) -> None: ...

    def embed(self, audio: np.ndarray) -> np.ndarray: ...
