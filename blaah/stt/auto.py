"""Automatic STT backend selector: MLX Parakeet on Apple Silicon, ONNX Parakeet everywhere else."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable

from ..config import SttCfg
from ..platform import is_apple_silicon
from .base import SpeechCapabilities, SpeechStream


def _select_backend(cfg: SttCfg, models_dir: Path | None):
    if is_apple_silicon() and importlib.util.find_spec("parakeet_mlx") is not None:
        from .parakeet_mlx import ParakeetMLXModel

        return ParakeetMLXModel(cfg, models_dir)
    from .parakeet_onnx import ParakeetONNXModel

    return ParakeetONNXModel(cfg, models_dir)


class AutoSpeechModel:
    """Delegates to `parakeet_mlx` on Apple Silicon (when installed) else `parakeet_onnx`."""

    def __init__(self, cfg: SttCfg, models_dir: Path | None = None):
        self._inner = _select_backend(cfg, models_dir)
        self.name = self._inner.name
        self.finalize_lag_seconds = self._inner.finalize_lag_seconds
        self.capabilities: SpeechCapabilities = self._inner.capabilities

    def load(self, on_status: Callable[[str], None]) -> None:
        self._inner.load(on_status)
        self.finalize_lag_seconds = self._inner.finalize_lag_seconds
        self.capabilities = self._inner.capabilities

    def open_stream(self) -> SpeechStream:
        return self._inner.open_stream()
