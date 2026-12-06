"""TitaNet-small voice embedding model via `sherpa-onnx` (cross-platform CPU, lazy-imported)."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import SpeakersCfg
from .base import VoiceTuning

DEFAULT_TITANET_FILE = "nemo_en_titanet_small.onnx"
TITANET_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/nemo_en_titanet_small.onnx"
)
SAMPLE_RATE = 16000


def ensure_titanet_model(model_spec: str, models_dir: Path, on_status: Callable[[str], None]) -> Path:
    """Resolve or download `nemo_en_titanet_small.onnx` into `models_dir`."""
    p = Path(model_spec).expanduser()
    if p.is_absolute():
        target = p
    elif p.exists():
        target = p
    else:
        target = models_dir / p.name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        on_status("downloading TitaNet voice model (40 MB)…")
        tmp = target.with_suffix(".part")
        try:
            urllib.request.urlretrieve(TITANET_URL, tmp)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return target


class TitaNetVoiceModel:
    """NVIDIA NeMo TitaNet-small speaker embedding backend."""

    name = "titanet"
    tuning = VoiceTuning()

    def __init__(self, cfg: SpeakersCfg, models_dir: Path | None = None):
        opts = cfg.provider_options("titanet")
        self.model_spec = str(opts.get("model") or DEFAULT_TITANET_FILE)
        self.num_threads = int(opts.get("num_threads", 2))
        self.models_dir = models_dir or Path("models")
        self.model_id = "titanet"
        self._extractor = None

    def load(self, on_status: Callable[[str], None] = lambda _m: None) -> None:
        import sherpa_onnx

        path = ensure_titanet_model(self.model_spec, self.models_dir, on_status)
        if path.name != DEFAULT_TITANET_FILE and path.exists():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
            self.model_id = f"titanet-{digest}"
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=self.num_threads)
        )

    def embed(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        if self._extractor is None:
            raise RuntimeError("TitaNetVoiceModel.load() must be called before embed()")
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate, np.ascontiguousarray(audio, dtype=np.float32))
        stream.input_finished()
        v = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-9)
