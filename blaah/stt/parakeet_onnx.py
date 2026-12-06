"""Cross-platform Parakeet TDT 0.6B v3 ONNX backend via `sherpa-onnx` (Windows & macOS)."""

from __future__ import annotations

import os
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import SttCfg
from .base import SAMPLE_RATE, FinalPiece, SpeechCapabilities, Update

DEFAULT_MODEL_NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
PARAKEET_ONNX_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2"
)
FRAME_SECONDS = 0.2
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_SECONDS)


def _find_bundle_files(model_dir: Path) -> dict[str, Path] | None:
    if not model_dir.is_dir():
        return None
    candidates = {
        "encoder": ["encoder.int8.onnx", "encoder.onnx"],
        "decoder": ["decoder.int8.onnx", "decoder.onnx"],
        "joiner": ["joiner.int8.onnx", "joiner.onnx"],
        "tokens": ["tokens.txt"],
    }
    found: dict[str, Path] = {}
    for key, names in candidates.items():
        match = next((model_dir / n for n in names if (model_dir / n).exists()), None)
        if match is None:
            return None
        found[key] = match
    return found


def ensure_onnx_bundle(model_spec: str, models_dir: Path, on_status: Callable[[str], None]) -> dict[str, Path]:
    """Locate or download+extract the sherpa-onnx Parakeet TDT bundle."""
    explicit = Path(model_spec).expanduser()
    if explicit.is_dir():
        files = _find_bundle_files(explicit)
        if files:
            return files
        raise RuntimeError(f"STT model directory {explicit} is missing encoder/decoder/joiner/tokens.txt")

    target_dir = models_dir / model_spec
    files = _find_bundle_files(target_dir)
    if files:
        return files

    if model_spec != DEFAULT_MODEL_NAME:
        raise RuntimeError(f"STT model bundle not found at {target_dir}")

    models_dir.mkdir(parents=True, exist_ok=True)
    archive = models_dir / f"{DEFAULT_MODEL_NAME}.tar.bz2.part"
    extract_tmp = models_dir / f".extract-{DEFAULT_MODEL_NAME}"
    try:
        on_status("downloading Parakeet ONNX (~670 MB, first run only)…")
        last_pct = -10

        def _reporthook(count: int, block_size: int, total_size: int) -> None:
            nonlocal last_pct
            if total_size > 0:
                pct = int(min(100, count * block_size * 100 / total_size))
                if pct >= last_pct + 10:
                    last_pct = pct
                    on_status(f"downloading Parakeet ONNX ({pct}%)…")

        urllib.request.urlretrieve(PARAKEET_ONNX_URL, archive, reporthook=_reporthook)
        on_status("extracting Parakeet ONNX…")
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp, ignore_errors=True)
        extract_tmp.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, mode="r:bz2") as tf:
            tf.extractall(extract_tmp, filter="data")
        inner = extract_tmp / DEFAULT_MODEL_NAME
        src_dir = inner if inner.is_dir() else extract_tmp
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        shutil.move(str(src_dir), str(target_dir))
    finally:
        archive.unlink(missing_ok=True)
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp, ignore_errors=True)

    files = _find_bundle_files(target_dir)
    if not files:
        raise RuntimeError(f"downloaded Parakeet archive missing expected ONNX files in {target_dir}")
    return files


class ParakeetONNXStream:
    """Energy-segmented utterance decoder producing final token pieces + live drafts."""

    def __init__(
        self,
        recognizer,
        *,
        silence_seconds: float = 0.7,
        max_utterance_seconds: float = 14.0,
        vad_threshold: float = 0.008,
    ):
        self._recognizer = recognizer
        self.silence_seconds = silence_seconds
        self.max_utterance_seconds = max_utterance_seconds
        self.vad_threshold = vad_threshold
        self._stream_time = 0.0
        self._preroll = np.zeros(0, dtype=np.float32)
        self._utterance: list[np.ndarray] = []
        self._utterance_samples = 0
        self._utterance_start = 0.0
        self._trailing_silence = 0.0
        self._closed = False

    def add(self, audio: np.ndarray, want_draft: bool) -> Update:
        if self._closed or len(audio) == 0:
            return Update(final=[], draft="")
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        finals: list[FinalPiece] = []

        pos = 0
        while pos < len(audio):
            frame = audio[pos : pos + FRAME_SAMPLES]
            pos += len(frame)
            frame_dur = len(frame) / SAMPLE_RATE
            rms = float(np.sqrt(np.mean(frame * frame))) if len(frame) else 0.0
            is_speech = rms >= self.vad_threshold

            if not self._utterance:
                if is_speech:
                    if len(self._preroll):
                        self._utterance.append(self._preroll)
                        self._utterance_samples += len(self._preroll)
                        self._utterance_start = max(0.0, self._stream_time - len(self._preroll) / SAMPLE_RATE)
                    else:
                        self._utterance_start = self._stream_time
                    self._utterance.append(frame)
                    self._utterance_samples += len(frame)
                    self._trailing_silence = 0.0
                    self._preroll = np.zeros(0, dtype=np.float32)
                else:
                    self._preroll = frame
            else:
                self._utterance.append(frame)
                self._utterance_samples += len(frame)
                if is_speech:
                    self._trailing_silence = 0.0
                else:
                    self._trailing_silence += frame_dur

                utter_dur = self._utterance_samples / SAMPLE_RATE
                if self._trailing_silence >= self.silence_seconds or utter_dur >= self.max_utterance_seconds:
                    finals.extend(self._decode_utterance())

            self._stream_time += frame_dur

        draft = ""
        if want_draft and self._utterance and self._utterance_samples >= int(0.3 * SAMPLE_RATE):
            draft = self._decode_text(np.concatenate(self._utterance))
        return Update(final=finals, draft=draft)

    def flush(self) -> Update:
        if self._closed or not self._utterance:
            return Update(final=[], draft="")
        return Update(final=self._decode_utterance(), draft="")

    def close(self) -> None:
        self._closed = True
        self._utterance.clear()
        self._utterance_samples = 0

    def _decode_result(self, samples: np.ndarray):
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(samples, dtype=np.float32))
        self._recognizer.decode_stream(stream)
        return stream.result

    def _decode_text(self, samples: np.ndarray) -> str:
        res = self._decode_result(samples)
        return str(getattr(res, "text", "") or "").strip()

    def _decode_utterance(self) -> list[FinalPiece]:
        samples = np.concatenate(self._utterance)
        start = self._utterance_start
        dur = len(samples) / SAMPLE_RATE
        self._utterance.clear()
        self._utterance_samples = 0
        self._trailing_silence = 0.0

        res = self._decode_result(samples)
        text = str(getattr(res, "text", "") or "").strip()
        if not text:
            return []

        tokens = list(getattr(res, "tokens", None) or [])
        timestamps = list(getattr(res, "timestamps", None) or [])
        durations = list(getattr(res, "durations", None) or [])
        if tokens and len(tokens) == len(timestamps):
            pieces: list[FinalPiece] = []
            for idx, tok in enumerate(tokens):
                t_rel = float(timestamps[idx])
                d = float(durations[idx]) if idx < len(durations) else 0.0
                pieces.append(FinalPiece(text=str(tok), start=start + t_rel, duration=d))
            return pieces
        return [FinalPiece(text=text, start=start, duration=dur)]


def _default_recognizer_factory(files: dict[str, Path], num_threads: int, onnx_provider: str):
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(files["encoder"]),
        decoder=str(files["decoder"]),
        joiner=str(files["joiner"]),
        tokens=str(files["tokens"]),
        num_threads=num_threads,
        sample_rate=SAMPLE_RATE,
        decoding_method="greedy_search",
        provider=onnx_provider,
        model_type="nemo_transducer",
    )


class ParakeetONNXModel:
    """Cross-platform Parakeet TDT 0.6B v3 via `sherpa-onnx`."""

    name = "parakeet_onnx"
    capabilities = SpeechCapabilities(punctuates=True, cased=True, has_drafts=True)

    def __init__(
        self,
        cfg: SttCfg,
        models_dir: Path | None = None,
        recognizer_factory: Callable | None = None,
    ):
        opts = cfg.provider_options("parakeet_onnx")
        self.model_spec = str(opts.get("model") or DEFAULT_MODEL_NAME)
        self.onnx_provider = str(opts.get("onnx_provider") or "cpu")
        self.num_threads = int(opts.get("num_threads") or min(4, os.cpu_count() or 2))
        self.silence_seconds = float(opts.get("silence_seconds", 0.7))
        self.max_utterance_seconds = float(opts.get("max_utterance_seconds", 14.0))
        self.vad_threshold = float(opts.get("vad_threshold", 0.008))
        self.finalize_lag_seconds = self.silence_seconds
        self.models_dir = models_dir or Path("models")
        self._recognizer_factory = recognizer_factory
        self._recognizer = None

    def load(self, on_status: Callable[[str], None]) -> None:
        if self._recognizer_factory is not None:
            on_status("loading Parakeet ONNX…")
            self._recognizer = self._recognizer_factory()
            return
        files = ensure_onnx_bundle(self.model_spec, self.models_dir, on_status)
        on_status("loading Parakeet ONNX…")
        self._recognizer = _default_recognizer_factory(files, self.num_threads, self.onnx_provider)

    def open_stream(self) -> ParakeetONNXStream:
        if self._recognizer is None:
            raise RuntimeError("ParakeetONNXModel.load() must be called before open_stream()")
        return ParakeetONNXStream(
            self._recognizer,
            silence_seconds=self.silence_seconds,
            max_utterance_seconds=self.max_utterance_seconds,
            vad_threshold=self.vad_threshold,
        )
