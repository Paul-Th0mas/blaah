"""Apple Silicon Parakeet STT backend via MLX (`parakeet-mlx`), lazy-imported."""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import SttCfg
from .base import SAMPLE_RATE, FinalPiece, SpeechCapabilities, Update

STALL_FLUSH_SECONDS = 5.0


class FrameClock:
    """Maps rolling mel-window token times onto the continuous stream timeline."""

    def __init__(self, hop: int, sample_rate: int):
        self.hop, self.sr = hop, sample_rate
        self.times: collections.deque[float] = collections.deque()
        self.base = 0
        self.window = 0
        self.ok = True
        self._fed = 0
        self._before: tuple[int, int] = (0, 0)

    def before(self, stream) -> None:
        try:
            mel = stream.mel_buffer.shape[1] if stream.mel_buffer is not None else 0
            self._before = (mel, len(stream.audio_buffer))
        except AttributeError:
            self.ok = False

    def after(self, stream, fed: int) -> None:
        if not self.ok:
            return
        try:
            mel_before, buf_before = self._before
            consumed = buf_before + fed - len(stream.audio_buffer)
        except AttributeError:
            self.ok = False
            return
        start = (self._fed - buf_before) / self.sr
        n_new = consumed // self.hop + 1 if consumed else 0
        self.times.extend(start + j * self.hop / self.sr for j in range(n_new))
        self._fed += fed
        total = self.base + len(self.times)
        self.window = total - n_new - mel_before
        while self.base < self.window - 1000:
            self.times.popleft()
            self.base += 1

    def at(self, window_seconds: float) -> float:
        if not self.times:
            return max(0.0, window_seconds)
        g = self.window + int(round(window_seconds * self.sr / self.hop)) - self.base
        g = min(max(g, 0), len(self.times) - 1)
        return self.times[g]


def _skippable_drafts(model) -> tuple[list[bool], list[int]]:
    from parakeet_mlx.parakeet import ParakeetRNNT, ParakeetTDT

    want_draft, decode_calls = [True], [0]
    if isinstance(model, (ParakeetTDT, ParakeetRNNT)):
        real_decode = model.decode

        def decode(*args, **kwargs):
            decode_calls[0] += 1
            if decode_calls[0] == 2 and not want_draft[0]:
                return [[]], [None]
            return real_decode(*args, **kwargs)

        model.decode = decode
    return want_draft, decode_calls


class ParakeetMLXStream:
    def __init__(self, model, ctx: tuple[int, int], hop: int, finalize_lag: float, want_draft_flag: list[bool], decode_calls: list[int]):
        import mlx.core as mx

        self._mx = mx
        self._ctx_mgr = model.transcribe_stream(context_size=ctx)
        self._stream = self._ctx_mgr.__enter__()
        self._clock = FrameClock(hop, SAMPLE_RATE)
        self._finalize_lag = finalize_lag
        self._want_draft = want_draft_flag
        self._decode_calls = decode_calls
        self._fed_seconds = 0.0
        self._n_taken = 0

    def add(self, audio: np.ndarray, want_draft: bool) -> Update:
        if len(audio) == 0:
            return Update(final=[], draft="")
        self._clock.before(self._stream)
        self._want_draft[0], self._decode_calls[0] = want_draft, 0
        self._stream.add_audio(self._mx.array(np.ascontiguousarray(audio, dtype=np.float32)))
        self._clock.after(self._stream, len(audio))
        self._fed_seconds += len(audio) / SAMPLE_RATE

        finalized = self._stream.finalized_tokens
        finals: list[FinalPiece] = []
        if len(finalized) > self._n_taken:
            for tok in finalized[self._n_taken :]:
                t = self._clock.at(tok.start) if self._clock.ok else max(0.0, self._fed_seconds - self._finalize_lag)
                finals.append(
                    FinalPiece(
                        text=str(getattr(tok, "text", "")),
                        start=float(t),
                        duration=float(getattr(tok, "duration", 0.0)),
                    )
                )
            self._n_taken = len(finalized)
        draft = "".join(getattr(t, "text", "") for t in self._stream.draft_tokens) if want_draft else ""
        return Update(final=finals, draft=draft)

    def flush(self) -> Update:
        pad1 = np.zeros(int((self._finalize_lag + 2.0) * SAMPLE_RATE), dtype=np.float32)
        pad2 = np.zeros(int(STALL_FLUSH_SECONDS * SAMPLE_RATE), dtype=np.float32)
        u1 = self.add(pad1, want_draft=False)
        u2 = self.add(pad2, want_draft=False)
        return Update(final=u1.final + u2.final, draft="")

    def close(self) -> None:
        self._ctx_mgr.__exit__(None, None, None)


class ParakeetMLXModel:
    """Streaming Parakeet on Apple Silicon via MLX."""

    name = "parakeet_mlx"
    capabilities = SpeechCapabilities(punctuates=True, cased=True, has_drafts=True)

    def __init__(self, cfg: SttCfg, models_dir: Path | None = None):
        opts = cfg.provider_options("parakeet_mlx")
        self.model_name = str(opts.get("model") or "mlx-community/parakeet-tdt-0.6b-v3")
        self.left_context = int(opts.get("left_context", 256))
        self.right_context = int(opts.get("right_context", 256))
        self.models_dir = models_dir
        self.finalize_lag_seconds = 20.0
        self._model = None
        self._hop = 160
        self._want_draft = [True]
        self._decode_calls = [0]

    def load(self, on_status: Callable[[str], None]) -> None:
        import mlx.core as mx
        from parakeet_mlx import from_pretrained

        on_status(f"loading {self.model_name.split('/')[-1]}…")
        model = from_pretrained(self.model_name)
        sr = model.preprocessor_config.sample_rate
        if sr != SAMPLE_RATE:
            raise RuntimeError(f"STT model wants {sr} Hz but pipeline is {SAMPLE_RATE} Hz")
        self._hop = int(model.preprocessor_config.hop_length)
        self.finalize_lag_seconds = self.right_context * self._hop / sr * model.encoder_config.subsampling_factor
        self._want_draft, self._decode_calls = _skippable_drafts(model)
        with model.transcribe_stream(context_size=(self.left_context, self.right_context)) as warm:
            warm.add_audio(mx.zeros(sr))
        self._model = model

    def open_stream(self) -> ParakeetMLXStream:
        if self._model is None:
            raise RuntimeError("ParakeetMLXModel.load() must be called before open_stream()")
        return ParakeetMLXStream(
            self._model,
            (self.left_context, self.right_context),
            self._hop,
            self.finalize_lag_seconds,
            self._want_draft,
            self._decode_calls,
        )
