"""Cross-platform microphone, mixed mic+system-audio, and file audio capture."""

from __future__ import annotations

import collections
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import AudioCfg
from ..platform.devices import (
    builtin_input_name,
    default_input_id,
    default_input_name,
    is_bluetooth_input,
    list_input_devices,
    resolve_input_device,
)
from ..platform.sysaudio import make_system_audio


def _sd():
    import sounddevice as sd

    return sd


class MicCapture:
    """Streams mono float32 audio at `cfg.sample_rate` into `chunks`, one block per `chunk_seconds`."""

    WATCH_SECONDS = 1.0
    DEAD_PEAK = 0.005
    DEAD_SECONDS = 15.0

    def __init__(self, cfg: AudioCfg):
        self.cfg = cfg
        self.sample_rate = cfg.sample_rate
        self.chunk_frames = int(cfg.sample_rate * cfg.chunk_seconds)
        self.pinned = bool(cfg.input_device.strip())
        self.device = resolve_input_device(cfg.input_device) if self.pinned else None
        self.choice_note = ""
        self._silent_devices: set[str] = set()
        self._opened_at = 0.0
        self._loudest = 0.0
        self.chunks: queue.Queue[np.ndarray] = queue.Queue(maxsize=300)
        self.level = 0.0
        self.paused = False
        self.dropped = 0
        self.reopened = 0
        self.on_switch: Callable[[str], None] = lambda _message: None
        self.stall_seconds = max(3.0, 2.5 * cfg.chunk_seconds)
        self._stream = None
        self._resampler = None
        self._device_name = ""
        self._default_id: str | int | None = None
        self._last_audio = 0.0
        self._running = False
        self._lock = threading.Lock()

    @property
    def device_name(self) -> str:
        return self._device_name

    def start(self) -> None:
        with self._lock:
            self._open_stream()
            self._running = True
        threading.Thread(target=self._watch, name="mic-watchdog", daemon=True).start()

    def current_choice(self) -> tuple[int | None, str]:
        self._default_id = default_input_id()
        return self._choose_device(), self.choice_note

    def _choose_device(self) -> int | None:
        if self.pinned:
            return resolve_input_device(self.cfg.input_device)
        default_name = default_input_name(self._default_id)
        builtin = builtin_input_name()
        same_as_builtin = bool(builtin) and (
            default_name == builtin or (sys.platform == "win32" and len(default_name) >= 20 and builtin.startswith(default_name))
        )
        if builtin and not same_as_builtin:
            if self.cfg.prefer_builtin_mic and is_bluetooth_input(self._default_id, default_name):
                self.choice_note = f"using {builtin} — the {default_name} mic is call-quality Bluetooth"
                return resolve_input_device(builtin)
            if default_name in self._silent_devices:
                self.choice_note = f"using {builtin} — the {default_name} mic picks up almost nothing"
                return resolve_input_device(builtin)
        self.choice_note = ""
        return None

    def _open_stream(self) -> None:
        sd = _sd()
        self._resampler = None
        self._default_id = default_input_id()
        self.device = self._choose_device()
        try:
            stream = self._open(self.sample_rate, self.chunk_frames)
        except sd.PortAudioError:
            native = int(sd.query_devices(self.device, "input")["default_samplerate"])
            import soxr

            self._resampler = soxr.ResampleStream(native, self.sample_rate, 1, dtype="float32")
            native_block = int(self.chunk_frames * native / self.sample_rate)
            stream = self._open(native, native_block)
        info = sd.query_devices(self.device) if self.device is not None else sd.query_devices(kind="input")
        self._device_name = str(info["name"])
        self._last_audio = self._opened_at = time.time()
        self._loudest = 0.0
        stream.start()
        self._stream = stream

    def _watch(self) -> None:
        while self._running:
            time.sleep(self.WATCH_SECONDS)
            if not self._running:
                return
            current = default_input_id()
            switched = not self.pinned and current is not None and current != self._default_id
            stalled = time.time() - self._last_audio > self.stall_seconds
            silent = self._looks_dead()
            if silent:
                self._silent_devices.add(self._device_name)
            if switched or stalled or silent:
                try:
                    self._reopen()
                    what = "switched to" if switched or silent else "reconnected:"
                    self.on_switch(self.choice_note or f"mic {what} {self._device_name}")
                except Exception as e:
                    self.on_switch(f"mic unavailable ({e}) — retrying")

    def _looks_dead(self) -> bool:
        return (
            not self.pinned
            and self.device is None
            and self._loudest < self.DEAD_PEAK
            and time.time() - self._opened_at > self.DEAD_SECONDS
            and is_bluetooth_input(self._default_id, self._device_name)
        )

    def _reopen(self) -> None:
        sd = _sd()
        with self._lock:
            if not self._running:
                return
            old, self._stream = self._stream, None
            if old is not None:
                try:
                    old.abort()
                    old.close()
                except Exception:
                    pass
            sd._terminate()
            sd._initialize()
            self._open_stream()
            self.reopened += 1

    def _open(self, rate: int, blocksize: int):
        return _sd().InputStream(
            samplerate=rate,
            blocksize=blocksize,
            device=self.device,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )

    def _callback(self, indata: np.ndarray, frames: int, _time, status) -> None:
        self._last_audio = time.time()
        self._loudest = max(self._loudest, float(np.abs(indata).max()) if len(indata) else 0.0)
        mono = indata[:, 0].copy()
        if self._resampler is not None:
            mono = self._resampler.resample_chunk(mono).astype(np.float32)
        mono = self._mix(mono)
        self.level = float(np.sqrt(np.mean(mono * mono))) if len(mono) else 0.0
        if self.paused:
            mono = np.zeros_like(mono)
        try:
            self.chunks.put_nowait(mono)
        except queue.Full:
            self.dropped += 1

    def _mix(self, mono: np.ndarray) -> np.ndarray:
        return mono

    def stop(self) -> None:
        with self._lock:
            self._running = False
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None


class MixedCapture(MicCapture):
    """Mic plus system audio (remote participants), summed on the mic's clock."""

    LEVEL_SECONDS = 0.1
    LEVEL_HISTORY = 3000
    REMOTE_SPEECH_RMS = 0.01
    REMOTE_MIN_SECONDS = 10.0
    MINE_RATIO = 2.0

    def __init__(self, cfg: AudioCfg):
        super().__init__(cfg)
        self.system = make_system_audio(cfg.sample_rate, cfg.system_audio)
        self.system.on_restart = lambda message: self.on_switch(message)
        self.mic_gain = cfg.mic_gain
        self.system_gain = cfg.system_gain
        self._block = int(cfg.sample_rate * self.LEVEL_SECONDS)
        self._levels: collections.deque[tuple[float, float]] = collections.deque(maxlen=self.LEVEL_HISTORY)
        self._levels_total = 0
        self._remote_blocks = 0
        self._levels_lock = threading.Lock()

    @property
    def device_name(self) -> str:
        return f"{super().device_name} + system audio [{self.system.source}]"

    def start(self) -> None:
        self.system.start()
        try:
            super().start()
        except Exception:
            self.system.stop()
            raise

    def _mix(self, mono: np.ndarray) -> np.ndarray:
        mic = mono * self.mic_gain
        system = self.system.take(len(mono)) * self.system_gain
        with self._levels_lock:
            for i in range(0, len(mic) - self._block + 1, self._block):
                m, s = _rms(mic[i : i + self._block]), _rms(system[i : i + self._block])
                self._levels.append((m, s))
                self._levels_total += 1
                self._remote_blocks += s > self.REMOTE_SPEECH_RMS
        return np.clip(mic + system, -1.0, 1.0).astype(np.float32)

    def _window(self, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray] | None:
        with self._levels_lock:
            first = self._levels_total - len(self._levels)
            a = int(t0 / self.LEVEL_SECONDS) - first
            b = int(t1 / self.LEVEL_SECONDS) + 1 - first
            if a < 0 or b <= a or b > len(self._levels):
                return None
            window = list(self._levels)[a:b]
        return np.array([m for m, _ in window]), np.array([s for _, s in window])

    def levels(self, t0: float, t1: float) -> tuple[float, float] | None:
        w = self._window(t0, t1)
        return (float(w[0].mean()), float(w[1].mean())) if w else None

    def source_hint(self, t0: float, t1: float) -> str | None:
        with self._levels_lock:
            if self._remote_blocks * self.LEVEL_SECONDS < self.REMOTE_MIN_SECONDS:
                return None
            snapshot = list(self._levels)
        w = self._window(t0, t1)
        if w is None or not snapshot:
            return None
        mic, system = w
        floor = float(np.percentile([m for m, _ in snapshot], 5))
        talking = mic > max(0.01, 3 * floor)
        mine = float(np.mean(talking & (mic > self.MINE_RATIO * system)))
        theirs = float(np.mean((system > self.REMOTE_SPEECH_RMS) & (system >= mic)))
        if mine >= 0.4 and mine > theirs:
            return "me"
        if theirs >= 0.4:
            return "others"
        return None

    def stop(self) -> None:
        super().stop()
        self.system.stop()


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def make_capture(cfg: AudioCfg) -> MicCapture:
    return MixedCapture(cfg) if cfg.system_audio.strip() else MicCapture(cfg)


class FileCapture:
    """Drop-in replacement for MicCapture that plays an audio file as if it were the mic."""

    def __init__(self, path: str | Path, cfg: AudioCfg, realtime: bool = True):
        import soundfile as sf

        self.path = Path(path)
        self.sample_rate = cfg.sample_rate
        self.chunk_frames = int(cfg.sample_rate * cfg.chunk_seconds)
        self.realtime = realtime
        audio, sr = sf.read(str(self.path), dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != self.sample_rate:
            import soxr

            audio = soxr.resample(audio, sr, self.sample_rate).astype(np.float32)
        self.audio = audio
        self.duration = len(audio) / self.sample_rate
        self.chunks: queue.Queue[np.ndarray] = queue.Queue(maxsize=300)
        self.level = 0.0
        self.paused = False
        self.dropped = 0
        self.finished = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._feed, name="file-audio", daemon=True)

    @property
    def device_name(self) -> str:
        return f"file:{self.path.name}"

    def start(self) -> None:
        self._thread.start()

    def _feed(self) -> None:
        pace = self.chunk_frames / self.sample_rate if self.realtime else 0.0
        for i in range(0, len(self.audio), self.chunk_frames):
            if self._stop.is_set():
                return
            chunk = self.audio[i : i + self.chunk_frames]
            if len(chunk) < self.chunk_frames:
                chunk = np.pad(chunk, (0, self.chunk_frames - len(chunk)))
            self.level = float(np.sqrt(np.mean(chunk * chunk)))
            self.chunks.put(chunk)
            if pace:
                time.sleep(pace)
        self.finished.set()
        silence = np.zeros(self.chunk_frames, dtype=np.float32)
        while not self._stop.is_set():
            self.level = 0.0
            try:
                self.chunks.put(silence, timeout=0.1)
            except queue.Full:
                pass
            time.sleep(pace or 0.05)

    def stop(self) -> None:
        self._stop.set()


__all__ = ["FileCapture", "MicCapture", "MixedCapture", "list_input_devices", "make_capture"]
