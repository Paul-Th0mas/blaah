"""Cross-platform system audio capture (macOS CoreAudio process tap + Windows WASAPI loopback)."""

from __future__ import annotations

import collections
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import PROJECT_ROOT

HELPER_DIR = PROJECT_ROOT / "helpers" / "macos" / "audiotap"
HELPER_SRC = HELPER_DIR / "main.swift"
HELPER_PLIST = HELPER_DIR / "Info.plist"
HELPER_BIN = HELPER_DIR / "build" / "audiotap"

BUFFER_SECONDS = 6.0
SILENCE_GRACE = 10.0


def build_swift_helper(src: Path, plist: Path, out: Path, frameworks: list[str]) -> Path:
    """Compile a Swift helper if the binary is missing or older than its sources."""
    if out.exists() and out.stat().st_mtime >= max(p.stat().st_mtime for p in (src, plist)):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "swiftc", "-O", str(src), "-o", str(out),
        *[a for f in frameworks for a in ("-framework", f)],
        "-Xlinker", "-sectcreate", "-Xlinker", "__TEXT", "-Xlinker", "__info_plist", "-Xlinker", str(plist),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        subprocess.run(
            ["codesign", "-s", "-", "-f", str(out)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as e:
        raise RuntimeError(f"{e.filename} not found — install Xcode Command Line Tools (xcode-select --install)") from None
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"building {out.name} failed: {(e.stderr or e.stdout).strip()[-400:]}") from None
    return out


def ensure_macos_helper_built() -> Path:
    return build_swift_helper(HELPER_SRC, HELPER_PLIST, HELPER_BIN, ["CoreAudio", "Foundation"])


class BaseSystemAudioCapture:
    """Shared ring buffer and pull interface (`take(n)`) for system audio backends."""

    def __init__(self, target_rate: int, source: str = "all"):
        self.target_rate = target_rate
        self.source = (source or "all").strip()
        self.rate: int | None = None
        self.level = 0.0
        self.frames_received = 0
        self.peak_ever = 0.0
        self.started_at = 0.0
        self.last_message = ""
        self.restarts = 0
        self.on_restart: Callable[[str], None] = lambda _message: None
        self._stopping = False
        self._buf: collections.deque[np.ndarray] = collections.deque()
        self._buffered = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        self._stopping = True

    @property
    def status(self) -> str:
        if self.peak_ever > 0:
            return "system audio ✓"
        return f"system audio: {self.last_message}" if self.last_message else "system audio: starting"

    def take(self, n: int) -> np.ndarray:
        """Up to `n` frames of mono float32 system audio at `target_rate`, zero-padded."""
        out = np.zeros(n, dtype=np.float32)
        filled = 0
        with self._lock:
            while filled < n and self._buf:
                chunk = self._buf[0]
                room = n - filled
                if len(chunk) <= room:
                    out[filled : filled + len(chunk)] = chunk
                    filled += len(chunk)
                    self._buf.popleft()
                else:
                    out[filled:] = chunk[:room]
                    self._buf[0] = chunk[room:]
                    filled = n
                self._buffered -= min(len(chunk), room)
        return out

    def _push(self, samples: np.ndarray) -> None:
        if len(samples) == 0:
            return
        peak = float(np.abs(samples).max())
        self.peak_ever = max(self.peak_ever, peak)
        self.level = float(np.sqrt(np.mean(samples * samples)))
        self.frames_received += len(samples)
        with self._lock:
            self._buf.append(samples)
            self._buffered += len(samples)
            limit = int(BUFFER_SECONDS * self.target_rate)
            while self._buffered > limit and self._buf:
                dropped = self._buf.popleft()
                self._buffered -= len(dropped)


class MacOSSystemAudio(BaseSystemAudioCapture):
    """macOS 14.2+ CoreAudio process-tap helper capture."""

    def __init__(self, target_rate: int, source: str = "all"):
        super().__init__(target_rate, source)
        self._proc: subprocess.Popen | None = None
        self._args: list[str] = []
        self._proc_lock = threading.Lock()
        self._resampler = None
        self._remainder = b""

    def start(self) -> None:
        binary = ensure_macos_helper_built()
        self._args = [str(binary), "--all"] if self.source.lower() == "all" else [str(binary), "--bundle", self.source]
        self._stopping = False
        self._launch()
        self.started_at = time.time()
        threading.Thread(target=self._supervise, name="audiotap-supervisor", daemon=True).start()

    def _launch(self) -> None:
        proc = subprocess.Popen(self._args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        with self._proc_lock:
            if self._stopping:
                _end_proc(proc)
                raise RuntimeError("stopped during startup")
            self._proc = proc
        while True:
            assert proc.stderr is not None
            line = proc.stderr.readline().decode(errors="replace").strip()
            if line.startswith("rate "):
                rate = int(line.split()[1])
                break
            if line:
                self.last_message = line.split(": ", 1)[-1]
            if not line or line.startswith("error:"):
                with self._proc_lock:
                    if self._proc is proc:
                        self._proc = None
                _end_proc(proc)
                raise RuntimeError(self.last_message or "audiotap helper produced no output")
        self.rate, self._remainder = rate, b""
        if rate != self.target_rate:
            import soxr

            self._resampler = soxr.ResampleStream(rate, self.target_rate, 1, dtype="float32")
        else:
            self._resampler = None
        threading.Thread(target=self._read_stderr, args=(proc,), name="audiotap-stderr", daemon=True).start()

    def _supervise(self) -> None:
        while not self._stopping:
            proc = self._proc
            if proc is not None:
                self._read_stdout(proc)
            if self._stopping:
                return
            time.sleep(0.5)
            if self._stopping:
                return
            try:
                self._launch()
                if self._stopping:
                    return
                self.restarts += 1
                self.last_message = ""
                self.on_restart(f"system audio follows the new output device ({self.rate} Hz)")
            except RuntimeError as e:
                self._proc = None
                self.last_message = f"reconnecting… ({e})"
                time.sleep(2.0)

    def stop(self) -> None:
        with self._proc_lock:
            self._stopping = True
            proc, self._proc = self._proc, None
        if proc is not None:
            _end_proc(proc)

    @property
    def silent_too_long(self) -> bool:
        return self.started_at > 0 and time.time() - self.started_at > SILENCE_GRACE and self.peak_ever == 0.0

    @property
    def status(self) -> str:
        if self.peak_ever > 0:
            return "system audio ✓"
        if self.silent_too_long:
            return "⚠ system audio silent — allow it in System Settings › Privacy & Security › Screen & System Audio Recording"
        return f"system audio: {self.last_message}" if self.last_message else "system audio: starting"

    def _read_stdout(self, proc: subprocess.Popen) -> None:
        assert self.rate is not None and proc.stdout is not None
        block = (self.rate // 10) * 4
        while True:
            data = proc.stdout.read(block)
            if not data:
                break
            data = self._remainder + data
            usable = len(data) - len(data) % 4
            self._remainder = data[usable:]
            samples = np.frombuffer(data[:usable], dtype=np.float32)
            if self._resampler is not None:
                samples = self._resampler.resample_chunk(samples).astype(np.float32)
            self._push(samples)

    def _read_stderr(self, proc: subprocess.Popen) -> None:
        assert proc.stderr is not None
        for raw in proc.stderr:
            line = raw.decode(errors="replace").strip()
            if line:
                self.last_message = line.split(": ", 1)[-1]


class WindowsSystemAudio(BaseSystemAudioCapture):
    """Windows WASAPI loopback capture via `pyaudiowpatch`."""

    WATCH_SECONDS = 1.5

    def __init__(self, target_rate: int, source: str = "all"):
        super().__init__(target_rate, source)
        self._pa = None
        self._stream = None
        self._resampler = None
        self._channels = 2
        self._device_name = ""
        self._follow_default = True
        self._lock_stream = threading.Lock()

    def start(self) -> None:
        self._stopping = False
        self._open_loopback()
        self.started_at = time.time()
        threading.Thread(target=self._supervise, name="wasapi-loopback-watch", daemon=True).start()

    def _pick_loopback(self, pa):
        wasapi = pa.get_host_api_info_by_type(pa.paWASAPI)
        default_out = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        target_sub = "" if self.source.lower() == "all" else self.source.lower()
        loopbacks = list(pa.get_loopback_device_info_generator())
        if target_sub:
            for dev in loopbacks:
                if target_sub in dev["name"].lower():
                    self._follow_default = False
                    return dev
        self._follow_default = True
        if hasattr(pa, "get_default_wasapi_loopback"):
            try:
                return pa.get_default_wasapi_loopback()
            except Exception:
                pass
        for dev in loopbacks:
            base = str(dev["name"]).removesuffix(" [Loopback]")
            if base == default_out["name"]:
                return dev
        for dev in loopbacks:
            if default_out["name"] in dev["name"] or dev["name"] in default_out["name"]:
                return dev
        if loopbacks:
            return loopbacks[0]
        raise RuntimeError("no WASAPI loopback device found")

    def _open_loopback(self) -> None:
        try:
            import pyaudiowpatch as pyaudio
        except ImportError as e:
            raise RuntimeError("pyaudiowpatch is required on Windows for system audio capture") from e

        pa = pyaudio.PyAudio()
        try:
            dev = self._pick_loopback(pa)
            rate = int(dev["defaultSampleRate"])
            channels = max(1, int(dev["maxInputChannels"]))
            self.rate = rate
            self._channels = channels
            self._device_name = str(dev["name"])
            if rate != self.target_rate:
                import soxr

                self._resampler = soxr.ResampleStream(rate, self.target_rate, 1, dtype="float32")
            else:
                self._resampler = None

            def callback(in_data, _frame_count, _time_info, _status):
                arr = np.frombuffer(in_data, dtype=np.float32)
                if self._channels > 1 and len(arr) >= self._channels:
                    usable = (len(arr) // self._channels) * self._channels
                    arr = arr[:usable].reshape(-1, self._channels).mean(axis=1)
                if self._resampler is not None and len(arr):
                    arr = self._resampler.resample_chunk(arr).astype(np.float32)
                self._push(arr)
                return (None, pyaudio.paContinue)

            frames_per_buffer = max(256, rate // 20)
            stream = pa.open(
                format=pyaudio.paFloat32,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=int(dev["index"]),
                frames_per_buffer=frames_per_buffer,
                stream_callback=callback,
            )
            stream.start_stream()
            with self._lock_stream:
                if self._stopping:
                    try:
                        stream.stop_stream()
                        stream.close()
                    except Exception:
                        pass
                    try:
                        pa.terminate()
                    except Exception:
                        pass
                    return
                self._pa = pa
                self._stream = stream
            self.last_message = f"WASAPI ({self._device_name})"
        except Exception:
            try:
                pa.terminate()
            except Exception:
                pass
            raise

    def _close_loopback(self) -> None:
        with self._lock_stream:
            stream, self._stream = self._stream, None
            pa, self._pa = self._pa, None
        if stream is not None:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass

    def _supervise(self) -> None:
        while not self._stopping:
            time.sleep(self.WATCH_SECONDS)
            if self._stopping:
                return
            with self._lock_stream:
                pa = self._pa
                stream = self._stream
            need_reopen = pa is None or stream is None
            if not need_reopen:
                try:
                    wasapi = pa.get_host_api_info_by_type(pa.paWASAPI)
                    current_out = str(pa.get_device_info_by_index(wasapi["defaultOutputDevice"])["name"])
                    base = self._device_name.removesuffix(" [Loopback]")
                    changed = self._follow_default and base != current_out
                    inactive = not stream.is_active()
                    need_reopen = changed or inactive
                except Exception:
                    need_reopen = True
            if need_reopen:
                self._close_loopback()
                try:
                    self._open_loopback()
                    self.restarts += 1
                    self.on_restart(f"system audio follows {self._device_name} ({self.rate} Hz)")
                except Exception as e:
                    self.last_message = f"reconnecting… ({e})"
                    time.sleep(2.0)

    def stop(self) -> None:
        self._stopping = True
        self._close_loopback()

    @property
    def status(self) -> str:
        if self.peak_ever > 0:
            return "system audio ✓"
        if self._stream is not None:
            return "system audio: WASAPI ready"
        return f"system audio: {self.last_message}" if self.last_message else "system audio: starting"


def make_system_audio(target_rate: int, source: str = "all") -> BaseSystemAudioCapture:
    """Create the native system-audio capture backend for the current OS."""
    if sys.platform == "darwin":
        return MacOSSystemAudio(target_rate, source)
    if sys.platform == "win32":
        return WindowsSystemAudio(target_rate, source)
    raise RuntimeError(f"system audio capture is only supported on macOS and Windows (got {sys.platform})")


SystemAudioCapture = MacOSSystemAudio


def _end_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
