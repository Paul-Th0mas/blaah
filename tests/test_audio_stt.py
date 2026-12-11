from __future__ import annotations

import queue
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf

from blaah.audio.capture import FileCapture, MixedCapture
from blaah.config import AudioCfg, SttCfg
from blaah.core.transcriber import Transcriber
from blaah.core.transcript import TranscriptStore
from blaah.stt.auto import AutoSpeechModel
from blaah.stt.base import FinalPiece, SpeechCapabilities, Update
from blaah.stt.parakeet_onnx import ParakeetONNXModel, ParakeetONNXStream


def test_file_capture_plays_audio_and_finishes(tmp_path: Path):
    wav = tmp_path / "sample.wav"
    sr = 16000
    t = np.linspace(0, 0.5, int(0.5 * sr), dtype=np.float32)
    sf.write(str(wav), 0.2 * np.sin(2 * np.pi * 440 * t), sr)
    cap = FileCapture(wav, AudioCfg(chunk_seconds=0.25), realtime=False)
    cap.start()
    assert cap.finished.wait(timeout=3.0)
    cap.stop()
    assert not cap.chunks.empty()


def test_mixed_capture_source_hint(monkeypatch):
    class FakeSys:
        source = "all"
        on_restart = lambda *_a: None

        def __init__(self):
            self.data = np.zeros(0, dtype=np.float32)

        def start(self):
            pass

        def stop(self):
            pass

        def take(self, n):
            out = self.data[:n]
            self.data = self.data[n:]
            if len(out) < n:
                out = np.pad(out, (0, n - len(out)))
            return out

    fake_sys = FakeSys()
    monkeypatch.setattr("blaah.audio.capture.make_system_audio", lambda *_a: fake_sys)
    cap = MixedCapture(AudioCfg(sample_rate=16000, chunk_seconds=1.0))
    # 12 seconds of remote speech so REMOTE_MIN_SECONDS (10 s) is satisfied
    fake_sys.data = np.ones(12 * 16000, dtype=np.float32) * 0.2
    cap._mix(np.zeros(12 * 16000, dtype=np.float32))
    assert cap.source_hint(1.0, 4.0) == "others"
    # 2 seconds of loud mic vs quiet system
    fake_sys.data = np.zeros(2 * 16000, dtype=np.float32)
    cap._mix(np.ones(2 * 16000, dtype=np.float32) * 0.3)
    assert cap.source_hint(12.2, 13.8) == "me"


def test_parakeet_onnx_stream_segments_batch_and_drafts():
    class FakeStream:
        def __init__(self):
            self.samples = np.zeros(0, dtype=np.float32)
            self.result = None

        def accept_waveform(self, _sr, audio):
            self.samples = audio

    class FakeRecognizer:
        def __init__(self):
            self.calls = 0

        def create_stream(self):
            return FakeStream()

        def decode_stream(self, stream):
            self.calls += 1
            peak = float(np.abs(stream.samples).max()) if len(stream.samples) else 0.0
            if peak < 0.15:
                stream.result = types.SimpleNamespace(
                    text="Hello there.",
                    tokens=["Hello", " there."],
                    timestamps=[0.05, 0.3],
                    durations=[0.2, 0.25],
                )
            else:
                stream.result = types.SimpleNamespace(
                    text="Paul can you check?",
                    tokens=["Paul", " can", " you", " check?"],
                    timestamps=[0.05, 0.2, 0.4, 0.6],
                    durations=[0.15, 0.15, 0.15, 0.2],
                )

    rec = FakeRecognizer()
    model = ParakeetONNXModel(SttCfg(provider="parakeet_onnx"), recognizer_factory=lambda: rec)
    model.load(lambda _m: None)
    stream = model.open_stream()

    # Batch containing: 1s speech (amp 0.1) + 0.8s silence (utterance 1) + 1.6s active speech (amp 0.2 -> draft!)
    speech1 = np.ones(int(1.0 * 16000), dtype=np.float32) * 0.1
    silence = np.zeros(int(0.8 * 16000), dtype=np.float32)
    speech2 = np.ones(int(1.6 * 16000), dtype=np.float32) * 0.2
    upd = stream.add(np.concatenate([speech1, silence, speech2]), want_draft=True)
    assert "".join(p.text for p in upd.final) == "Hello there."
    assert upd.draft == "Paul can you check?"

    flushed = stream.flush()
    assert "".join(p.text for p in flushed.final) == "Paul can you check?"
    assert flushed.draft == ""
    stream.close()


def test_auto_speech_model_selects_onnx_on_windows(monkeypatch):
    monkeypatch.setattr("blaah.stt.auto.is_apple_silicon", lambda: False)
    m = AutoSpeechModel(SttCfg())
    assert m.name == "parakeet_onnx"


def test_transcriber_batches_splits_sentences_and_flushes():
    class FakeAudio:
        sample_rate = 16000
        chunk_frames = 16000
        chunks: queue.Queue = queue.Queue()

    class FakeStream:
        def __init__(self):
            self.calls = []

        def add(self, audio, want_draft):
            self.calls.append((len(audio), want_draft))
            if len(self.calls) == 1:
                return Update(
                    final=[
                        FinalPiece("Hello ", 0.1, 0.3),
                        FinalPiece("world.", 0.4, 0.4),
                        FinalPiece(" Pending", 1.0, 0.3),
                    ],
                    draft="text",
                )
            return Update(final=[], draft="")

        def flush(self):
            return Update(final=[FinalPiece(" tail.", 1.5, 0.2)], draft="")

        def close(self):
            pass

    class FakeModel:
        name = "fake"
        finalize_lag_seconds = 0.5
        capabilities = SpeechCapabilities(True, True, True)

        def load(self, on_status):
            on_status("loaded")

        def open_stream(self):
            return FakeStream()

    audio = FakeAudio()
    audio.chunks.put(np.ones(16000, dtype=np.float32) * 0.1)
    audio.chunks.put(np.ones(16000, dtype=np.float32) * 0.1)
    store = TranscriptStore()
    lives: list[str] = []
    tr = Transcriber(FakeModel(), audio, store, on_live=lives.append)
    tr.start()
    assert tr.ready.wait(timeout=3.0)
    # Wait briefly for queued chunks to drain
    import time

    for _ in range(30):
        if audio.chunks.empty() and len(store) >= 1:
            break
        time.sleep(0.05)
    tr.finish(timeout=5.0)
    segs = store.segments()
    assert [s.text for s in segs] == ["Hello world.", "Pending tail."]
    assert lives[-1] == ""


def test_mic_capture_choose_device_macos_and_windows(monkeypatch):
    from blaah.audio.capture import MicCapture

    monkeypatch.setattr("blaah.audio.capture.default_input_id", lambda: 42)
    monkeypatch.setattr("blaah.audio.capture.default_input_name", lambda _id: "AirPods Pro")
    monkeypatch.setattr("blaah.audio.capture.builtin_input_name", lambda: "MacBook Pro Microphone")
    monkeypatch.setattr("blaah.audio.capture.is_bluetooth_input", lambda _id, _name: True)
    monkeypatch.setattr("blaah.audio.capture.resolve_input_device", lambda s: 3 if "MacBook" in s else None)

    monkeypatch.setattr(sys, "platform", "darwin")
    mac_mic = MicCapture(AudioCfg(prefer_builtin_mic=True))
    assert mac_mic._choose_device() == 3
    assert "Bluetooth" in mac_mic.choice_note

    # Windows WinMM 31-char truncation matching full PortAudio builtin name
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("blaah.audio.capture.default_input_name", lambda _id: "Microphone Array (Intel® Smart")
    monkeypatch.setattr("blaah.audio.capture.builtin_input_name", lambda: "Microphone Array (Intel® Smart Sound Technology)")
    monkeypatch.setattr("blaah.audio.capture.is_bluetooth_input", lambda _id, _name: False)
    win_mic = MicCapture(AudioCfg(prefer_builtin_mic=True))
    assert win_mic._choose_device() is None
    assert win_mic.choice_note == ""
