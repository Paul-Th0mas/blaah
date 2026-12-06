from __future__ import annotations

import builtins
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from blaah.platform import calendar as cal
from blaah.platform import devices, notify
from blaah.platform.filelock import LOCK_FILENAME, SessionLock, is_locked
from blaah.platform.sysaudio import BaseSystemAudioCapture, MacOSSystemAudio, WindowsSystemAudio, make_system_audio


def test_session_lock_acquire_check_release(tmp_path: Path):
    folder = tmp_path / "m1"
    folder.mkdir()
    assert not is_locked(folder)
    lock = SessionLock(folder)
    assert (folder / LOCK_FILENAME).exists()
    assert is_locked(folder)
    lock.close()
    assert not (folder / LOCK_FILENAME).exists()
    assert not is_locked(folder)


def test_is_locked_missing_file_returns_false(tmp_path: Path):
    assert not is_locked(tmp_path / "nope")


def test_notify_macos_and_windows(monkeypatch):
    calls = []

    def fake_popen(cmd, **_kw):
        calls.append(cmd)

    monkeypatch.setattr(notify.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sys, "platform", "darwin")
    notify.notify('Blaah "Test"', 'Hello "Paul"')
    assert calls[-1][0] == "osascript"

    monkeypatch.setattr(sys, "platform", "win32")
    notify.notify("Blaah", "Paul's turn <now>")
    assert calls[-1][0] == "powershell"
    assert "WindowsPowerShell" in calls[-1][-1]
    assert "&lt;now&gt;" in calls[-1][-1]


def test_devices_bluetooth_and_builtin_heuristics(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert devices.is_bluetooth_input(None, "Headset (AirPods Pro Hands-Free)")
    assert not devices.is_bluetooth_input(None, "Microphone Array (Realtek(R) Audio)")
    monkeypatch.setattr(
        devices,
        "list_input_devices",
        lambda: [(0, "Headset (AirPods Hands-Free)", 16000), (1, "Microphone Array (Intel Smart Sound)", 48000)],
    )
    assert devices.builtin_input_name() == "Microphone Array (Intel Smart Sound)"
    assert devices.resolve_input_device("intel smart") == 1


def test_sysaudio_ring_buffer_and_dispatch(monkeypatch):
    cap = BaseSystemAudioCapture(16000, "all")
    cap._push(np.ones(800, dtype=np.float32) * 0.5)
    assert cap.peak_ever == pytest.approx(0.5)
    assert cap.status == "system audio ✓"
    out = cap.take(1000)
    assert len(out) == 1000
    assert np.allclose(out[:800], 0.5)
    assert np.allclose(out[800:], 0.0)

    monkeypatch.setattr(sys, "platform", "win32")
    assert isinstance(make_system_audio(16000), WindowsSystemAudio)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert isinstance(make_system_audio(16000), MacOSSystemAudio)


def test_windows_system_audio_loopback_with_mock_pyaudio(monkeypatch):
    class FakeStream:
        def __init__(self, cb):
            self.cb = cb
            self.active = True

        def start_stream(self):
            stereo = np.array([0.4, 0.2, -0.4, -0.2], dtype=np.float32)
            self.cb(stereo.tobytes(), 2, None, 0)

        def is_active(self):
            return self.active

        def stop_stream(self):
            self.active = False

        def close(self):
            pass

    class FakePyAudio:
        paWASAPI = 13
        paFloat32 = 1
        paContinue = 0

        def get_host_api_info_by_type(self, _t):
            return {"defaultOutputDevice": 0}

        def get_device_info_by_index(self, _i):
            return {"index": 0, "name": "Speakers (Realtek)", "defaultSampleRate": 16000, "maxInputChannels": 2}

        def get_loopback_device_info_generator(self):
            yield {"index": 5, "name": "Speakers (Realtek) [Loopback]", "defaultSampleRate": 16000, "maxInputChannels": 2}

        def open(self, **_kw):
            return FakeStream(_kw["stream_callback"])

        def terminate(self):
            pass

    fake_mod = types.SimpleNamespace(PyAudio=FakePyAudio, paFloat32=1, paContinue=0)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pyaudiowpatch":
            return fake_mod
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    w = WindowsSystemAudio(16000, "all")
    w._open_loopback()
    got = w.take(2)
    assert np.allclose(got, [0.3, -0.3], atol=1e-5)
    assert w.status == "system audio ✓"
    w._close_loopback()


def test_ics_calendar_parsing_tzid_valarm_and_attendees(tmp_path: Path):
    now = datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc)
    ics = tmp_path / "cal.ics"
    ics.write_text(
        "BEGIN:VCALENDAR\r\n"
        "BEGIN:VEVENT\r\n"
        'SUMMARY:Design\\, Sync\r\n'
        "DTSTART;TZID=\"UTC\":20261206T100000\r\n"
        "DTEND;TZID=UTC:20261206T110000\r\n"
        "LOCATION:https://meet.google.com/abc-defg-hij\r\n"
        'ORGANIZER;CN="Doe, Jane":mailto:jane@example.com\r\n'
        'ATTENDEE;CN="Paul Thomas";PARTSTAT=ACCEPTED:mailto:paul@example.com\r\n'
        'ATTENDEE;CN="Shaun Patel";PARTSTAT=ACCEPTED:mailto:shaun@example.com\r\n'
        'ATTENDEE;CN="Declined Bob";PARTSTAT=DECLINED:mailto:bob@example.com\r\n'
        "BEGIN:VALARM\r\n"
        "ACTION:DISPLAY\r\n"
        "SUMMARY:Alarm Summary Must Not Overwrite\r\n"
        "DESCRIPTION:Alarm Desc\r\n"
        "END:VALARM\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n",
        encoding="utf-8",
    )
    events = cal.load_ics_events(ics, now.timestamp() - 3600, now.timestamp() + 7200)
    assert len(events) == 1
    ev = events[0]
    assert ev.title == "Design, Sync"
    assert ev.has_call is True
    names = cal.attendee_names(ev, ["Paul"])
    assert "Shaun" in names
    assert "Bob" not in " ".join(names)
    assert "Paul" not in names

    cancelled = tmp_path / "cancelled.ics"
    cancelled.write_text(
        "BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nSUMMARY:Cancelled\r\nSTATUS:CANCELLED\r\n"
        "DTSTART;TZID=UTC:20261206T100000\r\nDTEND;TZID=UTC:20261206T110000\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n",
        encoding="utf-8",
    )
    assert cal.load_ics_events(cancelled, now.timestamp() - 3600, now.timestamp() + 7200) == []
