"""Cross-platform audio input device discovery, Bluetooth detection, and built-in mic selection."""

from __future__ import annotations

import ctypes
import sys

_coreaudio = None
_corefoundation = None


class _PropertyAddress(ctypes.Structure):
    _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32)]


def _fourcc(code: str) -> int:
    return int.from_bytes(code.encode("ascii"), "big")


def _sd():
    import sounddevice as sd

    return sd


def _ca():
    global _coreaudio
    if _coreaudio is None:
        _coreaudio = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        for fn in ("AudioObjectGetPropertyData", "AudioObjectGetPropertyDataSize"):
            getattr(_coreaudio, fn).restype = ctypes.c_int32
        _coreaudio.AudioObjectGetPropertyData.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(_PropertyAddress),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        _coreaudio.AudioObjectGetPropertyDataSize.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(_PropertyAddress),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
    return _coreaudio


def _cf():
    global _corefoundation
    if _corefoundation is None:
        _corefoundation = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        _corefoundation.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        _corefoundation.CFStringGetCString.restype = ctypes.c_bool
        _corefoundation.CFRelease.argtypes = [ctypes.c_void_p]
        _corefoundation.CFRelease.restype = None
    return _corefoundation


def _get_u32(obj: int, selector: str, scope: str = "glob") -> int | None:
    address = _PropertyAddress(_fourcc(selector), _fourcc(scope), 0)
    value, size = ctypes.c_uint32(0), ctypes.c_uint32(4)
    status = _ca().AudioObjectGetPropertyData(obj, ctypes.byref(address), 0, None, ctypes.byref(size), ctypes.byref(value))
    return value.value if status == 0 else None


def _ca_device_name(device_id: int) -> str:
    address = _PropertyAddress(_fourcc("lnam"), _fourcc("glob"), 0)
    ref, size = ctypes.c_void_p(), ctypes.c_uint32(ctypes.sizeof(ctypes.c_void_p))
    if _ca().AudioObjectGetPropertyData(device_id, ctypes.byref(address), 0, None, ctypes.byref(size), ctypes.byref(ref)) != 0 or not ref.value:
        return ""
    buf = ctypes.create_string_buffer(256)
    ok = _cf().CFStringGetCString(ref, buf, 256, 0x08000100)  # UTF-8
    _cf().CFRelease(ref)
    return buf.value.decode("utf-8", "replace") if ok else ""


def _ca_transport(device_id: int | None) -> str:
    if device_id is None:
        return ""
    try:
        t = _get_u32(device_id, "tran")
        return t.to_bytes(4, "big").decode("ascii", "replace") if t else ""
    except OSError:
        return ""


def _ca_default_input_id() -> int | None:
    try:
        return _get_u32(1, "dIn ")
    except OSError:
        return None


def _ca_builtin_input_name() -> str | None:
    try:
        address = _PropertyAddress(_fourcc("dev#"), _fourcc("glob"), 0)
        size = ctypes.c_uint32(0)
        if _ca().AudioObjectGetPropertyDataSize(1, ctypes.byref(address), 0, None, ctypes.byref(size)) != 0:
            return None
        ids = (ctypes.c_uint32 * (size.value // 4))()
        if _ca().AudioObjectGetPropertyData(1, ctypes.byref(address), 0, None, ctypes.byref(size), ctypes.byref(ids)) != 0:
            return None
        for dev in ids:
            streams = _PropertyAddress(_fourcc("stm#"), _fourcc("inpt"), 0)
            n = ctypes.c_uint32(0)
            has_input = _ca().AudioObjectGetPropertyDataSize(dev, ctypes.byref(streams), 0, None, ctypes.byref(n)) == 0 and n.value > 0
            if has_input and _ca_transport(dev) == "bltn":
                return _ca_device_name(dev) or None
    except OSError:
        return None
    return None


def _win_default_input_name() -> str | None:
    """Query live default Windows input device via WinMM without touching PortAudio state."""
    try:
        winmm = ctypes.windll.winmm

        class _WAVEINCAPSW(ctypes.Structure):
            _fields_ = [
                ("wMid", ctypes.c_uint16),
                ("wPid", ctypes.c_uint16),
                ("vDriverVersion", ctypes.c_uint32),
                ("szPname", ctypes.c_wchar * 32),
                ("dwFormats", ctypes.c_uint32),
                ("wChannels", ctypes.c_uint16),
                ("wReserved1", ctypes.c_uint16),
            ]

        caps = _WAVEINCAPSW()
        wave_mapper = 0xFFFFFFFF
        if winmm.waveInGetDevCapsW(wave_mapper, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
            return caps.szPname or None
    except Exception:
        return None
    return None


_BT_KEYWORDS = ("hands-free", "headset", "bluetooth", "airpods", "buds", "bthhfenum", "hfp", "wf-1000", "wh-1000", "bose qc")
_BUILTIN_KEYWORDS = ("microphone array", "internal microphone", "built-in", "macbook", "realtek", "intel smart sound")


def list_input_devices() -> list[tuple[int, str, int]]:
    """(index, name, default_samplerate) for every device with an input channel."""
    sd = _sd()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append((i, str(d["name"]), int(d["default_samplerate"])))
    return out


def resolve_input_device(name_substring: str) -> int | None:
    """Pick the first input device whose name contains the substring; None = system default."""
    if not name_substring:
        return None
    wanted = name_substring.lower()
    for idx, name, _ in list_input_devices():
        if wanted in name.lower():
            return idx
    raise ValueError(
        f"No input device matching {name_substring!r}. Available: "
        + ", ".join(name for _, name, _ in list_input_devices())
    )


def default_input_id() -> str | int | None:
    """Identifier of the current default input device (tracks OS default switches)."""
    if sys.platform == "darwin":
        return _ca_default_input_id()
    if sys.platform == "win32":
        live = _win_default_input_name()
        if live:
            return live
    try:
        info = _sd().query_devices(kind="input")
        return str(info.get("name", "")) or None
    except Exception:
        return None


def default_input_name(dev_id: str | int | None = None) -> str:
    if sys.platform == "darwin" and isinstance(dev_id, int):
        return _ca_device_name(dev_id)
    if isinstance(dev_id, str) and dev_id:
        return dev_id
    try:
        return str(_sd().query_devices(kind="input").get("name", ""))
    except Exception:
        return ""


def is_bluetooth_input(dev_id: str | int | None, name: str = "") -> bool:
    if sys.platform == "darwin" and isinstance(dev_id, int):
        if _ca_transport(dev_id) == "blue":
            return True
    low = (name or default_input_name(dev_id)).lower()
    return any(kw in low for kw in _BT_KEYWORDS)


def builtin_input_name() -> str | None:
    """Name of the built-in microphone, if present."""
    if sys.platform == "darwin":
        return _ca_builtin_input_name()
    for _, name, _ in list_input_devices():
        low = name.lower()
        if any(kw in low for kw in _BUILTIN_KEYWORDS) and not any(bt in low for bt in _BT_KEYWORDS):
            return name
    return None
