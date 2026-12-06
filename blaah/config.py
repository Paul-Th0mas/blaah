from __future__ import annotations

import json
import os
import sys
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from platformdirs import user_cache_dir, user_config_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"
_UNSET = object()


class ConfigError(ValueError):
    """A config file that can't be read, or a value of the wrong kind."""


def default_user_config_path() -> Path:
    """Personal config path: BLAAH_CONFIG override, ~/.config/blaah on POSIX, AppData on Windows."""
    override = os.environ.get("BLAAH_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        return Path(user_config_dir("blaah", appauthor=False)) / "config.toml"
    return Path("~/.config/blaah/config.toml").expanduser()


USER_CONFIG_PATH = default_user_config_path()


@dataclass
class UserCfg:
    names: list[str] = field(default_factory=list)


@dataclass
class AudioCfg:
    input_device: str = ""
    system_audio: str = "all"
    system_gain: float = 1.0
    mic_gain: float = 1.0
    prefer_builtin_mic: bool = True
    sample_rate: int = 16000
    chunk_seconds: float = 2.0


@dataclass
class SttCfg:
    provider: str = "auto"
    model: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def provider_options(self, name: str) -> dict[str, Any]:
        """Options for a specific STT backend (sub-table merged with flat fallback/override keys)."""
        opts: dict[str, Any] = {}
        for k, v in self.extra.items():
            if not isinstance(v, dict):
                opts[k] = v
        sub = self.extra.get(name)
        if isinstance(sub, dict):
            opts.update(sub)
        if self.model:
            opts["model"] = self.model
        return opts


@dataclass
class LlmCfg:
    provider: str = "lmstudio"
    model: str = "qwen/qwen3.5-4b"
    temperature: float = 0.2
    max_notes_tokens: int = 700
    max_brief_tokens: int = 350
    extra: dict[str, Any] = field(default_factory=dict)

    def provider_options(self, name: str | None = None) -> dict[str, Any]:
        """Options for a specific LLM backend (sub-table merged over flat fallback keys)."""
        target = name or self.provider
        opts: dict[str, Any] = {}
        for k, v in self.extra.items():
            if not isinstance(v, dict):
                opts[k] = v
        sub = self.extra.get(target)
        if isinstance(sub, dict):
            opts.update(sub)
        return opts


@dataclass
class TrackerCfg:
    interval_seconds: float = 45.0
    min_new_words: int = 40
    recent_window_seconds: float = 180.0


@dataclass
class TriggerCfg:
    name_cooldown_seconds: float = 30.0
    notify: bool = True
    auto_brief: bool = True
    question_wait_seconds: float = 4.0


@dataclass
class SpeakersCfg:
    enabled: bool = True
    provider: str = "titanet"
    threshold: float | None = None
    remember_voices: bool = False
    people: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def provider_options(self, name: str | None = None) -> dict[str, Any]:
        target = name or self.provider
        opts: dict[str, Any] = {}
        for k, v in self.extra.items():
            if not isinstance(v, dict):
                opts[k] = v
        sub = self.extra.get(target)
        if isinstance(sub, dict):
            opts.update(sub)
        return opts


@dataclass
class CalendarCfg:
    enabled: bool = True
    ics_path: str = ""


@dataclass
class StorageCfg:
    meetings_dir: str = "meetings"
    models_dir: str = ""


@dataclass
class Settings:
    user: UserCfg = field(default_factory=UserCfg)
    audio: AudioCfg = field(default_factory=AudioCfg)
    stt: SttCfg = field(default_factory=SttCfg)
    llm: LlmCfg = field(default_factory=LlmCfg)
    tracker: TrackerCfg = field(default_factory=TrackerCfg)
    triggers: TriggerCfg = field(default_factory=TriggerCfg)
    speakers: SpeakersCfg = field(default_factory=SpeakersCfg)
    storage: StorageCfg = field(default_factory=StorageCfg)
    calendar: CalendarCfg = field(default_factory=CalendarCfg)
    path: Path | None = None

    @classmethod
    def load(cls, path: Path | None = None, user_path: Any = _UNSET) -> "Settings":
        """Defaults -> shared config.toml -> personal config.

        Passing an explicit `path` loads only that file. Passing `user_path=None` skips
        the personal config file.
        """
        resolved_user = default_user_config_path() if user_path is _UNSET else user_path
        if path is not None:
            files = [path]
        else:
            files = [DEFAULT_CONFIG_PATH] + ([resolved_user] if resolved_user else [])
        settings = cls(path=path or DEFAULT_CONFIG_PATH)
        for file in files:
            try:
                exists = file.exists()
            except OSError:
                if path is None and file == resolved_user:
                    continue
                raise ConfigError(f"cannot access {file}") from None
            try:
                data: dict[str, Any] = tomllib.loads(file.read_text(encoding="utf-8")) if exists else {}
            except (tomllib.TOMLDecodeError, OSError) as e:
                raise ConfigError(f"{file}: {e}") from None
            for f in fields(cls):
                if f.name != "path" and isinstance(data.get(f.name), dict):
                    _overlay(getattr(settings, f.name), data[f.name], f"{file.name} [{f.name}]")
        return settings

    @property
    def meetings_dir(self) -> Path:
        p = Path(self.storage.meetings_dir).expanduser()
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def models_dir(self) -> Path:
        raw = self.storage.models_dir.strip()
        if raw:
            p = Path(raw).expanduser()
            return p if p.is_absolute() else PROJECT_ROOT / p
        return Path(user_cache_dir("blaah", appauthor=False)) / "models"


_OPTIONAL_FLOAT_FIELDS = {"threshold"}


def _overlay(section: Any, raw: dict[str, Any], where: str) -> None:
    defaults = {f.name: getattr(section, f.name) for f in fields(section) if f.name != "extra"}
    for key, value in raw.items():
        if key in defaults:
            if defaults[key] is None and key in _OPTIONAL_FLOAT_FIELDS:
                setattr(section, key, _checked(value, 0.0, f"{where} {key}"))
            else:
                setattr(section, key, _checked(value, defaults[key], f"{where} {key}"))
        elif hasattr(section, "extra"):
            if isinstance(value, dict) and isinstance(section.extra.get(key), dict):
                merged = dict(section.extra[key])
                merged.update(value)
                section.extra[key] = merged
            else:
                section.extra[key] = value


def _checked(value: Any, default: Any, name: str) -> Any:
    if isinstance(default, bool):
        ok, kind = isinstance(value, bool), "true or false"
    elif isinstance(default, list):
        value = [value] if isinstance(value, str) else value
        ok, kind = isinstance(value, list) and all(isinstance(v, str) for v in value), 'a list of names, e.g. ["Paul"]'
    elif isinstance(default, (int, float)):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        kind = "a number"
        if ok and isinstance(default, float):
            value = float(value)
        elif ok and not isinstance(value, int):
            ok, kind = False, "a whole number"
    else:
        ok, kind = isinstance(value, str), "text in quotes"
    if not ok:
        raise ConfigError(f"{name} should be {kind}, got {value!r}")
    return value


def save_user_settings(updates: dict[str, dict[str, Any]], path: Path | None = None) -> Path:
    """Merge {section: {key: value}} into the personal config file and write it as UTF-8 TOML."""
    target = path or default_user_config_path()
    try:
        data: dict[str, dict[str, Any]] = tomllib.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{target}: {e}") from None
    for section, values in updates.items():
        sec = data.setdefault(section, {})
        for k, v in values.items():
            if isinstance(v, dict) and isinstance(sec.get(k), dict):
                sec[k].update(v)
            else:
                sec[k] = v
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Personal Blaah settings — overrides config.toml. Written by `blaah setup` / `blaah models use`.\n"]
    for section, values in data.items():
        scalars = {k: v for k, v in values.items() if not isinstance(v, dict)}
        subtables = {k: v for k, v in values.items() if isinstance(v, dict)}
        if scalars or not subtables:
            lines.append(f"\n[{section}]\n")
            lines += [f"{key} = {_toml_value(value)}\n" for key, value in scalars.items()]
        for sub_name, sub_vals in subtables.items():
            lines.append(f"\n[{section}.{sub_name}]\n")
            lines += [f"{key} = {_toml_value(value)}\n" for key, value in sub_vals.items()]
    target.write_text("".join(lines), encoding="utf-8")
    return target


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        escaped = (
            value.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )
        return '"' + escaped + '"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(str(k))} = {_toml_value(v)}" for k, v in value.items()) + "}"
    raise TypeError(f"can't write {type(value).__name__} to TOML")
