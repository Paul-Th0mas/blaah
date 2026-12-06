from __future__ import annotations

import sys
from pathlib import Path

import pytest

from blaah.config import ConfigError, Settings, default_user_config_path, save_user_settings
from blaah.plugins import available, load


def test_config_layering_and_subtables(tmp_path: Path):
    user_cfg = tmp_path / "user.toml"
    user_cfg.write_text(
        '[user]\nnames = "Paul"\n\n[llm]\nprovider = "ollama"\nmodel = "qwen3:4b"\n'
        '[llm.ollama]\nkeep_alive = "30m"\n\n[speakers]\nthreshold = 0.42\n',
        encoding="utf-8",
    )
    settings = Settings.load(user_path=user_cfg)
    assert settings.user.names == ["Paul"]
    assert settings.llm.provider == "ollama"
    assert settings.llm.model == "qwen3:4b"
    assert settings.llm.provider_options()["keep_alive"] == "30m"
    assert settings.speakers.threshold == pytest.approx(0.42)


def test_config_default_threshold_is_none(tmp_path: Path):
    settings = Settings.load(user_path=tmp_path / "missing.toml")
    assert settings.speakers.threshold is None
    assert settings.stt.provider == "auto"


def test_config_flat_stt_model_overrides_subtable(tmp_path: Path):
    user_cfg = tmp_path / "user.toml"
    user_cfg.write_text('[stt]\nprovider = "parakeet_onnx"\nmodel = "/custom/parakeet"\n', encoding="utf-8")
    settings = Settings.load(user_path=user_cfg)
    assert settings.stt.provider_options("parakeet_onnx")["model"] == "/custom/parakeet"


def test_config_invalid_type_raises_config_error(tmp_path: Path):
    bad = tmp_path / "bad.toml"
    bad.write_text("[triggers]\nauto_brief = 123\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        Settings.load(path=bad)


def test_save_user_settings_roundtrip_and_escaping(tmp_path: Path):
    path = tmp_path / "nested" / "config.toml"
    save_user_settings({"user": {"names": ["Paul", "Pauly"]}, "llm": {"model": 'm"1\n2'}}, path=path)
    loaded = Settings.load(user_path=path)
    assert loaded.user.names == ["Paul", "Pauly"]
    assert loaded.llm.model == 'm"1\n2'


def test_default_user_config_path_respects_env_and_os(monkeypatch, tmp_path: Path):
    custom = tmp_path / "custom.toml"
    monkeypatch.setenv("BLAAH_CONFIG", str(custom))
    assert default_user_config_path() == custom

    monkeypatch.delenv("BLAAH_CONFIG", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("blaah.config.user_config_dir", lambda name, appauthor=False: str(tmp_path / "AppData" / name))
    assert default_user_config_path() == tmp_path / "AppData" / "blaah" / "config.toml"


def test_plugin_registry_builtins_and_errors():
    assert {"auto", "parakeet_mlx", "parakeet_onnx"}.issubset(available("blaah.stt"))
    assert "titanet" in available("blaah.voices")
    assert {"lmstudio", "ollama", "openai"}.issubset(available("blaah.llm"))
    with pytest.raises(ConfigError):
        load("blaah.llm", "nonexistent")
    with pytest.raises(ConfigError):
        available("blaah.unknown")
