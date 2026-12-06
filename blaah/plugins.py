"""Unified plugin registry for Blaah's three model roles: STT, voices, and LLM."""

from __future__ import annotations

import importlib
from importlib.metadata import entry_points
from typing import Any

from .config import ConfigError

GROUPS: dict[str, dict[str, str]] = {
    "blaah.stt": {
        "auto": "blaah.stt.auto:AutoSpeechModel",
        "parakeet_mlx": "blaah.stt.parakeet_mlx:ParakeetMLXModel",
        "parakeet_onnx": "blaah.stt.parakeet_onnx:ParakeetONNXModel",
    },
    "blaah.voices": {
        "titanet": "blaah.voices.titanet:TitaNetVoiceModel",
    },
    "blaah.llm": {
        "lmstudio": "blaah.llm.lmstudio:LMStudioProvider",
        "ollama": "blaah.llm.ollama:OllamaProvider",
        "openai": "blaah.llm.openai_compat:OpenAICompatProvider",
    },
}


def available(group: str) -> dict[str, str]:
    """Return {provider_name: 'module:Class'} for built-ins plus installed entry points.

    Built-in providers win on name collisions.
    """
    builtins = GROUPS.get(group)
    if builtins is None:
        raise ConfigError(f"unknown plugin group {group!r}")
    found: dict[str, str] = {}
    for ep in entry_points(group=group):
        found.setdefault(ep.name, ep.value)
    found.update(builtins)
    return found


def load(group: str, name: str, *args: Any, **kwargs: Any) -> Any:
    """Instantiate a plugin class by role group and provider name."""
    providers = available(group)
    target = providers.get(name)
    if target is None:
        choices = ", ".join(sorted(providers)) or "(none)"
        raise ConfigError(f"unknown {group} provider {name!r}; available: {choices}")
    module_name, _, attr = target.partition(":")
    if not module_name or not attr:
        raise ConfigError(f"invalid plugin entry {target!r} for {name!r}")
    mod = importlib.import_module(module_name)
    cls = getattr(mod, attr)
    return cls(*args, **kwargs)
