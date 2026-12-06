# Blaah

*Survive the blabber — cross-platform local meeting assistant for **macOS** and **Windows**.*

Long meetings are mostly blah blah blah — and somewhere in the middle of it your attention
drifts. Then suddenly your name is called, everyone's looking at you, and you have no idea
what was just asked.

**Blaah quietly listens along on your laptop.** The moment your name is called (or when you
press `b`), it gathers the running notes and last few minutes of transcript and streams a
concise brief of what was asked and what you can say. Everything stays local: speech-to-text,
speaker voiceprints, and your local LLM (`LM Studio`, `Ollama`, or any OpenAI-compatible
local server).

## Platform Support

| Component | macOS (Apple Silicon) | macOS (Intel) | Windows 10 / 11 |
|---|---|---|---|
| **UI & CLI** | Textual TUI + CLI | Textual TUI + CLI | Textual TUI + CLI (Windows Terminal) |
| **Speech-to-Text** | `parakeet_mlx` (GPU) or `parakeet_onnx` | `parakeet_onnx` (sherpa-onnx) | `parakeet_onnx` (sherpa-onnx) |
| **Speaker Voiceprints** | TitaNet-small (CPU ONNX) | TitaNet-small (CPU ONNX) | TitaNet-small (CPU ONNX) |
| **System Audio Capture** | Native CoreAudio tap (macOS 14.2+) | Native CoreAudio tap (macOS 14.2+) | WASAPI Loopback (`pyaudiowpatch`) |
| **Desktop Notifications** | macOS Notification Center | macOS Notification Center | Windows Toast |
| **Calendar Prefill** | Calendar.app (EventKit) or `.ics` | Calendar.app (EventKit) or `.ics` | Classic Outlook COM or `.ics` |
| **Local LLMs** | LM Studio, Ollama, OpenAI-compat | LM Studio, Ollama, OpenAI-compat | LM Studio, Ollama, OpenAI-compat |

## Quickstart

### Prerequisites
- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- One local LLM runner:
  - [LM Studio](https://lmstudio.ai) (default, with `qwen/qwen3.5-4b`), **or**
  - [Ollama](https://ollama.com) (`[llm] provider = "ollama"`), **or**
  - Any OpenAI-compatible local server (`llama.cpp`, `vLLM`, `[llm] provider = "openai"`).
- **macOS only** (for system audio + calendar): Xcode Command Line Tools (`xcode-select --install`).

### Install & Run

```bash
cd blaah
uv sync
uv run blaah doctor    # verify platform, plugins, and audio devices
uv run blaah setup     # set your name, LLM provider, and model
uv run blaah           # start listening!
```

On Windows PowerShell:
```powershell
cd blaah
uv sync
uv run blaah doctor
uv run blaah setup
uv run blaah
```

First run automatically caches the speech and voice models into your OS cache folder
(`~/Library/Caches/blaah/models` on macOS, `%LOCALAPPDATA%\blaah\Cache\models` on Windows).

## Keys Inside the TUI

| Key | Action |
|---|---|
| `b` | Brief me now |
| `n` | Refresh the running notes now |
| `p` | Pause / resume the microphone |
| `w` | Who's who — name a voice by hand |
| `a` | Edit who's in the meeting |
| `m` | Switch the LLM model |
| `r` | New meeting — save or delete current one first |
| `q` | Wrap up, write `summary.md`, and quit |

## CLI Commands

```bash
uv run blaah --title "Weekly sync"
uv run blaah list
uv run blaah show 2026-12-06
uv run blaah ask "what did we decide on pricing?" --meeting 2026-12-06
uv run blaah summarize --meeting 2026-12-06
uv run blaah enroll
uv run blaah relabel --people "Shaun, Gavin" --meeting 2026-12-06
uv run blaah name S2 Shaun --meeting 2026-12-06
uv run blaah calendar
uv run blaah --list-devices
uv run blaah --file recording.wav --fast
```

## Configuration

- Shared defaults live in [`config.toml`](config.toml).
- Personal overrides live in `~/.config/blaah/config.toml` (macOS/POSIX) or
  `%LOCALAPPDATA%\blaah\config.toml` (Windows), or `$BLAAH_CONFIG`.

### Using Ollama instead of LM Studio

```toml
[llm]
provider = "ollama"
model = "qwen3:4b"
```

### Using a local `.ics` calendar file (Windows & macOS)

```toml
[calendar]
enabled = true
ics_path = "/path/to/calendar.ics"
```

## Plugin Architecture

Blaah exposes three `entry_points` groups in `pyproject.toml`:
- `blaah.stt` — custom `SpeechModel` plugins (`auto`, `parakeet_mlx`, `parakeet_onnx`)
- `blaah.voices` — custom `VoiceModel` plugins (`titanet`)
- `blaah.llm` — custom `LLMProvider` plugins (`lmstudio`, `ollama`, `openai`)

## Development & Tests

```bash
uv sync --group dev
uv run pytest -v
```
