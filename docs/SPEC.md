# Blaah — Cross-Platform Specification

*Survive the blabber — locally, on macOS and Windows.*

## 1. Purpose & Core Principle

Blaah is a 100% local-first AI meeting assistant. It listens to your microphone and system audio (remote call participants), transcribes speech in real time, identifies speakers by voiceprint and conversational cues, maintains compact running notes, and—when your name is called (or when you press `b`)—immediately generates a concise brief telling you what was asked and what you can say. At the end of the meeting it writes a verified wrap-up summary (`summary.md`), and afterwards you can query any past meeting with `blaah ask`.

### Invariants
1. **Everything stays on-device / local**: Speech-to-text and voiceprints run in-process; LLM calls go only to a configured local provider (`lmstudio`, `ollama`, or `openai`-compatible local endpoint).
2. **macOS + Windows parity**: All features (mic + system audio capture, streaming/live STT, speaker ID, local LLMs, notifications, file locking, TUI, CLI) work natively on both **macOS** (Apple Silicon & Intel) and **Windows** (10/11).
3. **Standalone rewrite**: Lives entirely in `/Users/paul-to/projects/blaah`; never modifies `/Users/paul-to/projects/meeting-assistant`.

---

## 2. Package Layout

```
blaah/
  __init__.py        # __version__
  __main__.py        # python -m blaah -> cli.main()
  config.py          # Layered TOML settings, sub-table + flat compat, platformdirs paths
  plugins.py         # Entry-point registry for blaah.stt, blaah.voices, blaah.llm
  cli.py             # CLI commands & flags
  platform/
    __init__.py      # is_macos(), is_windows(), is_apple_silicon()
    filelock.py      # Cross-platform SessionLock (.active.lock via fcntl / msvcrt)
    notify.py        # macOS osascript banner / Windows WinRT PowerShell toast
    devices.py       # Input device listing, Bluetooth headset detection, built-in mic lookup
    sysaudio.py      # MacOSSystemAudio (Swift CoreAudio tap) + WindowsSystemAudio (WASAPI loopback)
    calendar.py      # RFC 5545 .ics parser + macOS EventKit + Windows Outlook COM
  audio/
    __init__.py
    capture.py       # MicCapture, MixedCapture, FileCapture, make_capture
  stt/
    __init__.py
    base.py          # SpeechModel, SpeechStream, FinalPiece, Update, SpeechCapabilities
    parakeet_mlx.py  # Apple Silicon MLX Parakeet backend (lazy-imported)
    parakeet_onnx.py # Cross-platform sherpa-onnx Parakeet TDT 0.6B v3 int8 backend
    auto.py          # Selects parakeet_mlx on Apple Silicon if installed, else parakeet_onnx
  voices/
    __init__.py
    base.py          # VoiceModel, VoiceTuning
    titanet.py       # TitaNet-small via sherpa-onnx (lazy-imported, auto-downloaded)
    tracker.py       # SpeakerTracker, cues, attendee matching, voiceprint storage
  llm/
    __init__.py
    base.py          # LLMProvider, LLMError, ServerUnavailable, SetupError, ModelInfo, LLMResult, ThinkTagFilter
    lmstudio.py      # LM Studio native /api/v1/chat + cross-platform lms CLI
    ollama.py        # Ollama native /api/chat, /api/tags, /api/pull
    openai_compat.py # OpenAI-compatible /v1/chat/completions (llama.cpp, vLLM, etc.)
  core/
    __init__.py
    transcript.py    # Segment, thread-safe TranscriptStore (transcript.jsonl + transcript.md)
    meeting.py       # MeetingRecord, SessionLock lifecycle, prune_empty, folder rename
    transcriber.py   # Model-agnostic Transcriber thread: batching, 120 s audio ring, sentence split
    triggers.py      # NameDetector (exact + fuzzy + intro suppression + cooldown)
    tracker.py       # Background running-notes Tracker (yields to briefs, defers when STT behind)
    brief.py         # brief_stream + question_excerpt (question mode & manual recap mode)
    summary.py       # Chunked write_summary + quote-verified commitment checks
    ask.py           # Past-meeting Q&A + keyword relevant_excerpt
    naming.py        # Post-meeting load_naming / save_naming / describe
    session.py       # UI-agnostic Session orchestrator
  ui/
    __init__.py
    app.py           # Textual MeetingApp + modals
helpers/macos/
  audiotap/          # Swift CoreAudio process tap helper (macOS 14.2+)
  calendar/          # Swift EventKit helper (macOS)
```

---

## 3. Public Agreements, Constructors & Schemas

### 3.1 Plugin Registry (`blaah/plugins.py`)
- Groups:
  - `blaah.stt`: `"auto"`, `"parakeet_mlx"`, `"parakeet_onnx"`.
  - `blaah.voices`: `"titanet"`.
  - `blaah.llm`: `"lmstudio"`, `"ollama"`, `"openai"`.
- `available(group) -> dict[str, str]`, `load(group, name, *args, **kwargs)`.
- Built-in providers override colliding third-party entry points. Unknown provider names raise `ConfigError`.

### 3.2 Audio Capture (`blaah/audio/capture.py`)
All capture classes expose:
- `sample_rate: int`, `chunk_frames: int`, `chunks: queue.Queue[np.ndarray]` (bounded `maxsize=300`, mono `float32`), `level: float`, `paused: bool`, `dropped: int`, `device_name: str`, `on_switch: Callable[[str], None]`, `start() -> None`, `stop() -> None`.
- `MicCapture(cfg: AudioCfg)`:
  - Captures mono float32 at `cfg.sample_rate` (16,000 Hz) in `chunk_seconds` blocks (auto-resampling via `soxr` if the device rejects 16 kHz).
  - If `cfg.prefer_builtin_mic` and default device is Bluetooth (`devices.is_bluetooth_input`), selects `devices.builtin_input_name()`.
  - Background watchdog (`WATCH_SECONDS = 1.0`) reopens Stream when OS default input changes (`devices.default_input_id()`), stream stalls (`> max(3.0, 2.5 * chunk_seconds)`), or a followed Bluetooth mic stays below `DEAD_PEAK = 0.005` for `DEAD_SECONDS = 15.0`.
- `MixedCapture(cfg: AudioCfg)`:
  - Subclass of `MicCapture` owning `self.system = make_system_audio(cfg.sample_rate, cfg.system_audio)`.
  - `start()` starts `self.system` before `super().start()`.
  - `_mix(mono)` pulls `self.system.take(len(mono))`, applies `mic_gain` / `system_gain`, records 100 ms `(mic_rms, sys_rms)` blocks (up to 5 min history), and returns `np.clip(mic + system, -1.0, 1.0)`.
  - `levels(t0, t1) -> tuple[float, float] | None` and `source_hint(t0, t1) -> "me" | "others" | None`.
- `FileCapture(path: str | Path, cfg: AudioCfg, realtime: bool = True)`:
  - Reads audio via `soundfile`, downmixes to mono, resamples to `cfg.sample_rate`, feeds chunks (`realtime` paced or fast), sets `finished: threading.Event`, then feeds silence until `stop()`.
- `make_capture(cfg: AudioCfg) -> MicCapture`: returns `MixedCapture(cfg)` when `cfg.system_audio.strip()` is non-empty, else `MicCapture(cfg)`.

### 3.3 Speech-to-Text (`blaah/stt/`)
Pipeline sample rate is fixed at **16,000 Hz mono `float32`**.
```python
@dataclass
class FinalPiece:
    text: str        # carries its own leading space when sub-word/token-based
    start: float     # stream seconds, accurate within ±1 s
    duration: float

@dataclass
class Update:
    final: list[FinalPiece]
    draft: str = ""

@dataclass(frozen=True)
class SpeechCapabilities:
    punctuates: bool
    cased: bool
    has_drafts: bool

class SpeechStream(Protocol):
    def add(self, audio: np.ndarray, want_draft: bool) -> Update: ...
    def flush(self) -> Update: ...
    def close(self) -> None: ...

class SpeechModel(Protocol):
    name: str
    finalize_lag_seconds: float
    capabilities: SpeechCapabilities
    def load(self, on_status: Callable[[str], None]) -> None: ...
    def open_stream(self) -> SpeechStream: ...
```
Constructors accept `(cfg: SttCfg, models_dir: Path | None = None)`:
- **`ParakeetMLXModel`** (`parakeet_mlx.py`):
  - Reads `cfg.provider_options("parakeet_mlx")`: `model` (default `"mlx-community/parakeet-tdt-0.6b-v3"`), `left_context` (256), `right_context` (256).
  - Lazy-imports `mlx.core` and `parakeet_mlx` inside `load()`. Uses `FrameClock` for accurate token timestamps and skips draft decode when `want_draft=False`.
  - `flush()` feeds internal silence (`finalize_lag + 2 s`) + stall silence to commit pending tokens.
- **`ParakeetONNXModel`** (`parakeet_onnx.py`):
  - Reads `cfg.provider_options("parakeet_onnx")`: `model` (default `"sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"`), `onnx_provider` (`"cpu"`), `num_threads` (`4`), `silence_seconds` (`0.7`), `max_utterance_seconds` (`14.0`), `vad_threshold` (`0.008`).
  - Auto-downloads `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2` atomically into `models_dir` and extracts `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`.
  - Lazy-imports `sherpa_onnx` inside `load()`, creating `OfflineRecognizer.from_transducer(..., model_type="nemo_transducer", decoding_method="greedy_search")`. Accepts optional `recognizer_factory` for unit tests.
  - `ParakeetONNXStream.add(audio, want_draft)` slices incoming audio into sub-frames (0.2 s) so even a 30 s catch-up batch splits cleanly into multiple utterances when trailing silence `>= silence_seconds` or utterance duration `>= max_utterance_seconds`.
  - On utterance completion, decodes the buffered speech, maps `tokens` + `timestamps` + `durations` into `FinalPiece` anchored to `utterance_start`, clears the buffer, and appends to `Update.final`.
  - If active speech remains buffered and `want_draft=True`, runs one draft decode on the buffered utterance and returns it as `Update.draft`.
  - `flush()` decodes any remaining buffered speech as `Update.final`.
- **`AutoSpeechModel`** (`auto.py`):
  - On Apple Silicon (`is_apple_silicon()`) when `importlib.util.find_spec("parakeet_mlx")` is present, delegates to `ParakeetMLXModel`; otherwise delegates to `ParakeetONNXModel`.

### 3.4 Voice Identification (`blaah/voices/`)
```python
@dataclass(frozen=True)
class VoiceTuning:
    threshold: float = 0.35
    merge_similarity: float = 0.60
    print_match: float = 0.50
    short_margin: float = 0.10
    found_seconds: float = 2.0
    min_embed_seconds: float = 0.5

class VoiceModel(Protocol):
    name: str
    model_id: str
    tuning: VoiceTuning
    def load(self, on_status: Callable[[str], None]) -> None: ...
    def embed(self, audio: np.ndarray) -> np.ndarray: ...
```
- **`TitaNetVoiceModel(cfg: SpeakersCfg, models_dir: Path | None = None)`** (`titanet.py`):
  - Lazy-imports `sherpa_onnx` inside `load()`.
  - Reads `cfg.provider_options("titanet")`: `model` (`"nemo_en_titanet_small.onnx"`), `num_threads` (`2`).
  - Downloads `https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx` atomically into `models_dir` if not already present (supports relative/absolute paths).
  - `embed(audio)` accepts 16 kHz mono float32 and returns L2-normalized float32 vector.
- **`SpeakerTracker`** (`tracker.py`):
  - `SpeakerTracker(cfg: SpeakersCfg, user_names: list[str], voice_model: VoiceModel | None = None, tuning: VoiceTuning | None = None, voiceprints: dict[str, np.ndarray] | None = None, sample_rate: int = 16000, on_change: Callable[[dict[str, str]], None] = ...)`.
  - Effective threshold = `cfg.threshold` if not `None` else `tuning.threshold`.
  - Public methods: `set_user_names(names)`, `set_attendees(names)`, `set_name(vid, name)`, `assign(audio, text, source=None) -> str`, `display(vid) -> str`, `resolve(vid) -> str`, `counts() -> tuple[int, int]`, `voice_summary()`, `snapshot()`, `named_prints()`, `from_meeting(...)`.
  - Cue regexes (`self`, `address`, `thanks`, `negative`), sound-alike `attendee_match()`, voice merging (`merge_similarity`), and `source_hint` (`me`/`others`) evidence.
  - Voiceprints saved under `<meetings_dir>/_voices/<url_encoded_name>.npy` (flat folder for TitaNet; `<meetings_dir>/_voices/<model_id>/` for custom models).

### 3.5 Language Model Providers (`blaah/llm/`)
```python
class LLMError(RuntimeError): ...
class ServerUnavailable(LLMError): ...
class SetupError(LLMError):
    def __init__(self, message: str, status: int | None = None): ...

@dataclass(frozen=True)
class ModelInfo:
    key: str
    name: str
    size_gb: float
    loaded: bool
    params: str = ""

@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_per_second: float = 0.0
    ttft: float = 0.0
```
- `ThinkTagFilter`: methods `feed(chunk: str) -> str` and `flush() -> str` (strips `<think>...</think>` across arbitrary chunk boundaries and discards unclosed `<think>` tail).
- `make_opener()` returns a proxy-free `urllib.request.OpenerDirector` (`ProxyHandler({})`).
- Constructors accept `(cfg: LlmCfg)` and read options via `cfg.provider_options(name)`:
  - **`LMStudioProvider`** (`lmstudio.py`): native `/api/v1/models` and `/api/v1/chat` (`reasoning="off"` when supported), `auto_load`, `unload_others`, `context_length`, `parallel`, `pick_fallback`, cross-platform `lms` CLI search (`PATH`, `~/.lmstudio/bin/lms`, `%USERPROFILE%\.lmstudio\bin\lms.exe`).
  - **`OllamaProvider`** (`ollama.py`): native `/api/tags`, `/api/pull` (NDJSON progress), `/api/chat` (`think: false`, `options: {num_ctx, temperature, num_predict}`, `keep_alive`), `ThinkTagFilter`, computes `tokens_per_second` & `time_to_first_token_seconds` into `last_stats`.
  - **`OpenAICompatProvider`** (`openai_compat.py`): `/v1/models`, `/v1/chat/completions` (`stream=True` SSE + `stream=False`), `chat_template_kwargs: {"enable_thinking": false}`, optional `api_key` (config or `BLAAH_API_KEY`), `ThinkTagFilter`, client-side `last_stats`. `download()` raises `LLMError("models are managed by the server")`.

### 3.6 Core Meeting Pipeline & Disk Schemas (`blaah/core/`)
- **Meeting folder** (`<meetings_dir>/YYYY-MM-DD_HHMMSS[_slug]/`):
  - `meeting.json`: `{"title", "started", "ended", "words", "segments", "stt_provider", "stt_model", "llm_provider", "llm_model", "attendees"}`.
  - `transcript.jsonl`: one JSON line per `Segment(start, end, text, speaker, source, levels)`.
  - `transcript.md`: `[HH:MM:SS] Name: text` (rewritten on speaker name changes).
  - `notes.md`: latest running notes.
  - `briefs.md`: timestamped log of generated briefs.
  - `summary.md`: final wrap-up (`# Title`, `**TL;DR:**`, `## Decisions`, `## Action items`, `## Raised, no owner`, `## Open questions`, `## Topics covered`).
  - `speakers.json`: voice clusters, names, `manual` flag, `seconds`, `sentences`, `evidence`, `_merged`, `_attendees`.
- **`NameDetector`** (`triggers.py`):
  - `NameDetector(names: list[str], cooldown_seconds: float)`.
  - `check(text: str, now: float | None = None) -> str | None`, `count(text: str) -> int`, `last_fired: float` (recorded in monotonic/wall-aligned epoch seconds).
  - Live trigger resets `_live_hits = 0` whenever `live` clears or drops below `_live_hits` (e.g., after a sentence finalizes).
  - Finalized segment check triggers only if `seg.end` is within recent speech AND `detector.last_fired < seg.start - 1.0` (both `seg.start` and `last_fired` in epoch seconds!).
- **Single-slot LLM serialization & yield** (`session.py` + `tracker.py`):
  - `Session` owns an `_llm_lock = threading.Lock()` shared between `Tracker` and `brief()`.
  - `Tracker.update()` acquires `_llm_lock` non-blocking (or blocking if `force=True`); while streaming, if `yield_to_brief.is_set()`, closes the stream generator, releases `_llm_lock` in `finally`, and returns `False` so `brief()` acquires `_llm_lock` cleanly without colliding on single-slot local servers.
- **Shutdown & rename sequence** (`Session.wrap_up()` + `MeetingRecord.finish()`):
  1. `self._closed = True`
  2. `self.audio.stop()`
  3. `self.transcriber.finish()` (drains queued chunks in `MAX_BATCH_SECONDS` batches, calls `stream.flush()`, joins transcriber thread)
  4. `self.tracker.stop()` and `self.tracker.join()`
  5. Wait for active briefs, run final notes + `write_summary()`
  6. `self.store.close()`
  7. `self._claim.close()` (unlock + close + unlink `.active.lock`)
  8. `MeetingRecord.finish(title)` (writes final `meeting.json`, then renames folder with brief `PermissionError` retry on Windows).

### 3.7 CLI (`blaah/cli.py`) & TUI (`blaah/ui/app.py`)
- **CLI subcommands**:
  - `blaah` / `blaah run` (starts TUI, or headless with `--headless` or `--file`)
  - `blaah setup` (interactive user name + LLM provider/model wizard)
  - `blaah models [list | use KEY | get KEY]`
  - `blaah list`
  - `blaah show [ID_PREFIX]`
  - `blaah ask "<question>" [--meeting ID_PREFIX]`
  - `blaah enroll` (20 s mic recording -> saves user voiceprint)
  - `blaah name [VOICE NAME] [--meeting ID_PREFIX]`
  - `blaah relabel --people "A, B" [--meeting ID_PREFIX]`
  - `blaah summarize [--meeting ID_PREFIX]`
  - `blaah calendar`
  - `blaah doctor` (prints OS, Python, STT/Voice/LLM availability, audio input devices, system audio status, config/models/meetings paths — without importing MLX or downloading models)
- **Global flags**: `--meeting`, `--people`, `--title`, `--config`, `--list-devices`, `--file`, `--fast`, `--headless`.
- **TUI (`MeetingApp`)**:
  - Keybindings: `b` (brief), `n` (refresh notes), `p` (pause/resume mic), `m` (switch model), `w` (who's who), `a` (attendees), `r` (new meeting), `q` (wrap-up & quit).
  - Modals: `NameScreen`, `AttendeesScreen`, `WhoScreen`, `ModelScreen`, `WrapUpScreen`, `NewMeetingScreen`.

---

## 4. Cross-Platform Contracts & Pitfalls

1. **UTF-8 everywhere**: Every `Path.read_text()`, `Path.write_text()`, `subprocess.run(..., encoding="utf-8")`, and `open()` sets `encoding="utf-8"`.
2. **Windows file locks & folder renames**: `.active.lock` (`SessionLock`) is unlocked, closed, and unlinked before `MeetingRecord.finish()` renames the meeting directory. `MeetingRecord.prune_empty()` skips `is_locked(d)` and ignores `.active.lock` when checking empty folders.
3. **Lazy imports**: Top-level imports never pull in `mlx`, `parakeet_mlx`, `sherpa_onnx`, or `pyaudiowpatch`.
4. **Subprocess & Signal safety**: Windows PowerShell invocations pass `CREATE_NO_WINDOW`. Headless signal handling registers `SIGTERM` only when `hasattr(signal, "SIGTERM")`.
5. **Common English word filter (`blaah/voices/tracker.py`)**: Ships a built-in curated lowercase common-words set so speaker name filtering works identically on Windows and macOS (optionally supplemented by `/usr/share/dict/words` if present).
