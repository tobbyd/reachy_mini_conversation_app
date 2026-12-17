# Implementierungsplan: Backend-unabhängige Wakeword-Erkennung (Sherpa-ONNX + lokale VAD)

Abgeleitet aus [`concept.md`](concept.md). Alle Code-Änderungen orientieren sich an den Konventionen in [`AGENTS.md`](AGENTS.md) (modernes Typing `X | None` / `list[str]`, kein `from __future__ import annotations` in neuen Modulen, `mypy --strict`, lazy `%`-Logging).

---

## Überblick der Phasen

1. **Phase 1 – Abhängigkeit & Konfiguration** (`pyproject.toml`, `uv.lock`, `config.py`, `.env.example`)
2. **Phase 2 – Sherpa-ONNX KWS-Detektor** (`audio/wake_word.py` + Unit-Tests)
3. **Phase 3 – Zustandsmaschine & VAD-Gate** (`audio/wake_word_gate.py` + Unit-Tests)
4. **Phase 4 – Backend-Hooks & `enter_standby`-Tool** (`conversation_handler.py`, `huggingface_realtime.py`, `gemini_live.py`, `tools/enter_standby.py`, `tools/core_tools.py`)
5. **Phase 5 – Integration in `LocalStream` & `main.py`** (`console.py`, `main.py`)
6. **Phase 6 – Dokumentation & vollständiges CI-Gate** (`README.md`, `ruff`, `mypy`, `pytest`)

---

## Phase 1: Abhängigkeit & Konfiguration

### 1.1 `pyproject.toml` & `uv.lock`
- In `pyproject.toml` unter `dependencies` hinzufügen:
  - `"sherpa-onnx>=1.10.0"` (Standard-Dependency gemäß Entscheidung).
- `uv lock` und `uv sync --all-extras` ausführen, um `uv.lock` aktuell und plattformübergreifend konsistent zu halten.

### 1.2 `config.py` & `.env.example`
- In `src/reachy_mini_conversation_app/config.py`:
  - Konstanten & Defaults definieren:
    - `WAKE_WORD_ENABLED_ENV = "WAKE_WORD_ENABLED"` (`bool`, Default `False`)
    - `WAKE_WORDS_ENV = "WAKE_WORDS"` (`str`, Default `"Hey Reachy, Hey Richy"`)
    - `WAKE_WORD_TIMEOUT_SECONDS_ENV = "WAKE_WORD_TIMEOUT_SECONDS"` (`float`, Default `45.0`)
    - `WAKE_WORD_THRESHOLD_ENV = "WAKE_WORD_THRESHOLD"` (`float`, Default `0.25`)
    - `WAKE_WORD_SCORE_ENV = "WAKE_WORD_SCORE"` (`float`, Default `1.5`)
    - `WAKE_WORD_PRE_ROLL_MS_ENV = "WAKE_WORD_PRE_ROLL_MS"` (`int`, Default `400`)
    - `WAKE_WORD_MODEL_DIR_ENV = "WAKE_WORD_MODEL_DIR"` (`str | None`, Default `None`)
  - Helper für sicheres Parsing mit Bereichs-Validierung und `logger.warning`-Fallback bei ungültigen Werten (analog zu `_env_flag` / `resolve_app_timeout_minutes`).
  - Felder auf `Config` ergänzen und in `refresh_runtime_config_from_env()` aktualisieren.
- In `.env.example` alle neuen `WAKE_WORD_*`-Variablen knapp und verständlich dokumentieren.
- **Tests:** `tests/test_config.py` um Parsing-, Default- und Fallback-Tests für alle `WAKE_WORD_*`-Variablen erweitern.

---

## Phase 2: Sherpa-ONNX Keyword-Spotting (`audio/wake_word.py`)

Neue Datei: `src/reachy_mini_conversation_app/audio/wake_word.py`

### 2.1 Text-Normalisierung & BPE-Tokenisierung
- Öffentliche Hilfsfunktionen (unit-testbar ohne Modell-Download):
  - `normalize_wake_phrase(phrase: str) -> str`:
    - Trimmt Leerzeichen, ersetzt `ä/Ä → ae`, `ö/Ö → oe`, `ü/Ü → ue`, `ß → ss`, wandelt in Großbuchstaben (`bpe.model`-Konvention).
  - `parse_wake_words_spec(raw: str) -> list[WakeWordEntry]`:
    - Splittet kommagetrennt (`"Hey Reachy, Hey Richy :1.8 #0.30"`), extrahiert optionale `:score`- und `#threshold`-Suffixe pro Eintrag.
  - `build_keywords_lines(entries: list[WakeWordEntry], sp_processor: SentencePieceProcessor, valid_tokens: set[str]) -> list[str]`:
    - Tokenisiert jede normalisierte Phrase per `sp_processor.encode_as_pieces(...)`.
    - Prüft jedes Token gegen `valid_tokens` (aus `tokens.txt`).
    - Varianten mit unbekannten Tokens werden mit `logger.warning(...)` übersprungen.
    - Wirft `ValueError`, wenn **0 gültige Varianten** übrig bleiben (löst im Gate Fail-Closed aus).

### 2.2 Modell-Download, Caching & Detektor-Klasse
- Modell: `sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01` (`encoder-...int8.onnx`, `decoder-....onnx`, `joiner-...int8.onnx`, `tokens.txt`, `bpe.model`).
- Download & Caching analog zu `SileroVAD` (`audio/local_vad.py`):
  - `huggingface_hub.cached_assets_path("reachy_mini_conversation_app", "sherpa-onnx-kws", _MODEL_REVISION)`
  - SHA-256-Prüfung + atomares Ersetzen via `NamedTemporaryFile`.
  - Optionales `model_dir: Path | None` (`WAKE_WORD_MODEL_DIR`) überspringt den Download.
- `SherpaWakeWordDetector`:
  - Schreibt erzeugte `keywords.txt` hash-basiert in das Cache-Verzeichnis.
  - Initialisiert `sherpa_onnx.KeywordSpotter(..., num_threads=1, provider="cpu", keywords_score=..., keywords_threshold=..., keywords_file=...)` und hält einen aktiven Online-Stream.
  - Methoden:
    - `accept_audio(samples_float32: NDArray[np.float32], sample_rate: int = 16000) -> str | None`: speist Audio ein, decodiert solange `is_ready(stream)`, liefert erkannten Keyword-String (und resettet Stream) oder `None`.
    - `reset() -> None`: resettet den Sherpa-ONNX-Stream (`reset_stream`).
- **Tests:** `tests/audio/test_wake_word.py` (Parsing, Umlaute, `:score`/`#threshold`, Token-Validierung, Überspringen ungültiger Einträge, Exception bei 0 gültigen Einträgen, Detector-Wrapper mit Mock-`sherpa_onnx`).

---

## Phase 3: Backend-unabhängige Zustandsmaschine (`audio/wake_word_gate.py`)

Neue Datei: `src/reachy_mini_conversation_app/audio/wake_word_gate.py`

### 3.1 Schnittstellen & Zustände
- `class WakeWordState(Enum)`: `DISABLED`, `STANDBY`, `ACTIVE`, `FAILED`.
- Schlanke Protocols für Testbarkeit ohne echte ONNX-Modelle:
  - `VadDetector` (`process(audio, sample_rate) -> bool`, `reset() -> None`)
  - `WakeWordDetector` (`accept_audio(samples_float32, sample_rate) -> str | None`, `reset() -> None`)
- `WakeWordGate`:
  - Konstruktor nimmt `enabled`, `timeout_s`, `pre_roll_ms`, optionale Factories/Instanzen für `vad` und `detector`, sowie Callbacks (`on_state_change`, `on_wake`).
  - `async def initialize() -> None`:
    - Bei `enabled=False` -> State `DISABLED`.
    - Bei `enabled=True` -> lädt `SileroVAD` und `SherpaWakeWordDetector` in `asyncio.to_thread(...)`. Bei jeglichem Fehler (`OSError`, `ValueError`, `RuntimeError`, `ImportError`): `logger.error(...)` und State -> **`FAILED` (Fail-Closed)**.
  - Audio-Normalisierung: `int16` Mono `16000 Hz` (Resampling nur falls `sample_rate != 16000`, sonst No-Op).
  - **Pre-Roll-Ringpuffer:** `collections.deque` oder festes `np.ndarray`-Ringfenster über `pre_roll_ms * 16` Samples (~400 ms = 6400 Samples).
  - `async def process_frame(frame: AudioFrame, *, is_playing: bool, last_activity_time: float, has_active_tools: bool) -> bool`:
    - Gibt zurück, ob `frame` an `handler.receive(frame)` durchgeleitet werden soll (`True` = durchleiten, `False` = verwerfen).
    - `DISABLED` -> `True`.
    - `FAILED` -> `False` (Fail-Closed).
    - `STANDBY`:
      - Wenn `is_playing`: Echo-Guard -> Ringpuffer leeren, `vad.reset()`, `detector.reset()`, return `False`.
      - Ringpuffer füllen, `speech = vad.process(mono_16k, 16000)`.
      - Wenn `not speech`: falls zuvor `speech` aktiv war -> `detector.reset()`, return `False` (KWS wird in Stille nie aufgerufen).
      - Wenn `speech`: bei Flanke `False -> True` zuerst Ringpuffer flushen & leeren, dann Live-Frame an `detector.accept_audio(...)` (via dediziertem Single-Thread-Executor / serialisiertem `asyncio.to_thread`).
      - Bei Treffer: State -> `ACTIVE`, `activated_at = now`, Reset von Ringpuffer/VAD/Detector, `on_wake(keyword)` aufrufen, return **`False`** (Wakeword-Frame selbst wird nicht durchgeleitet; nachfolgende Frames laufen durch `ACTIVE`).
    - `ACTIVE`:
      - Prüfe Timeout (`timeout_s > 0` und `not is_playing` und `not has_active_tools` und `now - max(activated_at, last_activity_time) >= timeout_s`):
        - Falls abgelaufen -> `enter_standby()`, return `False`.
      - Sonst return `True`.
  - `def enter_standby() -> bool`: schaltet von `ACTIVE` auf `STANDBY` zurück, resettet interne Puffer, triggert `on_state_change`.
- **Tests:** `tests/audio/test_wake_word_gate.py` für alle Zustandsübergänge, Pre-Roll-Flush ohne Duplikate, VAD-Gating (0 KWS-Aufrufe in Stille), Echo-Guard, Timeout-Blockierung bei Playback/Tools/Aktivität, Fail-Closed, explizites `enter_standby()`.

---

## Phase 4: Backend-Hooks & `enter_standby`-Tool

### 4.1 `ConversationHandler` (`conversation_handler.py`)
- In `src/reachy_mini_conversation_app/conversation_handler.py`:
  - Klassen-/Instanz-Attribute deklarieren:
    - `standby: bool = False` (von `LocalStream` synchronisiert, wenn `WakeWordGate` in `STANDBY` oder `FAILED` ist).
    - `suppress_startup_greeting: bool = False` (verhindert erneutes Startup-Greeting bei Reconnects).

### 4.2 `HuggingFaceRealtimeHandler` & `GeminiLiveHandler`
- In `huggingface_realtime.py` (`_send_startup_greeting_prompt`) und `gemini_live.py` (`_send_startup_greeting_prompt`):
  - Falls `self.suppress_startup_greeting` gesetzt ist, Greeting überspringen und `_startup_greeting_sent = True` markieren.
- In `gemini_live.py` (`_video_sender_loop`):
  - Vor dem Senden jedes JPEG-Frames zusätzlich `not self.standby` prüfen (`if self.session and self.deps.camera_enabled and not self.standby:`). So kostet eine stille Gemini-Live-Verbindung im `STANDBY` \$0 und vermeidet das 2-Minuten-Audio+Video-Limit.

### 4.3 `enter_standby`-Tool (`tools/enter_standby.py` & `tools/core_tools.py`)
- In `src/reachy_mini_conversation_app/tools/core_tools.py` (`ToolDependencies`):
  - `enter_standby: Callable[[], dict[str, Any]] | None = None` ergänzen.
- Neue Datei `src/reachy_mini_conversation_app/tools/enter_standby.py`:
  - Subklasse von `Tool` (analog zu `GoToSleep`), `name = "enter_standby"`, `needs_response = False`.
  - Beschreibung grenzt klar von `go_to_sleep` ab (nur Zuhören pausieren / auf Wakeword warten, App bleibt aktiv).
  - Ruft `await asyncio.to_thread(deps.enter_standby)` auf; liefert `{"error": ...}` bei fehlendem Callback oder Fehler.
- Dynamische Registrierung in `core_tools.py` (analog zu `ACCESSORY_PERSONALITY_TOOL_NAME`):
  - Wenn `config.WAKE_WORD_ENABLED` aktiv ist, `"enter_standby"` automatisch zu `tool_names` hinzufügen (ohne alle `profile.md`-Dateien anfassen zu müssen); wenn deaktiviert, aus `tool_names` entfernen.
- **Tests:** `tests/tools/test_enter_standby.py` sowie Video-Pause-Test in `tests/test_gemini_live.py` (und Startup-Greeting-Unterdrückungstest).

---

## Phase 5: Integration in `LocalStream` & `main.py`

### 5.1 `LocalStream` (`console.py`)
- In `src/reachy_mini_conversation_app/console.py`:
  - `_wake_word_gate: WakeWordGate` initialisieren (in `runner()` asynchron `await self._wake_word_gate.initialize()` vor `record_loop()`).
  - `_initial_greeting_completed: bool = False`: Beim ersten Verbindungsaufbau darf das Startup-Greeting einmalig laufen; ab dem ersten Reconnect wird `handler.suppress_startup_greeting = True` gesetzt, sofern `config.WAKE_WORD_ENABLED` aktiv ist.
  - Zustands-Synchronisation bei `on_state_change(state)` und in `_install_handler()`:
    - `self.handler.standby = state in (WakeWordState.STANDBY, WakeWordState.FAILED)`
    - Bei `STANDBY -> ACTIVE`: `self._tool_deps.movement_manager.set_listening(True)` (visuelles/motorisches Feedback) + `self.handler._mark_activity("wake_word")`.
    - Bei `ACTIVE -> STANDBY`: `self._tool_deps.movement_manager.set_listening(False)`.
  - In `record_loop()`:
    - Wenn `not self._mic_muted`:
      - `is_playing = self.handler.playback_pending_frames > 0 or time.monotonic() < self.handler.playback_until`
      - `has_active_tools = bool(self.handler.tool_manager.get_running_tools())` (exakte Methode auf `BackgroundToolManager` prüfen)
      - `should_forward = await self._wake_word_gate.process_frame(frame, is_playing=is_playing, last_activity_time=self.handler.last_activity_time, has_active_tools=has_active_tools)`
      - Nur wenn `should_forward`: `await self.handler.receive(frame)` und `self._emit_level("user", frame[1])`.
  - Methode `enter_standby() -> dict[str, Any]` auf `LocalStream` (thread-safe für den Aufruf aus dem Tool-Worker-Thread):
    - Wartet via `self.finish_speaking()`, bis eine eventuelle Abschiedsantwort ausgespielt ist.
    - Schaltet `self._wake_word_gate.enter_standby()` auf dem Eventloop.

### 5.2 `main.py`
- In `src/reachy_mini_conversation_app/main.py` (direkt neben `deps.go_to_sleep = go_to_sleep_and_stop_app`):
  - `deps.enter_standby = stream_manager.enter_standby` verdrahten.

---

## Phase 6: Dokumentation & Verifikation (CI-Gate)

### 6.1 Dokumentation
- `README.md` um einen knappen Abschnitt zur Wakeword-Konfiguration (`WAKE_WORD_ENABLED`, `WAKE_WORDS`, `WAKE_WORD_TIMEOUT_SECONDS`, Hinweis zu Sherpa-ONNX-Modell-Download) ergänzen.

### 6.2 Verifikation (vollständiges Gate gemäß `AGENTS.md`)
```bash
uv run ruff check . --fix && uv run ruff format . && uv run mypy --pretty --show-error-codes && uv run pytest tests/ -v
```
- Alle bestehenden Tests sowie die neuen Wakeword-/Gate-/Config-/Tool-/Gemini-Tests müssen grün sein.
- Manuelle Smoke-Prüfung: `sherpa_onnx` Import + BPE-Tokenisierung mit `sentencepiece` gegen Beispiel-`WAKE_WORDS` prüfen.
