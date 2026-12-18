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
  - `"sherpa-onnx>=2.0.2"` (Standard-Dependency gemäß Entscheidung; inkl. Apache-2.0-bereinigter 2.x-Linie und KWS-Threshold-Fix #3998).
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
- Modell: `sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01` (`encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx`, `decoder-epoch-12-avg-2-chunk-16-left-64.onnx` [fp32], `joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx`, `tokens.txt`, `bpe.model` – ~5,9 MB gesamt).
- Download & Caching (`.tar.bz2`-Archiv von GitHub Releases):
  - Zielpfad: `huggingface_hub.cached_assets_path("reachy_mini_conversation_app", "sherpa-onnx-kws", _MODEL_REVISION)`
  - Download des `.tar.bz2`-Archivs mit **SHA-256-Prüfung**, sicheres Entpacken via `tarfile.extractall(..., filter="data")` in ein temporäres Staging-Verzeichnis und atomares Verschieben der 5 benötigten Dateien.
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
  - `def check_timeout(*, is_playing: bool, last_activity_time: float, has_active_tools: bool) -> bool`:
    - Prüft im `ACTIVE`-State den Inaktivitäts-Timeout (`timeout_s > 0`, `not is_playing`, `not has_active_tools`, `now - max(activated_at, last_activity_time) >= timeout_s`) und schaltet bei Ablauf via `enter_standby()` zurück auf `STANDBY`. Kann unabhängig von eingehenden Audio-Frames aufgerufen werden (greift auch bei `_mic_muted=True` oder Queue-Timeout).
  - `async def process_frame(frame: AudioFrame, *, is_playing: bool, last_activity_time: float, has_active_tools: bool) -> bool`:
    - Gibt zurück, ob `frame` an `handler.receive(frame)` durchgeleitet werden soll (`True` = durchleiten, `False` = verwerfen).
    - `DISABLED` -> `True`.
    - `FAILED` -> `False` (Fail-Closed).
    - `STANDBY`:
      - Wenn `is_playing`: Echo-Guard -> Ringpuffer leeren, `vad.reset()`, `detector.reset()`, return `False`.
      - Ringpuffer füllen, `speech = vad.process(mono_16k, 16000)`.
      - Wenn `not speech`:
        - Falls zuvor `speech` aktiv war (`True -> False`): **320 ms Stille (Tail-Padding, 5120 Null-Samples)** durch `detector.accept_audio(...)` schicken; bei Treffer auf `ACTIVE` wechseln (`on_wake`, return `False`), sonst `detector.reset()`.
        - Return `False` (KWS wird in dauerhafter Stille nie aufgerufen).
      - Wenn `speech`: bei Flanke `False -> True` zuerst Ringpuffer flushen & leeren, dann Live-Frame an `detector.accept_audio(...)` (via dediziertem Single-Thread-Executor / serialisiertem `asyncio.to_thread`).
      - Bei Treffer: State -> `ACTIVE`, `activated_at = now`, Reset von Ringpuffer/VAD/Detector, `on_wake(keyword)` aufrufen, return **`False`** (Wakeword-Frame selbst wird nicht durchgeleitet; nachfolgende Frames laufen durch `ACTIVE`).
    - `ACTIVE`:
      - Ruft `check_timeout(...)` auf; falls abgelaufen -> return `False`, sonst `True`.
  - `def enter_standby() -> bool`: schaltet von `ACTIVE` auf `STANDBY` zurück, resettet interne Puffer, triggert `on_state_change`.
- **Tests:** `tests/audio/test_wake_word_gate.py` für alle Zustandsübergänge, Pre-Roll-Flush ohne Duplikate, VAD-Gating (0 KWS-Aufrufe in Stille), 320 ms Tail-Padding bei `True -> False`, Echo-Guard, Timeout-Blockierung bei Playback/Tools/Aktivität, `check_timeout` ohne eingehende Frames, Fail-Closed, explizites `enter_standby()`.

---

## Phase 4: Backend-Hooks & `enter_standby`-Tool

### 4.1 `ConversationHandler` (`conversation_handler.py`)
- In `src/reachy_mini_conversation_app/conversation_handler.py`:
  - Klassen-/Instanz-Attribute deklarieren:
    - `standby: bool = False` (von `LocalStream` synchronisiert, wenn `WakeWordGate` in `STANDBY` oder `FAILED` ist).
    - `suppress_startup_greeting: bool = False` (verhindert erneutes Startup-Greeting bei Reconnects und Profilwechseln im `STANDBY`).

### 4.2 `HuggingFaceRealtimeHandler` & `GeminiLiveHandler`
- In `huggingface_realtime.py` (`_send_startup_greeting_prompt`) und `gemini_live.py` (`_send_startup_greeting_prompt`):
  - Falls `self.suppress_startup_greeting` gesetzt ist, Greeting überspringen und `_startup_greeting_sent = True` markieren.
  - Wenn das Greeting tatsächlich abgesendet wird, ein optionales Activity-/Greeting-Signal (z. B. `_mark_activity("startup_greeting_prompt")` – bereits vorhanden!) auslösen, woran `LocalStream` erkennt, dass das einmalige Start-Greeting erfolgreich stattgefunden hat.
- In `gemini_live.py` (`_video_sender_loop`):
  - Vor dem Senden jedes JPEG-Frames zusätzlich `not self.standby` prüfen (`if self.session and self.deps.camera_enabled and not self.standby:`). So kostet eine stille Gemini-Live-Verbindung im `STANDBY` \$0 und vermeidet das 2-Minuten-Audio+Video-Limit.

### 4.3 `enter_standby`-Tool (`tools/enter_standby.py` & `tools/core_tools.py`)
- In `src/reachy_mini_conversation_app/tools/core_tools.py`:
  - `ToolDependencies.enter_standby: Callable[[], dict[str, Any]] | None = None` ergänzen.
  - `bool(config.WAKE_WORD_ENABLED)` in `_TOOLS_SIGNATURE` aufnehmen, damit Tool-Reloads nach `.env`-Änderungen sauber greifen.
  - Dynamische Registrierung in `_read_profile_tool_names()`: Wenn `config.WAKE_WORD_ENABLED` aktiv ist, `"enter_standby"` **immer** hinzufügen (wie ein `SystemTool`, unabhängig von individuellen UI-Tool-Overrides); wenn deaktiviert, aus `tool_names` entfernen.
- Neue Datei `src/reachy_mini_conversation_app/tools/enter_standby.py`:
  - Subklasse von `Tool` (analog zu `GoToSleep`), `name = "enter_standby"`, `needs_response = False`.
  - Beschreibung grenzt klar von `go_to_sleep` ab (nur Zuhören pausieren / auf Wakeword warten, App bleibt aktiv).
  - Ruft `await asyncio.to_thread(deps.enter_standby)` auf; liefert `{"error": ...}` bei fehlendem Callback oder Fehler.
- **Tests:** `tests/tools/test_enter_standby.py`, Registry-Signatur-Test in `tests/tools/`, sowie Video-Pause- und Greeting-Unterdrückungs-Test in `tests/test_gemini_live.py`.

---

## Phase 5: Integration in `LocalStream` & `main.py`

### 5.1 `LocalStream` (`console.py`)
- In `src/reachy_mini_conversation_app/console.py`:
  - `_wake_word_gate: WakeWordGate` initialisieren (in `runner()` asynchron `await self._wake_word_gate.initialize()` vor `record_loop()`).
  - **Race-Condition-Schutz ab Sekunde 0:** Bereits in `_install_handler()` wird `handler.standby` auf `True` gesetzt, sobald `config.WAKE_WORD_ENABLED=True` und der Gate-State noch nicht `ACTIVE` ist (verhindert Gemini-Video-Streaming während des initialen Modell-Downloads).
  - **Einmaliges Startup-Greeting:** `_initial_greeting_completed: bool = False` wird erst auf `True` gesetzt, wenn `_dispatch_activity("startup_greeting_prompt")` tatsächlich eingegangen ist (fehlgeschlagene Erst-Connects zählen nicht). Danach wird bei Reconnects und bei Profilwechseln im `STANDBY` `handler.suppress_startup_greeting = True` gesetzt (Profilwechsel im `ACTIVE` spricht normal weiter).
  - Zustands-Synchronisation bei `on_state_change(state)` und in `_install_handler()`:
    - `self.handler.standby = state in (WakeWordState.STANDBY, WakeWordState.FAILED)`
    - Bei `STANDBY -> ACTIVE`: `self._tool_deps.movement_manager.set_listening(True)` (visuelles/motorisches Feedback) + `self.handler._mark_activity("wake_word")`.
    - Bei `ACTIVE -> STANDBY`: `self._tool_deps.movement_manager.set_listening(False)`.
  - In `record_loop()`:
    - Bei jedem Loop-Durchlauf (auch bei `asyncio.TimeoutError` und bei `_mic_muted=True`) `self._wake_word_gate.check_timeout(is_playing=..., last_activity_time=self.handler.last_activity_time, has_active_tools=bool(self.handler.tool_manager.get_running_tools()))` prüfen.
    - Wenn `not self._mic_muted`:
      - `should_forward = await self._wake_word_gate.process_frame(frame, ...)`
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
