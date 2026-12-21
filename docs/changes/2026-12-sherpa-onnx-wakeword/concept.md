# Konzept: Backend-unabhängige Wakeword-Erkennung mit Sherpa-ONNX & lokaler VAD

> **Status:** Finalisiert (bereit zur Ableitung eines Implementierungsplans)
> **Geltungsbereich:** `reachy_mini_conversation_app` (Hugging Face Realtime & Gemini Live)

---

## 1. Zielsetzung & Anforderungen

Die App soll optional in einem **Wakeword-Modus** betrieben werden können, bei dem der Roboter erst auf ein konfiguriertes Aktivierungswort reagiert, bevor Mikrofon-Audio an das aktive Konversations-Backend weitergeleitet wird.

### Funktionale Anforderungen
- **Backend-Unabhängigkeit:** Identisches Verhalten für **Hugging Face Realtime** (`HuggingFaceRealtimeHandler`) und **Gemini Live** (`GeminiLiveHandler`) sowie künftige `ConversationHandler`-Implementierungen.
- **Text-konfigurierbares Wakeword:** Das Wakeword wird als Klartext in der Konfiguration (`.env` / `config.py`) hinterlegt – ohne eigenes Modell-Training.
- **Alternative Aussprachen:** Mehrere Schreib-/Aussprachevarianten (z. B. `"Hey Reachy"`, `"Hey Richy"`, `"Hey Ritschi"`) lassen sich parallel konfigurieren und lösen alle dieselbe Aktivierung aus.
- **VAD-gegatete Auswertung:** Die Keyword-Erkennung (KWS) darf **erst dann** ausgewertet werden, wenn die lokale Voice Activity Detection (VAD) Sprache erkennt (minimale CPU-Last in Stille).
- **Technologie:** Nutzung von **Sherpa-ONNX Keyword Spotting (`KeywordSpotter`)**.

### Bestätigte Design-Entscheidungen (v1)
| Thema | Finalisierte Entscheidung (v1) |
|---|---|
| **Backend-Verbindung im Standby** | **Audio-Gating** bei laufender Session (sofortige Reaktion ohne Verbindungsaufbau-Latenz). *Lazy Connect* als spätere Erweiterung dokumentiert. |
| **Rückkehr in den Standby** | **Konfigurierbarer Inaktivitäts-Timeout** (Default: 45 s nach Gesprächsende) **plus eigenes LLM-Tool `enter_standby`** (`go_to_sleep` bleibt unverändert App-Shutdown). |
| **Konfigurations-Umfang** | **Nur `.env` / `config.py`** (plus `.env.example`). Keine `settings_store.py`- oder Web-UI-Integration in v1. |
| **Wake-Feedback & Nachlauf** | **Visuelles/motorisches Feedback** (`movement_manager.set_listening(True)`) + **nur ab nach Erkennung durchleiten** (Wakeword selbst wird nicht ans Backend gesendet). |
| **Fehlerverhalten (Privacy)** | **Fail-Closed:** Wenn `WAKE_WORD_ENABLED=true`, aber KWS/Modell nicht ladbar ist oder 0 gültige Keywords übrig bleiben, bleibt das Gate dauerhaft geschlossen (kein Audio-Leak an Cloud-Backends) + klare Fehlermeldung im Log/Status. |
| **Abhängigkeit `sherpa-onnx`** | **Standard-Dependency** in `pyproject.toml` (sofort nutzbar ohne Extra-Install). |
| **Startup-Greeting** | **Einmalig beim App-Start abspielen**, bei späteren Backend-Reconnects im Betrieb jedoch **unterdrücken** (Echo-Guard verhindert Selbst-Aktivierung während des Greetings). |
| **SileroVAD-Kapselung** | **Eigene `SileroVAD`-Instanz im `WakeWordGate`** (läuft nur im `STANDBY`; minimaler Diff, kein Eingriff in die Barge-in-Logik von `HuggingFaceRealtimeHandler`). |
| **Umlaute & Tokenisierung** | **Automatische ASCII-Normalisierung** (`ä→ae`, `ö→oe`, `ü→ue`, `ß→ss`); wirklich ungültige Varianten werden mit Warnung übersprungen; **Fail-Closed**, wenn 0 gültige Varianten übrig bleiben. |
| **Timeout-Reset im `ACTIVE`** | Über `handler.last_activity_time` + laufendes Playback (`playback_pending_frames` / `playback_until`) + laufende Background-Tools (kein VAD-Overhead im `ACTIVE`-State). |

---

## 2. Ist-Analyse & Ziel-Architektur

### Ist-Zustand im Repository
- `LocalStream.record_loop()` (`src/reachy_mini_conversation_app/console.py`) liest 16 kHz PCM-Frames vom Reachy-Mini-SDK (`self._robot.media.get_audio_sample()`) und reicht sie direkt an `await self.handler.receive(frame)` weiter.
- `SileroVAD` (`src/reachy_mini_conversation_app/audio/local_vad.py`) existiert bereits als leichtgewichtige, lokale 16 kHz ONNX-VAD.
- `SileroVAD` wird derzeit ausschließlich in `HuggingFaceRealtimeHandler` (`huggingface_realtime.py`) genutzt, nicht in `GeminiLiveHandler` (`gemini_live.py`).

### Ziel-Architektur (vorgelagertes Audio-Gate)
Um echte Backend-Unabhängigkeit ohne Code-Duplikation in beiden Handlern zu erreichen, wird eine vorgelagerte Komponente **`WakeWordGate`** in `LocalStream.record_loop()` (vor `self.handler.receive(frame)`) eingesetzt.

```mermaid
flowchart LR
    Mic["Reachy Mini Mic (16 kHz PCM)"] --> Mute{"_mic_muted?"}
    Mute -- "Ja" --> Drop1["Verwerfen"]
    Mute -- "Nein" --> Gate["WakeWordGate (LocalStream)"]

    subgraph Gate["WakeWordGate (backend-unabhängig)"]
        direction TB
        Mode{"State?"}
        Mode -- "DISABLED / ACTIVE" --> Pass["Audio direkt durchleiten"]
        Mode -- "FAILED (Fail-Closed)" --> DropFail["Verwerfen (Privacy-Schutz)"]
        Mode -- "STANDBY" --> Echo{"Playback aktiv?"}
        Echo -- "Ja" --> ResetKWS["KWS-Stream resetten & verwerfen"]
        Echo -- "Nein" --> Ring["Pre-Roll Ringpuffer (400 ms)"]
        Ring --> VAD["SileroVAD (eigene Instanz)"]
        VAD -- "Stille" --> Drop2["Verwerfen (KWS inaktiv)"]
        VAD -- "Sprache erkannt" --> KWS["Sherpa-ONNX KeywordSpotter"]
        KWS -- "Kein Treffer" --> Drop3["Verwerfen"]
        KWS -- "Wakeword erkannt!" --> Activate["State → ACTIVE + Motor-Feedback"]
    end

    Pass --> Handler["ConversationHandler.receive(frame)"]
    Activate -. "ab nächstem Frame" .-> Handler
    Handler --> HF["HuggingFaceRealtimeHandler"]
    Handler --> Gemini["GeminiLiveHandler"]
```

---

## 3. Zustandsmaschine (`WakeWordGate`)

```mermaid
stateDiagram-v2
    [*] --> DISABLED: WAKE_WORD_ENABLED=false
    [*] --> STANDBY: WAKE_WORD_ENABLED=true & KWS bereit
    [*] --> FAILED: WAKE_WORD_ENABLED=true & KWS-Init fehlgeschlagen

    STANDBY --> ACTIVE: VAD=Sprache & KWS=Treffer\n[Feedback + Reset KWS]
    ACTIVE --> STANDBY: Inaktivitäts-Timeout abgelaufen\n(last_activity_time, kein Playback, keine aktiven Tools)
    ACTIVE --> STANDBY: Tool enter_standby\n(nach finish_speaking)
```

### Zustände im Detail

1. **`DISABLED`** (`WAKE_WORD_ENABLED=false`, Standard)
   - Transparentes Durchleiten aller Frames an `handler.receive(frame)`.
   - `sherpa-onnx` wird nicht importiert und kein KWS-Modell heruntergeladen/geladen. Bestehendes Verhalten bleibt zu 100 % unverändert.

2. **`FAILED`** (Fail-Closed bei `WAKE_WORD_ENABLED=true`)
   - Tritt ein, wenn Modell-Download/-Laden scheitert oder nach Tokenisierung 0 gültige Wakewords übrig bleiben.
   - Alle Mikrofon-Frames werden **verworfen** (kein Audio-Leak ans Cloud-Backend) und das kontinuierliche Video-Streaming (z. B. `GeminiLiveHandler._video_sender_loop()`) bleibt pausiert. Ein deutlicher Fehler wird geloggt (`logger.error`).

3. **`STANDBY`**
   - Mikrofon-Audio wird **nicht** an `handler.receive(frame)` weitergeleitet. Ebenso wird kontinuierliches Video-Streaming (`GeminiLiveHandler._video_sender_loop()`) über ein `standby`-Flag am `ConversationHandler` pausiert, sodass im Standby weder Video-Token-Kosten (~1 FPS) noch das 2-Minuten-Audio+Video-Session-Limit von Gemini Live greifen.
   - **Echo-Guard:** Solange `handler.playback_pending_frames > 0` oder `time.monotonic() < handler.playback_until` (z. B. während des einmaligen Startup-Greetings oder `say()`), werden KWS und Ringpuffer pausiert/zurückgesetzt, um Selbst-Aktivierung zu verhindern.
   - Andernfalls wird jeder eingehende Frame (auf 16 kHz Mono `int16` normalisiert):
     1. in den **Pre-Roll-Ringpuffer** (Standard: 400 ms) geschrieben,
     2. durch die gate-eigene `SileroVAD.process()` geprüft.
   - **Solange VAD = `False` (Stille):** Sherpa-ONNX KWS wird **nicht** aufgerufen (0 % KWS-CPU-Last). Beim Übergang `True -> False` werden noch einmal **320 ms Stille (Tail-Padding)** in den KWS-Stream eingespeist, um isolierte Wakewords ohne Folgefrage sauber abzuschließen (ein Treffer aktiviert noch `ACTIVE`), bevor der Stream zurückgesetzt wird (`spotter.reset_stream(stream)`).
   - **Sobald VAD = `True` (Sprache):**
     - Beim Übergang `False -> True` wird zuerst der Inhalt des Pre-Roll-Ringpuffers in den KWS-Stream eingespeist und der Ringpuffer geleert (keine Duplikate), danach jeder Live-Frame.
     - Bei Treffer (`result != ""`):
       - Zustand wechselt sofort auf `ACTIVE`.
       - KWS-Stream, Ringpuffer und Gate-`SileroVAD` werden zurückgesetzt.
       - Visuelles/motorisches Feedback wird ausgelöst (`movement_manager.set_listening(True)`).
       - Das Wakeword selbst wird **nicht** ans Backend gesendet; alle nachfolgenden Frames gehen direkt an `handler.receive(frame)`.

4. **`ACTIVE`**
   - Alle Mikrofon-Frames werden direkt an `handler.receive(frame)` durchgeleitet. Die Gate-`SileroVAD` läuft im `ACTIVE`-State **nicht** (kein zusätzlicher CPU-Overhead).
   - **Inaktivitäts-Timeout (`WAKE_WORD_TIMEOUT_SECONDS`):**
     - Gilt nur als abgelaufen, wenn gleichzeitig:
       - `time.monotonic() - max(activated_at, handler.last_activity_time) >= timeout_s`,
       - kein Playback läuft (`handler.playback_pending_frames == 0` und `time.monotonic() >= handler.playback_until`),
       - keine Background-Tools aktiv laufen (`handler.tool_manager`).
     - Bei Ablauf: Wechsel zurück nach `STANDBY`, `movement_manager.set_listening(False)`.
   - **Explizite Rückkehr (`enter_standby`):**
     - Das Tool `enter_standby` wartet (analog zu `go_to_sleep`), bis eine eventuelle Abschiedsantwort des Roboters ausgespielt ist (`finish_speaking`), und schaltet anschließend das `WakeWordGate` zurück auf `STANDBY` – ohne die App zu beenden.

---

## 4. Sherpa-ONNX Keyword Spotting im Detail

### 4.1 Modellwahl & Sprach-Kompatibilität
- **Modell:** `sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01` (`int8`-Encoder + `int8`-Joiner + `fp32`-Decoder, ~5 MB gesamt, 16 kHz, Modeling Unit: **BPE** via `bpe.model`).
- **Begründung:** Im Gegensatz zum `zh-en`-Modell (CMU-Phonemlexikon `en.phone`, das Kunstwörter wie `Reachy` oder `Richy` nicht kennt) zerlegt das GigaSpeech-BPE-Modell **jeden beliebigen Text** mittels `sentencepiece` (bereits in `pyproject.toml`) in Subword-Tokens (z. B. `HEY REACHY` -> `▁HE Y ▁RE ACH Y`).
- **Sprachhinweis:** Es gibt kein natives deutsches Sherpa-ONNX-KWS-Modell. Englisch-nahe Wakewords (`"Hey Reachy"`, `"Hey Richy"`, `"OK Reachy"`) funktionieren zuverlässig; rein deutsche Wörter profitieren von phonetischen Schreibvarianten in `WAKE_WORDS`.

### 4.2 Text-Normalisierung, BPE-Tokenisierung & Varianten
- Konfigurationsformat (kommagetrennt, optional mit nativem Sherpa-ONNX-Tuning `:score` / `#threshold` pro Variante):
  ```env
  WAKE_WORDS="Hey Reachy, Hey Richy, Hey Ritschi :1.8 #0.30"
  ```
- Pipeline pro Eintrag beim Start:
  1. Trimmen & optionales Parsen von `:score` / `#threshold`-Suffixen.
  2. **ASCII-Normalisierung:** `ä/Ä → ae`, `ö/Ö → oe`, `ü/Ü → ue`, `ß → ss`, anschließende Großschreibung (`bpe.model`-Konvention).
  3. Tokenisierung mit `sentencepiece.SentencePieceProcessor(model_file=bpe_model_path).encode_as_pieces(phrase)`.
  4. Validierung aller erzeugten Tokens gegen `tokens.txt`:
     - Enthält eine Variante unbekannte Tokens (z. B. Sonderzeichen/Emojis), wird nur diese Variante mit `logger.warning(...)` übersprungen.
     - Bleiben **0 gültige Varianten** übrig -> Wechsel in Zustand **`FAILED` (Fail-Closed)**.
- Die erzeugten Zeilen werden in eine gecachte `keywords.txt` geschrieben (z. B. Hash-basiert im Cache-Verzeichnis) und an `sherpa_onnx.KeywordSpotter` übergeben.

### 4.3 Modell-Download, Caching & Threading
- **Caching:** Analog zu `audio/local_vad.py` über `huggingface_hub.cached_assets_path("reachy_mini_conversation_app", "sherpa-onnx-kws", _MODEL_REVISION)` mit **SHA-256-Prüfsumme** und atomarem Ersetzen.
- **Offline-Override:** Optionales `WAKE_WORD_MODEL_DIR` für lokale/feingetunte Modelle ohne Internetzugriff.
- **Threading:** KWS-Aufrufe (`accept_waveform` + `decode_stream`) werden über `asyncio.to_thread` (bzw. serialisiert in einem einzelnen Worker-Thread, da Sherpa-ONNX-Streams nicht parallel thread-safe sind) ausgeführt, damit der Eventloop (Playback, WebSocket-Keepalive) auf dem Raspberry Pi CM4 nicht blockiert.

---

## 5. Konfiguration (`.env`, `config.py`, `.env.example`)

Alle neuen Variablen werden in `config.py` (inkl. `refresh_runtime_config_from_env()`) und `.env.example` gepflegt:

| Variable | Typ | Default | Beschreibung |
|---|---|---|---|
| `WAKE_WORD_ENABLED` | `bool` | `false` | Aktiviert das Wakeword-Gate beim App-Start. |
| `WAKE_WORDS` | `str` | `"Hey Reachy, Hey Richy"` | Kommagetrennte Liste der Aktivierungswörter / Aussprachevarianten (optional mit `:score` / `#threshold`). |
| `WAKE_WORD_TIMEOUT_SECONDS` | `float` | `45.0` | Sekunden ohne Gesprächsaktivität, bevor `ACTIVE` nach `STANDBY` zurückfällt (`<= 0` deaktiviert automatisches Zurückfallen). |
| `WAKE_WORD_THRESHOLD` | `float` | `0.25` | Globaler Sherpa-ONNX `keywords_threshold` (`0.0`–`1.0`; niedriger = empfindlicher). |
| `WAKE_WORD_SCORE` | `float` | `1.5` | Globaler Sherpa-ONNX `keywords_score` (Boosting-Faktor im Beam Search). |
| `WAKE_WORD_PRE_ROLL_MS` | `int` | `400` | Größe des Pre-Roll-Ringpuffers in ms (kompensiert die 160 ms VAD-Anlaufzeit). |
| `WAKE_WORD_MODEL_DIR` | `str \| None` | `None` | Optionaler lokaler Pfad zu einem Sherpa-ONNX-KWS-Modellverzeichnis (überschreibt Auto-Download). |

---

## 6. Plausibilitätsprüfung & abgesicherte Edge Cases

| Risiko / Edge Case | Bewertung & Lösung im Konzept |
|---|---|
| **160 ms VAD-Anlaufzeit (`SileroVAD.MIN_SPEECH_SAMPLES`)** | Ohne Pre-Roll fehlt die erste Silbe („Hey“). Gelöst durch 400 ms Ringpuffer, der bei VAD `False → True` einmalig vor dem Live-Frame eingespeist und geleert wird. |
| **Startup-Greeting bei Reconnects & Profilwechseln im `STANDBY`** | `LocalStream` markiert das einmalige Startup-Greeting erst nach tatsächlichem Versand (`startup_greeting_prompt`) als erledigt (fehlgeschlagene Erst-Connects zählen nicht). Danach bleiben Reconnects und Profilwechsel im `STANDBY` stumm; Profilwechsel im `ACTIVE` sprechen normal weiter. |
| **Selbst-Aktivierung während des Startup-Greetings / `say()`** | Echo-Guard im `STANDBY` pausiert KWS und resettet den Stream, solange `playback_pending_frames > 0` oder `now < playback_until`. |
| **Fail-Open Privacy-Risiko bei Modell-/KWS-Fehler** | Durch expliziten Zustand **`FAILED` (Fail-Closed)** ausgeschlossen: kein Mikrofon-Audio verlässt das Gerät. |
| **Konflikt mit `LOCAL_VAD_ENABLED=false`** | Die gate-eigene `SileroVAD` läuft im `STANDBY` unabhängig von `LOCAL_VAD_ENABLED` (dieses steuert weiterhin nur Barge-in/Listening im aktiven Gespräch). |
| **Abgrenzung `enter_standby` vs. `go_to_sleep`** | `go_to_sleep` stoppt weiterhin die App. Das neue Tool `enter_standby` schaltet nur das `WakeWordGate` nach `finish_speaking()` zurück auf `STANDBY` und ist bei `WAKE_WORD_ENABLED=true` immer aktiv (wie `SystemTool`, unabhängig von Profil-Tool-Overrides; `WAKE_WORD_ENABLED` ist Teil von `_TOOLS_SIGNATURE`). |
| **Sample-Rate != 16 kHz** | `WakeWordGate` normalisiert eingehende Frames einheitlich auf Mono `int16` / `16000 Hz` (Resampling nur bei Abweichung, sonst No-Op). |
| **Plattform-Wheels (`sherpa-onnx`)** | `sherpa-onnx>=2.0.2` wird als Standard-Dependency in `pyproject.toml` aufgenommen und per `uv lock` für Linux (`x86_64`, `aarch64` / RPi CM4), macOS und Windows abgesichert. |
| **Gemini Live Video-Streaming im `STANDBY` (inkl. Erststart)** | `GeminiLiveHandler._video_sender_loop()` streamt bei `CAMERA_ENABLED=true` standardmäßig ~1 FPS JPEG-Frames an Gemini (Kosten ~\$0,002/Min. + 2-Min.-Session-Limit). Gelöst über ein `standby`-Flag am `ConversationHandler`, das bei `WAKE_WORD_ENABLED=true` bereits ab Sekunde 0 in `_install_handler()` auf `True` gesetzt wird (auch während des initialen Modell-Downloads), sodass eine stille Gemini-Live-Verbindung \$0 kostet. |
| **Server-Idle-Timeouts im `STANDBY`** | `LocalStream._run_handler_startup_loop()` reconnectet automatisch im Hintergrund; durch unterdrückte Reconnect-Greetings bleibt das für den Nutzer unsichtbar. |

---

## 7. Betroffene Module & Teststrategie (Grundlage für den Implementierungsplan)

### Neue Module
- `src/reachy_mini_conversation_app/audio/wake_word.py`
  - Modell-Download/Caching (SHA-256), ASCII-Normalisierung + SentencePiece-BPE-Tokenisierung (`WAKE_WORDS` -> `keywords.txt`), `SherpaWakeWordDetector`.
- `src/reachy_mini_conversation_app/audio/wake_word_gate.py`
  - Zustandsmaschine (`DISABLED` / `STANDBY` / `ACTIVE` / `FAILED`), Pre-Roll-Ringpuffer, eigene `SileroVAD`, Echo-Guard, Inaktivitäts-Timeout.
- `src/reachy_mini_conversation_app/tools/enter_standby.py`
  - Neues Tool zur expliziten Rückkehr in `STANDBY` (wartet auf `finish_speaking`, ruft Callback auf `LocalStream`).

### Anzupassende bestehende Module
- `pyproject.toml` & `uv.lock` – `sherpa-onnx` als Standard-Dependency.
- `src/reachy_mini_conversation_app/config.py` & `.env.example` – neue `WAKE_WORD_*`-Konfiguration & Validierung.
- `src/reachy_mini_conversation_app/conversation_handler.py` – `standby: bool = False`-Flag am Basis-Handler (steuert u. a. das Pausieren von Hintergrund-Input-Streams wie Video im Standby).
- `src/reachy_mini_conversation_app/tools/core_tools.py` – `ToolDependencies.enter_standby: Callable[[], dict[str, Any]] | None = None` (analog zu `go_to_sleep`).
- `src/reachy_mini_conversation_app/console.py` – Integration von `WakeWordGate` in `LocalStream.record_loop()`, Synchronisation von `handler.standby`, Motor-Feedback (`set_listening(True)`), einmaliges Startup-Greeting-Tracking über Reconnects, Verdrahtung des `enter_standby`-Callbacks.
- `src/reachy_mini_conversation_app/huggingface_realtime.py` & `src/reachy_mini_conversation_app/gemini_live.py` – optionales `suppress_startup_greeting`-Flag für Reconnects im Wakeword-Modus; in `gemini_live.py` zusätzlich Pausieren von `_video_sender_loop()` solange `self.standby` aktiv ist.
- `README.md` – Dokumentation der neuen Konfigurationsvariablen und des Wakeword-Modus (gemäß `AGENTS.md`).

### Teststrategie (`tests/`)
Alle Tests laufen offline und deterministisch ohne Mikrofon und ohne Modell-Downloads (Stubs/Mocks für `SileroVAD` und `SherpaWakeWordDetector`):
- `tests/audio/test_wake_word.py`: Parsing von `WAKE_WORDS`, ASCII-Normalisierung (`ä/ö/ü/ß`), `:score`/`#threshold`-Overrides, BPE-Tokenisierung, Überspringen ungültiger Varianten, Fail-Closed bei 0 gültigen Varianten.
- `tests/audio/test_wake_word_gate.py`:
  - `DISABLED`: transparentes Durchleiten.
  - `FAILED`: Fail-Closed, kein Frame erreicht den Handler.
  - `STANDBY`: KWS bleibt bei VAD=`False` inaktiv; bei VAD `False → True` wird Pre-Roll ohne Duplikate eingespeist; bei Treffer Wechsel auf `ACTIVE`, Feedback feuert, Wakeword-Frame wird nicht durchgeleitet, nachfolgende Frames schon.
  - Echo-Guard: keine KWS-Auswertung während aktivem Playback im `STANDBY`.
  - `ACTIVE`: Timeout nach `WAKE_WORD_TIMEOUT_SECONDS` (blockiert während Playback / aktiven Tools / `last_activity_time`-Updates); explizites `enter_standby()` schaltet zurück auf `STANDBY`.
- `tests/tools/test_enter_standby.py`: Verhalten von `EnterStandby` (mit/ohne aktivem Callback).
- `tests/test_gemini_live.py`: `_video_sender_loop()` sendet keine Video-Frames, solange `handler.standby` aktiv ist.
- `tests/test_config.py`: Parsing & Defaults aller `WAKE_WORD_*`-Variablen.

---

## 8. Spätere Erweiterungen (bewusst außerhalb v1)
- **Lazy Connect:** Backend-Session erst bei Wakeword aufbauen und im Standby schließen (vermeidet Server-Idle-Disconnects, schont Concurrent-Session-Limits sowie etwaige künftige zeitbasierte Standby-Tarife wie bei *Gemini Live Duplex 1*; erfordert Audio-Buffering während des Verbindungsaufbaus).
- **Web-UI & `settings_store.py`:** Laufzeit-Konfiguration von Wakeword, Varianten und Empfindlichkeit im Settings-Dashboard.
- **Akustisches Wake-Feedback:** Kurzer lokaler Bestätigungston (Chime) bei Aktivierung.
- **Mehrsprachige / eigene KWS-Modelle:** Unterstützung alternativer Sherpa-ONNX-Modelle (z. B. feingetunte deutsche Modelle).
