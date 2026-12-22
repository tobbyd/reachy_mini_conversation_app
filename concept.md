# Konzept: Lokale Smart-Home-Steuerung für Reachy

## 1. Ziel & Rahmenbedingungen

Reachy soll folgende Geräte direkt im lokalen WLAN steuern können:

| Gerät | Typ / Modell | Funktion |
|---|---|---|
| Heißwasserboiler | TP-Link Kasa **KP115** | Ein-/Ausschalten, Schaltzustand (`on`/`off`) |
| Kaffeemaschine | TP-Link Kasa **HS110** | Ein-/Ausschalten, Schaltzustand (`on`/`off`) |
| Fernseher | TV über **Chromecast mit Android TV / Google TV** | Ein-/Ausschalten (via HDMI-CEC), Status, Mute, Lautstärke (`steps` 1–5), Play/Pause |

**Rahmenbedingungen:**
- **Kein Home Assistant**
- **Kein separater Zusatzserver** (keine eigene MCP-Server-Instanz)
- **Einmalige Integration für beide Backends:** Hugging Face Realtime und Gemini Live

---

## 2. Architektur

Beide Backends ([`huggingface_realtime.py`](src/reachy_mini_conversation_app/huggingface_realtime.py) und [`gemini_live.py`](src/reachy_mini_conversation_app/gemini_live.py)) beziehen ihre Tools über dieselbe Pipeline (`get_tool_specs()` / `initialize_tools()` in [`core_tools.py`](src/reachy_mini_conversation_app/tools/core_tools.py)). Ein lokales `Tool` steht daher automatisch beiden Backends zur Verfügung.

**Festgelegter Ablageort:** External-Tools-Verzeichnis (`REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY`, konkret `external_content/external_tools/`).
- Sauber vom Kern-Repo getrennt (keine Merge-Konflikte bei App-Updates; `external_content/external_tools/*` ist bereits in `.gitignore` enthalten).
- Aktivierung per Profil über die Web-UI (**Tools → Tool access**) oder über `AUTOLOAD_EXTERNAL_TOOLS=1`.
- Abhängigkeiten (`python-kasa`, `androidtvremote2`) werden in der laufenden Python-Umgebung installiert, ohne `pyproject.toml`, `uv.lock` oder `.gitignore` zu ändern.

```text
[Spracheingabe]
      │
      ▼
[Hugging Face Realtime  |  Gemini Live]
      │  (gemeinsame Tool-Pipeline in core_tools.py)
      ▼
[external_content/external_tools/]
   ├── control_smart_plug  ──▶ python-kasa       ──▶ KP115 (Heißwasserboiler)
   │                                             ──▶ HS110 (Kaffeemaschine)
   └── control_tv          ──▶ androidtvremote2  ──▶ Chromecast (HDMI-CEC → TV)
```

---

## 3. Geräte & Protokolle

### 3.1 TP-Link Kasa KP115 & HS110
- **Bibliothek:** `python-kasa` (nativ `asyncio`, passt direkt zu `async def __call__`).
- **Protokoll:** Klassische Kasa-Steckdosen nutzen das lokale Kasa-Protokoll (TCP Port 9999) ohne Cloud-Abhängigkeit.
  - **Standard:** kein Login erforderlich (leere `KASA_USERNAME` / `KASA_PASSWORD`).
  - **Fallback:** optionale Unterstützung von `KASA_USERNAME` / `KASA_PASSWORD` aus `.env`, falls eine neuere Firmware lokale Authentifizierung erzwingt.
- **Rückgabewert:** Bewusst nur der Schaltzustand (`on`/`off`), keine Leistungs-/Watt-Abfrage.

### 3.2 Fernseher via Chromecast mit Android TV / Google TV
- **Bibliothek:** `androidtvremote2` (nativ `asyncio`, kein ADB / Entwicklermodus nötig).
- **Mechanismus:** Sendet echte Fernbedienungs-Events (`POWER`, `MUTE`, `VOLUME_UP`, `VOLUME_DOWN`, `MEDIA_PLAY_PAUSE`). Der Chromecast weckt bzw. stoppt den Fernseher über **HDMI-CEC**.
- **Verbindungs-Lebenszyklus:** Pro Tool-Call kurz verbinden, Befehl senden und sauber schließen (kein dauerhafter Hintergrund-Task, ca. 0,3–1 s Latenz).
- **Idempotenz bei `on`/`off`:** Da `POWER` auf dem Chromecast ein Toggle-Signal ist, prüft das Tool vorab `is_on` und sendet `POWER` nur dann, wenn der Zielzustand noch nicht erreicht ist.
- **Lautstärke:** `VOLUME_UP` / `VOLUME_DOWN` unterstützt optionales `steps` (Standard `1`, Werte außerhalb `1..5` werden still auf `1..5` geclampt). *(Hinweis: Wie stark sich die Lautstärke pro Tastendruck ändert, hängt von der Chromecast-Einstellung für Lautstärke/CEC ab.)*
- **Authentifizierung & Pairing:** Einmaliges TLS-Zertifikat-Pairing per 6-stelligem Hex-Code auf dem TV-Bildschirm; Zertifikat und Schlüssel werden unter `external_content/external_tools/.certs/` abgelegt (durch `.gitignore` bereits abgedeckt).
  - **Automatisch & per Tool:** Fehlt ein Zertifikat (oder liefert der Chromecast `InvalidAuth`), startet `control_tv` automatisch `async_start_pairing()`, hält die Pairing-Session im Modul-Zustand offen und gibt `{"status": "pairing_required", ...}` zurück.
  - **Bestätigung gegen Hörfehler:** Reachy liest den verstandenen Code einmal vor und fragt kurz nach (*„Stimmt der Code A-3-F-9-1-C?“* – einfaches *Ja* oder *Nein* zur Korrektur). Erst nach *Ja* ruft Reachy `control_tv(action="pair", pin="...")` auf (Leerzeichen/Bindestriche werden bereinigt, Großbuchstaben erzwungen).
  - **CLI-Fallback:** `pair_android_tv.py` bleibt als Alternative vorhanden, falls die Spracherkennung bei einem Hex-Code hakt.

---

## 4. Tool-Design

Tool-Namen, Beschreibungen und JSON-Keys/Werte bleiben durchgehend auf **Englisch** (passend zum übrigen Repository; beide Backends verstehen und antworten trotzdem problemlos auf Deutsch). Die Schemas sind bewusst flach (`string`, `enum`, `integer`, `required`) für zuverlässige Konvertierung durch `_convert_schema_types()` in [`gemini_live.py`](src/reachy_mini_conversation_app/gemini_live.py).

### Tool 1: `control_smart_plug`
- **`needs_response`:** `True` (kurze sprachliche Bestätigung durch Reachy)
- **Parameter:**
  - `device` (`string`, enum, required): `"boiler"` | `"coffee_machine"`
  - `action` (`string`, enum, required): `"on"` | `"off"` | `"status"`
- **Rückgabe (Beispiele):**
  - Erfolg: `{"device": "coffee_machine", "state": "on"}`
  - Fehler: `{"error": "coffee_machine unreachable (timeout after 5s)"}`

### Tool 2: `control_tv`
- **`needs_response`:** `True`
- **Parameter:**
  - `action` (`string`, enum, required): `"on"` | `"off"` | `"status"` | `"mute"` | `"volume_up"` | `"volume_down"` | `"play_pause"` | `"pair"`
  - `steps` (`integer`, optional, default `1`): nur für `"volume_up"` / `"volume_down"`; Werte `< 1` oder `> 5` werden still auf `1..5` geclampt.
  - `pin` (`string`, optional): 6-stelliger Hex-Code vom TV-Bildschirm, nur für `action="pair"` (wird erst nach kurzer Rückbestätigung durch den Nutzer übergeben; ohne `pin` startet `action="pair"` eine neue Pairing-Session).
- **Rückgabe (Beispiele):**
  - Erfolg (`on`/`off`): `{"device": "tv", "state": "on", "changed": true}`
  - Bereits im Zielzustand: `{"device": "tv", "state": "off", "changed": false}`
  - Lautstärke: `{"device": "tv", "action": "volume_up", "steps": 3}`
  - Medien/Mute: `{"device": "tv", "action": "play_pause"}`
  - Pairing nötig/gestartet: `{"device": "tv", "status": "pairing_required", "message": "Pairing code is shown on the TV. Ask the user to read it, repeat it back for confirmation, then call action='pair' with pin."}`
  - Pairing abgeschlossen: `{"device": "tv", "status": "paired"}`
  - Fehler: `{"error": "tv remote failed: ..."}`

### Fehlerbehandlung
Gemäß Repo-Konvention (`AGENTS.md`):
- Fehler werden über `logger.warning(...)` / `logger.error(...)` protokolliert.
- Jedes Tool gibt im Fehlerfall `{"error": "..."}` zurück statt eine Exception in den Realtime-Loop zu werfen.
- Verbindungs- und Befehlstimeout: **max. 5 Sekunden** pro Aufruf, damit ein nicht erreichbares Gerät die Konversation nicht blockiert.

---

## 5. Konfiguration & Sicherheit

### Umgebungsvariablen (`.env`)
```env
# Kasa Smart Plugs (feste IPs über DHCP-Reservierung im Router)
KASA_BOILER_HOST=192.168.178.xx
KASA_COFFEE_HOST=192.168.178.yy
# Optional (nur falls eine neuere Firmware lokale Authentifizierung erzwingt):
# KASA_USERNAME=
# KASA_PASSWORD=

# Chromecast mit Android TV / Google TV
ANDROIDTV_HOST=192.168.178.zz
ANDROIDTV_CERT_PATH=./external_content/external_tools/.certs/androidtv_cert.pem
ANDROIDTV_KEY_PATH=./external_content/external_tools/.certs/androidtv_key.pem
```

### Sicherheitshinweise
- **Heißwasserboiler (KP115) & Kaffeemaschine (HS110):** Keine technische Sperre im Tool selbst (einfaches Schema). Stattdessen folgendes **Prompt-Snippet** in die Anweisungen des genutzten Profils übernehmen:
  > *Before turning on the hot water boiler (`device="boiler"`, `action="on"`) or the coffee machine (`device="coffee_machine"`, `action="on"`), briefly ask the user for confirmation first.*
  > *When pairing the TV (`control_tv` with `action="pair"`), read the heard pairing code back to the user and wait for a yes/no confirmation before sending it.*
- **Keine Secrets im Git:** Durch den Ordner `external_content/external_tools/.certs/` sind Zertifikat und Key bereits über die bestehende Regel `external_content/external_tools/*` in `.gitignore` ausgeschlossen – keine Anpassung an `.gitignore` nötig.
- **Feste IPs statt Broadcast-Discovery:** Schneller, deterministisch und unabhängig von Multicast/WLAN-Problemen.

---

## 6. Abhängigkeiten

Für die Umsetzung werden zwei Pakete in der lokalen venv benötigt:
- `python-kasa`
- `androidtvremote2`

`pyproject.toml` und `uv.lock` bleiben unverändert, da die Tools extern liegen.

---

## 7. Geplante Dateistruktur

```text
external_content/
├── external_tools/
│   ├── .certs/
│   │   ├── androidtv_cert.pem   # lokal erzeugt beim Pairing (bereits gitignored)
│   │   └── androidtv_key.pem    # lokal erzeugt beim Pairing (bereits gitignored)
│   ├── smart_plugs.py           # control_smart_plug (KP115 & HS110 via python-kasa)
│   └── android_tv.py            # control_tv (Chromecast via androidtvremote2)
├── pair_android_tv.py           # CLI-Fallback für das PIN-Pairing
└── test_smart_home_tools.py     # lokale pytest-Tests mit Mocks (Repo & CI bleiben unberührt)
```

*(Hinweis: `pair_android_tv.py` und `test_smart_home_tools.py` liegen bewusst **außerhalb** von `external_tools/`, damit `AUTOLOAD_EXTERNAL_TOOLS=1` sie nicht als Tool-Module zu laden versucht.)*

---

## 8. Einmalige Vorbereitung vor der Nutzung

1. **Feste IPs** im Router für KP115, HS110 und Chromecast vergeben (DHCP-Reservierung).
2. **HDMI-CEC** am Fernseher und Chromecast aktiviert lassen (funktioniert bereits).
3. **Abhängigkeiten installieren:** `python-kasa` und `androidtvremote2` in die App-venv installieren.
4. **`.env` befüllen** und die Tools im Profil aktivieren (Web-UI **Tools → Tool access** oder `AUTOLOAD_EXTERNAL_TOOLS=1`).
5. **Prompt-Snippet** (Abschnitt 5) für Boiler, Kaffeemaschine und TV-Pairing-Bestätigung in das genutzte Profil einfügen.
6. **Android-TV-Pairing:** Beim ersten TV-Befehl automatisch per Sprache starten (Code vorlesen → bestätigen lassen) oder alternativ `pair_android_tv.py` im Terminal ausführen.

---

## 9. Testplan

1. **Lokale Unit-Tests** (`pytest external_content/test_smart_home_tools.py` mit Mocks):
   - `control_smart_plug`: `on`, `off`, `status` für `boiler` und `coffee_machine`; Rückgabe nur `device`/`state` (ohne `power_w`); optionales Login-Handling bei gesetztem `KASA_USERNAME`/`KASA_PASSWORD`.
   - `control_tv`: Idempotenz bei `on`/`off`, `steps` (Default `1`, Clamp auf `1..5`) für `volume_up`/`volume_down`, `mute`, `play_pause`, automatischer Pairing-Start bei fehlendem Zertifikat/`InvalidAuth`, PIN-Bereinigung und Abschluss via `action="pair"`.
   - Fehlerpfade: Timeout / Verbindungsfehler liefert `{"error": "..."}` ohne Exception.
2. **Manueller LAN-Test:** Alle drei Geräte einmal direkt im Heimnetz ansprechen.
3. **Backend-Test:** Sprachbefehle mit **Hugging Face Realtime** und **Gemini Live** testen (inkl. Rückfrage bei Boiler, Kaffeemaschine und Pairing-Code).

---

## 10. Abgestimmte Entscheidungen

| Thema | Entscheidung |
|---|---|
| Ablageort | Externe Tools unter `external_content/external_tools/` (unabhängig vom Core-Repo) |
| Zertifikate | `external_content/external_tools/.certs/` (bereits durch `.gitignore` abgedeckt) |
| Steckdosen-Sicherheit | Prompt-Snippet im bestehenden Profil (kurz nachfragen bei Boiler & Kaffeemaschine); Tool schaltet direkt |
| Kasa-Login | Optional `KASA_USERNAME`/`KASA_PASSWORD` aus `.env` (leer = klassisches TCP/9999) |
| TV-Funktionsumfang | `on`, `off`, `status`, `mute`, `volume_up`, `volume_down`, `play_pause`, `pair` |
| TV-Pairing | Automatisch bei fehlendem Zertifikat/`InvalidAuth` und per `action="pair"`; Code einmal per *Ja*/*Nein* bestätigen lassen; `pair_android_tv.py` als CLI-Fallback |
| Lautstärke-Schritte | Optionaler Parameter `steps` (Default `1`, still auf `1..5` geclampt) |
| Energiemessung | Keine Watt-Abfrage, nur Schaltzustand (`on`/`off`) |
| Adressierung | Feste IPs in `.env` (DHCP-Reservierung im Router) |
| TV-Verbindung | Pro Tool-Call kurz verbinden, senden, sauber schließen (offene Pairing-Session nur temporär im Speicher) |
| Sprache der Tools | Tool-Namen, Beschreibungen und JSON-Keys/Werte auf Englisch |
| Unit-Tests | Lokale `pytest`-Tests mit Mocks unter `external_content/` (CI unberührt) |
