"""Mocked unit tests for the external smart home tools."""

import sys
import asyncio
import importlib.util
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest


_EXTERNAL_TOOLS_DIR = Path(__file__).parent / "external_tools"


def _ensure_core_tools_stub() -> None:
    if "reachy_mini_conversation_app.tools.core_tools" in sys.modules:
        return
    try:
        import reachy_mini_conversation_app.tools.core_tools  # noqa: F401, PLC0415
    except ImportError:
        class _Tool:
            pass

        class _ToolDependencies:
            pass

        stub_mod = SimpleNamespace(Tool=_Tool, ToolDependencies=_ToolDependencies)
        sys.modules["reachy_mini_conversation_app.tools.core_tools"] = stub_mod  # type: ignore[assignment]


def _load_module(module_name: str, filename: str) -> Any:
    _ensure_core_tools_stub()
    path = _EXTERNAL_TOOLS_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


smart_plugs = _load_module("test_ext_smart_plugs", "smart_plugs.py")
android_tv = _load_module("test_ext_android_tv", "android_tv.py")


class _FakePlug:
    def __init__(self, *, is_on: bool = False) -> None:
        self.is_on = is_on
        self.update = AsyncMock()
        self.turn_on = AsyncMock(side_effect=self._set_on)
        self.turn_off = AsyncMock(side_effect=self._set_off)
        self.disconnect = AsyncMock()

    async def _set_on(self) -> None:
        self.is_on = True

    async def _set_off(self) -> None:
        self.is_on = False


class _FakeInvalidAuth(Exception):
    pass


class _FakeRemote:
    def __init__(self, *args: Any, is_on: bool = False) -> None:
        self.args = args
        self.is_on = is_on
        self.async_generate_cert_if_missing = AsyncMock()
        self.async_start_pairing = AsyncMock()
        self.async_finish_pairing = AsyncMock()
        self.async_connect = AsyncMock()
        self.send_key_command = MagicMock()
        self.disconnect = MagicMock()


def test_smart_plug_on_off_status_no_power_w(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn plugs on/off and read status without returning power_w."""
    plug = _FakePlug(is_on=False)
    discover_single = AsyncMock(return_value=plug)
    fake_kasa = SimpleNamespace(
        Discover=SimpleNamespace(discover_single=discover_single),
        Credentials=lambda u, p: (u, p),
    )
    monkeypatch.setitem(sys.modules, "kasa", fake_kasa)
    monkeypatch.setenv("KASA_BOILER_HOST", "192.168.178.10")
    monkeypatch.setenv("KASA_COFFEE_HOST", "192.168.178.11")
    monkeypatch.delenv("KASA_USERNAME", raising=False)
    monkeypatch.delenv("KASA_PASSWORD", raising=False)

    tool = smart_plugs.ControlSmartPlug()
    deps = SimpleNamespace()

    result_on = asyncio.run(tool(deps, device="boiler", action="on"))
    assert result_on == {"device": "boiler", "state": "on"}
    assert "power_w" not in result_on
    discover_single.assert_awaited_with("192.168.178.10", credentials=None)

    result_status = asyncio.run(tool(deps, device="coffee_machine", action="status"))
    assert result_status == {"device": "coffee_machine", "state": "on"}

    result_off = asyncio.run(tool(deps, device="coffee_machine", action="off"))
    assert result_off == {"device": "coffee_machine", "state": "off"}
    assert plug.disconnect.await_count == 3


def test_smart_plug_optional_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass Credentials when both KASA_USERNAME and KASA_PASSWORD are set."""
    plug = _FakePlug(is_on=True)
    discover_single = AsyncMock(return_value=plug)
    fake_kasa = SimpleNamespace(
        Discover=SimpleNamespace(discover_single=discover_single),
        Credentials=lambda u, p: {"user": u, "pass": p},
    )
    monkeypatch.setitem(sys.modules, "kasa", fake_kasa)
    monkeypatch.setenv("KASA_COFFEE_HOST", "192.168.178.11")
    monkeypatch.setenv("KASA_USERNAME", "alice")
    monkeypatch.setenv("KASA_PASSWORD", "secret")

    tool = smart_plugs.ControlSmartPlug()
    result = asyncio.run(tool(SimpleNamespace(), device="coffee_machine", action="status"))
    assert result == {"device": "coffee_machine", "state": "on"}
    discover_single.assert_awaited_once_with(
        "192.168.178.11",
        credentials={"user": "alice", "pass": "secret"},
    )


def test_smart_plug_timeout_returns_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return an error dict when discovering a smart plug times out."""
    fake_kasa = SimpleNamespace(
        Discover=SimpleNamespace(discover_single=AsyncMock(side_effect=asyncio.TimeoutError)),
        Credentials=lambda u, p: (u, p),
    )
    monkeypatch.setitem(sys.modules, "kasa", fake_kasa)
    monkeypatch.setenv("KASA_BOILER_HOST", "192.168.178.10")

    tool = smart_plugs.ControlSmartPlug()
    result = asyncio.run(tool(SimpleNamespace(), device="boiler", action="on"))
    assert "error" in result
    assert "timeout" in result["error"]


def test_tv_idempotent_on_off_and_volume_clamp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify idempotent power toggles, volume step clamping, mute, and play_pause."""
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    cert_path.write_text("cert", encoding="utf-8")
    key_path.write_text("key", encoding="utf-8")

    remote = _FakeRemote(is_on=True)
    fake_mod = SimpleNamespace(
        AndroidTVRemote=lambda *args: remote,
        InvalidAuth=_FakeInvalidAuth,
    )
    monkeypatch.setitem(sys.modules, "androidtvremote2", fake_mod)
    monkeypatch.setenv("ANDROIDTV_HOST", "192.168.178.20")
    monkeypatch.setenv("ANDROIDTV_CERT_PATH", str(cert_path))
    monkeypatch.setenv("ANDROIDTV_KEY_PATH", str(key_path))
    android_tv._pairing_remote = None

    tool = android_tv.ControlTV()
    deps = SimpleNamespace()

    # Already on -> no POWER toggle
    assert asyncio.run(tool(deps, action="on")) == {"device": "tv", "state": "on", "changed": False}
    remote.send_key_command.assert_not_called()

    # Turn off -> sends POWER toggle
    assert asyncio.run(tool(deps, action="off")) == {"device": "tv", "state": "off", "changed": True}
    remote.send_key_command.assert_called_once_with("POWER")

    # Volume steps clamped to 1..5
    remote.send_key_command.reset_mock()
    assert asyncio.run(tool(deps, action="volume_up", steps=10)) == {
        "device": "tv",
        "action": "volume_up",
        "steps": 5,
    }
    assert remote.send_key_command.call_count == 5

    remote.send_key_command.reset_mock()
    assert asyncio.run(tool(deps, action="volume_down", steps=0)) == {
        "device": "tv",
        "action": "volume_down",
        "steps": 1,
    }
    remote.send_key_command.assert_called_once_with("VOLUME_DOWN")

    # Mute & play_pause
    remote.send_key_command.reset_mock()
    assert asyncio.run(tool(deps, action="mute")) == {"device": "tv", "action": "mute"}
    remote.send_key_command.assert_called_once_with("MUTE")

    remote.send_key_command.reset_mock()
    assert asyncio.run(tool(deps, action="play_pause")) == {"device": "tv", "action": "play_pause"}
    remote.send_key_command.assert_called_once_with("MEDIA_PLAY_PAUSE")


def test_tv_auto_pairing_and_pin_normalization(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Start pairing when certs are missing and normalize submitted PINs."""
    cert_path = tmp_path / ".certs" / "cert.pem"
    key_path = tmp_path / ".certs" / "key.pem"

    remote = _FakeRemote(is_on=False)
    fake_mod = SimpleNamespace(
        AndroidTVRemote=lambda *args: remote,
        InvalidAuth=_FakeInvalidAuth,
    )
    monkeypatch.setitem(sys.modules, "androidtvremote2", fake_mod)
    monkeypatch.setenv("ANDROIDTV_HOST", "192.168.178.20")
    monkeypatch.setenv("ANDROIDTV_CERT_PATH", str(cert_path))
    monkeypatch.setenv("ANDROIDTV_KEY_PATH", str(key_path))
    android_tv._pairing_remote = None

    tool = android_tv.ControlTV()
    deps = SimpleNamespace()

    start_res = asyncio.run(tool(deps, action="on"))
    assert start_res["status"] == "pairing_required"
    remote.async_generate_cert_if_missing.assert_awaited_once()
    remote.async_start_pairing.assert_awaited_once()

    finish_res = asyncio.run(tool(deps, action="pair", pin="a3-f9 1c"))
    assert finish_res == {"device": "tv", "status": "paired"}
    remote.async_finish_pairing.assert_awaited_once_with("A3F91C")
    assert android_tv._pairing_remote is None


def test_tv_invalid_auth_triggers_pairing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Restart pairing when connect raises InvalidAuth."""
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    cert_path.write_text("cert", encoding="utf-8")
    key_path.write_text("key", encoding="utf-8")

    failing_remote = _FakeRemote()
    failing_remote.async_connect = AsyncMock(side_effect=_FakeInvalidAuth)
    pairing_remote = _FakeRemote()
    instances = [failing_remote, pairing_remote]

    fake_mod = SimpleNamespace(
        AndroidTVRemote=lambda *args: instances.pop(0),
        InvalidAuth=_FakeInvalidAuth,
    )
    monkeypatch.setitem(sys.modules, "androidtvremote2", fake_mod)
    monkeypatch.setenv("ANDROIDTV_HOST", "192.168.178.20")
    monkeypatch.setenv("ANDROIDTV_CERT_PATH", str(cert_path))
    monkeypatch.setenv("ANDROIDTV_KEY_PATH", str(key_path))
    android_tv._pairing_remote = None

    tool = android_tv.ControlTV()
    res = asyncio.run(tool(SimpleNamespace(), action="status"))
    assert res["status"] == "pairing_required"
    pairing_remote.async_start_pairing.assert_awaited_once()
    android_tv._pairing_remote = None
