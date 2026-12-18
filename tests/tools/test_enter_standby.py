"""Tests for the enter_standby tool and its dynamic registration."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from reachy_mini_conversation_app import config
from reachy_mini_conversation_app.tools.core_tools import (
    ENTER_STANDBY_TOOL_NAME,
    ToolDependencies,
    _read_profile_tool_names,
)
from reachy_mini_conversation_app.tools.enter_standby import EnterStandby


@pytest.mark.asyncio
async def test_enter_standby_returns_error_when_callback_missing() -> None:
    """Calling enter_standby without a runtime callback returns an error payload."""
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    result = await EnterStandby()(deps)
    assert "error" in result


@pytest.mark.asyncio
async def test_enter_standby_invokes_callback_and_catches_errors() -> None:
    """enter_standby forwards to deps.enter_standby and degrades gracefully on exceptions."""
    deps = ToolDependencies(
        reachy_mini=MagicMock(),
        movement_manager=MagicMock(),
        enter_standby=lambda: {"status": "standby"},
    )
    assert await EnterStandby()(deps) == {"status": "standby"}

    def _boom() -> dict[str, Any]:
        raise RuntimeError("loop stopped")

    deps.enter_standby = _boom
    result = await EnterStandby()(deps)
    assert "error" in result
    assert "loop stopped" in result["error"]


def test_enter_standby_tool_registered_only_when_wake_word_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """enter_standby is always offered when WAKE_WORD_ENABLED=true and withheld otherwise."""
    monkeypatch.setattr(config.config, "WAKE_WORD_ENABLED", False)
    assert ENTER_STANDBY_TOOL_NAME not in _read_profile_tool_names(None)

    monkeypatch.setattr(config.config, "WAKE_WORD_ENABLED", True)
    assert ENTER_STANDBY_TOOL_NAME in _read_profile_tool_names(None)
