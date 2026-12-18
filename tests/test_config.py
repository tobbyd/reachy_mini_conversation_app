"""Tests for configuration helpers."""

import sys
import subprocess

import pytest

from reachy_mini_conversation_app import config


@pytest.mark.parametrize(
    "raw_value, expected",
    [
        ("45", 45.0),
        ("", config.DEFAULT_APP_TIMEOUT_MINUTES),  # unset/blank falls back to the default
        ("soon", config.DEFAULT_APP_TIMEOUT_MINUTES),  # unparseable falls back to the default
        ("0", None),  # non-positive disables the watchdog
        ("-1", None),
    ],
)
def test_resolve_app_timeout_minutes(monkeypatch, raw_value, expected) -> None:
    """The env timeout parses to minutes, falls back to the default, or disables on non-positive."""
    monkeypatch.setenv(config.APP_TIMEOUT_MINUTES_ENV, raw_value)

    assert config.resolve_app_timeout_minutes() == expected


@pytest.mark.parametrize(
    "raw_language, expected_language",
    [(None, "auto"), ("", "auto"), (" \t ", "auto"), ("auto", "auto"), ("en", "en"), (" zh ", "zh")],
)
def test_transcription_language_at_startup_and_reload(
    monkeypatch: pytest.MonkeyPatch, raw_language: str | None, expected_language: str
) -> None:
    """Startup and environment reloads default to auto while preserving explicit languages."""
    if raw_language is None:
        monkeypatch.delenv(config.REALTIME_TRANSCRIPTION_LANGUAGE_ENV, raising=False)
    else:
        monkeypatch.setenv(config.REALTIME_TRANSCRIPTION_LANGUAGE_ENV, raw_language)
    monkeypatch.setenv("PYTHONPATH", str(config.PROJECT_ROOT / "src"))

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from reachy_mini_conversation_app.config import config; "
            f"assert config.REALTIME_TRANSCRIPTION_LANGUAGE == {expected_language!r}",
        ],
        check=True,
    )

    monkeypatch.setattr(config.config, "REALTIME_TRANSCRIPTION_LANGUAGE", "stale")
    config.refresh_runtime_config_from_env()

    assert config.config.REALTIME_TRANSCRIPTION_LANGUAGE == expected_language


@pytest.mark.parametrize("name", ["LOCAL_VAD_ENABLED", "LOCAL_BARGE_IN_ENABLED", "GESTURES_ENABLED"])
@pytest.mark.parametrize("raw_value, expected", [(None, True), ("true", True), ("false", False)])
def test_speech_and_gesture_flags_default_on_and_follow_environment(
    monkeypatch: pytest.MonkeyPatch, name: str, raw_value: str | None, expected: bool
) -> None:
    """Local detection, barge-in and gestures are on by default and follow an explicit environment value."""
    if raw_value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, raw_value)
    monkeypatch.setattr(config.config, name, not expected)
    config.refresh_runtime_config_from_env()
    assert getattr(config.config, name) is expected


@pytest.mark.parametrize(
    "raw_value, expected",
    [
        (None, "when_sure"),
        ("every_sentence", "every_sentence"),
        (" When-Unsure ", "when_unsure"),
        ("lots", "when_sure"),
    ],
)
def test_gestures_level_follows_environment(
    monkeypatch: pytest.MonkeyPatch, raw_value: str | None, expected: str
) -> None:
    """GESTURES_LEVEL defaults to the shipped level, is forgiving about spelling and ignores unknown values."""
    if raw_value is None:
        monkeypatch.delenv("GESTURES_LEVEL", raising=False)
    else:
        monkeypatch.setenv("GESTURES_LEVEL", raw_value)
    monkeypatch.setattr(config.config, "GESTURES_LEVEL", "unset")
    config.refresh_runtime_config_from_env()
    assert config.config.GESTURES_LEVEL == expected


def test_wake_word_config_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wake word config defaults safely and picks up valid environment overrides."""
    for env_name in (
        config.WAKE_WORD_ENABLED_ENV,
        config.WAKE_WORDS_ENV,
        config.WAKE_WORD_TIMEOUT_SECONDS_ENV,
        config.WAKE_WORD_THRESHOLD_ENV,
        config.WAKE_WORD_SCORE_ENV,
        config.WAKE_WORD_PRE_ROLL_MS_ENV,
        config.WAKE_WORD_MODEL_DIR_ENV,
    ):
        monkeypatch.delenv(env_name, raising=False)

    config.refresh_runtime_config_from_env()
    assert config.config.WAKE_WORD_ENABLED is False
    assert config.config.WAKE_WORDS == config.DEFAULT_WAKE_WORDS
    assert config.config.WAKE_WORD_TIMEOUT_SECONDS == config.DEFAULT_WAKE_WORD_TIMEOUT_SECONDS
    assert config.config.WAKE_WORD_THRESHOLD == config.DEFAULT_WAKE_WORD_THRESHOLD
    assert config.config.WAKE_WORD_SCORE == config.DEFAULT_WAKE_WORD_SCORE
    assert config.config.WAKE_WORD_PRE_ROLL_MS == config.DEFAULT_WAKE_WORD_PRE_ROLL_MS
    assert config.config.WAKE_WORD_MODEL_DIR is None

    monkeypatch.setenv(config.WAKE_WORD_ENABLED_ENV, "true")
    monkeypatch.setenv(config.WAKE_WORDS_ENV, "Hey Reachy, Hallo Ritschi")
    monkeypatch.setenv(config.WAKE_WORD_TIMEOUT_SECONDS_ENV, "30")
    monkeypatch.setenv(config.WAKE_WORD_THRESHOLD_ENV, "0.4")
    monkeypatch.setenv(config.WAKE_WORD_SCORE_ENV, "2.0")
    monkeypatch.setenv(config.WAKE_WORD_PRE_ROLL_MS_ENV, "500")
    monkeypatch.setenv(config.WAKE_WORD_MODEL_DIR_ENV, "/tmp/kws-model")

    config.refresh_runtime_config_from_env()
    assert config.config.WAKE_WORD_ENABLED is True
    assert config.config.WAKE_WORDS == "Hey Reachy, Hallo Ritschi"
    assert config.config.WAKE_WORD_TIMEOUT_SECONDS == 30.0
    assert config.config.WAKE_WORD_THRESHOLD == 0.4
    assert config.config.WAKE_WORD_SCORE == 2.0
    assert config.config.WAKE_WORD_PRE_ROLL_MS == 500
    assert config.config.WAKE_WORD_MODEL_DIR == "/tmp/kws-model"


def test_wake_word_config_invalid_numeric_values_fall_back_to_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Out-of-range or unparseable wake word numeric env vars fall back to defaults."""
    monkeypatch.setenv(config.WAKE_WORD_TIMEOUT_SECONDS_ENV, "not-a-number")
    monkeypatch.setenv(config.WAKE_WORD_THRESHOLD_ENV, "1.5")
    monkeypatch.setenv(config.WAKE_WORD_SCORE_ENV, "-0.5")
    monkeypatch.setenv(config.WAKE_WORD_PRE_ROLL_MS_ENV, "-10")

    config.refresh_runtime_config_from_env()
    assert config.config.WAKE_WORD_TIMEOUT_SECONDS == config.DEFAULT_WAKE_WORD_TIMEOUT_SECONDS
    assert config.config.WAKE_WORD_THRESHOLD == config.DEFAULT_WAKE_WORD_THRESHOLD
    assert config.config.WAKE_WORD_SCORE == config.DEFAULT_WAKE_WORD_SCORE
    assert config.config.WAKE_WORD_PRE_ROLL_MS == config.DEFAULT_WAKE_WORD_PRE_ROLL_MS
