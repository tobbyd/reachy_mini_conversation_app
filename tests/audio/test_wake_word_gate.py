"""Tests for the backend-independent WakeWordGate state machine."""

import numpy as np
import pytest
from numpy.typing import NDArray

from reachy_mini_conversation_app.audio.wake_word_gate import WakeWordGate, WakeWordState


class _StubVad:
    def __init__(self, responses: list[bool]) -> None:
        self._responses = list(responses)
        self.reset_calls = 0

    def process(self, audio: NDArray[np.int16], sample_rate: int) -> bool:
        assert sample_rate == 16000
        return self._responses.pop(0) if self._responses else False

    def reset(self) -> None:
        self.reset_calls += 1


class _StubDetector:
    def __init__(self, responses: list[str | None] | None = None) -> None:
        self._responses = list(responses or [])
        self.received: list[NDArray[np.float32]] = []
        self.reset_calls = 0

    def accept_audio(self, samples_float32: NDArray[np.float32], sample_rate: int = 16000) -> str | None:
        assert sample_rate == 16000
        self.received.append(samples_float32.copy())
        return self._responses.pop(0) if self._responses else None

    def reset(self) -> None:
        self.reset_calls += 1


def _frame(value: int, length: int = 512, sample_rate: int = 16000) -> tuple[int, NDArray[np.int16]]:
    return (sample_rate, np.full(length, value, dtype=np.int16))


@pytest.mark.asyncio
async def test_disabled_gate_forwards_all_frames_without_loading_models() -> None:
    """When disabled, frames pass straight through and no models are constructed."""
    loaded = False

    def _fail_load() -> _StubVad:
        nonlocal loaded
        loaded = True
        raise AssertionError("should not be called")

    gate = WakeWordGate(enabled=False, vad_factory=_fail_load)
    assert await gate.initialize() == WakeWordState.DISABLED
    assert not loaded
    assert not gate.is_blocking
    assert await gate.process_frame(_frame(1), is_playing=False, last_activity_time=0.0, has_active_tools=False)


@pytest.mark.asyncio
async def test_failed_initialization_fails_closed() -> None:
    """If model loading fails while enabled, the gate enters FAILED and blocks all audio."""

    def _boom() -> _StubDetector:
        raise RuntimeError("download failed")

    gate = WakeWordGate(enabled=True, vad_factory=lambda: _StubVad([]), detector_factory=_boom)
    assert await gate.initialize() == WakeWordState.FAILED
    assert gate.is_blocking
    assert not await gate.process_frame(_frame(1), is_playing=False, last_activity_time=0.0, has_active_tools=False)
    gate.close()


@pytest.mark.asyncio
async def test_standby_vad_gating_pre_roll_and_wake_activation() -> None:
    """KWS stays idle during silence, receives pre-roll once on speech onset, and activates on match."""
    vad = _StubVad([False, False, True])
    detector = _StubDetector(["HEY REACHY"])
    woken: list[str] = []
    states: list[WakeWordState] = []

    gate = WakeWordGate(
        enabled=True,
        pre_roll_ms=100,  # 1600 samples max
        vad_factory=lambda: vad,
        detector_factory=lambda: detector,
        on_wake=woken.append,
        on_state_change=states.append,
    )
    await gate.initialize()

    # Two silent frames: buffered in pre-roll, KWS never called
    assert not await gate.process_frame(
        _frame(100, 512), is_playing=False, last_activity_time=0.0, has_active_tools=False
    )
    assert not await gate.process_frame(
        _frame(200, 512), is_playing=False, last_activity_time=0.0, has_active_tools=False
    )
    assert len(detector.received) == 0

    # Speech onset frame: pre-roll (1024 samples) + current frame (512 samples) = 1536 samples, no duplicates
    assert not await gate.process_frame(
        _frame(300, 512), is_playing=False, last_activity_time=0.0, has_active_tools=False
    )
    assert len(detector.received) == 1
    assert detector.received[0].size == 1536
    assert woken == ["HEY REACHY"]
    assert gate.state == WakeWordState.ACTIVE
    assert not gate.is_blocking

    # Subsequent frames forward directly to the backend
    assert await gate.process_frame(_frame(400, 512), is_playing=False, last_activity_time=0.0, has_active_tools=False)
    assert len(detector.received) == 1
    gate.close()


@pytest.mark.asyncio
async def test_tail_padding_on_vad_speech_end_can_trigger_wake_or_reset() -> None:
    """VAD True->False feeds 320 ms silence tail-padding before resetting KWS."""
    vad = _StubVad([True, False, True, False])
    detector = _StubDetector([None, None, None, "HEY REACHY"])

    gate = WakeWordGate(enabled=True, vad_factory=lambda: vad, detector_factory=lambda: detector)
    await gate.initialize()

    # Speech then silence with no match -> tail padding sent and detector reset
    await gate.process_frame(_frame(100, 512), is_playing=False, last_activity_time=0.0, has_active_tools=False)
    await gate.process_frame(_frame(0, 512), is_playing=False, last_activity_time=0.0, has_active_tools=False)
    assert len(detector.received) == 2
    assert detector.received[1].size == 512 + 5120
    assert detector.reset_calls == 1
    assert gate.state == WakeWordState.STANDBY

    # Second speech then silence where tail-padding completes the wake word -> ACTIVE
    await gate.process_frame(_frame(100, 512), is_playing=False, last_activity_time=0.0, has_active_tools=False)
    await gate.process_frame(_frame(0, 512), is_playing=False, last_activity_time=0.0, has_active_tools=False)
    assert gate.state == WakeWordState.ACTIVE
    gate.close()


@pytest.mark.asyncio
async def test_echo_guard_pauses_vad_and_kws_during_playback_in_standby() -> None:
    """Playback in STANDBY clears pre-roll and prevents self-triggering."""
    vad = _StubVad([True])
    detector = _StubDetector(["HEY REACHY"])
    gate = WakeWordGate(enabled=True, vad_factory=lambda: vad, detector_factory=lambda: detector)
    await gate.initialize()

    assert not await gate.process_frame(
        _frame(500, 512), is_playing=True, last_activity_time=0.0, has_active_tools=False
    )
    assert len(detector.received) == 0
    assert gate.state == WakeWordState.STANDBY
    gate.close()


@pytest.mark.asyncio
async def test_active_timeout_respects_playback_tools_activity_and_muted_checks() -> None:
    """Inactivity timeout holds during playback/tools and triggers via check_timeout even without frames."""
    now = 100.0
    vad = _StubVad([True])
    detector = _StubDetector(["HEY REACHY"])
    gate = WakeWordGate(
        enabled=True,
        timeout_s=30.0,
        vad_factory=lambda: vad,
        detector_factory=lambda: detector,
        clock=lambda: now,
    )
    await gate.initialize()

    await gate.process_frame(_frame(100, 512), is_playing=False, last_activity_time=100.0, has_active_tools=False)
    assert gate.state == WakeWordState.ACTIVE

    # Still within timeout
    now = 120.0
    assert not gate.check_timeout(is_playing=False, last_activity_time=100.0, has_active_tools=False)
    assert gate.state == WakeWordState.ACTIVE

    # Past 30s, but assistant is playing -> stays ACTIVE and refreshes busy clock
    now = 135.0
    assert not gate.check_timeout(is_playing=True, last_activity_time=100.0, has_active_tools=False)
    assert gate.state == WakeWordState.ACTIVE

    # 20s after playback ended, a background tool is still running -> stays ACTIVE
    now = 155.0
    assert not gate.check_timeout(is_playing=False, last_activity_time=100.0, has_active_tools=True)
    assert gate.state == WakeWordState.ACTIVE

    # 30s after tool finished, even with no frames arriving -> returns to STANDBY
    now = 185.0
    assert gate.check_timeout(is_playing=False, last_activity_time=100.0, has_active_tools=False)
    assert gate.state == WakeWordState.STANDBY
    gate.close()


@pytest.mark.asyncio
async def test_explicit_enter_standby_transitions_active_to_standby() -> None:
    """Explicit enter_standby switches ACTIVE -> STANDBY and is a no-op when already STANDBY."""
    vad = _StubVad([True])
    detector = _StubDetector(["HEY REACHY"])
    gate = WakeWordGate(enabled=True, vad_factory=lambda: vad, detector_factory=lambda: detector)
    await gate.initialize()

    await gate.process_frame(_frame(100, 512), is_playing=False, last_activity_time=0.0, has_active_tools=False)
    assert gate.state == WakeWordState.ACTIVE
    assert gate.enter_standby() is True
    assert gate.state == WakeWordState.STANDBY
    assert gate.enter_standby() is False
    gate.close()


def test_normalize_to_mono_16k_handles_empty_stereo_and_resampling() -> None:
    """Frame normalization handles empty arrays, stereo downmix, and 48 kHz resampling."""
    from reachy_mini_conversation_app.audio.wake_word_gate import _normalize_to_mono_16k

    assert _normalize_to_mono_16k((16000, np.empty(0, dtype=np.int16))).size == 0

    stereo_48k = np.full((960, 2), 1200, dtype=np.int16)
    mono_16k = _normalize_to_mono_16k((48000, stereo_48k))
    assert mono_16k.ndim == 1
    assert mono_16k.size == 320
    assert mono_16k.dtype == np.int16


@pytest.mark.asyncio
async def test_pre_roll_ring_buffer_trims_oldest_samples() -> None:
    """Pre-roll buffer keeps only the most recent pre_roll_ms samples on speech onset."""
    vad = _StubVad([False, False, False, True])
    detector = _StubDetector([None])
    gate = WakeWordGate(
        enabled=True,
        pre_roll_ms=50,  # 800 samples at 16 kHz
        vad_factory=lambda: vad,
        detector_factory=lambda: detector,
    )
    await gate.initialize()

    for val in (1000, 2000, 3000):
        await gate.process_frame(_frame(val, 512), is_playing=False, last_activity_time=0.0, has_active_tools=False)
    await gate.process_frame(_frame(4000, 512), is_playing=False, last_activity_time=0.0, has_active_tools=False)

    assert len(detector.received) == 1
    assert detector.received[0].size == 800 + 512
    gate.close()
