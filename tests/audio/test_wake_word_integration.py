"""Integration tests for real SileroVAD + Sherpa-ONNX KWS using generated WAV fixtures.

Opt-in because first run downloads the Sherpa-ONNX KWS and Silero VAD ONNX models:
    WAKE_WORD_INTEGRATION=1 uv run pytest tests/audio/test_wake_word_integration.py -m integration -v
"""

import os
import wave
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from reachy_mini_conversation_app.audio.wake_word_gate import WakeWordGate, WakeWordState


_AUDIO_DIR = Path(__file__).parent.parent / "fixtures" / "audio"
_SAMPLE_RATE = 16000
_CHUNK_SAMPLES = 512  # 32 ms, matches SileroVAD chunk size

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("WAKE_WORD_INTEGRATION") != "1",
        reason="Set WAKE_WORD_INTEGRATION=1 to run real Sherpa-ONNX/Silero VAD tests",
    ),
]


def _load_wav_int16(path: Path) -> NDArray[np.int16]:
    with wave.open(str(path), "rb") as reader:
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == _SAMPLE_RATE
        return np.frombuffer(reader.readframes(reader.getnframes()), dtype=np.int16)


@pytest.mark.asyncio
async def test_real_wake_word_gate_triggers_on_hey_reachy_and_ignores_silence() -> None:
    """Real SileroVAD + Sherpa-ONNX ignores silence.wav and activates on hey_reachy.wav."""
    woken: list[str] = []
    gate = WakeWordGate(
        enabled=True,
        wake_words="Hey Reachy, Hey Richie",
        threshold=0.25,
        score=1.5,
        pre_roll_ms=400,
        on_wake=woken.append,
    )
    try:
        state = await gate.initialize()
        assert state == WakeWordState.STANDBY

        for negative_name in ("silence.wav", "hello_gemini.wav"):
            samples = _load_wav_int16(_AUDIO_DIR / negative_name)
            for offset in range(0, samples.size, _CHUNK_SAMPLES):
                chunk = samples[offset : offset + _CHUNK_SAMPLES]
                forwarded = await gate.process_frame(
                    (_SAMPLE_RATE, chunk),
                    is_playing=False,
                    last_activity_time=0.0,
                    has_active_tools=False,
                )
                assert not forwarded
            assert gate.state == WakeWordState.STANDBY, f"unexpected wake on {negative_name}"
            assert woken == []

        hey_reachy = _load_wav_int16(_AUDIO_DIR / "hey_reachy.wav")
        for offset in range(0, hey_reachy.size, _CHUNK_SAMPLES):
            chunk = hey_reachy[offset : offset + _CHUNK_SAMPLES]
            await gate.process_frame(
                (_SAMPLE_RATE, chunk),
                is_playing=False,
                last_activity_time=0.0,
                has_active_tools=False,
            )
            if gate.state == WakeWordState.ACTIVE:
                break

        assert gate.state == WakeWordState.ACTIVE, "expected Sherpa-ONNX KWS to detect hey_reachy.wav"
        assert woken == ["HEY REACHY"]
    finally:
        gate.close()
