"""Live integration tests against the real Gemini Live Interactions API.

Skipped automatically when ``GEMINI_API_KEY`` is not set. Run explicitly with:
    uv run pytest tests/test_gemini_live_integration.py -m live -v
"""

import os
import wave
import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from numpy.typing import NDArray

from reachy_mini_conversation_app.config import refresh_runtime_config_from_env
from reachy_mini_conversation_app.streaming import AdditionalOutputs
from reachy_mini_conversation_app.gemini_live import GeminiLiveHandler
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


_AUDIO_DIR = Path(__file__).parent / "fixtures" / "audio"
_SAMPLE_RATE = 16000
_CHUNK_SAMPLES = 640  # 40 ms at 16 kHz

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set"),
]


def _load_wav_int16(path: Path) -> NDArray[np.int16]:
    with wave.open(str(path), "rb") as reader:
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == _SAMPLE_RATE
        return np.frombuffer(reader.readframes(reader.getnframes()), dtype=np.int16)


def _make_live_handler(monkeypatch: pytest.MonkeyPatch) -> GeminiLiveHandler:
    monkeypatch.setenv("REACHY_MINI_BACKEND", "gemini")
    refresh_runtime_config_from_env()
    deps = ToolDependencies(
        reachy_mini=MagicMock(),
        movement_manager=MagicMock(),
        camera_enabled=False,
    )
    handler = GeminiLiveHandler(deps)
    handler.suppress_startup_greeting = True
    return handler


async def _collect_audio_and_text(
    handler: GeminiLiveHandler,
    timeout_s: float = 20.0,
) -> tuple[int, list[str]]:
    audio_frames = 0
    texts: list[str] = []
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        try:
            item = await asyncio.wait_for(handler.output_queue.get(), timeout=0.5)
        except asyncio.TimeoutError:
            if audio_frames > 0 and texts:
                break
            continue
        if isinstance(item, tuple):
            audio_frames += 1
        elif isinstance(item, AdditionalOutputs):
            for msg in item.args:
                if msg.get("role") == "assistant" and isinstance(msg.get("content"), str):
                    texts.append(msg["content"])
        if audio_frames > 0 and texts:
            break
    return audio_frames, texts


@pytest.mark.asyncio
async def test_live_gemini_text_turn_returns_audio_and_transcript(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real Live Interactions session accepts say() and emits assistant audio and transcript."""
    handler = _make_live_handler(monkeypatch)
    task = asyncio.create_task(handler.start_up())
    try:
        await asyncio.wait_for(handler._connected_event.wait(), timeout=15.0)
        await handler.say("Reply with one short sentence saying hello.")
        audio_frames, texts = await _collect_audio_and_text(handler)
        assert audio_frames > 0, "expected assistant audio output from Gemini Live Interactions"
        assert texts, "expected assistant transcript output from Gemini Live Interactions"
    finally:
        await handler.shutdown()
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass


@pytest.mark.asyncio
async def test_live_gemini_audio_roundtrip_with_wav_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Streaming generated 16 kHz speech into receive() triggers an audio + transcript reply."""
    handler = _make_live_handler(monkeypatch)
    pcm = _load_wav_int16(_AUDIO_DIR / "hello_gemini.wav")
    task = asyncio.create_task(handler.start_up())
    try:
        await asyncio.wait_for(handler._connected_event.wait(), timeout=15.0)
        for offset in range(0, pcm.size, _CHUNK_SAMPLES):
            chunk = pcm[offset : offset + _CHUNK_SAMPLES]
            await handler.receive((_SAMPLE_RATE, chunk))
            await asyncio.sleep(0.02)
        audio_frames, texts = await _collect_audio_and_text(handler)
        assert audio_frames > 0, "expected assistant audio reply to streamed WAV input"
        assert texts, "expected assistant transcript reply to streamed WAV input"
    finally:
        await handler.shutdown()
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
