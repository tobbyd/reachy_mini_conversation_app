import time
import asyncio
import logging
from enum import Enum
from typing import Protocol
from pathlib import Path
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.streaming import audio_to_int16
from reachy_mini_conversation_app.audio.local_vad import SileroVAD
from reachy_mini_conversation_app.audio.wake_word import SherpaWakeWordDetector
from reachy_mini_conversation_app.conversation_handler import AudioFrame


logger = logging.getLogger(__name__)

_TARGET_SAMPLE_RATE = 16000
_TAIL_PADDING_SAMPLES = 5120  # 320 ms of silence at 16 kHz for Zipformer chunk_size=16


class WakeWordState(Enum):
    """Lifecycle states of the backend-independent wake word audio gate."""

    DISABLED = "disabled"
    STANDBY = "standby"
    ACTIVE = "active"
    FAILED = "failed"


class VadDetector(Protocol):
    """Minimal local VAD contract used by WakeWordGate."""

    def process(self, audio: NDArray[np.int16], sample_rate: int) -> bool:
        """Return whether speech is active for the given 16 kHz mono PCM frame."""
        ...

    def reset(self) -> None:
        """Reset internal VAD state."""
        ...


class WakeWordDetector(Protocol):
    """Minimal streaming keyword spotter contract used by WakeWordGate."""

    def accept_audio(self, samples_float32: NDArray[np.float32], sample_rate: int = _TARGET_SAMPLE_RATE) -> str | None:
        """Process 16 kHz float32 mono audio and return a matched keyword, or None."""
        ...

    def reset(self) -> None:
        """Reset internal KWS stream state."""
        ...


def _normalize_to_mono_16k(frame: AudioFrame) -> NDArray[np.int16]:
    """Convert an incoming audio frame to 1D 16 kHz mono int16 PCM."""
    sample_rate, audio = frame
    if audio.size == 0:
        return np.empty(0, dtype=np.int16)

    if audio.ndim == 2:
        if audio.shape[1] > audio.shape[0]:
            audio = audio.T
        if audio.shape[1] > 1:
            audio = audio[:, 0]

    mono = audio_to_int16(audio).reshape(-1)
    if sample_rate == _TARGET_SAMPLE_RATE or mono.size == 0:
        return mono

    target_len = max(1, int(round(mono.size * _TARGET_SAMPLE_RATE / sample_rate)))
    x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    resampled = np.interp(x_new, x_old, mono.astype(np.float64))
    return np.clip(resampled, -32768, 32767).astype(np.int16)


class WakeWordGate:
    """Backend-independent VAD-gated wake word filter placed upstream of ConversationHandler."""

    def __init__(
        self,
        *,
        enabled: bool,
        wake_words: str = "",
        timeout_s: float = 45.0,
        threshold: float = 0.25,
        score: float = 1.5,
        pre_roll_ms: int = 400,
        model_dir: str | Path | None = None,
        vad_factory: Callable[[], VadDetector] | None = None,
        detector_factory: Callable[[], WakeWordDetector] | None = None,
        on_state_change: Callable[[WakeWordState], None] | None = None,
        on_wake: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Configure the wake word gate without loading ONNX models until initialize()."""
        self._enabled = enabled
        self._wake_words = wake_words
        self._timeout_s = timeout_s
        self._threshold = threshold
        self._score = score
        self._max_pre_roll_samples = max(0, int(pre_roll_ms * (_TARGET_SAMPLE_RATE // 1000)))
        self._model_dir = Path(model_dir).expanduser() if model_dir else None
        self._vad_factory = vad_factory
        self._detector_factory = detector_factory
        self._on_state_change = on_state_change
        self._on_wake = on_wake
        self._clock = clock

        self._state = WakeWordState.STANDBY if enabled else WakeWordState.DISABLED
        self._vad: VadDetector | None = None
        self._detector: WakeWordDetector | None = None
        self._executor: ThreadPoolExecutor | None = None

        self._pre_roll_chunks: deque[NDArray[np.int16]] = deque()
        self._pre_roll_samples = 0
        self._vad_speaking = False
        self._activated_at = 0.0
        self._last_busy_time = 0.0
        self._tail_padding = np.zeros(_TAIL_PADDING_SAMPLES, dtype=np.float32)

    @property
    def state(self) -> WakeWordState:
        """Return the current gate state."""
        return self._state

    @property
    def is_blocking(self) -> bool:
        """Return whether microphone audio and background video should be gated."""
        return self._state in (WakeWordState.STANDBY, WakeWordState.FAILED)

    def _set_state(self, new_state: WakeWordState) -> None:
        if self._state == new_state:
            return
        previous = self._state
        self._state = new_state
        logger.info("Wake word gate state: %s -> %s", previous.value, new_state.value)
        if self._on_state_change is not None:
            try:
                self._on_state_change(new_state)
            except Exception as exc:
                logger.warning("Wake word state observer failed: %s", exc)

    def _append_pre_roll(self, samples: NDArray[np.int16]) -> None:
        if self._max_pre_roll_samples <= 0 or samples.size == 0:
            return
        self._pre_roll_chunks.append(samples)
        self._pre_roll_samples += samples.size
        while self._pre_roll_samples > self._max_pre_roll_samples and self._pre_roll_chunks:
            excess = self._pre_roll_samples - self._max_pre_roll_samples
            oldest = self._pre_roll_chunks[0]
            if oldest.size <= excess:
                self._pre_roll_chunks.popleft()
                self._pre_roll_samples -= oldest.size
            else:
                self._pre_roll_chunks[0] = oldest[excess:]
                self._pre_roll_samples -= excess

    def _consume_pre_roll(self) -> NDArray[np.int16]:
        if not self._pre_roll_chunks:
            return np.empty(0, dtype=np.int16)
        merged = np.concatenate(tuple(self._pre_roll_chunks))
        self._pre_roll_chunks.clear()
        self._pre_roll_samples = 0
        return merged

    def _clear_standby_buffers(self) -> None:
        self._pre_roll_chunks.clear()
        self._pre_roll_samples = 0
        self._vad_speaking = False
        if self._vad is not None:
            self._vad.reset()

    def _load_models(self) -> tuple[VadDetector, WakeWordDetector]:
        vad: VadDetector = self._vad_factory() if self._vad_factory is not None else SileroVAD()
        detector: WakeWordDetector = (
            self._detector_factory()
            if self._detector_factory is not None
            else SherpaWakeWordDetector(
                self._wake_words,
                keywords_score=self._score,
                keywords_threshold=self._threshold,
                model_dir=self._model_dir,
            )
        )
        return vad, detector

    async def initialize(self) -> WakeWordState:
        """Load local VAD and Sherpa-ONNX KWS models; enter FAILED (fail-closed) on error."""
        if not self._enabled:
            self._set_state(WakeWordState.DISABLED)
            return self._state

        try:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wake-word-kws")
            loop = asyncio.get_running_loop()
            self._vad, self._detector = await loop.run_in_executor(self._executor, self._load_models)
            self._set_state(WakeWordState.STANDBY)
        except Exception as exc:
            logger.error(
                "Wake word initialization failed; failing closed (microphone gated): %s",
                exc,
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
            self._vad = None
            self._detector = None
            self._set_state(WakeWordState.FAILED)
        return self._state

    async def _run_kws_accept(self, samples_float32: NDArray[np.float32]) -> str | None:
        detector = self._detector
        if detector is None or samples_float32.size == 0:
            return None
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, detector.accept_audio, samples_float32, _TARGET_SAMPLE_RATE)

    async def _run_kws_reset(self) -> None:
        detector = self._detector
        if detector is None:
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, detector.reset)

    def _activate(self, keyword: str) -> None:
        now = self._clock()
        self._activated_at = now
        self._last_busy_time = now
        self._clear_standby_buffers()
        self._set_state(WakeWordState.ACTIVE)
        logger.info("Wake word detected: %r", keyword)
        if self._on_wake is not None:
            try:
                self._on_wake(keyword)
            except Exception as exc:
                logger.warning("Wake word activation callback failed: %s", exc)

    def enter_standby(self) -> bool:
        """Transition from ACTIVE back to STANDBY; return whether the state changed."""
        if self._state != WakeWordState.ACTIVE:
            return False
        self._clear_standby_buffers()
        if self._detector is not None:
            if self._executor is not None:
                self._executor.submit(self._detector.reset)
            else:
                self._detector.reset()
        self._set_state(WakeWordState.STANDBY)
        return True

    def check_timeout(self, *, is_playing: bool, last_activity_time: float, has_active_tools: bool) -> bool:
        """Return to STANDBY when ACTIVE inactivity exceeds the configured timeout."""
        if self._state != WakeWordState.ACTIVE or self._timeout_s <= 0:
            return False

        now = self._clock()
        if is_playing or has_active_tools:
            self._last_busy_time = now
            return False

        latest_activity = max(self._activated_at, last_activity_time, self._last_busy_time)
        if now - latest_activity >= self._timeout_s:
            logger.info("Wake word inactivity timeout (%.1fs) reached; returning to standby", self._timeout_s)
            return self.enter_standby()
        return False

    async def process_frame(
        self,
        frame: AudioFrame,
        *,
        is_playing: bool,
        last_activity_time: float,
        has_active_tools: bool,
    ) -> bool:
        """Process one microphone frame and return whether it should be forwarded to the backend."""
        if self._state == WakeWordState.DISABLED:
            return True
        if self._state == WakeWordState.FAILED:
            return False
        if self._state == WakeWordState.ACTIVE:
            if self.check_timeout(
                is_playing=is_playing,
                last_activity_time=last_activity_time,
                has_active_tools=has_active_tools,
            ):
                return False
            return True

        # STANDBY state
        if is_playing:
            if self._vad_speaking or self._pre_roll_samples > 0:
                self._clear_standby_buffers()
                await self._run_kws_reset()
            return False

        if self._vad is None or self._detector is None:
            return False

        mono_16k = _normalize_to_mono_16k(frame)
        if mono_16k.size == 0:
            return False

        speech = self._vad.process(mono_16k, _TARGET_SAMPLE_RATE)
        if not speech:
            if self._vad_speaking:
                self._vad_speaking = False
                tail_chunk = np.concatenate((mono_16k.astype(np.float32) / 32768.0, self._tail_padding))
                matched = await self._run_kws_accept(tail_chunk)
                if matched:
                    self._activate(matched)
                else:
                    await self._run_kws_reset()
            else:
                self._append_pre_roll(mono_16k)
            return False

        if not self._vad_speaking:
            self._vad_speaking = True
            pre_roll = self._consume_pre_roll()
            combined = np.concatenate((pre_roll, mono_16k)) if pre_roll.size > 0 else mono_16k
            kws_audio = combined.astype(np.float32) / 32768.0
        else:
            kws_audio = mono_16k.astype(np.float32) / 32768.0

        matched = await self._run_kws_accept(kws_audio)
        if matched:
            self._activate(matched)
        return False

    def close(self) -> None:
        """Shut down the KWS worker thread pool."""
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
