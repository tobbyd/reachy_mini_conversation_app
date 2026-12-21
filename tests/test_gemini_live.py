"""Behavior tests for the Gemini Live handler (mocked Gemini session, no real API)."""

import time
import base64
import asyncio
import logging
from types import SimpleNamespace
from typing import Any, Callable, AsyncIterator
from unittest.mock import AsyncMock, MagicMock, call

import pytest

import reachy_mini_conversation_app.gemini_live as gemini_mod
import reachy_mini_conversation_app.idle_policy as idle_policy_mod
import reachy_mini_conversation_app.conversation_handler as conv_mod
from reachy_mini_conversation_app.streaming import AdditionalOutputs
from reachy_mini_conversation_app.gemini_live import GeminiLiveHandler
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.tool_constants import ToolState
from reachy_mini_conversation_app.tools.background_tool_manager import ToolNotification


def _server_content(**kwargs: Any) -> SimpleNamespace:
    defaults = {
        "model_turn": None,
        "turn_complete": None,
        "interrupted": None,
        "grounding_metadata": None,
        "generation_complete": None,
        "input_transcription": None,
        "output_transcription": None,
        "url_context_metadata": None,
        "turn_complete_reason": None,
        "waiting_for_input": None,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _response(server_content: Any = None, tool_call: Any = None) -> SimpleNamespace:
    return SimpleNamespace(server_content=server_content, tool_call=tool_call)


async def _wait_for(predicate: Callable[[], bool], timeout: float = 1.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("Timed out waiting for condition")


class _FakeSession:
    def __init__(self, events: list[SimpleNamespace], stop_event: asyncio.Event) -> None:
        self._events = list(events)
        self._stop_event = stop_event
        self.sent: list[dict[str, Any]] = []

    async def cancel(self) -> None:
        self._stop_event.set()

    async def send(self, event: dict[str, Any]) -> None:
        self.sent.append(event)

    async def receive(self) -> AsyncIterator[SimpleNamespace]:
        for event in self._events:
            yield event
        await self._stop_event.wait()


class _FakeConnectContext:
    def __init__(self, session: _FakeSession) -> None:
        self._session = session

    async def __aenter__(self) -> _FakeSession:
        return self._session

    async def __aexit__(self, *_args: object) -> bool:
        return False


class _FakeLiveClient:
    def __init__(self, session: _FakeSession) -> None:
        async def _create(**_kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(id="interaction-1")

        self.aio = SimpleNamespace(
            interactions=SimpleNamespace(
                create=_create,
                connect=lambda _id, **_kwargs: _FakeConnectContext(session),
            )
        )


def _make_handler(
    monkeypatch: pytest.MonkeyPatch,
    startup_voice: str | None = None,
) -> GeminiLiveHandler:
    """Build a Gemini handler with the gemini backend selected and mocked deps."""
    monkeypatch.setattr(gemini_mod, "get_backend", lambda: "gemini")
    monkeypatch.setattr(gemini_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(gemini_mod, "get_session_voice", lambda: "Kore")
    monkeypatch.setattr(gemini_mod, "get_tool_specs", lambda: [])
    movement_manager = MagicMock()
    movement_manager.is_idle.return_value = False
    robot = SimpleNamespace(media=SimpleNamespace(audio=None))
    deps = ToolDependencies(
        reachy_mini=robot,
        movement_manager=movement_manager,
    )
    handler = GeminiLiveHandler(deps, startup_voice=startup_voice)
    monkeypatch.setattr(type(handler.tool_manager), "start_up", MagicMock())
    monkeypatch.setattr(type(handler.tool_manager), "shutdown", AsyncMock())
    return handler


@pytest.mark.asyncio
async def test_gemini_turn_buffers_transcripts_and_emits_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini turns should emit one transcript per role and audio frames on the queue."""
    handler = _make_handler(monkeypatch)
    handler.last_activity_time = 1.0

    audio_bytes = b"\x00\x00\x10\x00" * 256
    session = _FakeSession(
        events=[
            SimpleNamespace(event_type="output.transcript.start", transcript_id="u1", source="user"),
            SimpleNamespace(event_type="output.transcript.delta", transcript_id="u1", text="How's it going, Reachy?"),
            SimpleNamespace(event_type="output.transcript.stop", transcript_id="u1"),
            SimpleNamespace(
                event_type="output.audio.append",
                data=base64.b64encode(audio_bytes).decode("ascii"),
            ),
            SimpleNamespace(event_type="output.transcript.start", transcript_id="a1", source="model"),
            SimpleNamespace(event_type="output.transcript.delta", transcript_id="a1", text="Doing"),
            SimpleNamespace(event_type="output.transcript.delta", transcript_id="a1", text=" great."),
            SimpleNamespace(event_type="output.transcript.stop", transcript_id="a1"),
            SimpleNamespace(event_type="output.audio.stop"),
        ],
        stop_event=handler._stop_event,
    )
    handler.client = _FakeLiveClient(session)

    task = asyncio.create_task(handler._run_live_session())
    await _wait_for(lambda: handler.output_queue.qsize() >= 3)

    handler._stop_event.set()
    await asyncio.wait_for(task, timeout=1.0)

    outputs = []
    while not handler.output_queue.empty():
        outputs.append(handler.output_queue.get_nowait())

    transcript_messages = [
        message
        for output in outputs
        if isinstance(output, AdditionalOutputs)
        for message in output.args
        if isinstance(message.get("content"), str)
    ]

    assert transcript_messages == [
        {"role": "user", "content": "How's it going, Reachy?"},
        {"role": "assistant", "content": "Doing great."},
    ]
    assert handler.last_activity_time > 1.0
    assert any(isinstance(output, tuple) for output in outputs), "audio output was not emitted"
    movement_manager = handler.deps.movement_manager
    movement_manager.set_listening.assert_has_calls([call(True), call(False)])
    assert movement_manager.set_listening.call_args_list[-1] == call(False)


@pytest.mark.asyncio
async def test_gemini_live_session_queues_startup_greeting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemini sessions should send the profile greeting as the first text input event."""
    monkeypatch.setattr(gemini_mod, "get_session_greeting_prompt", lambda: "Greet me like a tiny stage host.")

    handler = _make_handler(monkeypatch)
    session = _FakeSession([], handler._stop_event)
    handler.client = _FakeLiveClient(session)

    task = asyncio.create_task(handler._run_live_session())
    await _wait_for(lambda: len(session.sent) == 1)

    handler._stop_event.set()
    await asyncio.wait_for(task, timeout=1.0)

    assert session.sent[0] == {
        "event_type": "input",
        "content": [{"type": "text", "text": "Greet me like a tiny stage host."}],
    }
    assert handler._startup_greeting_sent is True


@pytest.mark.asyncio
async def test_gemini_startup_greeting_missing_client_content_warns_once(
    monkeypatch: pytest.MonkeyPatch,
    caplog: Any,
) -> None:
    """Gemini sessions without send() fail softly with a warning."""
    monkeypatch.setattr(gemini_mod, "get_session_greeting_prompt", lambda: "Greet the user.")

    handler = _make_handler(monkeypatch)
    handler.session = SimpleNamespace()

    with caplog.at_level(logging.WARNING):
        await handler._send_startup_greeting_prompt()

    assert "Failed to queue Gemini startup greeting prompt" in caplog.text


@pytest.mark.asyncio
async def test_gemini_camera_tool_sends_snapshot_and_returns_json_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Camera tool should push the snapshot via input.video.append and return a JSON-safe tool result."""
    monkeypatch.setattr(gemini_mod, "get_backend", lambda: "gemini")
    deps = ToolDependencies(
        reachy_mini=MagicMock(),
        movement_manager=MagicMock(),
        camera_enabled=True,
    )
    handler = GeminiLiveHandler(deps)
    session = _FakeSession([], handler._stop_event)
    handler.session = session

    expected_b64 = base64.b64encode(b"jpeg-bytes").decode("ascii")
    await handler._handle_tool_result(
        ToolNotification(
            id="call_camera_1",
            tool_name="camera",
            is_idle_tool_call=False,
            status=ToolState.COMPLETED,
            result={"b64_im": expected_b64},
        )
    )

    assert session.sent == [
        {"event_type": "input.video.append", "data": expected_b64, "mime_type": "image/jpeg"},
        {
            "event_type": "function_result",
            "call_id": "call_camera_1",
            "name": "camera",
            "result": {"status": "image_captured"},
            "is_error": False,
        },
    ]

    outputs = []
    while not handler.output_queue.empty():
        outputs.append(handler.output_queue.get_nowait())

    tool_messages = [
        message
        for output in outputs
        if isinstance(output, AdditionalOutputs)
        for message in output.args
        if isinstance(message.get("content"), str)
    ]
    assert tool_messages == [
        {
            "role": "assistant",
            "content": '{"status": "image_captured"}',
        }
    ]


@pytest.mark.asyncio
async def test_emit_triggers_idle_through_shared_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemini drives idle behavior through the shared base emit and threshold, not the old 15s cadence."""
    movement_manager = MagicMock()
    movement_manager.is_idle.return_value = True
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=movement_manager)
    handler = GeminiLiveHandler(deps)

    send_idle_signal = AsyncMock()
    monkeypatch.setattr(handler, "send_idle_signal", send_idle_signal)
    monkeypatch.setattr(conv_mod, "wait_for_item", AsyncMock(return_value=None))

    # Idle well past the old Gemini-only 15s cadence but under the shared threshold: must not fire.
    handler.last_activity_time = time.monotonic() - (handler.IDLE_BEHAVIOR_THRESHOLD_S - 30.0)
    handler.last_idle_behavior_time = time.monotonic() - (handler.IDLE_BEHAVIOR_THRESHOLD_S + 10.0)
    await handler.emit()
    send_idle_signal.assert_not_awaited()

    # Past the shared threshold: fires once.
    handler.last_activity_time = time.monotonic() - (handler.IDLE_BEHAVIOR_THRESHOLD_S + 10.0)
    await handler.emit()
    send_idle_signal.assert_awaited_once()


@pytest.mark.asyncio
async def test_gemini_idle_signal_starts_local_tool_without_model_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemini idle behavior should not send an idle text turn to the model."""
    monkeypatch.setattr(gemini_mod, "get_backend", lambda: "gemini")
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    handler = GeminiLiveHandler(deps)
    session = _FakeSession([], handler._stop_event)
    handler.session = session
    monkeypatch.setattr(
        idle_policy_mod, "choose_idle_tool_call", lambda _available: ("idle_do_nothing", {"reason": "test"})
    )
    start_tool = AsyncMock(return_value=SimpleNamespace(tool_id="idle_do_nothing-idle-1"))
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    await handler.send_idle_signal(16.0)

    assert session.sent == []
    start_tool.assert_awaited_once()
    start_kwargs = start_tool.await_args.kwargs
    assert start_kwargs["is_idle_tool_call"] is True
    assert start_kwargs["tool_call_routine"].tool_name == "idle_do_nothing"
    assert start_kwargs["tool_call_routine"].args_json_str == '{"reason": "test"}'
    outputs = []
    while not handler.output_queue.empty():
        outputs.append(handler.output_queue.get_nowait())
    tool_messages = [
        message
        for output in outputs
        if isinstance(output, AdditionalOutputs)
        for message in output.args
        if isinstance(message.get("content"), str)
    ]
    assert tool_messages == [
        {
            "role": "assistant",
            "content": (
                '🛠️ Idle tool idle_do_nothing with args {"reason": "test"}. '
                "The tool is now running. Tool ID: idle_do_nothing-idle-1"
            ),
        }
    ]


@pytest.mark.asyncio
async def test_gemini_idle_emit_updates_idle_clock_without_refreshing_activity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini idle behavior should not postpone app inactivity timeout."""
    monkeypatch.setattr(gemini_mod, "get_backend", lambda: "gemini")
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    deps.movement_manager.is_idle.return_value = True
    handler = GeminiLiveHandler(deps)
    now = time.monotonic()
    previous_activity_time = now - (handler.IDLE_BEHAVIOR_THRESHOLD_S + 1.0)
    previous_idle_behavior_time = now - (handler.IDLE_BEHAVIOR_THRESHOLD_S + 1.0)
    handler.last_activity_time = previous_activity_time
    handler.last_idle_behavior_time = previous_idle_behavior_time
    send_idle_signal = AsyncMock()
    monkeypatch.setattr(handler, "send_idle_signal", send_idle_signal)
    monkeypatch.setattr(conv_mod, "wait_for_item", AsyncMock(return_value=None))

    await handler.emit()

    send_idle_signal.assert_awaited_once()
    assert handler.last_activity_time == previous_activity_time
    assert handler.last_idle_behavior_time > previous_idle_behavior_time


@pytest.mark.asyncio
async def test_gemini_idle_tool_result_is_not_sent_to_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Locally selected Gemini idle tool completions should not send function responses."""
    monkeypatch.setattr(gemini_mod, "get_backend", lambda: "gemini")
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    handler = GeminiLiveHandler(deps)
    session = _FakeSession([], handler._stop_event)
    handler.session = session

    await handler._handle_tool_result(
        ToolNotification(
            id="idle-call",
            tool_name="idle_do_nothing",
            is_idle_tool_call=True,
            status=ToolState.COMPLETED,
            result={"status": "idle"},
        )
    )

    assert session.sent == []


@pytest.mark.asyncio
async def test_apply_personality_preserves_manual_voice_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Applying a profile should keep a manually selected Gemini voice active."""
    monkeypatch.setattr(gemini_mod, "get_backend", lambda: "gemini")
    monkeypatch.setattr(gemini_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(gemini_mod, "get_session_voice", lambda: "Kore")
    monkeypatch.setattr("reachy_mini_conversation_app.config.set_custom_profile", lambda _profile: None)

    handler = GeminiLiveHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.session = object()
    handler._voice_override = "Orus"
    restart = AsyncMock()
    monkeypatch.setattr(handler, "_restart_session", restart)

    status = await handler.apply_personality("mars_rover")

    assert status == "Applied personality and restarted Gemini session."
    assert handler.get_current_voice() == "Orus"
    restart.assert_awaited_once()


@pytest.mark.asyncio
async def test_apply_personality_forces_tool_registry_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Applying a profile must rebuild the tool roster even when the profile name is unchanged."""
    monkeypatch.setattr(gemini_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(gemini_mod, "get_session_voice", lambda: "Kore")
    monkeypatch.setattr("reachy_mini_conversation_app.config.set_custom_profile", lambda _profile: None)
    reload = MagicMock()
    monkeypatch.setattr(gemini_mod, "initialize_tools", reload)

    handler = GeminiLiveHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.session = object()
    monkeypatch.setattr(handler, "_restart_session", AsyncMock())

    await handler.apply_personality("example")

    reload.assert_called_once_with(force=True)


def test_handler_uses_startup_voice_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemini handler startup should restore a persisted startup voice."""
    monkeypatch.setattr(gemini_mod, "get_backend", lambda: "gemini")
    handler = GeminiLiveHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()),
        startup_voice="Orus",
    )

    assert handler.get_current_voice() == "Orus"


def test_copy_preserves_current_voice_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Copied Gemini handlers should keep the current voice override."""
    monkeypatch.setattr(gemini_mod, "get_backend", lambda: "gemini")
    handler = GeminiLiveHandler(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()),
        startup_voice="Orus",
    )
    handler._voice_override = "Zephyr"

    copied_handler = handler.copy()

    assert copied_handler.get_current_voice() == "Zephyr"


@pytest.mark.asyncio
async def test_get_available_voices_returns_gemini_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_available_voices should return the Gemini voice catalog when gemini backend is selected."""
    monkeypatch.setattr(gemini_mod, "get_backend", lambda: "gemini")
    handler = GeminiLiveHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    voices = await handler.get_available_voices()
    assert "Kore" in voices
    assert "Zephyr" in voices
    assert "Aiden" not in voices


@pytest.mark.asyncio
async def test_video_sender_loop_pauses_while_in_standby() -> None:
    """Gemini video sender does not stream JPEG frames while handler.standby is True."""
    robot = MagicMock()
    robot.media.get_frame_jpeg.return_value = b"jpeg-bytes"
    deps = ToolDependencies(reachy_mini=robot, movement_manager=MagicMock(), camera_enabled=True)
    handler = GeminiLiveHandler(deps)
    handler.session = AsyncMock()
    handler.standby = True

    async def _stop_after_one_tick() -> None:
        await asyncio.sleep(0.05)
        handler._stop_event.set()

    await asyncio.gather(handler._video_sender_loop(), _stop_after_one_tick())
    handler.session.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_startup_greeting_skipped_when_suppressed(monkeypatch: pytest.MonkeyPatch) -> None:
    """suppress_startup_greeting prevents sending the greeting prompt on reconnects."""
    monkeypatch.setattr(gemini_mod, "get_session_greeting_prompt", lambda: "Say hello!")
    handler = GeminiLiveHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    handler.session = AsyncMock()
    handler.suppress_startup_greeting = True

    await handler._send_startup_greeting_prompt()
    handler.session.send.assert_not_awaited()
    assert handler._startup_greeting_sent is True


@pytest.mark.asyncio
async def test_receive_normalizes_stereo_and_resamples_to_16k_base64() -> None:
    """receive() converts stereo/48kHz audio to 16kHz mono int16 base64 input.audio.append events."""
    import numpy as np

    handler = GeminiLiveHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    session = _FakeSession([], handler._stop_event)
    handler.session = session

    stereo_48k = np.full((960, 2), 1000, dtype=np.int16)
    await handler.receive((48000, stereo_48k))

    assert len(session.sent) == 1
    event = session.sent[0]
    assert event["event_type"] == "input.audio.append"
    decoded = np.frombuffer(base64.b64decode(event["data"]), dtype=np.int16)
    assert decoded.size == 320  # 960 * (16000 / 48000)


@pytest.mark.asyncio
async def test_say_and_shutdown_use_live_interactions_protocol() -> None:
    """say() sends a text input event and shutdown() cancels the session and clears output_queue."""
    handler = GeminiLiveHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    session = _FakeSession([], handler._stop_event)
    handler.session = session

    await handler.say("Hello there")
    assert session.sent == [{"event_type": "input", "content": [{"type": "text", "text": "Hello there"}]}]

    await handler.output_queue.put(AdditionalOutputs({"role": "assistant", "content": "stale"}))
    await handler.shutdown()
    assert handler.session is None
    assert handler._stop_event.is_set()
    assert handler.output_queue.empty()


@pytest.mark.asyncio
async def test_function_call_event_starts_background_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """function_call events dispatch to BackgroundToolManager with serialized JSON args."""
    handler = _make_handler(monkeypatch)
    start_tool = AsyncMock(return_value=SimpleNamespace(tool_id="get_time-1"))
    monkeypatch.setattr(type(handler.tool_manager), "start_tool", start_tool)

    await handler._handle_function_call_event(
        SimpleNamespace(event_type="function_call", name="get_time", call_id="c1", arguments={"tz": "UTC"})
    )

    start_tool.assert_awaited_once()
    kwargs = start_tool.await_args.kwargs
    assert kwargs["call_id"] == "c1"
    assert kwargs["tool_call_routine"].tool_name == "get_time"
    assert kwargs["tool_call_routine"].args_json_str == '{"tz": "UTC"}'


@pytest.mark.asyncio
async def test_run_live_session_reconnects_on_requires_reconnection(monkeypatch: pytest.MonkeyPatch) -> None:
    """interaction.requires_reconnection opens a fresh WebSocket on the same interaction id."""
    handler = _make_handler(monkeypatch)
    connected_ids: list[str] = []
    sessions = [
        _FakeSession([SimpleNamespace(event_type="interaction.requires_reconnection")], handler._stop_event),
        _FakeSession([SimpleNamespace(event_type="interaction.completed")], handler._stop_event),
    ]

    async def _create(**_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(id="interaction-reconnect-1")

    def _connect(interaction_id: str, **_kwargs: Any) -> _FakeConnectContext:
        connected_ids.append(interaction_id)
        return _FakeConnectContext(sessions.pop(0))

    handler.client = SimpleNamespace(
        aio=SimpleNamespace(interactions=SimpleNamespace(create=_create, connect=_connect))
    )
    await asyncio.wait_for(handler._run_live_session(), timeout=1.0)
    assert connected_ids == ["interaction-reconnect-1", "interaction-reconnect-1"]
