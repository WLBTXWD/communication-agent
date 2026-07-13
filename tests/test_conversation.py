import asyncio
import json

import pytest

from app.config import Settings
from app.conversation import ConversationSession, _pcm_rms_dbfs
from app.services import VadEvent
from tests.fakes import FakeAsr, FakeLlm, FakeTts, FakeWebSocket


def make_session(
    *,
    llm: FakeLlm | None = None,
    tts: FakeTts | None = None,
) -> tuple[ConversationSession, FakeWebSocket, FakeAsr, FakeLlm, FakeTts]:
    websocket = FakeWebSocket()
    asr = FakeAsr()
    fake_llm = llm or FakeLlm()
    fake_tts = tts or FakeTts()
    session = ConversationSession(
        websocket=websocket,  # type: ignore[arg-type]
        settings=Settings(_env_file=None),
        asr=asr,
        llm=fake_llm,
        tts=fake_tts,
    )
    return session, websocket, asr, fake_llm, fake_tts


@pytest.mark.asyncio
async def test_completed_turn_streams_text_and_tts_in_order() -> None:
    session, websocket, _, llm, tts = make_session()
    session._active_turn_id = 1

    await session._handle_turn(1, b"\x00\x00" * 6400)

    assert tts.texts == ["你好。", "很高兴见到你！"]
    assert llm.received_messages[0][-1] == {"role": "user", "content": "你好"}
    assert len(websocket.binary_messages) == 2
    final = [
        item
        for item in websocket.json_messages
        if item.get("type") == "transcript"
        and item.get("role") == "assistant"
        and item.get("final") is True
    ]
    assert final[-1]["text"] == "你好。很高兴见到你！"


@pytest.mark.asyncio
async def test_tts_failure_keeps_complete_text_response() -> None:
    session, websocket, _, _, _ = make_session(tts=FakeTts(fail=True))
    session._active_turn_id = 1

    await session._handle_turn(1, b"\x00\x00" * 6400)

    warnings = [item for item in websocket.json_messages if item.get("code") == "tts_failed"]
    finals = [
        item
        for item in websocket.json_messages
        if item.get("type") == "transcript" and item.get("final") is True
    ]
    assert len(warnings) == 1
    assert finals[-1]["role"] == "assistant"
    assert websocket.binary_messages == []


@pytest.mark.asyncio
async def test_interrupt_cancels_task_and_marks_partial_answer() -> None:
    session, websocket, _, _, _ = make_session()
    session._active_turn_id = 7
    session._assistant_text = "这是一段尚未完成的回答"
    session._turn_task = asyncio.create_task(asyncio.sleep(60))  # type: ignore[assignment]

    await session._interrupt_active_turn()
    await asyncio.sleep(0)

    assert session._turn_task.cancelled()
    assert session._is_stale(7)
    assert session._history[-1]["content"].endswith("[回答被用户打断]")
    assert websocket.json_messages[-1] == {"type": "turn.interrupt", "turnId": 7}


@pytest.mark.asyncio
async def test_short_noise_is_discarded_without_starting_a_turn() -> None:
    session, _, _, _, _ = make_session()
    session.settings.min_utterance_ms = 500
    silence = b"\x00\x00" * 3200

    await session._process_vad_chunk(silence)
    await session._process_vad_chunk(silence)

    assert session._turn_counter == 0
    assert session._turn_task is None
    assert session._speech_active is False


@pytest.mark.asyncio
async def test_playback_noise_does_not_interrupt_active_answer() -> None:
    session, websocket, _, _, _ = make_session()
    session._active_turn_id = 7
    session._turn_task = asyncio.create_task(asyncio.sleep(60))  # type: ignore[assignment]
    await session._receive_control(json.dumps({"type": "playback.started"}))
    silence = b"\x00\x00" * 3200

    await session._process_vad_chunk(silence)
    await session._process_vad_chunk(silence)

    assert not session._turn_task.done()
    assert not any(item.get("type") == "turn.interrupt" for item in websocket.json_messages)
    session._turn_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await session._turn_task


@pytest.mark.asyncio
async def test_sustained_loud_speech_interrupts_after_confirmation_window() -> None:
    class SustainedSpeechVad:
        def __init__(self) -> None:
            self.calls = 0

        async def process(self, pcm: bytes, *, final: bool = False) -> list[VadEvent]:
            self.calls += 1
            return [VadEvent(speech_started=True)] if self.calls == 1 else []

    session, websocket, _, _, _ = make_session()
    session.vad = SustainedSpeechVad()
    session._active_turn_id = 9
    session._turn_task = asyncio.create_task(asyncio.sleep(60))  # type: ignore[assignment]
    await session._receive_control(json.dumps({"type": "playback.started"}))
    loud_pcm = (12_000).to_bytes(2, "little", signed=True) * 3200

    await session._process_vad_chunk(loud_pcm)
    await session._process_vad_chunk(loud_pcm)
    assert not session._turn_task.done()

    await session._process_vad_chunk(loud_pcm)
    await asyncio.sleep(0)

    assert session._turn_task.cancelled()
    assert any(item == {"type": "turn.interrupt", "turnId": 9} for item in websocket.json_messages)


def test_pcm_rms_distinguishes_silence_from_voice_level() -> None:
    loud_pcm = (3_277).to_bytes(2, "little", signed=True) * 3200

    assert _pcm_rms_dbfs(b"\x00\x00" * 3200) == -float("inf")
    assert -20.1 < _pcm_rms_dbfs(loud_pcm) < -19.9
