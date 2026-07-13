import asyncio

import pytest

from app.config import Settings
from app.conversation import ConversationSession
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
