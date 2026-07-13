from fastapi.testclient import TestClient

from app.config import Settings
from app.main import ServiceBundle, create_app
from tests.fakes import FakeAsr, FakeLlm, FakeTts


def test_health_and_complete_websocket_turn() -> None:
    asr = FakeAsr()
    tts = FakeTts()
    app = create_app(
        settings=Settings(_env_file=None),
        services=ServiceBundle(asr=asr, llm=FakeLlm(("收到。",)), tts=tts),
        auto_load_asr=False,
    )

    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["asr"]["status"] == "ready"
        assert health["llmConfigured"] is True

        with client.websocket_connect("/ws/conversation") as websocket:
            assert websocket.receive_json()["type"] == "session.ready"
            assert websocket.receive_json()["state"] == "listening"

            websocket.send_bytes(b"\x00\x00" * 3200)
            speech_state = websocket.receive_json()
            assert speech_state["state"] == "listening"

            websocket.send_bytes(b"\x00\x00" * 3200)
            messages: list[dict[str, object]] = []
            binary_seen = False
            for _ in range(12):
                event = websocket.receive()
                if event.get("bytes") is not None:
                    binary_seen = True
                    continue
                message = event.get("text")
                if message:
                    import json

                    parsed = json.loads(message)
                    messages.append(parsed)
                    if (
                        parsed.get("type") == "transcript"
                        and parsed.get("role") == "assistant"
                        and parsed.get("final") is True
                    ):
                        break

            assert any(item.get("role") == "user" for item in messages)
            assert any(item.get("type") == "audio.chunk" for item in messages)
            assert binary_seen
            websocket.send_json({"type": "session.end"})


def test_only_one_websocket_session_is_allowed() -> None:
    app = create_app(
        settings=Settings(_env_file=None),
        services=ServiceBundle(asr=FakeAsr(), llm=FakeLlm(), tts=FakeTts()),
        auto_load_asr=False,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws/conversation") as first:
            first.receive_json()
            first.receive_json()
            with client.websocket_connect("/ws/conversation") as second:
                error = second.receive_json()
                assert error["code"] == "session_busy"
