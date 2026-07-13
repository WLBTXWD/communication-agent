from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence

from app.services import VadEvent


class FakeVad:
    def __init__(self) -> None:
        self.calls = 0

    async def process(self, pcm: bytes, *, final: bool = False) -> list[VadEvent]:
        self.calls += 1
        if self.calls == 1:
            return [VadEvent(speech_started=True)]
        if self.calls == 2:
            return [VadEvent(speech_ended=True)]
        return []


class FakeAsr:
    status = "ready"
    error = None
    device = "cuda:0"
    cuda_available = True

    def __init__(self, transcript: str = "你好") -> None:
        self.transcript = transcript
        self.vad = FakeVad()
        self.transcribed_audio: list[bytes] = []

    def new_vad_stream(self) -> FakeVad:
        return self.vad

    async def transcribe(self, pcm: bytes) -> str:
        self.transcribed_audio.append(pcm)
        return self.transcript


class FakeLlm:
    def __init__(self, chunks: Sequence[str] = ("你好。", "很高兴见到你！")) -> None:
        self.chunks = tuple(chunks)
        self.received_messages: list[list[dict[str, str]]] = []

    async def stream_reply(
        self, messages: Sequence[dict[str, str]]
    ) -> AsyncIterator[str]:
        self.received_messages.append(list(messages))
        for chunk in self.chunks:
            await asyncio.sleep(0)
            yield chunk


class FakeTts:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.texts: list[str] = []

    async def synthesize(self, text: str) -> bytes:
        self.texts.append(text)
        if self.fail:
            raise RuntimeError("tts offline")
        return b"ID3" + text.encode("utf-8")


class FakeWebSocket:
    def __init__(self) -> None:
        self.json_messages: list[dict[str, object]] = []
        self.binary_messages: list[bytes] = []

    async def send_json(self, message: dict[str, object]) -> None:
        self.json_messages.append(message)

    async def send_bytes(self, data: bytes) -> None:
        self.binary_messages.append(data)
