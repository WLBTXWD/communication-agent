from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from app.config import Settings


@dataclass(frozen=True)
class VadEvent:
    speech_started: bool = False
    speech_ended: bool = False


class VadStreamProtocol(Protocol):
    async def process(self, pcm: bytes, *, final: bool = False) -> list[VadEvent]: ...


class AsrProtocol(Protocol):
    status: str
    error: str | None
    device: str
    cuda_available: bool

    def new_vad_stream(self) -> VadStreamProtocol: ...

    async def transcribe(self, pcm: bytes) -> str: ...


class LlmProtocol(Protocol):
    async def stream_reply(
        self, messages: Sequence[dict[str, str]]
    ) -> AsyncIterator[str]: ...


class TtsProtocol(Protocol):
    async def synthesize(self, text: str) -> bytes: ...


class FunAsrService:
    """Own the process-wide SenseVoice and FSMN-VAD model instances."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.status = "not_loaded"
        self.error: str | None = None
        self.device = "cpu"
        self.cuda_available = False
        self._asr_model: Any = None
        self._vad_model: Any = None
        self._postprocess: Any = None
        self._asr_lock = threading.Lock()
        self._vad_lock = threading.Lock()

    async def load(self) -> None:
        if self.status in {"loading", "ready"}:
            return
        self.status = "loading"
        self.error = None
        try:
            await asyncio.to_thread(self._load_sync)
        except Exception as exc:  # model libraries expose many exception types
            self.status = "error"
            self.error = str(exc)
        else:
            self.status = "ready"

    def _load_sync(self) -> None:
        import torch
        from funasr import AutoModel
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        self.cuda_available = bool(torch.cuda.is_available())
        requested = self.settings.asr_device.strip().lower()
        if requested == "auto":
            self.device = "cuda:0" if self.cuda_available else "cpu"
        else:
            self.device = self.settings.asr_device

        if self.device.startswith("cuda") and not self.cuda_available:
            self.device = "cpu"

        self._asr_model = AutoModel(
            model="iic/SenseVoiceSmall",
            trust_remote_code=True,
            device=self.device,
            disable_update=True,
        )
        self._vad_model = AutoModel(
            model="fsmn-vad",
            device=self.device,
            disable_update=True,
        )
        self._postprocess = rich_transcription_postprocess

    def new_vad_stream(self) -> FunAsrVadStream:
        if self.status != "ready":
            raise RuntimeError("本地语音模型尚未就绪")
        return FunAsrVadStream(self)

    async def transcribe(self, pcm: bytes) -> str:
        if self.status != "ready" or self._asr_model is None:
            raise RuntimeError("本地语音模型尚未就绪")
        return await asyncio.to_thread(self._transcribe_sync, pcm)

    def _transcribe_sync(self, pcm: bytes) -> str:
        audio = _pcm_to_float32(pcm)
        if audio.size == 0:
            return ""
        with self._asr_lock:
            result = self._asr_model.generate(
                input=audio,
                cache={},
                language="zh",
                use_itn=True,
                batch_size_s=self.settings.max_utterance_seconds,
            )
        if not result:
            return ""
        text = str(result[0].get("text", ""))
        return str(self._postprocess(text)).strip()

    def _process_vad_sync(
        self, pcm: bytes, cache: dict[str, Any], final: bool
    ) -> list[VadEvent]:
        audio = _pcm_to_float32(pcm)
        if audio.size == 0 and not final:
            return []
        with self._vad_lock:
            result = self._vad_model.generate(
                input=audio,
                cache=cache,
                is_final=final,
                chunk_size=self.settings.vad_chunk_ms,
            )
        values = result[0].get("value", []) if result else []
        events: list[VadEvent] = []
        for segment in values:
            if not isinstance(segment, (list, tuple)) or len(segment) < 2:
                continue
            start, end = int(segment[0]), int(segment[1])
            events.append(VadEvent(speech_started=start >= 0, speech_ended=end >= 0))
        return events


class FunAsrVadStream:
    def __init__(self, service: FunAsrService) -> None:
        self.service = service
        self.cache: dict[str, Any] = {}

    async def process(self, pcm: bytes, *, final: bool = False) -> list[VadEvent]:
        return await asyncio.to_thread(
            self.service._process_vad_sync, pcm, self.cache, final
        )


class OpenAICompatibleLlm:
    def __init__(self, settings: Settings) -> None:
        from openai import AsyncOpenAI

        if not settings.llm_configured:
            raise ValueError("请配置 LLM_API_KEY 和 LLM_MODEL")
        self.model = settings.llm_model
        self.client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
        )

    async def stream_reply(
        self, messages: Sequence[dict[str, str]]
    ) -> AsyncIterator[str]:
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=list(messages),
            stream=True,
        )
        try:
            async for chunk in stream:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        finally:
            await stream.close()


class EdgeTtsService:
    def __init__(self, voice: str) -> None:
        self.voice = voice

    async def synthesize(self, text: str) -> bytes:
        import edge_tts

        audio = bytearray()
        communicate = edge_tts.Communicate(text, self.voice)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
        if not audio:
            raise RuntimeError("edge-tts 没有返回音频")
        return bytes(audio)


def _pcm_to_float32(pcm: bytes) -> np.ndarray:
    if len(pcm) % 2:
        pcm = pcm[:-1]
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
