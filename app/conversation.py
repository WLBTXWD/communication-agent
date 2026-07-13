from __future__ import annotations

import asyncio
import contextlib
import json
import math
from array import array
from collections import deque
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from app.config import Settings
from app.sentence_splitter import SentenceSplitter
from app.services import AsrProtocol, LlmProtocol, TtsProtocol


class ConnectionRegistry:
    def __init__(self) -> None:
        self._active = False
        self._lock = asyncio.Lock()

    async def acquire(self) -> bool:
        async with self._lock:
            if self._active:
                return False
            self._active = True
            return True

    async def release(self) -> None:
        async with self._lock:
            self._active = False


class ConversationSession:
    def __init__(
        self,
        websocket: WebSocket,
        settings: Settings,
        asr: AsrProtocol,
        llm: LlmProtocol,
        tts: TtsProtocol,
    ) -> None:
        self.websocket = websocket
        self.settings = settings
        self.asr = asr
        self.llm = llm
        self.tts = tts
        self.vad = asr.new_vad_stream()

        self._send_lock = asyncio.Lock()
        self._vad_buffer = bytearray()
        pre_roll_chunks = max(1, settings.pre_roll_ms // settings.vad_chunk_ms)
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_chunks)
        self._utterance: bytearray | None = None
        self._speech_active = False
        self._speech_duration_ms = 0
        self._barge_in_loud_ms = 0
        self._barge_in_confirmed = False
        self._client_playing_audio = False

        self._turn_counter = 0
        self._active_turn_id: int | None = None
        self._turn_task: asyncio.Task[None] | None = None
        self._cancelled_turns: set[int] = set()
        self._assistant_text = ""
        self._assistant_committed = False
        self._audio_sequence = 0
        self._history: list[dict[str, str]] = [
            {"role": "system", "content": settings.agent_system_prompt}
        ]

        self._vad_chunk_bytes = (
            settings.sample_rate * settings.vad_chunk_ms // 1000 * 2
        )
        self._max_utterance_bytes = (
            settings.sample_rate * settings.max_utterance_seconds * 2
        )

    async def run(self) -> None:
        await self._send_json(
            {
                "type": "session.ready",
                "sampleRate": self.settings.sample_rate,
                "device": self.asr.device,
                "cudaAvailable": self.asr.cuda_available,
            }
        )
        await self._send_status("listening", "正在聆听")
        try:
            while True:
                message = await self.websocket.receive()
                message_type = message.get("type")
                if message_type == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    await self._receive_audio(message["bytes"])
                    continue
                if message.get("text"):
                    if await self._receive_control(message["text"]):
                        break
        except WebSocketDisconnect:
            pass
        finally:
            await self.close()

    async def close(self) -> None:
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._turn_task
        self._turn_task = None
        self._vad_buffer.clear()
        self._pre_roll.clear()
        if self._utterance is not None:
            self._utterance.clear()
        self._utterance = None
        self._client_playing_audio = False
        self._history.clear()

    async def _receive_control(self, raw: str) -> bool:
        try:
            message = json.loads(raw)
        except json.JSONDecodeError:
            await self._send_error("invalid_message", "收到无法解析的控制消息")
            return False
        message_type = message.get("type")
        if message_type == "playback.started":
            self._client_playing_audio = True
            return False
        if message_type == "playback.ended":
            self._client_playing_audio = False
            if self._speech_active and not self._barge_in_confirmed:
                self._barge_in_confirmed = True
            return False
        return message_type == "session.end"

    async def _receive_audio(self, pcm: bytes) -> None:
        self._vad_buffer.extend(pcm)
        while len(self._vad_buffer) >= self._vad_chunk_bytes:
            chunk = bytes(self._vad_buffer[: self._vad_chunk_bytes])
            del self._vad_buffer[: self._vad_chunk_bytes]
            await self._process_vad_chunk(chunk)

    async def _process_vad_chunk(self, chunk: bytes) -> None:
        chunk_rms_db = _pcm_rms_dbfs(chunk)
        if self._speech_active:
            assert self._utterance is not None
            self._utterance.extend(chunk)
            self._speech_duration_ms += self.settings.vad_chunk_ms
            self._update_barge_in_loudness(chunk_rms_db)
        else:
            self._pre_roll.append(chunk)

        events = await self.vad.process(chunk)
        speech_ended = False
        for event in events:
            if event.speech_started and not self._speech_active:
                self._speech_active = True
                self._utterance = bytearray().join(self._pre_roll)
                self._pre_roll.clear()
                self._speech_duration_ms = self.settings.vad_chunk_ms
                self._barge_in_loud_ms = 0
                self._update_barge_in_loudness(chunk_rms_db)
                self._barge_in_confirmed = not self._client_playing_audio
                if self._barge_in_confirmed:
                    await self._interrupt_active_turn()
                    await self._send_status("listening", "检测到说话")

            if event.speech_ended and self._speech_active:
                speech_ended = True

        if (
            self._speech_active
            and self._client_playing_audio
            and not self._barge_in_confirmed
            and self._barge_in_loud_ms >= self.settings.barge_in_confirm_ms
        ):
            self._barge_in_confirmed = True
            await self._interrupt_active_turn()
            await self._send_status("listening", "检测到持续说话，已停止朗读")

        if speech_ended:
            if (
                self._barge_in_confirmed
                and self._speech_duration_ms >= self.settings.min_utterance_ms
            ):
                self._finalize_utterance()
            else:
                self._discard_utterance()

        if (
            self._speech_active
            and self._utterance is not None
            and len(self._utterance) >= self._max_utterance_bytes
        ):
            if self._barge_in_confirmed:
                self._finalize_utterance()
            else:
                self._discard_utterance()

    def _update_barge_in_loudness(self, chunk_rms_db: float) -> None:
        if chunk_rms_db >= self.settings.barge_in_min_rms_db:
            self._barge_in_loud_ms += self.settings.vad_chunk_ms
        else:
            self._barge_in_loud_ms = 0

    def _discard_utterance(self) -> None:
        if self._utterance is not None:
            self._utterance.clear()
        self._utterance = None
        self._speech_active = False
        self._speech_duration_ms = 0
        self._barge_in_loud_ms = 0
        self._barge_in_confirmed = False
        self._pre_roll.clear()

    def _finalize_utterance(self) -> None:
        if not self._utterance:
            self._speech_active = False
            self._utterance = None
            return
        audio = bytes(self._utterance)
        self._utterance.clear()
        self._utterance = None
        self._speech_active = False
        self._speech_duration_ms = 0
        self._barge_in_loud_ms = 0
        self._barge_in_confirmed = False
        self._pre_roll.clear()
        self._launch_turn(audio)

    def _launch_turn(self, audio: bytes) -> None:
        self._turn_counter += 1
        turn_id = self._turn_counter
        self._active_turn_id = turn_id
        self._assistant_text = ""
        self._assistant_committed = False
        self._audio_sequence = 0
        self._turn_task = asyncio.create_task(self._handle_turn(turn_id, audio))

    async def _interrupt_active_turn(self) -> None:
        turn_id = self._active_turn_id
        if turn_id is None:
            return

        self._cancelled_turns.add(turn_id)
        task = self._turn_task
        if task and not task.done():
            task.cancel()

        if self._assistant_text and not self._assistant_committed:
            interrupted_text = f"{self._assistant_text}\n[回答被用户打断]"
            self._history.append({"role": "assistant", "content": interrupted_text})
            await self._send_transcript(
                turn_id,
                "assistant",
                self._assistant_text,
                final=True,
                interrupted=True,
            )
        elif self._assistant_text:
            await self._send_transcript(
                turn_id,
                "assistant",
                self._assistant_text,
                final=True,
                interrupted=True,
            )

        await self._send_json({"type": "turn.interrupt", "turnId": turn_id})

    async def _handle_turn(self, turn_id: int, audio: bytes) -> None:
        try:
            await self._send_status("transcribing", "正在识别", turn_id)
            text = await self.asr.transcribe(audio)
            if self._is_stale(turn_id):
                return
            if not text:
                await self._send_json(
                    {
                        "type": "warning",
                        "code": "no_speech",
                        "message": "没有识别到清晰语音，请再说一次",
                        "turnId": turn_id,
                    }
                )
                await self._send_status("listening", "正在聆听")
                self._active_turn_id = None
                return

            self._history.append({"role": "user", "content": text})
            await self._send_transcript(turn_id, "user", text, final=True)
            await self._send_status("thinking", "正在思考", turn_id)

            splitter = SentenceSplitter()
            tts_enabled = True
            tts_warning_sent = False
            async for delta in self.llm.stream_reply(tuple(self._history)):
                if self._is_stale(turn_id):
                    return
                self._assistant_text += delta
                await self._send_transcript(
                    turn_id, "assistant", self._assistant_text, final=False
                )
                for sentence in splitter.feed(delta):
                    if tts_enabled:
                        try:
                            await self._speak_sentence(turn_id, sentence)
                        except Exception as exc:
                            tts_enabled = False
                            if not tts_warning_sent:
                                tts_warning_sent = True
                                await self._send_json(
                                    {
                                        "type": "warning",
                                        "code": "tts_failed",
                                        "message": f"语音合成失败，将继续显示文字：{exc}",
                                        "turnId": turn_id,
                                    }
                                )

            remainder = splitter.flush()
            if remainder and tts_enabled and not self._is_stale(turn_id):
                try:
                    await self._speak_sentence(turn_id, remainder)
                except Exception as exc:
                    await self._send_json(
                        {
                            "type": "warning",
                            "code": "tts_failed",
                            "message": f"语音合成失败，文字回答仍然有效：{exc}",
                            "turnId": turn_id,
                        }
                    )

            if self._is_stale(turn_id):
                return
            if not self._assistant_text.strip():
                raise RuntimeError("语言模型没有返回文本")

            self._history.append(
                {"role": "assistant", "content": self._assistant_text}
            )
            self._assistant_committed = True
            await self._send_transcript(
                turn_id, "assistant", self._assistant_text, final=True
            )
            await self._send_status("listening", "正在聆听")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self._is_stale(turn_id):
                await self._send_error(
                    "turn_failed",
                    f"本轮处理失败：{exc}",
                    turn_id=turn_id,
                    recoverable=True,
                )
                await self._send_status("listening", "正在聆听")

    async def _speak_sentence(self, turn_id: int, sentence: str) -> None:
        await self._send_status("speaking", "正在朗读", turn_id)
        audio = await self.tts.synthesize(sentence)
        if self._is_stale(turn_id):
            return
        self._audio_sequence += 1
        async with self._send_lock:
            await self.websocket.send_json(
                {
                    "type": "audio.chunk",
                    "turnId": turn_id,
                    "sequence": self._audio_sequence,
                    "mimeType": "audio/mpeg",
                }
            )
            await self.websocket.send_bytes(audio)

    def _is_stale(self, turn_id: int) -> bool:
        return turn_id in self._cancelled_turns or self._active_turn_id != turn_id

    async def _send_status(
        self, state: str, label: str, turn_id: int | None = None
    ) -> None:
        message: dict[str, Any] = {"type": "status", "state": state, "label": label}
        if turn_id is not None:
            message["turnId"] = turn_id
        await self._send_json(message)

    async def _send_transcript(
        self,
        turn_id: int,
        role: str,
        text: str,
        *,
        final: bool,
        interrupted: bool = False,
    ) -> None:
        await self._send_json(
            {
                "type": "transcript",
                "turnId": turn_id,
                "role": role,
                "text": text,
                "final": final,
                "interrupted": interrupted,
            }
        )

    async def _send_error(
        self,
        code: str,
        message: str,
        *,
        turn_id: int | None = None,
        recoverable: bool = True,
    ) -> None:
        payload: dict[str, Any] = {
            "type": "error",
            "code": code,
            "message": message,
            "recoverable": recoverable,
        }
        if turn_id is not None:
            payload["turnId"] = turn_id
        await self._send_json(payload)

    async def _send_json(self, message: dict[str, Any]) -> None:
        async with self._send_lock:
            await self.websocket.send_json(message)


def _pcm_rms_dbfs(pcm: bytes) -> float:
    if len(pcm) < 2:
        return -math.inf
    if len(pcm) % 2:
        pcm = pcm[:-1]
    samples = array("h")
    samples.frombytes(pcm)
    if not samples:
        return -math.inf
    mean_square = sum(sample * sample for sample in samples) / len(samples)
    if mean_square <= 0:
        return -math.inf
    return 20 * math.log10(math.sqrt(mean_square) / 32768.0)
