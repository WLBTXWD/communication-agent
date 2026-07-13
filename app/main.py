from __future__ import annotations

import asyncio
import contextlib
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.conversation import ConnectionRegistry, ConversationSession
from app.services import (
    AsrProtocol,
    EdgeTtsService,
    FunAsrService,
    LlmProtocol,
    OpenAICompatibleLlm,
    TtsProtocol,
)


STATIC_DIR = Path(__file__).parent / "static"


@dataclass
class ServiceBundle:
    asr: AsrProtocol
    llm: LlmProtocol | None
    tts: TtsProtocol


def create_app(
    settings: Settings | None = None,
    services: ServiceBundle | None = None,
    *,
    auto_load_asr: bool = True,
) -> FastAPI:
    settings = settings or get_settings()
    if services is None:
        asr = FunAsrService(settings)
        llm = OpenAICompatibleLlm(settings) if settings.llm_configured else None
        services = ServiceBundle(
            asr=asr,
            llm=llm,
            tts=EdgeTtsService(settings.edge_tts_voice),
        )

    registry = ConnectionRegistry()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        load_task: asyncio.Task[None] | None = None
        if auto_load_asr and hasattr(services.asr, "load"):
            load_task = asyncio.create_task(services.asr.load())  # type: ignore[attr-defined]
        yield
        if load_task and not load_task.done():
            load_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await load_task

    app = FastAPI(title="本地语音对话 Agent", lifespan=lifespan)
    app.state.settings = settings
    app.state.services = services
    app.state.registry = registry

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "service": "ok",
            "asr": {
                "status": services.asr.status,
                "error": services.asr.error,
                "device": services.asr.device,
                "cudaAvailable": services.asr.cuda_available,
            },
            "llmConfigured": services.llm is not None,
        }

    @app.websocket("/ws/conversation")
    async def conversation_socket(websocket: WebSocket) -> None:
        await websocket.accept()
        if not await registry.acquire():
            await websocket.send_json(
                {
                    "type": "error",
                    "code": "session_busy",
                    "message": "已有会话正在使用，请先结束另一个页面中的会话",
                    "recoverable": False,
                }
            )
            await websocket.close(code=1013)
            return

        try:
            if services.asr.status != "ready":
                code = "model_loading" if services.asr.status != "error" else "model_failed"
                message = (
                    "本地语音模型正在加载，请稍后重试"
                    if code == "model_loading"
                    else f"本地语音模型加载失败：{services.asr.error}"
                )
                await websocket.send_json(
                    {
                        "type": "error",
                        "code": code,
                        "message": message,
                        "recoverable": code == "model_loading",
                    }
                )
                await websocket.close(code=1013)
                return

            if services.llm is None:
                await websocket.send_json(
                    {
                        "type": "error",
                        "code": "llm_not_configured",
                        "message": "请先配置 LLM_API_KEY 和 LLM_MODEL",
                        "recoverable": False,
                    }
                )
                await websocket.close(code=1008)
                return

            session = ConversationSession(
                websocket=websocket,
                settings=settings,
                asr=services.asr,
                llm=services.llm,
                tts=services.tts,
            )
            await session.run()
        finally:
            await registry.release()

    return app


app = create_app()
