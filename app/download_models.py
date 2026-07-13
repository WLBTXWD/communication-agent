import asyncio
from pathlib import Path
import wave

from app.config import get_settings
from app.services import FunAsrService


async def main() -> None:
    service = FunAsrService(get_settings())
    print("正在下载并加载 SenseVoiceSmall 与 FSMN-VAD……")
    await service.load()
    if service.status != "ready":
        raise SystemExit(f"模型加载失败：{service.error}")
    print(f"模型已就绪，运行设备：{service.device}")

    sample_path = Path(service._asr_model.model_path) / "example" / "zh.mp3"
    if sample_path.exists():
        result = await asyncio.to_thread(
            service._asr_model.generate,
            input=str(sample_path),
            cache={},
            language="zh",
            use_itn=True,
            batch_size_s=30,
        )
        text = service._postprocess(result[0].get("text", "")) if result else ""
        if not str(text).strip():
            raise SystemExit("模型已加载，但中文样例识别结果为空")
        print(f"中文样例识别成功：{str(text).strip()}")

    vad_sample = Path(service._vad_model.model_path) / "example" / "vad_example.wav"
    if vad_sample.exists():
        stream = service.new_vad_stream()
        starts = 0
        ends = 0
        with wave.open(str(vad_sample), "rb") as wav_file:
            if wav_file.getframerate() != 16_000 or wav_file.getsampwidth() != 2:
                raise SystemExit("FSMN-VAD 样例不是预期的 16kHz PCM16 格式")
            while chunk := wav_file.readframes(3_200):
                for event in await stream.process(chunk):
                    starts += int(event.speech_started)
                    ends += int(event.speech_ended)
        for event in await stream.process(b"", final=True):
            starts += int(event.speech_started)
            ends += int(event.speech_ended)
        if starts == 0 or ends == 0:
            raise SystemExit("FSMN-VAD 已加载，但流式样例没有产生完整语音边界")
        print(f"流式 VAD 验证成功：检测到 {starts} 个开始点、{ends} 个结束点")


if __name__ == "__main__":
    asyncio.run(main())
