# 本地语音对话 Agent

这是一个运行在本机浏览器中的中文语音 Agent：

```text
浏览器麦克风 → 本地 FSMN-VAD + SenseVoiceSmall → OpenAI 兼容 LLM → edge-tts → 浏览器扬声器
```

语音识别在本机完成；LLM 和 `edge-tts` 每轮都需要联网。聊天记录和原始音频只保留在当前进程内，刷新或结束会话后清空。

## 环境要求

- Windows 10/11
- NVIDIA 显卡及可用驱动（当前机器为 RTX 5070 12GB）
- [uv](https://docs.astral.sh/uv/)
- Chrome 或 Edge
- 一个支持流式 Chat Completions 的 OpenAI 兼容 API

项目固定使用 Python 3.11。`uv` 会在本机没有该版本时自动下载并创建隔离环境。PyTorch 从 CUDA 12.8 wheel 源安装。

## 安装与配置

在 PowerShell 中执行：

```powershell
uv sync
Copy-Item .env.example .env
```

编辑 `.env`：

```dotenv
LLM_API_KEY=你的密钥
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=你的模型名称
```

`LLM_BASE_URL` 也可以指向其他兼容服务。长期 API Key 只由 FastAPI 进程读取，不会发送给浏览器。

可选配置：

```dotenv
ASR_DEVICE=auto
EDGE_TTS_VOICE=zh-CN-XiaoxiaoNeural
AGENT_SYSTEM_PROMPT=你是一个友好、简洁的中文语音助手。
BARGE_IN_CONFIRM_MS=600
BARGE_IN_MIN_RMS_DB=-38
```

`BARGE_IN_CONFIRM_MS` 和 `BARGE_IN_MIN_RMS_DB` 只影响 Agent 朗读期间的用户打断：默认要求检测到连续约 600ms、且音量高于 -38dBFS 的语音才停止旧回答。普通待机识别不受影响。

## 下载模型

首次运行前下载并验证 SenseVoiceSmall 与 FSMN-VAD：

```powershell
uv run python -m app.download_models
```

首次下载需要联网。模型进入本机缓存后，语音识别可以离线运行。该命令最后应显示 `cuda:0`；若显示 `cpu`，请检查 NVIDIA 驱动和 PyTorch CUDA 安装。

## 启动

```powershell
uv run python -m app
```

打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)，等待右上角显示“模型就绪”，点击“开始对话”并允许麦克风权限。

说完一句后，FSMN-VAD 会自动判断结束位置，SenseVoiceSmall 给出最终字幕，Agent 在云端模型生成完整句子后逐句开始朗读。Agent 朗读期间再次说话会取消旧回答并清空浏览器播放队列。

## 测试

```powershell
uv run pytest
python -m compileall -q app
node --check app/static/app.js
node --check app/static/pcm-worklet.js
```

测试使用模拟 ASR、LLM 和 TTS，不会下载模型或消耗 API 额度。真实模型烟雾验证使用前面的 `app.download_models` 命令；浏览器麦克风和说话打断需要人工验证。

## 接口

- `GET /health`：返回服务、ASR、CUDA、设备和 LLM 配置状态，不返回密钥。
- `WS /ws/conversation`：接收 16kHz 单声道 PCM16 音频，发送状态、字幕、打断事件和 MP3 音频。
- 同一时间只允许一个 WebSocket 会话。

## 常见问题

### 页面一直显示正在加载模型

查看启动终端。首次运行需要下载模型，时间取决于网络。也可以先单独运行：

```powershell
uv run python -m app.download_models
```

### 模型运行在 CPU

先验证：

```powershell
uv run python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

如果返回 `False`，确认驱动正常、`nvidia-smi` 可执行，并重新运行 `uv sync`。

### 有文字但没有声音

`edge-tts` 使用微软在线语音服务。检查网络和终端错误；TTS 失败不会丢失本轮文字回答。

### Agent 的声音触发了自己

页面已请求浏览器开启回声消除，并在朗读期间启用二次确认。如果仍出现误触发，可以逐步提高确认时长或音量门槛：

```dotenv
# 更不容易被短噪声触发，但真正插话的确认会稍慢
BARGE_IN_CONFIRM_MS=800

# 数值越接近 0，要求用户声音越响；建议每次调整 3dB
BARGE_IN_MIN_RMS_DB=-35
```

修改后重启服务。若仍有回声误触发，建议使用耳机或降低扬声器音量。
