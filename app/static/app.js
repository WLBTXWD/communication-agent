const elements = {
  health: document.querySelector("#healthBadge"),
  statusOrb: document.querySelector("#statusOrb"),
  statusLabel: document.querySelector("#statusLabel"),
  notice: document.querySelector("#notice"),
  connect: document.querySelector("#connectButton"),
  mute: document.querySelector("#muteButton"),
  end: document.querySelector("#endButton"),
  messages: document.querySelector("#messages"),
  empty: document.querySelector("#emptyState"),
};

let socket = null;
let mediaStream = null;
let audioContext = null;
let captureNode = null;
let captureSource = null;
let silentGain = null;
let manuallyClosing = false;
let muted = false;
let healthReady = false;

const transcriptNodes = new Map();
const cancelledTurns = new Set();
const audioMetadata = [];
const playbackQueue = [];
const completedAudioTurns = new Set();
let playbackGeneration = 0;
let activeSource = null;
let playing = false;
let playbackTurnId = null;
let playbackActiveNotified = false;
let pendingAudioDecodes = 0;

function setStatus(state, label) {
  elements.statusOrb.className = `status-orb ${state}`;
  elements.statusLabel.textContent = muted && state === "listening" ? "已静音" : label;
}

function showNotice(message, warning = false) {
  elements.notice.textContent = message;
  elements.notice.className = `notice${warning ? " warning" : ""}`;
}

function clearNotice() {
  elements.notice.className = "notice hidden";
  elements.notice.textContent = "";
}

function setConnected(connected) {
  elements.connect.disabled = connected || !healthReady;
  elements.mute.disabled = !connected;
  elements.end.disabled = !connected;
}

async function refreshHealth() {
  try {
    const response = await fetch("/health", { cache: "no-store" });
    const health = await response.json();
    const asr = health.asr;
    healthReady = asr.status === "ready" && health.llmConfigured;
    if (asr.status === "ready") {
      const device = asr.device || "cpu";
      elements.health.textContent = health.llmConfigured
        ? `模型就绪 · ${device}`
        : "请配置云端 LLM";
      elements.health.className = health.llmConfigured ? "health-badge ready" : "health-badge error";
    } else if (asr.status === "error") {
      elements.health.textContent = "模型加载失败";
      elements.health.className = "health-badge error";
      showNotice(asr.error || "本地语音模型加载失败");
    } else {
      elements.health.textContent = "正在加载本地模型";
      elements.health.className = "health-badge loading";
    }
    if (!socket) elements.connect.disabled = !healthReady;
  } catch (error) {
    healthReady = false;
    elements.health.textContent = "服务不可用";
    elements.health.className = "health-badge error";
    elements.connect.disabled = true;
  }
}

async function startCapture() {
  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });
  audioContext = new AudioContext({ latencyHint: "interactive" });
  await audioContext.resume();
  await audioContext.audioWorklet.addModule("/static/pcm-worklet.js");
  captureSource = audioContext.createMediaStreamSource(mediaStream);
  captureNode = new AudioWorkletNode(audioContext, "pcm-capture");
  silentGain = audioContext.createGain();
  silentGain.gain.value = 0;
  captureSource.connect(captureNode);
  captureNode.connect(silentGain).connect(audioContext.destination);
  captureNode.port.onmessage = (event) => {
    if (!muted && socket?.readyState === WebSocket.OPEN) socket.send(event.data);
  };
}

async function connect() {
  if (!healthReady || socket) return;
  clearNotice();
  manuallyClosing = false;
  elements.connect.disabled = true;
  setStatus("connecting", "正在连接");
  try {
    await startCapture();
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    socket = new WebSocket(`${scheme}://${location.host}/ws/conversation`);
    socket.binaryType = "arraybuffer";
    socket.onmessage = handleSocketMessage;
    socket.onerror = () => showNotice("WebSocket 连接失败");
    socket.onclose = () => {
      const wasManual = manuallyClosing;
      cleanupClient();
      if (!wasManual) {
        setStatus("error", "连接已断开");
        showNotice("会话连接已断开，请重新连接");
      }
    };
  } catch (error) {
    cleanupClient();
    setStatus("error", "无法使用麦克风");
    showNotice(`无法启动会话：${error.message || error}`);
  }
}

async function handleSocketMessage(event) {
  if (typeof event.data !== "string") {
    const metadata = audioMetadata.shift();
    if (metadata && !metadata.discard) {
      pendingAudioDecodes += 1;
      try {
        await enqueueAudio(metadata, event.data);
      } finally {
        pendingAudioDecodes -= 1;
        finishPlaybackIfComplete(metadata.turnId);
      }
    }
    return;
  }

  const message = JSON.parse(event.data);
  switch (message.type) {
    case "session.ready":
      setConnected(true);
      setStatus("listening", message.device.startsWith("cuda") ? "正在聆听 · GPU" : "正在聆听 · CPU");
      break;
    case "status":
      if (!message.turnId || !cancelledTurns.has(message.turnId)) setStatus(message.state, message.label);
      break;
    case "transcript":
      renderTranscript(message);
      break;
    case "audio.chunk":
      audioMetadata.push({ ...message, discard: cancelledTurns.has(message.turnId) });
      break;
    case "turn.interrupt":
      cancelledTurns.add(message.turnId);
      stopPlayback();
      break;
    case "warning":
      showNotice(message.message, true);
      break;
    case "error":
      if (message.turnId) stopPlayback();
      showNotice(message.message);
      setStatus("error", message.recoverable ? "本轮出现错误" : "配置错误");
      break;
    default:
      break;
  }
}

function renderTranscript(message) {
  const key = `${message.turnId}:${message.role}`;
  let record = transcriptNodes.get(key);
  if (!record) {
    elements.empty?.remove();
    const wrapper = document.createElement("div");
    wrapper.className = `message ${message.role}`;
    const inner = document.createElement("div");
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    const meta = document.createElement("div");
    meta.className = "message-meta";
    inner.append(bubble, meta);
    wrapper.append(inner);
    elements.messages.append(wrapper);
    record = { wrapper, bubble, meta };
    transcriptNodes.set(key, record);
  }
  record.bubble.textContent = message.text;
  record.bubble.classList.toggle("interrupted", Boolean(message.interrupted));
  const speaker = message.role === "user" ? "你" : "Agent";
  const suffix = message.interrupted ? " · 已打断" : message.final ? "" : " · 生成中";
  record.meta.textContent = `${speaker}${suffix}`;
  elements.messages.scrollTop = elements.messages.scrollHeight;
  if (message.role === "assistant" && message.final && !message.interrupted) {
    completedAudioTurns.add(message.turnId);
    finishPlaybackIfComplete(message.turnId);
  }
}

async function enqueueAudio(metadata, arrayBuffer) {
  const generation = playbackGeneration;
  try {
    const decoded = await audioContext.decodeAudioData(arrayBuffer.slice(0));
    if (generation !== playbackGeneration || cancelledTurns.has(metadata.turnId)) return;
    playbackQueue.push({ decoded, generation, turnId: metadata.turnId });
    playNext();
  } catch (error) {
    showNotice(`浏览器无法解码语音：${error.message || error}`, true);
  }
}

function playNext() {
  if (playing || !playbackQueue.length || !audioContext) return;
  const item = playbackQueue.shift();
  if (item.generation !== playbackGeneration) return playNext();
  const source = audioContext.createBufferSource();
  source.buffer = item.decoded;
  source.connect(audioContext.destination);
  notifyPlaybackStarted(item.turnId);
  activeSource = source;
  playing = true;
  source.onended = () => {
    if (activeSource === source) activeSource = null;
    playing = false;
    if (playbackQueue.length) playNext();
    else finishPlaybackIfComplete(item.turnId);
  };
  source.start();
}

function sendPlaybackControl(type) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type }));
}

function notifyPlaybackStarted(turnId) {
  playbackTurnId = turnId;
  if (!playbackActiveNotified) {
    playbackActiveNotified = true;
    sendPlaybackControl("playback.started");
  }
}

function finishPlaybackIfComplete(turnId) {
  if (
    playbackActiveNotified
    && playbackTurnId === turnId
    && completedAudioTurns.has(turnId)
    && !playing
    && playbackQueue.length === 0
    && pendingAudioDecodes === 0
  ) {
    sendPlaybackControl("playback.ended");
    playbackActiveNotified = false;
    playbackTurnId = null;
    completedAudioTurns.delete(turnId);
  }
}

function stopPlayback() {
  playbackGeneration += 1;
  playbackQueue.length = 0;
  audioMetadata.length = 0;
  if (activeSource) {
    activeSource.onended = null;
    try { activeSource.stop(); } catch (_) { /* already stopped */ }
    activeSource = null;
  }
  playing = false;
  if (playbackActiveNotified) sendPlaybackControl("playback.ended");
  playbackActiveNotified = false;
  playbackTurnId = null;
  completedAudioTurns.clear();
}

function toggleMute() {
  if (!captureNode) return;
  muted = !muted;
  captureNode.port.postMessage({ type: "enabled", value: !muted });
  elements.mute.textContent = muted ? "取消静音" : "静音";
  setStatus("listening", muted ? "已静音" : "正在聆听");
}

function endSession() {
  manuallyClosing = true;
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "session.end" }));
  socket?.close(1000, "user ended session");
  cleanupClient();
  setStatus("idle", "待机");
}

function cleanupClient() {
  stopPlayback();
  if (captureNode) captureNode.port.onmessage = null;
  captureSource?.disconnect();
  captureNode?.disconnect();
  silentGain?.disconnect();
  mediaStream?.getTracks().forEach((track) => track.stop());
  if (audioContext && audioContext.state !== "closed") audioContext.close();
  socket = null;
  mediaStream = null;
  audioContext = null;
  captureNode = null;
  captureSource = null;
  silentGain = null;
  muted = false;
  elements.mute.textContent = "静音";
  setConnected(false);
}

elements.connect.addEventListener("click", connect);
elements.mute.addEventListener("click", toggleMute);
elements.end.addEventListener("click", endSession);
window.addEventListener("beforeunload", () => {
  manuallyClosing = true;
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "session.end" }));
  socket?.close();
});

await refreshHealth();
setInterval(() => {
  if (!healthReady && !socket) refreshHealth();
}, 3000);
