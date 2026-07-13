class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.enabled = true;
    this.targetRate = 16000;
    this.ratio = sampleRate / this.targetRate;
    this.pending = [];
    this.position = 0;
    this.frame = new Int16Array(320);
    this.frameIndex = 0;
    this.port.onmessage = (event) => {
      if (event.data?.type === "enabled") {
        this.enabled = Boolean(event.data.value);
        if (!this.enabled) {
          this.pending.length = 0;
          this.position = 0;
          this.frameIndex = 0;
        }
      }
    };
  }

  process(inputs, outputs) {
    const output = outputs[0]?.[0];
    if (output) output.fill(0);
    const input = inputs[0]?.[0];
    if (!this.enabled || !input?.length) return true;

    for (let i = 0; i < input.length; i += 1) this.pending.push(input[i]);

    while (this.position + 1 < this.pending.length) {
      const index = Math.floor(this.position);
      const fraction = this.position - index;
      const sample = this.pending[index] * (1 - fraction) + this.pending[index + 1] * fraction;
      const clamped = Math.max(-1, Math.min(1, sample));
      this.frame[this.frameIndex] = clamped < 0 ? clamped * 32768 : clamped * 32767;
      this.frameIndex += 1;
      this.position += this.ratio;

      if (this.frameIndex === this.frame.length) {
        const packet = this.frame.buffer;
        this.port.postMessage(packet, [packet]);
        this.frame = new Int16Array(320);
        this.frameIndex = 0;
      }
    }

    const consumed = Math.floor(this.position);
    if (consumed > 0) {
      this.pending.splice(0, consumed);
      this.position -= consumed;
    }
    return true;
  }
}

registerProcessor("pcm-capture", PcmCaptureProcessor);
