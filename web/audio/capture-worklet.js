// Downsamples the mic to 16 kHz mono PCM16 and posts 20 ms frames to the main thread.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const outRate = options.processorOptions.outRate;
    this.ratio = sampleRate / outRate;
    this.frame = new Int16Array(outRate / 50);
    this.filled = 0;
    this.sum = 0;
    this.count = 0;
    this.phase = 0;
    this.levelSum = 0;
    this.levelCount = 0;
    this.enabled = true;
    this.port.onmessage = (event) => {
      if (event.data.type === "enable") this.enabled = event.data.value;
    };
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    for (let i = 0; i < channel.length; i++) {
      const x = channel[i];
      this.levelSum += x * x;
      this.sum += x;
      this.count += 1;
      this.phase += 1;
      if (this.phase >= this.ratio) {
        // Box-filter average over the decimation window doubles as a crude low-pass.
        this.phase -= this.ratio;
        const v = Math.max(-1, Math.min(1, this.sum / this.count));
        this.sum = 0;
        this.count = 0;
        this.frame[this.filled++] = v * 0x7fff;
        if (this.filled === this.frame.length) {
          if (this.enabled) this.port.postMessage(this.frame.buffer.slice(0));
          this.filled = 0;
        }
      }
    }
    this.levelCount += channel.length;
    if (this.levelCount >= sampleRate / 20) {
      this.port.postMessage({ type: "level", rms: Math.sqrt(this.levelSum / this.levelCount) });
      this.levelSum = 0;
      this.levelCount = 0;
    }
    return true;
  }
}

registerProcessor("capture", CaptureProcessor);
