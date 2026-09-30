// Plays PCM16 chunks through a ring buffer, resampling to the context rate.
// A "clear" message empties the buffer instantly (barge-in).
class PlayerProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.step = options.processorOptions.inRate / sampleRate;
    this.buffer = new Float32Array(options.processorOptions.inRate * 120);
    this.write = 0; // total samples written
    this.read = 0; // fractional read position (total samples)
    this.playing = false;
    this.port.onmessage = (event) => {
      const msg = event.data;
      if (msg.type === "audio") this.push(new Int16Array(msg.pcm));
      else if (msg.type === "clear") this.read = this.write;
    };
  }

  push(pcm) {
    const cap = this.buffer.length;
    for (let i = 0; i < pcm.length; i++) this.buffer[(this.write + i) % cap] = pcm[i] / 0x8000;
    this.write += pcm.length;
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    const cap = this.buffer.length;
    for (let i = 0; i < out.length; i++) {
      if (this.read + 1 >= this.write) {
        out[i] = 0;
        continue;
      }
      const index = Math.floor(this.read);
      const frac = this.read - index;
      const a = this.buffer[index % cap];
      const b = this.buffer[(index + 1) % cap];
      out[i] = a + (b - a) * frac;
      this.read += this.step;
    }
    const playing = this.read + 1 < this.write;
    if (playing !== this.playing) {
      this.playing = playing;
      this.port.postMessage({ type: "playing", value: playing });
    }
    return true;
  }
}

registerProcessor("player", PlayerProcessor);
