// Captures microphone audio, converts it to 16-bit PCM, and posts ~100 ms chunks.
// All analysis happens in the Python server; this only moves samples.
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunk = Math.round(sampleRate / 10);
    this.buf = new Int16Array(this.chunk);
    this.n = 0;
    this.sumSq = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      const s = Math.max(-1, Math.min(1, ch[i]));
      this.sumSq += s * s;
      this.buf[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this.n === this.chunk) {
        const rms = Math.sqrt(this.sumSq / this.chunk);
        this.port.postMessage({ pcm: this.buf.buffer, rms }, [this.buf.buffer]);
        this.buf = new Int16Array(this.chunk);
        this.n = 0;
        this.sumSq = 0;
      }
    }
    return true;
  }
}
registerProcessor('pcm-capture', PcmCapture);
