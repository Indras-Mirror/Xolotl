// The two sound threads of page.js: `ears` turns the microphone into 16 kHz mono, `mouth` plays the replies' 24 kHz without a gap.
class Ears extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000;             // input samples for one of ours
    this.half = Math.ceil(16 * Math.max(1, this.step));
    this.past = new Float32Array(2 * this.half);
    this.at = this.half;                        // where the next output sample lies in past + new
    this.out = new Float32Array(1600);          // a tenth of a second
    this.n = 0; this.muted = false;
    this.cut = Math.min(1, 1 / this.step) * 0.95;
    this.port.onmessage = (e) => { this.muted = e.data.muted; };
  }
  weight(d) {                                   // a sinc under a Hann window, cut a little below 8 kHz
    const x = Math.PI * d * this.cut;
    return this.cut * (Math.abs(x) < 1e-6 ? 1 : Math.sin(x) / x) * (0.5 + 0.5 * Math.cos(Math.PI * d / this.half));
  }
  process(inputs) {
    const chans = inputs[0], n = chans.length ? chans[0].length : 128;
    const all = new Float32Array(this.past.length + n);
    all.set(this.past);
    for (const c of this.muted ? [] : chans) for (let i = 0; i < n; ++i) all[this.past.length + i] += c[i] / chans.length;
    for (; this.at + this.half < all.length; this.at += this.step) {
      const first = Math.ceil(this.at - this.half + 1e-9), last = Math.floor(this.at + this.half - 1e-9);
      let v = 0;
      for (let i = Math.max(0, first); i <= last; ++i) v += all[i] * this.weight(i - this.at);
      this.out[this.n++] = v;
      if (this.n === this.out.length) {
        this.port.postMessage(this.out, [this.out.buffer]);
        this.out = new Float32Array(1600); this.n = 0;
      }
    }
    this.past = all.slice(all.length - 2 * this.half);
    this.at -= n;
    return true;
  }
}

class Mouth extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = []; this.at = 0; this.hold = 0; this.tick = 0; this.peak = 0; this.playing = false;
    this.port.onmessage = (e) => {
      if (e.data === "stop") { this.queue = []; this.at = 0; return; }
      if (!this.queue.length) this.hold = sampleRate * 0.15;   // a little in hand, for a next second that takes longer
      this.queue.push(e.data);
    };
  }
  process(_, outputs) {
    const out = outputs[0][0];
    if (this.hold > 0) this.hold -= out.length;
    else for (let i = 0; i < out.length && this.queue.length; ++i) {
      out[i] = this.queue[0][this.at++];
      this.peak = Math.max(this.peak, Math.abs(out[i]));
      if (this.at === this.queue[0].length) { this.queue.shift(); this.at = 0; }
    }
    for (const c of outputs[0].slice(1)) c.set(out);
    if (++this.tick % 8 === 0) {
      const on = this.queue.length > 0;
      if (on || this.playing) this.port.postMessage({ on, peak: this.peak });
      this.playing = on; this.peak = 0;
    }
    return true;
  }
}
registerProcessor("ears", Ears);
registerProcessor("mouth", Mouth);
