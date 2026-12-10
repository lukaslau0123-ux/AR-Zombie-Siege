/**
 * audio.js — 程序化音效（WebAudio）
 * 不使用任何外部音檔：全部由振盪器與雜訊緩衝即時合成，
 * 因此專案零素材依賴、載入即用，亦避免版權問題。
 */
import { CONFIG } from './config.js';
import { clamp01, rand } from './util.js';

export class AudioEngine {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.noiseBuf = null;
    this.enabled = CONFIG.audio.enabled;
    this._lastShot = 0;
  }

  /** 必須由使用者手勢觸發（瀏覽器自動播放政策） */
  async unlock() {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') await this.ctx.resume();
      return;
    }
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) { this.enabled = false; return; }
    this.ctx = new AC({ latencyHint: 'interactive' });
    this.master = this.ctx.createGain();
    this.master.gain.value = this.enabled ? CONFIG.audio.master : 0;

    // 輕微壓縮，避免大量疊音爆音
    const comp = this.ctx.createDynamicsCompressor();
    comp.threshold.value = -18;
    comp.knee.value = 24;
    comp.ratio.value = 6;
    comp.attack.value = 0.003;
    comp.release.value = 0.22;

    this.master.connect(comp).connect(this.ctx.destination);
    this.noiseBuf = this._makeNoise(1.2);
  }

  setEnabled(on) {
    this.enabled = on;
    if (this.master) {
      this.master.gain.setTargetAtTime(on ? CONFIG.audio.master : 0, this.ctx.currentTime, 0.05);
    }
  }

  get ready() { return !!this.ctx && this.enabled; }
  get t() { return this.ctx ? this.ctx.currentTime : 0; }

  _makeNoise(seconds) {
    const sr = this.ctx.sampleRate;
    const len = Math.floor(sr * seconds);
    const buf = this.ctx.createBuffer(1, len, sr);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    return buf;
  }

  _noise(dur, gain, filterType, freq, q = 1, decay = true) {
    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuf;
    src.playbackRate.value = rand(0.9, 1.12);
    const f = this.ctx.createBiquadFilter();
    f.type = filterType;
    f.frequency.value = freq;
    f.Q.value = q;
    const g = this.ctx.createGain();
    const t0 = this.t;
    g.gain.setValueAtTime(0, t0);
    g.gain.linearRampToValueAtTime(gain, t0 + 0.006);
    if (decay) g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    src.connect(f).connect(g).connect(this.master);
    src.start(t0);
    src.stop(t0 + dur + 0.02);
    return g;
  }

  _tone(freq, dur, gain, type = 'sine', slideTo = null, delay = 0) {
    const o = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    o.type = type;
    const t0 = this.t + delay;
    o.frequency.setValueAtTime(freq, t0);
    if (slideTo !== null) o.frequency.exponentialRampToValueAtTime(Math.max(slideTo, 1), t0 + dur);
    g.gain.setValueAtTime(0, t0);
    g.gain.linearRampToValueAtTime(gain, t0 + 0.008);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    o.connect(g).connect(this.master);
    o.start(t0);
    o.stop(t0 + dur + 0.02);
  }

  /* ── 具體音效 ──────────────────────────────────── */

  shot() {
    if (!this.ready) return;
    const t = this.t;
    if (t - this._lastShot < 0.02) return;
    this._lastShot = t;
    this._noise(0.16, 0.5, 'highpass', 900, 0.8);
    this._tone(320, 0.14, 0.35, 'square', 60);
    this._tone(1200, 0.05, 0.12, 'triangle', 400);
  }

  empty() {
    if (!this.ready) return;
    this._tone(1400, 0.035, 0.16, 'square', 900);
    this._noise(0.05, 0.1, 'bandpass', 2600, 6);
  }

  reload() {
    if (!this.ready) return;
    this._noise(0.07, 0.22, 'bandpass', 1600, 8);
    setTimeout(() => { if (this.ready) this._noise(0.09, 0.26, 'bandpass', 900, 6); }, 260);
    setTimeout(() => { if (this.ready) this._tone(520, 0.09, 0.2, 'square', 780); }, 560);
  }

  reloadDone() {
    if (!this.ready) return;
    this._tone(760, 0.1, 0.22, 'square', 1140);
    this._tone(1140, 0.14, 0.14, 'sine', 1520, 0.06);
  }

  hitFlesh() {
    if (!this.ready) return;
    this._noise(0.2, 0.5, 'lowpass', 520, 1.2);
    this._tone(96, 0.2, 0.34, 'sine', 44);
  }

  headshot() {
    if (!this.ready) return;
    this._noise(0.28, 0.62, 'lowpass', 900, 1.5);
    this._tone(180, 0.24, 0.4, 'triangle', 60);
    this._tone(1560, 0.12, 0.16, 'square', 2100, 0.01);
    this._tone(2100, 0.2, 0.1, 'sine', 2500, 0.07);
  }

  zombieGrowl() {
    if (!this.ready) return;
    this._tone(rand(58, 78), rand(0.5, 0.9), 0.16, 'sawtooth', rand(38, 50));
    this._noise(0.5, 0.08, 'lowpass', 420, 0.7);
  }

  zombieAttack() {
    if (!this.ready) return;
    this._noise(0.24, 0.36, 'bandpass', 720, 1.2);
    this._tone(140, 0.22, 0.24, 'sawtooth', 62);
  }

  playerHurt() {
    if (!this.ready) return;
    this._noise(0.3, 0.5, 'lowpass', 340, 0.9);
    this._tone(210, 0.28, 0.3, 'sawtooth', 70);
  }

  blackout() {
    if (!this.ready) return;
    const g = this._noise(1.5, 0.34, 'lowpass', 1400, 0.6, false);
    const t0 = this.t;
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + 1.5);
    this._tone(44, 1.4, 0.24, 'sine', 28);
  }

  jumpScare() {
    if (!this.ready) return;
    this._noise(0.6, 0.75, 'highpass', 700, 0.5);
    this._tone(880, 0.35, 0.3, 'sawtooth', 120);
    this._tone(1500, 0.28, 0.2, 'square', 200, 0.02);
  }

  waveStart(n) {
    if (!this.ready) return;
    this._tone(220, 0.3, 0.22, 'sawtooth', 330);
    this._tone(330, 0.42, 0.18, 'triangle', 440, 0.14);
  }

  waveClear() {
    if (!this.ready) return;
    [523, 659, 784, 1047].forEach((f, i) => this._tone(f, 0.28, 0.18, 'sine', null, i * 0.075));
  }

  gameOver() {
    if (!this.ready) return;
    this._tone(300, 1.1, 0.3, 'sawtooth', 52);
    this._tone(150, 1.4, 0.22, 'sine', 38, 0.15);
    this._noise(1.2, 0.2, 'lowpass', 500, 0.6);
  }

  ui() {
    if (!this.ready) return;
    this._tone(880, 0.05, 0.12, 'square', 1080);
  }

  calib() {
    if (!this.ready) return;
    this._tone(660, 0.09, 0.14, 'sine', 880);
  }

  /** 情緒指數即時聽覺回饋：音高與音量隨強度上升 */
  emotionBlip(kind, intensity) {
    if (!this.ready) return;
    const i = clamp01(intensity);
    const table = {
      startle: [880, 'triangle'],
      stress: [300, 'sawtooth'],
      joy: [1180, 'sine'],
    };
    const [f, type] = table[kind] || table.joy;
    this._tone(f * (0.9 + i * 0.5), 0.1 + i * 0.08, 0.05 + i * 0.1, type, f * 0.7);
  }
}
