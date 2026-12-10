/**
 * util.js — 數學、幾何、平滑與時間工具
 * 純函式為主，便於單元測試與在報告中引用。
 */

export const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
export const clamp01 = (v) => clamp(v, 0, 1);
export const lerp = (a, b, t) => a + (b - a) * t;
export const invLerp = (a, b, v) => (b === a ? 0 : (v - a) / (b - a));
export const remap = (v, a, b, c, d) => c + (d - c) * clamp01(invLerp(a, b, v));
export const smoothstep = (t) => { t = clamp01(t); return t * t * (3 - 2 * t); };
export const rand = (a = 0, b = 1) => a + Math.random() * (b - a);
export const randInt = (a, b) => Math.floor(rand(a, b + 1));
export const pick = (arr) => arr[(Math.random() * arr.length) | 0];
export const TAU = Math.PI * 2;

export const dist2 = (ax, ay, bx, by) => { const dx = ax - bx, dy = ay - by; return dx * dx + dy * dy; };
export const dist = (ax, ay, bx, by) => Math.sqrt(dist2(ax, ay, bx, by));
export const dist3 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));

export const lerp2 = (a, b, t) => ({ x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t) });
export const mid2 = (a, b) => ({ x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 });

/** 指數移動平均：dt 為秒，damp 越大跟得越緊 */
export function ema(current, target, damp, dt) {
  const a = 1 - Math.exp(-damp * Math.max(dt, 0));
  return current + (target - current) * a;
}

/** 純量 EMA，alpha 直接指定（報告引用 0.35 即此值） */
export function emaAlpha(current, target, alpha) {
  return current + (target - current) * alpha;
}

export const deg = (r) => (r * 180) / Math.PI;
export const rad = (d) => (d * Math.PI) / 180;

/** 簡易可重現亂數（mulberry32），供測試與模擬模式使用 */
export function makeRng(seed = 1) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 環形緩衝：固定容量，支援時間窗查詢 */
export class RingBuffer {
  constructor(capacity) {
    this.capacity = capacity | 0;
    this.buf = new Array(this.capacity);
    this.head = 0;
    this.size = 0;
  }
  push(item) {
    this.buf[this.head] = item;
    this.head = (this.head + 1) % this.capacity;
    if (this.size < this.capacity) this.size++;
  }
  /** 由舊到新迭代 */
  forEach(fn) {
    for (let i = 0; i < this.size; i++) {
      const idx = (this.head - this.size + i + this.capacity * 2) % this.capacity;
      fn(this.buf[idx], i);
    }
  }
  /** 取出時間戳落在 [t0, t1] 的項目（由舊到新） */
  between(t0, t1) {
    const out = [];
    this.forEach((it) => {
      if (it && it.t >= t0 && it.t <= t1) out.push(it);
    });
    return out;
  }
  last() {
    if (!this.size) return null;
    return this.buf[(this.head - 1 + this.capacity) % this.capacity];
  }
  clear() { this.head = 0; this.size = 0; }
}

export const nowMs = () => performance.now();

export function fmtTime(ms) {
  const s = Math.floor(ms / 1000);
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}

export function fmtPct(v, digits = 0) {
  return `${(v * 100).toFixed(digits)}%`;
}

/** 標準差 */
export function stddev(arr) {
  if (!arr.length) return 0;
  const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
  const v = arr.reduce((a, b) => a + (b - mean) ** 2, 0) / arr.length;
  return Math.sqrt(v);
}

export const mean = (arr) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0);
export const max = (arr) => (arr.length ? arr.reduce((a, b) => (b > a ? b : a), arr[0]) : 0);

/** 峰值與達峰延遲 */
export function peakAndLatency(samples, t0) {
  let peak = -Infinity, peakT = t0;
  for (const s of samples) {
    if (s.v > peak) { peak = s.v; peakT = s.t; }
  }
  return { peak: peak === -Infinity ? 0 : peak, latencyMs: peakT - t0 };
}

/** 產生唯一 ID */
export function uid(prefix = 'id') {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

/** 安全的 Blob 下載（瀏覽器沙箱中唯一可用的「寫檔」途徑） */
export function downloadBlob(filename, content, mime = 'text/csv;charset=utf-8') {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
