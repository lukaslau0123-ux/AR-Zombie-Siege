/**
 * telemetry.js — 事件觸發式面部情緒遙測（Event-Triggered Emotion Telemetry）
 *
 * 這是本作品的學術核心。設計要點：
 *
 *  1. 連續取樣、事件取窗
 *     Face Landmarker 以 ~15Hz 產出 52 維 blendshape。我們全部寫入環形緩衝，
 *     但**只在事件發生時**切出 [t-250ms, t+1000ms] 的窗口做統計，
 *     因此不需要高頻率地「判斷情緒」，只需要在關鍵時刻有資料。
 *
 *  2. 基線正規化
 *     每個人的臉部肌肉張力不同（有人天生嘴角上揚、有人天生眉毛下垂）。
 *     以指數移動平均維護「中性基線」，所有指標輸出都同時提供
 *     原始值與 delta（相對基線增量），後者才是可跨受試者比較的量。
 *
 *  3. 誠實的效度聲明
 *     blendshape 是「面部肌肉形變的回歸估計」，不是情緒的ground truth。
 *     本模組輸出的是 **facial action intensity**，情緒標籤只是便於閱讀的
 *     操作性命名。報告與 CSV 都會保留這項限制說明。
 */
import { CONFIG } from './config.js';
import { RingBuffer, clamp01, mean, peakAndLatency, uid, nowMs } from './util.js';

const BLEND_KEYS = [
  'eyeWide', 'browInnerUp', 'jawOpen',
  'browDown', 'mouthFrown', 'noseSneer',
  'mouthSmile', 'cheekSquint',
];

export const CSV_COLUMNS = [
  'session_id', 'timestamp_ms', 'event_type', 'index_type', 'wave', 'zombie_type',
  'hp', 'combo', 'dodge_state',
  'eyeWide', 'browInnerUp', 'jawOpen', 'browDown', 'mouthFrown', 'noseSneer',
  'mouthSmile', 'cheekSquint',
  'startle_index', 'stress_index', 'joy_index',
  'baseline_index', 'delta_index', 'peak_index', 'latency_ms', 'peak_pre',
  'reaction_ms', 'valid_samples',
];

/** 逐樣本事件窗 CSV 的欄位（一事件 38 行，每行一個取樣點） */
export const WINDOW_COLUMNS = [
  'session_id', 'event_id', 'event_type', 'index_type', 'timestamp_ms', 't_rel_ms',
  'wave', 'zombie_type', 'hp', 'combo', 'dodge_state',
  'eyeWide', 'browInnerUp', 'jawOpen', 'browDown', 'mouthFrown', 'noseSneer',
  'mouthSmile', 'cheekSquint',
  'startle_index', 'stress_index', 'joy_index',
  'baseline_index', 'delta_index',
];

/** 保留多少個事件的逐樣本窗（38 行 × 400 ≈ 15200 行，記憶體可接受） */
const MAX_WINDOW_EVENTS = 400;

/**
 * 三指標即時計算：
 *   startle = mean(eyeWide, browInnerUp, jawOpen)
 *   stress  = mean(browDown, mouthFrown, noseSneer)
 *   joy     = mean(mouthSmile, cheekSquint)
 */
export function computeIndices(bs) {
  const s = (a) => clamp01(a || 0);
  const startle = (s(bs.eyeWide) + s(bs.browInnerUp) + s(bs.jawOpen)) / 3;
  const stress = (s(bs.browDown) + s(bs.mouthFrown) + s(bs.noseSneer)) / 3;
  const joy = (s(bs.mouthSmile) * 0.5 + s(bs.cheekSquint) * 0.5);
  return { startle, stress, joy };
}

export class Telemetry {
  constructor() {
    const cfg = CONFIG.telemetry;
    this.enabled = cfg.enabled;
    this.sessionId = uid('S');
    this.startedAt = nowMs();

    const cap = Math.ceil(cfg.ringSeconds * cfg.sampleHz) * 2;
    this.ring = new RingBuffer(cap);
    this.events = [];          // 已結算的事件
    this.pending = [];         // 取樣中的事件窗
    this.rows = [];            // CSV 列
    this.windowRows = [];      // 逐樣本事件窗列（每事件 ~38 行）

    // 基線（EMA）
    this.baseline = { startle: 0.08, stress: 0.10, joy: 0.06, n: 0 };
    this.live = { startle: 0, stress: 0, joy: 0, delta: 0, at: 0 };
    this.liveHistory = new RingBuffer(240);

    this.hasFace = false;
    this.faceConfidence = 0;
    this._lastFaceAt = 0;
    this._lastFedFaceAt = null;
    this._eventSeq = 0;
  }

  /** 每次偵測到人臉就餵進來（~15Hz） */
  feed(face, ts) {
    if (!face?.blendshapes) {
      this.hasFace = false;
      return;
    }
    // 去重：game loop 每幀（~60Hz）都會呼叫 feed，但追蹤器只在 ~30Hz 產出新結果。
    // 若不去重，同一個 blendshape 樣本會被重複寫入 2–3 次，
    // 令事件窗行數由 38 膨脹到 45+、並扭曲 delta 與峰值統計。
    if (face.at != null && face.at === this._lastFedFaceAt) return;
    this._lastFedFaceAt = face.at;

    this.hasFace = true;
    this._lastFaceAt = ts;

    const bs = face.blendshapes;
    const idx = computeIndices(bs);
    const sample = { t: ts, bs: pickBlends(bs), ...idx };
    this.ring.push(sample);

    // 基線漂移：只在「非事件窗」期間更新，避免事件污染基線
    if (this.baseline.n < 2000 && !this.pending.length) {
      const a = CONFIG.telemetry.baselineAlpha;
      this.baseline.startle += (idx.startle - this.baseline.startle) * a;
      this.baseline.stress += (idx.stress - this.baseline.stress) * a;
      this.baseline.joy += (idx.joy - this.baseline.joy) * a;
      this.baseline.n++;
    }

    this.live = {
      ...idx,
      delta: idx.startle - this.baseline.startle,
      at: ts,
    };
    this.liveHistory.push({ t: ts, ...idx });

    // 推進未結算的事件窗
    this._advancePending(ts);
  }

  /**
   * 觸發一個情緒事件。
   * @param {string} type  blackout | jumpScare | playerHit | knockdown | headshot | zombieKill
   * @param {object} meta  { wave, zombieType, hp, combo, dodgeState, reactionMs, zombieId }
   */
  triggerEvent(type, meta = {}, ts = nowMs()) {
    if (!this.enabled) return null;
    const cfg = CONFIG.telemetry;
    const indexType = cfg.eventMap[type];
    if (!indexType) return null;

    const ev = {
      id: `E${++this._eventSeq}`,
      type,
      indexType,
      ts,
      meta,
      closeAt: ts + cfg.postWindowMs,
      sampleFrom: ts - cfg.preWindowMs,
      settled: false,
    };
    this.pending.push(ev);
    return ev;
  }

  _advancePending(ts) {
    for (let i = this.pending.length - 1; i >= 0; i--) {
      const ev = this.pending[i];
      if (ts >= ev.closeAt) {
        this._settle(ev);
        this.pending.splice(i, 1);
      }
    }
  }

  _settle(ev) {
    const cfg = CONFIG.telemetry;
    const win = this.ring.between(ev.sampleFrom, ev.closeAt);

    const key = ev.indexType;                  // startle | stress | joy
    const samples = win.map((s) => ({ t: s.t, v: s[key] }));
    const valid = samples.length;

    let peak = 0, latency = 0, peakPre = false;
    if (valid >= 2) {
      const pl = peakAndLatency(samples, ev.ts);
      peak = pl.peak;
      // 峰值若落在事件之前的 pre-window（−250ms 內），代表「事件發生時已經
      // 處於高位」，不存在「事件後達峰延遲」這回事。此時記為 0，
      // 並用 peak_pre 旗標在 CSV 標明，避免負數被誤讀成時序倒流。
      peakPre = pl.latencyMs < 0;
      latency = peakPre ? 0 : pl.latencyMs;
    }

    const meanVal = mean(samples.map((s) => s.v));
    const base = this.baseline[key];
    const delta = meanVal - base;

    // 事件窗內的微表情原始均值（供 CSV 完整記錄）
    const bsMean = {};
    for (const k of BLEND_KEYS) {
      bsMean[k] = valid ? mean(win.map((s) => s.bs[k] || 0)) : 0;
    }

    const indices = computeIndices(bsMean);

    ev.settled = true;
    ev.result = {
      mean: meanVal, peak, latencyMs: latency, peakPre, baseline: base, delta, valid,
    };

    const row = {
      session_id: this.sessionId,
      timestamp_ms: Math.round(ev.ts - this.startedAt),
      event_type: ev.type,
      index_type: key,
      wave: ev.meta.wave ?? '',
      zombie_type: ev.meta.zombieType ?? '',
      hp: ev.meta.hp ?? '',
      combo: ev.meta.combo ?? '',
      dodge_state: ev.meta.dodgeState ?? '',
      ...roundEach(bsMean, 3),
      startle_index: r3(indices.startle),
      stress_index: r3(indices.stress),
      joy_index: r3(indices.joy),
      baseline_index: r3(base),
      delta_index: r3(delta),
      peak_index: r3(peak),
      latency_ms: Math.round(latency),
      peak_pre: peakPre ? 1 : 0,
      reaction_ms: ev.meta.reactionMs != null ? Math.round(ev.meta.reactionMs) : '',
      valid_samples: valid,
    };

    this.rows.push(row);
    this.events.push(ev);
    if (this.rows.length > 5000) { this.rows.shift(); this.events.shift(); }

    // 逐樣本事件窗（提案規格：每事件 38 行）
    this._pushWindow(ev, win, samples, base);
  }

  /** 把一個事件的 38 個取樣點展開成長格式 CSV 列 */
  _pushWindow(ev, win, samples, base) {
    if (!win.length) return;
    const key = ev.indexType;
    const arr = win.map((s) => {
      const v = s[key] || 0;
      return {
        session_id: this.sessionId,
        event_id: ev.id,
        event_type: ev.type,
        index_type: key,
        timestamp_ms: Math.round(ev.ts - this.startedAt),
        t_rel_ms: Math.round(s.t - ev.ts),
        wave: ev.meta.wave ?? '',
        zombie_type: ev.meta.zombieType ?? '',
        hp: ev.meta.hp ?? '',
        combo: ev.meta.combo ?? '',
        dodge_state: ev.meta.dodgeState ?? '',
        ...s.bs,
        startle_index: r3(s.startle),
        stress_index: r3(s.stress),
        joy_index: r3(s.joy),
        baseline_index: r3(base),
        delta_index: r3(v - base),
      };
    });
    this.windowRows.push(...arr);
    // 只保留最近 MAX_WINDOW_EVENTS 個事件（約 1.5 萬行），避免長局爆記憶體
    const maxRows = MAX_WINDOW_EVENTS * Math.round((CONFIG.telemetry.preWindowMs + CONFIG.telemetry.postWindowMs) / 1000 * CONFIG.telemetry.sampleHz);
    if (this.windowRows.length > maxRows) {
      this.windowRows.splice(0, this.windowRows.length - maxRows);
    }
  }

  /** 強制結算所有未完成的事件（遊戲結束／匯出前呼叫） */
  flush(ts = nowMs()) {
    for (const ev of [...this.pending]) {
      if (this.ring.between(ev.sampleFrom, Math.min(ts, ev.closeAt)).length >= 1) this._settle(ev);
    }
    this.pending.length = 0;
  }

  /* ── 統計摘要（給 HUD 與報告用） ────────────────── */

  summary() {
    const by = (k) => this.events.filter((e) => e.indexType === k && e.result);
    const pack = (arr) => {
      if (!arr.length) return { n: 0, mean: 0, peak: 0, latency: 0, delta: 0 };
      return {
        n: arr.length,
        mean: r3(mean(arr.map((e) => e.result.mean))),
        peak: r3(Math.max(...arr.map((e) => e.result.peak))),
        latency: Math.round(mean(arr.map((e) => e.result.latencyMs))),
        delta: r3(mean(arr.map((e) => e.result.delta))),
      };
    };
    return {
      startle: pack(by('startle')),
      stress: pack(by('stress')),
      joy: pack(by('joy')),
      totalEvents: this.events.length,
      baseline: { ...this.baseline },
      live: this.live,
      hasFace: this.hasFace,
      ageMs: nowMs() - this._lastFaceAt,
      sessionId: this.sessionId,
    };
  }

  /* ── 匯出 ─────────────────────────────────────── */

  toCSV() {
    const head = CSV_COLUMNS.join(',');
    const lines = this.rows.map((row) =>
      CSV_COLUMNS.map((c) => {
        const v = row[c];
        if (v === undefined || v === null) return '';
        const s = String(v);
        return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
      }).join(',')
    );
    return '\uFEFF' + [head, ...lines].join('\r\n');
  }

  /** 事件層級的長格式 CSV（一事件一列，適合直接畫圖） */
  toEventsCSV() {
    const head = ['session_id', 'event_id', 'event_type', 'index_type', 't_rel_ms',
      'wave', 'zombie_type', 'hp', 'combo', 'mean_index', 'peak_index', 'baseline',
      'delta_index', 'latency_ms', 'peak_pre', 'reaction_ms', 'valid_samples'].join(',');
    const lines = this.events.filter((e) => e.result).map((e) => [
      this.sessionId, e.id, e.type, e.indexType, Math.round(e.ts - this.startedAt),
      e.meta.wave ?? '', e.meta.zombieType ?? '', e.meta.hp ?? '', e.meta.combo ?? '',
      r3(e.result.mean), r3(e.result.peak), r3(e.result.baseline),
      r3(e.result.delta), Math.round(e.result.latencyMs), e.result.peakPre ? 1 : 0,
      e.meta.reactionMs != null ? Math.round(e.meta.reactionMs) : '', e.result.valid,
    ].join(','));
    return '\uFEFF' + [head, ...lines].join('\r\n');
  }

  /**
   * 事件窗逐樣本 CSV —— 這才是提案 6.4 節描述的格式：
   * 每個事件切出 [−250ms, +1000ms]、30Hz → 約 38 行，每行一個取樣點。
   * 峰值與延遲不在此表重複（屬事件級衍生量，見 toEventsCSV）。
   */
  toWindowCSV() {
    const head = WINDOW_COLUMNS.join(',');
    const lines = this.windowRows.map((row) =>
      WINDOW_COLUMNS.map((c) => {
        const v = row[c];
        if (v === undefined || v === null) return '';
        const s = String(v);
        return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
      }).join(',')
    );
    return '\uFEFF' + [head, ...lines].join('\r\n');
  }

  /** 逐幀原始序列（研究用，檔案較大） */
  toRawCSV() {
    const head = ['session_id', 't_ms', ...BLEND_KEYS, 'startle', 'stress', 'joy'].join(',');
    const out = [];
    this.ring.forEach((s) => {
      if (!s) return;
      out.push([
        this.sessionId, Math.round(s.t - this.startedAt),
        ...BLEND_KEYS.map((k) => r3(s.bs[k] || 0)),
        r3(s.startle), r3(s.stress), r3(s.joy),
      ].join(','));
    });
    return '\uFEFF' + [head, ...out].join('\r\n');
  }

  /** 給報告用的 JSON 摘要 */
  toJSON() {
    return JSON.stringify({
      session_id: this.sessionId,
      generated_at: new Date().toISOString(),
      disclaimer: '本數據為面部動作單元（blendshape）強度的估計值，非情緒的真實量測。情緒標籤僅為操作性命名。',
      summary: this.summary(),
      events: this.events.filter((e) => e.result).map((e) => ({
        id: e.id, type: e.type, index: e.indexType,
        t_ms: Math.round(e.ts - this.startedAt),
        meta: e.meta, result: {
          mean: r3(e.result.mean), peak: r3(e.result.peak),
          baseline: r3(e.result.baseline), delta: r3(e.result.delta),
          latency_ms: Math.round(e.result.latencyMs), valid: e.result.valid,
        },
      })),
    }, null, 2);
  }

  reset() {
    this.sessionId = uid('S');
    this.startedAt = nowMs();
    this.ring.clear();
    this.liveHistory.clear();
    this.events.length = 0;
    this.pending.length = 0;
    this.rows.length = 0;
    this.windowRows.length = 0;
    this.baseline = { startle: 0.08, stress: 0.10, joy: 0.06, n: 0 };
    this._eventSeq = 0;
  }
}

/* ── 小工具 ────────────────────────────────────── */

function pickBlends(bs) {
  const o = {};
  for (const k of BLEND_KEYS) o[k] = bs[k] || 0;
  return o;
}
const r3 = (v) => Math.round((v || 0) * 1000) / 1000;
function roundEach(obj, d) {
  const o = {};
  for (const k in obj) o[k] = Math.round(obj[k] * 10 ** d) / 10 ** d;
  return o;
}
