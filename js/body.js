/**
 * body.js — 上半身姿態 → 閃避判定與受擊框
 *
 * 核心思想（本作品的技術主張之一）：
 *   不使用「左／中／右三線」的離散軌道，而是把 Pose Landmarker 的
 *   真實關節點直接投影到遊戲畫面座標，形成**連續的受擊幾何**。
 *   玩家往左傾 0.1 或 0.5 個肩寬，命中判定就跟著移動 0.1 或 0.5，
 *   閃避是物理性的、連續的，而不是「命中／未命中」二元的軌道判定。
 *
 * 輸出：
 *   lean   ：肩部中點水平位移 / 肩寬（正 = 玩家向右，單位：肩寬倍數）
 *   crouch ：肩部中點垂直位移 / 肩寬（正 = 下蹲）
 *   roll   ：肩線傾角（弧度，正 = 右肩下沉）
 *   hurtboxes：頭部圓 + 軀幹橢圓（正規化 0..1 視圖座標）
 */
import { CONFIG } from './config.js';
import { clamp, clamp01, dist, emaAlpha, lerp } from './util.js';

const NEUTRAL = {
  shoulder: {
    l: { x: 0.36, y: 0.60 },
    r: { x: 0.64, y: 0.60 },
    mid: { x: 0.50, y: 0.60 },
    w: 0.28,
  },
  head: { x: 0.50, y: 0.34, w: 0.16 },
  hipMid: { x: 0.50, y: 0.88 },
};

export class PlayerBody {
  constructor() {
    this.calibrated = false;
    this.baseline = {
      midX: NEUTRAL.shoulder.mid.x,
      midY: NEUTRAL.shoulder.mid.y,
      shoulderW: NEUTRAL.shoulder.w,
      headY: NEUTRAL.head.y,
      rollRad: 0,
    };

    this.lean = 0;
    this.crouch = 0;
    this.roll = 0;
    this.leanSmoothed = 0;
    this.crouchSmoothed = 0;
    this.rollSmoothed = 0;

    this.state = 'upright';
    this.dodgeVec = { x: 0, y: 0 };

    this.poseVisible = false;
    this.poseAgeMs = 1e9;
    this.quality = 0;
    this._holdUntil = 0;

    this.hurtboxes = this._buildHurtboxes(0.5, 0.34, 0.28);
    this._lastGoodPose = null;
    this.calibrationSamples = [];
  }

  /** 以當前姿態建立基準（校準） */
  calibrate(pose) {
    if (!pose) return false;
    const s = pose.shoulder;
    this.baseline.midX = s.mid.x;
    this.baseline.midY = s.mid.y;
    this.baseline.shoulderW = s.w;
    this.baseline.headY = pose.head.y;
    this.baseline.rollRad = Math.atan2(s.r.y - s.l.y, s.r.x - s.l.x);
    this.calibrated = true;
    this.calibrationSamples.length = 0;
    return true;
  }

  /** 收集中立姿勢樣本；取中位數作為基準，比單幀更穩 */
  pushCalibrationSample(pose) {
    if (!pose) return 0;
    this.calibrationSamples.push({
      midX: pose.shoulder.mid.x,
      midY: pose.shoulder.mid.y,
      w: pose.shoulder.w,
      headY: pose.head.y,
      roll: Math.atan2(pose.shoulder.r.y - pose.shoulder.l.y, pose.shoulder.r.x - pose.shoulder.l.x),
    });
    return this.calibrationSamples.length;
  }

  finalizeCalibration() {
    const s = this.calibrationSamples;
    if (s.length < 5) return false;
    const med = (key) => {
      const v = s.map((o) => o[key]).sort((a, b) => a - b);
      return v[Math.floor(v.length / 2)];
    };
    this.baseline.midX = med('midX');
    this.baseline.midY = med('midY');
    this.baseline.shoulderW = Math.max(med('w'), 0.05);
    this.baseline.headY = med('headY');
    this.baseline.rollRad = med('roll');
    this.calibrated = true;
    this.calibrationSamples.length = 0;
    return true;
  }

  /**
   * @param {object|null} pose  tracker.out.pose
   * @param {number} ts
   * @param {{x:number,y:number}} keyboard 鍵鼠降級輸入 (-1..1)
   */
  update(pose, ts, keyboard = { x: 0, y: 0 }) {
    const cfg = CONFIG.body;

    if (pose) {
      this.poseVisible = true;
      this.poseAgeMs = 0;
      this._lastGoodPose = pose;
      this.quality = clamp01(pose.shoulder.w / 0.30);
    } else {
      this.poseAgeMs = ts - (this._lastGoodPose?.at ?? 0);
      this.poseVisible = this.poseAgeMs < cfg.poseLossGraceMs;
      this.quality = this.poseVisible ? this.quality * 0.95 : 0;
    }

    const src = pose || (this.poseVisible ? this._lastGoodPose : null);

    if (src && this.calibrated) {
      const b = this.baseline;
      const w = Math.max(b.shoulderW, 0.05);

      this.lean = (src.shoulder.mid.x - b.midX) / w;
      this.crouch = (src.shoulder.mid.y - b.midY) / w;
      const rollNow = Math.atan2(src.shoulder.r.y - src.shoulder.l.y, src.shoulder.r.x - src.shoulder.l.x);
      let dRoll = rollNow - b.rollRad;
      // 正規化到 [-π, π]
      while (dRoll > Math.PI) dRoll -= Math.PI * 2;
      while (dRoll < -Math.PI) dRoll += Math.PI * 2;
      this.roll = dRoll;
    } else {
      // 未校準或無姿態：直接吃鍵鼠輸入
      this.lean = lerp(this.lean, keyboard.x * cfg.leanDodgeThreshold * 1.25, 0.2);
      this.crouch = lerp(this.crouch, keyboard.y > 0.5 ? cfg.crouchDodgeThreshold * 1.3 : 0, 0.2);
      this.roll = lerp(this.roll, 0, 0.2);
    }

    // 鍵鼠可疊加在姿態之上（有手也能用鍵盤微調；無姿態時為主輸入）
    if (keyboard.x !== 0) this.lean += keyboard.x * cfg.leanDodgeThreshold * 1.2 * 0.25;
    if (keyboard.y > 0) this.crouch += cfg.crouchDodgeThreshold * 1.2 * 0.25;

    // EMA 平滑（α = 0.35，報告引用值）
    this.leanSmoothed = emaAlpha(this.leanSmoothed, this.lean, cfg.smoothAlpha);
    this.crouchSmoothed = emaAlpha(this.crouchSmoothed, this.crouch, cfg.smoothAlpha);
    this.rollSmoothed = emaAlpha(this.rollSmoothed, this.roll, cfg.smoothAlpha);

    this._classifyState();
    this._updateHurtboxes(src);

    return this;
  }

  _classifyState() {
    const cfg = CONFIG.body;
    const l = this.leanSmoothed;
    const c = this.crouchSmoothed;
    const r = this.rollSmoothed;

    const crouching = c > cfg.crouchDodgeThreshold;
    // 傾身：肩膀位移或肩線傾角任一超標即算（兩種動作都允許）
    const leaningRight = l > cfg.leanDodgeThreshold || r > cfg.twistDodgeThreshold;
    const leaningLeft = l < -cfg.leanDodgeThreshold || r < -cfg.twistDodgeThreshold;

    this.dodgeVec.x = clamp(l / cfg.leanDodgeThreshold, -1, 1);
    this.dodgeVec.y = clamp01(c / cfg.crouchDodgeThreshold);

    if (crouching && leaningLeft) this.state = 'crouchLeft';
    else if (crouching && leaningRight) this.state = 'crouchRight';
    else if (crouching) this.state = 'crouch';
    else if (leaningLeft) this.state = 'leanLeft';
    else if (leaningRight) this.state = 'leanRight';
    else this.state = 'upright';
  }

  _updateHurtboxes(pose) {
    const cfg = CONFIG.body;

    if (pose) {
      // 真實姿態：直接投影到正規化視圖座標，閃避即物理位移
      const s = pose.shoulder;
      const head = pose.head;
      const hip = pose.hipMid;

      const headR = clamp(s.w * 0.30, 0.035, 0.11);
      const torsoW = clamp(s.w * 0.55, 0.06, 0.22);
      const torsoH = clamp(dist(s.mid.x, s.mid.y, hip.x, hip.y) * 0.75, 0.07, 0.30);
      const torsoY = (s.mid.y + hip.y) * 0.5;

      this.hurtboxes = {
        head: { x: head.x, y: head.y, r: headR },
        torso: { x: (s.mid.x + hip.x) * 0.5, y: torsoY, rx: torsoW, ry: torsoH },
        source: 'pose',
      };
    } else {
      // 無姿態：以正規化偏移合成
      const dx = this.leanSmoothed * cfg.lateralPxPerUnit / CONFIG.view.width;
      const dy = this.crouchSmoothed * cfg.verticalPxPerUnit / CONFIG.view.height;
      const hx = clamp(0.5 + dx, 0.05, 0.95);
      const hy = clamp(0.34 + dy, 0.08, 0.9);
      this.hurtboxes = this._buildHurtboxes(hx, hy, 0.28 + dy * 0.2);
      this.hurtboxes.source = 'synthetic';
    }
  }

  _buildHurtboxes(cx, headY, shoulderW) {
    return {
      head: { x: cx, y: headY, r: clamp(shoulderW * 0.30, 0.035, 0.11) },
      torso: { x: cx, y: headY + shoulderW * 0.95, rx: shoulderW * 0.55, ry: shoulderW * 0.72 },
      source: 'synthetic',
    };
  }

  /** 供渲染用：玩家在畫面上的錨點 */
  anchor() {
    return { x: this.hurtboxes.torso.x, y: this.hurtboxes.head.y };
  }

  get stateLabel() {
    return {
      upright: '站立',
      crouch: '下蹲',
      leanLeft: '左傾',
      leanRight: '右傾',
      crouchLeft: '蹲左',
      crouchRight: '蹲右',
    }[this.state] || this.state;
  }

  /** 目前是否處於有效的閃避狀態（非站立） */
  get isDodging() {
    return this.state !== 'upright';
  }

  reset() {
    this.lean = this.crouch = this.roll = 0;
    this.leanSmoothed = this.crouchSmoothed = this.rollSmoothed = 0;
    this.state = 'upright';
    this._lastGoodPose = null;
    this.hurtboxes = this._buildHurtboxes(0.5, 0.34, 0.28);
  }
}

/* ── 幾何碰撞 ──────────────────────────────────── */

/** 圓 vs 軸對齊矩形是否相交 */
export function circleRect(cx, cy, r, rx, ry, rw, rh) {
  const nx = clamp(cx, rx, rx + rw);
  const ny = clamp(cy, ry, ry + rh);
  const dx = cx - nx, dy = cy - ny;
  return dx * dx + dy * dy <= r * r;
}

/** 圓 vs 橢圓 */
export function circleEllipse(cx, cy, r, ex, ey, rx, ry) {
  const nx = (cx - ex) / (rx + 1e-6);
  const ny = (cy - ey) / (ry + 1e-6);
  return nx * nx + ny * ny <= 1 + r / Math.max(rx, ry) * 0.5;
}

/** 受擊框與爪擊矩形是否相交；回傳 'head' | 'torso' | null */
export function resolveHit(hurtboxes, claw) {
  const h = hurtboxes.head;
  const t = hurtboxes.torso;

  if (circleRect(h.x, h.y, h.r, claw.x, claw.y, claw.w, claw.h)) return 'head';
  if (circleEllipse(t.x, t.y, Math.min(t.rx, t.ry) * 0.6, t.x, t.y, t.rx, t.ry) &&
      circleRect(t.x, t.y, t.rx * 0.85, claw.x, claw.y, claw.w, claw.h)) return 'torso';
  return null;
}
