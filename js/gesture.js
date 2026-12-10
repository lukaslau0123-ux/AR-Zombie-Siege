/**
 * gesture.js — 手部手勢 → 遊戲輸入
 *
 * 三種手勢（論文/提案對應）：
 *   1. 食指指向      → 準星移動（Precision Finger-Gun）
 *   2. 拇指下壓      → 扣扳機開火（帶遲滯，避免抖動連發）
 *   3. 張掌上揮      → 換彈匣（Reload）
 *
 * 另外提供鍵鼠降級輸入，兩者可並存（有手用於手、無手用滑鼠）。
 */
import { CONFIG } from './config.js';
import { clamp01, dist, ema, nowMs } from './util.js';

export class GestureInput {
  constructor() {
    this.aim = { x: 0.5, y: 0.5 };
    this.rawAim = { x: 0.5, y: 0.5 };
    this.present = false;
    this.confidence = 0;
    this.reloading = false;

    this._armed = false;           // 扳機目前是否「可扣」
    this._triggerHeldSince = 0;
    this._fired = false;           // 本幀是否剛擊發
    this._lastHandAt = 0;
    this._lostSince = 0;

    this._wristHistory = [];       // {y, t} 用於上揮偵測
    this._reloadFlag = false;
    this._lastReloadAt = -1e9;

    // 鍵鼠
    this.pointer = { x: 0.5, y: 0.5, down: false };
    this.keys = new Set();
    this.usingPointer = false;
  }

  /* ── 鍵鼠綁定 ──────────────────────────────────── */
  attachPointer(el) {
    const toNorm = (e) => {
      const r = el.getBoundingClientRect();
      return {
        x: clamp01((e.clientX - r.left) / r.width),
        y: clamp01((e.clientY - r.top) / r.height),
      };
    };
    el.addEventListener('pointermove', (e) => {
      const p = toNorm(e);
      this.pointer.x = p.x; this.pointer.y = p.y;
      this.usingPointer = true;
    });
    el.addEventListener('pointerdown', (e) => {
      const p = toNorm(e);
      this.pointer.x = p.x; this.pointer.y = p.y;
      this.pointer.down = true;
      this.usingPointer = true;
    });
    window.addEventListener('pointerup', () => { this.pointer.down = false; });

    window.addEventListener('keydown', (e) => {
      this.keys.add(e.code);
      if (e.code === 'KeyR') this._requestReload();
    });
    window.addEventListener('keyup', (e) => this.keys.delete(e.code));
    window.addEventListener('blur', () => { this.keys.clear(); this.pointer.down = false; });
  }

  _requestReload() {
    const t = nowMs();
    if (t - this._lastReloadAt < CONFIG.gesture.reloadCooldownMs) return;
    this._lastReloadAt = t;
    this._reloadFlag = true;
  }

  /* ── 每幀更新 ──────────────────────────────────── */
  update(hand, dt, ts) {
    const g = CONFIG.gesture;
    this._fired = false;
    const reloadEvt = this._reloadFlag;
    this._reloadFlag = false;

    /* 手部存在性 */
    if (hand) {
      this.present = true;
      this._lastHandAt = ts;
      this._lostSince = 0;
    } else if (ts - this._lastHandAt > g.aimLossHoldMs) {
      this.present = false;
    }

    /* 準星 */
    if (hand && this.present) {
      this.rawAim.x = hand.aim.x;
      this.rawAim.y = hand.aim.y;
      this.usingPointer = false;
      // 阻尼跟隨：以幀率無關的 EMA
      const damp = g.aimSmoothing;
      this.aim.x = ema(this.aim.x, this.rawAim.x, damp, dt);
      this.aim.y = ema(this.aim.y, this.rawAim.y, damp, dt);
      this.confidence = 1;
    } else if (this.usingPointer) {
      this.aim.x = ema(this.aim.x, this.pointer.x, 30, dt);
      this.aim.y = ema(this.aim.y, this.pointer.y, 30, dt);
      this.confidence = 0.8;
    } else {
      // 完全失去輸入：準星回到中央（避免卡在邊角）
      this.aim.x = ema(this.aim.x, 0.5, 2.2, dt);
      this.aim.y = ema(this.aim.y, 0.5, 2.2, dt);
      this.confidence = 0;
    }

    /* 扳機：手勢 + 滑鼠並存 */
    let wantFire = false;
    let triggerValue = 0;

    if (hand && this.present) {
      const closed = hand.triggerRatio < g.triggerClosed;
      const open = hand.triggerRatio > g.triggerOpen;
      // 0 = 完全張開，1 = 完全扣下（供 HUD 顯示）
      triggerValue = clamp01(
        (g.triggerOpen - hand.triggerRatio) / Math.max(1e-4, g.triggerOpen - g.triggerClosed)
      );

      if (closed && !this._armed) {
        // 需持續穩定一段時間才承認，過濾瞬時抖動
        if (this._triggerHeldSince === 0) this._triggerHeldSince = ts;
        if (ts - this._triggerHeldSince >= g.triggerMinHoldMs) {
          this._armed = true;
          this._triggerHeldSince = 0;
          wantFire = true;
        }
      } else if (open) {
        this._armed = false;
        this._triggerHeldSince = 0;
      }
    } else {
      this._armed = false;
      this._triggerHeldSince = 0;
      if (this.pointer.down) triggerValue = 1;
    }
    this.trigger = triggerValue;

    // 滑鼠點擊：邊緣觸發
    if (this.pointer.down && !this._mouseWasDown) wantFire = true;
    this._mouseWasDown = this.pointer.down;

    // 空白鍵也可開火（無滑鼠的輔助）
    if (this.keys.has('Space')) {
      if (!this._spaceWasDown) wantFire = true;
      this._spaceWasDown = true;
    } else this._spaceWasDown = false;

    this._fired = wantFire;

    /* 上揮換彈 */
    if (hand && this.present) {
      this._wristHistory.push({ y: hand.wrist.y, t: ts });
      const cut = ts - g.reloadSwipeWindowMs;
      while (this._wristHistory.length && this._wristHistory[0].t < cut) this._wristHistory.shift();

      if (this._wristHistory.length >= 3) {
        const first = this._wristHistory[0];
        const last = this._wristHistory[this._wristHistory.length - 1];
        const rise = first.y - last.y;   // 影像 y 軸向下，上移為正
        // 需同時為張掌（避免瞄準時手自然微動誤觸）
        const openPalm = hand.extended >= g.openPalmMinFingers;
        if (rise > g.reloadSwipeUp && openPalm) {
          this._requestReload();
          this._wristHistory.length = 0;
        }
      }
    } else {
      this._wristHistory.length = 0;
    }

    return { fire: wantFire, reload: reloadEvt || this._reloadFlag, aim: this.aim };
  }

  /* ── 傾身/下蹲（鍵鼠降級） ─────────────────────── */
  keyboardLean() {
    let x = 0, y = 0;
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) x -= 1;
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) x += 1;
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) y += 1;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) y -= 1;
    return { x, y };
  }

  reset() {
    this._armed = false;
    this._triggerHeldSince = 0;
    this._fired = false;
    this._wristHistory.length = 0;
    this._reloadFlag = false;
  }
}
