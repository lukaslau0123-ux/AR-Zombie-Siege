/**
 * game.js — 遊戲狀態機、主循環、事件導演
 *
 * 這裡把五個子系統黏起來：
 *   Tracker（感知）→ GestureInput / PlayerBody（輸入）→ ZombieManager（世界）
 *   → Renderer（視覺）→ Telemetry（量測）
 *
 * 設計取捨：
 *  1. 主循環用 rAF，但**偵測**獨立節流（≈30Hz），並在偵測耗時上升時自動降頻，
 *     避免 MediaPipe 阻塞導致手感崩壞。渲染不受偵測影響。
 *  2. 所有幾何判定（射擊命中、爪擊命中）都在**同一個螢幕像素座標系**完成，
 *     且與繪製使用同一個 Renderer.normToScreen 映射 → 判定 = 所見。
 *  3. 情緒事件在「遊戲邏輯發生的那一瞬間」觸發，時間戳即事件時間，
 *     因此 latency_ms 是可信的反應延遲。
 */
import { CONFIG } from './config.js';
import { clamp, clamp01, nowMs, fmtTime } from './util.js';
import { Renderer } from './render.js';
import { GestureInput } from './gesture.js';
import { PlayerBody, resolveHit } from './body.js';
import { ZombieManager, ZONE } from './zombies.js';
import { Telemetry } from './telemetry.js';
import { AudioEngine } from './audio.js';
import { projectZombie } from './proj.js';

export const GS = {
  BOOT: 'boot',
  LOADING: 'loading',
  MENU: 'menu',
  CALIBRATE: 'calibrate',
  PLAYING: 'playing',
  INTERMISSION: 'intermission',
  PAUSED: 'paused',
  GAME_OVER: 'gameover',
};

export class Game {
  /**
   * @param {object} o
   * @param {HTMLCanvasElement} o.canvas
   * @param {HTMLVideoElement} o.video
   * @param {object} o.tracker   Tracker 或 MockTracker
   * @param {(evt:object)=>void} [o.onState]
   */
  constructor({ canvas, video, tracker, onState }) {
    this.canvas = canvas;
    this.video = video;

    this.renderer = new Renderer(canvas);
    this.gesture = new GestureInput();
    this.body = new PlayerBody();
    this.zombies = new ZombieManager();
    this.telemetry = new Telemetry();
    this.audio = new AudioEngine();

    this.tracker = tracker;
    this.onState = onState || (() => {});

    this.state = GS.BOOT;
    this.t = 0;
    this.lastFrameAt = 0;
    this.dt = 0;

    /* 玩家 */
    this.hp = CONFIG.player.maxHp;
    this.ammo = CONFIG.player.magSize;
    this.reloading = false;
    this.reloadEndAt = 0;
    this.nextFireAt = 0;
    this.invulnUntil = 0;

    /* 導演 */
    this.wave = 1;
    this.waveStartAt = 0;
    this.intermissionUntil = 0;
    this.banner = '';
    this.bannerUntil = 0;
    this.blackoutUntil = 0;
    this.blackoutScared = false;
    this.scareAt = 0;

    /* 統計 */
    this.stats = {
      shots: 0, hits: 0, headshots: 0, kills: 0,
      hitsTaken: 0, dodges: 0, grazes: 0,
      startedAt: 0, endedAt: 0, waveReached: 1,
    };

    /* 偵測節流（自適應） */
    this._detectInterval = CONFIG.capture.detectIntervalMs;
    this._nextDetectAt = 0;
    this._detectCostMs = 0;
    this._lastOut = { hand: null, pose: null, face: null, stats: {} };

    /* 校準 */
    this.calibSamplesNeeded = 30;
    this.calibEndAt = 0;

    this._raf = 0;
    this._running = false;
    this._acc = 0;

    this.gesture.attachPointer(canvas);
  }

  /* ═══════════════ 生命週期 ═══════════════ */

  setState(s) {
    this.state = s;
    this.onState({ state: s, game: this });
  }

  async boot() {
    this.renderer.resize();
    this.setState(GS.MENU);
    // 先畫一格，避免啟動遮罩關閉的瞬間看到空白畫布
    this.frameMenu(nowMs());
  }

  startGame({ calibrate = true } = {}) {
    this.hp = CONFIG.player.maxHp;
    this.ammo = CONFIG.player.magSize;
    this.reloading = false;
    this.nextFireAt = 0;
    this.invulnUntil = 0;
    this.wave = 1;
    this.zombies.reset();
    this.gesture.reset();
    this.telemetry.reset();
    this.body.reset();

    this.stats = {
      shots: 0, hits: 0, headshots: 0, kills: 0,
      hitsTaken: 0, dodges: 0, grazes: 0,
      startedAt: nowMs(), endedAt: 0, waveReached: 1,
    };

    this.renderer.fx = {
      blood: 0, blackout: 0, shake: 0, flash: 0, jumpScare: 0, scanline: true,
    };

    if (calibrate && !this.body.calibrated) {
      this.beginCalibration();
    } else {
      this.beginPlay();
    }
  }

  beginCalibration() {
    this.calibEndAt = nowMs() + 3000;
    this.body.calibrationSamples.length = 0;
    this.setState(GS.CALIBRATE);
    this.audio.calib();
  }

  beginPlay() {
    this.wave = 1;
    this.stats.startedAt = nowMs();
    this.startWave(1);
    this.setState(GS.PLAYING);
    this.banner = 'WAVE 1 — 舉起手指槍';
    this.bannerUntil = nowMs() + 2400;
  }

  startWave(n) {
    this.wave = n;
    this.stats.waveReached = Math.max(this.stats.waveReached, n);
    this.zombies.startWave(n);
    this.audio.waveStart();
    this.comboGraceUntil = 0;
  }

  pause() {
    if (this.state !== GS.PLAYING && this.state !== GS.INTERMISSION) return;
    this._pausedFrom = this.state;
    this.setState(GS.PAUSED);
    this.audio.ui();
  }

  resume() {
    if (this.state !== GS.PAUSED) return;
    this.setState(this._pausedFrom || GS.PLAYING);
  }

  togglePause() {
    if (this.state === GS.PAUSED) this.resume();
    else this.pause();
  }

  gameOver() {
    this.stats.endedAt = nowMs();
    this.telemetry.flush(nowMs());
    this.setState(GS.GAME_OVER);
    this.audio.gameOver();
  }

  /* ═══════════════ 主循環 ═══════════════ */

  start() {
    if (this._running) return;
    this._running = true;
    this.lastFrameAt = nowMs();
    const loop = (ts) => {
      if (!this._running) return;
      this.frame(ts);
      this._raf = requestAnimationFrame(loop);
    };
    this._raf = requestAnimationFrame(loop);
  }

  stop() {
    this._running = false;
    cancelAnimationFrame(this._raf);
  }

  frame(ts) {
    const rawDt = (ts - this.lastFrameAt) / 1000;
    this.lastFrameAt = ts;
    // 夾限 dt：切分頁回來或掉幀時不要讓世界瞬移
    const dt = clamp(rawDt, 0, 0.05);
    this.dt = dt;
    this.t += dt;

    this.renderer.updateFx(dt);
    this.body.update(this._lastOut.pose, ts, this.gesture.keyboardLean());

    switch (this.state) {
      case GS.CALIBRATE: this.frameCalibrate(dt, ts); break;
      case GS.PLAYING: this.framePlaying(dt, ts); break;
      case GS.INTERMISSION: this.frameIntermission(dt, ts); break;
      case GS.PAUSED: this.framePaused(ts); break;
      case GS.GAME_OVER: this.frameGameOver(ts); break;
      case GS.MENU:
      case GS.BOOT:
      default: this.frameMenu(ts); break;
    }
  }

  /* ── 偵測節流 ─────────────────────────────────── */

  _maybeDetect(ts) {
    if (ts < this._nextDetectAt) return this._lastOut;
    const t0 = nowMs();
    try {
      this._lastOut = this.tracker.detect(this.video, ts) || this._lastOut;
    } catch (e) {
      console.warn('[detect]', e);
    }
    this._detectCostMs = nowMs() - t0;

    // 自適應：偵測超過預算就降頻，反之慢慢回到目標
    const target = CONFIG.capture.detectIntervalMs;
    if (this._detectCostMs > target * 0.8) {
      this._detectInterval = Math.min(this._detectInterval + 4, 120);
    } else if (this._detectCostMs < target * 0.45) {
      this._detectInterval = Math.max(this._detectInterval - 2, target);
    }
    this._nextDetectAt = ts + this._detectInterval;
    return this._lastOut;
  }

  /* ── 各狀態的幀處理 ───────────────────────────── */

  frameMenu(ts) {
    this._maybeDetect(ts);
    const r = this.renderer;
    r.drawBackground(this.video, this._videoReady());
    r.drawEnvironment();
    if (this._lastOut.hand) r.drawSkeleton(this._lastOut.hand.points, 'hand');
    this._dummyZombieShowcase();
    r.drawOverlay();
  }

  _dummyZombieShowcase() {
    // 選單背景：三隻不同方位的喪屍緩慢逼近，展示「多方向」概念
    if (!this._showcase) {
      this._showcase = [
        { type: 'walker', x: -1.6, y: 0.0, z: 9 },
        { type: 'runner', x: 1.9, y: 0.0, z: 12 },
        { type: 'leaper', x: 0.4, y: 0.0, z: 14 },
      ];
    }
    const r = this.renderer;
    r.ctx.save();
    r.ctx.globalAlpha = 0.55;
    for (const s of this._showcase) {
      s.z -= this.dt * 0.9;
      if (s.z < 3.2) s.z = 14 + Math.random() * 3;
      const fake = {
        type: s.type, x: s.x, y: 0, z: s.z, spec: CONFIG.zombies.types[s.type],
        state: 'advance', stateT: 0, stateDur: 1, animPhase: this.t * 4 + s.x,
        hitFlash: 0, hp: 1, maxHp: 1, alive: true, deathT: 0,
        lastScreen: null,
      };
      r.drawZombie(fake);
    }
    r.ctx.restore();
  }

  frameCalibrate(dt, ts) {
    this._maybeDetect(ts);
    const r = this.renderer;
    r.drawBackground(this.video, this._videoReady());
    r.drawEnvironment();

    const pose = this._lastOut.pose;
    if (pose) this.body.pushCalibrationSample(pose);
    if (this._lastOut.hand) r.drawSkeleton(this._lastOut.hand.points, 'hand');
    if (pose) r.drawSkeleton(pose.points, 'pose');
    r.drawPlayerHitbox(this.body, true);

    const left = Math.max(0, this.calibEndAt - ts) / 1000;
    const n = this.body.calibrationSamples.length;

    r.drawOverlay();
    r.drawCenterMessage(
      ['校準中…', `請自然站直，不要亂動   ${left.toFixed(1)}s`],
      n >= 5 ? `已收集 ${n} 幀姿態樣本` : '請確認全身（至少半身）在畫面內'
    );

    if (ts >= this.calibEndAt) {
      const ok = this.body.finalizeCalibration();
      if (!ok) {
        // 樣本不足：直接用鍵鼠降級
        this.body.calibrated = false;
        this.banner = '未取得足夠姿態，已啟用鍵鼠模式（A/D 傾身、S 下蹲）';
      } else {
        this.banner = '校準完成';
      }
      this.bannerUntil = ts + 2600;
      this.body.reset();
      if (ok) this.body.finalizeCalibration();
      this.beginPlay();
    }
  }

  framePlaying(dt, ts) {
    const out = this._maybeDetect(ts);
    const r = this.renderer;
    const g = this.gesture;

    /* ── 輸入 ── */
    const gs = g.update(out.hand, dt, ts);
    this.body.update(out.pose, ts, g.keyboardLean());

    if (gs.reload && !this.reloading) this.tryReload(ts);
    if (this.reloading && ts >= this.reloadEndAt) {
      this.ammo = CONFIG.player.magSize;
      this.reloading = false;
      this.audio.reloadDone();
    }

    /* ── 黑幕／驚嚇事件 ── */
    this.updateBlackout(ts);

    /* ── 開火 ── */
    const wantFire = gs.fire && !this.reloading && ts >= this.nextFireAt &&
      this.state === GS.PLAYING && ts > this.blackoutUntil;

    if (wantFire) this.doShoot(ts);

    /* ── 情緒持續取樣 ── */
    this.telemetry.feed(out.face, ts);

    /* ── 世界推進 ── */
    this.zombies.update(dt, ts);
    this.resolveZombieAttacks(ts);

    /* ── 繪製 ── */
    r.ctx.save();
    if (r.fx.shake > 0.01 && CONFIG.feel.screenShake) {
      r.ctx.translate((Math.random() - 0.5) * 14 * r.fx.shake, (Math.random() - 0.5) * 14 * r.fx.shake);
    }
    r.drawBackground(this.video, this._videoReady());
    r.drawEnvironment();
    r.drawZombies(this.zombies.list);
    r.ctx.restore();

    if (CONFIG.feel.showDebug) {
      if (out.hand) r.drawSkeleton(out.hand.points, 'hand');
      if (out.pose) r.drawSkeleton(out.pose.points, 'pose');
      r.drawPlayerHitbox(this.body, this.body.isDodging);
    }

    const aimPx = this._aimPx();
    const wristPx = out.hand ? r.normToScreen(out.hand.wrist.x, out.hand.wrist.y) : null;
    r.drawAim(aimPx, clamp01(gs.trigger || 0), wristPx,
      Math.max(0, this.nextFireAt - ts), this.reloading);

    r.drawHUD(this.hudState(ts));
    // 受傷紅暈／黑幕屬於「鏡頭前」的效果，壓在 HUD 之上
    if (!CONFIG.feel.showDebug) r.drawOverlay();

    /* ── 波次結束判定 ── */
    if (this.zombies.waveCleared) {
      this.endWave(ts);
    }

    if (this.hp <= 0) this.gameOver();
  }

  frameIntermission(dt, ts) {
    const out = this._maybeDetect(ts);
    const r = this.renderer;
    this.telemetry.feed(out.face, ts);
    this.zombies.update(dt, ts);

    r.drawBackground(this.video, this._videoReady());
    r.drawEnvironment();
    r.drawZombies(this.zombies.list);
    r.drawOverlay();
    r.drawHUD(this.hudState(ts));

    const left = Math.max(0, this.intermissionUntil - ts) / 1000;
    r.drawCenterMessage(
      [`WAVE ${this.wave - 1} 清除`],
      `下一波 ${left.toFixed(1)}s 後開始 · 生命 ${Math.ceil(this.hp)}`
    );

    if (ts >= this.intermissionUntil) {
      this.hp = Math.min(CONFIG.player.maxHp, this.hp + 12);  // 波次間回復
      this.ammo = CONFIG.player.magSize;
      this.beginPlayKeepWave();
    }
  }

  beginPlayKeepWave() {
    this.startWave(this.wave);
    this.setState(GS.PLAYING);
    this.banner = `WAVE ${this.wave}`;
    this.bannerUntil = nowMs() + 1800;
  }

  framePaused(ts) {
    const r = this.renderer;
    // 重畫世界再壓暗：避免取用上一幀的殘影，暫停期間畫面仍成立
    r.drawBackground(this.video, this._videoReady());
    r.drawEnvironment();
    r.drawZombies(this.zombies.list);
    r.drawHUD(this.hudState(ts));
    r.drawOverlay();
    r.drawCenterMessage(['已暫停'], '按 P 或點擊「繼續」');
  }

  frameGameOver(ts) {
    const r = this.renderer;
    r.drawBackground(this.video, this._videoReady());
    r.drawEnvironment();
    r.drawZombies(this.zombies.list);
    r.drawOverlay();
    r.drawCenterMessage(
      ['生存失敗', `WAVE ${this.wave}  ·  SCORE ${this.zombies.score}`],
      '按 R 重新開始，或匯出情緒遙測 CSV'
    );
  }

  /* ═══════════════ 射擊 ═══════════════ */

  _aimPx() {
    const a = this.gesture.aim;
    return {
      x: a.x * CONFIG.view.width,
      y: a.y * CONFIG.view.height,
    };
  }

  doShoot(ts) {
    const g = CONFIG.gesture;
    this.ammo--;
    this.stats.shots++;
    this.nextFireAt = ts + CONFIG.player.fireCooldownMs;
    this.renderer.fx.shake = Math.min(1, this.renderer.fx.shake + 0.18);

    if (this.ammo <= 0) {
      this.audio.empty();
      this.tryReload(ts);
      this.zombies.breakCombo();
      return;
    }
    this.audio.shot();

    const aim = this._aimPx();
    // 用與繪製完全相同的投影求命中，確保「打中你所看到的」
    let best = null;
    const sorted = this.zombies.list.filter((z) => z.alive).sort((a, b) => a.z - b.z);
    for (const z of sorted) {
      const s = projectZombie(z);
      const part = s.hitTest(aim.x, aim.y);
      if (part) { best = { z, part, s }; break; }
    }

    if (!best) {
      this.zombies.breakCombo();
      return;
    }

    this.stats.hits++;
    const isHead = best.part === 'head';
    const dmg = isHead ? CONFIG.player.criticalDamage : CONFIG.player.bodyDamage;
    const killed = best.z.damage(dmg, isHead);

    if (isHead) {
      this.stats.headshots++;
      this.audio.headshot();
      this.renderer.fx.flash = 1;
    } else {
      this.audio.hitFlesh();
    }
    this.renderer.fx.shake = Math.min(1, this.renderer.fx.shake + (isHead ? 0.35 : 0.16));

    if (killed) this.onKill(best.z, isHead, ts);
    else this.zombies.combo = Math.max(0, this.zombies.combo);
  }

  onKill(z, isHead, ts) {
    this.stats.kills++;
    const gained = this.zombies.registerKill(z, isHead);

    // 情緒事件：爆頭 → 愉悅；一般擊殺 → 愉悅（強度較弱）
    this.telemetry.triggerEvent(isHead ? 'headshot' : 'zombieKill', {
      wave: this.wave,
      zombieType: z.type,
      hp: Math.ceil(this.hp),
      combo: this.zombies.combo,
      dodgeState: this.body.state,
      // 只有殭屍進入 telegraph（撲擊預警）後才有「反應窗」可言。
      // 遠距離擊殺時沒有這個窗口，送 null 讓 CSV 留空，
      // 避免把 0 誤讀成「反應時間 0 ms」。
      reactionMs: z.reactionWindowStart ? ts - z.reactionWindowStart : null,
    }, ts);

    this.banner = `+${gained}${isHead ? '  爆頭!' : ''}`;
    this.bannerUntil = ts + 700;
    this.audio.zombieGrowl(0.6);
  }

  tryReload(ts) {
    if (this.reloading) return;
    if (this.ammo === CONFIG.player.magSize) return;
    this.reloading = true;
    this.reloadEndAt = ts + CONFIG.player.reloadMs;
    this.audio.reload();
  }

  /* ═══════════════ 喪屍攻擊 → 玩家受擊 ═══════════════ */

  resolveZombieAttacks(ts) {
    const hb = this.body.hurtboxes;
    if (!hb) return;
    const px = this.renderer.hurtboxesToPixels(hb);
    if (!px) return;

    for (const z of this.zombies.list) {
      if (!z.alive) continue;
      if (z.state !== 'strike') continue;
      if (z.struck) continue;

      const s = projectZombie(z);
      // 爪擊區（螢幕像素）
      const claw = s.claw;
      const part = hitTestPlayer(px, claw);

      if (part) {
        z.struck = true;
        if (ts >= this.invulnUntil) this.applyDamage(z, part, ts);
      } else if (z.state === 'strike' && z.stateT * 1000 > CONFIG.zombies.strikeMs * 0.5) {
        // 判定窗過半仍未命中 → 記一次成功閃避
        if (!z.dodgeCounted) {
          z.dodgeCounted = true;
          this.stats.dodges++;
          this.zombies.score += 25;
          this.banner = 'DODGE +25';
          this.bannerUntil = ts + 600;
        }
      }
    }
  }

  applyDamage(z, part, ts) {
    const base = CONFIG.player.hitDamageFromZombie;
    const mult = part === 'head' ? 1.35 : 1;
    const crouchPenalty = (this.body.state === 'crouch' || this.body.state === 'crouchLeft' || this.body.state === 'crouchRight')
      ? CONFIG.player.crouchDamageMultiplier : 1;
    const dmg = Math.round(base * mult * crouchPenalty);

    this.hp -= dmg;
    this.stats.hitsTaken++;
    this.invulnUntil = ts + CONFIG.player.invulnMs;
    this.zombies.breakCombo();

    this.renderer.fx.blood = Math.min(1, this.renderer.fx.blood + 0.85);
    this.renderer.fx.shake = 1;
    this.audio.playerHurt();

    // 情緒事件：受擊 → 挫敗／緊張
    this.telemetry.triggerEvent('playerHit', {
      wave: this.wave,
      zombieType: z.type,
      hp: Math.ceil(this.hp),
      combo: 0,
      dodgeState: this.body.state,
      reactionMs: z.reactionWindowStart ? ts - z.reactionWindowStart : null,
    }, ts);

    if (this.hp <= 0) {
      this.telemetry.triggerEvent('knockdown', {
        wave: this.wave, zombieType: z.type, hp: 0,
        combo: 0, dodgeState: this.body.state,
      }, ts);
    } else {
      this.banner = `受擊 −${dmg} HP`;
      this.bannerUntil = ts + 1100;
    }
  }

  /* ═══════════════ 事件導演（黑幕 / Jump Scare） ═══════════════ */

  updateBlackout(ts) {
    // 每波第 2 隻之後有機率觸發；整場最多 3 次，避免疲勞
    if (!this._blackoutCount) this._blackoutCount = 0;
    if (this.blackoutUntil > ts) {
      this.renderer.fx.blackout = clamp01((this.blackoutUntil - ts) / 260);
      if (!this.blackoutScared && ts >= this.scareAt) {
        this.blackoutScared = true;
        this.renderer.fx.jumpScare = 1;
        this.audio.jumpScare();
        this.telemetry.triggerEvent('jumpScare', {
          wave: this.wave, hp: Math.ceil(this.hp),
          combo: this.zombies.combo, dodgeState: this.body.state,
        }, ts);
      }
      return;
    }

    if (this.blackoutScared) {
      this.blackoutScared = false;
      this.renderer.fx.blackout = 0;
    }

    if (this._blackoutCount >= 3) return;
    if (this.wave < 2) return;
    const alive = this.zombies.aliveCount;
    if (alive < 2) return;

    const chance = 0.0022 + this.wave * 0.0004;
    if (Math.random() < chance * this.dt * 60) {
      this._blackoutCount++;
      const dur = 900;
      this.blackoutUntil = ts + dur;
      this.scareAt = ts + 420;
      this.audio.blackout();

      // 情緒事件：突發全黑 → 驚嚇指數
      this.telemetry.triggerEvent('blackout', {
        wave: this.wave, hp: Math.ceil(this.hp),
        combo: this.zombies.combo, dodgeState: this.body.state,
      }, ts);
    }
  }

  /* ═══════════════ 波次 ═══════════════ */

  endWave(ts) {
    this.audio.waveClear();
    this.zombies.score += 150 + this.wave * 40;
    if (this.wave >= CONFIG.waves.maxWave) {
      this.banner = '全部波次清除！';
      this.bannerUntil = ts + 3000;
      this.intermissionUntil = ts + CONFIG.waves.intermissionMs;
      this.pendingWin = true;
    }
    this.wave++;
    this.intermissionUntil = ts + CONFIG.waves.intermissionMs;
    this.setState(GS.INTERMISSION);
  }

  /* ═══════════════ HUD 狀態組裝 ═══════════════ */

  hudState(ts) {
    const sum = this.telemetry.live;
    const base = this.telemetry.baseline;
    return {
      hp: this.hp,
      ammo: this.ammo,
      reloading: this.reloading,
      wave: this.wave,
      pending: this.zombies.pendingCount,
      alive: this.zombies.aliveCount,
      killed: this.stats.kills,
      score: this.zombies.score,
      combo: this.zombies.combo,
      bestCombo: this.zombies.bestCombo,
      bodyState: this.body.stateLabel,
      lean: this.body.leanSmoothed,
      crouch: this.body.crouchSmoothed,
      roll: this.body.rollSmoothed,
      indices: {
        startle: sum.startle ?? 0,
        stress: sum.stress ?? 0,
        joy: sum.joy ?? 0,
      },
      baseline: base,
      banner: ts < this.bannerUntil ? this.banner : '',
      bannerT: Math.min(1, (this.bannerUntil - ts) / 400),
    };
  }

  _videoReady() {
    const v = this.video;
    return !!(v && v.readyState >= 2 && v.videoWidth > 0);
  }

  /* ═══════════════ 匯出 ═══════════════ */

  exportReport() {
    return {
      sessionId: this.telemetry.sessionId,
      wave: this.wave,
      score: this.zombies.score,
      bestCombo: this.zombies.bestCombo,
      stats: this.stats,
      accuracy: this.stats.shots ? this.stats.hits / this.stats.shots : 0,
      headshotRate: this.stats.hits ? this.stats.headshots / this.stats.hits : 0,
      dodgeRate: (this.stats.dodges + this.stats.hitsTaken)
        ? this.stats.dodges / (this.stats.dodges + this.stats.hitsTaken) : 0,
      telemetry: this.telemetry.summary(),
      delegate: this.tracker.delegate,
      detectCostMs: Math.round(this._detectCostMs * 10) / 10,
      durationMs: (this.stats.endedAt || nowMs()) - this.stats.startedAt,
    };
  }
}

/* ── 玩家受擊判定：圓 vs 矩形/橢圓（像素座標） ───────── */

function hitTestPlayer(px, claw) {
  const { head, torso } = px;
  // 頭（圓 vs 矩形）
  if (circleRectHit(head.x, head.y, head.r * 0.9, claw)) return 'head';
  // 軀幹（橢圓 vs 矩形：以橢圓包圍盒近似，再檢查橢圓式）
  if (ellipseRectHit(torso, claw)) return 'torso';
  return null;
}

function circleRectHit(cx, cy, r, rect) {
  const nx = clamp(cx, rect.x, rect.x + rect.w);
  const ny = clamp(cy, rect.y, rect.y + rect.h);
  const dx = cx - nx, dy = cy - ny;
  return dx * dx + dy * dy <= r * r;
}

function ellipseRectHit(e, rect) {
  // 取樣橢圓上與矩形上的最近關係：以矩形中心反投影到橢圓歸一化座標
  const cx = clamp(e.x, rect.x, rect.x + rect.w);
  const cy = clamp(e.y, rect.y, rect.y + rect.h);
  const nx = (cx - e.x) / Math.max(e.rx, 1e-3);
  const ny = (cy - e.y) / Math.max(e.ry, 1e-3);
  return nx * nx + ny * ny <= 1;
}
