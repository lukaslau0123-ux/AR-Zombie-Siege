/**
 * zombies.js — 喪屍生成、多方向連續軌跡逼近、狀態機與碰撞
 *
 * 設計主張（對應提案「摒棄傳統左中右三線軌道」）：
 *   喪屍不是沿固定軌道平移，而是活在一個 3D 世界座標 (x, y, z) 中，
 *   由起點沿**連續曲線**逼近玩家；每一幀都經過透視投影得到螢幕位置與縮放。
 *   因此「逼近感」與「壓迫感」來自真實的景深變化（scale = f / z），
 *   而不是預先畫好的幾張大小圖。
 *
 * 攻擊判定發生在**螢幕空間**：
 *   玩家的受擊框由 Pose Landmarker 的即時關節投影而來，
 *   喪屍的爪擊區則是其手臂在該景深下的透視包圍盒。
 *   兩者在同一座標系中求交 → 閃避就是真的「身體離開那個位置」。
 */
import { CONFIG } from './config.js';
import {
  clamp, clamp01, makeRng, nowMs, pick, rand, TAU,
} from './util.js';

let _idSeq = 0;

export const ZONE = {
  HIGH: 'high',
  MID: 'mid',
  LOW: 'low',
};

export class Zombie {
  constructor(type, wave) {
    const spec = CONFIG.zombies.types[type];
    this.id = ++_idSeq;
    this.type = type;
    this.zone = spec.zone;
    this.spec = spec;

    this.maxHp = spec.hp * (1 + (wave - 1) * 0.06);
    this.hp = this.maxHp;
    this.speed = CONFIG.zombies.baseSpeed * spec.speed *
      (1 + (wave - 1) * CONFIG.zombies.speedGrowthPerWave);

    // 世界座標
    this.x = 0; this.y = 0; this.z = CONFIG.view.fovFar;
    this.startX = 0; this.startY = 0;
    this.targetX = 0; this.targetY = 0;
    this.ctrlX = 0; this.ctrlY = 0;   // 曲線控制點 → 讓路徑呈弧線而非直線

    this.state = 'advance';           // advance|telegraph|strike|recover|dying|dead|despawn
    this.stateT = 0;
    this.stateDur = 0;
    this.stateEnteredAt = 0;

    this.hitFlash = 0;
    this.deathT = 0;
    this.groanAt = rand(0, 2);
    this.animPhase = rand(0, TAU);
    this.attackLane = 0;              // 攻擊時的橫向偏移（世界 x）
    this.dodged = false;
    this.reactionWindowStart = 0;
    this.lastScreen = null;
    this.struck = false;
  }

  /** 由 spawn 參數設定路徑 */
  initPath(rng, difficulty) {
    const V = CONFIG.view;
    this.z = V.fovFar + rand(0, 4);
    this.startX = rand(-1, 1) * (V.fovFar * 0.42);
    this.startY = this.zone === ZONE.HIGH ? rand(1.5, 2.0)
      : this.zone === ZONE.LOW ? rand(0.15, 0.5)
        : rand(0.85, 1.35);

    // 目標：在玩家前方近距離處，橫向可偏到 ±0.55（讓玩家必須移動）
    this.targetX = rand(-1, 1) * 0.55;
    this.targetY = this.zone === ZONE.HIGH ? rand(1.7, 1.95)
      : this.zone === ZONE.LOW ? rand(0.25, 0.55)
        : rand(1.0, 1.35);

    // 控制點製造弧線（多方向切入）
    this.ctrlX = (this.startX + this.targetX) * 0.5 + rand(-1, 1) * 1.6 * difficulty;
    this.ctrlY = (this.startY + this.targetY) * 0.5 + rand(-0.4, 0.6);

    this.x = this.startX;
    this.y = this.startY;
    this.attackLane = this.targetX;
    return this;
  }

  /** 沿二次貝茲曲線推進；t 由 z 深度反推，保證等速逼近 */
  advance(dt) {
    const V = CONFIG.view;
    const dz = this.speed * dt;
    this.z -= dz;

    const t = clamp01((V.fovFar - this.z) / (V.fovFar - V.fovNear));
    const it = 1 - t;
    this.x = it * it * this.startX + 2 * it * t * this.ctrlX + t * t * this.targetX;
    this.y = it * it * this.startY + 2 * it * t * this.ctrlY + t * t * this.targetY;

    return this.z;
  }

  setState(s, dur = 0, ts = 0) {
    this.state = s;
    this.stateT = 0;
    this.stateDur = dur;
    this.stateEnteredAt = ts;
  }

  update(dt, ts) {
    this.stateT += dt;
    this.hitFlash = Math.max(0, this.hitFlash - dt * 3.2);
    this.animPhase += dt * (this.state === 'strike' ? 9 : 5);

    switch (this.state) {
      case 'advance': {
        const z = this.advance(dt);
        if (z <= CONFIG.view.fovNear) {
          this.z = CONFIG.view.fovNear;
          this.setState('telegraph', CONFIG.zombies.telegraphMs / 1000, ts);
          this.reactionWindowStart = ts;
        }
        break;
      }
      case 'telegraph':
        // 微幅前壓，製造「撲上來」的預備動作
        this.z = Math.max(CONFIG.view.fovNear - 0.25, this.z - dt * 0.35);
        if (this.stateT * 1000 >= this.stateDur * 1000) {
          this.setState('strike', CONFIG.zombies.strikeMs / 1000, ts);
          this.struck = false;
        }
        break;
      case 'strike':
        this.z = Math.max(1.9, this.z - dt * 1.4);
        if (this.stateT * 1000 >= this.stateDur * 1000) {
          this.setState('recover', CONFIG.zombies.recoverMs / 1000, ts);
        }
        break;
      case 'recover':
        if (this.stateT >= this.stateDur) {
          // 若玩家已退開，喪屍退回一點再重新逼進（避免卡死貼臉）
          if (this.z < CONFIG.view.fovNear + 0.4) this.z += dt * 0.1;
          this.setState('advance', 0, ts);
        }
        break;
      case 'dying':
        this.deathT += dt;
        this.z += dt * 0.55;         // 後倒
        this.y = Math.max(0, this.y - dt * 0.9);
        if (this.deathT > 0.95) this.state = 'dead';
        break;
      default:
        break;
    }
  }

  damage(amount, isCrit) {
    if (this.state === 'dying' || this.state === 'dead') return false;
    this.hp -= amount;
    this.hitFlash = 1;
    if (this.hp <= 0) {
      this.state = 'dying';
      this.deathT = 0;
      this.stateEnteredAt = nowMs();
      return true;
    }
    return false;
  }

  get alive() {
    return this.state !== 'dying' && this.state !== 'dead' && this.state !== 'despawn';
  }

  get attacking() {
    return this.state === 'strike';
  }
}

export class ZombieManager {
  constructor() {
    this.list = [];
    this.wave = 0;
    this.budgetLeft = 0;
    this.spawnedThisWave = 0;
    this.killed = 0;
    this.spawnTimer = 0;
    this.score = 0;
    this.combo = 0;
    this.bestCombo = 0;
    this.rng = makeRng(20261204);
  }

  startWave(wave) {
    this.wave = wave;
    this.budgetLeft = CONFIG.waves.baseBudget + (wave - 1) * CONFIG.waves.budgetGrowth;
    this.spawnedThisWave = 0;
    this.spawnTimer = 600;
    return this.budgetLeft;
  }

  get aliveCount() {
    return this.list.filter((z) => z.alive).length;
  }

  get pendingCount() {
    return Math.max(0, this.budgetLeft);
  }

  /** 難度係數：0..1，隨波次與同時存活數上升 */
  difficulty() {
    const w = clamp01((this.wave - 1) / 12);
    const crowd = clamp01(this.aliveCount / CONFIG.zombies.maxAlive);
    return 0.25 + w * 0.6 + crowd * 0.15;
  }

  update(dt, ts) {
    // 生成
    if (this.budgetLeft > 0 && this.aliveCount < CONFIG.zombies.maxAlive) {
      this.spawnTimer -= dt * 1000;
      if (this.spawnTimer <= 0) {
        this._spawnOne();
        const base = 1500 - this.wave * 70;
        this.spawnTimer = clamp(base * rand(0.7, 1.25), 420, 1800);
      }
    }

    // 更新
    for (const z of this.list) z.update(dt, ts);
    this.list = this.list.filter((z) => z.state !== 'dead' && z.z < CONFIG.view.fovFar + 8);
    return this.list;
  }

  _spawnOne() {
    const types = this._rollType();
    const z = new Zombie(types, this.wave);
    z.initPath(this.rng, this.difficulty());
    this.list.push(z);
    this.budgetLeft--;
    this.spawnedThisWave++;
    return z;
  }

  _rollType() {
    const w = this.wave;
    const pool = ['walker'];
    if (w >= 2) pool.push('runner');
    if (w >= 3) pool.push('leaper');
    if (w >= 4) pool.push('crawler');
    if (w >= 6) pool.push('runner', 'leaper');
    if (w >= 8) pool.push('crawler', 'leaper');
    return pick(pool);
  }

  /** 玩家開火：回傳被擊中的喪屍與部位 */
  shoot(worldPoint) {
    const cands = this.list
      .filter((z) => z.alive)
      .filter((z) => z.lastScreen)
      .sort((a, b) => a.z - b.z);   // 近者優先

    for (const z of cands) {
      const hit = z.lastScreen.hitTest(worldPoint.x, worldPoint.y);
      if (hit) return { zombie: z, part: hit };
    }
    return null;
  }

  registerKill(z, isCrit) {
    this.killed++;
    this.combo++;
    if (this.combo > this.bestCombo) this.bestCombo = this.combo;
    const base = z.spec.score;
    const mult = 1 + clamp(this.combo - 1, 0, 9) * 0.12;
    const gained = Math.round(base * mult * (isCrit ? 1.5 : 1));
    this.score += gained;
    return gained;
  }

  breakCombo() {
    this.combo = 0;
  }

  get waveCleared() {
    return this.budgetLeft <= 0 && this.aliveCount === 0;
  }

  reset() {
    this.list.length = 0;
    this.wave = 0;
    this.budgetLeft = 0;
    this.killed = 0;
    this.score = 0;
    this.combo = 0;
    this.bestCombo = 0;
    this.spawnTimer = 0;
    _idSeq = 0;
  }
}
