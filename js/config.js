/**
 * config.js — 參數中心
 * 全系統所有可調數值集中於此，方便實驗調參與報告引用。
 * 修改後重新載入頁面即生效（無需建置）。
 */

export const CONFIG = {
  version: '1.0.0',
  codename: 'ARZS-Web',

  /* ── 畫布與虛擬攝影機 ───────────────────────────── */
  view: {
    width: 1280,
    height: 720,
    focal: 420,          // 透視焦距（px·world / z）
    horizon: 300,        // 地平線 y（px）
    eyeHeight: 1.55,     // 虛擬視點離地高度（world unit ≈ 米）
    fovNear: 2.6,        // 近身攻擊距離 z
    fovFar: 16,          // 出生距離 z
  },

  /* ── 鏡頭與偵測 ─────────────────────────────────── */
  capture: {
    width: 640,
    height: 480,
    fps: 30,
    mirrored: true,
    detectIntervalMs: 33,     // 偵測節流 ≈ 30Hz
    poseEveryN: 2,            // Pose 每 2 個 tick 跑一次（≈15Hz）
    faceEveryN: 2,            // Face 每 2 個 tick 跑一次（≈15Hz，與 Pose 錯開）
    maxDetectBacklog: 2,      // 落後超過此值即丟幀，避免雪崩
  },

  /* ── 模型資源（全部本地化，無 CDN 依賴） ─────────── */
  models: {
    wasmPath: './vendor/tasks-vision/wasm',
    hand: './assets/models/hand_landmarker.task',
    pose: './assets/models/pose_landmarker_lite.task',
    face: './assets/models/face_landmarker.task',
    delegate: 'GPU',          // 'GPU' | 'CPU'；GPU 失敗自動回退 CPU
  },

  /* ── 手勢（手指槍） ─────────────────────────────── */
  gesture: {
    aimGain: 1.35,            // 指尖→準星放大倍率（讓手腕不動亦能觸及畫面邊緣）
    aimDirGain: 0.06,         // 食指指向向量附加偏移
    aimSmoothing: 22,         // EMA 阻尼係數（越大越緊）
    aimLossHoldMs: 260,       // 手部短暫遺失時準星保持時間

    indexExtendedRatio: 1.02, // dist(tip,wrist)/dist(pip,wrist) > 此值 = 伸直
    curlRatio: 0.98,

    triggerClosed: 0.55,      // dist(thumbTip, indexMcp)/palmLen 低於此 = 扣下
    triggerOpen: 0.72,        // 高於此 = 鬆開（遲滯帶）
    triggerMinHoldMs: 90,     // 手勢需穩定此時間才承認

    reloadSwipeUp: 0.11,      // 手腕在 260ms 內上移達此比例 = 換彈
    reloadSwipeWindowMs: 260,
    reloadCooldownMs: 900,
    openPalmMinFingers: 4,
  },

  /* ── 上半身姿態／閃避 ───────────────────────────── */
  body: {
    smoothAlpha: 0.35,        // EMA 平滑（報告引用值）
    leanDodgeThreshold: 0.26, // 單位：肩寬倍數
    crouchDodgeThreshold: 0.20,
    twistDodgeThreshold: 0.34,
    recalibrateHoldMs: 1500,
    poseLossGraceMs: 420,     // 姿態遺失寬限，期間維持上一狀態
    lateralPxPerUnit: 330,    // 每「肩寬倍數」對應的畫面位移
    verticalPxPerUnit: 250,
  },

  /* ── 玩家 ───────────────────────────────────────── */
  player: {
    maxHp: 100,
    magSize: 6,
    reserveAmmo: 999,
    fireCooldownMs: 160,
    reloadMs: 1100,
    invulnMs: 900,            // 受擊後無敵時間
    headshotMultiplier: 2,
    bodyDamage: 34,
    criticalDamage: 68,
    hitDamageFromZombie: 22,
    crouchDamageMultiplier: 1.4,  // 蹲下被低角度攻擊命中時懲罰
  },

  /* ── 喪屍 ───────────────────────────────────────── */
  zombies: {
    baseSpeed: 1.35,          // world unit / s
    speedGrowthPerWave: 0.12,
    telegraphMs: 620,         // 攻擊預告時間（玩家反應窗）
    strikeMs: 180,
    recoverMs: 420,
    attackHalfWidth: 0.26,    // 與 leanDodgeThreshold 對齊：移出此範圍即落空
    maxAlive: 6,
    types: {
      walker:  { hp: 68,  speed: 1.0,  zone: 'mid',  size: 1.00, score: 100 },
      runner:  { hp: 50,  speed: 1.55, zone: 'mid',  size: 0.94, score: 140 },
      leaper:  { hp: 60,  speed: 1.15, zone: 'high', size: 1.08, score: 160 },
      crawler: { hp: 110, speed: 0.72, zone: 'low',  size: 0.78, score: 180 },
    },
    spawnCurve: [0.0, 0.62, 0.0],   // 左右分佈偏好
    gravityKillBlockMs: 260,        // 擊殺後滾動條鎖定時間
  },

  /* ── 波次 ───────────────────────────────────────── */
  waves: {
    baseBudget: 5,
    budgetGrowth: 2,
    intermissionMs: 3200,
    maxWave: 20,
  },

  /* ── 情緒遙測 ───────────────────────────────────── */
  telemetry: {
    enabled: true,
    sampleHz: 30,
    ringSeconds: 3.0,          // 環形緩衝保留秒數（含事件前資料）
    preWindowMs: 250,
    postWindowMs: 1000,
    baselineAlpha: 0.04,       // 基線漂移速率
    baselineWarmupMs: 4000,
    minConfidence: 0.25,

    // 微表情權重：三事件 → 各自指標
    indices: {
      startle: { label: '驚嚇指數', cn: 'Startle',   weights: { eyeWide: 1 / 3, browInnerUp: 1 / 3, jawOpen: 1 / 3 } },
      stress:  { label: '挫敗指數', cn: 'Stress',    weights: { browDown: 1 / 3, mouthFrown: 1 / 3, noseSneer: 1 / 3 } },
      joy:     { label: '愉悅指數', cn: 'Joy',       weights: { mouthSmile: 0.5, cheekSquint: 0.5 } },
    },

    // 事件 → 對應量測指標
    eventMap: {
      blackout:   'startle',
      jumpScare:  'startle',
      playerHit:  'stress',
      knockdown:  'stress',
      headshot:   'joy',
      zombieKill: 'joy',
    },
  },

  /* ── 音效 ───────────────────────────────────────── */
  audio: {
    master: 0.55,
    enabled: true,
  },

  /* ── 體驗開關 ───────────────────────────────────── */
  feel: {
    screenShake: true,
    arBackground: true,       // 以鏡頭畫面作為混合實境底圖
    arBackgroundAlpha: 0.42,
    showDebug: false,
    showTelemetryGraph: true,
  },
};

/* 允許在 console 直接調參：window.ARZS */
if (typeof window !== 'undefined') {
  window.ARZS = { CONFIG };
}
