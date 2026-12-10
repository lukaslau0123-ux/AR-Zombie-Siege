/**
 * tracker.js — MediaPipe 三模型封裝
 *
 * 職責：
 *   1. 從本地 vendor 目錄載入 WASM 與三個 .task 模型（零 CDN 依賴）
 *   2. GPU delegate 失敗時自動回退 CPU
 *   3. 依 config 節流：Hand 每 tick、Pose 與 Face 交錯降頻
 *   4. 輸出統一的正規化特徵（影像座標已轉為 0..1 且完成鏡像處理）
 *
 * 所有座標一律以「玩家視角」輸出（已水平鏡像），下游模組無需再處理鏡像。
 */
import { CONFIG } from './config.js';
import { clamp01, dist, ema, nowMs } from './util.js';

const BLEND_PAIRS = [
  'eyeWide', 'browInnerUp', 'jawOpen',
  'browDown', 'mouthFrown', 'noseSneer',
  'mouthSmile', 'cheekSquint',
  'browOuterUp', 'mouthOpen', 'eyeBlink',
];

export class Tracker {
  constructor() {
    this.ready = false;
    this.error = null;
    this.delegate = 'none';

    this.hand = null;
    this.pose = null;
    this.face = null;
    this.fileset = null;

    this._tick = 0;
    this._lastTs = 0;
    this._busy = false;

    // 最近一次結果
    this.out = {
      hand: null,        // { landmarks[21], aim:{x,y}, palmLen, fingers, at }
      pose: null,        // { landmarks[33], shoulder:{l,r,mid,w}, head:{x,y,w}, at }
      face: null,        // { blendshapes:{name:0..1}, landmarks[478], at }
      stats: { handMs: 0, poseMs: 0, faceMs: 0 },
    };

    // 手部/姿態連續性：短暫遺失時沿用上一筆
    this._lastHandAt = 0;
    this._lastPoseAt = 0;
    this._hasPose = false;
  }

  async load(onProgress = () => {}) {
    const { FilesetResolver, HandLandmarker, PoseLandmarker, FaceLandmarker } =
      await import('../vendor/tasks-vision/vision_bundle.mjs');

    onProgress('載入 WASM 執行環境…', 0.1);
    this.fileset = await FilesetResolver.forVisionTasks(CONFIG.models.wasmPath);

    const build = async (delegate) => {
      onProgress(`建立 Hand Landmarker（${delegate}）…`, 0.3);
      const hand = await HandLandmarker.createFromOptions(this.fileset, {
        baseOptions: { modelAssetPath: CONFIG.models.hand, delegate },
        runningMode: 'VIDEO',
        numHands: 1,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });

      onProgress(`建立 Pose Landmarker（${delegate}）…`, 0.55);
      const pose = await PoseLandmarker.createFromOptions(this.fileset, {
        baseOptions: { modelAssetPath: CONFIG.models.pose, delegate },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });

      onProgress(`建立 Face Landmarker（${delegate}）…`, 0.8);
      const face = await FaceLandmarker.createFromOptions(this.fileset, {
        baseOptions: { modelAssetPath: CONFIG.models.face, delegate },
        runningMode: 'VIDEO',
        numFaces: 1,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: false,
      });

      return { hand, pose, face };
    };

    let built;
    try {
      built = await build(CONFIG.models.delegate);
      this.delegate = CONFIG.models.delegate;
    } catch (e) {
      console.warn('[Tracker] GPU delegate 失敗，回退 CPU：', e?.message || e);
      onProgress('GPU 不可用，改用 CPU 推論…', 0.35);
      built = await build('CPU');
      this.delegate = 'CPU';
    }

    Object.assign(this, built);
    this.ready = true;
    onProgress('模型就緒', 1);
    return this;
  }

  /**
   * 單次偵測。呼叫方（game loop）保證 video 已 readyState >= 2。
   * @returns 最新輸出物件（與 this.out 同參考）
   */
  detect(video, tsMs) {
    if (!this.ready) return this.out;
    // MediaPipe VIDEO 模式要求嚴格遞增時間戳
    let ts = Math.max(tsMs, this._lastTs + 1);
    this._lastTs = ts;

    const cfg = CONFIG.capture;
    this._tick++;

    /* Hand：每個 tick（≈30Hz） */
    let t0 = nowMs();
    const handRes = this.hand.detectForVideo(video, ts);
    this.out.stats.handMs = nowMs() - t0;
    this.out.hand = this._extractHand(handRes, ts);

    /* Pose：每 poseEveryN 個 tick */
    if (this._tick % cfg.poseEveryN === 0) {
      t0 = nowMs();
      const poseRes = this.pose.detectForVideo(video, ts);
      this.out.stats.poseMs = nowMs() - t0;
      const p = this._extractPose(poseRes, ts);
      if (p) { this.out.pose = p; this._hasPose = true; }
      else if (this.out.pose && ts - this.out.pose.at > CONFIG.body.poseLossGraceMs) {
        this.out.pose = null;
      }
    }

    /* Face：錯開 Pose 的 tick，避免同一幀三模型齊發 */
    if ((this._tick + 1) % cfg.faceEveryN === 0) {
      t0 = nowMs();
      const faceRes = this.face.detectForVideo(video, ts);
      this.out.stats.faceMs = nowMs() - t0;
      const f = this._extractFace(faceRes, ts);
      if (f) this.out.face = f;
      else if (this.out.face && ts - this.out.face.at > 600) this.out.face = null;
    }

    return this.out;
  }

  /* ── 特徵抽取 ──────────────────────────────────── */

  _extractHand(res, ts) {
    const lm = res?.landmarks?.[0];
    if (!lm || lm.length < 21) return null;

    // 鏡像：MediaPipe 給的是影像座標，前端以 CSS 鏡像顯示 → x 需翻轉
    const pts = lm.map((p) => ({ x: 1 - p.x, y: p.y, z: p.z }));

    const wrist = pts[0];
    const mcpMid = pts[9];
    const palmLen = Math.max(dist(wrist.x, wrist.y, mcpMid.x, mcpMid.y), 1e-4);

    // 食指伸直比例：tip(8) vs pip(6) 相對手腕的距離比
    const indexRatio = dist(pts[8].x, pts[8].y, wrist.x, wrist.y) /
                       Math.max(dist(pts[6].x, pts[6].y, wrist.x, wrist.y), 1e-4);

    // 拇指閉合：拇指尖(4) 到食指根(5) 的距離 / 掌長
    const triggerRatio = dist(pts[4].x, pts[4].y, pts[5].x, pts[5].y) / palmLen;

    // 伸直手指數（供「張掌」判定）
    const fingerTips = [8, 12, 16, 20];
    const fingerPips = [6, 10, 14, 18];
    let extended = 0;
    for (let i = 0; i < 4; i++) {
      const t = pts[fingerTips[i]], p = pts[fingerPips[i]];
      if (dist(t.x, t.y, wrist.x, wrist.y) > dist(p.x, p.y, wrist.x, wrist.y) * CONFIG.gesture.indexExtendedRatio) {
        extended++;
      }
    }

    // 瞄準向量：食指 MCP(5) → TIP(8)
    const ax = pts[8].x - pts[5].x;
    const ay = pts[8].y - pts[5].y;

    // 準星位置：以食指遠端為錨，向指尖方向外推一段，使手腕靜止也能觸邊
    const g = CONFIG.gesture;
    const aimX = clamp01(0.5 + (pts[8].x - 0.5) * g.aimGain + ax * g.aimDirGain * 3);
    const aimY = clamp01(0.5 + (pts[8].y - 0.5) * g.aimGain + ay * g.aimDirGain * 3);

    this._lastHandAt = ts;

    return {
      points: pts,
      wrist,
      palmLen,
      indexRatio,
      triggerRatio,
      extended,
      aim: { x: aimX, y: aimY },
      aimVec: { x: ax, y: ay },
      at: ts,
      handWorld: res?.worldLandmarks?.[0] || null,
    };
  }

  _extractPose(res, ts) {
    const lm = res?.landmarks?.[0];
    if (!lm || lm.length < 25) return null;
    const pts = lm.map((p) => ({ x: 1 - p.x, y: p.y, z: p.z || 0 }));

    const L = pts[11], R = pts[12];        // 左右肩
    const mid = { x: (L.x + R.x) / 2, y: (L.y + R.y) / 2 };
    const shoulderW = Math.max(Math.abs(R.x - L.x), 1e-4, dist(L.x, L.y, R.x, R.y));

    return {
      points: pts,
      shoulder: { l: L, r: R, mid, w: shoulderW },
      head: { x: (pts[0].x + pts[7].x) / 2, y: (pts[0].y + pts[7].y) / 2, w: shoulderW * 0.55 },
      nose: pts[0],
      hipMid: { x: (pts[23].x + pts[24].x) / 2, y: (pts[23].y + pts[24].y) / 2 },
      at: ts,
    };
  }

  _extractFace(res, ts) {
    const bs = res?.faceBlendshapes?.[0]?.categories;
    if (!bs || !bs.length) return null;

    const map = {};
    for (const c of bs) map[c.categoryName] = c.score;

    // 左右配對平均；MediaPipe 的 blendshape 名稱多為 XxxLeft / XxxRight
    const out = {};
    for (const base of BLEND_PAIRS) {
      const l = map[base + 'Left'];
      const r = map[base + 'Right'];
      if (l !== undefined && r !== undefined) out[base] = (l + r) * 0.5;
      else if (l !== undefined) out[base] = l;
      else if (r !== undefined) out[base] = r;
      else if (map[base] !== undefined) out[base] = map[base];
      else out[base] = 0;
    }

    const raw = res?.faceLandmarks?.[0] || null;
    const landmarks = raw ? raw.map((p) => ({ x: 1 - p.x, y: p.y, z: p.z || 0 })) : null;

    return { blendshapes: out, landmarks, at: ts };
  }

  close() {
    try { this.hand?.close(); } catch {}
    try { this.pose?.close(); } catch {}
    try { this.face?.close(); } catch {}
    this.ready = false;
  }
}

/* ── 鏡頭啟動輔助（含降級） ─────────────────────── */

export async function startCamera(videoEl) {
  const { width, height, fps } = CONFIG.capture;
  const constraints = {
    audio: false,
    video: {
      width: { ideal: width },
      height: { ideal: height },
      frameRate: { ideal: fps, max: fps },
      facingMode: 'user',
    },
  };

  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('此瀏覽器不支援 getUserMedia（請使用 Chrome / Edge，並以 http://localhost 開啟）');
  }

  const stream = await navigator.mediaDevices.getUserMedia(constraints);
  videoEl.srcObject = stream;

  await new Promise((resolve, reject) => {
    const ok = () => { videoEl.removeEventListener('loadeddata', ok); resolve(); };
    videoEl.addEventListener('loadeddata', ok);
    setTimeout(() => reject(new Error('鏡頭啟動逾時')), 8000);
    videoEl.play().catch(() => {});
  });

  return stream;
}

/* ── 模擬追蹤器：無鏡頭時以合成資料驅動，供自動測試／展示 ── */

export class MockTracker {
  constructor() {
    this.ready = true;
    this.delegate = 'mock';
    this.error = null;
    this._t = 0;
    this.out = {
      hand: null,
      pose: null,
      face: null,
      stats: { handMs: 0, poseMs: 0, faceMs: 0 },
    };
    this._aim = { x: 0.5, y: 0.5 };
    this._target = { x: 0.5, y: 0.5 };
    this._trigger = false;
    this._facePhase = 0;
    this.onAimRequest = null;   // 由 game 提供：要求移到某座標
  }

  async load(onProgress = () => {}) {
    onProgress('模擬模式（無鏡頭）', 1);
    return this;
  }

  setTarget(x, y) { this._target.x = x; this._target.y = y; }
  setTrigger(v) { this._trigger = v; }

  detect(_video, tsMs) {
    const dt = Math.min((tsMs - this._t) / 1000, 0.05);
    this._t = tsMs;

    // 平滑追向目標（模擬真人手部遲滯）
    this._aim.x = ema(this._aim.x, this._target.x, 9, dt);
    this._aim.y = ema(this._aim.y, this._target.y, 9, dt);

    this.out.hand = {
      points: [],
      wrist: { x: this._aim.x, y: this._aim.y + 0.2, z: 0 },
      palmLen: 0.12,
      indexRatio: 1.3,
      triggerRatio: this._trigger ? 0.4 : 0.9,
      extended: 5,
      aim: { ...this._aim },
      aimVec: { x: 0, y: -0.1 },
      at: tsMs,
      synthetic: true,
    };

    this.out.pose = this.out.pose || {
      points: [],
      shoulder: {
        l: { x: 0.35, y: 0.62 }, r: { x: 0.65, y: 0.62 },
        mid: { x: 0.5, y: 0.62 }, w: 0.3,
      },
      head: { x: 0.5, y: 0.3, w: 0.16 },
      nose: { x: 0.5, y: 0.32 },
      hipMid: { x: 0.5, y: 0.85 },
      at: tsMs,
      synthetic: true,
    };

    // 合成情緒曲線：以低頻正弦 + 雜訊模擬微表情基線漂移
    this._facePhase += dt;
    const p = this._facePhase;
    const wob = (k, s) => clamp01(0.5 + 0.5 * Math.sin(p * k + s)) * 0.12;
    this.out.face = {
      blendshapes: {
        eyeWide: wob(1.7, 0), browInnerUp: wob(1.3, 1.1), jawOpen: wob(2.3, 2.2),
        browDown: wob(1.1, 3.3), mouthFrown: wob(1.9, 4.4), noseSneer: wob(1.5, 5.5),
        mouthSmile: wob(0.9, 6.6), cheekSquint: wob(1.2, 7.7),
        browOuterUp: wob(1.4, 8.8), mouthOpen: wob(2.0, 9.9), eyeBlink: 0.02,
      },
      landmarks: null,
      at: tsMs,
      synthetic: true,
    };

    this.out.stats = { handMs: 1, poseMs: 1, faceMs: 1 };
    return this.out;
  }

  close() { this.ready = false; }
}
