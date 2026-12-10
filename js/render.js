/**
 * render.js — 全部視覺輸出：AR 背景、透視場景、程序化喪屍、HUD、除錯疊圖
 *
 * 設計主張：不預先繪製任何喪屍貼圖。喪屍由「骨架 + 漸層剪影」在每一幀
 * 依透視縮放即時繪製，因此：
 *   1) 任何距離都不會有像素化或尺寸失真；
 *   2) 可即時表達受傷白閃、死亡後倒、爪擊前伸等狀態；
 *   3) 整個視覺資產 = 0 位元組（對提案「輕量化」主張的直接兌現）。
 */
import { CONFIG } from './config.js';
import { clamp, clamp01, lerp, TAU } from './util.js';
import { project, projectZombie, proximity } from './proj.js';
import { ZONE } from './zombies.js';

const SKIN = {
  walker: { body: '#3f4a3c', dark: '#1b211a', accent: '#8d3b2e', eye: '#ff5a3c' },
  runner: { body: '#4a4436', dark: '#201d16', accent: '#a3492f', eye: '#ffb03c' },
  leaper: { body: '#38424a', dark: '#171e23', accent: '#3f7f8d', eye: '#5ce1ff' },
  crawler: { body: '#43393a', dark: '#1d1718', accent: '#7d3b46', eye: '#ff4d6b' },
};

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false });
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this.fx = {
      blood: 0,
      blackout: 0,
      shake: 0,
      flash: 0,
      jumpScare: 0,
      scanline: true,
    };
    this.t = 0;
    /**
     * 影像正規化座標 → 畫面正規化座標的仿射映射。
     * 以 cover 方式填滿畫布，因此 4:3 的鏡頭會被上下裁切；若不補償，
     * Pose 骨架與受擊框就會與玩家看到的影像錯位。
     */
    this.crop = { vw: 0, vh: 0, sx: 0, sy: 0, sw: 0, sh: 0, scaleX: 1, scaleY: 1, offX: 0, offY: 0 };
    this.hasVideo = false;
    this.resize();
  }

  /** 重算 cover 裁切並記錄映射係數 */
  _updateCrop(vw, vh) {
    const W = CONFIG.view.width;
    const H = CONFIG.view.height;
    const targetRatio = W / H;
    const srcRatio = vw / vh;
    let sx = 0, sy = 0, sw = vw, sh = vh;
    if (srcRatio > targetRatio) { sw = vh * targetRatio; sx = (vw - sw) / 2; }
    else { sh = vw / targetRatio; sy = (vh - sh) / 2; }
    this.crop = {
      vw, vh, sx, sy, sw, sh,
      scaleX: sw / vw, scaleY: sh / vh,
      offX: sx / vw, offY: sy / vh,
    };
    return this.crop;
  }

  /** 影像正規化座標 (0..1) → 畫面像素 */
  normToScreen(nx, ny) {
    const c = this.crop;
    return {
      x: (c.offX + nx * c.scaleX) * CONFIG.view.width,
      y: (c.offY + ny * c.scaleY) * CONFIG.view.height,
    };
  }

  /** 正規化受擊框 → 像素受擊框（碰撞與繪製共用，確保判定等於所見） */
  hurtboxesToPixels(hb) {
    if (!hb) return null;
    const W = CONFIG.view.width;
    const H = CONFIG.view.height;
    const h = this.normToScreen(hb.head.x, hb.head.y);
    const t = this.normToScreen(hb.torso.x, hb.torso.y);
    const c = this.crop;
    const sxAvg = (c.scaleX + c.scaleY) * 0.5;
    return {
      head: { x: h.x, y: h.y, r: Math.min(hb.head.r * W * c.scaleX, hb.head.r * H * c.scaleY) },
      torso: { x: t.x, y: t.y, rx: hb.torso.rx * W * c.scaleX, ry: hb.torso.ry * H * c.scaleY },
      source: hb.source,
    };
  }

  resize() {
    const c = CONFIG.view;
    const cssW = c.width;
    const cssH = c.height;
    this.canvas.width = Math.round(cssW * this.dpr);
    this.canvas.height = Math.round(cssH * this.dpr);
    this.canvas.style.width = '100%';
    this.canvas.style.height = 'auto';
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.ctx.textBaseline = 'middle';
  }

  /* ───────────────────────── AR 背景 ───────────────────────── */

  drawBackground(video, ready) {
    const ctx = this.ctx;
    const W = CONFIG.view.width;
    const H = CONFIG.view.height;
    ctx.save();
    ctx.fillStyle = '#05070a';
    ctx.fillRect(0, 0, W, H);

    if (video && ready && video.videoWidth) {
      this.hasVideo = true;
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const c = this._updateCrop(vw, vh);
      // 鏡像繪製 + cover 裁切
      ctx.save();
      ctx.translate(W, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(video, c.sx, c.sy, c.sw, c.sh, 0, 0, W, H);
      ctx.restore();

      // 暗化 + 冷色調，讓喪屍與 HUD 突出
      const g = ctx.createLinearGradient(0, 0, 0, H);
      g.addColorStop(0, 'rgba(4,10,14,0.52)');
      g.addColorStop(0.45, 'rgba(4,10,14,0.28)');
      g.addColorStop(1, 'rgba(2,6,8,0.62)');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = 'rgba(30,60,80,0.10)';
      ctx.fillRect(0, 0, W, H);
    } else {
      this.hasVideo = false;
      this.crop = { vw: 0, vh: 0, sx: 0, sy: 0, sw: 0, sh: 0, scaleX: 1, scaleY: 1, offX: 0, offY: 0 };
      this.drawSyntheticScene();
    }
    ctx.restore();
  }

  /** 無鏡頭時的合成場景（sim 模式 / 授權被拒） */
  drawSyntheticScene() {
    const ctx = this.ctx;
    const W = CONFIG.view.width;
    const H = CONFIG.view.height;
    const t = this.t;

    const sky = ctx.createLinearGradient(0, 0, 0, H * 0.62);
    sky.addColorStop(0, '#0a1018');
    sky.addColorStop(0.55, '#12202a');
    sky.addColorStop(1, '#1c2f38');
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, W, H);

    // 遠處城市剪影（以正弦雜訊生成，固定 seed 感）
    ctx.fillStyle = '#0d161d';
    const baseY = CONFIG.view.horizon;
    for (let i = 0; i < 34; i++) {
      const bw = 26 + ((i * 37) % 46);
      const bx = i * 40 - 24;
      const bh = 40 + ((i * 61) % 110) + Math.sin(i * 1.7) * 18;
      ctx.fillRect(bx, baseY - bh, bw, bh);
    }
    // 零星窗光
    ctx.fillStyle = 'rgba(120,190,210,0.22)';
    for (let i = 0; i < 60; i++) {
      const wx = (i * 97) % W;
      const wy = baseY - 18 - ((i * 53) % 120);
      ctx.fillRect(wx, wy, 3, 4);
    }

    // 地面
    const gg = ctx.createLinearGradient(0, baseY, 0, H);
    gg.addColorStop(0, '#0f1a1e');
    gg.addColorStop(1, '#050a0c');
    ctx.fillStyle = gg;
    ctx.fillRect(0, baseY, W, H - baseY);

    // 濕地反光
    const rg = ctx.createRadialGradient(W * 0.5, baseY + 30, 10, W * 0.5, baseY + 30, W * 0.45);
    rg.addColorStop(0, 'rgba(90,150,170,0.14)');
    rg.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = rg;
    ctx.fillRect(0, baseY, W, H - baseY);

    // 霧
    const fog = ctx.createLinearGradient(0, baseY - 60, 0, baseY + 90);
    fog.addColorStop(0, 'rgba(40,70,84,0)');
    fog.addColorStop(0.5, 'rgba(40,70,84,0.30)');
    fog.addColorStop(1, 'rgba(20,40,50,0)');
    ctx.fillStyle = fog;
    ctx.fillRect(0, baseY - 60, W, 150);

    if (CONFIG.feel.arBackground) this.drawPerspectiveGrid();
  }

  /** 透視地面網格：把「多方向逼近」的空間感具體化 */
  drawPerspectiveGrid() {
    const ctx = this.ctx;
    const V = CONFIG.view;
    const W = V.width;
    const H = V.height;
    ctx.save();
    ctx.lineWidth = 1;

    // 縱向線（世界 x = -6..6）
    for (let gx = -6; gx <= 6; gx += 1) {
      const a = project(gx, 0, V.fovNear);
      const b = project(gx, 0, V.fovFar + 10);
      const g = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
      g.addColorStop(0, 'rgba(110,200,220,0.22)');
      g.addColorStop(1, 'rgba(110,200,220,0)');
      ctx.strokeStyle = g;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }

    // 橫向線（世界 z 每 1 米）
    for (let gz = 3; gz <= V.fovFar + 8; gz += 1) {
      const fade = 1 - clamp01((gz - 3) / (V.fovFar - 3 + 6));
      const p1 = project(-8, 0, gz);
      const p2 = project(8, 0, gz);
      ctx.strokeStyle = `rgba(110,200,220,${0.16 * fade})`;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
    }

    // 近身警戒圈
    const ring = project(0, 0, V.fovNear + 0.5);
    ctx.strokeStyle = 'rgba(255,80,60,0.14)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.ellipse(ring.x, ring.y, V.focal * 1.6 / ring.z, (V.focal * 0.34) / ring.z, 0, 0, TAU);
    ctx.stroke();
    ctx.restore();
  }

  /* ───────────────────────── 喪屍 ───────────────────────── */

  drawZombie(z) {
    const ctx = this.ctx;
    const s = projectZombie(z);
    z.lastScreen = s;
    if (s.alpha <= 0.02) return;

    const pal = SKIN[z.type] || SKIN.walker;
    const t = this.t;
    const walk = Math.sin(z.animPhase) * (z.state === 'advance' ? 1 : 0.35);
    const sway = Math.cos(z.animPhase * 0.9);

    ctx.save();
    ctx.globalAlpha = s.alpha;

    // 地面陰影
    const shW = s.bodyW * 0.95;
    const shadow = ctx.createRadialGradient(s.x, s.groundY, 0, s.x, s.groundY, shW);
    shadow.addColorStop(0, 'rgba(0,0,0,0.55)');
    shadow.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = shadow;
    ctx.beginPath();
    ctx.ellipse(s.x, s.groundY, shW, shW * 0.30, 0, 0, TAU);
    ctx.fill();

    const bodyW = s.bodyW;
    const bodyH = s.bodyH;
    const topY = s.headY;
    const lean = (z.x >= 0 ? -1 : 1) * bodyW * 0.06 + sway * bodyW * 0.05;

    // 主體漸層剪影
    const grd = ctx.createLinearGradient(s.x - bodyW * 0.5, topY, s.x + bodyW * 0.5, s.groundY);
    grd.addColorStop(0, pal.body);
    grd.addColorStop(0.55, pal.body);
    grd.addColorStop(1, pal.dark);
    ctx.fillStyle = grd;

    // 腿
    const legW = bodyW * 0.26;
    const hipY = s.groundY - bodyH * 0.42;
    for (const side of [-1, 1]) {
      const off = side * bodyW * 0.20 + walk * bodyW * 0.16 * side;
      ctx.beginPath();
      ctx.moveTo(s.x + off - legW / 2, hipY);
      ctx.lineTo(s.x + off + legW / 2, hipY);
      ctx.lineTo(s.x + off + legW * 0.5 + side * bodyW * 0.05, s.groundY);
      ctx.lineTo(s.x + off - legW * 0.5 + side * bodyW * 0.05, s.groundY);
      ctx.closePath();
      ctx.fill();
    }

    // 軀幹（梯形 + 圓角肩）
    const shoulderY = topY + bodyH * 0.20;
    const shoulderW = bodyW * 0.96;
    ctx.beginPath();
    ctx.moveTo(s.x - shoulderW / 2 + lean, shoulderY);
    ctx.quadraticCurveTo(s.x + lean, shoulderY - bodyH * 0.055, s.x + shoulderW / 2 + lean, shoulderY);
    ctx.lineTo(s.x + bodyW * 0.40, hipY);
    ctx.lineTo(s.x - bodyW * 0.40, hipY);
    ctx.closePath();
    ctx.fill();

    // 手臂：普通垂放 / 攻擊時前伸放大
    const armStretch = z.state === 'strike' ? 1.9 : z.state === 'telegraph' ? 1.35 : 0.85;
    const armW = bodyW * 0.19;
    for (const side of [-1, 1]) {
      const sxp = s.x + side * shoulderW * 0.46 + lean;
      const elbowY = shoulderY + bodyH * 0.20 * armStretch;
      const handX = sxp + side * bodyW * 0.30 * armStretch;
      const handY = elbowY + bodyH * 0.18 * (2 - armStretch) - bodyH * 0.12 * (armStretch - 0.85);
      ctx.strokeStyle = pal.dark;
      ctx.lineWidth = armW;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(sxp, shoulderY + bodyH * 0.05);
      ctx.quadraticCurveTo(sxp + side * bodyW * 0.16, elbowY, handX, handY);
      ctx.stroke();
      // 爪
      ctx.strokeStyle = '#c9d6c4';
      ctx.lineWidth = Math.max(1, bodyW * 0.035);
      for (let f = -1; f <= 1; f++) {
        ctx.beginPath();
        ctx.moveTo(handX, handY);
        ctx.lineTo(handX + f * bodyW * 0.10 * armStretch, handY + bodyH * 0.075 * armStretch);
        ctx.stroke();
      }
    }

    // 頭（略微前傾 + 歪斜）
    const headX = s.x + lean * 1.4 + sway * bodyW * 0.03;
    const headY = topY + s.headR * 1.05;
    const tilt = z.type === 'crawler' ? 0.6 : 0.18 * sway;
    ctx.save();
    ctx.translate(headX, headY);
    ctx.rotate(tilt);
    ctx.fillStyle = z.hitFlash > 0.2 ? '#f4f1e6'
      : (z.type === 'crawler' ? '#6b5f5c' : '#8d9a84');
    ctx.beginPath();
    ctx.ellipse(0, 0, s.headR, s.headR * 1.12, 0, 0, TAU);
    ctx.fill();
    // 下顎／張口
    if (z.state === 'strike' || z.state === 'telegraph') {
      ctx.fillStyle = '#160c0c';
      ctx.beginPath();
      ctx.ellipse(0, s.headR * 0.48, s.headR * 0.52, s.headR * 0.44, 0, 0, TAU);
      ctx.fill();
      ctx.fillStyle = '#e8e2cf';
      for (let f = -1; f <= 1; f += 1) {
        ctx.fillRect(f * s.headR * 0.32 - s.headR * 0.06, s.headR * 0.24, s.headR * 0.12, s.headR * 0.22);
      }
    }
    // 眼
    const eyeGlow = z.state === 'strike' ? 1.6 : 1;
    ctx.fillStyle = pal.eye;
    ctx.shadowColor = pal.eye;
    ctx.shadowBlur = 10 * s.scale * eyeGlow * 0.35;
    for (const side of [-1, 1]) {
      ctx.beginPath();
      ctx.ellipse(side * s.headR * 0.42, -s.headR * 0.18, s.headR * 0.17, s.headR * 0.13, 0, 0, TAU);
      ctx.fill();
    }
    // 血口
    ctx.shadowBlur = 0;
    ctx.fillStyle = 'rgba(120,20,18,0.75)';
    ctx.beginPath();
    ctx.ellipse(0, s.headR * 0.82, s.headR * 0.38, s.headR * 0.16, 0, 0, TAU);
    ctx.fill();
    ctx.restore();

    // 受擊白閃覆蓋
    if (z.hitFlash > 0.01) {
      ctx.globalAlpha = s.alpha * z.hitFlash * 0.55;
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.ellipse(s.x, s.groundY - bodyH * 0.55, bodyW * 0.55, bodyH * 0.52, 0, 0, TAU);
      ctx.fill();
      ctx.globalAlpha = s.alpha;
    }

    // 蓄力警示：紅色描邊 + 倒數環（給玩家真實反應時間）
    if (z.state === 'telegraph') {
      const p = clamp01(z.stateT / Math.max(0.001, z.stateDur));
      ctx.strokeStyle = `rgba(255,70,50,${0.35 + 0.5 * p})`;
      ctx.lineWidth = 2 + 3 * p;
      ctx.beginPath();
      ctx.roundRect
        ? ctx.roundRect(s.body.x - 6, s.body.y - 6, s.body.w + 12, s.body.h + 12, 8)
        : ctx.rect(s.body.x - 6, s.body.y - 6, s.body.w + 12, s.body.h + 12);
      ctx.stroke();
      const cx = s.x;
      const cy = s.headY - 26 - s.bodyH * 0.05;
      ctx.strokeStyle = 'rgba(255,90,60,0.95)';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.arc(cx, cy, 13, -Math.PI / 2, -Math.PI / 2 + TAU * (1 - p));
      ctx.stroke();
      ctx.fillStyle = 'rgba(255,120,90,0.95)';
      ctx.font = '600 12px "Segoe UI", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('DODGE', cx, cy);
    }

    // 血條（僅受傷後顯示）
    if (z.hp < z.maxHp && z.alive) {
      const bw = s.bodyW * 0.9;
      const bx = s.x - bw / 2;
      const by = s.headY - 16;
      ctx.fillStyle = 'rgba(0,0,0,0.55)';
      ctx.fillRect(bx, by, bw, 4);
      ctx.fillStyle = z.hp / z.maxHp > 0.5 ? '#7bd07b' : z.hp / z.maxHp > 0.22 ? '#e8c84a' : '#e8564a';
      ctx.fillRect(bx, by, bw * clamp01(z.hp / z.maxHp), 4);
    }

    ctx.restore();
  }

  drawZombies(list) {
    // 遠 → 近 排序，保證遮擋正確
    const sorted = list.slice().sort((a, b) => b.z - a.z);
    for (const z of sorted) {
      if (z.state === 'dead') continue;
      if (z.state === 'dying') {
        this.ctx.save();
        this.ctx.globalAlpha = clamp01(1 - z.deathT / 0.95);
        this.drawZombie(z);
        this.ctx.restore();
        continue;
      }
      this.drawZombie(z);
    }
  }

  /* ───────────────────────── 玩家身體框 ───────────────────────── */

  drawPlayerHitbox(body, active) {
    const ctx = this.ctx;
    const hb = body.hurtboxes;
    if (!hb) return;
    const px = this.hurtboxesToPixels(hb);
    if (!px) return;
    ctx.save();
    const base = active ? 0.55 : 0.26;
    // 頭
    ctx.strokeStyle = `rgba(120,220,255,${base})`;
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.arc(px.head.x, px.head.y, px.head.r, 0, TAU);
    ctx.stroke();
    // 軀幹
    ctx.beginPath();
    ctx.ellipse(px.torso.x, px.torso.y, px.torso.rx, px.torso.ry, 0, 0, TAU);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = `rgba(255,90,70,${base * 0.9})`;
    ctx.font = '600 11px "Segoe UI", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(px.source === 'pose' ? 'POSE' : 'SYNTH', px.head.x, px.head.y - px.head.r - 8);
    ctx.restore();
  }

  /* ───────────────────────── 瞄準 / 手部疊圖 ───────────────────────── */

  drawAim(aim, trigger, dragging, cooldown, reloading) {
    const ctx = this.ctx;
    const x = aim.x;
    const y = aim.y;
    const t = this.t;

    ctx.save();
    // 十字準星
    const rad = 14 + Math.sin(t * 6) * 1.6;
    ctx.strokeStyle = reloading ? 'rgba(255,190,60,0.9)' : 'rgba(120,240,255,0.9)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, rad, 0, TAU);
    ctx.stroke();
    for (let i = 0; i < 4; i++) {
      const a = (i * TAU) / 4 + (cooldown > 0 ? t * 8 : 0);
      ctx.beginPath();
      ctx.moveTo(x + Math.cos(a) * (rad + 3), y + Math.sin(a) * (rad + 3));
      ctx.lineTo(x + Math.cos(a) * (rad + 12), y + Math.sin(a) * (rad + 12));
      ctx.stroke();
    }
    // 中心點
    ctx.fillStyle = 'rgba(255,255,255,0.92)';
    ctx.beginPath();
    ctx.arc(x, y, 2.2, 0, TAU);
    ctx.fill();

    // 扣扳機指示
    if (trigger > 0.02) {
      ctx.strokeStyle = trigger > CONFIG.gesture.triggerClosed
        ? 'rgba(255,90,70,0.95)' : 'rgba(255,210,90,0.9)';
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.arc(x, y, rad + 18, -Math.PI / 2, -Math.PI / 2 + TAU * clamp01(trigger));
      ctx.stroke();
    }
    // 手部連線（食指 → 準星）
    if (dragging) {
      ctx.strokeStyle = 'rgba(120,240,255,0.25)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 6]);
      ctx.beginPath();
      ctx.moveTo(dragging.x, dragging.y);
      ctx.lineTo(x, y);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (reloading) {
      ctx.fillStyle = 'rgba(255,190,60,0.95)';
      ctx.font = '700 13px "Segoe UI", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('RELOADING', x, y + rad + 34);
    }
    ctx.restore();
  }

  /** 骨架疊圖：讓使用者「看見 AI 真的在讀自己的身體」 */
  drawSkeleton(landmarks, kind) {
    if (!landmarks) return;
    const ctx = this.ctx;
    const P = (p) => this.normToScreen(p.x, p.y);
    ctx.save();
    ctx.globalAlpha = 0.5;
    if (kind === 'pose') {
      const pairs = [
        [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
        [11, 23], [12, 24], [23, 24], [11, 24], [12, 23],
        [23, 25], [25, 27], [24, 26], [26, 28],
      ];
      ctx.strokeStyle = 'rgba(120,255,190,0.85)';
      ctx.lineWidth = 2;
      for (const [a, b] of pairs) {
        const pa = landmarks[a];
        const pb = landmarks[b];
        if (!pa || !pb) continue;
        const A = P(pa), B = P(pb);
        ctx.beginPath();
        ctx.moveTo(A.x, A.y);
        ctx.lineTo(B.x, B.y);
        ctx.stroke();
      }
      ctx.fillStyle = 'rgba(120,255,190,0.9)';
      for (const i of [11, 12, 13, 14, 15, 16, 23, 24]) {
        const p = landmarks[i];
        if (!p) continue;
        const A = P(p);
        ctx.beginPath();
        ctx.arc(A.x, A.y, 3.2, 0, TAU);
        ctx.fill();
      }
    } else if (kind === 'hand') {
      const chains = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]];
      ctx.strokeStyle = 'rgba(255,220,120,0.85)';
      ctx.lineWidth = 2;
      for (const ch of chains) {
        ctx.beginPath();
        let started = false;
        for (const idx of ch) {
          const p = landmarks[idx];
          if (!p) continue;
          const A = P(p);
          if (!started) { ctx.moveTo(A.x, A.y); started = true; }
          else ctx.lineTo(A.x, A.y);
        }
        ctx.stroke();
      }
      ctx.fillStyle = 'rgba(255,240,180,0.95)';
      for (const p of landmarks) {
        const A = P(p);
        ctx.beginPath();
        ctx.arc(A.x, A.y, 2.6, 0, TAU);
        ctx.fill();
      }
    } else if (kind === 'face') {
      ctx.strokeStyle = 'rgba(200,150,255,0.5)';
      ctx.lineWidth = 1;
      for (let i = 0; i < landmarks.length; i += 6) {
        const p = landmarks[i];
        if (!p) continue;
        const A = P(p);
        ctx.fillStyle = 'rgba(200,150,255,0.55)';
        ctx.fillRect(A.x - 1, A.y - 1, 2, 2);
      }
    }
    ctx.restore();
  }

  /* ───────────────────────── 全螢幕特效 ───────────────────────── */

  updateFx(dt) {
    this.t += dt;
    this.fx.blood = Math.max(0, this.fx.blood - dt * 0.9);
    this.fx.blackout = Math.max(0, this.fx.blackout - dt * 1.5);
    this.fx.shake = Math.max(0, this.fx.shake - dt * 6);
    this.fx.flash = Math.max(0, this.fx.flash - dt * 3.5);
    this.fx.jumpScare = Math.max(0, this.fx.jumpScare - dt * 2.2);
  }

  drawOverlay() {
    const ctx = this.ctx;
    const W = CONFIG.view.width;
    const H = CONFIG.view.height;

    // 受傷紅暈
    if (this.fx.blood > 0.01) {
      const g = ctx.createRadialGradient(W / 2, H / 2, H * 0.18, W / 2, H / 2, H * 0.78);
      g.addColorStop(0, 'rgba(160,10,10,0)');
      g.addColorStop(1, `rgba(160,10,10,${0.72 * this.fx.blood})`);
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, W, H);
    }
    // 擊中白閃
    if (this.fx.flash > 0.01) {
      ctx.fillStyle = `rgba(255,255,255,${0.30 * this.fx.flash})`;
      ctx.fillRect(0, 0, W, H);
    }
    // Jump scare 紅閃
    if (this.fx.jumpScare > 0.01) {
      ctx.fillStyle = `rgba(200,20,20,${0.55 * this.fx.jumpScare})`;
      ctx.fillRect(0, 0, W, H);
    }
    // 全黑事件
    if (this.fx.blackout > 0.01) {
      ctx.fillStyle = `rgba(0,0,0,${clamp01(this.fx.blackout)})`;
      ctx.fillRect(0, 0, W, H);
    }
    // 掃描線 + 邊角暗角
    if (this.fx.scanline) {
      ctx.save();
      ctx.globalAlpha = 0.028;
      ctx.fillStyle = '#dfe6ec';
      for (let y = 0; y < H; y += 3) ctx.fillRect(0, y, W, 1);
      ctx.restore();
    }
    const vig = ctx.createRadialGradient(W / 2, H / 2, H * 0.32, W / 2, H / 2, H * 0.82);
    vig.addColorStop(0, 'rgba(0,0,0,0)');
    vig.addColorStop(1, 'rgba(0,0,0,0.52)');
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, W, H);
  }

  /* ───────────────────────── 3D 環境物（街道） ───────────────────────── */

  drawEnvironment() {
    const ctx = this.ctx;
    const V = CONFIG.view;
    // 路燈（固定世界座標，提供深度參考）
    const lamps = [
      { x: -5.4, z: 13 }, { x: 5.4, z: 13 },
      { x: -5.4, z: 8 }, { x: 5.4, z: 8 },
      { x: -5.4, z: 4.2 }, { x: 5.4, z: 4.2 },
    ];
    ctx.save();
    for (const l of lamps) {
      const base = project(l.x, 0, l.z);
      const top = project(l.x, 4.2, l.z);
      const w = Math.max(1, (V.focal * 0.09) / l.z);
      ctx.strokeStyle = 'rgba(140,170,180,0.35)';
      ctx.lineWidth = w;
      ctx.beginPath();
      ctx.moveTo(base.x, base.y);
      ctx.lineTo(top.x, top.y);
      ctx.stroke();
      // 燈光
      const glow = ctx.createRadialGradient(top.x, top.y, 0, top.x, top.y, Math.max(6, (V.focal * 0.5) / l.z));
      glow.addColorStop(0, 'rgba(255,225,160,0.55)');
      glow.addColorStop(1, 'rgba(255,225,160,0)');
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(top.x, top.y, Math.max(6, (V.focal * 0.5) / l.z), 0, TAU);
      ctx.fill();
    }
    ctx.restore();
  }

  /* ───────────────────────── HUD ───────────────────────── */

  drawHUD(state) {
    const ctx = this.ctx;
    const W = CONFIG.view.width;
    const H = CONFIG.view.height;
    const pad = 30;
    const SANS = '"Inter","Segoe UI","PingFang TC","Microsoft JhengHei",system-ui,sans-serif';
    const MONO = '"JetBrains Mono","Cascadia Code",Consolas,ui-monospace,monospace';
    /* 畫布點陣 1280×720 會被縮到約 0.8 倍顯示，字級需預先放大補償 */
    const S = 1.25;

    /* 區塊標籤：等寬、寬字距——與側欄 rail-head 同一套語言 */
    const label = (text, x, y, color) => {
      ctx.fillStyle = color || 'rgba(150,158,168,0.85)';
      ctx.font = `600 ${10 * S}px ${MONO}`;
      try { ctx.letterSpacing = '0.12em'; } catch (e) { /* 舊瀏覽器忽略 */ }
      ctx.fillText(text, x, y);
      try { ctx.letterSpacing = '0em'; } catch (e) { /* noop */ }
    };

    ctx.save();
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';

    /* 讀稿性遮罩：上下各一道漸層，取代原本四塊半透明底板。
       一樣保證四角文字壓得住明亮的街道畫面，但少了四道框線。 */
    const scrimTop = ctx.createLinearGradient(0, 0, 0, 140);
    scrimTop.addColorStop(0, 'rgba(4,6,9,0.62)');
    scrimTop.addColorStop(1, 'rgba(4,6,9,0)');
    ctx.fillStyle = scrimTop;
    ctx.fillRect(0, 0, W, 140);

    const scrimBot = ctx.createLinearGradient(0, H - 124, 0, H);
    scrimBot.addColorStop(0, 'rgba(4,6,9,0)');
    scrimBot.addColorStop(1, 'rgba(4,6,9,0.70)');
    ctx.fillStyle = scrimBot;
    ctx.fillRect(0, H - 124, W, 124);

    /* ───── 左上：生命 · 波次 ───── */
    const hpRatio = clamp01(state.hp / CONFIG.player.maxHp);
    const hpColor = hpRatio > 0.45 ? '#6fbf8f' : (hpRatio > 0.2 ? '#d7a94b' : '#e2603f');

    label('VITALS', pad, pad + 10 * S);

    const hpText = String(Math.ceil(state.hp));
    ctx.fillStyle = '#f0f2f5';
    ctx.font = `500 ${24 * S}px ${MONO}`;
    ctx.fillText(hpText, pad, pad + 42 * S);
    const hpW = ctx.measureText(hpText).width;
    ctx.fillStyle = 'rgba(140,148,158,0.7)';
    ctx.font = `400 ${11 * S}px ${MONO}`;
    ctx.fillText(`/ ${CONFIG.player.maxHp}`, pad + hpW + 7, pad + 42 * S);

    // 生命條：細長、貼著底線，不用底板
    const barW = 176;
    const barY = pad + 56 * S;
    ctx.fillStyle = 'rgba(255,255,255,0.09)';
    roundRect(ctx, pad, barY, barW, 3, 1.5);
    ctx.fill();
    if (hpRatio > 0) {
      ctx.fillStyle = hpColor;
      roundRect(ctx, pad, barY, barW * hpRatio, 3, 1.5);
      ctx.fill();
    }

    const waveTxt = `WAVE ${String(state.wave).padStart(2, '0')}`;
    ctx.fillStyle = '#e2603f';
    ctx.font = `500 ${11 * S}px ${MONO}`;
    try { ctx.letterSpacing = '0.1em'; } catch (e) { /* noop */ }
    ctx.fillText(waveTxt, pad, barY + 22);
    try { ctx.letterSpacing = '0em'; } catch (e) { /* noop */ }
    const waveW = ctx.measureText(waveTxt).width + (waveTxt.length * 11 * S * 0.1);
    ctx.fillStyle = 'rgba(140,148,158,0.65)';
    ctx.font = `400 ${10.5 * S}px ${MONO}`;
    ctx.fillText(`· 剩餘 ${state.pending + state.alive} · 擊殺 ${state.killed}`, pad + waveW + 10, barY + 22);

    /* ───── 右上：分數 ───── */
    ctx.textAlign = 'right';
    label('SCORE', W - pad, pad + 10 * S);
    ctx.fillStyle = '#f0f2f5';
    ctx.font = `500 ${24 * S}px ${MONO}`;
    ctx.fillText(String(state.score).padStart(5, '0'), W - pad, pad + 42 * S);
    ctx.fillStyle = state.combo > 1 ? '#e2603f' : 'rgba(140,148,158,0.65)';
    ctx.font = `500 ${10.5 * S}px ${MONO}`;
    ctx.fillText(
      state.combo > 1 ? `COMBO ×${state.combo}` : `BEST ×${state.bestCombo}`,
      W - pad, pad + 60 * S
    );

    /* ───── 底部中央：彈匣 ───── */
    const cx = W / 2;
    const cy = H - pad - 14;
    ctx.textAlign = 'center';
    const magW = 14;
    const gap = 6;
    const totalW = CONFIG.player.magSize * magW + (CONFIG.player.magSize - 1) * gap;
    let bx = cx - totalW / 2;
    for (let i = 0; i < CONFIG.player.magSize; i++) {
      const filled = i < state.ammo;
      ctx.fillStyle = filled ? 'rgba(240,242,245,0.9)' : 'rgba(255,255,255,0.13)';
      roundRect(ctx, bx, cy - 13, magW, 14, 2);
      ctx.fill();
      bx += magW + gap;
    }
    ctx.fillStyle = state.reloading ? '#d7a94b' : 'rgba(140,148,158,0.6)';
    ctx.font = `400 ${10.5 * S}px ${SANS}`;
    ctx.fillText(
      state.reloading ? '換彈中…' : '食指瞄準 · 拇指下壓開火 · 手掌上揮換彈',
      cx, cy + 20
    );

    /* ───── 左下：姿態 ───── */
    ctx.textAlign = 'left';
    const baseY = H - pad - 6;
    label('姿態', pad, baseY - 20 * S);
    ctx.fillStyle = '#f0f2f5';
    ctx.font = `500 ${12 * S}px ${SANS}`;
    ctx.fillText(state.bodyState, pad, baseY);
    const bsW = ctx.measureText(state.bodyState).width;
    ctx.fillStyle = 'rgba(140,148,158,0.6)';
    ctx.font = `400 ${10 * S}px ${MONO}`;
    ctx.fillText(
      `傾 ${(state.lean * 100).toFixed(0)}  蹲 ${(state.crouch * 100).toFixed(0)}  扭 ${(state.roll * 100).toFixed(0)}`,
      pad + bsW + 12, baseY
    );

    /* ───── 右下：情緒遙測 ───── */
    ctx.textAlign = 'right';
    label('EMOTION', W - pad, baseY - 76 * S + 10);
    const idx = state.indices;
    const bars = [
      ['驚嚇', idx.startle, '#e2603f'],
      ['緊張', idx.stress, '#d7a94b'],
      ['愉悅', idx.joy, '#6fbf8f'],
    ];
    const trackW = 82;
    bars.forEach(([name, val, color], i) => {
      const rowY = baseY - 44 * S + i * 15 * S + 4;
      ctx.textAlign = 'left';
      ctx.fillStyle = 'rgba(150,158,168,0.8)';
      ctx.font = `400 ${10 * S}px ${SANS}`;
      ctx.fillText(name, W - pad - 176, rowY + 3);

      // 極細軌道，只有 82px，不搶畫面
      ctx.fillStyle = 'rgba(255,255,255,0.08)';
      roundRect(ctx, W - pad - 140, rowY, trackW, 3, 1.5);
      ctx.fill();
      const v = clamp01(val);
      if (v > 0.001) {
        ctx.fillStyle = color;
        roundRect(ctx, W - pad - 140, rowY, trackW * v, 3, 1.5);
        ctx.fill();
      }

      ctx.textAlign = 'right';
      ctx.fillStyle = 'rgba(214,220,226,0.8)';
      ctx.font = `400 ${10 * S}px ${MONO}`;
      ctx.fillText(val.toFixed(2), W - pad, rowY + 3);
    });

    /* ───── 中上：Banner（無底板，只留細引線） ───── */
    if (state.banner) {
      const a = clamp01(state.bannerT * 2);
      ctx.save();
      ctx.globalAlpha = a;
      ctx.textAlign = 'center';
      ctx.font = `500 ${13 * S}px ${SANS}`;
      try { ctx.letterSpacing = '0.08em'; } catch (e) { /* noop */ }
      const by = pad + 78;
      ctx.fillStyle = '#f0f2f5';
      ctx.fillText(state.banner, W / 2, by);
      try { ctx.letterSpacing = '0em'; } catch (e) { /* noop */ }
      const bw = ctx.measureText(state.banner).width;
      ctx.fillStyle = 'rgba(226,96,63,0.8)';
      ctx.fillRect(W / 2 - bw / 2 - 14, by - 5, 9, 1.5);
      ctx.fillRect(W / 2 + bw / 2 + 5, by - 5, 9, 1.5);
      ctx.restore();
    }

    ctx.restore();
  }

  drawCenterMessage(lines, sub) {
    const ctx = this.ctx;
    const W = CONFIG.view.width;
    const H = CONFIG.view.height;
    const cx = W / 2;
    ctx.save();
    ctx.textAlign = 'center';

    /* 柔和暗場：中央濃、邊緣淡，保留世界觀可讀性 */
    const scrim = ctx.createRadialGradient(cx, H / 2, H * 0.05, cx, H / 2, H * 0.72);
    scrim.addColorStop(0, 'rgba(4,6,9,0.88)');
    scrim.addColorStop(0.55, 'rgba(4,6,9,0.74)');
    scrim.addColorStop(1, 'rgba(4,6,9,0.42)');
    ctx.fillStyle = scrim;
    ctx.fillRect(0, 0, W, H);

    const n = lines.length;
    const title = lines[0] || '';
    const rest = lines.slice(1);

    /* 強調短線 */
    const blockH = 46 + rest.length * 26 + (sub ? 34 : 0);
    let y = H / 2 - blockH / 2 + 10;
    ctx.fillStyle = 'rgba(226,96,63,0.85)';
    ctx.fillRect(cx - 14, y - 26, 28, 2);

    ctx.fillStyle = '#f0f2f5';
    ctx.font = '600 31px "Inter","Segoe UI","PingFang TC","Microsoft JhengHei",system-ui,sans-serif';
    try { ctx.letterSpacing = '0.04em'; } catch (e) { /* 舊瀏覽器忽略 */ }
    ctx.fillText(title, cx, y + 14);
    try { ctx.letterSpacing = '0em'; } catch (e) { /* noop */ }
    y += 46;

    ctx.fillStyle = 'rgba(196,204,214,0.92)';
    ctx.font = '500 15px "JetBrains Mono","Cascadia Code",ui-monospace,monospace';
    rest.forEach((l, i) => {
      ctx.fillText(l, cx, y + i * 26);
    });
    y += rest.length * 26;

    if (sub) {
      ctx.fillStyle = 'rgba(126,134,145,0.92)';
      ctx.font = '400 13px "Inter","Segoe UI","PingFang TC","Microsoft JhengHei",system-ui,sans-serif';
      ctx.fillText(sub, cx, y + 26);
    }
    ctx.restore();
  }
}

function roundRect(ctx, x, y, w, h, r) {
  const rr = Math.min(r || 0, Math.abs(w) / 2, Math.abs(h) / 2);
  if (typeof ctx.roundRect === 'function') {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, rr);
    return;
  }
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.lineTo(x + w - rr, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
  ctx.lineTo(x + w, y + h - rr);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
  ctx.lineTo(x + rr, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
  ctx.lineTo(x, y + rr);
  ctx.quadraticCurveTo(x, y, x + rr, y);
  ctx.closePath();
}

function reloadingColor(state) {
  return state.reloading ? 'rgba(255,190,60,0.9)' : 'rgba(140,175,190,0.7)';
}
