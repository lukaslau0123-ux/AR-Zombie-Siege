/**
 * proj.js — 世界座標 → 螢幕座標的透視投影
 *
 * 這是「多方向連續軌跡逼近」的數學基礎，也是讓遊戲邏輯與渲染
 * 共用同一套幾何、避免兩邊各算一套而不同步的關鍵。
 *
 * 世界座標系（右手，y 向上，z 指向螢幕深處）：
 *   x = 左右（單位 ≈ 米，玩家為 0）
 *   y = 高度（0 = 地面，1.55 = 虛擬視點高度）
 *   z = 距離（2.6 為近身攻擊距離，16 為出生距離）
 *
 * 投影：sx = cx + f * x / z ；sy = cy - f * (y - eye) / z
 * 縮放：scale = f / z  （遠處小、近處大，天然的壓迫感來源）
 */
import { CONFIG } from './config.js';
import { clamp } from './util.js';

const V = () => CONFIG.view;

export function project(x, y, z) {
  const v = V();
  const zz = Math.max(z, 0.35);
  const f = v.focal;
  // 視點高度 eyeHeight；螢幕中心的 y 對應 eyeHeight，下方為地面
  const sx = v.width * 0.5 + (f * x) / zz;
  const sy = v.horizon - (f * (y - v.eyeHeight)) / zz;
  return { x: sx, y: sy, scale: f / zz, z: zz };
}

/** 喪屍在螢幕上的完整幾何：可見範圍 + 三個判定區 */
export function projectZombie(z) {
  const v = V();
  const p = project(z.x, z.y, z.z);
  const s = p.scale * z.spec.size;

  // 基礎尺寸（世界單位，再由 scale 縮放）
  const bodyW = 0.62 * s;
  const bodyH = 2.05 * s;
  const headR = 0.19 * s;

  const groundY = p.y;                      // 腳底在螢幕上的 y
  const headY = groundY - bodyH;
  const torsoTop = headY + headR * 2.3;
  const torsoH = bodyH * 0.42;

  const centerX = p.x;

  // 手臂／爪擊區：攻擊時前伸並放大
  const reach = z.state === 'strike' ? 1.55 : z.state === 'telegraph' ? 1.0 : 0.72;
  const clawW = bodyW * (z.state === 'strike' ? 1.5 : 1.05);
  const clawH = bodyH * 0.30 * reach;
  const clawY = headY + bodyH * 0.18;

  const screen = {
    x: centerX,
    y: p.y,
    scale: s,
    depth: z.z,
    alpha: z.z > v.fovFar ? 0 : clamp((v.fovFar + 4 - z.z) / 4, 0, 1),
    body: { x: centerX - bodyW / 2, y: headY, w: bodyW, h: bodyH },
    head: { x: centerX, y: headY + headR, r: headR },
    torso: { x: centerX, y: torsoTop + torsoH / 2, rx: bodyW * 0.46, ry: torsoH * 0.55 },
    claw: { x: centerX - clawW / 2, y: clawY, w: clawW, h: clawH },
    groundY,
    headY,
    bodyW,
    bodyH,
    headR,
  };

  screen.hitTest = (px, py) => {
    const hd = Math.hypot(px - screen.head.x, py - screen.head.y);
    if (hd <= screen.head.r * 1.15) return 'head';
    const t = screen.torso;
    const nx = (px - t.x) / (t.rx * 1.05);
    const ny = (py - t.y) / (t.ry * 1.15);
    if (nx * nx + ny * ny <= 1) return 'torso';
    // 四肢寬鬆判定
    const b = screen.body;
    if (px >= b.x && px <= b.x + b.w && py >= b.y && py <= b.y + b.h) return 'torso';
    return null;
  };

  return screen;
}

/** 螢幕座標 → 世界方向（用於判斷射線，目前僅需 x/y 平面） */
export function unproject(px, py, atZ = CONFIG.view.fovNear) {
  const v = V();
  const x = ((px - v.width * 0.5) * atZ) / v.focal;
  const y = v.eyeHeight * 0.5 - ((py - v.height * 0.5) * atZ) / v.focal;
  return { x, y, z: atZ };
}

/** 擬合：把任意正的 depth 轉成 0..1 的「逼近程度」 */
export function proximity(z) {
  const v = V();
  return clamp((v.fovFar - z) / (v.fovFar - v.fovNear), 0, 1);
}
