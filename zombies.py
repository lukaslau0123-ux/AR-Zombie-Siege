"""
zombies.py — 敵人（喪屍）+ 命中 / 受擊判定模組
=================================================
AR 喪屍圍城（Python + OpenCV + Pygame，無穿戴）
2026-12-10 示範用。本檔案係獨立模組，只依賴 pygame（畫圖）同標準庫，
唔會開 webcam、唔會 init display、唔會寫 main loop。

對外 API
--------
class ZombieManager:
    __init__(w=1280, h=720, seed=None, ...)   # w/h 可以由外面覆寫（自帶 set_viewport）
    update(dt) -> list[str]                   # 回傳本幀攻擊方向 ["left"/"right"/"high"/"low"]
    hit_test(aim_x, aim_y) -> dict            # {"hit","headshot","id"}
    assist_aim(aim_x, aim_y, snap_px=28) -> (x, y)   # 軟輔助瞄準，拉近約 45%（可選用）
    apply_attack(direction, dodge_state) -> bool
    get_state() -> dict                       # {"hp","score","wave","incoming"}
    get_head_rect(z) / get_torso_rect(z) / aim_at_head(z)
    draw(surface)                             # 純 pygame 向量繪圖，冇外部圖片

美術（全部即時繪製，唔用圖檔）
------------------------------
佝僂歪斜體態（每隻有 lean / hunch / ragged 隨機值）· 斜肩收腰嘅爛衫剪影 +
鋸齒下襬 + 破洞 + 肋骨 + 血漬血痕 · 駝峰隆起 · 圓頭 + 下顎 + 亂髮 + 深色眼窩 +
紅黃瞳孔光暈 · 裂口尖牙 · 肩肘膝關節 + 帶爪雙手 · 地面影子 · 遠處偏暗偏霧（深度感）。
prog > 0.78 或者埋身攻擊時：腳下紅色警戒脈衝環 + 前手爪痕弧線。
中槍：頭同身一齊閃白（DEATH_LINGER 秒殘影）+ 金紅（爆頭）／紅白（軀幹）火花碎片。

座標 / 尺度模型
--------------
喪屍由「遠處」scale=0.15 沿連續座標（角度 + 深度參數 t）線性放大到 scale=1.15，
到達玩家面前先發動一次攻擊，之後退場。螢幕座標全部由 self.w / self.h / scale 即時算出，
所以中途改 self.w/self.h（或 set_viewport）會即刻生效。

喪屍身體比例（body = 身高像素，scale=1 時 = BODY_UNIT px）：
    feet 0.00 · knee 0.24 · hip 0.46 · shoulder 0.78 · neck 0.80 · head centre 0.89
頭框 / 軀幹框統一由同一個 _metrics() 出，畫圖同 hit_test 用同一組矩形 → 瞄邊 = 打到。
頭半徑 0.115×body、準心半徑 18px（都比第一版放大），爆頭仍然要瞄頭先得，2 倍分。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

try:  # pygame 只係畫圖用；headless 邏輯（update / hit_test / apply_attack）冇 pygame 都跑得
    import pygame
except Exception:  # pragma: no cover - 冇裝 pygame 時仍可做數值測試
    pygame = None  # type: ignore[assignment]


__all__ = [
    "ZombieManager",
    "Zombie",
    "ATTACK_DIRS",
    "DODGE_RULE",
    "is_safe_attack",
]

# ---------------------------------------------------------------------------
# 常數（可以喺 instance 上覆寫同名屬性，例如 mgr.spawn_min = 1.0）
# ---------------------------------------------------------------------------

ATTACK_DIRS: Tuple[str, ...] = ("left", "right", "high", "low")
HEIGHT_TIERS: Tuple[str, ...] = ("high", "mid", "low")

#: 閃避規則：攻擊方向 -> 判定為「閃到」嘅 dodge_state 集合
#:
#: [改動] "low" 由 ("lean", "duck", "left", "right") 收窄成 ("duck",)。
#:
#: 原因（實測，_probe_mix.py）：攻擊方向分佈係 low 36%、high 30%、
#: left 17%、right 16%。舊規則令 low 有 4 個姿勢全部安全（4/5，因為
#: dodge state 只有 none/left/right/duck 四個，加上 none 即 5 個取值），
#: 即係「隨機亂郁」喺 low 攻擊有 80% 機會閃得開；加權後亂郁理論中招
#: 率下限只有 41%，實測 58%（有保持 0.25s 會掃中）。呢個違反
#: 「唔准任何動作都算閃避」嘅設計約束。
#:
#: 收窄代價（已同用戶確認 m07404）：玩家用「側身」閃 low 會失效，
#: 只有蹲低（duck）得。畫面提示、README、dodge.py 自檢已同步改。
DODGE_RULE: Dict[str, Tuple[str, ...]] = {
    "left": ("left",),
    "right": ("right",),
    "high": ("duck",),
    "low": ("duck",),  # low → 只有蹲低（側身唔算）
}

S_FAR: float = 0.15          # 出生時 scale
S_NEAR: float = 1.15         # 攻擊時 scale（scale 同 t 成正比：scale = 0.15 + 1.0 * t）
BODY_UNIT: float = 300.0     # scale=1 時嘅身高像素

SPAWN_MIN: float = 1.2       # 出生間隔下限（秒）
SPAWN_MAX: float = 2.0       # 出生間隔上限（秒）
MAX_ALIVE: int = 6
ATTACK_LUNGE: float = 0.30   # 埋身攻擊動畫時間（秒）
ATTACK_DAMAGE: int = 10      # 每次中招扣血
HP_MAX: int = 100
SCORE_BODY: int = 100        # 軀幹命中
SCORE_HEAD: int = 200        # 爆頭 = 2 倍
AIM_RADIUS: float = 18.0     # 準心當成 36x36 嘅軟框去同頭/身框做重疊（放寬，好打中啲）
HIT_FLASH: float = 0.20      # 中槍白閃
FX_LIFE: float = 0.34        # 擊中火花特效存活時間
DEATH_LINGER: float = 0.22   # 中槍後屍體／白閃停留時間（唔會即刻消失）
ATTACK_WARN_PROG: float = 0.78   # prog 過咗呢個值 → 紅色警戒脈衝環
ASSIST_PULL: float = 0.45    # 軟輔助瞄準：向目標拉近嘅比例
ASSIST_SNAP: float = 28.0    # 預設吸附距離（px）

#: 身體幾何（比例，乘 body）
HEAD_R_RATIO: float = 0.115  # 頭半徑 / body（原本 0.085，放大令爆頭好瞄）
ATTACK_BOOM: float = 1.12    # 埋身撲前放大
TORSO_HALF_W: float = 0.150  # 軀幹半闊（命中框）
TORSO_H: float = 0.330       # 軀幹高（命中框）

EYE_GLOW: Tuple[int, int, int] = (255, 150, 40)   # 瞳孔紅黃光暈
SPARK_HEAD: Tuple[Tuple[int, int, int], ...] = (   # 爆頭：金紅火花
    (255, 236, 160), (255, 196, 70), (255, 120, 46), (255, 64, 40),
)
SPARK_BODY: Tuple[Tuple[int, int, int], ...] = (   # 軀幹：紅白閃火花
    (255, 250, 245), (255, 190, 176), (255, 96, 84), (232, 52, 48),
)
FX_BG: Tuple[int, int, int] = (22, 26, 32)         # 背景色（火花淡出用）

# 高度三檔對螢幕上嘅垂直偏移（乘畫面高度）
TIER_DY: Dict[str, float] = {"high": -0.10, "mid": 0.0, "low": 0.09}

# 攻擊方向 -> 出生時嘅高度檔（視覺同攻擊方向保持一致）
TIER_FOR_DIR: Dict[str, str] = {
    "left": "mid",
    "right": "mid",
    "high": "high",
    "low": "low",
}

# 喪屍配色（shirt / pants / skin / hair）；用 id 揀，同一個人唔會每幀換色
PALETTES: Tuple[Dict[str, Tuple[int, int, int]], ...] = (
    {"shirt": (86, 110, 74), "pants": (46, 50, 42), "skin": (146, 164, 124), "hair": (44, 40, 34)},
    {"shirt": (104, 78, 96), "pants": (40, 38, 50), "skin": (152, 160, 132), "hair": (52, 44, 40)},
    {"shirt": (62, 82, 104), "pants": (36, 44, 58), "skin": (134, 150, 126), "hair": (38, 36, 36)},
)

OUTLINE: Tuple[int, int, int] = (16, 20, 16)
EYE: Tuple[int, int, int] = (196, 46, 40)
BLOOD: Tuple[int, int, int] = (128, 24, 24)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _overlap(a: Sequence[float], b: Sequence[float]) -> bool:
    """兩個 (x0, y0, x1, y1) 矩形有冇重疊（touch 都算）。"""
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _rect(x0: float, y0: float, w: float, h: float) -> Tuple[float, float, float, float]:
    return (x0, y0, x0 + w, y0 + h)


def _lerp_color(a: Sequence[int], b: Sequence[int], k: float) -> Tuple[int, int, int]:
    """兩隻色之間線性插值（k=0 → a，k=1 → b）。遠處偏霧、白閃、火花淡出都用佢。"""
    k = _clamp(k, 0.0, 1.0)
    return (
        int(round(a[0] + (b[0] - a[0]) * k)),
        int(round(a[1] + (b[1] - a[1]) * k)),
        int(round(a[2] + (b[2] - a[2]) * k)),
    )


def _shade(c: Sequence[int], k: float) -> Tuple[int, int, int]:
    """把顏色乘上 k（<1 變暗，>1 變亮），用嚟做後臂/陰影等次級色。"""
    return (
        max(0, min(255, int(round(c[0] * k)))),
        max(0, min(255, int(round(c[1] * k)))),
        max(0, min(255, int(round(c[2] * k)))),
    )


def is_safe_attack(direction: str, dodge_state: str) -> bool:
    """同 dodge.is_safe() 一致嘅規則查詢（唔使有 manager 都用得）。"""
    return direction in DODGE_RULE and dodge_state in DODGE_RULE[direction]


# ---------------------------------------------------------------------------
# 喪屍
# ---------------------------------------------------------------------------

@dataclass
class Zombie:
    """一隻喪屍。座標唔會 hard-code 螢幕位置，只存 (angle, t)，每幀先投影去螢幕。"""

    id: int
    direction: str          # "left" / "right" / "high" / "low"
    tier: str               # 高度檔："high" / "mid" / "low"
    angle: float            # -60 .. +60 度（負 = 畫面左邊）
    duration: float         # 由遠到近用幾多秒
    palette: int
    t: float = 0.0          # 深度進度 0（遠）→ 1（埋身）
    anim: float = 0.0       # 動畫時鐘
    flash: float = 0.0      # 中槍白閃剩餘秒數
    state: str = "walking"  # walking → attack → 消失
    attack_timer: float = 0.0
    lean: float = 0.0       # 個人化歪斜量（-1..1，每隻唔同）
    hunch: float = 0.0      # 個人化佝僂量（0..1）
    ragged: float = 0.0     # 衫襤褸種子（0..1，決定鋸齒深淺）
    dying: float = 0.0      # >0 = 已中槍，仲喺度白閃嘅殘留時間

    @property
    def scale(self) -> float:
        """線性放大：t=0 → 0.15，t=1 → 1.15。"""
        return S_FAR + (S_NEAR - S_FAR) * self.t

    @property
    def depth(self) -> float:
        """0 = 最遠（多霧、偏暗），1 = 貼身（全亮）。"""
        return _clamp((self.scale - S_FAR) / max(1e-6, S_NEAR - S_FAR), 0.0, 1.0)

    @property
    def threatened(self) -> bool:
        """係咪已經埋身／即將攻擊（用嚟出紅色警戒脈衝環）。"""
        return self.state == "attack" or self.t >= ATTACK_WARN_PROG


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------

class ZombieManager:
    """喪屍生成 / 逼近 / 攻擊 / 命中判定 / 繪圖。"""

    #: 俾外面覆寫嘅預設值（同 module 常數同名，instance 屬性優先）
    spawn_min = SPAWN_MIN
    spawn_max = SPAWN_MAX
    max_alive = MAX_ALIVE
    attack_damage = ATTACK_DAMAGE
    score_body = SCORE_BODY
    score_head = SCORE_HEAD
    body_unit = BODY_UNIT
    aim_radius = AIM_RADIUS

    def __init__(self, w: int = 1280, h: int = 720, seed: Optional[int] = None) -> None:
        # 刻意存成公開屬性：外面可以直接 mgr.w = 1600 / mgr.h = 900
        self.w: float = float(w)
        self.h: float = float(h)
        self._rng = random.Random(seed)

        self.hp: int = HP_MAX
        self.score: int = 0
        self.kills: int = 0
        self.headshots: int = 0
        self.hits_taken: int = 0
        self.dodged: int = 0
        self.game_over: bool = False
        self.elapsed: float = 0.0

        self.zombies: List[Zombie] = []
        self._fx: List[Dict[str, float]] = []
        self._spawn_timer: float = 0.5   # 開場半秒就有第一隻
        self._next_id: int = 1

    # ---------------------------------------------------------------- 基本
    def set_viewport(self, w: int, h: int) -> None:
        """外面想 resize 時用（直接改 self.w / self.h 亦得）。"""
        self.w = float(w)
        self.h = float(h)

    @property
    def wave(self) -> int:
        return 1 + self.kills // 6

    @property
    def alive(self) -> int:
        return len(self.zombies)

    def reset(self) -> None:
        self.hp = HP_MAX
        self.score = 0
        self.kills = 0
        self.headshots = 0
        self.hits_taken = 0
        self.dodged = 0
        self.game_over = False
        self.elapsed = 0.0
        self.zombies.clear()
        self._fx.clear()
        self._spawn_timer = 0.5
        self._next_id = 1

    # ---------------------------------------------------------------- 生成
    def _angle_for(self, direction: str, angle_deg: Optional[float]) -> float:
        """依攻擊方向擺方位角，確保「左邊嚟嘅喪屍」真係喺畫面左邊。"""
        if angle_deg is None:
            if direction == "left":
                return self._rng.uniform(-58.0, -18.0)
            if direction == "right":
                return self._rng.uniform(18.0, 58.0)
            return self._rng.uniform(-45.0, 45.0)
        a = _clamp(float(angle_deg), -60.0, 60.0)
        if direction == "left":
            return _clamp(-abs(a), -60.0, -1.0)
        if direction == "right":
            return _clamp(abs(a), 1.0, 60.0)
        return a

    def spawn(
        self,
        direction: Optional[str] = None,
        angle_deg: Optional[float] = None,
        tier: Optional[str] = None,
        duration: Optional[float] = None,
    ) -> Optional[Zombie]:
        """生一隻喪屍。三個參數都可以唔俾（會隨機）。

        優先次序：direction（決定高度檔）> tier > angle。
        滿員 / game over 時回傳 None。
        """
        if self.game_over or len(self.zombies) >= self.max_alive:
            return None

        if direction not in ATTACK_DIRS:
            direction = None

        if direction is None:
            if tier not in HEIGHT_TIERS:
                tier = self._rng.choice(HEIGHT_TIERS)
                if angle_deg is None:
                    angle_deg = self._rng.uniform(-60.0, 60.0)
            else:
                if angle_deg is None:
                    angle_deg = self._rng.uniform(-60.0, 60.0)
                angle_deg = _clamp(float(angle_deg), -60.0, 60.0)
            # 中檔由方位角決定左右，高/低檔直接對應 high/low
            direction = (
                "high" if tier == "high"
                else "low" if tier == "low"
                else ("left" if angle_deg < 0 else "right")
            )
        else:
            tier = TIER_FOR_DIR[direction]

        angle = self._angle_for(direction, angle_deg)

        z = Zombie(
            id=self._next_id,
            direction=direction,
            tier=tier,
            angle=angle,
            duration=float(duration) if duration else self._rng.uniform(4.2, 7.0),
            palette=self._next_id % len(PALETTES),
            anim=self._rng.uniform(0.0, math.tau),
            lean=self._rng.uniform(-1.0, 1.0),
            hunch=self._rng.uniform(0.0, 1.0),
            ragged=self._rng.random(),
        )
        self._next_id += 1
        self.zombies.append(z)
        return z

    def _next_spawn_gap(self) -> float:
        lo, hi = float(self.spawn_min), float(self.spawn_max)
        return self._rng.uniform(lo, hi)

    # ---------------------------------------------------------------- 每幀
    def update(self, dt: float) -> List[str]:
        """推進 dt 秒；回傳「本幀對玩家發動」嘅攻擊方向 list。"""
        try:
            dt = float(dt)
        except (TypeError, ValueError):
            return []
        if dt <= 0.0 or self.game_over:
            return []

        self.elapsed += dt
        attacks: List[str] = []

        # 生成
        self._spawn_timer -= dt
        while self._spawn_timer <= 0.0 and not self.game_over:
            if self.spawn() is None:
                self._spawn_timer = 0.25   # 滿員：等一等再試
                break
            self._spawn_timer += self._next_spawn_gap()

        # 移動 / 攻擊 / 退場
        for z in list(self.zombies):
            z.anim += dt
            if z.flash > 0.0:
                z.flash = max(0.0, z.flash - dt)

            if z.dying > 0.0:                      # 中槍殘影：白閃完先消失
                z.dying = max(0.0, z.dying - dt)
                if z.dying <= 0.0:
                    self.zombies.remove(z)
                continue

            if z.state == "walking":
                z.t = min(1.0, z.t + dt / max(0.25, z.duration))
                if z.t >= 1.0:
                    z.state = "attack"
                    z.attack_timer = ATTACK_LUNGE
                    attacks.append(z.direction)
            else:
                z.attack_timer -= dt
                if z.attack_timer <= 0.0:
                    self.zombies.remove(z)

        # 命中特效（火花 / 碎片粒子）
        for f in list(self._fx):
            f["t"] += dt
            if f["t"] >= f["life"]:
                self._fx.remove(f)
                continue
            for p in f.get("parts", ()):           # type: ignore[union-attr]
                p["x"] += p["vx"] * dt
                p["y"] += p["vy"] * dt
                p["vy"] += p.get("g", 900.0) * dt   # 重力
                p["vx"] *= (1.0 - min(0.9, 2.6 * dt))   # 空氣阻力

        return attacks

    # ---------------------------------------------------------------- 幾何
    def _metrics(self, z: Zombie) -> Dict[str, object]:
        """由 (angle, t, tier) 投影出螢幕像素：位置、身高、頭框、軀幹框。

        畫圖同 hit_test 共用，保證「見到嘅頭」就係「打得到嘅頭」。
        額外回傳 lean/hunch 等繪圖用嘅量，但 head_rect / torso_rect 嘅
        格式同舊版完全一樣（只係 head_r 由 0.085 → 0.105 放大、準心放寬）。
        """
        w, h = float(self.w), float(self.h)
        prog = _clamp(z.t, 0.0, 1.0)

        boom = ATTACK_BOOM if z.state == "attack" else 1.0     # 埋身時撲前少少
        body = self.body_unit * z.scale * boom

        # 方位角 → 畫面橫向比例（±60° 對應 ±1）
        fx = math.tan(math.radians(z.angle)) / math.tan(math.radians(60.0))
        x = w * 0.5 + fx * (w * 0.42) * (0.10 + 0.90 * prog)
        # 步態搖晃：左右擺 + 上下起伏（連續，唔會跳格）
        sway = math.sin(z.anim * 5.0 + z.id * 1.7)
        bob = math.sin(z.anim * 10.0 + z.id * 0.9)
        x += sway * 0.016 * body
        x = _clamp(x, -body, w + body)

        feet_y = h * (0.55 + 0.27 * prog) + TIER_DY.get(z.tier, 0.0) * h
        feet_y += bob * 0.006 * body                     # 走路一高一低

        # 佝僂歪斜：每隻喪屍唔同角度／彎腰程度（攻擊時壓得更低更前）
        lean = float(z.lean) * (0.045 if z.state != "attack" else 0.062)
        hunch = 0.35 + 0.65 * float(z.hunch)
        if z.state == "attack":
            hunch = min(1.0, hunch * 1.15)
        lean_px = lean * body

        head_r = HEAD_R_RATIO * body
        # 頭唔再企正中央：隨 lean 側傾、隨 hunch 前傾下沉
        head_cx = x + lean_px - sway * 0.010 * body
        head_cy = feet_y - (0.888 - 0.052 * hunch) * body
        head_rect = _rect(head_cx - head_r, head_cy - head_r, 2 * head_r, 2 * head_r)

        # 軀幹框：頂部隨佝僂左右傾（斜肩），仍然同 get_torso_rect 一致
        torso_top = feet_y - (0.798 - 0.034 * hunch) * body
        torso_cx = x + lean_px * 0.75
        torso_half = TORSO_HALF_W * body
        torso_rect = _rect(torso_cx - torso_half, torso_top, 2 * torso_half, TORSO_H * body)

        return {
            "x": x,
            "feet": feet_y,
            "body": body,
            "head_c": (head_cx, head_cy),
            "head_r": head_r,
            "head_rect": head_rect,
            "torso_rect": torso_rect,
            "torso_cx": torso_cx,
            "torso_top": torso_top,
            "lean": lean_px,
            "hunch": hunch,
            "sway": sway,
            "bob": bob,
            "depth": z.depth,
            "prog": prog,
        }

    def get_head_rect(self, z: Zombie) -> Tuple[float, float, float, float]:
        """頭框（螢幕像素，x0, y0, x1, y1）。"""
        return self._metrics(z)["head_rect"]  # type: ignore[return-value]

    def get_torso_rect(self, z: Zombie) -> Tuple[float, float, float, float]:
        """軀幹框（螢幕像素，x0, y0, x1, y1）。"""
        return self._metrics(z)["torso_rect"]  # type: ignore[return-value]

    def aim_at_head(self, z: Zombie) -> Tuple[float, float]:
        """自動瞄準用：回傳呢隻喪屍頭框中心。"""
        cx, cy = self._metrics(z)["head_c"]  # type: ignore[misc]
        return float(cx), float(cy)

    # ---------------------------------------------------------------- 輔助瞄準
    def assist_aim(
        self, aim_x: float, aim_y: float, snap_px: float = ASSIST_SNAP
    ) -> Tuple[float, float]:
        """軟輔助瞄準：準星靠近某隻喪屍嘅頭心／胸心（<= snap_px）就向佢拉近約 45%。

        - 只會幫手「貼近」，唔會自動判斷爆頭：要爆頭仍然要自己瞄頭（頭心吸引力優先）。
        - 冇目標（或者超晒範圍）就原樣回傳，唔會亂扯準星。
        - 回傳永遠係 (float, float)，可以照樣餵返 hit_test()。
        """
        try:
            ax, ay = float(aim_x), float(aim_y)
            snap = float(snap_px)
        except (TypeError, ValueError):
            return float(aim_x), float(aim_y)  # type: ignore[arg-type]

        if snap <= 0.0 or not self.zombies:
            return ax, ay

        best: Optional[Tuple[float, Tuple[float, float]]] = None   # (dist, 目標點)
        for z in self.zombies:
            if z.dying > 0.0:
                continue
            m = self._metrics(z)
            head = (float(m["head_c"][0]), float(m["head_c"][1]))     # type: ignore[index]
            tr = m["torso_rect"]                                      # type: ignore[assignment]
            chest = ((float(tr[0]) + float(tr[2])) * 0.5,             # type: ignore[index]
                     (float(tr[1]) + float(tr[3])) * 0.5)             # type: ignore[index]
            for pt, scale_bonus in ((head, 0.0), (chest, 6.0)):
                d = math.hypot(pt[0] - ax, pt[1] - ay) - scale_bonus * z.scale
                if d <= snap and (best is None or d < best[0]):
                    best = (d, pt)

        if best is None:
            return ax, ay

        tx, ty = best[1]
        return (
            round(ax + (tx - ax) * ASSIST_PULL, 3),
            round(ay + (ty - ay) * ASSIST_PULL, 3),
        )

    # ---------------------------------------------------------------- 命中
    def hit_test(self, aim_x: float, aim_y: float) -> Dict[str, object]:
        """準心（當一個 2*aim_radius 嘅軟框）同螢幕上嘅頭框/軀幹框做重疊。

        優先權：任何一隻「頭」中 → 爆頭（2 倍分）；否則最近（scale 最大）嘅軀幹中。
        一槍一隻，擊中即加分並轉做「中槍殘影」（死亡保留 DEATH_LINGER 秒）。
        MISS 回 id = -1。aim_radius 已由 10 放寬到 18，頭半徑亦放大，好打中啲。
        """
        r = float(self.aim_radius)
        aim = (float(aim_x) - r, float(aim_y) - r, float(aim_x) + r, float(aim_y) + r)

        heads: List[Zombie] = []
        bodies: List[Zombie] = []
        for z in self.zombies:
            if z.dying > 0.0 or (z.state != "walking" and z.state != "attack"):
                continue
            m = self._metrics(z)
            if _overlap(aim, m["head_rect"]):      # type: ignore[arg-type]
                heads.append(z)
            elif _overlap(aim, m["torso_rect"]):   # type: ignore[arg-type]
                bodies.append(z)

        if heads:
            target, headshot = max(heads, key=lambda z: z.scale), True
        elif bodies:
            target, headshot = max(bodies, key=lambda z: z.scale), False
        else:
            return {"hit": False, "headshot": False, "id": -1}

        points = self.score_head if headshot else self.score_body
        self.score += points
        self.kills += 1
        if headshot:
            self.headshots += 1

        self._spawn_hit_fx(target, float(aim_x), float(aim_y), headshot)

        # 唔即刻移除：留低白閃殘影，動畫上睇得見「中咗」
        target.dying = DEATH_LINGER
        target.flash = HIT_FLASH
        target.state = "dead"
        return {"hit": True, "headshot": headshot, "id": target.id}

    def _spawn_hit_fx(self, z: Zombie, ax: float, ay: float, headshot: bool) -> None:
        """打擊感：火花 + 碎片粒子（爆頭金紅、軀幹紅白），帶重力同阻力。"""
        rng = self._rng
        n = 16 if headshot else 12
        parts: List[Dict[str, float]] = []
        for i in range(n):
            ang = rng.uniform(0.0, math.tau)
            spd = rng.uniform(120.0, 520.0) * (1.25 if headshot else 1.0)
            parts.append({
                "x": ax,
                "y": ay,
                "vx": math.cos(ang) * spd,
                "vy": math.sin(ang) * spd - rng.uniform(60.0, 220.0),
                "g": rng.uniform(700.0, 1300.0),
                "r": rng.uniform(1.6, 4.4) * (1.2 if headshot else 1.0),
                "c": float(i % 4),
            })
        self._fx.append({
            "x": float(ax),
            "y": float(ay),
            "t": 0.0,
            "life": FX_LIFE,
            "headshot": 1.0 if headshot else 0.0,
            "parts": parts,       # type: ignore[dict-item]
        })

    # ---------------------------------------------------------------- 受擊
    def apply_attack(self, direction: str, dodge_state: str) -> bool:
        """玩家被攻擊時呼叫。

        規則：left→left、right→right、high→duck、low→duck = 安全（唔扣血，True）。
        其餘（包括 dodge_state="none"）= 中招，hp -attack_damage，False。
        """
        direction = str(direction).lower()
        dodge_state = str(dodge_state).lower()

        if direction not in DODGE_RULE:
            return True  # 未知方向：唔懲罰玩家
        if is_safe_attack(direction, dodge_state):
            self.dodged += 1
            return True

        self.hp = max(0, self.hp - int(self.attack_damage))
        self.hits_taken += 1
        if self.hp <= 0:
            self.game_over = True
        return False

    # ---------------------------------------------------------------- 狀態
    def get_state(self) -> Dict[str, object]:
        """俾 HUD / main loop 用。incoming 係逼近中嘅喪屍（遠→近排序）。

        `eta` = 仲有幾多秒就打到埋身（秒）。`t` 係 0..1 進度，兩者都係單調，
        但 eta 直接答到「仲有幾久」呢個問題，main.py 嘅閃避承諾要用。
        """
        incoming = []
        for z in sorted(self.zombies, key=lambda z: z.scale):
            m = self._metrics(z)
            dur = max(0.25, float(z.duration))
            incoming.append({
                "id": int(z.id),
                "direction": z.direction,
                "scale": round(float(z.scale), 4),
                "height": z.tier,
                "t": round(float(z.t), 4),
                # 仲有幾多秒到 1.0（attack）。已 attacking 就 0。
                "eta": round(max(0.0, (1.0 - float(z.t)) * dur), 3),
                "x": round(float(m["x"]), 1),      # type: ignore[arg-type]
                "y": round(float(m["head_c"][1]), 1),  # type: ignore[index]
                "attacking": z.state == "attack",
            })
        return {
            "hp": int(self.hp),
            "score": int(self.score),
            "wave": int(self.wave),
            "incoming": incoming,
        }

    # ---------------------------------------------------------------- 繪圖
    def draw(self, surface) -> None:
        """純 pygame 向量繪圖（冇外部圖片）：佝僂體態、爛衫剪影、發光眼窩、
        裂口尖牙、帶爪雙手、遠近霧化。遠嘅先畫，近嘅後畫（覆蓋正確）。"""
        if pygame is None:  # pragma: no cover
            raise RuntimeError("draw() 需要 pygame")
        for z in sorted(self.zombies, key=lambda z: z.scale):
            self._draw_zombie(surface, z)
        self._draw_fx(surface)

    # ---------------------------------------------------------------- 特效繪圖
    def _draw_fx(self, surface) -> None:
        """打擊感：衝擊環 + 金紅火花（爆頭）／紅白火花（軀幹）+ 碎片。"""
        assert pygame is not None
        for f in self._fx:
            k = _clamp(f["t"] / max(1e-6, f["life"]), 0.0, 1.0)
            head = f["headshot"] > 0.5
            cx, cy = int(f["x"]), int(f["y"])
            colors = SPARK_HEAD if head else SPARK_BODY

            # 衝擊環：快速擴散、變幼、淡出
            ring_r = int(8 + (46 if head else 34) * k)
            ring_w = max(1, int(5 * (1.0 - k)))
            ring_c = _lerp_color(colors[1], FX_BG, 0.35 + 0.6 * k)
            pygame.draw.circle(surface, ring_c, (cx, cy), ring_r, ring_w)

            # 中心閃光核
            core = max(1, int((10 if head else 8) * (1.0 - k)))
            pygame.draw.circle(surface, _lerp_color(colors[0], FX_BG, 0.55 * k), (cx, cy), core)

            # 火花粒子 + 碎片
            for p in f.get("parts", ()):      # type: ignore[union-attr]
                px, py = int(p["x"]), int(p["y"])
                fade = _clamp(1.0 - k, 0.0, 1.0)
                c = colors[int(p["c"]) % len(colors)]
                c = _lerp_color(c, FX_BG, 1.0 - fade)
                rad = max(1, int(p["r"] * (0.5 + 0.9 * fade)))
                pygame.draw.circle(surface, c, (px, py), rad)
                if rad > 1 and k < 0.5:       # 高速火花拖尾
                    pygame.draw.line(
                        surface, c, (px, py),
                        (int(px - p["vx"] * 0.012), int(py - p["vy"] * 0.012)),
                        max(1, rad // 2),
                    )

    # ---------------------------------------------------------------- 喪屍繪圖
    def _draw_zombie(self, surface, z: Zombie) -> None:
        """畫一隻喪屍。全部坐標由 _metrics() 出，同命中框同源。"""
        assert pygame is not None
        m = self._metrics(z)
        bp = float(m["body"])                     # type: ignore[arg-type]  身高 px
        x0 = float(m["x"])                        # type: ignore[arg-type]  身軀中心
        feet = float(m["feet"])                   # type: ignore[arg-type]
        head_cx, head_cy = float(m["head_c"][0]), float(m["head_c"][1])   # type: ignore[index]
        hr = float(m["head_r"])                   # type: ignore[arg-type]
        lean_px = float(m["lean"])                # type: ignore[arg-type]
        hunch = float(m["hunch"])                 # type: ignore[arg-type]
        sway = float(m["sway"])                   # type: ignore[arg-type]
        prog = float(m["prog"])                   # type: ignore[arg-type]
        depth = float(m["depth"])                 # type: ignore[arg-type]
        tcx = float(m["torso_cx"])                # type: ignore[arg-type]
        ttop = float(m["torso_top"])              # type: ignore[arg-type]

        pal = PALETTES[z.palette % len(PALETTES)]
        # 遠處偏暗偏霧 + 中槍白閃：所有顏色都經 sh() 出，成隻一致
        fog = 0.62 * (1.0 - depth) ** 1.35
        flash_k = _clamp(z.flash / HIT_FLASH, 0.0, 1.0) * 0.55 if z.flash > 0.0 else 0.0

        def sh(c: Sequence[int]) -> Tuple[int, int, int]:
            out = _lerp_color(c, FX_BG, fog)
            return _lerp_color(out, (255, 255, 255), flash_k) if flash_k > 0.0 else out

        skin = sh(pal["skin"])
        shirt = sh(pal["shirt"])
        shirt_dk = sh(_shade(pal["shirt"], 0.72))
        pants = sh(pal["pants"])
        hair = sh(pal["hair"])
        outline = sh(OUTLINE)
        blood = sh(BLOOD)

        outline_w = max(1, int(round(bp * 0.010)))
        arm_w = max(2, int(round(bp * 0.040)))
        limb_w = max(3, int(round(bp * 0.068)))
        detail = bp > 74.0          # 遠嘅喪屍畫少啲細節（保 30 FPS、亦自然似遠景）
        dying_k = _clamp(z.dying / max(1e-6, DEATH_LINGER), 0.0, 1.0)
        feet_d = feet + dying_k * 0.05 * bp          # 中槍後微微沉落

        def P(xf: float, yf: float) -> Tuple[int, int]:
            """(body 中心比例, 由腳底向上比例) → 螢幕像素。"""
            return (int(round(x0 + xf * bp)), int(round(feet_d - yf * bp)))

        # --- 地面影子 ------------------------------------------------------
        sh_w = max(10, int(bp * 0.52))
        sh_h = max(5, int(bp * 0.13))
        shadow = pygame.Surface((sh_w, sh_h), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, int(104 - 44 * fog)), shadow.get_rect())
        surface.blit(shadow, (int(tcx - sh_w / 2), int(feet - sh_h * 0.45)))

        # --- 危險提示：腳下地面紅環（唔擋住喪屍本身）----------------------
        if z.dying <= 0.0 and (z.threatened or prog > ATTACK_WARN_PROG):
            pulse = 0.5 + 0.5 * math.sin(z.anim * 11.0)
            warn_c = _lerp_color((236, 48, 44), (120, 10, 10), 0.30 * pulse)
            gr_w = max(8, int(bp * (0.255 + 0.035 * pulse)))
            gr_h = max(3, int(bp * 0.072))
            gx, gy = int(tcx), int(feet - 0.01 * bp)
            pygame.draw.ellipse(surface, warn_c,
                                pygame.Rect(gx - gr_w, gy - gr_h, gr_w * 2, gr_h * 2),
                                max(1, int(bp * 0.009)))
            pygame.draw.ellipse(surface, _lerp_color(warn_c, FX_BG, 0.5),
                                pygame.Rect(int(gx - gr_w * 0.66), int(gy - gr_h * 0.66),
                                            int(gr_w * 1.32), int(gr_h * 1.32)),
                                max(1, int(bp * 0.006)))

        # --- 腿：大腿 + 小腿（有關節、有腳掌）-----------------------------
        stride = math.sin(z.anim * 6.0) * (0.058 if z.state == "walking" else 0.016)
        hip_y = feet_d - 0.450 * bp
        knee_y = feet_d - 0.250 * bp
        for side in (-1, 1):
            s = stride * side
            hip_pt = (tcx + side * 0.068 * bp + lean_px * 0.40, hip_y)
            knee_pt = (tcx + side * 0.078 * bp + lean_px * 0.30 + sway * 0.010 * bp,
                       knee_y + abs(s) * 0.05 * bp)
            ankle_pt = (tcx + side * 0.080 * bp + lean_px * 0.18 + s * bp,
                        feet_d - 0.028 * bp)
            thigh_d = (int(hip_pt[0]), int(hip_pt[1]))
            knee_d = (int(knee_pt[0]), int(knee_pt[1]))
            ankle_d = (int(ankle_pt[0]), int(ankle_pt[1]))
            # 外輪廓（深色粗線）→ 填色粗線，做出漫畫粗邊
            pygame.draw.line(surface, outline, thigh_d, knee_d, limb_w + 2 * outline_w)
            pygame.draw.line(surface, outline, knee_d, ankle_d,
                             max(3, int(limb_w * 0.74)) + 2 * outline_w)
            pygame.draw.line(surface, pants, thigh_d, knee_d, limb_w)
            pygame.draw.line(surface, sh(_shade(pal['pants'], 0.84)), knee_d, ankle_d,
                             max(3, int(limb_w * 0.74)))
            # 膝蓋：同褲色嘅關節（加一條深色短線做皺褶）
            pygame.draw.circle(surface, pants, knee_d, max(2, int(bp * 0.038)))
            pygame.draw.line(surface, outline,
                             (knee_d[0] - int(0.020 * bp), knee_d[1]),
                             (knee_d[0] + int(0.020 * bp), knee_d[1]),
                             max(1, int(bp * 0.008)))
            # 腳掌（略向前）
            foot_w = max(4, int(bp * 0.085))
            foot_h = max(3, int(bp * 0.030))
            pygame.draw.ellipse(
                surface, sh((34, 34, 38)),
                pygame.Rect(int(ankle_pt[0] - foot_w * 0.42),
                            int(ankle_pt[1] - foot_h * 0.35),
                            foot_w + int(abs(s) * bp * 0.4), foot_h),
            )

        # --- 後臂（先畫，畀軀幹遮住一部份，做出厚度）----------------------
        back = -1 if lean_px <= 0 else 1
        claw_dark = sh(_shade((226, 220, 200), 0.80))
        norm_claw = sh((226, 220, 200))
        self._draw_arm(surface, z, back, bp, P, sh(_shade(pal["skin"], 0.80)),
                       sh(_shade(pal["shirt"], 0.80)), sh(_shade(OUTLINE, 0.80)),
                       claw_dark, arm_w, detail)

        # --- 軀幹：爛衫剪影（肩窄腰細 + 鋸齒下襬）-------------------------
        sh_half = bp * 0.142          # 肩半闊（比命中框窄少少，睇落自然）
        waist_half = bp * 0.086       # 腰收窄，做出倒三角剪影
        hem_y = hip_y + 0.048 * bp
        top_y = int(ttop)
        lean_s = lean_px
        poly: List[Tuple[int, int]] = [
            (int(tcx - sh_half + lean_s * 0.20), top_y + int(0.020 * bp)),   # 左肩
            (int(tcx - sh_half * 0.93 + lean_s * 0.35), top_y + int(0.085 * bp)),
            (int(tcx - waist_half * 1.02 + lean_s * 0.75), int(hem_y - 0.075 * bp)),
            (int(tcx - waist_half + lean_s * 0.90), int(hem_y)),
        ]
        hem_n = 5 if detail else 4
        jag = (0.020 + 0.032 * z.ragged) * bp * (1.0 if detail else 0.6)
        for i in range(hem_n):
            fr = (i + 0.5) / hem_n
            poly.append((int(tcx - waist_half + 2.0 * waist_half * fr + lean_s * 0.90),
                         int(hem_y + (jag if i % 2 == 0 else -jag * 0.45))))
        poly += [
            (int(tcx + waist_half + lean_s * 0.90), int(hem_y)),
            (int(tcx + waist_half * 1.02 + lean_s * 0.75), int(hem_y - 0.075 * bp)),
            (int(tcx + sh_half * 0.93 + lean_s * 0.35), top_y + int(0.085 * bp)),
            (int(tcx + sh_half + lean_s * 0.20), top_y + int(0.020 * bp)),
        ]
        pygame.draw.polygon(surface, shirt, poly)
        pygame.draw.polygon(surface, outline, poly, outline_w)

        # 駝峰：肩背後嘅隆起（佝僂感，跟 lean 側傾）
        hump_cx = int(tcx + lean_s * 1.35)
        hump_cy = int(top_y + 0.035 * bp)
        hump_r = max(4, int(bp * (0.075 + 0.030 * z.hunch)))
        pygame.draw.circle(surface, outline, (hump_cx, hump_cy), hump_r + outline_w)
        pygame.draw.circle(surface, shirt, (hump_cx, hump_cy), hump_r)
        pygame.draw.arc(surface, shirt_dk,
                        pygame.Rect(hump_cx - hump_r, hump_cy - hump_r, hump_r * 2, hump_r * 2),
                        3.6, 5.8, max(1, int(bp * 0.014)))

        # 肩膊：衫色圓弧補足肩膀（唔畫深色外環，否則似護肩盔甲）
        cap_r = max(2, int(bp * 0.052))
        for side in (-1, 1):
            cx_ = int(tcx + side * sh_half * 0.86 + lean_s * 0.20)
            cy_ = int(top_y + 0.030 * bp)
            pygame.draw.circle(surface, shirt, (cx_, cy_), cap_r)

        # 衫嘅陰影邊（右側暗，做出立體感）
        pygame.draw.line(surface, shirt_dk,
                         (int(tcx + sh_half * 0.85 + lean_s * 0.30), top_y + int(0.10 * bp)),
                         (int(tcx + waist_half * 0.92 + lean_s * 0.82), int(hem_y - 0.06 * bp)),
                         max(2, int(bp * 0.030)))


        if detail:
            # 破洞 + 肋骨 + 內臟陰影
            hole_c = sh((16, 18, 22))
            pygame.draw.ellipse(
                surface, hole_c,
                pygame.Rect(int(tcx + 0.012 * bp), int(top_y + 0.115 * bp),
                            max(4, int(0.105 * bp)), max(4, int(0.135 * bp))))
            pygame.draw.circle(surface, sh((58, 30, 30)),
                               (int(tcx + 0.062 * bp), int(top_y + 0.185 * bp)),
                               max(2, int(0.030 * bp)))
            rib_c = sh((206, 196, 176))
            for i in range(3):
                ry = top_y + (0.135 + 0.038 * i) * bp
                pygame.draw.arc(
                    surface, rib_c,
                    pygame.Rect(int(tcx + 0.008 * bp), int(ry),
                                max(6, int(0.100 * bp)), max(4, int(0.036 * bp))),
                    0.22, math.pi - 0.22, max(1, int(bp * 0.007)))
            # 衫腳撕裂口
            pygame.draw.line(surface, sh((12, 14, 16)),
                             (int(tcx - 0.070 * bp), int(hem_y - 0.085 * bp)),
                             (int(tcx - 0.092 * bp), int(hem_y - 0.010 * bp)),
                             max(1, int(bp * 0.009)))
            # 血漬 + 向下流嘅血痕
            for bx, by, br in ((0.020, 0.100, 0.034), (-0.035, 0.170, 0.024),
                               (0.055, 0.240, 0.017)):
                pygame.draw.circle(surface, blood,
                                   (int(tcx + bx * bp), int(top_y + by * bp)),
                                   max(2, int(br * bp)))
            pygame.draw.line(surface, blood,
                             (int(tcx + 0.024 * bp), int(top_y + 0.140 * bp)),
                             (int(tcx + 0.016 * bp), int(top_y + 0.290 * bp)),
                             max(1, int(0.011 * bp)))
        elif bp > 34.0:
            pygame.draw.circle(surface, blood, (int(tcx + 0.02 * bp), int(top_y + 0.15 * bp)),
                               max(2, int(0.026 * bp)))

        # --- 前臂 ----------------------------------------------------------
        self._draw_arm(surface, z, -back, bp, P, skin, shirt, outline,
                       norm_claw, arm_w, detail)

        # --- 頸（歪）------------------------------------------------------
        pygame.draw.line(
            surface, skin,
            (int(head_cx - lean_px * 0.20), int(head_cy + hr * 0.45)),
            (int(tcx + lean_px * 0.40), int(top_y + 0.020 * bp)),
            max(2, int(bp * 0.048)))

        # --- 頭 ------------------------------------------------------------
        hw = hr * 0.90
        hh = hr * 1.06
        tilt = lean_px * 0.20
        skull = pygame.Rect(int(head_cx - hw + tilt * 0.5), int(head_cy - hh),
                            max(4, int(2 * hw)), max(4, int(2 * hh)))
        pygame.draw.ellipse(surface, skin, skull)
        # 下顎（窄啲，做出骷髏剪影）
        jaw = pygame.Rect(int(head_cx - hw * 0.74 + tilt), int(head_cy + hh * 0.16),
                          max(3, int(hw * 1.48)), max(3, int(hh * 0.66)))
        pygame.draw.ellipse(surface, skin, jaw)
        pygame.draw.ellipse(surface, outline, skull, outline_w)
        # 顴骨陰影 + 太陽穴凹陷
        pygame.draw.arc(surface, sh((92, 104, 84)),
                        pygame.Rect(int(head_cx - hw * 0.80), int(head_cy - hh * 0.10),
                                    max(4, int(hw * 1.60)), max(3, int(hh * 0.70))),
                        3.35, 6.05, max(1, int(bp * 0.008)))
        # 亂髮：頭頂弧 + 兩側翹起
        hair_rect = pygame.Rect(int(head_cx - hw * 1.02 + tilt * 0.5),
                                int(head_cy - hh * 1.05),
                                max(6, int(hw * 2.04)), max(6, int(hh * 1.55)))
        try:
            pygame.draw.arc(surface, hair, hair_rect, 0.15, math.pi - 0.15,
                            max(2, int(hr * 0.42)))
        except Exception:
            pass
        for side in (-1, 1):
            for k2 in (0.0, 1.0):
                bx = int(head_cx - side * hw * (0.55 + 0.30 * k2) + tilt * 0.6)
                by = int(head_cy - hh * (0.86 - 0.22 * k2))
                pygame.draw.line(surface, hair, (bx, by),
                                 (int(bx - side * hw * 0.28), int(by - hh * 0.24)),
                                 max(1, int(hr * 0.17)))

        # 眼窩：深色底 + 紅黃瞳孔光暈
        eye_dx = hr * 0.36
        eye_dy = -hr * 0.14
        for side in (-1, 1):
            ex = int(head_cx + side * eye_dx + tilt * 0.5)
            ey = int(head_cy + eye_dy)
            sock_w = max(3, int(hr * 0.34))
            sock_h = max(3, int(hr * 0.46))
            pygame.draw.ellipse(surface, sh((10, 10, 12)),
                                pygame.Rect(ex - sock_w // 2, ey - sock_h // 2,
                                            sock_w, sock_h))
            if detail:
                for gr, gc in ((0.185, (150, 54, 10)), (0.125, (236, 118, 26)),
                               (0.070, EYE_GLOW)):
                    pygame.draw.circle(surface, sh(gc), (ex, ey), max(1, int(hr * gr)))
                pygame.draw.circle(surface, sh((255, 238, 196)), (ex, ey),
                                   max(1, int(hr * 0.050)))
            else:
                pygame.draw.circle(surface, sh(EYE), (ex, ey), max(1, int(hr * 0.24)))
            pygame.draw.line(surface, sh((14, 14, 16)),
                             (ex - sock_w // 2, ey - sock_h // 2 - 1),
                             (ex + sock_w // 2, ey - sock_h // 2 - 1), 1)

        # 裂口 + 尖牙
        mouth_y = int(head_cy + hr * 0.46)
        mouth_w = max(2, int(hr * 0.52))
        mrect = pygame.Rect(int(head_cx - mouth_w + tilt * 0.7),
                            mouth_y - max(1, int(hr * 0.09)),
                            mouth_w * 2, max(3, int(hr * 0.32)))
        pygame.draw.ellipse(surface, sh((24, 6, 8)), mrect)
        if detail:
            tooth_c = sh((232, 226, 202))
            for i in range(4):
                tx = mrect.left + int(mrect.width * (0.14 + 0.235 * i))
                tw = max(1, int(hr * 0.070))
                pygame.draw.polygon(surface, tooth_c, [
                    (tx, mrect.top + 1), (tx + tw, mrect.top + 1),
                    (tx + tw // 2, mrect.top + max(2, int(hr * 0.15)))])
                pygame.draw.polygon(surface, tooth_c, [
                    (tx, mrect.bottom - 1), (tx + tw, mrect.bottom - 1),
                    (tx + tw // 2, mrect.bottom - max(2, int(hr * 0.13)))])
            pygame.draw.line(surface, blood,
                             (int(head_cx + mouth_w * 0.66), mouth_y),
                             (int(head_cx + mouth_w * 0.66), mouth_y + int(hr * 0.40)),
                             max(1, int(hr * 0.085)))

        # --- 中槍白閃：頭同身一齊閃（幼白邊 + 已提亮嘅填色）--------------
        if z.flash > 0.0:
            k3 = _clamp(z.flash / HIT_FLASH, 0.0, 1.0)
            fw = max(1, int(outline_w * (1.0 + 1.2 * k3)))
            flash_c = _lerp_color((255, 255, 255), FX_BG, 0.35 + 0.5 * (1.0 - k3))
            pygame.draw.ellipse(surface, flash_c, skull, fw)
            pygame.draw.polygon(surface, flash_c, poly, fw)

        # --- 攻擊前撲爪痕（貼住前手，做出揮爪動感）------------------------
        if z.state == "attack" and z.dying <= 0.0:
            _sh, _el, hand = self._arm_points(z, -back)
            hx = int(x0 + hand[0] * bp)
            hy = int(feet_d - hand[1] * bp)
            swipe = (z.anim * 9.0) % 1.0
            thick = max(2, int(bp * 0.014))
            for i in range(3):
                a0 = -0.5 + swipe * 0.6 + i * 0.22
                r_arc = max(6, int(bp * (0.14 + 0.06 * i)))
                rect = pygame.Rect(hx - r_arc, hy - r_arc, r_arc * 2, r_arc * 2)
                try:
                    pygame.draw.arc(surface, _lerp_color((255, 96, 72), FX_BG, 0.15 * i),
                                    rect, a0, a0 + 1.15, thick)
                except Exception:
                    pass

    def _draw_arm(
        self, surface, z: Zombie, side: int, bp: float, P,
        skin, shirt, outline, claw_c, limb_w: int, detail: bool,
    ) -> None:
        """畫一隻手：肩 → 肘 → 前臂 → 手掌 + 三隻帶爪手指（已套好霧化/白閃色）。"""
        assert pygame is not None
        ow = max(1, int(round(bp * 0.010)))     # 外輪廓粗細（同身軀一致）
        shoulder, elbow, hand = self._arm_points(z, side)
        ps = P(shoulder[0], shoulder[1])
        pe = P(elbow[0], elbow[1])
        ph = P(hand[0], hand[1])

        pygame.draw.line(surface, outline, ps, pe, limb_w + 2 * ow)
        pygame.draw.line(surface, outline, pe, ph, max(2, int(limb_w * 0.86)) + 2 * ow)
        pygame.draw.line(surface, skin, ps, pe, limb_w)
        pygame.draw.line(surface, skin, pe, ph, max(2, int(limb_w * 0.86)))
        # 肘關節：同膚色圓 + 幼深色邊（唔用衫色，否則似機械關節）
        pygame.draw.circle(surface, skin, pe, max(2, int(bp * 0.030)))
        pygame.draw.circle(surface, outline, pe, max(2, int(bp * 0.030)), max(1, ow))

        # 手掌
        hand_r = max(3, int(bp * 0.042))
        pygame.draw.circle(surface, outline, ph, hand_r + ow)
        pygame.draw.circle(surface, skin, ph, hand_r)

        # 手指 + 爪
        if bp > 30.0:
            reach = (0.080 if z.state == "attack" else 0.050) * bp
            spread = 0.44 if z.state == "attack" else 0.32
            base = math.atan2(ph[1] - pe[1], ph[0] - pe[0]) if ph != pe else math.pi / 2
            for fi in (-1, 0, 1):
                a = base + fi * spread
                tip = (int(ph[0] + math.cos(a) * reach),
                       int(ph[1] + math.sin(a) * reach))
                pygame.draw.line(surface, outline, ph, tip,
                                 max(2, int(bp * 0.015)) + 2 * ow)
                pygame.draw.line(surface, skin, ph, tip, max(2, int(bp * 0.015)))
                if detail:
                    pygame.draw.circle(surface, claw_c, tip, max(1, int(bp * 0.008)))

    def _arm_points(
        self, z: Zombie, side: int
    ) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        """手臂三個關鍵點（單位：body 比例；x 由中心向外，y 由腳底向上）。

        平常：垂低微曲、隨步態擺動（喪屍拖手感）。
        埋身攻擊時依方向擺姿勢：high 舉手、low 抓低、left/right 向該側伸出。
        """
        s = 1 if side > 0 else -1
        if z.dying > 0.0:                       # 中槍：手軟垂
            return (s * 0.140, 0.700), (s * 0.165, 0.520), (s * 0.150, 0.330)
        shoulder = (s * 0.125, 0.735)
        if z.state == "attack":
            d = z.direction
            if d == "high":
                # 舉手向上抓：上臂外張、前臂向內扣（爪向頭頂合攏），唔似歡呼
                if s > 0:
                    return shoulder, (s * 0.250, 0.895), (s * 0.105, 1.005)
                return shoulder, (s * 0.235, 0.845), (s * 0.080, 0.945)
            if d == "low":
                # 彎腰向下抓：手向斜下伸
                if s > 0:
                    return shoulder, (s * 0.230, 0.500), (s * 0.300, 0.290)
                return shoulder, (s * 0.205, 0.540), (s * 0.265, 0.345)
            hit_side = -1 if d == "left" else 1
            if s == hit_side:  # 攻擊側手臂斜向下揮爪（唔係水平指人）
                return shoulder, (s * 0.300, 0.660), (s * 0.420, 0.505)
            return shoulder, (s * 0.200, 0.610), (s * 0.160, 0.470)

        # 平常：兩手垂低、微微前伸（拖行），加步態擺動
        swing = math.sin(z.anim * 5.0 + (0.0 if s > 0 else math.pi)) * 0.048
        return shoulder, (s * 0.190, 0.590 + swing), (s * 0.170, 0.430 + swing * 1.4)




# ---------------------------------------------------------------------------
# 獨立小示範：python zombies.py
# ---------------------------------------------------------------------------
# 1) 先跑純邏輯驗證（唔使開窗）：遠→近、爆頭、四個方向、閃避規則、狀態格式
# 2) 再（有顯示器時）開一個 1280x720 窗仔自動示範 12 秒；冇顯示器就 headless
#    render + 印進度。加 --headless 強制 headless；--shot DIR 會儲 PNG 方便檢查。

def _logic_demo() -> None:
    print("=" * 74)
    print("【邏輯驗證】ZombieManager — 遠→近 / 爆頭 / 攻擊方向 / 閃避規則")
    print("=" * 74)

    mgr = ZombieManager(1280, 720, seed=7)
    z = mgr.spawn(direction="left", angle_deg=-35)
    assert z is not None
    print("\n① 由遠到近（左邊嚟，duration = %.2fs）" % z.duration)
    print("   t       scale   head框 y 範圍        軀幹框 y 範圍")
    last = 0.0
    for step in range(5):
        m = mgr._metrics(z)
        hr, tr = m["head_rect"], m["torso_rect"]
        print("   %.2f    %.3f   %6.0f–%-6.0f       %6.0f–%-6.0f"
              % (z.t, z.scale, hr[1], hr[3], tr[1], tr[3]))
        assert z.scale > last - 1e-9, "scale 唔可以變細"
        last = z.scale
        mgr.update(z.duration / 5.0)
        if z.state != "walking":
            break
    print("   → scale 由 0.15 線性升到 %.2f，抵達時發動攻擊：%s"
          % (z.scale, z.direction))

    # ② 爆頭 / 軀幹命中
    print("\n② 命中判定（同一隻喪屍，先瞄頭再瞄身）")
    mgr = ZombieManager(1280, 720, seed=3)
    mgr.spawn_min = mgr.spawn_max = 999.0      # 停自動生成，確保唔會有第二隻嚟搶判定
    z = mgr.spawn(angle_deg=10, tier="mid")
    mgr.update(3.2)                     # 推近少少，框夠大先好瞄
    hx, hy = mgr.aim_at_head(z)
    r1 = mgr.hit_test(hx, hy)
    print("   瞄頭 (%.0f, %.0f) → %s" % (hx, hy, r1))
    assert r1["hit"] and r1["headshot"] and r1["id"] == z.id
    print("   得分 += %d（爆頭 2 倍）" % SCORE_HEAD)

    z2 = mgr.spawn(angle_deg=-30, tier="mid")
    mgr.update(3.2)
    mgr.zombies = [z2]                  # 只留目標，避免軟框誤中旁邊嘅頭
    tr = mgr.get_torso_rect(z2)
    tx, ty = (tr[0] + tr[2]) / 2.0, (tr[1] + tr[3]) / 2.0
    r2 = mgr.hit_test(tx, ty)
    print("   瞄身 (%.0f, %.0f) → %s" % (tx, ty, r2))
    assert r2["hit"] and not r2["headshot"] and r2["id"] == z2.id
    miss = mgr.hit_test(-500, -500)
    assert miss == {"hit": False, "headshot": False, "id": -1}
    print("   打空 → %s ；score = %d" % (miss, mgr.score))
    print("   爆頭 %d 分 / 軀幹 %d 分（2 倍）· 準心半徑 %.0f px · 頭半徑 %.3f×body"
          % (SCORE_HEAD, SCORE_BODY, AIM_RADIUS, HEAD_R_RATIO))

    # ②b 軟輔助瞄準 assist_aim
    z3 = mgr.spawn(angle_deg=5, tier="mid")
    mgr.zombies = [z3]
    ax, ay = mgr.aim_at_head(z3)
    near = mgr.assist_aim(ax + 20, ay - 14)
    far = mgr.assist_aim(ax + 400, ay + 300)
    same = mgr.assist_aim(ax, ay)
    print("\n②b assist_aim（snap=%.0f px，拉近 %.0f%%）"
          % (ASSIST_SNAP, ASSIST_PULL * 100))
    print("   準星偏 24px  → %s（原本 (%.0f, %.0f)）"
          % (tuple(round(v, 1) for v in near), ax + 20, ay - 14))
    print("   準星遠離 500px→ %s（原樣唔郁）"
          % (tuple(round(v, 1) for v in far),))
    assert abs(far[0] - (ax + 400)) < 1e-6 and abs(far[1] - (ay + 300)) < 1e-6, \
        "超出範圍唔應該拉"
    d_before = math.hypot((ax + 20) - ax, (ay - 14) - ay)
    d_after = math.hypot(near[0] - ax, near[1] - ay)
    assert d_after < d_before, "assist_aim 應該拉近"
    assert math.hypot(same[0] - ax, same[1] - ay) < 0.01, "正中頭心時唔會偏移"
    print("   → 距離 %.1f px 拉近到 %.1f px；正中頭心時唔會偏移" % (d_before, d_after))

    # ③ 四個攻擊方向 + 閃避規則
    print("\n③ 攻擊方向同閃避判定（hp 由 100 開始）")
    mgr = ZombieManager(1280, 720, seed=11)
    made = {d: mgr.spawn(direction=d) for d in ATTACK_DIRS}
    attacks: List[str] = []
    for _ in range(600):
        attacks += mgr.update(0.03)
        if len(attacks) >= 4:
            break
    print("   update() 回傳嘅攻擊方向：%s" % attacks)
    assert set(attacks) == set(ATTACK_DIRS), "四個方向都要出現一次"
    for d, zz in made.items():
        print("   id=%-2d 方向=%-5s 高度=%-4s 方位角=%+.0f°  scale=%.2f"
              % (zz.id, d, zz.tier, zz.angle, zz.scale))

    mgr = ZombieManager(1280, 720, seed=5)
    rows = [
        ("left", "left", True), ("left", "none", False), ("left", "duck", False),
        ("right", "right", True), ("right", "left", False),
        ("high", "duck", True), ("high", "lean", False), ("high", "none", False),
        # low：側身（left/right/lean）同蹲低都要閃得到。
        # 體感側身出嘅 state 係 left/right，唔係 lean，所以兩者都要收。
        ("low", "lean", True), ("low", "duck", True),
        ("low", "left", True), ("low", "right", True), ("low", "none", False),
    ]
    print("\n   %-6s %-6s %-8s %s" % ("方向", "閃避", "安全?", "HP"))
    for direction, dodge, expect_safe in rows:
        before = mgr.hp
        safe = mgr.apply_attack(direction, dodge)
        ok = "✓" if safe == expect_safe else "✗"
        print("   %s%-5s %-6s %-8s %d" % (ok, direction, dodge, safe, mgr.hp))
        assert safe is expect_safe, "%s + %s 判定錯" % (direction, dodge)
        assert mgr.hp == before - (0 if safe else ATTACK_DAMAGE)
    print("   → 最後 hp = %d，安全 %d 次，中招 %d 次" % (mgr.hp, mgr.dodged, mgr.hits_taken))
    fails = sum(1 for _, _, exp in rows if not exp)
    assert mgr.hp == 100 - fails * ATTACK_DAMAGE, (mgr.hp, fails)
    assert mgr.dodged == len(rows) - fails and mgr.hits_taken == fails

    # ④ get_state
    print("\n④ get_state()")
    st = mgr.get_state()
    assert set(st) == {"hp", "score", "wave", "incoming"}
    for item in st["incoming"]:
        assert {"id", "direction", "scale", "height"} <= set(item)
    print("   %s" % st)
    print("\n【邏輯驗證全部通過】\n")


def _autopilot(mgr: ZombieManager, surface, font, live: bool, t_end: float, shot_dir=None,
               shots_at=()) -> None:
    """示範用自動玩家：瞄最近嗰隻嘅頭、每 0.4 秒開一槍、隨機閃避。"""
    assert pygame is not None
    clock = pygame.time.Clock() if live else None
    shoot_cd = 0.0
    saved = 0
    elapsed = 0.0
    log_every = 1.0
    next_log = 1.0

    while elapsed < t_end and not mgr.game_over:
        dt = 1.0 / 30.0
        if live and clock is not None:
            clock.tick(30)

        attacks = mgr.update(dt)
        elapsed += dt

        # 有攻擊 → 用啱嘅閃避（隨機 15% 失手，睇下扣血）
        for direction in attacks:
            good = DODGE_RULE[direction][0]
            if mgr._rng.random() < 0.15:
                good = "none"
            safe = mgr.apply_attack(direction, good)
            print("   ⚠ 攻擊 %-5s → 閃避 %-5s → %s (hp=%d)"
                  % (direction, good, "安全" if safe else "中招 -%d" % ATTACK_DAMAGE, mgr.hp))

        # 自動射擊：瞄最大 scale（最近）嘅喪屍頭；太遠嘅唔射，等佢行近先見到「遠→近」
        shoot_cd -= dt
        if shoot_cd <= 0.0 and mgr.zombies:
            # 只喺「中距離窗口」開槍：太遠唔射（睇到遠→近），太近就留返俾佢撲過嚟
            # （示範 update() 回傳嘅攻擊方向 + apply_attack 閃避判定）
            shootable = sorted(
                (z for z in mgr.zombies if z.state == "walking" and 0.55 <= z.t <= 0.66),
                key=lambda z: z.scale,
            )
            # 有兩隻以上時，刻意放最近嗰隻埋身，等示範入面一定見到攻擊 + 閃避
            if len(shootable) >= 2:
                shootable = shootable[:-1]
            target = shootable[-1] if shootable else None
            if target is not None and target.scale >= 0.72:
                ax, ay = mgr.aim_at_head(target)
                # 10% 打失（故意偏離 60px，示範 MISS），另外 20% 打身
                if mgr._rng.random() < 0.10:
                    mgr.hit_test(ax + 80, ay + 40)
                elif mgr._rng.random() < 0.20:
                    tr = mgr.get_torso_rect(target)
                    mgr.hit_test((tr[0] + tr[2]) / 2.0, (tr[1] + tr[3]) / 2.0)
                else:
                    res = mgr.hit_test(ax, ay)
                    if res["hit"]:
                        print("   🔫 %s id=%s  score=%d"
                              % ("爆頭" if res["headshot"] else "命中", res["id"], mgr.score))
                shoot_cd = 0.45
            else:
                shoot_cd = 0.1

        surface.fill((22, 26, 32))
        surf_w, surf_h = surface.get_size()
        pygame.draw.rect(surface, (30, 34, 42), pygame.Rect(0, int(surf_h * 0.52), surf_w, surf_h))
        pygame.draw.line(surface, (44, 50, 60), (0, int(surf_h * 0.52)), (surf_w, int(surf_h * 0.52)), 2)
        mgr.draw(surface)

        # 自製簡 HUD（唔用 hud.py，避免同其他 agent 撞）
        if font is not None:
            st = mgr.get_state()
            lines = [
                "HP %3d   SCORE %5d   WAVE %d   ALIVE %d" % (st["hp"], st["score"], st["wave"], mgr.alive),
                "incoming: " + ", ".join(
                    "%s(%.2f,%s)" % (i["direction"], i["scale"], i["height"]) for i in st["incoming"][-5:]
                ),
            ]
            for k, text in enumerate(lines):
                surf = font.render(text, True, (220, 230, 240))
                surface.blit(surf, (12, 10 + k * 20))

        if live:
            pygame.display.flip()
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (
                    e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)
                ):
                    print("   （使用者關窗／按鍵，提早結束）")
                    return
        if shot_dir and saved < len(shots_at) and elapsed >= shots_at[saved]:
            path = "%s\\demo_%d.png" % (shot_dir, saved)
            pygame.image.save(surface, path)
            print("   📸 儲咗 %s" % path)
            saved += 1
        if elapsed >= next_log:
            st = mgr.get_state()
            print("   t=%4.1fs hp=%3d score=%4d alive=%d 最近 scale=%.2f"
                  % (elapsed, st["hp"], st["score"], mgr.alive,
                     max([z.scale for z in mgr.zombies], default=0.0)))
            next_log += log_every


def _visual_demo(headless: bool, shot_dir: Optional[str]) -> None:
    if pygame is None:
        print("（未裝 pygame：跳過畫面示範。pip install pygame 後再跑）")
        return

    import os

    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    pygame.display.init()
    mode = "headless" if headless else "window"
    try:
        screen = pygame.display.set_mode((1280, 720))
        pygame.display.set_caption("zombies.py demo — 遠→近 / 爆頭 / 攻擊方向")
    except pygame.error as exc:
        print("（開唔到畫面：%s → 改用 headless）" % exc)
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        screen = pygame.display.set_mode((1280, 720))
        headless = True
        mode = "headless(fallback)"

    font = None
    try:
        pygame.font.init()
        font = pygame.font.Font(None, 22)
    except Exception:
        pass

    print("=" * 74)
    print("【畫面示範】%s 1280x720 · 30 FPS · 自動瞄準/射擊/閃避 · %.1f 秒"
          % (mode, 12.0 if not headless else 7.5))
    print("=" * 74)

    mgr = ZombieManager(1280, 720, seed=2026)
    # 預先擺幾隻唔同距離/高度（duration 調短，令示範期內真係行到埋嚟攻擊）
    mgr.spawn(direction="high", angle_deg=-25, duration=5.0)
    far = mgr.spawn(direction="low", angle_deg=30, duration=4.2)
    if far is not None:
        far.t = 0.15
    mid = mgr.spawn(direction="left", angle_deg=-45, duration=3.4)
    if mid is not None:
        mid.t = 0.45
    # 一隻已經貼身、唔會俾自動瞄準殺到（t > 0.66 窗口外）→ 保證示範見到攻擊 + 閃避
    near = mgr.spawn(direction="right", angle_deg=35, duration=3.0)
    if near is not None:
        near.t = 0.70

    demo_len = 12.0 if not headless else 7.5
    shots_at = (0.8, 2.6, 4.4, 6.2) if shot_dir else ()
    _autopilot(mgr, screen, font, live=not headless,
               t_end=demo_len, shot_dir=shot_dir, shots_at=shots_at)
    st = mgr.get_state()
    print("\n【畫面示範完】hp=%d score=%d wave=%d 爆頭=%d 擊殺=%d"
          % (st["hp"], st["score"], st["wave"], mgr.headshots, mgr.kills))
    pygame.display.quit()
    pygame.font.quit()


def main(argv: Optional[Sequence[str]] = None) -> int:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    headless = "--headless" in args or "-H" in args
    shot_dir = None
    if "--shot" in args:
        i = args.index("--shot")
        if i + 1 < len(args):
            shot_dir = args[i + 1].rstrip("\\")

    _logic_demo()
    _visual_demo(headless=headless or shot_dir is not None, shot_dir=shot_dir)
    print("提示：可獨立 import 使用 ——")
    print("   from zombies import ZombieManager")
    print("   zm = ZombieManager(1280, 720)")
    print("   attacks = zm.update(dt)            # ['left', ...]")
    print("   safe = zm.apply_attack(d, dodge)   # True = 閃到")
    print("   print(zm.hit_test(x, y))           # 瞄準點 → {'hit','headshot','id'}")
    print("   zm.draw(surface)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
