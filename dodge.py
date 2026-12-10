# -*- coding: utf-8 -*-
"""dodge.py - 上半身閃避偵測模組（MediaPipe Pose Landmarker, VIDEO 模式）

只負責「偵測玩家上半身做咩動作」，唔會開 webcam、唔會 init pygame.display、
唔會寫 main loop。被 main.py / zombies.py 呼叫。

公開 API
--------
    dodge = DodgeDetector()                 # 載入 pose_landmarker_lite.task (VIDEO)
    dodge.detect(rgb_frame, ts_ms)          # 可選：RGB frame -> pose landmarks（已轉好）
    dodge.calibrate(landmarks) x 30         # 校準 baseline（回傳 True 代表已完成）
    res = dodge.process(landmarks)          # {"state": ..., "dx": float, "dy": float}
    safe = dodge.is_safe(attack_dir, res["state"])
    dodge.draw(screen, res, 1280, 720)      # 純 debug 覆蓋層

state 只會係 "none" / "left" / "right" / "duck" / "lean"：
    left / right = 玩家「自己嘅左 / 右」側移（肩膀中心 x 偏移 > 0.08）
    duck         = 低頭 / 蹲低（頭相對肩膀嘅垂直偏移比 baseline 大 > 0.08，
                   即係頭部向下 = 畫面入面位置變低）
    lean         = 兩肩中線視覺傾斜角 > 15 度（原地上身側傾）

dx / dy 都會做「體型尺度補償」：用 baseline 肩寬做參考，
玩家行遠／行近令肩膀跨度改變時，靈敏度唔會跟住變。

is_safe 規則（來自 zombies.apply_attack 嘅同一套規則）：
    "left"  -> state == "left"
    "right" -> state == "right"
    "high"  -> state == "duck"
    "low"   -> state == "lean" 或 "duck"

座標約定
--------
MediaPipe 嘅 normalized landmark：x 向右遞增、y **向下**遞增。
所以「頭 y 上升」＝頭部下降。process() 回傳嘅 dy > 0 亦代表頭部比 baseline 低。
dy 係「頭相對肩膀中心」嘅垂直偏移，唔係絕對 head y —— 鏡頭 / 成個人
一齊上下平移（坐姿滑落、腳架移位）都唔會誤判低頭。
dx > 0 代表玩家向自己嘅左邊移動（左右會跟鏡頭有冇 flip 自動判斷，見 mirror 參數）。

MediaPipe 要 **RGB**：畀 detect() 嘅 frame 一定要係 RGB（cv2 讀到嘅 BGR 請先
cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)）。
"""

from __future__ import annotations

import math
import os
import sys
import time
import urllib.request

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")   # 唔好印 pygame banner

import numpy as np

try:  # pygame 只係 draw() 用；冇裝都 import 得，方便 headless 測試
    import pygame  # type: ignore
except Exception:  # pragma: no cover - 冇 pygame 都唔應該爆 import
    pygame = None  # type: ignore


__all__ = ["DodgeDetector", "is_safe", "STATES", "ATTACK_DIRS"]

# ---------------------------------------------------------------------------
# 常數
# ---------------------------------------------------------------------------

STATE_NONE = "none"
STATE_LEFT = "left"
STATE_RIGHT = "right"
STATE_DUCK = "duck"
STATE_LEAN = "lean"
STATES = (STATE_NONE, STATE_LEFT, STATE_RIGHT, STATE_DUCK, STATE_LEAN)
ATTACK_DIRS = ("left", "right", "high", "low")

# MediaPipe Pose 嘅 landmark index
HEAD_IDX = 0          # 鼻（代表頭）
LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12

# attack_dir -> 可以擋得住嘅 state 集合
#
# 注意：側身（tilt）喺 process() 已經按方向映射成 left / right（見下面），
# 所以呢度 left/right 只需要收自己。STATE_LEAN 仍然保留畀鍵盤備援
# （main.py 方向鍵 / 或者外部直接呼叫 is_safe("low", "lean")）用。
#
# [改動] low 由 {LEAN, DUCK, LEFT, RIGHT} 收窄成 {DUCK}，同
# zombies.DODGE_RULE["low"] 保持一致（兩份表必須同步，否則
# DodgeDetector.is_safe() 同 ZombieManager.apply_attack() 會講唔同嘅嘢）。
#
# 為何收窄：攻擊方向分佈 low 36% / high 30% / left 17% / right 16%，
# 舊規則令 low 四個姿勢全部安全 → 隨機亂郁喺 low 有 80% 閃得開，
# 加權後亂郁中招率下限 41%、實測 58%（_probe_mix.py）。違反
# 「唔准任何動作都算閃避」。代價：側身閃 low 失效，只有蹲低得。
_SAFE_MAP = {
    "left": frozenset({STATE_LEFT}),
    "right": frozenset({STATE_RIGHT}),
    "high": frozenset({STATE_DUCK}),
    "low": frozenset({STATE_DUCK}),
}
# 鬆手少少嘅別名，避免 main.py 傳 "up"/"down"/"crouch" 就靜靜咁判錯
_ATTACK_ALIASES = {
    "up": "high", "above": "high", "head": "high", "top": "high",
    "down": "low", "below": "low", "bottom": "low", "leg": "low", "legs": "low",
    "l": "left", "r": "right",
}
_STATE_ALIASES = {
    "crouch": STATE_DUCK, "ducking": STATE_DUCK, "down": STATE_DUCK,
    "tilt": STATE_LEAN, "leaning": STATE_LEAN,
    "dodge_left": STATE_LEFT, "dodge_right": STATE_RIGHT,
    "": STATE_NONE, None: STATE_NONE,
}

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(_HERE, "models")
POSE_MODEL_FILENAME = "pose_landmarker_lite.task"
POSE_MODEL_URLS = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
)
# 專案入面若果已經有現成嘅模型檔（assets/models），直接抄過去，唔使上網
_LOCAL_MODEL_SOURCES = (
    os.path.join(_HERE, "assets", "models", POSE_MODEL_FILENAME),
    os.path.join(_HERE, POSE_MODEL_FILENAME),
)

_DEFAULT_DX_THRESHOLD = 0.050     # 肩膀中心 x 偏移（2026-12 由 0.045 調到 0.050）
_DEFAULT_DY_THRESHOLD = 0.090     # 頭部 y 下降（2026-12 由 0.045 調到 0.090）
#: 蹲低門檻：肩膀中心相對 baseline 下沉幾多（normalized 畫面高）。
#: 真人曲膝蹲低，肩中心大約下沉 8%~15% 畫面高，所以 0.06 已經好寬鬆。
#:
#: 【2026-12 由 0.060 調到 0.090 —— 呢個係「閃避用唔到」嘅主因】
#: 實測（_measure_live.csv，真鏡頭 60 秒，1280x720）用戶【坐定定瞄準】嗰段
#: （t=40~57s，姿勢完全冇意圖閃避）：
#:     現行 0.060 → duck 佔 78%（154/197 幀），最長連續 157 幀
#:     改成 0.090 → duck 佔 0%，靜坐 100% 報 none
#: 即係舊門檻細過「坐住打機」本身嘅肩沉量，玩家一坐低就永久當佢蹲緊 ——
#: 之後真係想蹲都分唔出，左右閃避就更唔使講。呢個唔係「調鬆」，
#: 係原本個門檻細過雜訊底。
_DEFAULT_CROUCH_THRESHOLD = 0.090
#: 蹲低 baseline 每幀跟蹤 alpha。0.008 @30fps ≈ 4 秒時間常數。
#: 真蹲低 0.3~0.5 秒內沉 8~15% → 即時觸發；慢慢漂移只會飽和喺 v×τ，唔會誤判。
_CROUCH_BASELINE_ALPHA = 0.008
#: 兩肩中線傾斜角（度）。2026-12 由 10.0 調到 12.0：
#: 實測用戶「真側身」tilt 中位數 ~20°，但「坐住打機」本身已有 ~9~11° 嘅
#: 自然歪斜（斜坐／單邊手肘撐枱）。10° 會令靜坐都報 left。
_DEFAULT_TILT_THRESHOLD = 12.0
_DEFAULT_SMOOTH = 0.35            # EMA alpha（細 = 快啲跟到動作）
_DEFAULT_DEADZONE = 0.55          # 離開 threshold 要跌到 55% 以下先放手（防抖）
_DEFAULT_HOLD = 0.18              # 入咗 state 之後最少維持幾秒（耐啲，易啲閃）
_DEFAULT_CALIB_FRAMES = 12        # 校準快啲完成（12 幀約 0.4 秒）
_DEFAULT_MIN_VISIBILITY = 0.35
_DEFAULT_ASPECT = 16.0 / 9.0      # 1280x720


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _import_models_module():
    """盡量搵到同資料夾嘅 models.py（由 1 號 agent 提供）。

    搵到就用佢嘅 get_model_path()/create_landmarker()；搵唔到就完全自立。
    任何失敗都靜靜咁當冇，唔可以因為 models.py 有問題而拖死呢個模組。
    """
    try:  # 正常情況：專案資料夾喺 sys.path（python dodge.py / python main.py）
        import models as mod  # type: ignore
        if hasattr(mod, "get_model_path") or hasattr(mod, "create_landmarker"):
            return mod
    except Exception:
        pass

    path = os.path.join(_HERE, "models.py")
    if os.path.isfile(path):
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location("_apai_models", path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
        except Exception:
            pass
    return None


def _is_landmark_like(item) -> bool:
    return item is not None and (hasattr(item, "x") or isinstance(item, dict))


def _wrap180(deg: float) -> float:
    """角度差收窄到 [-180, 180)。"""
    d = (deg + 180.0) % 360.0 - 180.0
    return d


def _safe_float(value, default=0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def _fmt_signed(value, digits=3) -> str:
    """+0.000 / -0.000 統一寫成 0.000，debug 面板唔會出現「-0.000」嘅視覺噪音。"""
    v = _safe_float(value)
    if abs(v) < 0.5 * (10.0 ** -digits):
        v = 0.0
    return "%+.*f" % (digits, v)


def _coerce_state(state) -> str:
    """接受 "left" 或者 process() 回傳嘅 dict，一律變成 state 字串。"""
    if isinstance(state, dict):
        state = state.get("state", STATE_NONE)
    if state is None:
        return STATE_NONE
    text = str(state).strip().lower().replace("-", "_")
    if text in STATES:
        return text
    return _STATE_ALIASES.get(text, STATE_NONE)


def is_safe(attack_dir, state) -> bool:
    """模組層版本，同 DodgeDetector.is_safe() 一樣。"""
    return DodgeDetector.is_safe(attack_dir, state)


# ---------------------------------------------------------------------------
# 主體
# ---------------------------------------------------------------------------

class DodgeDetector:
    """上半身閃避偵測。一個 game session 只需要一個 instance。"""

    # landmark index 以 class attribute 都曝一次，方便 main.py / 測試引用
    HEAD = HEAD_IDX
    LEFT_SHOULDER = LEFT_SHOULDER_IDX
    RIGHT_SHOULDER = RIGHT_SHOULDER_IDX

    def __init__(
        self,
        model_path=None,
        *,
        mirror=None,
        aspect=_DEFAULT_ASPECT,
        dx_threshold=_DEFAULT_DX_THRESHOLD,
        dy_threshold=_DEFAULT_DY_THRESHOLD,
        crouch_threshold=_DEFAULT_CROUCH_THRESHOLD,
        tilt_threshold=_DEFAULT_TILT_THRESHOLD,
        smooth=_DEFAULT_SMOOTH,
        deadzone=_DEFAULT_DEADZONE,
        hold_sec=_DEFAULT_HOLD,
        calib_frames=_DEFAULT_CALIB_FRAMES,
        min_visibility=_DEFAULT_MIN_VISIBILITY,
        auto_calibrate=True,
        load_model=True,
        verbose=False,
        log_fn=None,
    ):
        """
        參數
        ----
        model_path      : pose_landmarker_lite.task 路徑；None = models.py / models/ 自動搵。
        mirror          : True = 傳入嘅 landmarks 嚟自左右翻轉咗嘅 frame（selfie 鏡像）。
                          None(預設) = 由校準時左肩/右肩邊個 x 較大自動判斷，
                          效果等同「畫面冇翻轉」嘅直覺（dx > 0 就係 left）。
        aspect          : 畫面 width/height，用嚟計真實傾斜角度（normalized 座標 x/y
                          尺度唔同，唔計 aspect 個角度會錯）。
        smooth          : EMA alpha，越大越跟手、越細越穩。
        deadzone        : 進入 threshold 之後，要跌到 threshold*deadzone 先算離開。
        hold_sec        : 入咗 state 最少維持幾多秒（防止一幀閃走）。
        calib_frames    : 校準平均幾多幀（預設 12，約 0.4 秒就校準完）。
        auto_calibrate  : True = 未校準就 call process() 嘅話，自動用頭 calib_frames 幀做 baseline。
        load_model      : False = 唔載入 MediaPipe 模型（unit test / headless 用）。
        """
        self.dx_threshold = float(dx_threshold)
        self.dy_threshold = float(dy_threshold)
        self.crouch_threshold = float(crouch_threshold)
        self.tilt_threshold = float(tilt_threshold)
        self.smooth = min(max(float(smooth), 0.05), 1.0)
        self.deadzone = min(max(float(deadzone), 0.0), 1.0)
        self.hold_sec = max(float(hold_sec), 0.0)
        # baseline 慢速漂移：靜止夠 drift_after 秒先好郁，每幀只拉 drift_rate（保守）
        self.drift_after = 2.0
        self.drift_rate = 0.02
        #: 同一個 state 連續維持幾耐之後，就當佢係「新嘅休息姿勢」而唔係閃避，
        #: 開始把 baseline 拉過去（否則玩家行開半步就會永遠卡死喺 left/right）。
        #: 要明顯長過「企定定蹲住等攻擊」嘅實際需要（喪屍由出生到落下最多約 7 秒）。
        self.dodge_hold_max = 10.0
        #: 重新對中只適用於「剛剛過門檻」嘅幅度（幾多倍 threshold 以內）。
        #: 側得深 / 蹲得深 = 玩家真係做緊動作，唔應該被吸收。
        self.re_center_margin = 2.0
        self.calib_frames = max(int(calib_frames), 1)
        self.min_visibility = float(min_visibility)
        self.aspect = float(aspect) if aspect and float(aspect) > 0 else _DEFAULT_ASPECT
        self.auto_calibrate = bool(auto_calibrate)
        self.verbose = bool(verbose)
        self.log_fn = log_fn if callable(log_fn) else print

        self._mirror_override = None if mirror is None else bool(mirror)

        # ---- baseline / 校準狀態 ----
        self.calibrated = False
        self.baseline = None            # {"head": (x,y,z), "left_shoulder": (...), "right_shoulder": (...)}
        self._calib_samples = []        # list[dict]，每幀 (head, lsh, rsh)
        self._cx0 = 0.0                 # baseline 肩膀中心 x
        self._head_y0 = 0.0             # baseline 頭部 y
        self._shoulder_y0 = 0.0         # baseline 肩膀中心 y（校準後會慢速跟住玩家，duck 期間凍結）
        self._neck0 = 0.20              # baseline 頭-肩垂直偏移（負數 = 頭高過肩）
        self._shoulder_w0 = 0.16        # baseline 肩寬（體型尺度參考）
        self._tilt0 = 0.0               # baseline 傾斜角（度）
        self._own_left_sign = 1.0       # +1 = 玩家左邊對應 +x；-1 = 畫面有鏡像
        self._stable_since = None       # 幾時開始「一直靜止喺中性位」（None = 未穩定）

        # ---- 平滑 / 狀態 ----
        self._dx = 0.0
        self._dy = 0.0
        self._tilt = 0.0
        self._crouch = 0.0
        self._ema_ready = False
        #: 連續維持咗幾耐「唔係 none」而又冇再加深動作（rest-baseline 判斷用）
        self._sustained_since = None
        self._state = STATE_NONE
        self._state_since = 0.0
        self.visible = False

        # ---- 模型 ----
        self.model_path = None
        self._landmarker = None
        self._landmarker_from_models = False
        self._last_ts_ms = -1
        if load_model:
            self.model_path = self._ensure_model(model_path)
            self._landmarker = self._make_landmarker(self.model_path)

    # ------------------------------------------------------------------
    # 模型
    # ------------------------------------------------------------------
    def _ensure_model(self, model_path):
        """決定模型檔去邊度搵：explicit path -> models.py -> models/ -> 抄 -> 下載。"""
        if model_path:
            path = os.path.abspath(str(model_path))
            if not os.path.isfile(path):
                raise FileNotFoundError("[dodge] 搵唔到 pose 模型檔：%s" % path)
            return path

        models_mod = _import_models_module()
        if models_mod is not None and hasattr(models_mod, "get_model_path"):
            try:
                path = models_mod.get_model_path("pose")
                if path and os.path.isfile(str(path)):
                    return os.path.abspath(str(path))
            except Exception as exc:  # models.py 有 bug 都唔好死
                self._log("models.get_model_path('pose') 失敗：%r" % (exc,))

        target = os.path.join(MODELS_DIR, POSE_MODEL_FILENAME)
        if os.path.isfile(target) and os.path.getsize(target) > 0:
            return target

        os.makedirs(MODELS_DIR, exist_ok=True)

        # 專案入面已經有現成模型就抄過去，唔使上網
        for src in _LOCAL_MODEL_SOURCES:
            if os.path.isfile(src) and os.path.getsize(src) > 0:
                try:
                    with open(src, "rb") as fsrc, open(target, "wb") as fdst:
                        fdst.write(fsrc.read())
                    self._log("由本機複製 pose 模型：%s" % src)
                    return target
                except OSError:
                    pass

        # 真係要落載
        tmp = target + ".part"
        last_err = None
        for url in POSE_MODEL_URLS:
            try:
                self._log("下載 pose 模型：%s" % url)
                req = urllib.request.Request(url, headers={"User-Agent": "apai-dodge/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        out.write(chunk)
                if os.path.getsize(tmp) > 0:
                    os.replace(tmp, target)
                    self._log("pose 模型已存到 %s" % target)
                    return target
                last_err = RuntimeError("下載到空檔案")
            except Exception as exc:
                last_err = exc
                self._log("下載失敗：%r" % (exc,))
            finally:
                if os.path.isfile(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
        raise RuntimeError(
            "[dodge] 搵唔到 %s，而且下載失敗（%r）。\n"
            "請手動放模型去 %s，或者喺 assets/models/ 放一份。"
            % (POSE_MODEL_FILENAME, last_err, target)
        )

    def _make_landmarker(self, model_path):
        """優先用同資料夾 models.py（1 號 agent）嘅 create_landmarker('pose')；
        佢有問題或者冇就自己建。兩種情況都確保係 VIDEO 模式。"""
        models_mod = _import_models_module()
        if models_mod is not None and hasattr(models_mod, "create_landmarker"):
            try:
                landmarker = models_mod.create_landmarker("pose")
                if landmarker is not None:
                    self._log("用 models.create_landmarker('pose') 載入模型")
                    self._landmarker_from_models = True
                    return landmarker
            except Exception as exc:
                self._log("models.create_landmarker('pose') 失敗，自己建：%r" % (exc,))
        self._landmarker_from_models = False
        return self._create_landmarker(model_path)

    @staticmethod
    def _create_landmarker(model_path):
        """建立 VIDEO 模式嘅 PoseLandmarker。"""
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "[dodge] 未裝 mediapipe（或者裝壞）。請執行：\n"
                "    python -m pip install mediapipe\n"
                "原始錯誤：%r" % (exc,)
            ) from exc

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,   # 影片模式（要 timestamp，逐幀追蹤）
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        return mp_vision.PoseLandmarker.create_from_options(options)

    # ------------------------------------------------------------------
    # 可選：直接由 RGB frame 取 landmarks
    # ------------------------------------------------------------------
    def detect(self, rgb_frame, timestamp_ms=None):
        """RGB frame -> 今幀嘅 pose landmarks（list[NormalizedLandmark]），冇人就 None。

        呢個係方便 main.py 嘅小工具；process() 本身只食 landmarks，唔需要 frame。
        ⚠ 傳入嘅一定要係 RGB（BGR 請先 cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)）。
        """
        if self._landmarker is None:
            raise RuntimeError("[dodge] 冇載入 PoseLandmarker（load_model=False），唔可以用 detect()。")
        if rgb_frame is None:
            return None

        import mediapipe as mp  # 局部 import，headless 測試唔使裝都可以行其他功能

        frame = np.ascontiguousarray(rgb_frame)
        if frame.ndim == 2:  # 灰階當三通道用
            frame = np.stack([frame] * 3, axis=-1)
        if frame.shape[-1] == 4:
            frame = frame[:, :, :3]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        if timestamp_ms is None:
            timestamp_ms = int(time.monotonic() * 1000.0)
        timestamp_ms = int(timestamp_ms)
        if timestamp_ms <= self._last_ts_ms:          # VIDEO 模式要求嚴格遞增
            timestamp_ms = self._last_ts_ms + 1
        self._last_ts_ms = timestamp_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        poses = getattr(result, "pose_landmarks", None)
        if not poses:
            return None
        return poses[0]

    # ------------------------------------------------------------------
    # landmark 解析
    # ------------------------------------------------------------------
    @classmethod
    def _to_array(cls, pose_landmarks):
        """乜嘢格式都試吓變成 (N,>=3) 嘅 numpy array。唔得就 None。

        接受：NormalizedLandmark 列表 / NormalizedLandmarkList(proto) /
              PoseLandmarkerResult / list[list[lm]] (per-pose) / (N,3~4) ndarray。
        """
        obj = pose_landmarks
        if obj is None:
            return None

        # 已經係 _read_pose() 拆好嘅 dict（calibrate(sample) 內部會咁傳）
        if isinstance(obj, dict) and "head" in obj:
            head = np.asarray(obj["head"], dtype=np.float32)[:3]
            lsh = np.asarray(obj["left_shoulder"], dtype=np.float32)[:3]
            rsh = np.asarray(obj["right_shoulder"], dtype=np.float32)[:3]
            arr = np.zeros((33, 4), dtype=np.float32)
            arr[:, 3] = 1.0
            arr[HEAD_IDX, :3] = head
            arr[LEFT_SHOULDER_IDX, :3] = lsh
            arr[RIGHT_SHOULDER_IDX, :3] = rsh
            return arr

        # PoseLandmarkerResult
        if hasattr(obj, "pose_landmarks"):
            obj = obj.pose_landmarks
            if obj is None:
                return None

        # protobuf NormalizedLandmarkList
        if hasattr(obj, "landmark"):
            obj = list(obj.landmark)

        if isinstance(obj, np.ndarray):
            arr = np.asarray(obj, dtype=np.float32)
            if arr.ndim == 3 and arr.shape[0] >= 1:
                arr = arr[0]
            if arr.ndim == 2 and arr.shape[0] > RIGHT_SHOULDER_IDX and arr.shape[1] >= 3:
                return arr
            if arr.ndim == 1 and arr.size >= 33 * 3:
                return arr.reshape(-1, 3)
            return None

        if isinstance(obj, (list, tuple)):
            if len(obj) == 0:
                return None
            first = obj[0]

            if _is_landmark_like(first):
                rows = []
                for lm in obj:
                    if hasattr(lm, "x"):
                        rows.append((lm.x, lm.y, getattr(lm, "z", 0.0),
                                     getattr(lm, "visibility", 1.0)))
                    else:  # dict
                        rows.append((lm.get("x", 0.0), lm.get("y", 0.0),
                                     lm.get("z", 0.0), lm.get("visibility", 1.0)))
                arr = np.asarray(rows, dtype=np.float32)
                return arr if arr.shape[0] > RIGHT_SHOULDER_IDX else None

            # 可能係 per-pose 嘅 list（result.pose_landmarks 直接傳入）
            if len(obj) <= 4:
                sub = cls._to_array(first)
                if sub is not None:
                    return sub

            # 可能係 row 列表：[[x,y,z], ...]
            try:
                arr = np.asarray(obj, dtype=np.float32)
            except Exception:
                return None
            if arr.ndim == 2 and arr.shape[0] > RIGHT_SHOULDER_IDX and arr.shape[1] >= 3:
                return arr
            if arr.ndim == 3 and arr.shape[0] >= 1:
                return cls._to_array(arr[0])
        return None

    @classmethod
    def _read_pose(cls, pose_landmarks, min_vis=_DEFAULT_MIN_VISIBILITY):
        """抽頭 / 左右肩嘅 normalized 3D 座標；唔夠料（或太低 visibility）就 None。"""
        arr = cls._to_array(pose_landmarks)
        if arr is None:
            return None
        if arr.shape[1] >= 4:
            vis = arr[[HEAD_IDX, LEFT_SHOULDER_IDX, RIGHT_SHOULDER_IDX], 3]
            vis = np.where(vis < 0.0, 1.0, vis)      # 有啲版本冇 visibility 會係 -1
            if float(np.min(vis)) < float(min_vis):
                return None
        head = arr[HEAD_IDX, :3].astype(float)
        lsh = arr[LEFT_SHOULDER_IDX, :3].astype(float)
        rsh = arr[RIGHT_SHOULDER_IDX, :3].astype(float)
        if not (np.all(np.isfinite(head)) and np.all(np.isfinite(lsh)) and np.all(np.isfinite(rsh))):
            return None
        if abs(head[0]) < 1e-9 and abs(head[1]) < 1e-9:
            return None  # 全 0 = 冇偵測到
        return {"head": head, "left_shoulder": lsh, "right_shoulder": rsh}

    def _read(self, pose_landmarks):
        """instance 版：用 self.min_visibility 做門檻。"""
        return self._read_pose(pose_landmarks, min_vis=self.min_visibility)

    # ------------------------------------------------------------------
    # 幾何
    # ------------------------------------------------------------------
    def _tilt_deg(self, lsh, rsh, sign):
        """兩肩中線嘅視覺傾斜角（度）。sign 用嚟統一「玩家自己嘅左右」。

        normalized x 跨一個畫面寬 W、y 跨一個畫面高 H。要計真實（pixel 空間）角度：
            angle = atan2(dy*H, dx*W) = atan2(dy/aspect, dx)      # aspect = W/H
        所以 y 一定係「除 aspect」，唔係乘 —— 乘咗會令角度虛大 aspect² 倍。
        """
        du = (float(lsh[0]) - float(rsh[0])) * sign          # 由右肩指去左肩
        dv = (float(lsh[1]) - float(rsh[1])) / self.aspect   # y 尺度 ÷aspect 先等於真實視角
        if abs(du) < 1e-9 and abs(dv) < 1e-9:
            return 0.0
        return math.degrees(math.atan2(dv, du))

    @staticmethod
    def _infer_sign(mirror_override, lsh, rsh):
        """+1 = 傳入畫面冇翻轉（玩家左肩喺畫面右邊，x 較大）。"""
        if mirror_override is not None:
            return -1.0 if mirror_override else 1.0
        return 1.0 if float(lsh[0]) >= float(rsh[0]) else -1.0

    # ------------------------------------------------------------------
    # 校準
    # ------------------------------------------------------------------
    @property
    def calibration_progress(self):
        """(已收幀數, 需要幀數)。已完成就 (calib_frames, calib_frames)。"""
        if self.calibrated:
            return (self.calib_frames, self.calib_frames)
        return (len(self._calib_samples), self.calib_frames)

    def calibrate(self, pose_landmarks, restart=False):
        """收集一幀 baseline。回傳 True = 校準完成。

        用法（main.py）：開場每幀叫一次，見到 True 之後就開始 process()。
        頭、左肩(11)、右肩(12) 嘅 normalized 3D 座標會取平均（預設 12 幀，約 0.4 秒）。
        """
        if restart:
            self.reset()
        if self.calibrated:
            return True
        sample = self._read(pose_landmarks)
        if sample is None:
            return False
        self._calib_samples.append(sample)
        if len(self._calib_samples) >= self.calib_frames:
            self._finalize_calibration()
            return True
        return False

    def finish_calibration(self):
        """用目前收到嘅幀（至少 1 幀）強制完成校準。"""
        if self.calibrated:
            return True
        if not self._calib_samples:
            return False
        self._finalize_calibration()
        return True

    def _finalize_calibration(self):
        samples = self._calib_samples
        if not samples:
            return False
        head = np.mean([s["head"] for s in samples], axis=0)
        lsh = np.mean([s["left_shoulder"] for s in samples], axis=0)
        rsh = np.mean([s["right_shoulder"] for s in samples], axis=0)

        self.baseline = {
            "head": tuple(float(v) for v in head),
            "left_shoulder": tuple(float(v) for v in lsh),
            "right_shoulder": tuple(float(v) for v in rsh),
        }
        self._cx0 = float((lsh[0] + rsh[0]) * 0.5)
        self._head_y0 = float(head[1])
        self._shoulder_y0 = float((lsh[1] + rsh[1]) * 0.5)
        # 頭相對肩膀嘅垂直偏移：之後 process() 用佢做 dy 基準，
        # 咁鏡頭 / 成個人一齊平移就唔會誤判低頭。
        self._neck0 = float(head[1] - (lsh[1] + rsh[1]) * 0.5)
        if abs(self._neck0) < 1e-3:
            self._neck0 = 0.20          # 退化輸入（頭同肩同高）就畀個合理預設
        # baseline 肩寬：用嚟做體型尺度補償，玩家行遠行近都唔會改靈敏度
        self._shoulder_w0 = abs(float(lsh[0]) - float(rsh[0]))
        if self._shoulder_w0 < 1e-6:
            self._shoulder_w0 = 0.16    # 兩肩疊埋一齊 = 睇唔到肩寬，用預設
        self._own_left_sign = self._infer_sign(self._mirror_override, lsh, rsh)
        self._tilt0 = self._tilt_deg(lsh, rsh, self._own_left_sign)

        self._calib_samples = []
        self.calibrated = True
        self._dx = self._dy = self._tilt = self._crouch = 0.0
        self._ema_ready = False
        self._state = STATE_NONE
        self._state_since = time.monotonic()
        self._stable_since = None
        self._sustained_since = None
        self._log(
            "校準完成：shoulder_cx=%.4f head_y=%.4f neck0=%+.4f sw0=%.4f tilt0=%+.1f° left=%s"
            % (self._cx0, self._head_y0, self._neck0, self._shoulder_w0, self._tilt0,
               "+x" if self._own_left_sign > 0 else "-x")
        )
        return True

    def reset(self):
        """清空 baseline 同狀態（重新校準前 call）。"""
        self.calibrated = False
        self.baseline = None
        self._calib_samples = []
        self._cx0 = self._head_y0 = self._shoulder_y0 = 0.0
        self._tilt0 = 0.0
        self._neck0 = 0.20
        self._shoulder_w0 = 0.16
        self._own_left_sign = 1.0
        self._stable_since = None
        self._sustained_since = None
        self._dx = self._dy = self._tilt = self._crouch = 0.0
        self._ema_ready = False
        self._state = STATE_NONE
        self._state_since = time.monotonic()

    # ------------------------------------------------------------------
    # 每幀處理
    # ------------------------------------------------------------------
    def process(self, pose_landmarks, timestamp=None):
        """餵一幀 pose landmarks，回傳 {"state","dx","dy"}（dict 一定只有呢三個 key）。

        dx : 肩膀中心水平偏移（玩家自己嘅左為正），normalized。
        dy : 頭部垂直偏移（正 = 比 baseline 低 = 低頭/蹲），normalized。
        timestamp : 可選秒數（同一個 clock）；唔傳就用 time.monotonic()。
        """
        now = time.monotonic() if timestamp is None else float(timestamp)
        sample = self._read(pose_landmarks)

        if sample is None:
            # 見唔到人：唔好累積噪音，直接當冇閃避
            self.visible = False
            self._state = STATE_NONE
            self._state_since = now
            self._ema_ready = False
            self._stable_since = None      # 見唔到人 = 唔算穩定，重新計過
            self._sustained_since = None   # 亦唔可以累積「持續偏差」秒數
            return {"state": STATE_NONE, "dx": 0.0, "dy": 0.0}

        self.visible = True

        if not self.calibrated:
            if not self.auto_calibrate:
                return {"state": STATE_NONE, "dx": 0.0, "dy": 0.0}
            self.calibrate(sample)
            if not self.calibrated:
                return {"state": STATE_NONE, "dx": 0.0, "dy": 0.0}

        lsh, rsh, head = sample["left_shoulder"], sample["right_shoulder"], sample["head"]
        cx = float((lsh[0] + rsh[0]) * 0.5)
        cy = float((lsh[1] + rsh[1]) * 0.5)

        # 體型尺度補償：玩家行遠咗肩寬變細，就按比例放大 dx/dy，
        # 咁靈敏度唔會跟住距離走。夾喺 0.5~2.0 免得住何極端幀放大成噪音。
        shoulder_w = abs(float(lsh[0]) - float(rsh[0]))
        scale = min(max(self._shoulder_w0 / max(shoulder_w, 1e-6), 0.5), 2.0)

        raw_dx = (cx - self._cx0) * self._own_left_sign * scale
        # dy 改成「頭相對肩膀」嘅偏移：成個人（鏡頭）一齊上下移都唔會誤判。
        # y 向下遞增 → 正數 = 頭比 baseline 更接近肩膀 = 低頭。
        raw_dy = ((head[1] - cy) - self._neck0) * scale
        # 但「曲膝蹲低」係頭同肩【一齊】下沉，相對偏移不變 → raw_dy 量唔到。
        # 所以另外量「肩膀中心相對 baseline 下沉幾多」（同樣做體型尺度補償）。
        # 呢個係絕對位移，所以「彎腰」同「曲膝蹲」都閃得到 high 攻擊。
        #
        # 為咩 baseline 要慢速跟住現況（τ≈4s）：
        #   · 唔跟 → 蹲低一次之後 baseline 凍結喺低位，起身返唔到中性（卡死）。
        #   · 跟得慢 → 真蹲低（0.3~0.5s 內沉 8~15%）即時觸發；
        #     而慢慢沉（十幾秒漂移）位移只會飽和喺 v×τ，遠低於門檻，唔會誤判。
        #
        # 【為咩 duck 生效期間要【停止】跟（呢個係「蹲低 4 秒就甩」嘅修正）】
        #   舊版唔理 state 一路跟，於是玩家一蹲低，baseline 就慢慢追上佢新嘅高度，
        #   raw_crouch 跟住指數衰減（τ≈4.2s）。實測喺 FAR 預警（prog=0.233）就蹲低
        #   並保持到攻擊落下：
        #       duration=5.0s crouch=0.08 → 第 3.8s 甩，落下時 state=none → 閃唔到 HIGH
        #       duration=7.0s crouch=0.10 → 第 4.7s 甩 → 閃唔到
        #   即係「企定定蹲住等攻擊」呢個最自然嘅玩家行為，反而係最快失效嘅。
        #   而家 duck 生效期間凍結 baseline，蹲幾久都唔會衰減；一放手（cy 返到
        #   baseline）raw_crouch 即刻跌返 0 → state 變 none → baseline 恢復跟隨，
        #   所以唔會卡死喺 duck。
        raw_crouch = (cy - self._shoulder_y0) * scale
        if self._state != STATE_DUCK:
            self._shoulder_y0 += _CROUCH_BASELINE_ALPHA * (cy - self._shoulder_y0)
        else:
            # 【2026-12 修正：duck 期間 baseline 完全凍結 = 永久卡死】
            # 原本 duck 生效期間 baseline 一格都唔跟，好處係「蹲住等攻擊」
            # 唔會衰減；但副作用係：如果玩家【坐住】打機，入咗 duck 之後
            # _crouch 就永遠維持喺高位，而 depth_score 又用名義門檻計，
            # 於是 depth_score >= re_center_margin 恆成立 → _sustained_since
            # 每幀被清空 → 10 秒吸收機制永遠唔會觸發 → 卡死 duck 一世。
            # 實測（_measure_live.csv t=41.65~56.77）：duck 連續 154 幀，
            # 期間 dy 只有 +0.035~+0.072，玩家根本冇蹲低過。
            #
            # 修法：duck 期間仍然【極慢】跟（1/8 速度）。時間常數由 4 秒
            # 拉到 ~34 秒，遠長過任何一次攻擊週期（最長 7 秒），所以
            # 「蹲住等攻擊」完全唔受影響（7 秒只追上 20%）；但真係坐低咗
            # 嘅話，34 秒之內 baseline 會追上，自然解鎖，唔會一世卡死。
            self._shoulder_y0 += (_CROUCH_BASELINE_ALPHA / 8.0) * (cy - self._shoulder_y0)
        raw_tilt = _wrap180(self._tilt_deg(lsh, rsh, self._own_left_sign) - self._tilt0)

        # EMA 平滑
        a = self.smooth
        if not self._ema_ready:
            self._dx, self._dy, self._tilt = raw_dx, raw_dy, raw_tilt
            self._crouch = raw_crouch
            self._ema_ready = True
        else:
            self._dx += a * (raw_dx - self._dx)
            self._dy += a * (raw_dy - self._dy)
            self._tilt += a * (raw_tilt - self._tilt)
            self._crouch += a * (raw_crouch - self._crouch)

        # ---- baseline 慢速漂移（水平 / 傾斜 / 頸長 / 肩寬）----
        # 肩膀中心 y 唔喺呢度漂移：佢由上面 `_shoulder_y0` 嘅慢速跟蹤負責（duck 期間
        # 會凍結）。呢度只處理「玩家一直靜止喺中性位」時嘅慢性偏移。
        quiet = (self._state == STATE_NONE
                 and abs(self._dx) < 0.5 * self.dx_threshold
                 and abs(self._dy) < 0.5 * self.dy_threshold
                 and abs(self._tilt) < 0.5 * self.tilt_threshold)
        if quiet:
            if self._stable_since is None:
                self._stable_since = now
            elif (now - self._stable_since) >= self.drift_after:
                k = self.drift_rate
                self._cx0 += k * (cx - self._cx0)
                self._neck0 += k * ((head[1] - cy) - self._neck0)
                self._shoulder_w0 += k * (shoulder_w - self._shoulder_w0)
                # raw_tilt 已經係「現時傾角 - _tilt0」，所以 += k*raw_tilt
                # 就等於將 baseline 拉向現時姿態。
                self._tilt0 += k * raw_tilt
        else:
            self._stable_since = None

        # 判斷（deadzone 用嚟做遲滯，防抖）
        cur = self._state
        dx_on = self._beyond(self._dx, self.dx_threshold, cur in (STATE_LEFT, STATE_RIGHT))
        # dy 只認正數（頭低咗）；用 _beyond 嘅話「頭升到好高」都會留住 duck 個 deadzone。
        dy_limit = self.dy_threshold * (self.deadzone if cur == STATE_DUCK else 1.0)
        # duck 由兩個來源合成：低頭（頭相對肩下沉）或 蹲低（肩中心絕對下沉）。
        # 兩者取大者，所以「彎腰」同「曲膝蹲」都閃得到 high 攻擊。
        crouch_limit = self.crouch_threshold * (
            self.deadzone if cur == STATE_DUCK else 1.0)
        dy_on = (self._dy >= dy_limit) or (self._crouch >= crouch_limit)
        tilt_on = self._beyond(self._tilt, self.tilt_threshold,
                               cur in (STATE_LEFT, STATE_RIGHT))

        # ---- 動作競爭：邊個指標「超出門檻最多」就係玩家真正做緊嘅動作 ----
        #
        # 【為咩唔再固定 duck 優先】
        #   真人側身嘅時候，頭一定會跟住向下沉（肩線一斜，頭部 landmark 就跌落
        #   幾 %）。舊版寫死 `if dy_on: candidate = duck`，於是「側左 20° + 頭沉 5%」
        #   會被判成 duck → left 攻擊照樣中招，玩家覺得「我明明側咗身」。
        #   實測（1280x720、aspect=16/9）：
        #       tilt=20°, head_dy=3%  -> left (dy=+0.032 未過 0.045)
        #       tilt=20°, head_dy=5%  -> duck ✗  側身閃唔到 LEFT
        #       tilt=20°, head_dy=8%  -> duck ✗
        #
        # 【點解 crouch 唔參加競爭】
        #   `_crouch` 係「肩膀中心相對 baseline 嘅絕對下沉」。側身只會令兩肩
        #   一高一低（繞中心轉），肩中心幾乎唔郁 —— 所以 crouch 過門檻 = 玩家
        #   真係曲膝／彎腰蹲低，係一個冇歧義嘅訊號，直接判 duck。
        #   如果佢都拿去比分，就會出現「深蹲 0.15 + 側身 30°」輸畀 lean 嘅情況
        #   （0.15/0.06=2.5 < 30/10=3.0），玩家蹲到落地都閃唔到 OVERHEAD。
        crouch_score = float(self._crouch) / max(crouch_limit, 1e-6)
        dy_score = float(self._dy) / max(dy_limit, 1e-6)
        dx_score = abs(float(self._dx)) / max(self.dx_threshold, 1e-6)
        tilt_score = abs(float(self._tilt)) / max(self.tilt_threshold, 1e-6)

        # ---- 持續偏差：長時間維持同一個【淺】姿勢 ≠ 閃避 ----
        #
        # 【為咩要有呢段】
        #   玩家唔會永遠企喺校準嗰一點。行開半步（dx≈5%）、坐低少少（肩沉 6%）、
        #   側身企（tilt≈12°）都會長時間過門檻。舊版一旦因為呢啲「新嘅休息姿勢」
        #   入咗 left/right/duck，`quiet` 就永遠唔成立（佢要求 state==none），
        #   baseline 於是永遠唔會漂 → 永久卡死喺同一個方向。
        #   實測（30 秒持續偏差，數最後 3 秒共 90 幀）：
        #       cx=0.60（只係行開半步）  -> {'left': 90}   dx 一直 +0.049
        #       cy=0.61（只係坐低 6%）   -> {'right': 90}  ← 荒謬，方向係校準雜訊
        #       tilt=12°（只係側身企）   -> {'left': 90}
        #   卡死之後 is_safe 會直接答錯（實測卡死 left 時 is_safe("right") == False），
        #   即係玩家之後點閃都會中招 —— 比「閃唔到」更差。
        #
        # 【點解唔可以一句「持續 2 秒就重新對中」】
        #   會同「企定定蹲住等攻擊」對撞：玩家喺 FAR 預警（約 4 秒）就蹲低係最
        #   自然嘅玩法，2 秒就吸收 = 攻擊落下嗰刻已經冇咗 duck。
        #
        # 【分三層】
        #   1. 動作【深】（>= re_center_margin × 門檻）→ 玩家真係做緊嘢，永不吸收。
        #   2. 【淺】但持續 < dodge_hold_max → 當佢係閃避，保持得住。
        #   3. 【淺】而持續 >= dodge_hold_max（10 秒，長過任何一次攻擊週期）
        #      → 當佢係新嘅休息姿勢，把 baseline 拉過去，令四個讀數自然歸零。
        # 注意：呢個判斷要用【名義門檻】而唔係已含 deadzone 嘅 limit。
        # 因為 duck 生效期間 `crouch_limit` = 0.06*0.55 = 0.033，同一個 0.085 嘅
        # 蹲低會算出 2.6 倍（> re_center_margin）→ 永遠當「深動作」而唔吸收，
        # 玩家坐低少少就永遠卡住 duck（high 攻擊從此免疫）。用名義門檻
        # 0.085/0.060 = 1.42 < 2.0 → 10 秒後正常吸收。
        depth_score = max(
            float(self._crouch) / max(self.crouch_threshold, 1e-6),
            float(self._dy) / max(self.dy_threshold, 1e-6),
            abs(float(self._dx)) / max(self.dx_threshold, 1e-6),
            abs(float(self._tilt)) / max(self.tilt_threshold, 1e-6),
        )
        if self._state == STATE_NONE or depth_score >= self.re_center_margin:
            self._sustained_since = None
        elif self._sustained_since is None:
            self._sustained_since = now
        if (self._sustained_since is not None
                and (now - self._sustained_since) >= self.dodge_hold_max):
            k = self.drift_rate
            self._cx0 += k * (cx - self._cx0)
            self._neck0 += k * ((head[1] - cy) - self._neck0)
            self._shoulder_w0 += k * (shoulder_w - self._shoulder_w0)
            self._tilt0 += k * raw_tilt
            # 蹲低都要吸收：玩家真係坐低咗十幾秒，唔可以一世卡住 duck
            #（呢句只喺持續 ≥ dodge_hold_max 之後行，唔會影響「蹲住等攻擊」）。
            self._shoulder_y0 += k * (cy - self._shoulder_y0)

        if self._crouch >= crouch_limit:
            candidate = STATE_DUCK          # 蹲低：冇歧義，唔使同其他爭
        elif dy_on and dy_score >= max(dx_score, tilt_score, 1.0):
            candidate = STATE_DUCK
        elif dx_on and dx_score >= max(tilt_score, 1.0):
            candidate = STATE_LEFT if self._dx > 0 else STATE_RIGHT
        elif tilt_on:
            # 側身【有方向】：向左傾 = 閃左、向右傾 = 閃右。
            # 舊版一律出 "lean"（無方向），而 left/right 攻擊只收 left/right，
            # 結果玩家照住「上身傾側」去閃左右攻擊永遠失敗 —— 呢個就係
            # 「左右躲避完全冇反應」嘅根因。tilt > 0 = 玩家左邊（見 _tilt_deg）。
            candidate = STATE_LEFT if self._tilt > 0 else STATE_RIGHT
        elif dx_on:
            candidate = STATE_LEFT if self._dx > 0 else STATE_RIGHT
        elif dy_on:
            candidate = STATE_DUCK
        else:
            candidate = STATE_NONE

        # 短暫維持（hold），只係唔畀 state 太快跌返 none
        if (candidate == STATE_NONE and cur != STATE_NONE and self.hold_sec > 0.0
                and 0.0 <= (now - self._state_since) < self.hold_sec):
            candidate = cur

        if candidate != cur:
            self._state = candidate
            self._state_since = now

        return {
            "state": self._state,
            "dx": self._clean(self._dx),
            "dy": self._clean(self._dy),
        }

    def _beyond(self, value, threshold, already_active):
        """遲滯判斷：未入就用 threshold，入咗就要跌穿 threshold*deadzone 先放手。"""
        limit = threshold * self.deadzone if already_active else threshold
        return abs(float(value)) >= abs(float(limit))

    @staticmethod
    def _clean(value):
        value = float(value)
        if abs(value) < 1e-4:
            return 0.0
        return round(value, 4)

    # ------------------------------------------------------------------
    # 閃避判定（會被 zombies.py / main.py 呼叫）
    # ------------------------------------------------------------------
    @staticmethod
    def is_safe(attack_dir, state) -> bool:
        """呢個 state 擋唔擋得住呢個攻擊方向？

        attack_dir ∈ {"left","right","high","low"}（亦接受 "up"/"down" 等別名）。
        state 可以係 "left" 呢類字串，或者 process() 回傳嘅 dict。
        規則：left→left、right→right、high→duck、low→側身（left/right/lean）或 duck。
        """
        if attack_dir is None:
            return False
        direction = str(attack_dir).strip().lower()
        direction = _ATTACK_ALIASES.get(direction, direction)
        if direction not in _SAFE_MAP:
            return False
        return _coerce_state(state) in _SAFE_MAP[direction]

    # 方便 zombies.py 一次過問一疊攻擊
    @classmethod
    def safe_flags(cls, attack_dirs, state):
        """回傳 [(attack_dir, is_safe), ...]，順序跟輸入。"""
        return [(d, cls.is_safe(d, state)) for d in (attack_dirs or [])]

    # ------------------------------------------------------------------
    # Debug 顯示（純覆蓋層，唔會 init display）
    # ------------------------------------------------------------------
    _STATE_COLORS = {
        STATE_NONE: (150, 150, 150),
        STATE_LEFT: (90, 200, 255),
        STATE_RIGHT: (255, 180, 90),
        STATE_DUCK: (120, 255, 140),
        STATE_LEAN: (230, 140, 255),
    }

    def _font(self, size=18, bold=False):
        if pygame is None:
            return None
        key = (int(size), bool(bold))
        cache = getattr(self, "_font_cache", None)
        if cache is None:
            cache = self._font_cache = {}
        if key not in cache:
            try:
                pygame.font.init()
                cache[key] = pygame.font.SysFont("consolas", int(size), bold=bold)
            except Exception:
                try:
                    cache[key] = pygame.font.Font(None, int(size))
                except Exception:
                    cache[key] = None
        return cache[key]

    def _text(self, text, size=18, color=(235, 235, 235), bold=False):
        font = self._font(size, bold)
        if font is None:
            return None
        try:
            return font.render(str(text), True, color)
        except Exception:
            return None

    def draw(self, surface, state, w, h):
        """喺 surface 左上畫 debug 面板：目前 state、dx/dy、傾角、校準進度。

        state 可以係 process() 回傳嘅 dict，或者純字串。唔會 init display。
        """
        if pygame is None or surface is None:
            return False
        if w is None or h is None:
            try:
                w, h = surface.get_size()
            except Exception:
                return False

        if isinstance(state, dict):
            st = _coerce_state(state.get("state"))
            dx = _safe_float(state.get("dx", self._dx))
            dy = _safe_float(state.get("dy", self._dy))
        else:
            st = _coerce_state(state)
            dx, dy = self._dx, self._dy

        color = self._STATE_COLORS.get(st, (200, 200, 200))
        panel_w, panel_h = 286, 146
        x0, y0 = 12, 12

        try:
            panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
            panel.fill((10, 12, 18, 168))
            surface.blit(panel, (x0, y0))
            pygame.draw.rect(surface, color, (x0, y0, panel_w, panel_h), 2, border_radius=6)
        except Exception:
            pass

        lines = [
            ("DODGE: %s" % st.upper(), color, 22, True),
            ("dx %s   dy %s" % (_fmt_signed(dx), _fmt_signed(dy)), (225, 225, 225), 17, False),
            ("tilt %s deg" % _fmt_signed(self._tilt, 1), (200, 200, 200), 16, False),
        ]
        if not self.calibrated:
            got, need = self.calibration_progress
            lines.append(("CALIBRATING %d/%d" % (got, need), (255, 220, 120), 16, False))
        else:
            lines.append(("thr x%.2f y%.2f %.0fdeg  L=%s"
                          % (self.dx_threshold, self.dy_threshold, self.tilt_threshold,
                             "+x" if self._own_left_sign > 0 else "-x"),
                          (170, 170, 170), 14, False))

        text_y = y0 + 8
        for text, col, size, bold in lines:
            surf = self._text(text, size, col, bold)
            if surf is not None:
                try:
                    surface.blit(surf, (x0 + 10, text_y))
                except Exception:
                    pass
            text_y += size + 6

        # 兩條小 bar：dx / dy 相對 threshold
        bar_x, bar_w, bar_h = x0 + 10, panel_w - 20, 6
        self._draw_bar(surface, bar_x, y0 + panel_h - 30, bar_w, bar_h,
                       dx, self.dx_threshold, color)
        self._draw_bar(surface, bar_x, y0 + panel_h - 14, bar_w, bar_h,
                       dy, self.dy_threshold, (240, 210, 110))
        return True

    @staticmethod
    def _draw_bar(surface, x, y, w, h, value, threshold, color):
        try:
            pygame.draw.rect(surface, (55, 60, 70), (x, y, w, h), border_radius=3)
            mid = x + w * 0.5
            pygame.draw.line(surface, (110, 115, 125), (mid, y - 2), (mid, y + h + 2), 1)
            span = max(threshold * 2.0, 1e-6)
            frac = max(-1.0, min(1.0, float(value) / span))
            end = mid + (w * 0.5) * frac
            if abs(end - mid) >= 1:
                pygame.draw.rect(surface, color,
                                 (min(mid, end), y, abs(end - mid), h), border_radius=3)
            # threshold 刻度
            tick = (w * 0.5) * (float(threshold) / span)
            for sign in (-1.0, 1.0):
                tx = mid + sign * tick
                pygame.draw.line(surface, (200, 90, 90), (tx, y - 2), (tx, y + h + 2), 1)
        except Exception:
            pass

    # ------------------------------------------------------------------
    def _log(self, message):
        if not self.verbose:
            return
        try:
            self.log_fn("[dodge] " + message)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 收工
    # ------------------------------------------------------------------
    def close(self):
        """釋放 MediaPipe landmarker（main.py 收機時 call；重覆 call 都冇事）。"""
        landmarker, self._landmarker = self._landmarker, None
        if landmarker is None:
            return
        if self._landmarker_from_models:
            return          # 由 models.py 建，交返畀佢自己管
        try:
            landmarker.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 自我測試：餵合成 pose landmarks，逐個動作驗證（唔需要 mediapipe / webcam）
# ---------------------------------------------------------------------------

def _synthetic_pose(cx=0.50, cy=0.55, head_dy=0.0, tilt_deg=0.0,
                    shoulder_span=0.16, aspect=_DEFAULT_ASPECT, jitter=0.0, seed=0):
    """砌一組 33 個 landmark。

    cx/cy  = 肩膀中心（normalized 畫面座標）；head_dy > 0 = 頭部向下移；
    tilt_deg = 兩肩中線視覺傾斜角（正 = 左肩低過右肩，即畫面右上到左下）。
    真實正面鏡頭（冇 flip）：玩家嘅左肩 (11) 會出現喺畫面右邊（x 較大）。
    """
    rng = np.random.RandomState(seed)
    arr = np.zeros((33, 4), dtype=np.float32)
    arr[:, 3] = 1.0

    ang = math.radians(tilt_deg)
    half_u = shoulder_span * 0.5
    # 真‧pixel 空間旋轉：pixel dy = pixel dx 尺度 × tan(ang)
    # normalized 之後 y 要 ×aspect（因為 _tilt_deg() 計角度時會 ÷aspect）
    lu = half_u * math.cos(ang)
    lv = half_u * math.sin(ang) * aspect
    ru = -half_u * math.cos(ang)
    rv = -half_u * math.sin(ang) * aspect

    # 左肩 = 玩家左邊 = 畫面右邊
    arr[LEFT_SHOULDER_IDX] = [cx + lu, cy + lv, 0.0, 1.0]
    # 右肩 = 玩家右邊 = 畫面左邊
    arr[RIGHT_SHOULDER_IDX] = [cx + ru, cy + rv, 0.0, 1.0]

    head_y = cy - 0.20 + head_dy
    arr[HEAD_IDX] = [cx, head_y, 0.0, 1.0]

    if jitter > 0:
        arr[:13, :2] += rng.uniform(-jitter, jitter, size=(13, 2))
    return arr


class _FakeProto:
    """模擬 MediaPipe proto 風格嘅 NormalizedLandmarkList（有 .landmark）。"""

    def __init__(self, arr):
        self.landmark = [
            type("LM", (), {"x": float(r[0]), "y": float(r[1]),
                            "z": float(r[2]), "visibility": float(r[3])})()
            for r in arr
        ]


def _run_self_test():
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # Windows console 中文/符號唔會爆
    except Exception:
        pass

    print("=" * 62)
    print("dodge.py self test (synthetic pose landmarks, no webcam)")
    print("=" * 62)

    det = DodgeDetector(load_model=False, calib_frames=30)

    # --- 1. 校準：30 幀正中站立 ---
    done = False
    for i in range(30):
        done = det.calibrate(_synthetic_pose(seed=i, jitter=0.002))
    print("[1] calibrate 30 frames -> completed =", done, "| baseline cx=%.4f head_y=%.4f"
          % (det._cx0, det._head_y0))
    assert done and det.calibrated

    def feed(pose, frames=12, t0=100.0, dt=1.0 / 30.0):
        out = None
        for i in range(frames):
            out = det.process(pose, timestamp=t0 + i * dt)
        return out

    # --- 2. 正中站立 ---
    res = feed(_synthetic_pose(seed=100))
    print("[2] center         ->", res)
    assert res["state"] == "none", res

    # --- 3. 向左（玩家自己嘅左）側移 0.12 ---
    res = feed(_synthetic_pose(cx=0.62, seed=101), t0=200.0)
    print("[3] body shift +x  ->", res)
    assert res["state"] == "left" and res["dx"] > 0.08, res
    assert det.is_safe("left", res) is True
    assert det.is_safe("right", res) is False

    # --- 4. 向右側移 ---
    res = feed(_synthetic_pose(cx=0.38, seed=102), t0=300.0)
    print("[4] body shift -x  ->", res)
    assert res["state"] == "right" and res["dx"] < -0.08, res
    assert det.is_safe("right", res) is True
    assert det.is_safe("left", res) is False

    # --- 5. 低頭 / 蹲 ---
    res = feed(_synthetic_pose(head_dy=0.14, seed=103), t0=400.0)
    print("[5] head drops     ->", res)
    assert res["state"] == "duck" and res["dy"] > 0.08, res
    assert det.is_safe("high", res) is True
    assert det.is_safe("low", res) is True

    # --- 6. 側身 22 度：有方向，向左傾 = 閃左 ---
    # 舊版一律出 "lean"（無方向），但 left/right 攻擊只收 left/right，
    # 所以玩家照住「上身傾側」做完全閃唔到左右攻擊。而家 tilt 有方向。
    res = feed(_synthetic_pose(tilt_deg=22.0, seed=104), t0=500.0)
    print("[6] lean left      ->", res)
    assert res["state"] == "left", (res, det._tilt)
    assert det.is_safe("left", res) is True
    assert det.is_safe("right", res) is False

    # 6b. 反方向側身 = 閃右
    res = feed(_synthetic_pose(tilt_deg=-22.0, seed=105), t0=520.0)
    print("[6b] lean right    ->", res)
    assert res["state"] == "right", (res, det._tilt)
    assert det.is_safe("right", res) is True
    assert det.is_safe("left", res) is False

    # 6c. [改動] low 已收窄成只收 duck，所以 lean 唔再擋得到 low。
    #     呢度由 True 改成 False，係刻意反映新規則，唔係為咗過測試。
    assert det.is_safe("low", "lean") is False
    assert det.is_safe("high", "lean") is False

    # 6d. [改動] 體感側身出嘅 left / right 亦唔再閃得到 low（只有 duck 得）。
    #     舊版呢兩條係 True，收窄 low 之後必須變 False，否則兩份規則表
    #     唔一致。代價已同用戶確認（m07404）。
    res_l = feed(_synthetic_pose(tilt_deg=22.0, seed=106), t0=530.0)
    res_r = feed(_synthetic_pose(tilt_deg=-22.0, seed=107), t0=540.0)
    assert res_l["state"] == "left", res_l
    assert res_r["state"] == "right", res_r
    assert det.is_safe("low", res_l) is False, "側身唔應該再閃到 low"
    assert det.is_safe("low", res_r) is False, "側身唔應該再閃到 low"
    print("[6d] lean -> low safe:", det.is_safe("low", res_l),
          det.is_safe("low", res_r), "(收窄後應為 False False)")

    # --- 7. 小幅郁動 / 噪音：唔應該誤判（deadzone + smoothing） ---
    out = None
    for i in range(40):
        out = det.process(_synthetic_pose(cx=0.50 + 0.03 * math.sin(i * 0.7),
                                          head_dy=0.03 * math.cos(i * 0.5),
                                          tilt_deg=4.0 * math.sin(i * 0.4),
                                          seed=200 + i, jitter=0.003),
                          timestamp=600.0 + i / 30.0)
    print("[7] small wobble   ->", out)
    assert out["state"] == "none", out

    # --- 8. is_safe 全表 ---
    # [改動] low 已收窄成只收 duck。舊版呢度 low 對 lean/left/right 全部
    # True（因為 "low" 收四個姿勢 → 亂郁 80% 閃得開），而家全部 False。
    # 別名 down（= low）跟住變：down + lean 亦 False，down + duck True。
    cases = [
        ("left", "left", True), ("left", "right", False), ("left", "none", False),
        ("right", "right", True), ("right", "duck", False),
        ("high", "duck", True), ("high", "lean", False), ("high", "none", False),
        ("low", "lean", False), ("low", "duck", True), ("low", "left", False),
        ("low", "right", False), ("low", "none", False),
        ("up", "duck", True), ("down", "duck", True),        # 別名
        ("down", "lean", False),                             # 別名 low + 側身 = 唔算
        ("", "duck", False), (None, "duck", False),
    ]
    bad = []
    for attack, st, want in cases:
        got = DodgeDetector.is_safe(attack, st)
        got_mod = is_safe(attack, st)
        got_dict = DodgeDetector.is_safe(attack, {"state": st, "dx": 0.0, "dy": 0.0})
        if got != want or got_mod != want or got_dict != want:
            bad.append((attack, st, want, got, got_mod, got_dict))
    print("[8] is_safe %d cases -> %s" % (len(cases), "OK" if not bad else "FAIL %s" % bad))
    assert not bad, bad

    # --- 9. 轉用鏡像 frame 嘅情況（main 若果 cv2.flip 咗） ---
    det_m = DodgeDetector(load_model=False, mirror=True, calib_frames=10)
    for i in range(10):
        # 左肩 (11) 喺畫面左邊 = 已鏡像
        pose = _synthetic_pose(cx=0.50, seed=300 + i)
        pose[[LEFT_SHOULDER_IDX, RIGHT_SHOULDER_IDX]] = pose[[RIGHT_SHOULDER_IDX, LEFT_SHOULDER_IDX]]
        det_m.calibrate(pose)
    out = None
    for i in range(12):
        pose = _synthetic_pose(cx=0.38, seed=400 + i)   # 玩家向左 → 鏡像後畫面都係向左（x 變細）
        pose[[LEFT_SHOULDER_IDX, RIGHT_SHOULDER_IDX]] = pose[[RIGHT_SHOULDER_IDX, LEFT_SHOULDER_IDX]]
        out = det_m.process(pose, timestamp=700.0 + i / 30.0)
    print("[9] mirrored frame + shift ->", out)
    assert out["state"] == "left" and out["dx"] > 0.08, out

    # --- 10. draw() 唔可以 exception（冇 display 都畫得） ---
    if pygame is not None:
        try:
            surface = pygame.Surface((1280, 720))
            for st in STATES:
                det.draw(surface, {"state": st, "dx": 0.12, "dy": -0.03}, 1280, 720)
                det.draw(surface, st, 1280, 720)
            det.draw(surface, {"state": "duck"}, None, None)
            det.draw(None, "left", 1280, 720)     # 容忍 None surface
            print("[10] draw() x %d states -> OK" % len(STATES))
        except Exception as exc:
            print("[10] draw() -> FAIL", repr(exc))
            raise
    else:
        print("[10] pygame not installed -> draw() skipped")

    # --- 11. 雜格式輸入：dict / 4 欄位 / pose list / proto 風格 ---
    pose = _synthetic_pose(cx=0.62, seed=500)
    as_dict = [{"x": float(r[0]), "y": float(r[1]), "z": 0.0, "visibility": 1.0} for r in pose]
    out_dict = feed(as_dict, frames=12, t0=900.0)
    out_list = feed([pose], frames=12, t0=930.0)            # per-pose 嵌套 list
    out_proto = feed(_FakeProto(pose), frames=12, t0=960.0)  # 模擬 NormalizedLandmarkList
    print("[11] formats: dict=%s nested=%s proto=%s"
          % (out_dict["state"], out_list["state"], out_proto["state"]))
    assert out_dict["state"] == "left" and out_list["state"] == "left", (out_dict, out_list)
    assert out_proto["state"] == "left", out_proto

    # --- 12. 見唔到人 ---
    out = det.process(None, timestamp=950.0)
    print("[12] no pose       ->", out)
    assert out["state"] == "none" and out["dx"] == 0.0 and out["dy"] == 0.0

    # --- 13. 距離不變性：行遠咗（肩寬縮細）dx 唔應該跟住縮 ---
    near = DodgeDetector(load_model=False, calib_frames=10)
    far = DodgeDetector(load_model=False, calib_frames=10)
    for i in range(10):
        near.calibrate(_synthetic_pose(shoulder_span=0.16, seed=600 + i))
        far.calibrate(_synthetic_pose(shoulder_span=0.10, seed=600 + i))
    out_near = None
    out_far = None
    for i in range(12):
        out_near = near.process(_synthetic_pose(cx=0.60, shoulder_span=0.16, seed=700 + i),
                                timestamp=1000.0 + i / 30.0)
        out_far = far.process(_synthetic_pose(cx=0.60, shoulder_span=0.10, seed=700 + i),
                              timestamp=1000.0 + i / 30.0)
    rel_err = abs(out_far["dx"] - out_near["dx"]) / max(abs(out_near["dx"]), 1e-9)
    print("[13] distance invariance -> span0.16 dx=%+.4f | span0.10 dx=%+.4f | rel=%.1f%%"
          % (out_near["dx"], out_far["dx"], 100.0 * rel_err))
    assert rel_err < 0.15, (out_near, out_far, rel_err)
    assert out_near["state"] == "left" and out_far["state"] == "left", (out_near, out_far)

    # --- 14. 蹲低：快速整體下移 = 蹲（要偵測到）；慢速漂移 = 唔應該誤判 ---
    # 舊版只用「頭相對肩」量 dy，結果曲膝蹲低（頭+肩一齊下沉）完全偵測唔到，
    # 玩家照 README「蹲低」做都閃唔到 high 攻擊。而家用肩中心絕對高度補。
    det_t = DodgeDetector(load_model=False, calib_frames=10)
    for i in range(10):
        det_t.calibrate(_synthetic_pose(seed=800 + i))
    out = None
    for i in range(12):
        # 0.4 秒內成個上身下沉 0.12 = 真蹲低（頭相對肩仍然 0）
        out = det_t.process(_synthetic_pose(cx=0.50, cy=0.67, head_dy=0.0, seed=900 + i),
                            timestamp=1100.0 + i / 30.0)
    print("[14] fast crouch 0.12 -> state=%s dy=%+.4f crouch=%+.4f (thr %.3f)"
          % (out["state"], out["dy"], det_t._crouch, det_t.crouch_threshold))
    assert out["state"] == "duck", out
    assert det_t.is_safe("high", out) is True

    # 14b. 極慢漂移（鏡頭/坐姿十幾秒慢慢沉）唔應該當成蹲低。
    # 門檻 = 速度 × 時間常數：真蹲低（0.3~0.5s 沉 0.12）殘差 ≈ 0.11 遠超 0.06；
    # 慢漂移（30s 沉 0.12，v=0.004/s，τ≈4.2s）飽和殘差只 ≈ 0.017，唔會觸發。
    det_s = DodgeDetector(load_model=False, calib_frames=10)
    for i in range(10):
        det_s.calibrate(_synthetic_pose(seed=820 + i))
    out = None
    worst = 0.0
    n_slow = 900                             # 30 秒
    for i in range(n_slow):
        cy = 0.55 + 0.12 * (i / float(n_slow - 1))
        out = det_s.process(_synthetic_pose(cx=0.50, cy=cy, head_dy=0.0, seed=920 + i),
                            timestamp=1200.0 + i / 30.0)
        worst = max(worst, det_s._crouch)
    print("[14b] slow sink 0.12 over 30s -> state=%s peak_crouch=%+.4f (thr %.3f)"
          % (out["state"], worst, det_s.crouch_threshold))
    assert out["state"] != "duck", (out, det_s._crouch)
    assert worst < det_s.crouch_threshold, (worst, det_s.crouch_threshold)

    # --- 15. 慢速漂移會重新對中（坐姿慢慢移位唔會卡死） ---
    det_d = DodgeDetector(load_model=False, calib_frames=10)
    for i in range(10):
        det_d.calibrate(_synthetic_pose(seed=1000 + i))
    dxs = []
    states = set()
    for i in range(90):                      # 3 秒 @30fps
        out = det_d.process(_synthetic_pose(cx=0.52, seed=1100 + i),
                            timestamp=1200.0 + i / 30.0)
        dxs.append(out["dx"])
        states.add(out["state"])
    head_avg = sum(dxs[:10]) / 10.0
    tail_avg = sum(dxs[-10:]) / 10.0
    print("[15] slow drift re-center -> first10 dx=%+.4f last10 dx=%+.4f states=%s"
          % (head_avg, tail_avg, sorted(states)))
    assert states == {"none"}, sorted(states)
    assert abs(tail_avg) < abs(head_avg), (head_avg, tail_avg)

    # --- 16. 側身 + 頭自然下沉：唔可以被 duck 搶走 ---
    # 真人側身時肩線一斜，頭部 landmark 一定跟住跌落幾 %。舊版寫死
    # `if dy_on: candidate = duck`，於是「側左 20° + 頭沉 5%」被判成 duck，
    # LEFT 攻擊照樣中招 —— 玩家做足指示都閃唔到，就係「左右閃避冇反應」。
    # 而家改成按超標倍率競爭；但 crouch（肩中心絕對下沉）冇歧義，直接判 duck。
    def fresh():
        d = DodgeDetector(load_model=False, calib_frames=10)
        for i in range(10):
            d.calibrate(_synthetic_pose(seed=1200 + i))
        return d

    compete = [
        # (說明, pose kwargs, 期望 state)
        ("lean 20 only",        dict(tilt_deg=20.0), "left"),
        ("lean 20 + head 5%",   dict(tilt_deg=20.0, head_dy=0.05), "left"),
        ("lean 20 + head 8%",   dict(tilt_deg=20.0, head_dy=0.08), "left"),
        ("lean -20 + head 8%",  dict(tilt_deg=-20.0, head_dy=0.08), "right"),
        ("crouch only 0.11",    dict(cy=0.66), "duck"),
        ("crouch 0.11 + lean20", dict(cy=0.66, tilt_deg=20.0), "duck"),
        ("deep crouch + lean30", dict(cy=0.70, tilt_deg=30.0), "duck"),
        ("shift 0.12 + head 8%", dict(cx=0.62, head_dy=0.08), "left"),
        # 【2026-12 更新】dy_threshold 由 0.045 調到 0.090，所以「淨係低頭
        # 8%」已經唔再過門檻 —— 呢個係【刻意】嘅：真鏡頭實測玩家坐定定
        # 瞄準時，頭部 y 相對肩膀嘅抖動 p90 已經係 +0.062、最高 +0.072，
        # 8% 完全喺雜訊範圍內。要低頭 10% 先算「真係蹲」。
        ("head 10% alone",      dict(head_dy=0.10), "duck"),
    ]
    bad = []
    for label, kwargs, want in compete:
        d = fresh()
        out = None
        for i in range(8):
            out = d.process(_synthetic_pose(seed=1300 + i, **kwargs),
                            timestamp=1400.0 + i / 30.0)
        got = out["state"]
        if got != want:
            bad.append((label, got, want))
    print("[16] action competition -> %d cases, %d bad %s"
          % (len(compete), len(bad), bad if bad else ""))
    assert not bad, bad
    # 側身一定要閃得到對應嘅左右攻擊（呢個係原本投訴）
    d = fresh()
    out = None
    for i in range(8):
        out = d.process(_synthetic_pose(tilt_deg=20.0, head_dy=0.08, seed=1400 + i),
                        timestamp=1500.0 + i / 30.0)
    assert d.is_safe("left", out) is True, out
    assert d.is_safe("right", out) is False, out

    # --- 17. 蹲低要保持得住（FAR 預警就蹲，撐到攻擊落下） ---
    # 舊版 baseline 唔理 state 一路慢速跟，玩家一蹲低 baseline 就追上，
    # raw_crouch 指數衰減（τ≈4.2s），實測：
    #     duration=5.0s crouch=0.08 → 第 3.8s 甩，落下時 none → HIGH 照中
    #     duration=7.0s crouch=0.10 → 第 4.7s 甩 → HIGH 照中
    # 即係「企定定蹲住等攻擊」反而最快失效。而家 duck 期間 baseline 只
    # 以 1/8 速度跟（時間常數 ~34s），蹲到 5.4s 都追唔到 20%，所以照樣
    # 保持得住 —— 但同時唔會再出現「坐住打機永久卡 duck」。
    #
    # 【2026-12】drop 全部由 <0.08 提高到 >=0.10：門檻已經係 0.090，
    # 0.08 嘅蹲低本來就唔應該入 duck（真鏡頭靜坐抖動已經有 0.072）。
    # 呢三個數仍然模擬「淺蹲 / 中蹲 / 深蹲」，只係對齊返新門檻。
    for drop, hold_s in ((0.10, 5.4), (0.12, 5.4), (0.16, 5.4)):
        d = fresh()
        out = None
        n = int(hold_s * 30.0)
        for i in range(n):
            out = d.process(_synthetic_pose(cx=0.50, cy=0.55 + drop, head_dy=0.0,
                                            seed=1500 + i),
                            timestamp=1600.0 + i / 30.0)
        assert out["state"] == "duck", (drop, hold_s, out)
        assert d.is_safe("high", out) is True, (drop, out)
    print("[17] hold crouch %.1fs x3 drops -> OK (FAR 預警蹲到落下都閃到)" % hold_s)

    # 17b. 起身要即刻返中性，再蹲要即刻認得（唔可以卡死喺 duck）。
    d = fresh()
    for i in range(int(6.0 * 30.0)):
        d.process(_synthetic_pose(cx=0.50, cy=0.71, seed=1600 + i),
                  timestamp=1700.0 + i / 30.0)
    back = None
    for i in range(int(2.0 * 30.0)):
        out = d.process(_synthetic_pose(cx=0.50, cy=0.55, seed=1700 + i),
                        timestamp=1750.0 + i / 30.0)
        if out["state"] == "none" and back is None:
            back = i / 30.0
    assert back is not None and back < 0.4, back
    again = None
    for i in range(int(2.0 * 30.0)):
        out = d.process(_synthetic_pose(cx=0.50, cy=0.71, seed=1800 + i),
                        timestamp=1800.0 + i / 30.0)
        if out["state"] == "duck" and again is None:
            again = i / 30.0
    assert again is not None and again < 0.3, again
    print("[17b] stand up %.2fs / re-crouch %.2fs -> OK (唔會卡死)" % (back, again))

    # --- 18. 持續偏差要重新對中（唔可以永遠卡死喺同一個方向） ---
    # 玩家唔會永遠企喺校準嗰一點：行開半步、坐低少少、側身企，都會長時間過門檻。
    # 舊版一旦入咗 left/right/duck，`quiet` 就永遠唔成立（佢要求 state==none），
    # baseline 故此永不漂移 → 永久卡死。實測（30 秒持續偏差，數最後 3 秒 90 幀）：
    #     cx=0.60（只係行開半步）-> {'left': 90}
    #     cy=0.61（只係坐低 6%） -> {'right': 90}   ← 荒謬，方向係校準雜訊
    #     tilt=12°（只係側身企） -> {'left': 90}
    # 卡死之後 is_safe 會答錯（實測卡死 left 時 is_safe("right") == False），
    # 即係玩家之後點閃都會中招 —— 比「閃唔到」更差。
    #
    # 而家：淺動作（< re_center_margin 倍門檻）持續夠 dodge_hold_max(10 秒) 就
    # 把 baseline 拉過去，10 秒長過任何一次攻擊週期，所以「蹲住等攻擊」唔受影響
    #（[17] 就係守呢條）。深動作（側 30°、深蹲 20%）永不吸收。
    def run_for(det, pose_fn, seconds, start, count_tail=60):
        tail = {}
        n = int(seconds * 30.0)
        for i in range(n):
            out = det.process(pose_fn(i), timestamp=start + i / 30.0)
            if i >= n - count_tail:
                tail[out["state"]] = tail.get(out["state"], 0) + 1
        return tail

    # 18a: 只係行開半步（cx 0.50 -> 0.56，dx 1.33 倍門檻，屬「淺」）
    #      16 秒後要靜落嚟，唔可以永遠 left
    d = fresh()
    tail = run_for(d, lambda i: _synthetic_pose(cx=0.56, cy=0.55, seed=2000 + i),
                   16.0, 2000.0)
    assert tail.get("none", 0) >= 58, tail
    off_side = tail
    # 18b: 只係坐低 0.10（crouch 1.67 倍門檻，屬「淺」）—— 唔可以永遠 duck
    d = fresh()
    tail = run_for(d, lambda i: _synthetic_pose(cx=0.50, cy=0.65, seed=2100 + i),
                   16.0, 2100.0)
    assert tail.get("none", 0) >= 58, tail
    sat_down = tail
    # 18c: 真係側 30°（3 倍門檻）—— 呢個係真動作，唔准被吸收
    d = fresh()
    tail = run_for(d, lambda i: _synthetic_pose(cx=0.50, cy=0.55, tilt_deg=30.0,
                                                seed=2200 + i),
                   16.0, 2200.0)
    assert tail.get("left", 0) >= 58, tail
    deep_lean = tail
    print("[18] sustained shallow re-center -> walk aside %s / sit down %s | "
          "deep lean kept %s"
          % (off_side, sat_down, deep_lean))

    print("-" * 62)
    print("ALL CHECKS PASSED")
    print("=" * 62)
    return True


if __name__ == "__main__":
    _run_self_test()
