"""emotion.py — 事件觸發式面部情緒採樣 + CSV 匯出（Event-Triggered Emotion Telemetry）

本模組只負責「事件觸發式情緒採樣 + 匯出 CSV」，不碰鏡頭、不寫主循環、不參與遊戲判定。
它是一條旁路：即使 MediaPipe 載入失敗，`note()` / `index()` / `save_csv()` 仍然可用。

────────────────────────────────────────────────────────────────────
設計
────────────────────────────────────────────────────────────────────

1. 事件取窗，而非連續判斷情緒
   Face Landmarker 以 ~30 Hz 產出 52 維 blendshape。我們把每一幀寫入 30 幀的
   前置環形緩衝；事件發生時切出前 30 幀 + 後 30 幀（共約 60 幀）的窗口，
   只對窗口內的樣本做統計。遊戲每幀應該呼叫 `note(None, t, blendshapes)`，
   事件發生時才呼叫 `note("hit", t, blendshapes)`。

   | 事件      | 特徵                              | 指標          |
   |----------|-----------------------------------|--------------|
   | blackout | eyeWide, browInnerUp, jawOpen     | startle      |
   | hit      | browDown, mouthFrown, noseSneer   | frustration  |
   | headshot | mouthSmile, cheekSquint           | joy          |

2. 彈性比對 category_name
   MediaPipe 的實際名稱是 camelCase 且左右分開：eyeWideLeft / eyeWideRight /
   browDownLeft / mouthSmileLeft / cheekSquintRight …… 因此我們把名稱正規化
   （小寫、去掉非英數字）後用 `startswith` 比對，取同一特徵各子類的**最大值**
   （取 max 而非 mean：單邊被手／陰影遮擋時，可見的一邊仍然可靠）。
   大小寫、`_`、空格、`.category_name` / dict / tuple 等輸入形式全部容錯。

3. 誠實的效度聲明
   blendshape 係「面部肌肉形變的回歸分數」，唔係情緒本身。本模組輸出
   facial action intensity，`startle / frustration / joy` 只係操作性命名。
   嚴禁跨人比較絕對值，只能做組內相對比較（同一人、同一次 session 的變化）。

────────────────────────────────────────────────────────────────────
用法
────────────────────────────────────────────────────────────────────

    from emotion import EmotionTelemetry

    tel = EmotionTelemetry()

    while running:                       # 主循環由別人的 main.py 擁有，這裡只是示範
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # MediaPipe 要 RGB
        tel.detect(rgb, timestamp_ms)                  # 內部自動餵樣本
        # 或者自己餵：
        #   tel.note(None, t_sec, blendshapes)         # 普通幀
        #   tel.note("headshot", t_sec, blendshapes)   # 事件幀

    print(tel.index())        # {'startle': .., 'frustration': .., 'joy': ..}
    tel.save_csv()            # → <專案目錄>/emotion.csv
"""

from __future__ import annotations

import os
import shutil
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "EmotionTelemetry",
    "EVENTS",
    "EVENT_FEATURES",
    "INDEX_WEIGHTS",
    "NORM_REF",
    "FEATURES",
    "CSV_COLUMNS",
    "DEFAULT_CSV_PATH",
    "DEFAULT_MODEL_PATH",
    "blendshape_map",
    "feature_score",
    "extract_features",
    "compute_index",
]

# ── 路徑 ────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "face_landmarker.task"
DEFAULT_CSV_PATH = PROJECT_DIR / "emotion.csv"

#: 官方 float16 face_landmarker（只在 models/ 與 assets/models/ 都沒有檔案時才下載）
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
#: 專案自帶的模型（Web 版已本地化，直接複製即可，零網絡）
LOCAL_MODEL_PATH = PROJECT_DIR / "assets" / "models" / "face_landmarker.task"

# ── 可選依賴：缺任何一個都不應該讓 import 失敗 ──────────────────────
try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None  # type: ignore[assignment]

_MP_ERROR: Optional[BaseException] = None
mp = None
mp_python = None
mp_vision = None
try:
    import mediapipe as mp  # noqa: F401
    from mediapipe.tasks import python as mp_python  # type: ignore[no-redef]
    from mediapipe.tasks.python import vision as mp_vision  # type: ignore[no-redef]
except Exception as exc:  # pragma: no cover - 環境無 mediapipe 時走這裡
    _MP_ERROR = exc
    mp = None
    mp_python = None
    mp_vision = None

try:
    import pygame  # 只供 draw() 用，缺了也能跑
except Exception:  # pragma: no cover
    pygame = None  # type: ignore[assignment]

# 同資料夾若有 models.py（其他 agent 維護的模型層），優先用它；沒有就自己處理。
try:
    from models import (  # type: ignore[import-not-found]
        get_model_path as _models_get_path,
        create_landmarker as _models_create_landmarker,
    )

    _models_layer = True
except Exception:  # pragma: no cover - 沒 models.py 或它壞掉時走這裡
    _models_get_path = None
    _models_create_landmarker = None
    _models_layer = False


# ── 規格常數 ────────────────────────────────────────────────────────

#: 本模組承認的事件種類（只此三個）
EVENTS = frozenset({"blackout", "hit", "headshot"})

#: 事件 → (目標指標, 特徵清單)
EVENT_FEATURES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "blackout": ("startle", ("eyeWide", "browInnerUp", "jawOpen")),
    "hit": ("frustration", ("browDown", "mouthFrown", "noseSneer")),
    "headshot": ("joy", ("mouthSmile", "cheekSquint")),
}

#: 其他 agent 可能沿用 README / JS 版的事件名，這裡做別名，避免整合時打架
EVENT_ALIASES: Dict[str, str] = {
    "blackout": "blackout",
    "jumpscare": "blackout",
    "hit": "hit",
    "playerhit": "hit",
    "knockdown": "hit",
    "headshot": "headshot",
    "zombiekill": "headshot",
    "kill": "headshot",
}

#: 指標 → 特徵權重（每組權重和為 1.0，所以是真正的加權平均）
INDEX_WEIGHTS: Dict[str, Dict[str, float]] = {
    "startle": {"eyeWide": 0.40, "browInnerUp": 0.30, "jawOpen": 0.30},
    "frustration": {"browDown": 0.45, "mouthFrown": 0.35, "noseSneer": 0.20},
    "joy": {"mouthSmile": 0.60, "cheekSquint": 0.40},
}

#: 正規化參考值：組成特徵都到 0.8 分 => 指標 1.0
#: （MediaPipe 真實表情常見 0.3~0.8，用 1.0 當分母會讓指數永遠偏低）
NORM_REF: Dict[str, float] = {"startle": 0.80, "frustration": 0.80, "joy": 0.80}

#: 八個被追蹤的基礎特徵
FEATURES = (
    "eyeWide",
    "browInnerUp",
    "jawOpen",
    "browDown",
    "mouthFrown",
    "noseSneer",
    "mouthSmile",
    "cheekSquint",
)

#: CSV 欄位（規格指定，順序固定）
CSV_COLUMNS = ["t", "event", "feature", "value", "startle", "frustration", "joy"]

#: 事件前 / 後各取幾幀
PRE_FRAMES = 30
POST_FRAMES = 30

#: 保留最近多少個事件窗（避免長局爆記憶體）
MAX_WINDOWS = 400
#: index() 每個指標最多平均最近多少個同類事件窗
INDEX_WINDOWS = 5
#: rows 上限（每窗 60 幀 × 2~3 特徵 ≈ 120~180 行）
MAX_ROWS = 200_000
#: 兩幀相隔超過這個秒數就當新一段，自動結算未完成的窗口
STALE_GAP_S = 1.5


# ── 小工具 ──────────────────────────────────────────────────────────

def _norm(name: Any) -> str:
    """把 category_name 正規化成可比較的 key：小寫、只留英數字。

    'eyeWideLeft' -> 'eyewideleft'；'eye_wide.Right' -> 'eyewideright'
    """
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _clamp01(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    if f != f:  # NaN
        return 0.0
    return 0.0 if f < 0.0 else (1.0 if f > 1.0 else f)


def _r(v: Any, nd: int = 3) -> float:
    try:
        return round(float(v) + 0.0, nd)
    except (TypeError, ValueError):
        return 0.0


def _read_category(item: Any) -> Optional[Tuple[str, float]]:
    """從一項 category 抽出 (name, score)，兼容 protobuf / dict / tuple / 一般物件。"""
    if item is None:
        return None

    # tuple / list: ("eyeWideLeft", 0.8)
    if isinstance(item, (tuple, list)):
        if len(item) >= 2:
            try:
                return str(item[0]), float(item[1])
            except (TypeError, ValueError):
                return None
        return None

    name = None
    score = None
    # MediaPipe protobuf: Category(category_name=..., score=...)
    if hasattr(item, "category_name"):
        name = getattr(item, "category_name", None)
        score = getattr(item, "score", None)
    # dict 形式
    if name is None and isinstance(item, dict):
        name = item.get("category_name") or item.get("name") or item.get("label")
        score = item.get("score", item.get("value"))
    # 一般物件
    if name is None:
        for attr in ("name", "label", "display_name"):
            if hasattr(item, attr):
                name = getattr(item, attr)
                break
        if score is None:
            for attr in ("score", "value", "confidence"):
                if hasattr(item, attr):
                    score = getattr(item, attr)
                    break
    if name is None:
        return None
    try:
        return str(name), float(score if score is not None else 0.0)
    except (TypeError, ValueError):
        return None


def blendshape_map(blendshapes: Any) -> Dict[str, float]:
    """把 MediaPipe 的 category list（或 dict）轉成 {正規化名: 分數}。

    分數一律換算成 0~1；若輸入明顯係 0~100 的百分比（最大 > 1.5），自動除 100。
    """
    out: Dict[str, float] = {}
    if not blendshapes:
        return out

    pairs: List[Tuple[str, float]] = []

    if isinstance(blendshapes, dict):
        for k, v in blendshapes.items():
            # 容許 {"eyeWideLeft": {"score": 0.8}} 這種二層 dict
            if isinstance(v, dict):
                v = v.get("score", v.get("value", 0.0))
            elif hasattr(v, "score"):
                v = getattr(v, "score")
            try:
                pairs.append((str(k), float(v)))
            except (TypeError, ValueError):
                continue
    else:
        try:
            items = list(blendshapes)
        except TypeError:
            return out
        for item in items:
            pair = _read_category(item)
            if pair is not None:
                pairs.append(pair)

    if not pairs:
        return out

    scale = 1.0
    try:
        if max(v for _, v in pairs) > 1.5:  # 百分比輸入
            scale = 1.0 / 100.0
    except ValueError:
        pass

    for name, val in pairs:
        key = _norm(name)
        if not key:
            continue
        score = _clamp01(val * scale)
        # 同名重複出現時取最大
        if key not in out or score > out[key]:
            out[key] = score
    return out


def feature_score(bs_map: Dict[str, float], feature: str) -> float:
    """以 startswith 彈性比對取某特徵的分數（eyeWideLeft/Right 一類取 max）。"""
    if not bs_map:
        return 0.0
    prefix = _norm(feature)
    if not prefix:
        return 0.0

    best: Optional[float] = bs_map.get(prefix)
    for k, v in bs_map.items():
        if k != prefix and k.startswith(prefix):
            if best is None or v > best:
                best = v
    return _clamp01(best) if best is not None else 0.0


def extract_features(blendshapes: Any) -> Dict[str, float]:
    """一次抽齊八個特徵；任何一項沒有對應的 category_name 就記 0。"""
    # 已經係 {feature: score} 的乾淨形式（模擬模式 / 測試常用）
    if isinstance(blendshapes, dict) and blendshapes:
        if all(f in blendshapes for f in FEATURES) and all(
            isinstance(v, (int, float)) for v in blendshapes.values()
        ):
            return {f: _clamp01(blendshapes.get(f, 0.0)) for f in FEATURES}

    bs_map = blendshape_map(blendshapes)
    return {f: feature_score(bs_map, f) for f in FEATURES}


def compute_index(features: Dict[str, float]) -> Dict[str, float]:
    """單幀三個指標：加權平均 → 除以 NORM_REF 正規化 → clamp 到 0..1。"""
    out: Dict[str, float] = {}
    for index_name, weights in INDEX_WEIGHTS.items():
        acc = 0.0
        for feature, w in weights.items():
            acc += w * _clamp01(features.get(feature, 0.0))
        ref = NORM_REF.get(index_name, 0.8) or 0.8
        out[index_name] = _clamp01(acc / ref)
    return out


# ── 事件窗 ──────────────────────────────────────────────────────────

class _EventWindow:
    """一個事件的前後取樣窗口（前 30 幀 + 後 30 幀）。純資料容器。"""

    __slots__ = ("event", "index_name", "features", "t_event", "samples", "n_post", "closed")

    def __init__(self, event: str, index_name: str, features: Tuple[str, ...], t_event: float):
        self.event = event
        self.index_name = index_name
        self.features = tuple(features)
        self.t_event = float(t_event)
        self.samples: List[Dict[str, Any]] = []
        self.n_post = 0
        self.closed = False

    def add(self, t_sec: float, features: Dict[str, float]) -> None:
        self.samples.append(
            {
                "t": float(t_sec),
                "features": features,
                "index": compute_index(features),
            }
        )

    def add_post(self, t_sec: float, features: Dict[str, float]) -> bool:
        """加入一幀事件後樣本；窗口滿了就回傳 True。"""
        if self.closed or self.n_post >= POST_FRAMES:
            return True
        self.n_post += 1
        self.add(t_sec, features)
        return self.n_post >= POST_FRAMES

    def response_samples(self) -> List[Dict[str, Any]]:
        """事件後（含事件幀）的樣本；事件前的幀只作基線，不參與反應平均。"""
        if self.n_post <= 0:
            return []
        return self.samples[max(0, len(self.samples) - self.n_post):]

    def baseline_samples(self) -> List[Dict[str, Any]]:
        """事件前的樣本（前置 30 幀）。"""
        return self.samples[: max(0, len(self.samples) - self.n_post)]

    def response_value(self, key: Optional[str] = None, smooth: int = 3) -> float:
        """事件後反應的穩健峰值（smoothed peak amplitude）。

        為什麼用峰值而不是窗口平均：事件觸發的表情通常只持續 3~15 幀，用 30 幀
        窗口取平均會把峰值稀釋到接近 0（實測 0.9 的表情被攤平成 0.07）。情緒反應
        量測的標準做法就是 peak amplitude / AUC，這裡取「3 幀滑動平均後的最大值」，
        既保留峰值又壓掉單幀 jitter。
        """
        key = key or self.index_name
        pool = self.response_samples()
        if not pool:
            return 0.0

        values = [s["index"].get(key, 0.0) for s in pool]
        smooth = max(1, int(smooth))
        if smooth == 1 or len(values) <= smooth:
            return _clamp01(max(values))

        # 邊緣用「己方窗口」計算，避免頭尾被短窗低估
        best = 0.0
        half = smooth // 2
        n = len(values)
        for i in range(n):
            lo = max(0, i - half)
            hi = min(n, lo + smooth)
            lo = max(0, hi - smooth)
            avg = sum(values[lo:hi]) / float(hi - lo)
            if avg > best:
                best = avg
        return _clamp01(best)

    def mean_index(self, include_pre: bool = False) -> Dict[str, float]:
        """窗口內三個指標的平均（基線對照用；index() 用的是峰值，見 response_value）。"""
        pool = self.samples if include_pre or not self.n_post else self.response_samples()
        if not pool:
            pool = self.samples
        if not pool:
            return {k: 0.0 for k in INDEX_WEIGHTS}
        n = float(len(pool))
        return {k: sum(s["index"][k] for s in pool) / n for k in INDEX_WEIGHTS}

    def baseline_index(self) -> Dict[str, float]:
        pool = self.baseline_samples()
        if not pool:
            return {k: 0.0 for k in INDEX_WEIGHTS}
        n = float(len(pool))
        return {k: sum(s["index"][k] for s in pool) / n for k in INDEX_WEIGHTS}

    def summary(self) -> Dict[str, Any]:
        """窗口級統計（峰值、達峰延遲、相對基線 delta），給報告 / 除錯用。"""
        key = self.index_name
        value = self.response_value(key)

        # 達峰時間：取未平滑的原始峰值位置（保留真實 latency）
        peak_t = self.t_event
        best = -1.0
        for s in self.response_samples():
            v = s["index"].get(key, 0.0)
            if v > best:
                best, peak_t = v, s["t"]

        base = self.baseline_index().get(key, 0.0)
        return {
            "event": self.event,
            "index": key,
            "t_event": _r(self.t_event, 4),
            "n_samples": len(self.samples),
            "n_pre": len(self.baseline_samples()),
            "n_post": self.n_post,
            "closed": self.closed,
            "value": _r(value),
            "mean": _r(self.mean_index().get(key, 0.0)),
            "peak": _r(max(best, 0.0)),
            "baseline": _r(base),
            "delta": _r(value - base),
            "latency_ms": int(round((peak_t - self.t_event) * 1000.0)),
        }

    def rows(self) -> List[Dict[str, Any]]:
        """展開成 CSV 長格式：每個樣本 × 每個指定特徵一行。"""
        out: List[Dict[str, Any]] = []
        for s in self.samples:
            idx = s["index"]
            for feature in self.features:
                out.append(
                    {
                        "t": _r(s["t"], 4),
                        "event": self.event,
                        "feature": feature,
                        "value": _r(s["features"].get(feature, 0.0)),
                        "startle": _r(idx.get("startle", 0.0)),
                        "frustration": _r(idx.get("frustration", 0.0)),
                        "joy": _r(idx.get("joy", 0.0)),
                    }
                )
        return out

    def __len__(self) -> int:
        return len(self.samples)


# ── 主類 ────────────────────────────────────────────────────────────

class EmotionTelemetry:
    """事件觸發式情緒遙測。

    對外 API（規格要求）：

        EmotionTelemetry()
        note(event, t_sec, blendshapes)      # 餵樣本；event 可以是 None
        index() -> {"startle":.., "frustration":.., "joy":..}
        save_csv(path)                       # 預設寫 emotion.csv
        draw(surface, w, h)                  # 可選 pygame 疊加層

    附加（方便整合，唔影響規格）：
        detect(rgb, ts_ms, event=None)       跑一幀 Face Landmarker 並自動餵樣本
        feed(t_sec, blendshapes)             等於 note(None, ...)
        live()                               最近一幀的即時指標（HUD 用）
        events()                             已結算窗口的摘要清單
        stats()                              摘要 dict
        reset() / close()                    新一局 / 釋放資源
    """

    EVENTS = EVENTS
    EVENT_FEATURES = EVENT_FEATURES
    INDEX_WEIGHTS = INDEX_WEIGHTS
    NORM_REF = NORM_REF
    CSV_COLUMNS = CSV_COLUMNS

    # ── 建構 ───────────────────────────────────────────────────────
    def __init__(
        self,
        model_path: Optional[Any] = None,
        *,
        verbose: bool = True,
    ) -> None:
        self.verbose = bool(verbose)
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

        # Face Landmarker（VIDEO 模式 + blendshapes）。載入失敗只降級，不拋錯。
        self.landmarker = None
        self.available = False
        self.load_error: Optional[str] = None
        self._last_ts_ms = 0
        self._init_landmarker()

        # 30 幀前置環形緩衝（連續餵樣本用）
        self._pre_buffer: deque = deque(maxlen=PRE_FRAMES)
        self._last_t: Optional[float] = None

        self._pending: List[_EventWindow] = []
        self._closed: deque = deque(maxlen=MAX_WINDOWS)
        self._rows: List[Dict[str, Any]] = []
        self._event_count: Dict[str, int] = {e: 0 for e in EVENTS}
        self._frame_count = 0

        self._font = None
        self._font_size = 0

    # ── MediaPipe ──────────────────────────────────────────────────
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[emotion] {msg}", file=sys.stderr)

    def _init_landmarker(self) -> None:
        if mp is None or mp_python is None or mp_vision is None:
            self.load_error = f"mediapipe 無法載入：{_MP_ERROR!r}"
            self._log(self.load_error + "（情緒遙測以純數據模式運作，仍可 note/save_csv）")
            return

        # 同資料夾有 models.py 時，模型路徑與 Landmarker 一律交由它處理
        # （跟規格「有 models.py 就 import」一致，避免兩個模組各自下載同一份模型）
        if _models_layer and _models_create_landmarker is not None:
            if self._init_via_models_layer():
                return

        path = self.model_path
        if not path.is_file():
            resolved = self._ensure_model(path)
            if resolved is None:
                self.load_error = f"找不到模型檔：{self.model_path}"
                self._log(self.load_error + "（情緒遙測以純數據模式運作，仍可 note/save_csv）")
                return
            path = resolved

        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(path))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
            )
            self.landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            self.available = True
            self.model_path = path
            self._log(f"Face Landmarker 就緒（VIDEO, blendshapes）：{path}")
        except Exception as exc:  # pragma: no cover - 取決於本機環境
            self.landmarker = None
            self.load_error = f"FaceLandmarker 初始化失敗：{exc!r}"
            self._log(self.load_error + "（情緒遙測以純數據模式運作，仍可 note/save_csv）")

    def _init_via_models_layer(self) -> bool:
        """用同資料夾 models.py 的 create_landmarker("face") 建立 Landmarker。

        成功回傳 True；失敗則靜默回傳 False，讓呼叫者退回自己的初始化路徑。
        """
        try:
            path = _models_get_path("face") if _models_get_path else None
            if path:
                self.model_path = Path(path)
            self.landmarker = _models_create_landmarker("face", running_mode="video")
            self.available = True
            self._log(f"Face Landmarker 就緒（經 models.py, VIDEO, blendshapes）：{self.model_path}")
            return True
        except Exception as exc:
            self.load_error = f"models.py 建立 Face Landmarker 失敗：{exc!r}"
            self._log(self.load_error + "，改用自己的初始化路徑")
            self.landmarker = None
            return False

    def _ensure_model(self, target: Path) -> Optional[Path]:
        """models/ 沒有模型時：先複製專案自帶的本地模型，最後才上網下載。"""
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self._log(f"建立 models 目錄失敗：{exc!r}")
            return None

        # 1) 專案自帶模型（零網絡，與 README 的離線原則一致）
        if LOCAL_MODEL_PATH.is_file():
            try:
                shutil.copyfile(LOCAL_MODEL_PATH, target)
                self._log(f"已由本地 assets 複製模型 → {target}")
                return target
            except Exception as exc:
                self._log(f"複製本地模型失敗：{exc!r}")

        # 2) 備援下載
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            self._log(f"下載 face_landmarker.task → {target}")
            urllib.request.urlretrieve(MODEL_URL, str(tmp))
            os.replace(tmp, target)
            return target
        except Exception as exc:
            self._log(f"下載模型失敗：{exc!r}")
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            return None

    def detect(
        self,
        rgb_frame: Any,
        timestamp_ms: Optional[float] = None,
        event: Optional[str] = None,
    ) -> Any:
        """跑一幀 Face Landmarker（輸入必須係 RGB），然後把 blendshapes 餵入 note()。

        回傳 MediaPipe 的 FaceLandmarkerResult；未載入模型或沒有人臉時回傳 None。
        """
        if self.landmarker is None or np is None or rgb_frame is None:
            return None

        if timestamp_ms is None:
            timestamp_ms = time.monotonic() * 1000.0
        ts_ms = int(timestamp_ms)
        # VIDEO 模式要求時間戳嚴格遞增，否則會拋 exception
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        try:
            arr = np.ascontiguousarray(rgb_frame)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
            result = self.landmarker.detect_for_video(mp_image, ts_ms)
        except Exception as exc:
            self._log(f"detect_for_video 失敗：{exc!r}")
            return None

        blends = getattr(result, "face_blendshapes", None) or []
        if blends and blends[0]:
            self.note(event, ts_ms / 1000.0, blends[0])
        return result

    @property
    def has_face(self) -> bool:
        """最近有沒有樣本（供 HUD 顯示真假，不代表情緒有效）。"""
        return bool(self._pre_buffer)

    def detect_bgr(
        self,
        bgr_frame: Any,
        timestamp_ms: Optional[float] = None,
        event: Optional[str] = None,
    ) -> Any:
        """同 detect() 一樣，但吃 OpenCV 的 BGR 幀（內部轉 RGB）。

        有 models.py 時直接用它的 to_mp_image / process_frame，省一次自製轉換。
        """
        if self.landmarker is None or np is None or bgr_frame is None:
            return None

        if timestamp_ms is None:
            timestamp_ms = time.monotonic() * 1000.0
        ts_ms = int(timestamp_ms)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        try:
            import models as _m  # 同資料夾的模型層

            result = _m.process_frame(self.landmarker, bgr_frame, ts_ms)
        except Exception:
            try:
                arr = np.asarray(bgr_frame)
                rgb = np.ascontiguousarray(arr[:, :, ::-1])
                return self.detect(rgb, ts_ms, event)
            except Exception as exc:
                self._log(f"detect_bgr 失敗：{exc!r}")
                return None

        blends = getattr(result, "face_blendshapes", None) or []
        if blends and blends[0]:
            self.note(event, ts_ms / 1000.0, blends[0])
        return result

    # ── 取樣 ───────────────────────────────────────────────────────
    def feed(self, t_sec: float, blendshapes: Any) -> None:
        """每幀餵樣本、不觸發事件（等同 note(None, t_sec, blendshapes)）。"""
        self.note(None, t_sec, blendshapes)

    def note(
        self,
        event: Optional[str] = None,
        t_sec: Any = 0.0,
        blendshapes: Any = None,
    ) -> Optional[_EventWindow]:
        """餵一幀 blendshapes；若 event 命中 EVENTS，同時開一個事件窗。

        Parameters
        ----------
        event
            "blackout" | "hit" | "headshot"（亦接受 jumpScare / playerHit /
            knockdown / zombieKill 等別名）。傳 None 則只當普通樣本。
        t_sec
            樣本時間（秒）。遊戲時間或 time.monotonic() 都可以，只要單調遞增。
        blendshapes
            MediaPipe 的 category list（每項有 category_name / score），
            亦接受 dict，或已抽好的 {feature: score}。

        Returns
        -------
        剛開的事件窗（可能已立即結算）；沒有事件時回傳 None。
        """
        # 容錯：有人會寫 note(t_sec, blendshapes)
        if isinstance(event, (int, float)) and not isinstance(t_sec, (int, float)):
            event, t_sec, blendshapes = None, float(event), t_sec

        try:
            t = float(t_sec)
        except (TypeError, ValueError):
            return None
        if t != t:  # NaN
            return None

        features = extract_features(blendshapes)
        sample = (t, features)

        # 時間倒退 / 大跳躍：先把未完成的窗口結算，避免窗口永遠開著
        if self._last_t is not None and (
            t < self._last_t - 1e-6 or t - self._last_t > STALE_GAP_S
        ):
            self.flush()
        self._last_t = t
        self._frame_count += 1

        # 1) 推進所有未結算窗口的「事件後」段
        for win in list(self._pending):
            if win.n_post > 0 and win.add_post(t, features):
                self._close(win)

        # 2) 事件觸發：用「本幀之前」的環形緩衝當 pre 段
        key = self._normalise_event(event)
        new_win: Optional[_EventWindow] = None
        if key is not None:
            index_name, feature_names = EVENT_FEATURES[key]
            new_win = _EventWindow(key, index_name, feature_names, t)
            for pt, pf in self._pre_buffer:
                new_win.add(pt, pf)
            # 事件幀本身算 post 第 1 幀
            if new_win.add_post(t, features):
                self._close(new_win)
            else:
                self._pending.append(new_win)
            self._event_count[key] += 1

        # 3) 本幀寫入前置環形緩衝（給下一個事件用）
        self._pre_buffer.append(sample)
        return new_win

    def _normalise_event(self, event: Optional[str]) -> Optional[str]:
        if event is None:
            return None
        key = _norm(event)
        if not key:
            return None
        if key in EVENTS:
            return key
        return EVENT_ALIASES.get(key)

    # ── 結算 ───────────────────────────────────────────────────────
    def _close(self, win: _EventWindow) -> None:
        if win.closed:
            return
        win.closed = True
        try:
            self._pending.remove(win)
        except ValueError:
            pass

        self._closed.append(win)
        self._rows.extend(win.rows())
        if len(self._rows) > MAX_ROWS:
            del self._rows[: len(self._rows) - MAX_ROWS]

    def flush(self) -> int:
        """強制結算所有未完成的窗口（遊戲結束 / 匯出 / 時間跳躍前呼叫）。回傳結算數。"""
        pending = list(self._pending)
        for win in pending:
            self._close(win)
        return len(pending)

    # ── 指標 ───────────────────────────────────────────────────────
    def index(self) -> Dict[str, float]:
        """三個指標（0..1）。

        規則：
          * 每個指標只由「量測它的事件」聚合（headshot → joy、hit → frustration、
            blackout → startle），所以打爆頭不會把挫敗指數拉高。
          * 每個事件窗貢獻的是**反應峰值**（平滑後 peak amplitude），不是窗口平均 ——
            表情只維持幾幀，取平均會把強反應攤平成接近 0。
          * 同類事件取最近最多 INDEX_WINDOWS 個窗口，再對窗口取平均（多局更穩定）。
          * 未結算窗口亦計入（用已收集的樣本），事件剛發生就讀得到值。
          * 完全冇事件窗 → 三項皆 0（唔會用「未觸發事件」的幀冒充情緒）。
        """
        windows: List[_EventWindow] = [w for w in self._closed if w.samples]
        windows.extend(w for w in self._pending if w.samples)

        out: Dict[str, float] = {}
        for index_name in INDEX_WEIGHTS:
            group = [w for w in windows if w.index_name == index_name][-INDEX_WINDOWS:]
            if not group:
                out[index_name] = 0.0
                continue
            total = sum(w.response_value(index_name) for w in group)
            out[index_name] = _r(_clamp01(total / len(group)))
        return out

    def live(self) -> Optional[Dict[str, float]]:
        """最近一幀的即時指標（逐幀計算，未經事件窗平均）。沒有樣本回傳 None。"""
        if not self._pre_buffer:
            return None
        return {k: _r(v) for k, v in compute_index(self._pre_buffer[-1][1]).items()}

    def series(self, since: Optional[float] = None, max_points: int = 600) -> List[Tuple[float, float, float, float]]:
        """逐樣本時間序列 [(t, startle, frustration, joy), ...]，供 hud.draw_chart() 畫折線。

        序列按 t 排序並去重（同一幀只留一筆），超過 max_points 時均勻抽稀。
        `since` 可只取某個時間點之後的部分。
        """
        seen: Dict[float, Tuple[float, float, float, float]] = {}
        for win in list(self._closed) + self._pending:
            for s in win.samples:
                t = s["t"]
                if since is not None and t < since:
                    continue
                idx = s["index"]
                seen[round(t, 4)] = (
                    round(t, 4),
                    _r(idx.get("startle", 0.0)),
                    _r(idx.get("frustration", 0.0)),
                    _r(idx.get("joy", 0.0)),
                )
        points = [seen[k] for k in sorted(seen)]
        if max_points > 0 and len(points) > max_points:
            step = len(points) / float(max_points)
            points = [points[int(i * step)] for i in range(max_points)]
        return points

    def events(self) -> List[Dict[str, Any]]:
        """已結算窗口的摘要清單（不含未結算的）。"""
        return [w.summary() for w in self._closed]

    def stats(self) -> Dict[str, Any]:
        """給 HUD / 報告用的摘要。"""
        return {
            "frames": self._frame_count,
            "events": dict(self._event_count),
            "windows": len(self._closed),
            "pending": len(self._pending),
            "rows": len(self._rows),
            "index": self.index(),
            "available": self.available,
            "load_error": self.load_error,
        }

    # ── 匯出 ───────────────────────────────────────────────────────
    def to_records(self) -> List[Dict[str, Any]]:
        """把 buffer 轉成 CSV 用的記錄（會先結算所有未完成窗口）。"""
        self.flush()
        return [{c: row.get(c) for c in CSV_COLUMNS} for row in self._rows]

    def save_csv(self, path: Optional[Any] = None) -> str:
        """用 pandas 寫出 CSV（欄位 t,event,feature,value,startle,frustration,joy）。

        預設寫到 <專案目錄>/emotion.csv（即 main.py 同一層的 emotion.csv）。
        沒有資料時仍會寫出只有表頭的空檔案，方便下游 pipeline 穩定讀取。
        回傳實際寫入的絕對路徑。
        """
        out_path = Path(path) if path else DEFAULT_CSV_PATH
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        records = self.to_records()

        if pd is not None:
            frame = pd.DataFrame(records, columns=CSV_COLUMNS)
            # utf-8-sig：Excel 雙擊開啟不會亂碼（與專案其他 CSV 一致）
            frame.to_csv(out_path, index=False, encoding="utf-8-sig")
        else:  # pandas 缺席時退回標準庫，語義相同
            import csv as _csv

            with open(out_path, "w", newline="", encoding="utf-8-sig") as fh:
                writer = _csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                writer.writerows(records)

        self._log(f"已寫出 {len(records)} 行 → {out_path}")
        return str(out_path.resolve())

    # ── 可選：pygame HUD ───────────────────────────────────────────
    def draw(self, surface: Any, w: int, h: int) -> bool:
        """在 pygame surface 左下角畫三條指標條。沒有 pygame / 繪製失敗回傳 False。"""
        if pygame is None or surface is None:
            return False
        try:
            idx = self.index()
            sw, sh = surface.get_size()
            w = int(w or sw)
            h = int(h or sh)

            panel_w, panel_h = 268, 118
            x, y = 16, max(8, h - panel_h - 16)

            panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
            panel.fill((8, 10, 14, 176))
            pygame.draw.rect(panel, (90, 210, 190, 90), panel.get_rect(), 1, border_radius=8)

            font = self._get_font(13)
            if font is not None:
                panel.blit(font.render("EMOTION TELEMETRY", True, (150, 232, 214)), (12, 8))
                rows = (
                    ("STARTLE", idx.get("startle", 0.0), (255, 92, 92)),
                    ("FRUSTRATION", idx.get("frustration", 0.0), (255, 176, 72)),
                    ("JOY", idx.get("joy", 0.0), (110, 226, 140)),
                )
                for i, (label, value, color) in enumerate(rows):
                    ry = 34 + i * 26
                    panel.blit(font.render(label, True, (196, 208, 214)), (12, ry))
                    panel.blit(font.render(f"{value:.2f}", True, color), (panel_w - 52, ry))
                    bar_x, bar_y, bar_w, bar_h = 116, ry + 3, panel_w - 176, 10
                    pygame.draw.rect(panel, (34, 40, 48), (bar_x, bar_y, bar_w, bar_h), border_radius=5)
                    fill = int(round(bar_w * max(0.0, min(1.0, float(value)))))
                    if fill > 0:
                        pygame.draw.rect(panel, color, (bar_x, bar_y, fill, bar_h), border_radius=5)
                if not self.available:
                    tiny = self._get_font(11)
                    if tiny is not None:
                        panel.blit(tiny.render("(no face model)", True, (140, 150, 158)),
                                   (12, panel_h - 18))

            surface.blit(panel, (x, y))
            return True
        except Exception as exc:  # 繪圖失敗不應拖垮遊戲
            self._log(f"draw() 失敗：{exc!r}")
            return False

    def _get_font(self, size: int):
        if pygame is None:
            return None
        if self._font is not None and self._font_size == size:
            return self._font
        try:
            if not pygame.font.get_init():
                pygame.font.init()
            self._font = pygame.font.SysFont(
                "microsoftjhenghei,segoeui,arial,dejavusans", size
            )
            self._font_size = size
        except Exception:
            self._font = None
        return self._font

    # ── 生命週期 ───────────────────────────────────────────────────
    def reset(self) -> None:
        """清空所有 buffer（新一局用）。

        注意 `_last_ts_ms` 故意**不重置**：VIDEO 模式要求 timestamp 嚴格遞增，
        跨局保留最大值可以避免新一局第一幀時間戳倒退而被 MediaPipe 丟掉。
        """
        self._pre_buffer.clear()
        self._pending.clear()
        self._closed.clear()
        self._rows.clear()
        self._last_t = None
        self._frame_count = 0
        self._event_count = {e: 0 for e in EVENTS}

    def close(self) -> None:
        """釋放 MediaPipe 資源（可選）。"""
        try:
            if self.landmarker is not None:
                self.landmarker.close()
        except Exception:
            pass
        finally:
            self.landmarker = None
            self.available = False

    def __enter__(self) -> "EmotionTelemetry":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"EmotionTelemetry(available={self.available}, "
            f"frames={self._frame_count}, windows={len(self._closed)})"
        )
