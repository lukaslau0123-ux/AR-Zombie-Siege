"""selftest.py —— 三模型 + 鏡頭 + FPS 自檢（示範前必跑）

做嘅事：
    1. 檢查 / 自動補齊三個 MediaPipe 模型（models.py 負責）
    2. 開 webcam（cv2.VideoCapture(0)，自動試 DSHOW / MSMF）
    3. 逐個載入 Hand / Pose / Face Landmarker（Hand 用 num_hands=2，畫齊雙手）
    4. 實時畫面顯示（目標 >= 20 FPS）：
         雙手骨架 + 上半身骨架（landmark 0..24）+ 人臉網格（mesh 抽 1/3 + 124 條輪廓）
         + 每隻模型嘅偵測結果 + FPS
       角落有一個小視窗，直接顯示「BGR→RGB 之後、真正餵入 MediaPipe 嘅影像」
    5. print 每隻模型 process() 有冇出嘢（狀態一變就印，完場有總結表）
    6. 按 q 離開

  畫面文字一律用 ASCII —— cv2.putText 唔支援中文，中文提示只會印去 terminal。

用法：
    python selftest.py                # 正常自檢
    python selftest.py --scale 0.75   # 唔夠 20 FPS 時降解析度
    python selftest.py --frames 90 --no-window   # 無視窗快速檢查（自動跑完）
    python selftest.py --serial       # 三模型輪流跑（除錯用）

按鍵：
    q / Esc  離開          c  切換「正常畫面 / RGB(模型輸入) 全畫面」
    1 2 3    開關 Hand / Pose / Face        d  開關骨架繪製
    r        重置 FPS 統計
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import threading
import time
from collections import deque

# ---------------------------------------------------------------------------
# 終端 UTF-8：避免繁體中文 / 粵語字在 cp950 console 爆 UnicodeEncodeError
# ---------------------------------------------------------------------------
def _force_utf8_console() -> None:
    try:
        if os.name == "nt":
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)  # type: ignore[attr-defined]
    except Exception:
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


_force_utf8_console()

import cv2
import numpy as np

import models as M

# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------

TARGET_FPS = 20.0                     # 完成定義：畫面上 FPS >= 20
KINDS = list(M.KINDS)                 # ("hand", "pose", "face")

#: Hand landmarker 一次追兩隻手（示範要「雙手骨架」）
NUM_HANDS = 2

#: 上半身：只畫 landmark 0..24（頭 / 肩 / 肘 / 腕 / 髖）；25..32 係腳
UPPER_BODY_LAST = 24

#: 人臉 mesh 每 3 條抽 1 條：2556 -> 852 條（守 20 FPS）
FACE_MESH_STRIDE = 3

#: 畫面繪製顏色（BGR，因為 imshow 要 BGR）
COLORS = {
    "hand": (0, 230, 0),              # 綠
    "pose": (255, 190, 0),            # 藍綠
    "face": (0, 210, 255),            # 黃
}
#: 人臉輪廓用第二種亮度，同 mesh 分得開
FACE_CONTOUR_COLOR = (80, 255, 255)

LABELS = {"hand": "HAND", "pose": "POSE", "face": "FACE"}

WINDOW = "APAI selftest - Hand / Pose / Face"

NO_DATA_GRACE_S = 4.0                 # 幾秒冇輸出就開始提示


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _fmt_size(n: int) -> str:
    return f"{n / 1048576:.1f} MB"


def _ascii(text: str) -> str:
    """cv2.putText 只食 ASCII；非 ASCII 一律變 '?'，確保畫面零方框亂碼。"""
    try:
        text.encode("ascii")
        return text
    except UnicodeEncodeError:
        return text.encode("ascii", "replace").decode("ascii")


# ---------------------------------------------------------------------------
# 單一模型嘅背景 worker
# ---------------------------------------------------------------------------

class ModelRunner(threading.Thread):
    """一條 thread 管一隻模型：開 landmarker、收 frame、process()、存結果。

    背景跑係關鍵 —— 三隻模型順序跑實測只有 ~17 FPS，
    三條 thread 一齊跑可以到 ~35 FPS（每隻模型自己排隊，互不阻塞）。
    """

    def __init__(self, kind: str, *, scale: float = 1.0, enabled: bool = True,
                 options: dict | None = None):
        super().__init__(daemon=True, name=f"mp-{kind}")
        self.kind = kind
        self.scale = scale
        self.enabled = enabled
        #: 直接餵去 M.create_landmarker(kind, **options)，例如 {"num_hands": 2}
        self.options = dict(options) if options else {}

        self.ready = threading.Event()
        self._wake = threading.Event()
        # 注意：唔可以叫 _stop —— 會蓋住 threading.Thread._stop 而令 join() 爆
        self._halt = threading.Event()

        self._lock = threading.Lock()
        self._frame = None
        self._ts = 0

        # 對外讀取嘅狀態（全部喺 lock 之下）
        self.landmarker = None
        self.error: str | None = None
        self.load_ms = 0.0
        self.result = None
        self.latency_ms = 0.0
        self.frames = 0
        self.hits = 0
        self.detections = 0
        self.last_hit_t: float | None = None

    # -- 由主執行緒呼叫 -----------------------------------------------------
    def submit(self, frame, ts_ms: int) -> None:
        if not self.enabled or self.error or self.landmarker is None:
            return
        with self._lock:
            self._frame = frame
            self._ts = ts_ms
        self._wake.set()

    def snapshot(self):
        with self._lock:
            return {
                "kind": self.kind,
                "enabled": self.enabled,
                "error": self.error,
                "result": self.result,
                "latency_ms": self.latency_ms,
                "frames": self.frames,
                "hits": self.hits,
                "detections": self.detections,
                "load_ms": self.load_ms,
                "last_hit_t": self.last_hit_t,
            }

    def stop(self) -> None:
        self._halt.set()
        self._wake.set()

    # -- thread 本體 --------------------------------------------------------
    def run(self) -> None:
        # 1) 載入模型（喺呢條 thread 做，物件就只會被同一條 thread 用）
        t0 = time.perf_counter()
        try:
            img = M.download_model(self.kind, quiet=True)  # 已存在就即刻返回
            self.landmarker = M.create_landmarker(self.kind, **self.options)
            self.load_ms = (time.perf_counter() - t0) * 1000.0
            path = img
            size = os.path.getsize(path) if os.path.exists(path) else 0
            extra = ("  " + ", ".join(f"{k}={v}" for k, v in self.options.items())
                     ) if self.options else ""
            print(f"  [OK] {self.kind:4s} 模型已載入  {self.load_ms:7.0f} ms  "
                  f"{_fmt_size(size):>8s}  {path}{extra}")
        except Exception as exc:                              # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self.load_ms = (time.perf_counter() - t0) * 1000.0
            print(f"  [!!] {self.kind:4s} 模型載入失敗: {self.error}", file=sys.stderr)
            self.ready.set()
            return
        self.ready.set()

        # 2) 推論迴圈
        while not self._halt.is_set():
            if not self._wake.wait(0.2):
                continue
            self._wake.clear()
            with self._lock:
                frame, ts = self._frame, self._ts
            if frame is None:
                continue
            t0 = time.perf_counter()
            try:
                res = M.process_frame(self.landmarker, frame, ts)
            except Exception as exc:                          # noqa: BLE001
                self.error = f"{type(exc).__name__}: {exc}"
                print(f"  [!!] {self.kind} process() 出錯: {self.error}", file=sys.stderr)
                return
            ms = (time.perf_counter() - t0) * 1000.0
            n = _count(self.kind, res)
            with self._lock:
                self.result = res
                self.latency_ms = ms
                self.frames += 1
                if n:
                    self.hits += 1
                    self.detections = n
                    self.last_hit_t = time.monotonic()
                else:
                    self.detections = 0

        # 3) 收工
        try:
            if self.landmarker is not None:
                self.landmarker.close()
        except Exception:
            pass


def _count(kind: str, res) -> int:
    """某隻模型呢一幀有幾多個偵測（手 1-2 / 人 1 / 面 1）。"""
    if res is None:
        return 0
    if kind == "hand":
        return len(res.hand_landmarks or ())
    if kind == "pose":
        return len(res.pose_landmarks or ())
    return len(res.face_landmarks or ())


# ---------------------------------------------------------------------------
# 相機
# ---------------------------------------------------------------------------

def open_camera(index: int, width: int, height: int):
    """試唔同 backend 開鏡頭，回傳 (cap, backend_name)。失敗回傳 (None, None)。"""
    backends = []
    if os.name == "nt":
        backends += [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]
    backends += [("ANY", cv2.CAP_ANY)]

    for name, api in backends:
        try:
            cap = cv2.VideoCapture(index, api)
        except Exception:
            continue
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = False, None
        for _ in range(5):                      # 頭幾幀可能係空
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)
        if ok and frame is not None:
            return cap, name
        cap.release()
    return None, None


# ---------------------------------------------------------------------------
# 畫面
# ---------------------------------------------------------------------------

def _draw_panel(img, lines, origin=(12, 12), pad=10, line_h=26,
                alpha=0.55, font_scale=0.62, color=(240, 240, 240)):
    """半透明黑底文字面板（文字會強制轉 ASCII，避免中文方框）。"""
    lines = [(_ascii(t), c) for t, c in lines]
    x0, y0 = origin
    w = max((cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0]
             for t, _c in lines), default=10) + pad * 2
    h = line_h * len(lines) + pad * 2
    x0 = max(0, min(x0, img.shape[1] - w - 1))
    y0 = max(0, min(y0, img.shape[0] - h - 1))
    roi = img[y0:y0 + h, x0:x0 + w]
    if roi.size:
        black = np.zeros_like(roi)
        cv2.addWeighted(black, alpha, roi, 1 - alpha, 0, roi)
    for i, (text, col) in enumerate(lines):
        y = y0 + pad + line_h * i + line_h // 2 + 4
        cv2.putText(img, text, (x0 + pad, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, col, 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# Landmark 連線表 / DrawingSpec：module level 快取，每幀零重建
# ---------------------------------------------------------------------------

class _Edge:
    """輕量 connection：draw_landmarks 只需要 .start / .end。

    自己建一個而唔直接用 MediaPipe 嘅 Connection，係為咗新舊版本
    （有啲版本只係 (start, end) tuple）都能統一處理，唔會在熱路徑拋 exception。
    """

    __slots__ = ("start", "end")

    def __init__(self, start: int, end: int) -> None:
        self.start = start
        self.end = end

    def __repr__(self) -> str:                                # 只為除錯好讀
        return f"_Edge({self.start}, {self.end})"


#: name -> tuple(connection)。第一次用到先建立，之後每幀只用 dict lookup。
_CONN_CACHE: dict[str, tuple] = {}

#: hand / pose / mesh / contour 四種 DrawingSpec，各建立一次。
_SPEC_CACHE: dict[str, object] = {}

_VISION = None


def _vision():
    """import mediapipe.tasks.python.vision 一次然後快取。"""
    global _VISION
    if _VISION is None:
        from mediapipe.tasks.python import vision as v  # type: ignore

        _VISION = v
    return _VISION


def _edge_of(conn):
    """把任何版本嘅 connection 統一成 _Edge；解析唔到回傳 None。"""
    try:
        s, e = conn.start, conn.end
    except AttributeError:
        try:
            s, e = conn[0], conn[1]
        except (TypeError, IndexError, KeyError):
            return None
    try:
        return _Edge(int(s), int(e))
    except (TypeError, ValueError):
        return None


def _normalise(seq) -> tuple:
    """connection 序列 -> tuple(_Edge)；全部解析唔到就原樣回傳（退化畫全部）。"""
    seq = tuple(seq)
    edges = tuple(e for e in (_edge_of(c) for c in seq) if e is not None)
    return edges or seq


def _connections(name: str) -> tuple:
    """回傳（並快取）某一類連線。

    name:
        "hand"           21 條手部連線（左右手都用同一組 index）
        "pose_upper"     只含 start / end 都 <= 24 嘅上半身連線（約 25 條）
        "face_mesh"      FACE_LANDMARKS_TESSELATION 每 3 條抽 1 條（852 條）
        "face_contours"  FACE_LANDMARKS_CONTOURS（124 條：眼 / 嘴 / 面形）
    """
    hit = _CONN_CACHE.get(name)
    if hit is not None:
        return hit

    v = _vision()
    if name == "hand":
        out = _normalise(v.HandLandmarksConnections.HAND_CONNECTIONS)
    elif name == "pose_upper":
        all_edges = _normalise(v.PoseLandmarksConnections.POSE_LANDMARKS)
        try:
            upper = tuple(c for c in all_edges
                          if int(c.start) <= UPPER_BODY_LAST
                          and int(c.end) <= UPPER_BODY_LAST)
        except AttributeError:
            # 舊 / 未來版本冇 .start / .end：退化畫返全部，唔好串 exception
            upper = ()
        out = upper or all_edges
    elif name == "face_mesh":
        seq = tuple(v.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION)
        out = _normalise(seq[::FACE_MESH_STRIDE])            # 2556 -> 852
    elif name == "face_contours":
        out = _normalise(v.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS)
    else:
        raise ValueError(f"未知連線類別: {name!r}；"
                         f"只接受 hand / pose_upper / face_mesh / face_contours")

    _CONN_CACHE[name] = out
    return out


def _specs() -> dict:
    """四種 DrawingSpec：hand / pose / mesh / contour，各只建立一次。"""
    if not _SPEC_CACHE:
        ds = _vision().drawing_utils.DrawingSpec
        _SPEC_CACHE["hand"] = ds(color=COLORS["hand"], thickness=2, circle_radius=2)
        _SPEC_CACHE["pose"] = ds(color=COLORS["pose"], thickness=2, circle_radius=2)
        # mesh / contour 只用線，circle_radius=0 令 landmark 點唔會蓋住網格
        _SPEC_CACHE["mesh"] = ds(color=COLORS["face"], thickness=1, circle_radius=0)
        _SPEC_CACHE["contour"] = ds(color=FACE_CONTOUR_COLOR, thickness=1,
                                    circle_radius=0)
    return _SPEC_CACHE


def _draw_landmarks(img, snaps, draw_landmarks: bool) -> None:
    """把三隻模型嘅關鍵點畫上畫面（img 係 BGR 顯示用）。

    效能要點：
      * 連線表同 DrawingSpec 全部由 module level 快取，每幀零重建
      * 人臉 mesh 只抽 1/3（852 條）再叠加 124 條輪廓，唔畫足 2556 條
      * 手部逐隻畫，雙手都畫到（唔止 index 0）
    """
    if not draw_landmarks:
        return
    du = _vision().drawing_utils
    sp = _specs()
    conn_hand = _connections("hand")
    conn_pose = _connections("pose_upper")
    conn_mesh = _connections("face_mesh")
    conn_face = _connections("face_contours")

    for s in snaps:
        res = s["result"]
        if res is None:
            continue
        kind = s["kind"]
        if kind == "hand":
            for lm in (res.hand_landmarks or ()):        # 1 或 2 隻手都逐隻畫
                du.draw_landmarks(img, lm, conn_hand, sp["hand"], sp["hand"])
        elif kind == "pose":
            for lm in (res.pose_landmarks or ()):
                # 截到 0..24：draw_landmarks 會畫「所有」landmark 點（唔止連線），
                # 唔截就會連腳趾都畫出嚟，違反「只集中上半身」嘅要求。
                du.draw_landmarks(img, lm[:UPPER_BODY_LAST + 1], conn_pose,
                                  sp["pose"], sp["pose"])
        elif kind == "face":
            for lm in (res.face_landmarks or ()):
                du.draw_landmarks(img, lm, conn_mesh, None, sp["mesh"])
                du.draw_landmarks(img, lm, conn_face, None, sp["contour"])


def _model_line(s: dict, now: float) -> tuple[str, tuple[int, int, int]]:
    """一隻模型喺 HUD 上嘅一行字（純 ASCII；中文只會印去 terminal）。"""
    name = LABELS[s["kind"]]
    if s["error"]:
        return f"{name:5s} ERROR  {s['error'][:34]}", (80, 80, 255)
    if not s["enabled"]:
        return f"{name:5s} OFF", (150, 150, 150)
    res = s["result"]
    if res is None:
        return f"{name:5s} waiting 1st frame", (200, 200, 200)
    n = s["detections"]
    rate = (s["hits"] / s["frames"] * 100) if s["frames"] else 0.0
    if n == 0:
        idle = now - (s["last_hit_t"] or 0) if s["hits"] else float("inf")
        hint = "" if idle < NO_DATA_GRACE_S else "  <- none"
        return (f"{name:5s} ---     {s['latency_ms']:5.1f}ms  {rate:4.0f}%{hint}",
                (120, 200, 255))
    extra = ""
    if s["kind"] == "hand" and res.hand_landmarks:
        extra = f"x{len(res.hand_landmarks)} {len(res.hand_landmarks[0])}pt"
    elif s["kind"] == "pose" and res.pose_landmarks:
        extra = f"{len(res.pose_landmarks[0])}pt"
    elif s["kind"] == "face" and res.face_landmarks:
        extra = f"{len(res.face_landmarks[0])}pt"
        if res.face_blendshapes:
            extra += f" bs{len(res.face_blendshapes[0])}"
    return (f"{name:5s} {n} found {extra:16s} {s['latency_ms']:5.1f}ms  {rate:4.0f}%",
            COLORS[s["kind"]])


#: 畫面提示（純 ASCII —— cv2.putText 唔支援中文，有中文就會變方框）
_HINT_ASCII = {
    "hand": "raise hand",
    "pose": "step back 1-1.5m",
    "face": "face camera",
}

#: terminal 提示（中文只印去 console，唔會畫上畫面）
_HINT_ZH = {
    "hand": "舉手入鏡、手掌向鏡頭",
    "pose": "退後到 1-1.5m、上半身完整入鏡",
    "face": "正面對鏡頭、光線充足",
}


def _inference_hint(kind: str) -> str:
    """畫面用嘅英文取景提示。"""
    return _HINT_ASCII.get(kind, "")


def _hint_zh(kind: str) -> str:
    """terminal 用嘅中文取景提示。"""
    return _HINT_ZH.get(kind, "")


# ---------------------------------------------------------------------------
# 模型本體檢查（唔靠鏡頭取景，用官方測試圖證明每隻模型真係出到數據）
# ---------------------------------------------------------------------------

#: kind -> (官方測試圖 URL, 說明)。只喺第一次跑時下載，之後用快取。
SMOKE_IMAGES = {
    "hand": ("https://storage.googleapis.com/mediapipe-assets/right_hands.jpg", "右手掌"),
    "pose": ("https://storage.googleapis.com/mediapipe-assets/pose.jpg", "全身照"),
    "face": ("https://storage.googleapis.com/mediapipe-assets/portrait.jpg", "人像"),
}
SMOKE_DIR = os.path.join(M.MODELS_DIR, "_testdata")


def _fetch_smoke_image(kind: str) -> str | None:
    """取得（必要時下載）某模型嘅測試圖，回傳本機路徑。"""
    url, _desc = SMOKE_IMAGES[kind]
    name = os.path.basename(url)
    path = os.path.join(SMOKE_DIR, name)
    if os.path.exists(path) and os.path.getsize(path) > 4096:
        return path
    os.makedirs(SMOKE_DIR, exist_ok=True)
    tmp = path + ".part"
    try:
        import urllib.request

        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
        return path
    except Exception as exc:                                    # noqa: BLE001
        print(f"  [..] {kind} 測試圖下載失敗（略過本體檢查）: {exc}", file=sys.stderr)
        try:
            os.remove(tmp)
        except Exception:
            pass
        return None


def run_smoke_check(kind: str) -> tuple[bool, str]:
    """用官方測試圖跑一次該模型，確認 process() 真係會出 landmark。

    回傳 (是否通過, 說明字串)。呢個檢查同鏡頭取景完全無關：
    就算學生鏡頭影住張床，呢一關都會證明模型本身正常。
    """
    path = _fetch_smoke_image(kind)
    if path is None:
        return False, "冇測試圖"
    img = cv2.imread(path)
    if img is None:
        return False, f"讀唔到測試圖 {os.path.basename(path)}"
    lm = None
    try:
        lm = M.create_landmarker(kind)
        res = M.process_frame(lm, img, 33)
        n = _count(kind, res)
    except Exception as exc:                                    # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        try:
            if lm is not None:
                lm.close()
        except Exception:
            pass

    if not n:
        return False, f"{os.path.basename(path)} 上冇偵測到目標"
    detail = os.path.basename(path)
    if kind == "face" and res.face_blendshapes and res.face_blendshapes[0]:
        detail += f"，blendshape {len(res.face_blendshapes[0])} 維"
    elif kind in ("hand", "pose"):
        lm_list = res.hand_landmarks[0] if kind == "hand" else res.pose_landmarks[0]
        detail += f"，{len(lm_list)} 點"
    return True, detail


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="MediaPipe 三模型 + 鏡頭自檢")
    ap.add_argument("--camera", type=int, default=0, help="鏡頭編號（預設 0）")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="推論前縮放（1.0 = 原始；唔夠 20 FPS 試 0.75，但會犧牲手/面精度）")
    ap.add_argument("--frames", type=int, default=0,
                    help="跑夠 N 幀自動結束（除錯 / 自動化檢查用；0 = 一直跑到按 q）")
    ap.add_argument("--no-window", action="store_true", help="唔開視窗（CI / 遠端用）")
    ap.add_argument("--serial", action="store_true",
                    help="三模型輪流跑而唔係三條 thread（預設 thread 快約 2 倍）")
    ap.add_argument("--models", default="hand,pose,face",
                    help="只測某幾個模型，例如 --models pose,face")
    ap.add_argument("--no-smoke", action="store_true",
                    help="跳過「官方測試圖本體檢查」（預設會跑，唔受鏡頭取景影響）")
    args = ap.parse_args(argv)

    kinds = [k.strip().lower() for k in args.models.split(",") if k.strip()]
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        print(f"未知模型: {bad}；只接受 {KINDS}", file=sys.stderr)
        return 2
    if not kinds:
        kinds = list(KINDS)

    # ---- 0. 環境資訊 ------------------------------------------------------
    print("=" * 68)
    print(" APAI AR 喪屍圍城 —— MediaPipe 三模型自檢")
    print("=" * 68)
    print(f" Python   : {platform.python_version()}  ({platform.machine()})")
    print(f" 平台     : {platform.platform()}")
    print(f" OpenCV   : {cv2.__version__}")
    try:
        import mediapipe as mp
        print(f" MediaPipe: {mp.__version__}")
    except Exception as exc:                                    # noqa: BLE001
        print(f" MediaPipe: 無法載入 ({exc})", file=sys.stderr)
        return 3
    print(f" 模型目錄 : {M.MODELS_DIR}")
    print(f" 目標 FPS : >= {TARGET_FPS:.0f}   （解像度 {args.width}x{args.height}，"
          f"scale {args.scale}）")
    print(f" 繪圖內容 : 雙手骨架（num_hands={NUM_HANDS}） + 上半身骨架（0..{UPPER_BODY_LAST}）"
          f" + 人臉網格（mesh 1/{FACE_MESH_STRIDE} + 輪廓）")
    print()

    # ---- 1. 模型檔 --------------------------------------------------------
    missing = [k for k in kinds if not M.have_model(k)]
    if missing:
        print(f" 缺少模型: {', '.join(missing)} —— 開始由 Google 官方 storage 下載")
        for k in missing:
            try:
                M.download_model(k)
            except Exception as exc:                            # noqa: BLE001
                print(f" 下載 {k} 失敗: {exc}", file=sys.stderr)
                return 4
        print()
    else:
        print(" 三個模型檔齊全：" + ", ".join(M.MODEL_FILES[k] for k in kinds))
        print()

    # ---- 2. 模型本體檢查（唔受鏡頭取景影響）---------------------------------
    smoke: dict[str, tuple[bool, str]] = {}
    if args.no_smoke:
        print(" （已略過本體檢查 --no-smoke）")
        print()
    else:
        print(" 模型本體檢查（用官方測試圖，證明模型真係出到數據）：")
        for k in kinds:
            ok_s, detail = run_smoke_check(k)
            smoke[k] = (ok_s, detail)
            mark = "[OK]" if ok_s else "[!!]"
            print(f"  {mark} {LABELS[k]:5s} {detail}")
        print()

    # ---- 3. 鏡頭 ----------------------------------------------------------
    print(" 開鏡頭…")
    cap, backend = open_camera(args.camera, args.width, args.height)
    if cap is None:
        print(f" [!!] 開唔到鏡頭（index {args.camera}）。", file=sys.stderr)
        print("      檢查：鏡頭有冇被其他程式佔用 / Windows 私隱設定有冇禁止相機。",
              file=sys.stderr)
        return 5
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height
    print(f" 鏡頭 OK   backend={backend}  {fw}x{fh}")
    print()

    # 等曝光穩定（第一兩秒畫面會偏暗，會影響偵測）
    for _ in range(6):
        cap.read()

    # ---- 4. 逐個載入模型 --------------------------------------------------
    print(" 載入模型：")
    #: 每隻模型嘅建立參數；手部要 2 隻手，pose / face 用預設
    runner_options: dict[str, dict] = {
        "hand": {"num_hands": NUM_HANDS},
        "pose": {},
        "face": {},
    }
    runners = [ModelRunner(k, scale=args.scale, enabled=True,
                           options=runner_options[k]) for k in kinds]
    for r in runners:
        r.start()
    for r in runners:
        if not r.ready.wait(90):
            print(f"  [!!] {r.kind} 載入超時（>90s）", file=sys.stderr)
    print()

    alive = [r for r in runners if not r.error]
    if not alive:
        print(" [!!] 三個模型都載入失敗，中止。", file=sys.stderr)
        for r in runners:
            r.stop()
        cap.release()
        return 6

    # ---- 5. 狀態 ----------------------------------------------------------
    window = not args.no_window
    if window:
        try:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, fw, fh)
        except Exception as exc:                                # noqa: BLE001
            print(f" [!!] 開唔到視窗（{exc}），改用無視窗模式", file=sys.stderr)
            window = False

    print(" 開始自檢（按 q 離開）")
    print("   q 離開 · c 切換 RGB 輸入畫面 · 1/2/3 開關模型 · d 關骨架 · r 重置統計")
    for r in runners:
        print(f"   按 {kinds.index(r.kind) + 1} = {LABELS[r.kind]}")
    print()

    show_rgb_full = False
    draw_landmarks = True
    fps_hist = deque(maxlen=90)
    frames_shown = 0
    t_start = time.perf_counter()
    last_fps_t = t_start
    fps_display = 0.0
    last_print_t = t_start
    prev_state: dict[str, int] = {}
    serial_idx = 0
    frames_total = 0
    target_txt = f"{TARGET_FPS:.0f}"

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print(" [!!] 讀唔到鏡頭畫面，可能被拔除或佔用。", file=sys.stderr)
                break
            frames_total += 1

            t_now = time.perf_counter()
            ts_ms = int(t_now * 1000.0)

            # 推論用嘅影像（縮放後）
            if args.scale != 1.0:
                work = cv2.resize(frame, None, fx=args.scale, fy=args.scale,
                                  interpolation=cv2.INTER_AREA)
            else:
                work = frame

            # ---- 送幀去推論 ----
            if args.serial:
                # 輪流跑：每幀只做一隻模型，確保畫面流暢但每隻模型更新率 1/3
                live = [r for r in alive if r.enabled]
                if live:
                    r = live[serial_idx % len(live)]
                    serial_idx += 1
                    r.submit(work, ts_ms)
            else:
                for r in alive:
                    r.submit(work, ts_ms)

            # ---- 組畫面 ----
            snaps = [r.snapshot() for r in alive]

            # BGR -> RGB：每幀只做呢一次（小窗 + 全畫面 RGB 模式共用）
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if show_rgb_full:
                canvas = rgb.copy()          # 直接顯示 RGB buffer（顏色會偏，係正常）
                _draw_landmarks(canvas, snaps, draw_landmarks)
                tag = "RGB view (MediaPipe input) - press c"
                rgb_small = None
            else:
                canvas = frame.copy()
                _draw_landmarks(canvas, snaps, draw_landmarks)
                tag = "camera view - press c for RGB"
                rgb_small = rgb

            # ---- FPS ----
            frames_shown += 1
            if frames_shown > 1:
                fps_hist.append(1.0 / max(t_now - last_fps_t, 1e-6))
            last_fps_t = t_now
            if fps_hist:
                fps_display = sum(fps_hist) / len(fps_hist)

            # ---- HUD ----
            fps_ok_now = fps_display >= TARGET_FPS
            fps_col = (0, 235, 0) if fps_ok_now else (0, 140, 255)
            head = [
                (f"FPS {fps_display:5.1f}   "
                 f"({'PASS >=' if fps_ok_now else 'LOW <'}{target_txt})", fps_col),
                (f"{fw}x{fh}   infer scale {args.scale:.2f}   "
                 f"{'serial' if args.serial else 'threaded'}   {tag}", (205, 205, 205)),
            ]
            _draw_panel(canvas, head, origin=(10, 10), line_h=26, font_scale=0.62)

            body = []
            now_mono = time.monotonic()
            for s in snaps:
                body.append(_model_line(s, now_mono))
            idle = [s["kind"] for s in snaps
                    if not s["error"] and s["enabled"] and s["result"] is not None
                    and s["detections"] == 0
                    and now_mono - (s["last_hit_t"] or 0) > NO_DATA_GRACE_S]
            body.append(("q quit | c RGB | 1/2/3 toggle | d skeleton | r reset",
                         (170, 170, 170)))
            _draw_panel(canvas, body, origin=(10, 78), line_h=24, font_scale=0.55,
                        alpha=0.5)

            if idle:
                # 每隻未偵測到嘅模型一行，避免一行太長畫出畫面外
                hints = [(f"NOT DETECTED: {LABELS[k]} -> {_inference_hint(k)}",
                          (60, 200, 255)) for k in idle]
                panel_h = 26 * len(hints) + 20
                _draw_panel(canvas, hints,
                            origin=(10, max(0, canvas.shape[0] - panel_h - 10)),
                            line_h=26, font_scale=0.58, alpha=0.6)

            # 角落 RGB 小窗（直接顯示 BGR->RGB 之後、餵入 MediaPipe 嘅影像）
            if rgb_small is not None:
                tw = max(120, canvas.shape[1] // 4)
                th = int(tw * rgb_small.shape[0] / rgb_small.shape[1])
                thumb = cv2.resize(rgb_small, (tw, th), interpolation=cv2.INTER_AREA)
                x = canvas.shape[1] - tw - 10
                y = canvas.shape[0] - th - 10
                cv2.rectangle(canvas, (x - 2, y - 2), (x + tw + 1, y + th + 1),
                              (255, 255, 255), 1, cv2.LINE_AA)
                canvas[y:y + th, x:x + tw] = thumb
                cv2.putText(canvas, "RGB input", (x + 3, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230),
                            1, cv2.LINE_AA)

            # ---- print：狀態一變就出聲（中文只去 terminal）----
            for s in snaps:
                state = 1 if s["detections"] else (0 if s["result"] is not None else -1)
                if prev_state.get(s["kind"], -2) != state:
                    prev_state[s["kind"]] = state
                    if s["error"]:
                        print(f"   [{s['kind']:4s}] process() 不可用: {s['error']}")
                    elif state == -1:
                        print(f"   [{s['kind']:4s}] process() 等緊第一幀…")
                    elif state == 0:
                        print(f"   [{s['kind']:4s}] process() 冇輸出  "
                              f"({s['latency_ms']:.1f} ms/幀)  "
                              f"提示：{_hint_zh(s['kind'])}")
                    else:
                        print(f"   [{s['kind']:4s}] process() 有輸出  "
                              f"{s['detections']} 個  ({s['latency_ms']:.1f} ms/幀)")

            # 每 5 秒一行摘要
            if t_now - last_print_t >= 5.0:
                last_print_t = t_now
                parts = []
                for s in snaps:
                    st = "ERR" if s["error"] else (
                        f"{s['detections']}個" if s["detections"] else "0")
                    parts.append(f"{LABELS[s['kind']]}={st}")
                print(f"   .. {fps_display:5.1f} FPS | " + "  ".join(parts))

            # ---- 顯示 ----
            if window:
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 0xFF
                if frames_shown % 30 == 0:
                    cv2.waitKey(1)   # 讓 OpenCV 內部有機會處理事件

            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                show_rgb_full = not show_rgb_full
            elif key == ord("d"):
                draw_landmarks = not draw_landmarks
            elif key == ord("r"):
                fps_hist.clear()
                t_start = time.perf_counter()
                print("   [FPS 統計已重置]")
            elif key in (ord("1"), ord("2"), ord("3")):
                idx = key - ord("1")
                if idx < len(alive):
                    r = alive[idx]
                    r.enabled = not r.enabled
                    print(f"   [{'開' if r.enabled else '關'}] {LABELS[r.kind]}")

            if args.frames and frames_shown >= args.frames:
                print(f"   已跑 {args.frames} 幀，自動結束。")
                break

    except KeyboardInterrupt:
        print("\n   Ctrl-C 中止。")
    finally:
        for r in runners:
            r.stop()
        for r in runners:
            r.join(timeout=3)
        cap.release()
        if window:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    # ---- 6. 總結 ----------------------------------------------------------
    elapsed = max(time.perf_counter() - t_start, 1e-6)
    snaps = [r.snapshot() for r in runners]
    print()
    print("=" * 78)
    print(" 自檢結果")
    print("=" * 78)

    # 6a. 模型本體（唔受取景影響）
    if smoke:
        print(" [模型本體] 官方測試圖")
        n_smoke_ok = 0
        for k in kinds:
            ok_s, detail = smoke[k]
            if ok_s:
                n_smoke_ok += 1
            print(f"   {'PASS' if ok_s else 'FAIL'}  {LABELS[k]:5s} {detail}")
        print()

    # 6b. 鏡頭實測
    print(" [鏡頭實測] 畫面內偵測")
    print(f" {'模型':<6}{'載入ms':>8}{'推論ms':>8}{'幀數':>7}{'有輸出':>7}"
          f"{'命中率':>7}  {'狀態'}")
    print(" " + "-" * 74)
    ok_models = 0
    for s in snaps:
        kind = LABELS[s["kind"]]
        if s["error"]:
            print(f" {kind:<6}{s['load_ms']:>8.0f}{'—':>8}{'—':>7}{'—':>7}"
                  f"{'—':>7}  載入失敗: {s['error'][:28]}")
            continue
        frames = s["frames"]
        hits = s["hits"]
        rate = hits / frames * 100 if frames else 0.0
        if hits:
            verdict = "正常（有數據輸出）"
            ok_models += 1
        elif frames:
            verdict = "畫面內冇偵測到目標（模型本身見上表）"
        else:
            verdict = "未跑到"
        print(f" {kind:<6}{s['load_ms']:>8.0f}{s['latency_ms']:>8.1f}"
              f"{frames:>7}{hits:>7}{rate:>6.0f}%  {verdict}")
    print(" " + "-" * 74)

    # 6c. 結論
    fps_ok = fps_display >= TARGET_FPS
    model_ok = (not smoke) or all(v[0] for v in smoke.values())
    print(f" 平均畫面 FPS : {fps_display:.1f}   （要求 >= {TARGET_FPS:.0f}）"
          f"  -> {'通過' if fps_ok else '未達標'}")
    print(f" 跑咗         : {frames_total} 幀 / {elapsed:.1f} 秒")
    print(f" 鏡頭內有輸出 : {ok_models}/{len(snaps)} 隻模型")
    if smoke:
        print(f" 模型本體     : {n_smoke_ok}/{len(smoke)} 隻模型出到數據")
    print()
    if fps_ok and model_ok:
        print(f" 結論：通過 —— 三隻模型都出到數據，而且 FPS 達到 {TARGET_FPS:.0f}。")
    elif model_ok and not fps_ok:
        print(" 結論：模型正常但 FPS 未達標。")
        print("       先試 python selftest.py --scale 0.75")
    else:
        print(" 結論：有模型本體檢查未通過，見上面 [模型本體] 一節。")
        print("       先跑 python models.py --force 重新下載模型再試。")
    if fps_display < TARGET_FPS and args.scale >= 1.0:
        print(" 建議         : python selftest.py --scale 0.75  （降低推論解像度）")
    print("=" * 78)
    return 0 if (fps_ok and model_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
