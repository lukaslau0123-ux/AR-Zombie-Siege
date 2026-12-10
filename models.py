"""models.py —— MediaPipe 三模型（Hand / Pose / Face）地基模組

本檔負責整個 Python 版專案唯一嘅「模型層」：
    1. 解析模型檔案路徑（一律放喺 <專案根>/models/）
    2. 模型唔存在就自動由 Google 官方 mediapipe-models storage 下載
    3. 用 mediapipe.tasks.python.vision 建立對應嘅 Landmarker，統一 running_mode=VIDEO

對外 API（其他模組只需要識呢幾個）：
    get_model_path(kind)        -> str       模型檔絕對路徑（會自動下載）
    create_landmarker(kind)     -> Landmarker
    to_mp_image(bgr_frame)      -> mp.Image   BGR ndarray -> RGB MediaPipe Image
    process_frame(...)          -> Result    一幀推論（detect_for_video）
    status()                    -> dict      三模型嘅存在 / 大小 / 路徑

kind 只可以係 "hand" / "pose" / "face"（大小寫、前後空白會自動整理）。

命令列：
    python models.py            # 檢查 + 補齊缺嘅模型
    python models.py --force    # 強制重新下載三個模型
    python models.py --check    # 只檢查，唔下載

無任何寫死 secret、無需登入、無 API key。
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request

__all__ = [
    "KINDS",
    "MODELS_DIR",
    "MODEL_FILES",
    "MODEL_URLS",
    "get_model_path",
    "create_landmarker",
    "to_mp_image",
    "process_frame",
    "download_model",
    "have_model",
    "status",
]

# ---------------------------------------------------------------------------
# 常數
# ---------------------------------------------------------------------------

KINDS = ("hand", "pose", "face")

#: 模型資料夾：一律係「本檔所在資料夾 / models」，唔受當前工作目錄影響
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

#: kind -> 檔名
MODEL_FILES = {
    "hand": "hand_landmarker.task",
    "pose": "pose_landmarker_lite.task",
    "face": "face_landmarker.task",
}

#: kind -> Google 官方 mediapipe-models storage 直連（float16 / v1，公開發布版本）
MODEL_URLS = {
    "hand": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "pose": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    ),
    "face": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
}

#: 2026-12-05 實測嘅檔案大小（bytes），只用嚟做「完整性」粗略驗證
EXPECTED_BYTES = {
    "hand": 7_819_105,
    "pose": 5_777_746,
    "face": 3_758_596,
}

#: 細過呢個數就當係壞檔（下載被截斷 / HTML 錯誤頁），會自動重新下載
MIN_BYTES = 1_000_000

#: 下載失敗時，先試下專案內已經存在嘅模型（例如 Web 版 assets/models/），
#: 令冇網絡嘅示範機都跑得起。順序等於優先次序。
_SEED_DIRS = (
    os.path.join(os.path.dirname(MODELS_DIR), "assets", "models"),
    os.path.join(os.path.dirname(MODELS_DIR), "assets"),
)

_USER_AGENT = "APAI-AR-Zombie/1.0 (+python-urllib; school project)"
_CHUNK = 256 * 1024


# ---------------------------------------------------------------------------
# 終端編碼（Windows 預設 cp950，唔設定就會印亂碼 / 直接爆 UnicodeEncodeError）
# ---------------------------------------------------------------------------

def _force_utf8_console() -> None:
    try:
        if os.name == "nt":
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)   # type: ignore[attr-defined]
    except Exception:
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


_force_utf8_console()


# ---------------------------------------------------------------------------
# 內部工具
# ---------------------------------------------------------------------------

def _normalise_kind(kind: str) -> str:
    """把 kind 整理成合法值；唔合法就即刻報錯，唔好靜靜死。"""
    if not isinstance(kind, str):
        raise TypeError(f"kind 必須係字串，實際收到 {type(kind).__name__}")
    k = kind.strip().lower()
    if k not in MODEL_FILES:
        raise ValueError(f"未知 kind: {kind!r}；只接受 {KINDS}")
    return k


def model_file(kind: str) -> str:
    """回傳模型檔嘅目標絕對路徑（唔會下載、唔會檢查存在）。"""
    return os.path.join(MODELS_DIR, MODEL_FILES[_normalise_kind(kind)])


def _is_valid(path: str) -> bool:
    try:
        return os.path.isfile(path) and os.path.getsize(path) >= MIN_BYTES
    except OSError:
        return False


def _fmt_size(n: int) -> str:
    return f"{n / 1048576:.1f} MB"


def _copy_seed(kind: str, dest: str) -> bool:
    """由專案內已有嘅模型檔複製（離線備援）。成功回傳 True。"""
    name = MODEL_FILES[kind]
    for d in _SEED_DIRS:
        src = os.path.join(d, name)
        src = os.path.abspath(src)
        if os.path.abspath(src) == os.path.abspath(dest):
            continue
        if _is_valid(src):
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            tmp = dest + ".part"
            shutil.copyfile(src, tmp)
            os.replace(tmp, dest)
            print(f"[models] 已由本機備份複製 {kind}: {src} -> {dest}")
            return True
    return False


# ---------------------------------------------------------------------------
# 下載
# ---------------------------------------------------------------------------

def download_model(kind: str, *, force: bool = False, quiet: bool = False,
                   retries: int = 3, timeout: float = 30.0) -> str:
    """確保模型檔存在（必要時下載），回傳絕對路徑。"""
    kind = _normalise_kind(kind)
    dest = model_file(kind)

    if not force and _is_valid(dest):
        if not quiet:
            print(f"[models] {kind:4s} 已存在 ({_fmt_size(os.path.getsize(dest))})  {dest}")
        return dest

    os.makedirs(MODELS_DIR, exist_ok=True)
    url = MODEL_URLS[kind]
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        tmp = None
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                if not quiet:
                    print(f"[models] 下載 {kind}: {url}")
                    print(f"         大小 {_fmt_size(total) if total else '未知'}"
                          f"（嘗試 {attempt}/{retries}）")
                fd, tmp = tempfile.mkstemp(prefix=f".{kind}_", suffix=".part", dir=MODELS_DIR)
                got = 0
                next_mark = 0
                with os.fdopen(fd, "wb") as fh:
                    while True:
                        chunk = resp.read(_CHUNK)
                        if not chunk:
                            break
                        fh.write(chunk)
                        got += len(chunk)
                        if not quiet and total:
                            pct = got * 100 // total
                            if pct >= next_mark:
                                print(f"         {pct:3d}%  {_fmt_size(got)} / {_fmt_size(total)}")
                                next_mark += 25
                size = os.path.getsize(tmp)
                if size < MIN_BYTES:
                    raise IOError(
                        f"下載到嘅檔案太細（{size} bytes），可能係錯誤頁或被截斷"
                    )
                os.replace(tmp, dest)
                tmp = None
                if not quiet:
                    print(f"[models] 完成 {kind} -> {dest} ({_fmt_size(size)})")
                return dest
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
                OSError, IOError) as exc:
            last_err = exc
            if not quiet:
                print(f"[models] 下載 {kind} 失敗（嘗試 {attempt}/{retries}）: {exc}",
                      file=sys.stderr)
            if attempt < retries:
                time.sleep(0.8 * attempt)
        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    # 網絡唔通 -> 試本機備份
    if _copy_seed(kind, dest):
        return dest

    raise RuntimeError(
        f"無法取得模型 {kind}（{MODEL_FILES[kind]}）。\n"
        f"  下載網址: {url}\n"
        f"  最後錯誤: {last_err}\n"
        f"  解決方法: 確認網絡，或手動把 {MODEL_FILES[kind]} 放到 {MODELS_DIR}\\"
    )


def have_model(kind: str) -> bool:
    """模型檔是否已存在且大小合理（唔會觸發下載）。"""
    return _is_valid(model_file(kind))


def get_model_path(kind: str, *, download: bool = True) -> str:
    """回傳模型檔絕對路徑；唔存在就自動下載。

    >>> get_model_path("hand")
    'C:\\\\...\\\\APAI_project\\\\models\\\\hand_landmarker.task'
    """
    kind = _normalise_kind(kind)
    path = model_file(kind)
    if _is_valid(path):
        return path
    if not download:
        raise FileNotFoundError(
            f"{kind} 模型未就緒: {path}（未有檔案或檔案太細）"
        )
    return download_model(kind)


# ---------------------------------------------------------------------------
# 建立 Landmarker
# ---------------------------------------------------------------------------

def _running_mode(name):
    """跨版本取得 RunningMode（新舊 mediapipe 擺位唔同）。"""
    try:
        from mediapipe.tasks.python.vision import RunningMode  # type: ignore
        return RunningMode[name.upper()]
    except Exception:
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import (  # type: ignore
            VisionTaskRunningMode,
        )
        return VisionTaskRunningMode[name.upper()]


def _delegate(name):
    from mediapipe.tasks.python import BaseOptions  # type: ignore

    key = str(name).strip().upper()
    if key not in ("CPU", "GPU"):
        raise ValueError("delegate 只接受 'cpu' 或 'gpu'")
    return BaseOptions.Delegate[key]


def create_landmarker(kind: str, *, delegate: str = "cpu",
                      running_mode: str = "video", **overrides):
    """建立一隻 MediaPipe Landmarker（預設 VIDEO 模式、CPU）。

    參數
    ----
    kind          : "hand" / "pose" / "face"
    delegate      : "cpu"（預設，最穩）或 "gpu"
    running_mode  : "video"（預設）／"image"／"live_stream"
    **overrides   : 直接覆寫該 kind 嘅 Options 欄位，例如
                    create_landmarker("face", output_face_blendshapes=False)

    回傳
    ----
    HandLandmarker / PoseLandmarker / FaceLandmarker，記得用完 .close()
    """
    kind = _normalise_kind(kind)
    path = get_model_path(kind)

    from mediapipe.tasks.python import BaseOptions  # type: ignore
    from mediapipe.tasks.python.vision import (  # type: ignore
        FaceLandmarker,
        FaceLandmarkerOptions,
        HandLandmarker,
        HandLandmarkerOptions,
        PoseLandmarker,
        PoseLandmarkerOptions,
    )

    mode = _running_mode(running_mode)

    # 每個 kind 嘅預設值；num_hands / num_faces 依規格固定 1
    if kind == "hand":
        opts = dict(
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        cls, options_cls = HandLandmarker, HandLandmarkerOptions
    elif kind == "pose":
        opts = dict(
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,   # 遮罩對遊戲冇用，關掉省時間
        )
        cls, options_cls = PoseLandmarker, PoseLandmarkerOptions
    else:  # face
        opts = dict(
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,      # 情緒遙測（emotion.py）要用 52 個係數
            output_facial_transformation_matrixes=False,
        )
        cls, options_cls = FaceLandmarker, FaceLandmarkerOptions

    opts.update(overrides)                    # 呼叫者可以逐項覆寫

    base = BaseOptions(model_asset_path=path, delegate=_delegate(delegate))
    options = options_cls(base_options=base, running_mode=mode, **opts)
    return cls.create_from_options(options)


# ---------------------------------------------------------------------------
# 影像轉換 / 推論
# ---------------------------------------------------------------------------

def to_mp_image(bgr_frame, timestamp_ms: int = 0):
    """OpenCV 嘅 BGR ndarray 轉做 MediaPipe Image（內部轉 RGB）。

    MediaPipe Tasks 只食 SRGB 排列，所以一定要 BGR->RGB 先。
    """
    import numpy as np
    import mediapipe as mp  # type: ignore

    if bgr_frame is None:
        raise ValueError("bgr_frame 係 None")
    arr = np.asarray(bgr_frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    try:
        import cv2

        # cv2.cvtColor 實測 0.03 ms（numpy 切片反轉要 1.7 ms，慢 50 倍）
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    except Exception:                                   # pragma: no cover
        rgb = np.ascontiguousarray(arr[:, :, ::-1])
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(timestamp_ms)


def process_frame(landmarker, bgr_frame, timestamp_ms: int):
    """一幀推論。VIDEO 模式下必須用 detect_for_video 並傳單調遞增 timestamp。

    回傳該模型嘅 Result（HandLandmarkerResult / PoseLandmarkerResult /
    FaceLandmarkerResult），唔會吞錯 —— 出錯就 throw，方便 selftest 見到。
    """
    image, ts = to_mp_image(bgr_frame, timestamp_ms)
    return landmarker.detect_for_video(image, ts)


# ---------------------------------------------------------------------------
# 狀態
# ---------------------------------------------------------------------------

def status() -> dict:
    """三模型嘅狀態（唔會下載），適合 print 或者塞入 HUD。"""
    out = {}
    for kind in KINDS:
        path = model_file(kind)
        ok = _is_valid(path)
        out[kind] = {
            "path": path,
            "exists": ok,
            "bytes": os.path.getsize(path) if os.path.exists(path) else 0,
            "expected_bytes": EXPECTED_BYTES[kind],
            "url": MODEL_URLS[kind],
        }
    return out


def _print_status() -> None:
    print(f"模型資料夾: {MODELS_DIR}")
    st = status()
    for kind in KINDS:
        info = st[kind]
        mark = "OK  " if info["exists"] else "缺  "
        print(f"  [{mark}] {kind:4s} {info['path']}  "
              f"{_fmt_size(info['bytes']) if info['exists'] else '—'}")
    print()


def main(argv: list[str]) -> int:
    force = "--force" in argv or "-f" in argv
    check_only = "--check" in argv
    _print_status()
    if check_only:
        return 0 if all(have_model(k) for k in KINDS) else 1

    failed = []
    for kind in KINDS:
        try:
            download_model(kind, force=force)
        except Exception as exc:                       # noqa: BLE001
            failed.append(kind)
            print(f"[models] {kind} 失敗: {exc}", file=sys.stderr)
    print()
    _print_status()
    if failed:
        print(f"[models] 以下模型未就緒: {', '.join(failed)}", file=sys.stderr)
        return 1
    print("[models] 三個模型全部就緒。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
