#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""main.py —— AR 喪屍圍城：整合入口
=========================================

把五個模組串成一個可以喺 2026-12-10 示範嘅完整遊戲：

    hand_control.py   手指槍：瞄準 / 開火 / 換彈
    zombies.py        喪屍生成、逼近、攻擊、命中判定、繪圖
    dodge.py          上半身閃避（左 / 右 / 低頭 / 側身）
    emotion.py        事件觸發式面部情緒遙測 + CSV
    hud.py            2D 疊層（HP / 分數 / FPS / 彈藥 / 情緒指數 / 折線圖）

每幀資料流（規格順序）
----------------------
    讀 frame
      → hand.process()            瞄準 / 開火 / 換彈
      → zombies.update(dt)        回傳本幀攻擊方向 ["left","right","high","low"]
      → 逐個攻擊：dodge.process() 取得閃避狀態 → zombies.apply_attack(dir, state)
      → 事件（黑屏 / 受擊 / 爆頭）→ emotion.note()
      → hud.draw() + hud.draw_chart()

30 FPS 與執行緒
---------------
三個 MediaPipe 模型（手 / 姿態 / 面部）每幀大約 15~19 ms，單執行緒跑唔到 30 FPS。
所以每幀嘅「讀 frame → 三個模型 → 顯示」拆做：

    * CameraSource 執行緒：讀鏡頭（或合成畫面），做 cover 裁切 + 縮圖
    * Analyzer 執行緒 ×3：hand / pose / face 各自一個模型、各自一個執行緒
    * 主執行緒：遊戲邏輯（update → 攻擊 → 事件）＋ 全部繪圖，固定 30 FPS

模組之間仍然係「一幀一張 frame 入、一個 dict 出」，只係嗰一步喺 worker thread 做。
所有 MediaPipe landmarker 都係「一個模型一個執行緒」，時間戳嚴格遞增，唔會打架。

鏡像（「手左準星右」）
--------------------
實機鏡頭讀到嘅 frame 會即刻 `cv2.flip(frame, 1)` 水平翻轉（照鏡方向），令
畫面、隻手、準星、左右閃避四樣 1:1 對齊：你隻手喺畫面右邊，準星就喺右邊。
翻轉之後 landmarks 已經係「鏡像座標」，所以 HandController 用 mirror=False
（唔好再反轉 aim_x，否則會反兩次；DodgeDetector 就要收 mirror=True）。
`--no-mirror` = 唔翻轉（等同舊版行為），HandController 就自動轉回 mirror=True。

用法
----
    python main.py                      # 正常玩（開鏡頭）
    python main.py --demo               # 無鏡頭都跑得（合成畫面，練習 / 測試用）
    python main.py --headless --demo --frames 90     # 自動化測試，不開視窗
    python main.py --camera 1           # 換第二個鏡頭
    python main.py --csv D:\\out\\emotion.csv        # 自訂 CSV 輸出路徑
    python main.py --no-mirror          # 唔翻轉鏡頭畫面（準星左右相反時用）
    python main.py --no-voice-fire      # 關掉聲音開火（只留手勢 / 鍵盤 / 滑鼠）
    python main.py --voice-device 1     # 指定用邊個麥克風做聲音開火

按鍵
----
    q / ESC   離開（離開前一定寫 emotion.csv）
    r         重開一局（情緒資料保留，繼續累積；姿態會重新校準）
    b         手動觸發一次黑屏事件（示範 / 測試用）
    d         切換 debug 疊層（模型狀態、瞄準值、事件計數）＋ 顯示綠色手骨架
    m         切換瞄準左右鏡像（如果準星同隻手左右相反就按一下）
    e / 右鍵   換彈 —— 手勢、鍵盤、滑鼠任何時候同時可用（示範應急）
    space / 左鍵  開火 —— 手勢、鍵盤、滑鼠任何時候同時可用（示範應急）
    講「嘭」      開火 —— 聲音觸發，同上面幾種完全並存（見 voice_fire.py）

冇鏡頭 / 模型壞掉都唔會白畫面：
    * 手部模型失敗 → 改用滑鼠瞄準、左鍵開火、E 換彈（見 README「示範日應急」）
    * 姿態模型失敗 → 當作永遠冇閃避（會照樣扣血）
    * 面部模型失敗 → emotion 模組會自動降級成純數據模式，仍然寫得 CSV
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import threading
import time
from collections import deque

# pygame 的支援橫額 / MediaPipe 的 INFO 噪音，喺 import 前先關掉
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
import pygame

import dodge as dodge_mod
import emotion as emotion_mod
import hand_control as hand_mod
import hud as hud_mod
import zombies as zombies_mod


# ---------------------------------------------------------------------------
# 常數
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 1280, 720          # 視窗 / 畫面解析度
FPS = 30                           # 主迴圈目標幀率
ANALYSIS_W, ANALYSIS_H = 640, 360  # 餵給 MediaPipe 的解析度（夠準又快，見 README 調優）

CAMERA_INDEX = 0
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720

#: 情緒 CSV 的預設輸出路徑（跟住專案資料夾走，clone 到任何機都用得）
DEFAULT_CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "emotion.csv")

#: 黑屏（jumpscare）事件：每秒約 10% 機率，持續 0.3 秒
BLACKOUT_RATE_PER_SEC = 0.10
BLACKOUT_SECONDS = 0.30
BLACKOUT_COOLDOWN = 1.20           # 兩次黑屏之間最少隔幾秒，避免連環黑畫面

MAG_SIZE = 6                       # 一個彈匣幾多發
HIT_FLASH_SECONDS = 0.26           # 中招紅色邊框
FIRE_FLASH_SECONDS = 0.09          # 開火槍口閃光
DODGE_HINT_SECONDS = 0.45          # 閃避方向提示停留時間
DODGE_MEM_S = 0.45                 # 做過嘅閃避喺 0.45s 內都算數（補償感應延遲／慢半拍）
#: 閃避「承諾」：見到紅卡之後，把要求嘅姿勢【連續保持】達 DODGE_COMMIT_HOLD_S
#: 就算對嗰隻喪屍承諾咗，攻擊落下時兌現（唔扣血）。
#:
#: 點解唔止靠 DODGE_MEM_S：紅卡（t>=0.72）到攻擊落下有 1.18s（4.2s 喪屍）
#: 到 1.96s（7.0s 喪屍），而玩家「反應 0.25s + 做 0.35s + 記憶 0.45s」
#: 只覆蓋 1.05s < 1.18s —— 即係反應幾快都必中。
#:
#: 點解要「連續保持」而唔係「曾經做過」：純承諾版（做過一次就算）實測
#: 會令亂郁都有 94% 閃得開（每 0.25s 轉一個姿勢，承諾窗口 1.18–1.96s
#: 足夠掃中正確嗰個）—— 等於「任何動作都算閃避」。加咗保持 0.30s 之後，
#: 亂郁每 0.25s 就轉姿勢、保持唔到，中招率 100%；而專心閃嘅玩家 3%。
#: 完整對照（_probe_hold.py，真 update/apply_attack，600s，seed=3）：
#:     玩家          短記憶0.45   純承諾   保持0.30s
#:     完全唔做         100%      100%     100%
#:     做錯方向 .35      90%       79%      86%
#:     反應.25 保持.35    83%        0%       3%
#:     亂郁 .25          29%        6%     100%
DODGE_COMMIT_HOLD_S = 0.30         # 正確姿勢要連續保持幾久才算承諾
DODGE_COMMIT_KEEP_S = 2.5          # 一個承諾記幾久（最慢喪屍 1.96s + 餘裕）
POPUP_SECONDS = 0.75               # 命中浮字（+100 / HEADSHOT +200）停留時間

#: 開槍彈道射線：由手腕（冇手就右下角）射去準星，維持 0.08 秒
TRACER_SECONDS = 0.08
#: 命中記號（hud.draw_hitmarker）的顯示長度
HITMARKER_SECONDS = 0.22
#: 輔助瞄準磁吸成功時，準星外圍閃一下細圈
ASSIST_RING_SECONDS = 0.25
#: 爆頭 / 中招 / 軀幹命中震屏：像素幅度（規格 3–6 px）與持續時間
SHAKE_HIT_PX = 6.0                 # 玩家受擊
SHAKE_HEADSHOT_PX = 4.0            # 爆頭
SHAKE_BODY_PX = 3.0                # 軀幹命中
SHAKE_SECONDS = 0.18
#: HP 低過呢個數就開啟「呼吸式紅脈衝邊框」
LOW_HP_THRESHOLD = 35.0

#: AR 氛圍：冷色暗化 + 四周暗角（一次性生成，每幀只 blit 一次）
#: 冷色調用 BLEND_RGB_MULT 相乘 → 藍綠保留、紅色壓低，順手壓暗少少
AR_TINT_MULT = (182, 205, 232)
VIGNETTE_STRENGTH = 0.78           # 邊緣最暗位置的不透明度（0..1）
VIGNETTE_INNER = 0.52              # 由中心幾遠開始變暗（0 = 正中心就開始）

#: 可重用的全螢幕 SRCALPHA 圖層（每幀重用，避免反覆 alloc 拖慢 30 FPS）
_LAYER_CACHE: dict = {}

GAME_OVER_HINT = "GAME OVER  |  R = restart   Q = quit"


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _layer(name: str, size: tuple = (WIDTH, HEIGHT)):
    """攞一張全螢幕透明圖層（第一次建，之後重用）——每次用前自行 fill 清空。"""
    surf = _LAYER_CACHE.get(name)
    if surf is None or surf.get_size() != tuple(size):
        surf = pygame.Surface(tuple(size), pygame.SRCALPHA)
        _LAYER_CACHE[name] = surf
    else:
        surf.fill((0, 0, 0, 0))
    return surf


def _blit_shaken(screen, src_surface, offset: tuple, limit: int = 8) -> None:
    """把整張畫面連震屏一齊 blit：放大少少再偏移，保證唔露黑邊。

    純偏移（唔放大）會在邊緣留一條黑邊，示範時好覺眼；所以每次都放大
    ``2 * (|dx| + |dy|)`` 再以負位移對齊，視覺上仍然係原本尺寸。
    """
    dx = int(max(-limit, min(limit, int(offset[0]))))
    dy = int(max(-limit, min(limit, int(offset[1]))))
    if dx == 0 and dy == 0:
        screen.blit(src_surface, (0, 0))
        return
    m = abs(dx) + abs(dy)
    w, h = src_surface.get_size()
    scaled = pygame.transform.scale(src_surface, (w + 2 * m, h + 2 * m))
    screen.blit(scaled, (dx - m, dy - m))


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _utf8_console() -> None:
    """Windows console 用 UTF-8，唔會因為中文 log 爆 UnicodeEncodeError。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


def _log(msg: str) -> None:
    print(msg, flush=True)


def _cover_resize(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """等比放大／縮細並置中裁切（cover），填滿 width x height，唔會變形。"""
    if frame is None or frame.size == 0:
        return np.zeros((height, width, 3), np.uint8)
    src_h, src_w = frame.shape[:2]
    if src_w <= 0 or src_h <= 0:
        return np.zeros((height, width, 3), np.uint8)
    scale = max(width / float(src_w), height / float(src_h))
    nw = max(width, int(round(src_w * scale)))
    nh = max(height, int(round(src_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)
    x0 = max(0, (nw - width) // 2)
    y0 = max(0, (nh - height) // 2)
    return np.ascontiguousarray(resized[y0:y0 + height, x0:x0 + width])


def _demo_frame(t: float, width: int, height: int) -> np.ndarray:
    """--demo 用嘅合成畫面：暗環境 + 會郁嘅人形色塊，令模型仍然有嘢睇。"""
    frame = np.zeros((height, width, 3), np.uint8)
    ramp = np.linspace(26, 78, height, dtype=np.uint8).reshape(-1, 1, 1)
    frame[:] = ramp

    cx = int(width * 0.5 + width * 0.28 * math.sin(t * 0.7))
    cy = int(height * 0.46 + height * 0.08 * math.cos(t * 1.1))
    cv2.circle(frame, (cx, cy), int(height * 0.11), (96, 116, 138), -1)      # 頭
    cv2.rectangle(frame,
                  (cx - int(width * 0.09), cy + int(height * 0.10)),
                  (cx + int(width * 0.09), cy + int(height * 0.38)),
                  (78, 92, 110), -1)                                        # 身
    hand_x = int(width * 0.5 + width * 0.22 * math.sin(t * 1.6))
    hand_y = int(height * 0.30 + height * 0.06 * math.cos(t * 2.3))
    cv2.circle(frame, (hand_x, hand_y), int(height * 0.05), (120, 146, 128), -1)  # 手
    # 放右下角：左下角係情緒折線圖，唔好壓住佢
    cv2.putText(frame, "DEMO FEED  (--demo)", (width - 320, height - 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 210, 220), 2, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# 影像來源（鏡頭 / 合成畫面）—— 一個執行緒
# ---------------------------------------------------------------------------

class CameraSource:
    """讀鏡頭並輸出兩種 frame：

    * display  : 1280x720，cover 裁切，直接 blit 上畫面
    * analysis : 640x360，同 display 完全同一個視角 → 歸一化座標 1:1 對應全螢幕，
                 所以準星、姿態、面部全部唔使做額外座標換算

    ``flip=True``（預設，真鏡頭）會即刻將 frame 水平翻轉（照鏡方向，``cv2.flip(1)``），
    之後 display / analysis 兩條路都用同一張已翻轉嘅 frame，於是「所見即所瞄」：
    你隻手喺畫面右邊，準星就喺右邊。翻轉之後 landmarks 已經係鏡像座標，
    所以 HandController 要收 mirror=False（否則會反兩次）。
    ``--no-mirror`` 就 flip=False，HandController 回退到 mirror=True。
    """

    def __init__(self, index: int = CAMERA_INDEX, demo: bool = False,
                 width: int = CAMERA_WIDTH, height: int = CAMERA_HEIGHT,
                 flip: bool = True) -> None:
        self.index = int(index)
        self.demo = bool(demo)
        self.width = int(width)
        self.height = int(height)
        #: 真鏡頭先翻轉；--demo 係合成畫面（冇手部 landmark）翻唔翻都一樣
        self.flip = bool(flip) and not self.demo

        self._cap = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._display: np.ndarray | None = None
        self._analysis: np.ndarray | None = None
        self._seq = 0
        self._t = 0.0
        self._fps = 0.0

        self.ok = False
        self.source_name = "demo" if demo else "camera"
        self.error = ""
        self.exposure = None

    # -- 開機 --------------------------------------------------------------
    def start(self) -> bool:
        if not self.demo:
            if not self._open_capture():
                self.ok = False
                return False
        self.ok = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        return True

    def _open_capture(self) -> bool:
        attempts = []
        # Windows 用 DirectShow 開得快好多；失敗就退回預設 backend
        if os.name == "nt":
            attempts.append(cv2.CAP_DSHOW)
        attempts.append(cv2.CAP_ANY)

        for backend in attempts:
            try:
                cap = cv2.VideoCapture(self.index, backend)
            except Exception as exc:
                self.error = f"VideoCapture({self.index}, {backend}) 失敗：{exc!r}"
                continue
            if not cap or not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, FPS)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            auto_exp = self._apply_exposure(cap)
            ok_frame, frame = cap.read()
            if not ok_frame or frame is None:
                try:
                    cap.release()
                except Exception:
                    pass
                continue
            self._cap = cap
            real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or frame.shape[1])
            real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or frame.shape[0])
            self.source_name = f"camera #{self.index} {real_w}x{real_h}"
            self.source_name += getattr(self, "_exposure_note", "")
            return True

        self.error = self.error or f"開唔到鏡頭 {self.index}（權限 / 被其他程式佔用 / 冇鏡頭）"
        return False

    def _apply_exposure(self, cap) -> None:
        """壓低曝光，避免畫面過曝（實測真鏡頭預設 mean≈237/255，白牆白衫變一片白）。

        過曝會直接拖低 MediaPipe 手部偵測率，所以開機時試幾個曝光值，
        揀最接近目標亮度嘅一個；鏡頭唔支援就靜靜退回自動曝光。
        """
        target = 118.0
        best_val, best_gap, best_mean = None, 1e18, None
        for val in (-4, -5, -3, -6):
            try:
                cap.set(cv2.CAP_PROP_EXPOSURE, val)
            except Exception:
                continue
            means = []
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None:
                    means.append(float(frame.mean()))
            if not means:
                continue
            mean = sum(means) / len(means)
            gap = abs(mean - target)
            if gap < best_gap:
                best_val, best_gap, best_mean = val, gap, mean
            if gap <= 12.0:
                break
        if best_val is None or best_mean is None:
            return
        # 全部候選都極端（<25 或 >245）→ 呢個鏡頭唔受控，交返自動曝光
        if best_mean < 25.0 or best_mean > 245.0:
            try:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
            except Exception:
                pass
            return
        try:
            cap.set(cv2.CAP_PROP_EXPOSURE, best_val)
        except Exception:
            pass
        self.exposure = int(best_val)
        self._exposure_note = f" exposure={int(best_val)} (mean {best_mean:.0f})"

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    # -- 每幀 --------------------------------------------------------------
    def read(self):
        """回傳 (display_frame, analysis_frame, seq, t_sec)；未準備好回 (None, None, -1, 0)。"""
        with self._lock:
            return self._display, self._analysis, self._seq, self._t

    def fps(self) -> float:
        with self._lock:
            return self._fps

    def _publish(self, display: np.ndarray, t_sec: float) -> None:
        analysis = cv2.resize(display, (ANALYSIS_W, ANALYSIS_H), interpolation=cv2.INTER_AREA)
        with self._lock:
            self._display = display
            self._analysis = np.ascontiguousarray(analysis)
            self._seq += 1
            self._t = t_sec

    def _loop(self) -> None:
        t0 = time.perf_counter()
        count = 0
        last_t = t0
        try:
            while not self._stop.is_set():
                t_now = time.perf_counter()
                if self.demo:
                    frame = _demo_frame(t_now - t0, self.width, self.height)
                    time.sleep(max(0.0, 1.0 / FPS - (time.perf_counter() - t_now)))
                else:
                    cap = self._cap
                    if cap is None:
                        break
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        time.sleep(0.01)
                        continue
                    if self.flip:
                        # 照鏡方向：左右反轉，令「手左邊 → 準星左邊」所見即所瞄
                        frame = cv2.flip(frame, 1)

                display = _cover_resize(frame, WIDTH, HEIGHT)
                self._publish(display, t_now - t0)

                count += 1
                now = time.perf_counter()
                if now - last_t >= 0.5:
                    with self._lock:
                        self._fps = count / (now - last_t)
                    count = 0
                    last_t = now
        except Exception as exc:  # pragma: no cover - 關鏡頭時的競態
            self.error = f"擷取執行緒結束：{exc!r}"


# ---------------------------------------------------------------------------
# 三個模型的分析執行緒
# ---------------------------------------------------------------------------

DEFAULT_HAND_STATE = {
    "aim_x": 0.5, "aim_y": 0.5, "fire": False, "reload": False,
    "visible": False, "trigger": False, "trigger_progress": 0.0,
    "handedness": "", "landmarks": [],
    # 手勢診斷欄位（HUD / debug 用；hand_control 每幀都會覆寫）
    "grace": False, "open_palm": False, "reload_hold": 0.0,
    "palm": 0.0, "press": 1.0, "press_t": -1.0,
    "press_joint": 0.0, "press_gap": 0.0,
    "aspect": WIDTH / float(HEIGHT), "armed": False,
    "index_ext": False, "curled": 0,
}
DEFAULT_DODGE_STATE = {"state": "none", "dx": 0.0, "dy": 0.0}


class Analyzer:
    """hand / pose / face 各自一個執行緒、各自一個 MediaPipe landmarker。

    * hand 執行緒：`HandController.process(bgr)` → 瞄準 / 開火 / 換彈
    * pose 執行緒：`DodgeDetector.detect(rgb)` → `process(landmarks)` → 閃避狀態
    * face 執行緒：`EmotionTelemetry.detect_bgr(bgr, ts, event)` → blendshapes → note()

    每個模型都只由一個執行緒呼叫，MediaPipe 的 VIDEO 模式時間戳唔會亂。
    """

    def __init__(self, camera: CameraSource, *, verbose: bool = True,
                 mirrored_frame: bool = True) -> None:
        self.camera = camera
        self.verbose = bool(verbose)
        #: 傳入嘅 frame 已經左右翻轉（照鏡）→ landmarks 亦係鏡像座標。
        #: 注意兩個模組的 mirror 意思相反：
        #:   HandController.mirror=True  = 畫面「未」翻轉，所以要 1-x 反轉瞄準
        #:   DodgeDetector.mirror=True   = landmarks 嚟自「已」翻轉嘅 frame
        self.mirrored_frame = bool(mirrored_frame)

        self.hand = None
        self.dodger = None
        self.telemetry = None
        self.hand_error = ""
        self.pose_error = ""
        self.face_error = ""

        self._lock = threading.Lock()
        self._hand_state = dict(DEFAULT_HAND_STATE)
        self._dodge_state = dict(DEFAULT_DODGE_STATE)
        self._hand_seq = 0
        self._dodge_seq = 0
        self._calibration = (0, dodge_mod._DEFAULT_CALIB_FRAMES)
        self._calibrated = False
        self._pose_visible = False
        self._emotion_index = {"startle": 0.0, "frustration": 0.0, "joy": 0.0}
        self._series: list = []
        self._counts = {"hand": 0, "pose": 0, "face": 0}

        self._events: deque = deque(maxlen=16)
        self._elock = threading.Lock()

        #: 開火 / 換彈鎖存旗標 —— hand worker 只可以「累加」，主執行緒獨家讀走並清零。
        #: 用 |= （唔係 =）先唔會漏：worker 每幀覆寫的話，主執行緒慢一幀就會吞槍。
        self._pending_fire = False
        self._pending_reload = False

        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._seen = {"hand": -1, "pose": -1, "face": -1}

        #: 情緒時間軸由 0 開始（CSV 的 t 就會係 0.03, 0.06, … 易睇易畫圖）
        self._t0 = time.monotonic()

        #: 重設要求（由主執行緒提出，交由各自的 worker 執行 —— 唔可以跨執行緒
        #: 同時呼叫同一個 landmarker，會撞爛 MediaPipe 內部狀態）
        self._reset_hand = False
        self._reset_pose = False

    def request_reset(self) -> None:
        """新一局：手部狀態清零、姿態重新校準（下一個 worker 迴圈執行）。"""
        with self._lock:
            self._reset_hand = True
            self._reset_pose = True

    def _take_reset(self, which: str) -> bool:
        with self._lock:
            flag = getattr(self, f"_reset_{which}")
            setattr(self, f"_reset_{which}", False)
        return bool(flag)

    def clock(self) -> float:
        """本 session 的秒數（單調遞增，情緒模組的 t 用呢個）。"""
        return time.monotonic() - self._t0

    # -- 扳機鎖存（跨執行緒，一扣一槍）---------------------------------------
    def press_fire(self) -> None:
        """鍵盤 / 滑鼠開火：同手勢共用同一條鎖存通道（|= 累加，唔會漏）。"""
        with self._lock:
            self._pending_fire = True

    def press_reload(self) -> None:
        with self._lock:
            self._pending_reload = True

    def consume_trigger(self) -> tuple[bool, bool]:
        """主執行緒每幀呼叫一次：原子讀走 fire / reload 並即刻清零。

        worker 只會 |= 累加，所以：
          * 主迴圈慢一幀（同一幀有兩次扣扳機）→ 合併成一槍，唔會漏亦唔會連發
          * 讀走之後即刻清零 → 下一幀唔會重複開火
        """
        with self._lock:
            fire, reload = self._pending_fire, self._pending_reload
            self._pending_fire = False
            self._pending_reload = False
        return bool(fire), bool(reload)

    # -- 開機 --------------------------------------------------------------
    def start(self) -> None:
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._hand_loop, name="analysis-hand", daemon=True),
            threading.Thread(target=self._pose_loop, name="analysis-pose", daemon=True),
            threading.Thread(target=self._face_loop, name="analysis-face", daemon=True),
        ]
        for th in self._threads:
            th.start()

    def stop(self) -> None:
        self._stop.set()
        for th in self._threads:
            if th.is_alive():
                th.join(timeout=1.5)
        self._threads = []

    def close(self) -> None:
        self.stop()
        for obj in (self.dodger, self.telemetry):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass
        try:
            if self.hand is not None:
                self.hand.close()
        except Exception:
            pass

    # -- 事件（主執行緒 → face 執行緒）---------------------------------------
    def push_event(self, event: str) -> None:
        """要求下一個面部樣本連同一個事件名一齊餵（黑屏 / 受擊 / 爆頭）。"""
        with self._elock:
            self._events.append(str(event))

    def _pop_event(self):
        with self._elock:
            if self._events:
                return self._events.popleft()
        return None

    # -- 快照 --------------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "hand": dict(self._hand_state),
                "hand_seq": self._hand_seq,
                "dodge": dict(self._dodge_state),
                "dodge_seq": self._dodge_seq,
                "calibration": tuple(self._calibration),
                "calibrated": bool(self._calibrated),
                "pose_visible": bool(self._pose_visible),
                "emotion_index": dict(self._emotion_index),
                "series": list(self._series),
                "counts": dict(self._counts),
            }

    def _await_new_frame(self, key: str, timeout: float = 0.25) -> np.ndarray | None:
        """等 camera 出新一幀（避免同一張 frame 重複推論）；回傳 analysis frame。"""
        ended = time.perf_counter() + timeout
        while not self._stop.is_set():
            display, analysis, seq, t_sec = self.camera.read()
            if analysis is not None and seq != self._seen[key]:
                self._seen[key] = seq
                return analysis
            if time.perf_counter() >= ended:
                return None
            time.sleep(0.002)
        return None

    # -- hand --------------------------------------------------------------
    def _hand_loop(self) -> None:
        try:
            # 畫面已翻轉 → HandController.mirror 要 False，否則瞄準會反兩次
            # aspect 要傳「實際餵入去嘅 frame」嘅闊高比（analysis frame = 640x360），
            # 手形比例先唔會隨鏡頭 aspect 漂移（見 hand_control._to_metric）。
            self.hand = hand_mod.HandController(
                mirror=not self.mirrored_frame,
                aspect=ANALYSIS_W / float(ANALYSIS_H))
            if self.verbose:
                _log("[main] 手部模型 OK（手指槍：瞄準 / 拇指開火 / 手腕上抬開火 / 張掌或下揮換彈）")
        except Exception as exc:
            self.hand_error = repr(exc)
            _log(f"[main] ⚠ 手部模型載入失敗：{exc!r} → 改用滑鼠瞄準（見 README）")
            return

        while not self._stop.is_set():
            frame = self._await_new_frame("hand")
            if frame is None:
                continue
            if self._take_reset("hand"):
                try:
                    self.hand.reset()
                except Exception:
                    pass
            try:
                state = self.hand.process(frame)
            except Exception as exc:
                self.hand_error = repr(exc)
                _log(f"[main] hand.process() 出錯，停止手部執行緒：{exc!r}")
                return
            # 手勢開火 / 換彈：只累加旗標，唔可以喺呢條執行緒直接清零或覆寫，
            # 否則主迴圈慢一幀就吞槍、快一幀就重複開火（詳見 consume_trigger）。
            press_fire = bool(state.get("fire"))
            press_reload = bool(state.get("reload"))
            with self._lock:
                self._pending_fire = self._pending_fire or press_fire
                self._pending_reload = self._pending_reload or press_reload
                self._hand_state = dict(state)
                self._hand_seq += 1
                self._counts["hand"] += 1

    # -- pose（閃避）--------------------------------------------------------
    def _pose_loop(self) -> None:
        try:
            # 已翻轉 frame → landmarks 係鏡像座標，DodgeDetector 要 mirror=True。
            # 實測（真鏡頭 landmark 旋轉 + MediaPipe 對翻轉 frame 重新出標籤）：
            # 翻轉畫面裡 idx11 會座落喺玩家右肩位置，所以 cx 方向同 tilt 方向都被
            # 翻轉吸收咗，一個 sign 同時處理兩者 —— mirror=True 正確。
            self.dodger = dodge_mod.DodgeDetector(aspect=WIDTH / float(HEIGHT),
                                                  mirror=self.mirrored_frame,
                                                  auto_calibrate=True, verbose=False)
            if self.verbose:
                _log("[main] 姿態模型 OK（閃避：左右傾 / 低頭蹲下）")
        except Exception as exc:
            self.pose_error = repr(exc)
            _log(f"[main] ⚠ 姿態模型載入失敗：{exc!r} → 當作永遠冇閃避")
            return

        while not self._stop.is_set():
            frame = self._await_new_frame("pose")
            if frame is None:
                continue
            if self._take_reset("pose"):
                try:
                    self.dodger.reset()     # 重新校準（要企定定 12 幀，約 0.4 秒）
                except Exception:
                    pass
            try:
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                landmarks = self.dodger.detect(rgb)
                state = self.dodger.process(landmarks)
            except Exception as exc:
                self.pose_error = repr(exc)
                _log(f"[main] dodge 出錯，停止姿態執行緒：{exc!r}")
                return
            with self._lock:
                self._dodge_state = dict(state)
                self._dodge_seq += 1
                self._calibration = tuple(self.dodger.calibration_progress)
                self._calibrated = bool(self.dodger.calibrated)
                self._pose_visible = bool(getattr(self.dodger, "visible", False))
                self._counts["pose"] += 1

    # -- face（情緒）--------------------------------------------------------
    def _face_loop(self) -> None:
        try:
            self.telemetry = emotion_mod.EmotionTelemetry(verbose=False)
            if self.telemetry.available:
                if self.verbose:
                    _log("[main] 面部模型 OK（情緒遙測：黑屏 / 受擊 / 爆頭 三個事件）")
            else:
                self.face_error = self.telemetry.load_error or "FaceLandmarker 未就緒"
                _log(f"[main] ⚠ 面部模型未就緒（{self.face_error}）→ 情緒以純數據模式運作")
        except Exception as exc:
            self.face_error = repr(exc)
            _log(f"[main] ⚠ 情緒模組初始化失敗：{exc!r} → 唔會有情緒數據")
            return

        telemetry = self.telemetry
        while not self._stop.is_set():
            frame = self._await_new_frame("face")
            if frame is None:
                continue
            event = self._pop_event()
            # 用 session 相對時間（秒），CSV 的 t 就由 0 開始；MediaPipe 只要求嚴格遞增
            t_sec = self.clock()
            ts_ms = t_sec * 1000.0
            try:
                # 先當普通樣本餵（detect_bgr 內部會 note(None, t, blendshapes)），
                # 再明確地帶事件名 note 一次 —— 即使嗰刻見唔到人臉 / 模型降級，
                # 事件本身都要記錄，否則情緒指標永遠係 0。
                result = telemetry.detect_bgr(frame, ts_ms, None)
                if event is not None:
                    blends = getattr(result, "face_blendshapes", None) or []
                    blendshapes = blends[0] if blends and blends[0] else None
                    telemetry.note(event, t_sec, blendshapes)
                index = telemetry.index()
                series = telemetry.series(max_points=600)
            except Exception as exc:
                self.face_error = repr(exc)
                _log(f"[main] emotion 出錯，停止面部執行緒：{exc!r}")
                return
            with self._lock:
                self._emotion_index = dict(index)
                self._series = series
                self._counts["face"] += 1


# ---------------------------------------------------------------------------
# 冇手部模型時的備用輸入（滑鼠瞄準 / 左鍵開火 / E 換彈）
# ---------------------------------------------------------------------------

class MouseInput:
    """同 HandController 介面對齊的降級方案：主迴圈寫狀態，分析層照樣讀得到。"""

    def __init__(self) -> None:
        self._state = dict(DEFAULT_HAND_STATE)
        self._fire = False
        self._reload = False
        self._visible = True

    # 由主迴圈每幀呼叫
    def set_aim(self, x: float, y: float) -> None:
        self._state["aim_x"] = min(1.0, max(0.0, float(x)))
        self._state["aim_y"] = min(1.0, max(0.0, float(y)))

    def fire(self) -> None:
        self._fire = True

    def reload(self) -> None:
        self._reload = True

    # 同 HandController 一樣的介面
    def process(self, bgr_frame, t_now=None):
        state = dict(self._state)
        state["fire"] = bool(self._fire)
        state["reload"] = bool(self._reload)
        state["visible"] = self._visible
        state["landmarks"] = []
        self._fire = False
        self._reload = False
        return state

    def draw(self, *args, **kwargs) -> None:  # 冇骨架好畫
        return None

    def reset(self) -> None:
        self._state["aim_x"] = 0.5
        self._state["aim_y"] = 0.5

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 遊戲狀態
# ---------------------------------------------------------------------------

class Game:
    """一局遊戲的邏輯層：彈藥、黑屏、事件、特效計時。"""

    def __init__(self, manager, seed: int | None = None) -> None:
        self.mgr = manager
        self.rng = random.Random(seed)
        self.ammo = MAG_SIZE
        self.blackout_until = -1.0
        self.blackout_ready_at = 0.0
        self.hit_flash_until = -1.0
        self.fire_flash_until = -1.0
        self.dodge_hint = ("none", -1.0)
        self.events_seen = {"blackout": 0, "hit": 0, "headshot": 0}
        self.dry_clicks = 0
        #: 命中浮字：(x, y, text, color, born)
        self.popups: list = []

        # ---- 射擊特效 ----
        #: 彈道射線：(x1, y1, x2, y2, born)
        self.tracer: tuple | None = None
        #: 命中記號：(x, y, born, headshot)；冇中就唔畫
        self.hitmarker: tuple | None = None
        #: 震屏：到期時間 + 幅度（px）
        self.shake_until = -1.0
        self.shake_px = 0.0
        #: 本幀實際使用的準星（可能被 assist_aim 磁吸過）
        self.assisted_aim = (WIDTH * 0.5, HEIGHT * 0.5)
        #: 最後一次發生磁吸的時間（-1 = 未發生過）
        self.assist_hit_at = -1.0
        #: 閃避寬限：短時間內做過嘅閃避仍算有效，補償 pose 模型延遲
        self._dodge_mem_state = "none"
        self._dodge_mem_until = -1.0
        #: 閃避承諾：喪屍 id -> (姿勢, 到期時間)。
        #: 見到紅卡之後把正確姿勢連續保持，攻擊落下時兌現（見 DODGE_COMMIT_HOLD_S）。
        self._dodge_commit = {}
        self._dodge_done = set()
        #: 「同一個姿勢連續保持咗幾久」嘅追蹤（換姿勢就由零開始）。
        self._dodge_hold_pose = "none"
        self._dodge_hold_since = -1.0
        #: 已經兌現／過期嘅喪屍 id，防止同一隻重複承諾
        self._dodge_done = set()
        self.t0 = time.perf_counter()

    # -- 時間 --------------------------------------------------------------
    def now(self) -> float:
        return time.perf_counter() - self.t0

    def reset(self) -> None:
        self.mgr.reset()
        self.ammo = MAG_SIZE
        self.blackout_until = -1.0
        self.blackout_ready_at = self.now() + 1.5
        self.hit_flash_until = -1.0
        self.fire_flash_until = -1.0
        self.dodge_hint = ("none", -1.0)
        self.events_seen = {"blackout": 0, "hit": 0, "headshot": 0}
        self.popups.clear()
        self.tracer = None
        self.hitmarker = None
        self.shake_until = -1.0
        self.shake_px = 0.0
        self.assist_hit_at = -1.0
        self._dodge_mem_state = "none"
        self._dodge_mem_until = -1.0
        self._dodge_commit.clear()
        self._dodge_done.clear()
        self._dodge_hold_pose = "none"
        self._dodge_hold_since = -1.0

    # -- 特效進度（0 → 1，1 = 已完結）---------------------------------------
    def tracer_progress(self) -> float:
        if self.tracer is None:
            return 1.0
        return min(1.0, max(0.0, (self.now() - self.tracer[4]) / TRACER_SECONDS))

    def hitmarker_progress(self) -> float:
        if self.hitmarker is None:
            return 1.0
        return min(1.0, max(0.0, (self.now() - self.hitmarker[2]) / HITMARKER_SECONDS))

    def shake_offset(self) -> tuple[int, int]:
        """震屏位移（px）。用時間做 key 先會「震」而唔係「跳」。"""
        left = self.shake_until - self.now()
        if left <= 0.0 or self.shake_px <= 0.0:
            return (0, 0)
        amp = self.shake_px * (left / SHAKE_SECONDS)
        t = self.now() * 95.0
        return (int(round(math.sin(t * 1.7) * amp)),
                int(round(math.cos(t * 2.3) * amp * 0.7)))

    def _shake(self, px: float) -> None:
        # 取「現有震動」同「新震動」較大者，避免爆頭被受擊的輕震蓋過
        left = self.shake_until - self.now()
        current = self.shake_px * (left / SHAKE_SECONDS) if left > 0 else 0.0
        if px >= current:
            self.shake_px = float(px)
            self.shake_until = self.now() + SHAKE_SECONDS

    # -- 主邏輯 ------------------------------------------------------------
    def update(self, dt: float, hand_state: dict, dodge_state: dict,
               push_event, fire_pressed: bool | None = None,
               reload_pressed: bool | None = None) -> dict:
        """推進一幀；回傳本幀發生的事件（給 HUD / log 用）。

        ``fire_pressed`` / ``reload_pressed`` 由主迴圈經 ``Analyzer.consume_trigger()``
        原子讀走（或滑鼠備用模式的單幀脈衝）。唔傳就回退去讀 ``hand_state``。
        """
        now = self.now()
        fired = {"fire": False, "hit_direction": None, "dodged": False,
                 "blackout": False, "hit": False, "headshot": False,
                 "dry": False}

        if fire_pressed is None:
            fire_pressed = bool(hand_state.get("fire"))
        if reload_pressed is None:
            reload_pressed = bool(hand_state.get("reload"))

        # ---- 1) 手部輸入：換彈 / 開火 ----
        if reload_pressed and not self.mgr.game_over:
            self.ammo = MAG_SIZE

        aim_x = float(hand_state.get("aim_x", 0.5)) * WIDTH
        aim_y = float(hand_state.get("aim_y", 0.5)) * HEIGHT

        # 軟輔助瞄準：準星夠近就磁吸向喪屍頭／胸（模組冇呢個 method 就照原樣）
        raw_x, raw_y = aim_x, aim_y
        if not self.mgr.game_over:
            snap_fn = getattr(self.mgr, "assist_aim", None)
            if callable(snap_fn):
                try:
                    aim_x, aim_y = snap_fn(aim_x, aim_y)
                except Exception:
                    pass
        self.assisted_aim = (aim_x, aim_y)
        # 磁吸幅度 > 1px 就記住時間，等 HUD 可以閃一下「貼中目標」嘅圈
        if abs(aim_x - raw_x) > 1.0 or abs(aim_y - raw_y) > 1.0:
            self.assist_hit_at = now

        if fire_pressed and not self.mgr.game_over:
            origin = self._muzzle(hand_state)
            self.tracer = (origin[0], origin[1], aim_x, aim_y, now)
            if self.ammo > 0:
                self.ammo -= 1
                fired["fire"] = True
                self.fire_flash_until = now + FIRE_FLASH_SECONDS
                result = self.mgr.hit_test(aim_x, aim_y) or {}
                if result.get("hit"):
                    headshot = bool(result.get("headshot"))
                    self.hitmarker = (aim_x, aim_y, now, headshot)
                    if headshot:
                        fired["headshot"] = True
                        self.events_seen["headshot"] += 1
                        push_event("headshot")
                        label, color = "HEADSHOT +%d" % zombies_mod.SCORE_HEAD, (255, 214, 90)
                        self._shake(SHAKE_HEADSHOT_PX)
                    else:
                        label, color = "+%d" % zombies_mod.SCORE_BODY, (150, 230, 255)
                        self._shake(SHAKE_BODY_PX)
                    self.popups.append([aim_x, aim_y, label, color, now])
            else:
                self.dry_clicks += 1
                fired["dry"] = True

        # ---- 2) 喪屍推進 → 攻擊 ----
        # 【2026-12】短記憶（DODGE_MEM_S=0.45）已經移除。
        # 佢原本係補償 pose 延遲，但同新嘅「承諾制」疊加之後，亂郁
        # （每 0.25s 轉姿勢）單靠「攻擊前 0.45s 內曾經做過」就已經
        # 有 45% 閃得開 —— 等於「任何動作都算閃避」，違反設計。
        # 承諾制（下面 2a）已經覆蓋咗短記憶本來想解決嘅問題
        # （紅卡到落下 1.18–1.96s），而且要求「連續保持 0.30s」，
        # 亂郁保持唔到，所以唔會免疫。
        dodge_now = dodge_state.get("state", "none")

        # ---- 2a) 閃避承諾：見到紅卡 + 把正確姿勢連續保持 = 對嗰次攻擊嘅承諾 ----
        # 上面嘅短記憶只覆蓋 0.45s，但紅卡到攻擊落下要 1.18–1.96s，
        # 所以「見到警告做對動作然後放手」本來必定中招（實測 83%）。
        # 呢度將「見到警告之後把正確姿勢保持夠久」記落嚟，攻擊落下時兌現。
        #
        # 一定要「連續保持」DODGE_COMMIT_HOLD_S，唔可以「做過一次就算」：
        # 後者會令亂郁（每 0.25s 轉姿勢）都有 94% 閃得開，等於任何動作都算。
        # 見 DODGE_COMMIT_HOLD_S 上面嘅對照表。
        for zid in [k for k, (_p, exp) in self._dodge_commit.items() if now > exp]:
            del self._dodge_commit[zid]
        # 追蹤「同一個姿勢連續保持咗幾久」—— 換姿勢就由零開始計。
        if dodge_now != "none":
            if self._dodge_hold_pose != dodge_now:
                self._dodge_hold_pose = dodge_now
                self._dodge_hold_since = now
        else:
            self._dodge_hold_pose = "none"
            self._dodge_hold_since = -1.0
        _held = 0.0 if self._dodge_hold_since < 0 else now - self._dodge_hold_since
        for z in (self.mgr.get_state().get("incoming") or []):
            zid = z["id"]
            if zid in self._dodge_done:
                continue
            # 紅卡（或已 attacking）先開始認承諾
            if not (z["t"] >= hud_mod.WARN_CRIT_T or z["attacking"]):
                continue
            # 玩家而家做嘅姿勢係咪呢個方向要求嘅？而且要連續保持夠久。
            if (dodge_now != "none"
                    and zombies_mod.is_safe_attack(z["direction"], dodge_now)
                    and _held >= DODGE_COMMIT_HOLD_S):
                self._dodge_commit[zid] = (dodge_now, now + DODGE_COMMIT_KEEP_S)

        # 記錄 update 之前已經喺 attacking 嘅喪屍 id，咁樣今幀「新開打」嘅
        # 就係 diff 出嚟嗰批。用 id 配對而唔係用方向配對 —— 同一幀可以有
        # 兩隻同方向嘅喪屍，用方向配對會認錯人（實測會令承諾失效）。
        _before_attack_ids = {z["id"] for z in
                              (self.mgr.get_state().get("incoming") or [])
                              if z["attacking"]}
        attacks = self.mgr.update(dt) or []
        _after = self.mgr.get_state().get("incoming") or []
        _new_attackers = [z for z in _after
                          if z["attacking"] and z["id"] not in _before_attack_ids]
        for direction in attacks:
            fired["hit_direction"] = direction
            # 兌現承諾：喺今幀新開打嘅喪屍度搵同方向嗰隻，用 id 認人。
            committed = False
            for z in _new_attackers:
                if z["direction"] != direction:
                    continue
                if z["id"] in self._dodge_commit:
                    committed = True
                    self._dodge_done.add(z["id"])
                    self._dodge_commit.pop(z["id"], None)
                _new_attackers.remove(z)
                break
            # 承諾制：apply_attack() 會即刻扣血，所以一定要喺佢之前決定。
            # 如果玩家喺紅卡之後做過正確動作，呢一次攻擊當閃開（唔扣血）。
            if committed:
                self.mgr.dodged += 1
                safe = True
            else:
                safe = self.mgr.apply_attack(direction, dodge_now)
            if safe:
                fired["dodged"] = True
                self.dodge_hint = (direction, now + DODGE_HINT_SECONDS)
            else:
                fired["hit"] = True
                self.hit_flash_until = now + HIT_FLASH_SECONDS
                self.events_seen["hit"] += 1
                self._shake(SHAKE_HIT_PX)
                push_event("hit")

        # ---- 3) 黑屏（jumpscare）：每秒約 10% 機率，持續 0.3 秒 ----
        if (not self.mgr.game_over and now >= self.blackout_ready_at
                and now >= self.blackout_until):
            if self.rng.random() < BLACKOUT_RATE_PER_SEC * max(dt, 0.0):
                self.blackout_until = now + BLACKOUT_SECONDS
                self.blackout_ready_at = self.blackout_until + BLACKOUT_COOLDOWN
                fired["blackout"] = True
                self.events_seen["blackout"] += 1
                push_event("blackout")

        # ---- 4) 過期特效清理（0.75 秒內向上飄）----
        if self.popups:
            self.popups = [p for p in self.popups if now - p[4] < POPUP_SECONDS]
        if self.tracer is not None and now - self.tracer[4] >= TRACER_SECONDS:
            self.tracer = None
        if self.hitmarker is not None and now - self.hitmarker[2] >= HITMARKER_SECONDS:
            self.hitmarker = None

        return fired

    @staticmethod
    def _muzzle(hand_state: dict) -> tuple[float, float]:
        """彈道起點：手腕（landmark 0）；冇手就由右下角射上去。"""
        lms = hand_state.get("landmarks") or []
        if lms:
            try:
                lm = lms[0]
                if isinstance(lm, dict):
                    wx, wy = float(lm["x"]), float(lm["y"])
                else:
                    wx, wy = float(lm.x), float(lm.y)
                if 0.0 <= wx <= 1.0 and 0.0 <= wy <= 1.0:
                    return (wx * WIDTH, wy * HEIGHT)
            except Exception:
                pass
        return (WIDTH - 96.0, HEIGHT - 58.0)

    # -- 狀態 --------------------------------------------------------------
    def is_blackout(self) -> bool:
        return self.now() < self.blackout_until

    def hit_flash(self) -> float:
        left = self.hit_flash_until - self.now()
        return max(0.0, left / HIT_FLASH_SECONDS)

    def fire_flash(self) -> float:
        left = self.fire_flash_until - self.now()
        return max(0.0, left / FIRE_FLASH_SECONDS)

    def low_hp_pulse(self) -> float:
        """HP 低過門檻時的呼吸脈衝（0 → 1 → 0 循環）。"""
        try:
            hp = float(self.mgr.hp)
            hp_max = float(getattr(self.mgr, "hp_max", zombies_mod.HP_MAX) or 1.0)
        except Exception:
            return 0.0
        if self.mgr.game_over:
            return 0.0
        frac = hp / hp_max if hp_max > 0 else 1.0
        if frac >= LOW_HP_THRESHOLD / 100.0:
            return 0.0
        # 越低血跳得越快
        speed = 2.4 + (1.0 - frac) * 2.6
        base = 0.5 + 0.5 * math.sin(self.now() * speed)
        return float(max(0.0, min(1.0, base)))


# ---------------------------------------------------------------------------
# 繪圖
# ---------------------------------------------------------------------------

def _draw_hud(screen, hud, state, snap, game, fps_now, debug: bool) -> None:
    hud.draw(
        screen,
        state,
        snap["emotion_index"],
        fps=float(fps_now),
        dodge_state=snap["dodge"].get("state", "none"),
        ammo=(int(game.ammo), MAG_SIZE),
    )
    # 折線圖放左下角，但留返中間位俾 hud 嘅 LOW 箭頭（喺畫面正中底部）
    chart_rect = pygame.Rect(hud.margin, HEIGHT - hud.margin - 172, 548, 172)
    hud.draw_chart(screen, snap["series"], chart_rect)
    # 提示一律排在折線圖上面，唔好壓住圖表
    hint_y = chart_rect.top - 34

    # 校準提示（姿態模型頭 12 幀要靜止企定）
    if not snap["calibrated"]:
        got, need = snap["calibration"]
        hud.text(screen, f"CALIBRATING {got}/{need}  -  stand still, upper body in frame",
                 (WIDTH // 2, hint_y), 16, (255, 214, 120), bold=True, anchor="center")
    elif not snap["pose_visible"]:
        hud.text(screen, "STEP BACK - upper body not detected (dodge disabled)",
                 (WIDTH // 2, hint_y), 15, (255, 170, 110), bold=True, anchor="center")

    # 閃避成功提示
    direction, until = game.dodge_hint
    if direction != "none" and game.now() < until:
        hud.text(screen, f"DODGED {direction.upper()}", (WIDTH // 2, hint_y - 40),
                 22, (120, 255, 170), bold=True, anchor="center")

    # 換彈 / 冇彈提示
    if game.ammo <= 0 and not game.mgr.game_over:
        hud.text(screen, "OUT OF AMMO - SWIPE HAND UP TO RELOAD",
                 (WIDTH // 2, 112), 18, (255, 210, 90), bold=True, anchor="center")

    if debug:
        lines = [
            f"fps {fps_now:5.1f}   camera {game.mgr.w:.0f}x{game.mgr.h:.0f}",
            f"hand {'ok' if snap['counts']['hand'] else 'none'} / pose "
            f"{'ok' if snap['counts']['pose'] else 'none'} / face "
            f"{'ok' if snap['counts']['face'] else 'none'}",
            f"aim {snap['hand']['aim_x']:.3f},{snap['hand']['aim_y']:.3f}  "
            f"visible={snap['hand']['visible']}",
            f"dodge {snap['dodge']['state']}  dx={snap['dodge']['dx']:+.3f} "
            f"dy={snap['dodge']['dy']:+.3f}",
            f"events {game.events_seen}  dry={game.dry_clicks}",
        ]
        # 左上 HP 面板（hud 用 110px 高 + 邊距）下面，唔好壓住佢，亦唔好壓折線圖
        line_h = 14
        box = pygame.Rect(hud.margin, hud.margin + 148,
                          max(len(s) for s in lines) * 7 + 16, line_h * len(lines) + 10)
        layer = pygame.Surface(box.size, pygame.SRCALPHA)
        layer.fill((8, 10, 16, 170))
        screen.blit(layer, box.topleft)
        y = box.y + 5
        for line in lines:
            hud.text(screen, line, (box.x + 8, y), 12, (205, 218, 235))
            y += line_h


def _draw_overlays(screen, game, hud) -> None:
    # 中招紅色邊框
    flash = game.hit_flash()
    if flash > 0.0:
        alpha = int(150 * flash)
        border = 26
        layer = _layer("hit_flash")
        color = (220, 40, 40, alpha)
        pygame.draw.rect(layer, color, pygame.Rect(0, 0, WIDTH, border))
        pygame.draw.rect(layer, color, pygame.Rect(0, HEIGHT - border, WIDTH, border))
        pygame.draw.rect(layer, color, pygame.Rect(0, 0, border, HEIGHT))
        pygame.draw.rect(layer, color, pygame.Rect(WIDTH - border, 0, border, HEIGHT))
        screen.blit(layer, (0, 0))

    # 槍口閃光
    flash = game.fire_flash()
    if flash > 0.0:
        layer = _layer("fire_flash")
        layer.fill((255, 236, 180, int(46 * flash)))
        screen.blit(layer, (0, 0))

    # 命中浮字：向上飄 + 淡出（hud.text 會丟掉 alpha，所以自己 blit 一次）
    for x, y, label, color, born in game.popups:
        age = game.now() - born
        if age >= POPUP_SECONDS:
            continue
        k = age / POPUP_SECONDS                 # 0 → 1
        surf = hud._font(22, True).render(label, True, color)
        surf.set_alpha(int(255 * (1.0 - k) ** 1.5))
        screen.blit(surf, surf.get_rect(center=(int(x), int(y - 40 * k))))

    # 輔助瞄準：準星被磁吸時畫一個細圈，等你知道有貼到目標（0.25 秒）
    ax, ay = game.assisted_aim
    left = ASSIST_RING_SECONDS - (game.now() - game.assist_hit_at)
    if 0.0 < left <= ASSIST_RING_SECONDS:
        fade = left / ASSIST_RING_SECONDS
        ring = pygame.Surface((34, 34), pygame.SRCALPHA)
        pygame.draw.circle(ring, (255, 214, 120, int(190 * fade)), (17, 17), 12, 2)
        screen.blit(ring, ring.get_rect(center=(int(ax), int(ay))))


def _build_vignette(width: int, height: int, strength: float = VIGNETTE_STRENGTH,
                    inner: float = VIGNETTE_INNER):
    """預先算好一張四周變暗嘅 RGBA 圖（整個 session 只做一次）。

    用 numpy 一次算好所有 pixel，之後每幀只係 blit 一次，唔會拖慢 30 FPS。
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = (width - 1) * 0.5, (height - 1) * 0.5
    dx = (xx - cx) / max(cx, 1.0)
    dy = (yy - cy) / max(cy, 1.0)
    r = np.sqrt(dx * dx + dy * dy) / math.sqrt(2.0)     # 中心 0 → 角落 1
    t = np.clip((r - inner) / max(1e-6, 1.0 - inner), 0.0, 1.0)
    alpha = (t ** 1.7) * (255.0 * strength)
    rgba = np.zeros((height, width, 4), np.uint8)
    rgba[:, :, 3] = alpha.astype(np.uint8)
    try:
        return pygame.image.frombuffer(rgba.tobytes(), (width, height), "RGBA").convert_alpha()
    except Exception:
        return None


def _draw_tracer(screen, game) -> None:
    """開槍彈道：由手腕（冇手就右下角）射去準星，0.08 秒淡出。"""
    tracer = game.tracer
    if tracer is None:
        return
    p = game.tracer_progress()
    if p >= 1.0:
        return
    x1, y1, x2, y2, _born = tracer
    fade = 1.0 - p
    layer = _layer("tracer")
    # 外層光暈 → 內層亮芯，兩條線就有「曳光彈」嘅味道
    pygame.draw.line(layer, (255, 240, 200, int(70 * fade)), (x1, y1), (x2, y2), 7)
    pygame.draw.line(layer, (255, 255, 235, int(210 * fade)), (x1, y1), (x2, y2), 2)
    pygame.draw.circle(layer, (255, 236, 180, int(150 * fade)), (int(x2), int(y2)), 4)
    screen.blit(layer, (0, 0))


def _draw_hitmarker(screen, hud, game) -> None:
    """命中記號（白 X / 爆頭金色雙 X）—— 直接用 hud 的實作。"""
    marker = game.hitmarker
    if marker is None:
        return
    x, y, _born, headshot = marker
    p = game.hitmarker_progress()
    if p >= 1.0:
        return
    draw_fn = getattr(hud, "draw_hitmarker", None)
    if callable(draw_fn):
        try:
            draw_fn(screen, x, y, progress=p, headshot=bool(headshot))
            return
        except Exception:
            pass
    # 模組未升級時的簡單後備：一個會縮細嘅 X
    if p < 0.6:
        color = (255, 214, 90) if headshot else (255, 255, 255)
        layer = pygame.Surface((40, 40), pygame.SRCALPHA)
        a = int(255 * (1.0 - p / 0.6))
        pygame.draw.line(layer, color + (a,), (4, 4), (36, 36), 3)
        pygame.draw.line(layer, (color) + (a,), (36, 4), (4, 36), 3)
        screen.blit(layer, layer.get_rect(center=(int(x), int(y))))


def _draw_blackout(screen, hud) -> None:
    """黑屏事件：全黑 0.3 秒；保留一細行字，示範時講得清楚發生咩事。"""
    screen.fill((0, 0, 0))
    hud.text(screen, "BLACKOUT", (WIDTH // 2, HEIGHT // 2), 30, (150, 20, 20),
             bold=True, anchor="center")


def _draw_game_over(screen, hud, mgr) -> None:
    layer = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    layer.fill((6, 6, 10, 190))
    screen.blit(layer, (0, 0))
    hud.text(screen, "GAME OVER", (WIDTH // 2, HEIGHT // 2 - 60), 54, (255, 90, 90),
             bold=True, anchor="center")
    hud.text(screen, f"SCORE {mgr.score}   WAVE {mgr.wave}   KILLS {mgr.kills}",
             (WIDTH // 2, HEIGHT // 2 + 4), 24, (235, 235, 245), bold=True, anchor="center")
    hud.text(screen, GAME_OVER_HINT, (WIDTH // 2, HEIGHT // 2 + 46), 18,
             (200, 205, 220), anchor="center")


def _draw_splash(screen, hud, lines) -> None:
    layer = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    layer.fill((8, 10, 14, 205))
    screen.blit(layer, (0, 0))
    y = HEIGHT // 2 - 110
    for text, size, color, bold in lines:
        hud.text(screen, text, (WIDTH // 2, y), size, color, bold=bold, anchor="center")
        y += size + 18


def _draw_control_hints(screen, hud, snap, hand_state) -> None:
    """常駐操作提示 + 即時感應狀態：唔使估點開火／點閃避。"""
    x, y, w, h = WIDTH - 400, HEIGHT - 178, 392, 166
    panel = pygame.Surface((w, h), pygame.SRCALPHA)
    panel.fill((8, 12, 20, 188))
    pygame.draw.rect(panel, (86, 142, 196, 180), panel.get_rect(), 1)
    screen.blit(panel, (x, y))

    hand_ok = bool(hand_state.get("visible", False))
    prog = float(hand_state.get("trigger_progress", 0.0))
    cal = tuple(snap.get("calibration", (0, 0)))
    dod = str(snap.get("dodge", {}).get("state", "none")).upper()
    armed = bool(hand_state.get("armed", False))
    pinch_gap = float(hand_state.get("pinch_gap", 9.9))
    if hand_ok and armed:
        ready = "READY" if pinch_gap > 0.30 else "PINCH"
    else:
        ready = "NO HAND" if not hand_ok else "SHOW GUN"
    lines = [
        ("CONTROLS  (always available)", (150, 205, 245), True),
        ("FIRE   : finger gun + bend thumb", (225, 232, 240), False),
        ("         pinch, or raise wrist", (225, 232, 240), False),
        ("RELOAD : open palm 0.2s / swipe down / E", (225, 232, 240), False),
        ("DODGE  : side lean / duck / ARROW KEYS", (225, 232, 240), False),
        (f"HAND {'ON ' if hand_ok else 'OFF'}  {ready} {prog:.2f}  "
         f"DODGE {dod}  CAL {cal[0]}/{cal[1]}",
         (255, 214, 120), False),
        ("SPACE/CLICK also fire    D: skeleton    R: restart", (150, 160, 180), False),
    ]
    yy = y + 9
    for text, color, bold in lines:
        hud.text(screen, text, (x + 9, yy), 13, color, bold=bold)
        yy += 24


# ---------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="AR 喪屍圍城（Python + OpenCV + Pygame + MediaPipe）整合入口")
    parser.add_argument("--demo", action="store_true",
                        help="無鏡頭示範模式：用合成畫面代替鏡頭（練習 / 測試用）")
    parser.add_argument("--headless", action="store_true",
                        help="不開視窗（配合 --frames 做自動化測試）")
    parser.add_argument("--frames", type=int, default=0,
                        help="跑幾多幀之後自動離開（0 = 一直跑，直到按 q）")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX, help="鏡頭編號（預設 0）")
    parser.add_argument("--csv", default=DEFAULT_CSV_PATH, help="情緒 CSV 輸出路徑")
    parser.add_argument("--blackout-rate", type=float, default=BLACKOUT_RATE_PER_SEC,
                        help="黑屏事件每秒機率（預設 0.10）")
    parser.add_argument("--no-mirror", action="store_true",
                        help="關掉瞄準左右鏡像（準星同隻手左右相反時用）")
    parser.add_argument("--seed", type=int, default=None, help="隨機種子（示範可固定）")
    parser.add_argument("--verbose", action="store_true", help="印多啲 log")
    parser.add_argument("--voice-fire", dest="voice_fire", action="store_true",
                        default=True,
                        help="聲音開火：講「嘭」一聲都開得槍（預設開）")
    parser.add_argument("--no-voice-fire", dest="voice_fire", action="store_false",
                        help="關掉聲音開火（只留手勢 / 鍵盤 / 滑鼠）")
    parser.add_argument("--voice-device", type=int, default=None,
                        help="麥克風編號（預設用系統預設；睇 `python voice_fire.py check`）")
    parser.add_argument("--voice-cooldown", type=float, default=0.35,
                        help="聲音開火冷卻秒數（預設 0.35）")
    return parser.parse_args(argv)


def run(args) -> int:
    _utf8_console()

    global BLACKOUT_RATE_PER_SEC
    BLACKOUT_RATE_PER_SEC = max(0.0, float(args.blackout_rate))

    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    # ---- pygame 初始化 ----
    pygame.init()
    try:
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
    except Exception as exc:
        _log(f"[main] 開唔到視窗：{exc!r}")
        return 3
    pygame.display.set_caption("AR Zombie Siege - finger gun + dodge + emotion telemetry")
    clock = pygame.time.Clock()
    hud = hud_mod.Hud(width=WIDTH, height=HEIGHT)

    # ---- 影像來源 ----
    # 真鏡頭預設水平翻轉（照鏡方向）→ 手、準星、左右閃避全部 1:1 對齊。
    # --no-mirror 就唔翻轉（等同舊版行為）。
    camera = CameraSource(args.camera, demo=bool(args.demo),
                          width=CAMERA_WIDTH, height=CAMERA_HEIGHT,
                          flip=not bool(args.no_mirror))
    if not camera.start():
        _log(f"[main] ⚠ {camera.error}")
        _log("[main] 可以試：① 檢查 Windows 設定 → 私隱 → 相機 ② 關掉 Zoom/Teams")
        _log("[main]       ③ 換鏡頭 --camera 1 ④ 冇鏡頭就用 --demo 練習流程")
        pygame.quit()
        return 4
    _log(f"[main] 影像來源：{camera.source_name}"
         f"（畫面{'已' if camera.flip else '未'}左右翻轉）")

    # ---- 三個模型（背景執行緒）----
    analyzer = Analyzer(camera, verbose=True, mirrored_frame=camera.flip)
    analyzer.start()
    # 等第一個模型結果，避免一開場 aim 亂跳
    deadline = time.perf_counter() + 6.0
    while time.perf_counter() < deadline:
        snap = analyzer.snapshot()
        if snap["counts"]["hand"] or analyzer.hand_error:
            break
        time.sleep(0.05)

    hand_fallback = None
    if analyzer.hand_error and analyzer.hand is None:
        hand_fallback = MouseInput()
        _log("[main] 已啟用滑鼠備用輸入：移動滑鼠瞄準、左鍵開火、E 換彈")

    # ---- 遊戲 ----
    manager = zombies_mod.ZombieManager(WIDTH, HEIGHT, seed=args.seed)
    manager.hp_max = zombies_mod.HP_MAX
    game = Game(manager, seed=args.seed)

    # ---- 聲音開火（可選；失敗一律降級，唔會阻住開局）----
    voice = None
    if getattr(args, "voice_fire", True):
        try:
            import voice_fire as vf
            vcfg = vf.VoiceConfig(device=args.voice_device,
                                  cooldown=max(0.0, float(args.voice_cooldown)))
            # on_fire 喺 voice_fire 自己嘅執行緒跑，press_fire() 本身有鎖，安全。
            voice = vf.VoiceTrigger(vcfg, analyzer.press_fire, verbose=args.verbose)
            if voice.start():
                _log("[main] 聲音開火已啟動：講「嘭」一聲就開槍"
                     "（同手勢 / 鍵盤 / 滑鼠並存，--no-voice-fire 可關）")
            else:
                _log(f"[main] ⚠ 聲音開火啟動失敗：{voice.error or '原因不明'}")
                _log("[main]   手勢 / 鍵盤 / 滑鼠開火不受影響；"
                     "睇 `python voice_fire.py check` 排查")
                voice = None
        except Exception as exc:                      # noqa: BLE001
            _log(f"[main] ⚠ 聲音開火載入失敗（{exc!r}）→ 只用原有開火方式")
            voice = None

    _log("[main] 按 q 離開（離開前會寫 %s）" % args.csv)
    _log("[main] 手勢：食指瞄準 / 拇指捏下開火 / 手腕上抬開火 / 手掌張開或下揮換彈 / 左右傾・低頭閃避")

    # 保護真數據：demo 模式的合成畫面冇人臉，寫出嚟嘅指數永遠係 0。
    # 如果目標 CSV 已經有真數據，出聲提醒（唔強制改路徑，以免違反 --csv 語義）。
    if args.demo:
        try:
            if os.path.isfile(args.csv) and os.path.getsize(args.csv) > 0:
                with open(args.csv, "r", encoding="utf-8-sig") as fh:
                    existing = max(0, sum(1 for _ in fh) - 1)
                if existing > 0:
                    _log(f"[main] ⚠ --demo 會覆寫 {args.csv}（現有 {existing} 行真數據，"
                         f"指數永遠 0）→ 建議改用 --csv 另一個檔")
        except Exception:
            pass

    debug = bool(args.verbose)
    frame_index = 0
    running = True
    fps_now = 0.0
    splash_until = time.perf_counter() + (0.0 if args.headless else 2.6)

    # 預先做好 AR 氛圍層：冷色暗化 + 四周暗角（一次算好，每幀只 blit）
    shade = pygame.Surface((WIDTH, HEIGHT))
    shade.fill((6, 8, 14))
    shade.set_alpha(70)
    vignette = _build_vignette(WIDTH, HEIGHT)

    try:
        while running:
            dt = min(clock.tick(FPS) / 1000.0, 0.1)
            frame_index += 1

            # ---------- 事件 ----------
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_r:
                        manager.reset()
                        game.reset()
                        # 手部狀態 + 姿態校準都交由 worker 執行緒處理（唔可以跨執行緒
                        # 同時掂同一個 landmarker）
                        analyzer.request_reset()
                        _log("[main] 重開一局（姿態重新校準，請企定定）")
                    elif event.key == pygame.K_b:
                        game.blackout_until = game.now() + BLACKOUT_SECONDS
                        game.blackout_ready_at = game.blackout_until + BLACKOUT_COOLDOWN
                        game.events_seen["blackout"] += 1
                        analyzer.push_event("blackout")
                        _log("[main] 手動黑屏事件")
                    elif event.key == pygame.K_d:
                        debug = not debug
                    elif event.key == pygame.K_m:
                        if analyzer.hand is not None:
                            analyzer.hand.mirror = not analyzer.hand.mirror
                            _log("[main] 瞄準鏡像 = %s" % analyzer.hand.mirror)
                    elif event.key == pygame.K_e:
                        # 手勢換彈 + 鍵盤換彈 同時可用（示範應急）
                        analyzer.press_reload()
                    elif event.key == pygame.K_SPACE:
                        analyzer.press_fire()
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    # 滑鼠左鍵 / 右鍵任何時候都開得槍：手勢正常運作都照用（示範應急）。
                    # 手部模型運作時只借「按鍵」，瞄準仍然用食指；模型壞咗就順便
                    # 用滑鼠指標做瞄準（見下面 hand_fallback 那段）。
                    if event.button == 1:
                        analyzer.press_fire()
                        if hand_fallback is not None:
                            hand_fallback.fire()
                    elif event.button == 3:
                        analyzer.press_reload()
                        if hand_fallback is not None:
                            hand_fallback.reload()

            # ---------- 讀 frame → 分析快照 ----------
            display, analysis, seq, _t = camera.read()
            snap = analyzer.snapshot()

            # 扳機走「鎖存旗標」通道：手勢 / 鍵盤 / 滑鼠全部合併成一槍
            fire_pressed, reload_pressed = analyzer.consume_trigger()

            if hand_fallback is not None:
                mx, my = pygame.mouse.get_pos()
                hand_fallback.set_aim(mx / float(WIDTH), my / float(HEIGHT))
                hand_state = hand_fallback.process(analysis)
                fire_pressed = fire_pressed or bool(hand_state.get("fire"))
                reload_pressed = reload_pressed or bool(hand_state.get("reload"))
            else:
                hand_state = snap["hand"]

            dodge_state = snap["dodge"]

            # 方向鍵係閃避嘅應急後備：pose 感應唔到都照樣閃（示好用）。
            # [改動] 上鍵由 "lean" 改成 "duck"。low 收窄成只收 duck 之後，
            # "lean" 對四個方向全部唔安全（見 _SAFE_MAP），按上鍵等於冇反應。
            # 上鍵語意上對應「由上方撲落嚟」，同 duck 一致；下鍵亦係 duck。
            keys = pygame.key.get_pressed()
            key_dodge = "none"
            if keys[pygame.K_LEFT]:
                key_dodge = "left"
            elif keys[pygame.K_RIGHT]:
                key_dodge = "right"
            elif keys[pygame.K_DOWN]:
                key_dodge = "duck"
            elif keys[pygame.K_UP]:
                key_dodge = "duck"
            if key_dodge != "none":
                dodge_state = dict(dodge_state)
                dodge_state["state"] = key_dodge

            # ---------- 遊戲邏輯 ----------
            game.update(dt, hand_state, dodge_state, analyzer.push_event,
                        fire_pressed=fire_pressed, reload_pressed=reload_pressed)

            # ---------- 繪圖 ----------
            shake = game.shake_offset()
            if display is not None:
                frame_surf = pygame.image.frombuffer(
                    display.tobytes(), (WIDTH, HEIGHT), "BGR")
                _blit_shaken(screen, frame_surf, shake)
            else:
                screen.fill((10, 12, 16))
            # 冷色調：藍綠保留、紅色壓低 → 恐怖氛圍（一次 blit，無額外開銷）
            screen.fill(AR_TINT_MULT, special_flags=pygame.BLEND_RGB_MULT)
            screen.blit(shade, (0, 0))

            manager.draw(screen)

            if hand_fallback is None and analyzer.hand is not None:
                try:
                    # 綠色手骨架預設收埋（會遮住喪屍），按 D 開關
                    analyzer.hand.draw(screen, hand_state, WIDTH, HEIGHT,
                                       show_skeleton=debug)
                except Exception:
                    pass

            # 彈道射線屬於「世界層」：喺暗角之下，會被暗角壓暗少少（自然）
            _draw_tracer(screen, game)

            # 暗角：疊喺世界層之上、HUD 之下 —— HUD 保持清晰，四周圍入黑
            if vignette is not None:
                screen.blit(vignette, (0, 0))

            state = dict(manager.get_state())
            state["hp_max"] = getattr(manager, "hp_max", zombies_mod.HP_MAX)
            fps_now = clock.get_fps()
            _draw_hud(screen, hud, state, snap, game, fps_now, debug)
            _draw_overlays(screen, game, hud)
            _draw_hitmarker(screen, hud, game)

            # 低血：呼吸式紅脈衝邊框
            pulse = game.low_hp_pulse()
            if pulse > 0.0:
                _low_hp_layer = _layer("low_hp")
                edge = 30
                color = (210, 32, 40, int(130 * pulse))
                pygame.draw.rect(_low_hp_layer, color, pygame.Rect(0, 0, WIDTH, edge))
                pygame.draw.rect(_low_hp_layer, color, pygame.Rect(0, HEIGHT - edge, WIDTH, edge))
                pygame.draw.rect(_low_hp_layer, color, pygame.Rect(0, 0, edge, HEIGHT))
                pygame.draw.rect(_low_hp_layer, color, pygame.Rect(WIDTH - edge, 0, edge, HEIGHT))
                screen.blit(_low_hp_layer, (0, 0))

            if game.is_blackout():
                _draw_blackout(screen, hud)
            elif manager.game_over:
                _draw_game_over(screen, hud, manager)

            _draw_control_hints(screen, hud, snap, hand_state)

            if splash_until and time.perf_counter() < splash_until:
                _draw_splash(screen, hud, [
                    ("AR ZOMBIE SIEGE", 40, (240, 244, 250), True),
                    ("finger gun  /  dodge  /  emotion telemetry", 18, (170, 200, 230), False),
                    ("aim with index finger  -  bend thumb in, pinch, or raise wrist to fire", 16, (205, 212, 225), False),
                    ("open palm to reload  -  side lean to dodge L/R, duck for HIGH and LOW", 16, (205, 212, 225), False),
                    ("backup: SPACE fire   E reload   ARROWS dodge", 16, (255, 214, 120), False),
                    ("Q = quit   R = restart   D = debug", 14, (150, 160, 180), False),
                ])

            pygame.display.flip()

            if args.frames and frame_index >= args.frames:
                running = False

    except KeyboardInterrupt:
        _log("[main] Ctrl+C，收工")
    finally:
        # ---- 收工：先停聲音（最快釋放麥克風），再停執行緒、寫 CSV、放模型 ----
        if voice is not None:
            try:
                voice.stop()
            except Exception as exc:                  # noqa: BLE001
                _log(f"[main] ⚠ 停聲音開火出錯：{exc!r}")
        analyzer.stop()
        stats = {}
        telemetry = analyzer.telemetry
        if telemetry is not None:
            try:
                telemetry.flush()
                stats = telemetry.stats()
                path = telemetry.save_csv(args.csv)
                _log(f"[main] 情緒 CSV 已寫出：{path}（{stats.get('rows', 0)} 行）")
                _log(f"[main] 情緒指數：startle={stats['index']['startle']:.3f} "
                     f"frustration={stats['index']['frustration']:.3f} "
                     f"joy={stats['index']['joy']:.3f}")
            except Exception as exc:
                _log(f"[main] ⚠ 寫 CSV 失敗：{exc!r}")
        analyzer.close()
        camera.close()
        _log(f"[main] 本局結束：score={manager.score} kills={manager.kills} "
             f"headshots={manager.headshots} hits_taken={manager.hits_taken} "
             f"dodged={manager.dodged} wave={manager.wave} "
             f"events={game.events_seen} frames={frame_index} fps={fps_now:.1f}")
        pygame.quit()
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
