# -*- coding: utf-8 -*-
"""開火手勢準確度測試器（可離線自檢 + 可選真鏡頭）。

只 import cv2 / numpy / hand_control —— 唔會載入遊戲、喪屍、姿態（pose）或
面部（face）模型，唔會開 pygame，亦唔會改 hand_control.py 嘅任何門檻。

兩種用法
--------
1) 離線自動檢查（唔開鏡頭，可以 CI / 示範前一分鐘跑）
       python fire_test.py --offline
   用合成手勢餵真 HandController.process()，逐項對照 hand_control.py 實際
   觸發條件，檢查：兩條開火路徑（手指槍扣扳機 / 捏合）、中立 / 貼 PIP /
   握拳唔會誤開火、按下沿只出一槍、0.2s debounce、遠近比例不變、
   短暫甩手寬限、CSV 匯出格式。
   全部 PASS 回傳 0，有 FAIL 回傳 1。

2) 真鏡頭真人測試（要你親自坐喺鏡頭前）
       python fire_test.py
   畫面顯示手骨架、HAND 狀態、trigger / progress、姿勢門控、觸發來源，
   以及實際鏡頭解析度同 FPS。N = 中立誤觸測試；
   1 = 手指槍扣扳機；2 = 捏合（兩者都應該開火）；3/4 = 反例（貼 PIP / 握拳）；
   SPACE = 開始一次；R = 重設；S = 匯出 CSV；H = 印操作指引；Q / ESC = 離開。

判準（PASS_CRITERIA，兩邊都用同一套）
------------------------------------
    開火動作           偵測率 >= 90%（至少 10 次，建議 20 次）
    平均反應延遲        <= 0.70 s
    單次最差延遲        <= 1.50 s
    中立誤觸率          <= 1.0 次 / 分鐘（建議 60 秒以上）
    反例手勢（貼 PIP / 握拳）一次都唔可以開火
    起手時扳機已按住    = 無效嘗試，唔會計入（避免「一開始就當觸發」）

開火動作（以 hand_control.py 現行條件為準，全部除以手掌尺度 palm）
    姿勢門控：食指(5/6/7/8) 伸直 + 中指/無名指/尾指至少 2 隻屈曲
    路徑 A —— 手指槍：拇指尖(4) 到「食指近節線段 5→6」嘅垂直距離 / palm
            <= PRESS_ON_RATIO  = 扣落；>= PRESS_OFF_RATIO = 放開（遲滯）；
            投影點要落喺近節（t 喺 PRESS_ZONE_LO..PRESS_ZONE_HI）
    路徑 B —— 捏合：拇指尖(4) ↔ 食指指尖(8) 距離 / palm
            <= PINCH_FIRE_GAP = 捏落；>= PINCH_OFF_GAP = 放開
            （捏合唔使過「落喺近節」嗰關，但食指要伸直）
    反例：單純握拳、拇指貼 PIP、張開手掌、只瞄準 —— 全部唔會開火
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np

import hand_control as hand_mod


WINDOW = "Fire Gesture Test"

LABELS = {
    "1": "TRIGGER",
    "2": "PINCH",
    "3": "PIP",
    "4": "FIST",
}

GESTURE_HELP = {
    "TRIGGER": "手指槍扣扳機：食指伸直指住前方，中指/無名指/尾指屈曲，"
               "拇指側面橫向壓向食指近節（主要開火動作）",
    "PINCH": "捏合：食指伸直，拇指尖同食指指尖貼埋（第二條開火路徑，"
             "因為真人做得最自然、量度差距最大）",
    "PIP": "拇指貼 PIP（反例）：拇指肚壓向食指第二關節，唔應該開火",
    "FIST": "握拳（反例）：五指收埋成拳，唔應該開火",
}

# 每種標籤預期嘅結果：TRIGGER / PINCH 要開火；其餘係反例，開火 = 錯
EXPECTED_FIRE = {
    "TRIGGER": True,
    "PINCH": True,
    "PIP": False,
    "FIST": False,
}

PASS_CRITERIA = {
    "min_attempts": 10,
    "min_detect_rate": 0.90,
    "max_mean_latency_s": 0.70,
    "max_worst_latency_s": 1.50,
    "max_false_per_minute": 1.0,
    "min_neutral_seconds": 60.0,
}

HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

# 由 hand_control 讀出嘅門檻（只讀，唔改；模組版本唔同都用預設值頂住）
PALM_MIN = float(getattr(hand_mod, "PALM_MIN", 0.04))
PRESS_ON = float(getattr(hand_mod, "PRESS_ON_RATIO", 0.40))
PRESS_OFF = float(getattr(hand_mod, "PRESS_OFF_RATIO", 0.54))
ZONE_LO = float(getattr(hand_mod, "PRESS_ZONE_LO", -0.15))
ZONE_HI = float(getattr(hand_mod, "PRESS_ZONE_HI", 0.80))
JOINT_MIN = float(getattr(hand_mod, "PRESS_JOINT_MIN", 0.10))
TIP_GAP_MIN = float(getattr(hand_mod, "PRESS_TIP_GAP_MIN", 0.35))
CURL_MIN = int(getattr(hand_mod, "CURL_MIN_FINGERS", 2))
PINCH_ON = float(getattr(hand_mod, "PINCH_FIRE_GAP", 0.16))
PINCH_OFF = float(getattr(hand_mod, "PINCH_OFF_GAP", 0.30))
EXTEND_RATIO = float(getattr(hand_mod, "OPEN_PALM_EXTEND_RATIO", 1.35))
COOLDOWN_S = float(getattr(hand_mod, "FIRE_COOLDOWN_S", 0.20))
GRACE_S = float(getattr(hand_mod, "GRACE_S", 0.12))
CAMERA_WIDTH = 1280            # 想請求嘅預覽解析度
CAMERA_HEIGHT = 720
MIN_FPS = 20.0                 # 低過呢個 FPS 就自動回退細一級解析度


# --------------------------------------------------------------------------
# 基本量測
# --------------------------------------------------------------------------
def _distance(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _seg_perp(p, a, b) -> tuple[float, float]:
    """點 p 到線段 a→b 嘅垂直距離同投影參數 t（t 可以 <0 / >1）。"""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    px, py = float(p[0]), float(p[1])
    vx, vy = bx - ax, by - ay
    length2 = vx * vx + vy * vy
    if length2 < 1e-12:
        return math.hypot(px - ax, py - ay), 0.0
    t = ((px - ax) * vx + (py - ay) * vy) / length2
    cx, cy = ax + t * vx, ay + t * vy
    return math.hypot(px - cx, py - cy), t


def _finger_extended(lm, mcp: int, scale: float) -> bool:
    """同 hand_control 一樣嘅「伸直」判準：指尖(mcp+3) 離手腕 > MCP 離手腕 × EXTEND_RATIO。"""
    wrist = lm[0]
    d_tip = _distance(lm[mcp + 3], wrist)
    d_mcp = _distance(lm[mcp], wrist)
    return d_tip > d_mcp * EXTEND_RATIO


def _measure(state: dict) -> dict:
    """讀 hand_control 自己計出嚟嘅扳機量度（唔自己重算，唔改佢嘅門檻）。

    以前呢度會由 landmarks 重新計一次；但 hand_control 嘅量度係
    「aspect 修正 + 3D 距離」，外部重算好容易同內部漂移（舊版就係咁樣
    喺 16:9 之下偷偷差 42%）。所以而家直接讀 state 入面 hand_control
    已經計好嘅數，只負責套門檻去判原因。
    """
    if not state.get("landmarks"):
        return {}
    try:
        press = float(state["press"])
        t = float(state["press_t"])
        joint = float(state["press_joint"])
        tip_gap = float(state["press_gap"])
    except (KeyError, TypeError, ValueError):
        return {}
    in_zone = ZONE_LO <= t <= ZONE_HI
    clear = joint >= JOINT_MIN and tip_gap >= TIP_GAP_MIN
    # 捏合路徑：同 hand_control 一樣只睇「食指伸直 + 指尖貼埋」
    index_ext = bool(state.get("index_ext", False))
    pinch = index_ext and tip_gap <= PINCH_ON
    return {
        "press": press,
        "t": t,
        "joint": joint,
        "tip_gap": tip_gap,
        "in_zone": in_zone,
        "clear": clear,
        "pinch": pinch,
        "gate": bool(state.get("armed", False)),
        "armed": bool(state.get("armed", False)),
        "index_ext": index_ext,
        "curled": int(state.get("curled", 0)),
    }


def _trigger_reasons(state: dict) -> tuple[str, ...]:
    """逐項報告點解呢幀會 / 唔會開火（用嚟顯示觸發來源同診斷）。

    回傳項目（有幾多個唔過就列幾多個）：
        冇手 / 姿勢門控唔過 / 拇指唔喺近節 / 太近關節（似捏合）/ 按得唔夠實
    全部通過就回傳 ("TRIGGER",)。

    另外仲有一條獨立嘅捏合路徑（PINCH）—— 拇指尖同食指尖貼埋就開火，
    唔使過 zone / clear 嗰幾關。呢點係 2026-12 因應用戶「射擊太難識別」
    而加，同 main.py 畫面一直寫住嘅「pinch to fire」對齊。
    """
    m = _measure(state)
    if not m:
        return ("NO HAND",)
    if m["pinch"]:
        return ("PINCH",)
    if not m["gate"]:
        return ("GATE (index must be straight, 2+ curled)",)
    if not m["in_zone"]:
        return ("THUMB OFF ZONE",)
    if not m["clear"]:
        return ("TOO CLOSE TO JOINT (pinch)",)
    if m["press"] > PRESS_ON:
        return ("NOT PRESSED DEEP ENOUGH",)
    return ("TRIGGER",)


def _progress_values(state: dict) -> dict:
    """CSV 用的原始量度（方便日後重現 / 調參）。"""
    m = _measure(state)
    if not m:
        return {}
    return {
        "press_ratio": round(m["press"], 4),
        "press_t": round(m["t"], 3),
        "joint_ratio": round(m["joint"], 4),
        "tip_gap": round(m["tip_gap"], 4),
        "curled": m["curled"],
        "index_ext": int(m["index_ext"]),
        "armed": int(m["armed"]),
    }


# --------------------------------------------------------------------------
# 測試記帳（純邏輯，唔識 OpenCV —— 離線同真鏡頭共用同一份）
# --------------------------------------------------------------------------
class FireSession:
    """逐次嘗試 / 中立窗口 / 誤觸 / 漏判 的記帳器。"""

    def __init__(self, labels, attempt_seconds: float = 6.0,
                 neutral_seconds: float = 15.0):
        self.labels = tuple(labels)
        self.attempt_seconds = float(attempt_seconds)
        self.neutral_seconds = float(neutral_seconds)
        self.selected = self.labels[0]
        self.reset()

    # -- 狀態 --------------------------------------------------------------
    def reset(self) -> None:
        self.stats = {
            label: {"attempts": 0, "detected": 0, "missed": 0, "blocked": 0,
                    "false_positive": 0, "latencies": [], "progress": []}
            for label in self.labels
        }
        self.records: list[dict] = []
        self.false_positives = 0
        self.unlabelled = 0
        self.refused_pressed = 0
        self.neutral_done = 0.0
        self.neutral_until = 0.0
        self.trial = None
        self._neutral_started = 0.0
        # 按 R 重設時要保留鏡頭資訊（否則 CSV 會冇實際解析度）
        self.camera_info = getattr(self, "camera_info", {})

    def select(self, label: str) -> str:
        if label in self.stats:
            self.selected = label
        return self.selected

    def select_key(self, key: str) -> str:
        return self.select(LABELS[key]) if key in LABELS else self.selected

    # -- 中立誤觸窗口 ------------------------------------------------------
    def start_neutral(self, now: float) -> str:
        if self.neutral_until:
            self.stop_neutral(now)
            return "Neutral test stopped"
        if self.trial is not None:
            return "Finish the active trigger attempt first"
        self._neutral_started = now
        self.neutral_until = now + self.neutral_seconds
        return "Stay relaxed; do not make a firing gesture"

    def stop_neutral(self, now: float) -> None:
        if not self.neutral_until:
            return
        self.neutral_done += max(0.0, min(now, self.neutral_until) - self._neutral_started)
        self.neutral_until = 0.0
        self._neutral_started = 0.0

    def neutral_elapsed(self, now: float) -> float:
        total = self.neutral_done
        if self.neutral_until:
            total += max(0.0, min(now, self.neutral_until) - self._neutral_started)
        return total

    def false_per_minute(self, now: float) -> float:
        elapsed = self.neutral_elapsed(now)
        return (self.false_positives * 60.0 / elapsed) if elapsed > 0 else 0.0

    # -- 一次嘗試 ----------------------------------------------------------
    def arm(self, now: float, pressed: bool) -> tuple[bool, str]:
        """開始一次嘗試；起手時扳機已按住會拒絕（否則計唔到真反應時間）。"""
        if self.trial is not None:
            return False, "Attempt already running"
        if pressed:
            self.refused_pressed += 1
            return False, "RELEASE the trigger first, then press SPACE"
        if self.neutral_until:
            self.stop_neutral(now)
        label = self.selected
        self.stats[label]["attempts"] += 1
        self.trial = {"label": label, "started": now,
                      "deadline": now + self.attempt_seconds}
        return True, f"Attempt armed: {label}"

    def tick(self, now: float, state: dict) -> list[dict]:
        """每幀叫一次；回傳今幀發生嘅事件（已同時寫入記帳）。

        TRIGGER  ：等到 fire=True 才算成功（記延遲）；逾時 = 漏判。
        反例手勢 ：整段窗口都唔應該 fire；一旦 fire = 誤觸（false_positive）；
                    窗口走完都冇 fire = 正確擋住（blocked，算成功）。
        """
        events: list[dict] = []
        fire = bool(state.get("fire"))
        reasons = "|".join(state.get("reasons") or ())
        progress = round(float(state.get("trigger_progress", 0.0)), 3)
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")

        if self.neutral_until and now >= self.neutral_until:
            self.stop_neutral(self.neutral_until)
            events.append({"kind": "neutral_done"})

        if self.trial is not None:
            label = self.trial["label"]
            expect_fire = EXPECTED_FIRE.get(label, True)
            slot = self.stats[label]
            row = {"record_type": "trial", "time": stamp, "label": label,
                   "reasons": reasons, "trigger_progress": progress}
            row.update(state.get("ratios") or {})

            if expect_fire and fire:
                latency = max(0.0, now - self.trial["started"])
                slot["detected"] += 1
                slot["latencies"].append(latency)
                slot["progress"].append(progress)
                row.update({"result": "detected",
                            "latency_s": round(latency, 3)})
                self.records.append(row)
                self.trial = None
                events.append({"kind": "detected", "label": label,
                               "latency": latency, "reasons": reasons,
                               "progress": progress})
            elif (not expect_fire) and fire:
                # 反例手勢竟然開火 = 誤觸，即刻結束呢次嘗試
                slot["false_positive"] += 1
                row.update({"result": "false_positive",
                            "latency_s": round(max(0.0, now - self.trial["started"]), 3)})
                self.records.append(row)
                self.trial = None
                events.append({"kind": "wrong_source", "label": label,
                               "expected": "must NOT fire", "reasons": reasons,
                               "progress": progress})
            elif now >= self.trial["deadline"]:
                if expect_fire:
                    slot["missed"] += 1
                    row["result"] = "missed"
                    events.append({"kind": "missed", "label": label,
                                   "reasons": reasons, "progress": progress})
                else:
                    slot["blocked"] += 1
                    row["result"] = "blocked"
                    events.append({"kind": "blocked", "label": label,
                                   "reasons": reasons, "progress": progress})
                self.records.append(row)
                self.trial = None
        elif self.neutral_until:
            if fire:
                self.false_positives += 1
                self.records.append({"record_type": "neutral", "time": stamp,
                                     "label": "NEUTRAL",
                                     "result": "false_positive",
                                     "reasons": reasons,
                                     "trigger_progress": progress})
                events.append({"kind": "false_positive", "reasons": reasons,
                               "progress": progress})
        elif fire:
            self.unlabelled += 1
            events.append({"kind": "unlabelled", "reasons": reasons,
                           "progress": progress})

        return events

    # -- 統計 / 判準 --------------------------------------------------------
    def summary(self) -> dict:
        out = {}
        for label, item in self.stats.items():
            lat = item["latencies"]
            attempts = item["attempts"]
            expect_fire = EXPECTED_FIRE.get(label, True)
            wins = item["detected"] if expect_fire else item["blocked"]
            out[label] = {
                "attempts": attempts,
                "expect_fire": expect_fire,
                "detected": item["detected"],
                "missed": item["missed"],
                "blocked": item["blocked"],
                "false_positive": item["false_positive"],
                "mean_latency_s": round(sum(lat) / len(lat), 3) if lat else 0.0,
                "worst_latency_s": round(max(lat), 3) if lat else 0.0,
                "success_rate": round(wins / attempts, 3) if attempts else 0.0,
            }
        return out

    def verdict(self, now: float) -> tuple[bool, list[str]]:
        """按 PASS_CRITERIA 判斷今次測試算唔算合格（未夠數據會講明）。"""
        notes = []
        ok = True
        summ = self.summary()
        tested = 0
        for label, item in summ.items():
            if item["attempts"] == 0:
                notes.append(f"{label}: 未試過")
                ok = False
                continue
            tested += 1
            if item["attempts"] < PASS_CRITERIA["min_attempts"]:
                notes.append(f"{label}: 得 {item['attempts']} 次（要 "
                             f">= {PASS_CRITERIA['min_attempts']}）")
                ok = False
            if item["success_rate"] < PASS_CRITERIA["min_detect_rate"]:
                notes.append(f"{label}: 成功率 {item['success_rate']:.0%} 低過 "
                             f"{PASS_CRITERIA['min_detect_rate']:.0%}")
                ok = False
            if item["false_positive"]:
                notes.append(f"{label}: {item['false_positive']} 次唔應該開火"
                             f"但開咗火（反例手勢必須完全擋住）")
                ok = False
            if item["detected"] and item["mean_latency_s"] > PASS_CRITERIA["max_mean_latency_s"]:
                notes.append(f"{label}: 平均延遲 {item['mean_latency_s']:.2f}s 慢過 "
                             f"{PASS_CRITERIA['max_mean_latency_s']:.2f}s")
                ok = False
            if item["detected"] and item["worst_latency_s"] > PASS_CRITERIA["max_worst_latency_s"]:
                notes.append(f"{label}: 最差 {item['worst_latency_s']:.2f}s 超過 "
                             f"{PASS_CRITERIA['max_worst_latency_s']:.2f}s")
                ok = False

        neutral = self.neutral_elapsed(now)
        if neutral < PASS_CRITERIA["min_neutral_seconds"]:
            notes.append(f"中立測試得 {neutral:.1f}s（要 >= "
                         f"{PASS_CRITERIA['min_neutral_seconds']:.0f}s）")
            ok = False
        elif self.false_per_minute(now) > PASS_CRITERIA["max_false_per_minute"]:
            notes.append(f"中立誤觸 {self.false_per_minute(now):.1f}/分鐘 多過 "
                         f"{PASS_CRITERIA['max_false_per_minute']:.1f}")
            ok = False

        if not tested:
            notes.append("一種手勢都未測")
        return ok, notes


# --------------------------------------------------------------------------
# 合成手勢（離線自檢用；幾何獨立砌，唔靠 hand_control 嘅示範手）
# --------------------------------------------------------------------------
_WY = 0.90          # 標準手腕 y
_MCP = (0.46, 0.60)  # 食指 MCP (5)
_TIP = (0.38, 0.32)  # 食指指尖 (8)


def _std_pose() -> list[tuple[float, float]]:
    """砌一隻「手指槍」預備姿勢嘅右手（21 點）：食指伸直、其餘屈埋、拇指張開。"""
    std = [(0.0, 0.0)] * 21
    std[0] = (0.50, _WY)
    std[5] = _MCP
    for k, t in ((1, 1 / 3), (2, 2 / 3), (3, 1.0)):
        std[5 + k] = (_MCP[0] + (_TIP[0] - _MCP[0]) * t,
                      _MCP[1] + (_TIP[1] - _MCP[1]) * t)
    for base, dx, dy in ((9, 0.05, 0.30), (13, 0.10, 0.28), (17, 0.14, 0.24)):
        root = (_MCP[0] + dx, _WY - dy)
        std[base] = root
        for k in (1, 2, 3):
            std[base + k] = (root[0] + 0.01 * k, root[1] + 0.03 * k)
    cmc = (0.56, _WY - 0.10)
    std[1] = cmc
    tip = (cmc[0] + 0.10, cmc[1] - 0.12)
    std[4] = tip
    std[2] = (cmc[0] + (tip[0] - cmc[0]) / 3, cmc[1] + (tip[1] - cmc[1]) / 3)
    std[3] = (cmc[0] + 2 * (tip[0] - cmc[0]) / 3, cmc[1] + 2 * (tip[1] - cmc[1]) / 3)
    return std


def _apply(pts, scale: float = 1.0) -> list[tuple[float, float]]:
    """以手腕為中心縮放（模擬手前後移動），比例關係保持不變。"""
    s = max(1e-3, float(scale))
    return [(0.50 + (x - 0.50) * s, _WY + (y - _WY) * s) for x, y in pts]


def _palm(pts) -> float:
    """同 hand_control 一樣嘅手掌尺度。"""
    return max(_distance(pts[0], pts[9]), _distance(pts[5], pts[17]),
               float(PALM_MIN))


def _place_thumb(pts, tip_xy, *, cmc=None):
    """把拇指尖放到指定位置，中間關節 (2/3) 沿 CMC→指尖線性插值。"""
    pts = [tuple(p) for p in pts]
    if cmc is None:
        cmc = pts[1]
    pts[4] = (float(tip_xy[0]), float(tip_xy[1]))
    for k, t in ((2, 1 / 3), (3, 2 / 3)):
        pts[k] = (cmc[0] + (pts[4][0] - cmc[0]) * t,
                  cmc[1] + (pts[4][1] - cmc[1]) * t)
    return pts


def pose_aim(scale: float = 1.0):
    """中立／瞄準：食指伸直、其餘屈埋、拇指張開（唔應該開火）。"""
    return _apply(_std_pose(), scale)


def pose_trigger(press: float = 1.0, scale: float = 1.0):
    """開火路徑 A：食指伸直、其餘屈埋，拇指**橫向壓向**食指近節側邊。

    press = 0.0 拇指剛貼近、1.0 壓到底；用「相對手掌尺度嘅垂直距離」砌，
    所以縮放（手遠近）之後比例完全一樣。
    """
    pts = _std_pose()
    palm = _palm(pts)
    a, b = pts[5], pts[6]                      # 食指近節 5→6
    vx, vy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(vx, vy) or 1e-6
    # 垂直方向，揀指向手背外側（x 較大）嗰邊，即拇指真實按落嘅方向
    nx, ny = vy / length, -vx / length
    if nx < 0:
        nx, ny = -nx, -ny
    t = 0.5                                    # 壓喺近節中段
    gap = (1.0 - max(0.0, min(1.0, float(press)))) * palm
    tip = (a[0] + (b[0] - a[0]) * t + nx * gap,
           a[1] + (b[1] - a[1]) * t + ny * gap)
    pts = _place_thumb(pts, tip)
    return _apply(pts, scale)


def pose_trigger_open(scale: float = 1.0):
    """反例：拇指照樣壓落，但中指/無名指/尾指伸直（姿勢門控應該擋住）。"""
    pts = [tuple(p) for p in pose_trigger(1.0)]
    for base, dx, dy in ((9, 0.05, 0.30), (13, 0.10, 0.28), (17, 0.14, 0.24)):
        root = (_MCP[0] + dx, _WY - dy)
        for k in (1, 2, 3):
            pts[base + k] = (root[0] + 0.006 * k, root[1] - 0.07 * k)
    return _apply(pts, scale)


def pose_pip(scale: float = 1.0):
    """反例：拇指肚正正壓落食指 PIP 關節（捏合類，唔應該開火）。"""
    pts = _std_pose()
    pip = pts[6]
    pts = _place_thumb(pts, (pip[0] + 0.010, pip[1] + 0.008))
    return _apply(pts, scale)


def pose_pinch(scale: float = 1.0):
    """反例：拇指尖幾乎貼住食指指尖（捏合，唔應該開火）。"""
    pts = _std_pose()
    tip = pts[8]
    pts = _place_thumb(pts, (tip[0] + 0.006, tip[1] + 0.004))
    return _apply(pts, scale)


def pose_fist(scale: float = 1.0):
    """反例：握拳（食指屈埋 + 拇指收入掌心，唔應該開火）。"""
    pts = [tuple(p) for p in _std_pose()]
    mcp = pts[5]
    for k, (dx, dy) in zip((6, 7, 8), ((0.012, 0.035), (0.004, 0.062), (-0.008, 0.050))):
        pts[k] = (mcp[0] + dx, mcp[1] + dy)
    pts[2] = (0.575, 0.775)
    pts[3] = (0.565, 0.760)
    pts[4] = (0.552, 0.742)
    return _apply(pts, scale)


class _PoseFeeder:
    """餵給 stub landmarker 嘅「逐格手勢序列」（None = 呢格見唔到手）。"""

    def __init__(self, poses):
        self.poses = list(poses)
        self.index = 0

    def __call__(self):
        if not self.poses:
            return None
        pose = self.poses[min(self.index, len(self.poses) - 1)]
        self.index += 1
        return pose


def _offline_controller(factory):
    """唔載模型，砌一個接咗假 landmarker 嘅 HandController。"""
    helper = getattr(hand_mod, "_offline_controller", None)
    if helper is not None:
        return helper(factory)
    raise RuntimeError(
        "hand_control._offline_controller() 唔存在，無法離線建 controller"
    )


_BLANK = np.full((480, 640, 3), 96, dtype=np.uint8)


def _frame():
    return _BLANK


def _run_poses(poses, fps: float = 30.0, start: float = 0.0):
    """餵一串手勢跑真 process()，回傳 (states, controller)。"""
    controller = _offline_controller(_PoseFeeder(poses))
    states = []
    step = 1.0 / float(fps)
    for i in range(len(poses)):
        t = start + i * step
        state = controller.process(_frame(), t_now=t)
        state = dict(state)
        state["reasons"] = _trigger_reasons(state)
        state["ratios"] = _progress_values(state)
        states.append(state)
    controller.close()
    return states, controller


def _settle_state(pose, frames: int = 30):
    """用同一手勢先跑幾格令 EMA 穩定，再取最後一格。"""
    states, _ = _run_poses([pose] * frames)
    return states[-1]


# --------------------------------------------------------------------------
# 離線自動檢查
# --------------------------------------------------------------------------
class _Checker:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.notes = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        if ok:
            self.passed += 1
            print(f"[PASS] {name}" + (f"   {detail}" if detail else ""))
        else:
            self.failed += 1
            print(f"[FAIL] {name}" + (f"   {detail}" if detail else ""))
        return ok

    def summary(self) -> int:
        total = self.passed + self.failed
        print()
        print(f"離線檢查：{self.passed}/{total} PASS，{self.failed} FAIL")
        print(f"門檻（由 hand_control 讀）：拇指壓向食指近節 press <= "
              f"{PRESS_ON:.2f}（放開 >= {PRESS_OFF:.2f}）| 投影 t "
              f"{ZONE_LO:.2f}..{ZONE_HI:.2f} | 離關節 >= {JOINT_MIN:.2f} | "
              f"離指尖 >= {TIP_GAP_MIN:.2f} | 其餘屈曲 >= {CURL_MIN} 隻 | "
              f"debounce {COOLDOWN_S:.2f}s | grace {GRACE_S:.2f}s")
        if self.failed:
            print("有 FAIL —— 唔好當測試器合格。")
        return 0 if self.failed == 0 else 1


def _check_sources(c: _Checker) -> None:
    """觸發來源標示要同實際手勢對得上（畫面顯示咗就要準）。"""
    print("\n-- 觸發來源 --")
    cases = (
        ("中立", pose_aim(), ()),
        ("開火動作", pose_trigger(1.0), ("TRIGGER",)),
        ("捏合（指尖）", pose_pinch(), ("PINCH",)),
        ("拇指壓落但三指伸直", pose_trigger_open(), ()),
        ("拇指貼 PIP", pose_pip(), ()),
        ("握拳", pose_fist(), ()),
    )
    for name, pose, expect in cases:
        state = _settle_state(pose)
        got = _trigger_reasons(state)
        if expect:
            ok = all(want in got for want in expect)
        else:
            ok = ("TRIGGER" not in got and "PINCH" not in got
                  and not state["fire"])
        c.check(f"來源：{name}", ok, f"reasons={' / '.join(got)} fire={state['fire']}")


def _check_trigger(c: _Checker) -> None:
    """真 process() 對每種手勢到底有冇 fire（以 hand_control 實際條件為準）。"""
    print("\n-- 觸發結果 --")
    cases = (
        ("開火動作要開火", pose_trigger(1.0), True),
        ("捏合（指尖）要開火", pose_pinch(), True),
        ("中立唔應該開火", pose_aim(), False),
        ("拇指貼 PIP 唔應該開火", pose_pip(), False),
        ("握拳唔應該開火", pose_fist(), False),
        ("拇指壓落但三指伸直唔應該開火", pose_trigger_open(), False),
    )
    for name, pose, should_fire in cases:
        states, _ = _run_poses([pose] * 12)
        fires = sum(1 for s in states if s["fire"])
        held = bool(states[-1]["trigger"])
        ok = (fires >= 1) == should_fire
        if should_fire:
            ok = ok and held
        c.check(name, ok, f"fire_pulses={fires} held={held} "
                          f"progress={states[-1]['trigger_progress']:.2f}")


def _check_release(c: _Checker) -> None:
    """放開要真係停火（遲滯），唔可以長按住都一直開火。"""
    print("\n-- 放開 / 遲滯 --")
    states, _ = _run_poses([pose_trigger(1.0)] * 6 + [pose_aim()] * 10)
    fires = [i for i, s in enumerate(states) if s["fire"]]
    released = not states[-1]["trigger"]
    c.check("按住只出一次（唔會連發）", len(fires) == 1, f"pulses={fires}")
    c.check("放開後停止按住", released,
            f"progress={states[-1]['trigger_progress']:.2f}")


def _check_latency(c: _Checker) -> None:
    """刻意開火時嘅反應延遲（用注入時間量，唔受電腦速度影響）。"""
    print("\n-- 反應延遲 --")
    for name, pose in (("開火動作", pose_trigger(1.0)),
                       ("開火動作（手細）", pose_trigger(1.0, scale=0.55))):
        lead = 6
        states, _ = _run_poses([pose_aim()] * lead + [pose] * 10, fps=30.0)
        first = next((i for i, s in enumerate(states) if s["fire"]), None)
        latency = (first - lead) / 30.0 if first is not None else None
        ok = latency is not None and latency <= PASS_CRITERIA["max_mean_latency_s"]
        c.check(f"{name} 延遲 <= {PASS_CRITERIA['max_mean_latency_s']:.2f}s", ok,
                f"{('%.3f s' % latency) if latency is not None else '冇觸發'}")


def _check_debounce(c: _Checker) -> None:
    """0.2s debounce：抖動唔可以連發，過咗冷卻要再開得。"""
    print("\n-- debounce --")
    held = pose_trigger(1.0)
    # 抖動：放開一格（0.033s）即刻再按 = 距上一槍 0.13s < 冷卻 0.2s → 唔應該出第二槍
    jitter = [held] * 3 + [pose_aim()] * 1 + [held] * 4
    states, _ = _run_poses(jitter, fps=30.0)
    fast_fires = [i for i, s in enumerate(states) if s["fire"]]
    c.check("冷卻期內抖動唔連發", len(fast_fires) == 1, f"pulses={fast_fires}")

    # 放開足 0.2s（6 格 @30fps）之後再按：冷卻已過，應該出第二槍
    slow = [held] * 3 + [pose_aim()] * 6 + [held] * 4
    states, _ = _run_poses(slow, fps=30.0)
    slow_fires = [i for i, s in enumerate(states) if s["fire"]]
    c.check("超過冷卻可以再開", len(slow_fires) == 2,
            f"pulses={[round(i / 30.0, 3) for i in slow_fires]}s")


def _check_distance(c: _Checker) -> None:
    """手掌比例歸一化：手遠 / 手近都一樣開得，反例亦一樣擋住。"""
    print("\n-- 遠近比例不變 --")
    for scale in (0.55, 1.0, 1.6):
        state = _settle_state(pose_trigger(1.0, scale=scale))
        c.check(f"scale={scale:.2f} 仍然開火", state["trigger"],
                f"palm={state['palm']:.3f} progress={state['trigger_progress']:.2f}")
    for scale in (0.55, 1.6):
        state = _settle_state(pose_pinch(scale))
        c.check(f"scale={scale:.2f} 捏合仍然開火", state["trigger"],
                f"gap={state['pinch_gap']:.3f}")
    for scale in (0.55, 1.6):
        neutral = _settle_state(pose_aim(scale))
        fist = _settle_state(pose_fist(scale))
        pip = _settle_state(pose_pip(scale))
        c.check(f"scale={scale:.2f} 反例仍然擋住",
                not neutral["trigger"] and not fist["trigger"] and not pip["trigger"],
                f"aim={neutral['trigger']} fist={fist['trigger']} "
                f"pip={pip['trigger']}")


def _check_neutral(c: _Checker) -> None:
    """中立 10 秒（含偶爾換手距、甩手）：唔應該有誤觸。"""
    print("\n-- 中立誤觸 --")
    poses = [pose_aim()] * 90 + [pose_aim(0.8)] * 90 + \
            [pose_aim()] * 60 + [None] * 6 + [pose_aim()] * 54
    states, _ = _run_poses(poses, fps=30.0)
    session = FireSession(("TRIGGER",), attempt_seconds=6.0, neutral_seconds=10.0)
    session.start_neutral(0.0)
    for i, state in enumerate(states):
        session.tick(i / 30.0, state)
    session.stop_neutral(len(poses) / 30.0)
    c.check("中立零誤觸", session.false_positives == 0,
            f"{session.false_positives} 次 / {session.neutral_elapsed(10**9):.1f}s")

    # 反例手勢（貼 PIP / 握拳）各自跑一段，都唔可以誤觸。
    # 捏合由「反例」變成正式開火動作，所以佢唔再喺呢個清單（另外有專測）。
    for name, pose in (("貼PIP", pose_pip()), ("握拳", pose_fist())):
        states, _ = _run_poses([pose] * 60, fps=30.0)
        fires = sum(1 for s in states if s["fire"])
        c.check(f"{name} 連續 2 秒零誤觸", fires == 0, f"fire_pulses={fires}")

    # 捏合：連續按住要出 1 槍（同手指槍一樣係「按下沿」語意）
    states, _ = _run_poses([pose_pinch()] * 60, fps=30.0)
    fires = [round(i / 30.0, 3) for i, s in enumerate(states) if s["fire"]]
    c.check("捏合按住 2 秒只出 1 槍", len(fires) == 1, f"at {fires}s")


def _check_grace(c: _Checker) -> None:
    """甩手 0.05s（< grace 0.12s）唔可以斷扳機 / 出假槍。"""
    print("\n-- 短暫甩手寬限 --")
    held = pose_trigger(1.0)
    poses = [held] * 8 + [None] * 2 + [held] * 4
    states, _ = _run_poses(poses, fps=30.0)
    grace_frames = sum(1 for s in states if s["grace"])
    fires = [i for i, s in enumerate(states) if s["fire"]]
    c.check("寬限期內仍然見到手", grace_frames == 2, f"grace_frames={grace_frames}")
    c.check("寬限期內唔會重複開火", len(fires) == 1, f"pulses={fires}")
    c.check("寬限期內瞄準保留", states[9]["aim_x"] is not None and
            abs(states[9]["aim_x"] - states[7]["aim_x"]) < 1e-6,
            f"aim_x={states[9]['aim_x']:.3f}")


def _check_session(c: _Checker) -> None:
    """記帳器本身：偵測 / 漏判 / 反例擋住 / 起手已按住 / 誤觸率 計得對唔對。"""
    print("\n-- 測試記帳邏輯 --")
    session = FireSession(("TRIGGER", "PINCH", "PIP"), attempt_seconds=1.0,
                          neutral_seconds=30.0)

    fired = {"fire": True, "trigger": True, "trigger_progress": 1.0,
             "reasons": ("TRIGGER",)}
    quiet = {"fire": False, "trigger": False, "trigger_progress": 0.0, "reasons": ()}

    # 1) 起手已按住 -> 拒絕
    ok_arm, msg = session.arm(0.0, pressed=True)
    c.check("起手已按住會拒絕", (not ok_arm) and session.refused_pressed == 1, msg)

    # 2) 正常一次：1.0s 內觸發 -> detected，延遲 0.2s
    session.arm(10.0, pressed=False)
    session.tick(10.1, quiet)
    events = session.tick(10.2, fired)
    detected = [e for e in events if e["kind"] == "detected"]
    c.check("偵測 + 延遲記錄", len(detected) == 1 and
            abs(detected[0]["latency"] - 0.2) < 1e-6 and
            session.stats["TRIGGER"]["detected"] == 1,
            f"latency={detected[0]['latency'] if detected else None}")

    # 3) 反例手勢：整段冇 fire，窗口走完 = blocked（正確擋住）
    #    用 PIP（拇指貼食指第二關節）做反例 —— PINCH 已經係正式開火動作。
    session.select("PIP")
    session.arm(20.0, pressed=False)
    for i in range(40):
        session.tick(20.0 + i * 0.05, quiet)
    c.check("反例手勢擋住會計入 blocked",
            session.stats["PIP"]["blocked"] == 1 and
            session.stats["PIP"]["false_positive"] == 0,
            f"blocked={session.stats['PIP']['blocked']} "
            f"fp={session.stats['PIP']['false_positive']}")

    # 4) 反例手勢竟然開火 = false_positive（唔可以當成功）
    session.select("PIP")
    session.arm(25.0, pressed=False)
    events = session.tick(25.2, {"fire": True, "trigger": True,
                                 "trigger_progress": 1.0, "reasons": ("TRIGGER",)})
    wrong = [e for e in events if e["kind"] == "wrong_source"]
    c.check("反例手勢開火 = false positive", len(wrong) == 1 and
            session.stats["PIP"]["false_positive"] == 1 and
            session.stats["PIP"]["blocked"] == 1,
            f"fp={session.stats['PIP']['false_positive']}")

    # 5) 中立窗口誤觸 -> false positive + 速率（30s 窗口戳 1 次 = 2.0/min）
    session.start_neutral(30.0)
    session.tick(30.5, fired)
    session.stop_neutral(60.0)
    rate = session.false_per_minute(60.0)
    c.check("中立誤觸會計入 false positive", session.false_positives == 1 and
            abs(rate - 2.0) < 0.11, f"rate={rate:.2f}/min")

    # 6) 未 Label 嘅 fire 唔會污染 statistics
    before = sum(s["detected"] for s in session.stats.values())
    session.tick(70.0, fired)
    after = sum(s["detected"] for s in session.stats.values())
    c.check("無嘗試時嘅 fire 只計 unlabelled",
            before == after and session.unlabelled == 1,
            f"unlabelled={session.unlabelled}")


def _check_csv(c: _Checker) -> None:
    """CSV 匯出：欄位齊、summary 數目對、可以再讀返。"""
    print("\n-- CSV 匯出 --")
    session = FireSession(("TRIGGER", "PINCH"), attempt_seconds=1.0,
                          neutral_seconds=2.0)
    session.arm(1.0, pressed=False)
    session.tick(1.4, {"fire": True, "trigger": True, "trigger_progress": 0.92,
                       "reasons": ("TRIGGER",),
                       "ratios": {"press_ratio": 0.08, "press_t": 0.5}})
    session.start_neutral(5.0)
    session.tick(5.5, {"fire": True, "trigger": True, "trigger_progress": 0.95,
                       "reasons": ("TRIGGER",)})
    session.stop_neutral(6.0)

    handle = tempfile.NamedTemporaryFile(prefix="fire_test_", suffix=".csv",
                                         delete=False)
    path = Path(handle.name)
    handle.close()
    try:
        _save_csv(path, session, 6.0)
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        trials = [r for r in rows if r["record_type"] == "trial"]
        summaries = [r for r in rows if r["record_type"] == "summary"]
        c.check("CSV 有 trial 列", len(trials) == 1, f"{len(trials)} 列")
        c.check("CSV 有 2 列 summary", len(summaries) == 2, f"{len(summaries)} 列")
        c.check("CSV 有成功率 / 誤觸率",
                "success_rate" in summaries[0] and
                "false_triggers_per_minute" in summaries[0],
                ",".join(sorted(summaries[0].keys()))[:70])
        c.check("CSV trial 有延遲", trials and trials[0]["latency_s"] == "0.4",
                trials[0]["latency_s"] if trials else "無")
        c.check("CSV 有 false_positive 欄",
                "false_positive" in summaries[0],
                str(summaries[0].get("false_positive")))
    finally:
        try:
            path.unlink()
        except OSError:
            pass


def _check_overlay(c: _Checker) -> None:
    """畫面疊層（手骨架 / HAND 狀態 / 觸發來源）唔開視窗都畫到、唔會 crash。"""
    print("\n-- 畫面疊層 --")
    try:
        state = _settle_state(pose_trigger(1.0))
        frame = np.full((480, 640, 3), 70, dtype=np.uint8)
        _draw_hand(frame, state)
        pressed = int((frame[:, :, 1] > 150).sum())     # 綠骨架像素
        lines = [
            (f"HAND: {'FOUND' if state['visible'] else 'NOT FOUND'}", (230, 235, 240)),
            (f"TRIGGER PROGRESS: {state['trigger_progress']:.2f}", (80, 235, 130)),
            (f"TRIGGER SOURCE: {' / '.join(_trigger_reasons(state))}", (210, 220, 230)),
        ]
        _put_lines(frame, lines)
        c.check("手骨架畫到", pressed > 500, f"green_px={pressed}")
        c.check("疊層文字畫到", int((frame.sum(axis=2) > 600).sum()) > 0)
        c.check("來源字串可用", "TRIGGER" in _trigger_reasons(state),
                str(_trigger_reasons(state)))
    except Exception as exc:                            # noqa: BLE001
        c.check("疊層唔 crash", False, f"{type(exc).__name__}: {exc}")

    # 冇手（landmarks 空）都要畫得安全
    try:
        empty = {"visible": False, "landmarks": [], "aim_x": 0.5, "aim_y": 0.5}
        frame = np.full((480, 640, 3), 70, dtype=np.uint8)
        _draw_hand(frame, empty)
        c.check("冇手時疊層安全", True)
    except Exception as exc:                            # noqa: BLE001
        c.check("冇手時疊層安全", False, f"{type(exc).__name__}: {exc}")


def _check_gesture_source(c: _Checker) -> None:
    """真 process() + FireSession：兩條開火路徑要成槍、反例要 blocked。"""
    print("\n-- 手勢 vs 記帳 --")
    for label, pose, want in (("TRIGGER", pose_trigger(1.0), "detected"),
                              ("PINCH", pose_pinch(), "detected"),
                              ("PIP", pose_pip(), "blocked"),
                              ("FIST", pose_fist(), "blocked")):
        session = FireSession((label,), attempt_seconds=0.8, neutral_seconds=30.0)
        session.arm(0.0, pressed=False)
        states, _ = _run_poses([pose] * 30, fps=30.0)
        events = []
        for i, state in enumerate(states):
            events.extend(session.tick(i / 30.0, state))
        kinds = [e["kind"] for e in events]
        c.check(f"{label} -> {want}", want in kinds and "wrong_source" not in kinds,
                f"events={kinds} reasons={' / '.join(states[-1]['reasons'])}")


def _check_press_sweep(c: _Checker) -> None:
    """按壓深度掃描：淺按唔開火、按深先開、放開重設（按下沿語意）。"""
    print("\n-- 按壓深度 / 邊緣觸發 --")
    for press in (0.0, 0.30, 0.55):
        state = _settle_state(pose_trigger(press))
        c.check(f"press={press:.2f} 唔應該開火", not state["trigger"],
                f"ratio={state.get('press', -1):.2f} "
                f"progress={state['trigger_progress']:.2f}")

    # 同一段按住：只可以出 1 槍；放開後再按可以再出
    held = pose_trigger(1.0)
    states, _ = _run_poses([held] * 20, fps=30.0)
    c.check("長按只出一槍", sum(1 for s in states if s["fire"]) == 1,
            f"pulses={sum(1 for s in states if s['fire'])}")

    states, _ = _run_poses([held] * 4 + [pose_aim()] * 8 + [held] * 4, fps=30.0)
    fires = [round(i / 30.0, 3) for i, s in enumerate(states) if s["fire"]]
    c.check("放開再按 = 第二槍", len(fires) == 2, f"at {fires}s")


def _check_camera(c: _Checker) -> None:
    """鏡頭解析度 / FPS 邏輯（用假鏡頭，唔會開真鏡頭）。"""
    print("\n-- 鏡頭解析度 / FPS --")

    class _FakeCap:
        """假鏡頭：max_wh 係佢真正支援嘅上限，超額請求會靜靜回較細畫面。"""
        max_wh = (1280, 720)

        def __init__(self, index, backend=cv2.CAP_ANY):
            self.index = index
            self.backend = backend
            self.w = 0
            self.h = 0

        def isOpened(self):
            return True

        def release(self):
            pass

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                self.w = int(value)
            elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
                self.h = int(value)
            return True

        def get(self, prop):
            return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

        def _size(self):
            limit_w, limit_h = type(self).max_wh
            want_w = self.w or limit_w
            want_h = self.h or limit_h
            return min(want_w, limit_w), min(want_h, limit_h)

        def read(self):
            w, h = self._size()
            return True, np.zeros((h, w, 3), dtype=np.uint8)

        def grab(self):
            return True

    real_capture = cv2.VideoCapture
    try:
        cv2.VideoCapture = _FakeCap

        # A. 鏡頭真支援 1280x720 而且夠快 -> 唔應該回退
        _FakeCap.max_wh = (1280, 720)
        cap, info = _open_camera(0, CAMERA_WIDTH, CAMERA_HEIGHT)
        info, log = _pick_camera_resolution(
            cap, info, CAMERA_WIDTH, CAMERA_HEIGHT,
            measure=lambda c, seconds=1.0: 28.0)
        c.check("支援 1280x720 時用真 1280x720",
                info["resolution"] == "1280x720" and not info["fallback"],
                f"resolution={info['resolution']} fallback={info['fallback']}")
        c.check("足夠 FPS 唔會回退", "fell back" not in " ".join(log),
                f"fps={info.get('fps_measured')}")

        # B. 鏡頭唔支援 1280x720 -> 報真實解析度，唔假性放大
        _FakeCap.max_wh = (640, 480)
        cap, info = _open_camera(0, CAMERA_WIDTH, CAMERA_HEIGHT)
        info, log = _pick_camera_resolution(
            cap, info, CAMERA_WIDTH, CAMERA_HEIGHT,
            measure=lambda c, seconds=1.0: 30.0)
        c.check("鏡頭唔支援就報真實 640x480",
                info["resolution"] == "640x480" and info["actual_w"] == 640,
                f"resolution={info['resolution']}")
        c.check("拒絕時有記錄原因", any("refused" in line for line in log),
                f"log={log[1] if len(log) > 1 else ''}")

        # C. 1280x720 但實測 FPS 唔夠 -> 自動降到 640x480 並記錄
        _FakeCap.max_wh = (1280, 720)
        fps_queue = [12.0, 30.0]

        def _queued(c, seconds=1.0):
            return fps_queue.pop(0) if fps_queue else 30.0

        cap, info = _open_camera(0, CAMERA_WIDTH, CAMERA_HEIGHT)
        info, log = _pick_camera_resolution(
            cap, info, CAMERA_WIDTH, CAMERA_HEIGHT, measure=_queued)
        c.check("FPS 唔夠會回退去 640x480",
                info["resolution"] == "640x480" and info["fallback"],
                f"resolution={info['resolution']} fps={info.get('fps_measured')}")
        c.check("回退原因寫入日誌", any("fell back" in line for line in log),
                f"log={log[-1] if log else ''}")

        # D. 真係冇更低模式 -> 老實報告，唔假裝合格
        _FakeCap.max_wh = (640, 480)
        cap, info = _open_camera(0, 640, 480)
        info, log = _pick_camera_resolution(
            cap, info, 640, 480, measure=lambda c, seconds=1.0: 9.0)
        c.check("最低解析度都唔夠 FPS 要老實報告",
                any("still" in line for line in log),
                f"fps={info.get('fps_measured')}")
    finally:
        cv2.VideoCapture = real_capture

    args = parse_args([])
    c.check("預設請求 1280x720",
            (args.width, args.height) == (CAMERA_WIDTH, CAMERA_HEIGHT),
            f"default={args.width}x{args.height}")
    c.check("FPS 下限係 20",
            abs(MIN_FPS - 20.0) < 1e-9, f"MIN_FPS={MIN_FPS}")


def run_offline(args=None) -> int:
    """跑全部離線檢查（唔開鏡頭、唔開視窗）。"""
    _utf8_console()
    print("開火手勢準確度 —— 離線自動檢查（唔會開鏡頭）")
    print(f"hand_control: {Path(hand_mod.__file__).name} | "
          f"cv2 {cv2.__version__}")
    c = _Checker()
    _check_sources(c)
    _check_trigger(c)
    _check_press_sweep(c)
    _check_release(c)
    _check_latency(c)
    _check_debounce(c)
    _check_distance(c)
    _check_neutral(c)
    _check_grace(c)
    _check_session(c)
    _check_gesture_source(c)
    _check_csv(c)
    _check_overlay(c)
    _check_camera(c)
    return c.summary()


def _utf8_console() -> None:
    try:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)   # type: ignore[attr-defined]
    except Exception:
        pass


# --------------------------------------------------------------------------
# 繪圖 / 鏡頭
# --------------------------------------------------------------------------
def _open_camera(index: int, width: int, height: int):
    """開鏡頭並要求真解析度；回傳 (cap, info)。

    info 有 requested / resolution / actual_w / actual_h / fps_prop /
    fps_measured / fallback / note。**唔會用 resize 假裝高清** —— 讀到幾多就
    顯示幾多，鏡頭唔支援就照報出實際值。
    """
    attempts = [(width, height), (640, 480)]
    last_error = None
    for req_w, req_h in attempts:
        backends = []
        if sys.platform == "win32":
            backends.append(cv2.CAP_DSHOW)
        backends.append(cv2.CAP_ANY)
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 30)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                last_error = "camera opened but returned no frame"
                continue
            actual_h, actual_w = frame.shape[:2]
            fps_prop = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            info = {
                "requested": f"{req_w}x{req_h}",
                "resolution": f"{actual_w}x{actual_h}",
                "actual_w": actual_w,
                "actual_h": actual_h,
                "fps_prop": round(fps_prop, 1),
                "backend": "DSHOW" if backend == cv2.CAP_DSHOW else "ANY",
                "fallback": (req_w != width or req_h != height),
                "note": "",
            }
            if (actual_w, actual_h) != (req_w, req_h):
                info["note"] = (f"camera does not support {req_w}x{req_h}; "
                                f"using native {actual_w}x{actual_h}")
            return cap, info
        if last_error is None:
            last_error = f"cannot open camera {index}"
    raise RuntimeError(
        f"Cannot open camera {index}; check camera permissions or close apps "
        f"using it. ({last_error})"
    )


def _stage_resolution(cap, info, target_w, target_h):
    """試切換到指定解析度，回傳新的 info（讀返實際值，唔當設定成功就一定成功）。"""
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_h)
    ok, frame = cap.read()
    if not ok or frame is None:
        return info
    actual_h, actual_w = frame.shape[:2]
    new_info = dict(info)
    new_info["resolution"] = f"{actual_w}x{actual_h}"
    new_info["actual_w"] = actual_w
    new_info["actual_h"] = actual_h
    return new_info


def _measure_fps(cap, seconds: float = 1.0) -> float:
    """真係讀 frame 量 FPS（唔靠 CAP_PROP_FPS 嘅宣稱值）。

    用第一格到最後一格之間嘅實際時間計，避免開頭 buffered frames 拉高數字。
    如果量到嘅數字大到唔合理（假鏡頭、暴衝），改用驅動宣稱值，唔會假裝好快。
    """
    start = time.perf_counter()
    frames = 0
    first = None
    last = None
    while time.perf_counter() - start < seconds:
        if not cap.grab():
            break
        stamp = time.perf_counter()
        if first is None:
            first = stamp
        last = stamp
        frames += 1
    if frames < 2 or first is None or last is None or last <= first:
        return 0.0
    fps = (frames - 1) / (last - first)
    if fps > 500.0:   # 一係假鏡頭、一係無真實時序；唔可以當成真 FPS
        claimed = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return claimed if claimed > 0 else 0.0
    return fps


def _pick_camera_resolution(cap, info, want_w, want_h, min_fps=MIN_FPS, measure=None):
    """請求目標解析度，量到 FPS 唔夠就退回上一級，並回報實際結果。

    回傳 (info, log)；log 係要印出嚟嘅人話（包括回退原因）。
    `measure` 可以注入假嘅 FPS 量度器做離線測試。
    """
    measure = measure or _measure_fps
    log = [f"camera: requested {want_w}x{want_h}, opened "
           f"{info['resolution']} via {info['backend']}"
           + (f" ({info['note']})" if info["note"] else "")]
    if info["actual_w"] != want_w or info["actual_h"] != want_h:
        log.append(f"camera: driver refused {want_w}x{want_h} -> "
                   f"actual {info['resolution']} (no fake upscale)")
    fps = measure(cap, 0.6)
    log.append(f"camera: measured {fps:.1f} FPS at {info['resolution']}")
    if fps < min_fps and (info["actual_w"] > 640 or info["actual_h"] > 480):
        fallback = _stage_resolution(cap, info, 640, 480)
        fps2 = measure(cap, 0.6)
        log.append(f"camera: {fps:.1f} FPS < {min_fps:.0f}, fell back to "
                   f"{fallback['resolution']} -> {fps2:.1f} FPS")
        fallback["fallback"] = True
        fallback["fps_measured"] = round(fps2, 1)
        fallback["log"] = log
        return fallback, log
    if fps < min_fps:
        log.append(f"camera: still {fps:.1f} FPS < {min_fps:.0f} at the lowest "
                   f"tried resolution (reporting honestly)")
    info = dict(info)
    info["fps_measured"] = round(fps, 1)
    info["log"] = log
    return info, log


def _put_lines(frame, lines, x=12, y=28, line_height=24):
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [cv2.getTextSize(text, font, 0.55, 1)[0] for text, _ in lines]
    width = max((size[0] for size in sizes), default=0) + 22
    height = line_height * len(lines) + 12
    cv2.rectangle(frame, (x, y - 22), (x + width, y - 22 + height), (12, 18, 25), -1)
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (x + 10, y + i * line_height),
                    font, 0.55, color, 1, cv2.LINE_AA)


def _draw_hand(frame, state, label=None):
    lm = state.get("landmarks") or []
    if not state.get("visible") or len(lm) < 21:
        return
    height, width = frame.shape[:2]
    points = [(int(x * width), int(y * height)) for x, y in lm]
    color = (150, 210, 190) if state.get("grace") else (70, 220, 130)
    for a, b in HAND_EDGES:
        cv2.line(frame, points[a], points[b], color, 2, cv2.LINE_AA)
    for i, point in enumerate(points):
        hot = i in (4, 6, 8)
        cv2.circle(frame, point, 5 if hot else 2,
                   (40, 100, 255) if hot else (225, 240, 230), -1, cv2.LINE_AA)
    # 扳機量度用嘅兩個關鍵點：食指近節 5→6 同拇指尖 4
    if label == "TRIGGER":
        cv2.line(frame, points[5], points[6], (60, 220, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, points[5], 8, (60, 220, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, points[6], 8, (60, 220, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, points[4], 10, (40, 100, 255), 1, cv2.LINE_AA)
    # 瞄準點（只做參考，唔影響開火判斷）
    aimed = (int(float(state["aim_x"]) * width), int(float(state["aim_y"]) * height))
    cv2.circle(frame, aimed, 9, (255, 210, 120), 1, cv2.LINE_AA)


def _save_csv(path: Path, session: FireSession, elapsed: float) -> None:
    """寫出逐次記錄 + 每種手勢摘要（只喺按 S 或離線檢查時才寫）。"""
    fields = (
        "record_type", "time", "label", "result", "latency_s", "reasons",
        "trigger_progress", "press_ratio", "press_t", "joint_ratio", "tip_gap",
        "curled", "index_ext", "armed",
        "attempts", "expect_fire", "detected", "missed", "blocked",
        "false_positive", "success_rate",
        "mean_latency_s", "worst_latency_s", "false_positives", "neutral_seconds",
        "false_triggers_per_minute", "refused_pressed", "unlabelled",
        "camera_resolution", "camera_fps", "verdict",
    )
    summ = session.summary()
    ok, notes = session.verdict(elapsed)
    neutral = session.neutral_elapsed(elapsed)
    rate = session.false_per_minute(elapsed)
    cam = getattr(session, "camera_info", {}) or {}
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(session.records)
        for label, item in summ.items():
            writer.writerow({
                "record_type": "summary",
                "label": label,
                "attempts": item["attempts"],
                "expect_fire": int(item["expect_fire"]),
                "detected": item["detected"],
                "missed": item["missed"],
                "blocked": item["blocked"],
                "false_positive": item["false_positive"],
                "success_rate": item["success_rate"],
                "mean_latency_s": item["mean_latency_s"] or "",
                "worst_latency_s": item["worst_latency_s"] or "",
                "false_positives": session.false_positives,
                "neutral_seconds": round(neutral, 2),
                "false_triggers_per_minute": round(rate, 2),
                "refused_pressed": session.refused_pressed,
                "unlabelled": session.unlabelled,
                "camera_resolution": cam.get("resolution", ""),
                "camera_fps": cam.get("fps", ""),
                "verdict": "PASS" if ok else "FAIL: " + "; ".join(notes),
            })


def _guide_lines() -> list[str]:
    return [
        "=== 真人測試步驟（fire_test.py）===",
        "1. 坐喺鏡頭前 0.8~1.5 米，光線平均，一次只伸一隻手，手要喺畫面入面。",
        "2. 按 N 開始中立測試，雙手放鬆（唔好做任何開火手勢），維持 60 秒以上。",
        "3. 揀 1（開火動作）/ 2（捏合）/ 3（貼 PIP）/ 4（握拳），按 SPACE 開始一次。",
        "4. 見 'ATTEMPT' 倒數就做一次該手勢、停一下、再完全放開；每次只做一下。",
        "5. 1 做 20 次、2 做 10 次（兩者都應該開火）；3/4 各做 10 次（應該一次都唔開火）。",
        "6. 按 S 匯出 CSV（fire_test_results.csv），用嚟對判準。",
        "",
        "開火路徑 A（手指槍）：食指伸直向前 + 中指/無名指/尾指屈曲，拇指側面橫向壓落食指近節。",
        "開火路徑 B（捏合）：食指伸直向前，拇指尖同食指指尖貼埋。",
        "反例（唔應該開火）：拇指貼 PIP、握拳、張開手掌、只瞄準。",
        "判準：開火動作偵測率 >= 90%；平均延遲 <= 0.70s；最差 <= 1.50s；",
        "      中立誤觸 <= 1.0 次/分鐘；反例手勢一次都唔可以開火；",
        "      起手時扳機已按住嘅嘗試會拒絕、唔計數。",
    ]


def run(args) -> int:
    cap = None
    controller = None
    try:
        cap, cam_info = _open_camera(args.camera, args.width, args.height)
        cam_info, cam_log = _pick_camera_resolution(
            cap, cam_info, args.width, args.height)
        controller = hand_mod.HandController(mirror=False)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, cam_info["actual_w"], cam_info["actual_h"])
        print("Fire-only camera test started. No game, zombies, pose, or face modules are loaded.")
        print("N: neutral test | 1/2/3/4: choose gesture | SPACE: one attempt")
        print("R: reset results | S: save CSV | H: steps | Q/ESC: quit")
        for line in cam_log:
            print(line)
        for line in _guide_lines():
            print(line)

        session = FireSession(LABELS.values(), attempt_seconds=args.attempt_seconds,
                              neutral_seconds=args.neutral_seconds)
        session.camera_info = {
            "resolution": cam_info["resolution"],
            "fps": cam_info.get("fps_measured", 0.0),
            "requested": f"{args.width}x{args.height}",
            "fallback": cam_info.get("fallback", False),
        }
        last_event = "Ready"
        fps_count = 0
        fps_started = time.perf_counter()
        fps = 0.0
        started = time.perf_counter()
        csv_path = Path(args.csv).expanduser().resolve()
        slow_since = None
        downgraded = False

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Camera stopped returning frames.")
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            state = dict(controller.process(frame, t_now=now))
            state["reasons"] = _trigger_reasons(state)
            fps_count += 1
            if now - fps_started >= 1.0:
                measured = fps_count / (now - fps_started)
                # 荒謬數字（假鏡頭 / 時鐘跳）唔可以當真，直接沿用前一秒值
                if 0 < measured <= 500.0:
                    fps = measured
                fps_count = 0
                fps_started = now
                # 真係唔夠 20 FPS 就自動降一級解析度（唔假性放大，只降）
                if (not downgraded) and fps > 0 and fps < MIN_FPS \
                        and cam_info["actual_w"] > 640:
                    new_info = _stage_resolution(cap, cam_info, 640, 480)
                    if new_info["actual_w"] < cam_info["actual_w"]:
                        cam_info = new_info
                        cam_info["fallback"] = True
                        session.camera_info["resolution"] = cam_info["resolution"]
                        cv2.resizeWindow(WINDOW, cam_info["actual_w"], cam_info["actual_h"])
                        downgraded = True
                        last_event = (f"Preview dropped to {cam_info['resolution']} "
                                      f"({fps:.0f} FPS < {MIN_FPS:.0f})")
                        print(f"[fire_test] {last_event}; no fake upscaling applied.")
                    else:
                        downgraded = True
                        last_event = f"Preview {fps:.0f} FPS, no lower mode available"
                        print(f"[fire_test] {last_event}.")

            for event in session.tick(now, state):
                if event["kind"] == "detected":
                    last_event = (f"DETECTED {event['label']} in "
                                  f"{event['latency']:.2f}s")
                elif event["kind"] == "wrong_source":
                    last_event = (f"UNEXPECTED FIRE for {event['label']} "
                                  f"(this gesture must NOT fire; got "
                                  f"{' / '.join(event['reasons']) or 'unknown'})")
                elif event["kind"] == "blocked":
                    last_event = (f"BLOCKED as expected {event['label']} "
                                  f"({event['reasons'] or 'no trigger'})")
                elif event["kind"] == "missed":
                    last_event = f"MISSED {event['label']} (timeout)"
                elif event["kind"] == "false_positive":
                    last_event = (f"FALSE TRIGGER "
                                  f"({event['reasons'] or 'unknown'})")
                elif event["kind"] == "neutral_done":
                    last_event = "Neutral test complete"
                elif event["kind"] == "unlabelled":
                    last_event = f"UNLABELLED FIRE ({event['reasons'] or 'unknown'})"

            _draw_hand(frame, state, session.selected)
            progress = float(state["trigger_progress"])
            trigger_status = "PRESSED" if state["trigger"] else "released"
            color = (60, 80, 255) if state["fire"] else (80, 235, 130)
            measure = _measure(state)
            gate_text = "ARMED" if measure["armed"] else "LOCKED"
            lines = [
                (f"PREVIEW: {cam_info['resolution']} (asked {args.width}x{args.height}) "
                 f"{cam_info.get('fps_measured', 0):.0f}FPS  LIVE {fps:4.1f}FPS",
                 (200, 215, 235)),
                (f"HAND: {'FOUND' if state['visible'] else 'NOT FOUND'}"
                 f"{' (GRACE)' if state['grace'] else ''}   "
                 f"GATE: {gate_text}   KEEP >= {MIN_FPS:.0f} FPS",
                 (230, 235, 240)),
                (f"TRIGGER: {trigger_status}   PROGRESS: {progress:.2f}   "
                 f"FIRE: {'YES' if state['fire'] else 'no'}", color),
                (f"PRESS: {measure['press']:.2f} (need <= {PRESS_ON:.2f})  "
                 f"t: {measure['t']:+.2f}  JOINT: {measure['joint']:.2f}  "
                 f"TIP GAP: {measure['tip_gap']:.2f}", (210, 220, 230)),
                (f"INDEX: {'straight' if measure['index_ext'] else 'curled'}   "
                 f"OTHER CURLED: {measure['curled']}   TRIGGER SOURCE: "
                 f"{' / '.join(state['reasons']) if state['reasons'] else 'none'}",
                 (210, 220, 230)),
                (f"TEST GESTURE: {session.selected}   "
                 f"{GESTURE_HELP[session.selected]}", (210, 220, 230)),
            ]
            if session.trial is not None:
                lines.append((f"ATTEMPT: {max(0.0, session.trial['deadline'] - now):.1f}s "
                              f"left  (release fully before SPACE)", (90, 220, 255)))
            elif session.neutral_until:
                lines.append((f"NEUTRAL: {session.neutral_until - now:.1f}s left  "
                              f"FALSE: {session.false_positives}  "
                              f"RATE: {session.false_per_minute(now):.1f}/min",
                              (100, 220, 255)))
            else:
                lines.append((f"RESULTS: false={session.false_positives}  "
                              f"refused={session.refused_pressed}  "
                              f"elapsed={now - started:.0f}s", (200, 210, 220)))
            lines.extend([
                ("N: stay relaxed test | 1/2/3/4: choose gesture", (190, 200, 210)),
                ("SPACE: perform selected gesture once", (190, 200, 210)),
                ("R reset | S save CSV | H steps | Q quit", (190, 200, 210)),
                (f"LAST: {last_event}", (255, 220, 120)),
            ])
            _put_lines(frame, lines)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("n"):
                last_event = session.start_neutral(time.perf_counter())
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                session.select_key(chr(key))
                last_event = f"Selected {session.selected}"
            elif key == 32:
                armed, msg = session.arm(time.perf_counter(), state["trigger"])
                last_event = msg
            elif key == ord("r"):
                session.reset()
                last_event = "Results reset"
            elif key == ord("h"):
                for line in _guide_lines():
                    print(line)
                last_event = "Steps printed to console"
            elif key == ord("s"):
                _save_csv(csv_path, session, time.perf_counter())
                last_event = f"Saved {csv_path.name}"
                print(f"Results saved: {csv_path}")

        if session.trial is not None:
            session.stats[session.trial["label"]]["attempts"] -= 1
            print(f"Unfinished {session.trial['label']} attempt excluded from totals.")

        elapsed = time.perf_counter()
        print("\nFire gesture test summary")
        if session.neutral_elapsed(elapsed) > 0:
            print(f"Neutral false triggers: {session.false_positives} in "
                  f"{session.neutral_elapsed(elapsed):.1f}s "
                  f"({session.false_per_minute(elapsed):.1f}/min)")
        else:
            print("Neutral false triggers: no neutral test run")
        for label, item in session.summary().items():
            if item["expect_fire"]:
                print(f"{label}: {item['detected']}/{item['attempts']} detected, "
                      f"{item['missed']} missed, mean latency "
                      f"{item['mean_latency_s']:.2f}s, worst "
                      f"{item['worst_latency_s']:.2f}s")
            else:
                print(f"{label} (must NOT fire): {item['attempts']} attempts, "
                      f"{item['blocked']} blocked, "
                      f"{item['false_positive']} false trigger")
        print(f"Preview: {cam_info['resolution']} (asked {args.width}x{args.height}), "
              f"measured {cam_info.get('fps_measured', 0):.1f} FPS, "
              f"fallback={cam_info.get('fallback', False)}")
        ok, notes = session.verdict(elapsed)
        print("VERDICT: " + ("PASS" if ok else "NOT YET"))
        for note in notes:
            print(f"  - {note}")
        print(f"CSV: {csv_path} (press S to write)")
        return 0
    except Exception as exc:
        print(f"[fire_test] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if controller is not None:
            controller.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Fire gesture accuracy test: offline checks, or live camera "
                    "fire-only capture (never starts the game/zombies/pose/face).",
        epilog="Offline:  python fire_test.py --offline\n"
               "Live:     python fire_test.py  (see README for the operator steps)",
    )
    parser.add_argument("--offline", action="store_true",
                        help="Run automated synthetic-hand checks only; no camera, no window")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--width", type=int, default=CAMERA_WIDTH,
                        help=f"Requested preview width (default: {CAMERA_WIDTH})")
    parser.add_argument("--height", type=int, default=CAMERA_HEIGHT,
                        help=f"Requested preview height (default: {CAMERA_HEIGHT})")
    parser.add_argument("--neutral-seconds", type=float, default=15.0,
                        help="Duration of each neutral false-trigger test")
    parser.add_argument("--attempt-seconds", type=float, default=6.0,
                        help="Maximum time allowed for one intentional trigger")
    parser.add_argument("--no-mirror", action="store_true",
                        help="Do not mirror the preview frame")
    parser.add_argument("--csv", default=str(
        Path(__file__).resolve().with_name("fire_test_results.csv")),
        help="CSV output path; written only when S is pressed")
    args = parser.parse_args(argv)
    if args.width < 160 or args.height < 120:
        parser.error("--width and --height must be at least 160x120")
    if args.neutral_seconds <= 0 or args.attempt_seconds <= 0:
        parser.error("test durations must be greater than zero")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.offline:
        raise SystemExit(run_offline(args))
    raise SystemExit(run(args))
