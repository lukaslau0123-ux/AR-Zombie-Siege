# -*- coding: utf-8 -*-
"""hand_control.py —— 手指槍（finger gun）輸入模組

本模組只負責「用一隻手做手指槍 → 瞄準 / 開火 / 換彈」呢一層，
唔會開 webcam、唔會 init pygame.display、亦唔會寫 main loop。
由 main.py 每一幀餵一張 BGR frame 入嚟，換一個 dict 出嚟。

對外 API（同上一版完全相容）
----------------------------
    hc = HandController()                 # 載入 HandLandmarker（VIDEO，num_hands=1）
    state = hc.process(bgr_frame)         # 每幀一次（t_now= 只畀自檢注入時間）
    hc.draw(surface, state, W, H)         # 戰術準星（預設唔畫綠骨架）
    hc.draw(surface, state, W, H, show_skeleton=True)   # 只有 debug 先畫骨架
    px, py = hc.screen_pos(state, W, H)   # 瞄準點換成畫面像素（可傳黑邊 / 顯示區）
    hc.reset()                            # 一局完咗清狀態
    hc.close()                            # 收工（或者用 with HandController() as hc:）

    建構參數（全部關鍵字，預設就係題目要求）：
        num_hands=1      同時追幾隻手（只取第一隻）
        alpha=0.4        中性平滑基準（實際 alpha 會依手速自適應，見下）
        mirror=False     True = 左右鏡像反轉瞄準 x（前鏡頭預覽通常要開）

    state = {
        "aim_x":  0.0..1.0,   準星 x（舒適區映射 + 速度自適應平滑 + clamp）
        "aim_y":  0.0..1.0,   準星 y（同上）
        "fire":   bool,       呢一幀有冇「開火」脈衝（手指槍扣扳機 或 捏合，上升緣，0.2s debounce）
        "reload": bool,       呢一幀有冇換彈脈衝（上揮 或 五指齊伸 0.18s）
        "visible":bool,       呢一幀見唔見到手（0.12s 寬限期內仍然 True）
    }

    另附（方便 debug / HUD，主流程可以唔理）：
        "trigger":          bool   扳機而家係咪按住（比例遲滯）
        "trigger_progress": float  0.0 = 完全鬆開 → 1.0 = 扣實（弧形蓄力條用）
        "grace":            bool   呢幀係靠短暫失蹤寬限期補返嘅（手其實甩咗）
        "open_palm":        bool   五指齊伸（換彈備用動作中）
        "reload_hold":      float  五指齊伸維持咗幾多（0..1，夠 1.0 就換彈）
        "palm":             float  手掌尺度（debug 用）
        "press":            float  扳機比例（拇指尖到食指近節線段 / palm，越細按得越實）
        "press_t":          float  扳機投影位置 t（0=食指 MCP，1=食指 PIP）
        "press_joint":      float  拇指尖到 PIP/DIP/指尖最短距離 / palm（捏合會好細）
        "press_gap":        float  拇指尖到食指指尖距離 / palm
        "aspect":           float  今幀用咗嘅畫面闊高比（W/H）
        "armed":            bool   姿勢門控有冇過（食指伸直 + 其餘屈曲 + 落喺近節）
        "handedness":       str    "Left" / "Right" / ""
        "landmarks":        list   21 個 (x, y) 歸一化座標（見唔到手就係 []）

手勢定義
--------
    瞄準＋開火：手指槍扣扳機，**或者**拇指食指捏埋（兩條路徑，任揀一種）
          姿勢門控（唔齊就完全唔會開火）：
               食指(5/6/7/8) 伸直指向目標，中指 / 無名指 / 尾指至少 2 隻屈曲。
          路徑 A —— 手指槍扣扳機（拇指主動橫向壓向食指近節側邊）：
               量 press = 拇指尖(4) 到「食指近節線段 5→6」嘅垂直距離 / palm
               （近節線段 = 食指 MCP(5) 到 PIP(6)，即手指槍扳機位）
               press <= PRESS_ON_RATIO(0.40)  = 扣落（按下沿只出一槍）
               press >= PRESS_OFF_RATIO(0.54) = 放開（之後要再按先可以再開）
               投影點要落喺近節範圍（PRESS_ZONE_LO..PRESS_ZONE_HI），
               而且拇指唔可以埋到 PIP/DIP/指尖（PRESS_JOINT_MIN / PRESS_TIP_GAP_MIN）。
          路徑 B —— 捏合（拇指尖 4 ↔ 食指指尖 8 貼埋）：
               gap <= PINCH_FIRE_GAP(0.16) = 捏落；gap >= PINCH_OFF_GAP(0.30) = 放開。
               捏合唔使過「落喺近節」嗰關（指尖貼指尖就係 t≈1.0），
               但食指要伸直（姿勢門控照樣生效）。
          兩條路徑都唔會誤觸：握拳、張開手掌、拇指貼 PIP 關節、單純瞄準，
          四者嘅 press / gap 都遠離門檻（實測見自檢 19 項）。
    換彈（二選一）：
          a) 手掌上揮：手腕(0) 嘅 y 喺 0.30 秒內下降超過 0.50 × 手掌尺度
             （畫面 y 向下為正，所以 y 變細 = 手掌向上揮；比例制所以同手大手細無關）
          b) 五指齊伸張開手掌維持 0.18 秒（合返手掌先可以再換彈；
             拇指判斷用 3D 距離，手側轉都認得）
    debounce：兩次開火之間最少 0.2 秒；兩次換彈之間最少 0.6 秒
    姿勢門控有 0.10 秒遲滯（GATE_HOLD_S）：joint 抖一兩幀唔會斷開再連發。

手感設計（為咩要咁做）
----------------------
    1. 手掌尺度 palm = max(dist(0,9), dist(5,17), 0.04)。手喺鏡頭前後移動時，
       所有距離都會一齊縮放；用 palm 除一除，比例就同距離無關——
       唔使再「特登伸近鏡頭」先夠力開槍。
    2. 舒適區映射：鏡頭中間 x/y ∈ [0.14, 0.86] 線性放大到 [0, 1]，
       唔使將手伸到畫面邊緣都瞄得到四角；正中依然係正中。
    3. 速度自適應平滑：手慢（< 0.8/s）用細 alpha 大力穩住方便爆頭；
       手快掃（> 4.0/s）用大 alpha 跟手唔拖尾。
    4. 臨近開火（trigger_progress > 0.65）或者扳機已經按住時，
       平滑再乘 0.45（地板 0.10）——扣扳機嗰刻唔會因為手震走位。
    5. 短暫失蹤寬限 0.12 秒：手快郁甩一兩幀唔會即刻斷瞄準 / 斷扳機，
       減少動作模糊吞槍。

模型
----
    同資料夾有 models.py 就直接用佢嘅 get_model_path() / create_landmarker()；
    import 失敗或者佢爆錯，就自己用 urllib 由 Google mediapipe-models storage
    下載 hand_landmarker.task 到 <專案>/models/，再用 mediapipe.tasks 建 landmarker。

命令列
------
    python hand_control.py            # 內建自檢：合成手勢 + 官方測試圖 + draw()
    python hand_control.py --testimg  # 只跑官方測試圖（真 landmarker）

無任何寫死 secret、無需登入、無 API key。
"""

from __future__ import annotations

import math
import os
import sys
import time
import urllib.error
import urllib.request
from collections import deque

import cv2
import numpy as np

__all__ = ["HandController", "MODEL_URL", "MODEL_PATH"]

# ---------------------------------------------------------------------------
# 常數
# ---------------------------------------------------------------------------

#: MediaPipe 手部 21 點入面，本模組用得到嗰幾個
WRIST = 0
THUMB_TIP = 4
INDEX_PIP = 6
INDEX_TIP = 8

#: 骨架連線（自己寫死，唔靠 mediapipe.drawing_utils，draw() 就永遠唔會因為
#: 版本差異而爆）
_HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),           # 拇指
    (0, 5), (5, 6), (6, 7), (7, 8),           # 食指
    (5, 9), (9, 10), (10, 11), (11, 12),      # 中指
    (9, 13), (13, 14), (14, 15), (15, 16),    # 無名指
    (13, 17), (17, 18), (18, 19), (19, 20),   # 尾指
    (0, 17),                                   # 掌底
)

#: Google 官方 mediapipe-models storage 直連（float16 / v1）
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_FILENAME = "hand_landmarker.task"
MIN_MODEL_BYTES = 1_000_000            # 細過呢個數就當壞檔（HTML 錯誤頁 / 截斷）
_USER_AGENT = "APAI-AR-Zombie/1.0 (+python-urllib; school project)"

#: 手勢參數（全部集中喺度，示範前想微調就改呢幾行）
AIM_ALPHA = 0.4                # 中性平滑基準（速度自適應會喺 ALPHA_MIN..ALPHA_MAX 之間郁）
FIRE_COOLDOWN_S = 0.2          # 兩槍之間最少幾秒
#: 上揮門檻係「手掌尺度嘅比例」，唔係絕對嘅畫面高度。
#: 舊版寫死 RELOAD_DROP = 0.15（畫面高度），同 dodge 舊版 raw_dy 一模一樣嘅
#: 距離依賴 bug：手細（坐遠）嘅時候 0.15 相當於手掌高度嘅 47%，手大（坐近）
#: 只要 16% —— 即係坐遠少少就換唔到彈、坐近就手一郁就誤換彈。實測
#: scale 0.55/0.70/1.00/1.30/1.60 之下，絕對門檻 0.15 分別等於手掌高度嘅
#: 47%/37%/26%/20%/16%。改成比例之後全部都係 25.9%，坐遠坐近一致。
RELOAD_DROP_RATIO = 0.50       # 手腕 y 下降 ≥ 0.50 × 手掌尺度 先算「上揮」
#: 絕對下限：只負責擋「手掌尺度量到 0」時個門檻跌到 0（手太遠／landmark 亂）。
#: 呢個數要**遠細過** 0.50 × 正常手掌尺度（約 0.15），否則又會變返距離依賴。
RELOAD_DROP_FLOOR = 0.03
RELOAD_WINDOW_S = 0.30         # 幾長時間內完成呢個下降
RELOAD_COOLDOWN_S = 0.6        # 兩次換彈之間最少幾秒

# ---- 0b) 【2026-12 新增】舉槍開火：手腕向上抬 ---------------------------
#: 用戶實測（2026-12-10）：「開槍嗰個動作有啲難識別，即係我隻手指向上抬
#: 嘅開槍動作唔係太識別到」。手指槍（拇指壓食指近節）喺真鏡頭下量度散得
#: 太闊，5 個門檻要同時踩中，真人做十次只中兩三次。
#:
#: 所以加【第三條開火路徑】：成隻手腕向上抬。呢個動作喺 landmark 上係
#: 一個又大又乾淨嘅位移（手腕 y 減少 = 向上），同上面兩條路徑量嘅係
#: 完全唔同嘅自由度，所以唔會互相干擾：
#:   · 手指槍  -> 量拇指尖到食指近節嘅 3D 距離（press / joint / gap）
#:   · 捏合    -> 量拇指尖到食指指尖嘅距離（tip_gap）
#:   · 舉槍    -> 量手腕 y 嘅【向上位移】（呢個）
#:
#: 【同換彈嘅衝突已解決】舊版「手掌上揮」= 換彈，同呢個動作撞到正。
#: 用戶明確要求「手向上抬 = 開槍」，所以：
#:   · 換彈只保留【張開五指停留】呢條路（見 _update_reload b 段）
#:   · 上揮改為開火（下面 RELOAD_DROP_* 保留做向【下】揮嘅換彈後備）
#: 呢個唔算「放寬到任何動作都開火」：要求 (1) 食指伸直（仍然係舉槍瞄準
#: 嘅基本形狀）、(2) 向上位移夠大（≥ RAISE_LIFT_RATIO × 手掌尺度）、
#: (3) 喺 RAISE_WINDOW_S 內完成、(4) 每 RAISE_COOLDOWN_S 最多一槍。
RAISE_LIFT_RATIO = 0.28        # 手腕 y 上升 ≥ 0.28 × 手掌尺度 先算「舉槍」
#: 絕對下限：同 RELOAD_DROP_FLOOR 同理，只擋手掌尺度量到 0 嘅壞幀。
#: 0.028 ≈ 正常手掌尺度（約 0.10~0.15）嘅 20~28%，比 RELOAD_DROP_RATIO
#: 嘅 0.50 寬鬆一大截 —— 因為開火要爽手，換彈誤觸代價（彈匣白換）較低。
RAISE_LIFT_FLOOR = 0.028
RAISE_WINDOW_S = 0.42          # 幾長時間內完成呢下向上抬（比換彈 0.30 寬）
RAISE_COOLDOWN_S = 0.26        # 連續舉槍最少隔幾秒（略大於 FIRE_COOLDOWN_S）
#: 舉槍開火之後，手腕要回落幾多先准再舉（防「舉住唔放」連發）。
#: 用「回落 ≥ RAISE_REARM_RATIO × 之前嘅上升幅度」做重設條件。
RAISE_REARM_RATIO = 0.55

# ---- 0c) 【2026-12 新增】手腕上抬嘅姿勢門控 ----------------------------
#: 舉槍開火唔使拇指壓到底，但仍然要係「舉住槍瞄準」嘅形狀，否則企定定
#: 舉手打招呼、撥頭髮都會開火。實測真鏡頭中立段（_measure_live.csv）：
#: 手腕自然抖動 y 位移 p90 只有 0.021，遠低於 RAISE_LIFT_FLOOR 0.028，
#: 所以純粹嘅抖動唔會過關；真正嘅風險係「舉手」類動作 —— 用食指伸直
#: 呢個條件擋住（打招呼係五指全開／握拳，食指唔係伸直）。
RAISE_NEED_INDEX_EXT = True    # 舉槍時食指要伸直（舉槍瞄準嘅基本形狀）

# ---- 0) 幾何尺度：比例要同鏡頭 aspect 無關 -------------------------------
#: MediaPipe 嘅 normalized x 跨「畫面寬」、y 跨「畫面高」，兩者尺度唔同。
#: 要量「真實手形」嘅比例，一定要先將 x（同 z）乘返 aspect = W/H，令三個軸
#: 都以「畫面高度」為單位；否則同一隻手喺 16:9 鏡頭量到嘅 press 只有 4:3 嘅
#: 58%（實測：半扣 press=0.55 喺 4:3 係 0.450，喺 16:9 跌到 0.260 —— 剛剛好
#: 踩中 ON 門檻，即係「半扣都會開火」）。呢個就係舊版最隱蔽嘅誤觸來源。
DEFAULT_ASPECT = 16.0 / 9.0

#: 手指伸直嘅「3D 補救」門檻：玩家將手指槍指向鏡頭（本遊戲就係要指住螢幕）
#: 時，食指喺 2D 嚴重透視壓縮，長度比例會跌到 1.0 附近而誤判「未伸直」→
#: 姿勢門控擋死開火。所以 2D 比例接近伸直時，准用埋 z 軸再判一次。
#: 只准「補救」唔准「放寬」：2D 比例低過呢個數（真屈曲）就無論 z 幾大都當屈曲。
FINGER_EXTEND_3D_RESCUE = 0.95

#: 扳機比例嘅時間平滑（EMA）。實測 z 軸噪聲 σ=0.01 已令 press 抖 ±0.01，
#: 而 σ=0.02（手離鏡頭遠、MediaPipe 深度估計差）會抖到 ±0.03 —— 喺 ON 門檻
#: 0.26 附近就足以令「半扣」隨機觸發。
#:
#: alpha 揀 0.7 而唔係更低：由「完全張開 0.567」扣到 0.0 只需 **1 幀**（33ms）
#: 就過 ON 門檻，完全唔加延遲（alpha=0.5 要 2 幀 = 67ms，會令「按下即開火」
#: 嘅行為遲一幀）。抖動標準差仍然降 ~27%（var ratio = α/(2-α) = 0.54）。
PRESS_SMOOTH_ALPHA = 0.7

# ---- 1) 單一扳機手勢：手指槍扣扳機（比例化，手掌尺度歸一化）-------------
THUMB_MCP = 2                  # 拇指 MCP
PALM_A, PALM_B = 9, 17         # 手掌對角線兩端（中指 MCP <-> 尾指 MCP）
PALM_MIN = 0.04                # 手掌尺度下限，防止手細 / 遠時除出爆炸值

# 扳機度量：拇指尖(4) 到「食指近節線段 5→6」嘅垂直距離 / palm。
# 呢個係「拇指主動按向食指側邊」同「拇指張開」之間最大分別嘅量，
# 而且唔會好似 4<->6 距離咁，被食指屈曲（握拳）拉埋一齊觸發。
#
# 2026-12 調鬆：用戶實測投訴「射擊動作太難識別」。原本 0.32 要按到約 68%
# 深度先生效，真人手指槍好難每次都穩定按到底。放寬到 0.40（約 60% 深度），
# 仍然同「純粹瞄準」量到嘅 0.567 有 0.167 餘量，唔會一舉手就誤開火。
PRESS_ON_RATIO = 0.40          # <= 呢個比例 = 扣落
PRESS_OFF_RATIO = 0.54         # >= 呢個比例 = 放開（遲滯 0.14，防邊界抖動連發）
PRESS_ZONE_LO = -0.15          # 投影參數 t 下限（t: 0=食指 MCP，1=食指 PIP）
PRESS_ZONE_HI = 0.80           # t 上限：拇指要落喺近節，唔可以飄到指尖
PRESS_JOINT_MIN = 0.10         # 拇指尖到 PIP/DIP/指尖最少要有幾遠（擋捏合）
PRESS_TIP_GAP_MIN = 0.35       # 拇指尖到食指指尖最少要有幾遠（再擋捏合）

# 2026-12 新增：真接觸門檻（解決「手指開火唔準」）。
# press 係「投影到線段嘅垂直距離」，拇指凌空 0.30 palm 都量到 0.300，
# 一樣過 0.40 門檻 → 手勢未做實就開火。實測（_probe_fire9 + 示範手掃描）：
#     狀態                      press    joint
#     拇指壓到最實              0.040    0.162   <- 要開火
#     壓到 60%（demo press=.6） 0.264    0.310   <- 要開火（真人自然深度）
#     半扣（demo press=.3）     0.432    0.461   <- 唔應該開火
#     凌空 0.30 palm            0.300    0.341   <- 唔應該開火
#     瞄準（拇指張開）          0.567    0.951   <- 唔應該開火
# 用 0.40 做「拇指真係掂到近節」嘅上限：壓實 0.162 有 0.24 餘量，
# 半扣 0.461 同凌空 0.341 都夠遠。呢個門檻唔取代 press，而係同 press
# **一齊**要求 —— 兩個都要過先算扣落，所以唔會令開火更難（press 照舊 0.40）。
PRESS_CONTACT_MAX = 0.40       # joint 要細過呢個 = 拇指真係掂到食指近節

# ---- 1c) 扳機行程（2026-12 新增，解決「手指開火唔準」嘅核心成因）--------
# 上面所有門檻都係**靜態幾何**，但靜態幾何分唔開兩種一模一樣嘅姿勢：
#     拇指壓到 60% 深        press = 0.264  <- 想開火
#     拇指凌空 0.30 palm     press = 0.300  <- 唔想開火
# 兩者喺單幀量度上係同一件事（都係「拇指離食指線段某個距離」），
# 任何門檻都必然要麼兩者都開、要麼兩者都唔開。
#
# 真扳機唔係咁分：真扳機有**行程**——手指一定要由「放開」掃落去，
# 中途經過一個斷點先擊發。所以呢度照做：
#   1) 追蹤近期最高 press（= 拇指最張開嘅位）做行程起點；
#   2) 由嗰點跌落 PRESS_TRAVEL_MIN 或以上，先算「真係扣落去」。
# 凌空／靠住唔郁 = 行程 0 = 永遠唔開火（就算 press 已經細過門檻）。
#
# 為免「手一出現就已經按實」開唔到槍（自檢同真人都有呢個情況），
# 另外留一條深按通道：press <= PRESS_DEEP_RATIO（真係掂到）就唔理行程。
PRESS_TRAVEL_MIN = 0.12        # 由近期最高點要跌落幾多先算「扣落去」
PRESS_TRAVEL_WINDOW = 0.80     # 行程起點記幾久（秒）；過期就重設，唔會記住遠古高點
PRESS_DEEP_RATIO = 0.15        # press 細過呢個 = 真係壓到實，唔需要行程

# ---- 1b) 第二條扳機路徑：拇指食指「捏合」（新增，專門解決「太難觸發」）----
# 點解要加：原本只有「拇指側面壓落食指近節」一條路，量嘅係一個細距離
# （press），真人做同一個動作，量出嚟嘅值散得好闊，所以好難每次都觸發。
# 「捏埋」係人手最自然嘅「扣扳機」動作，而且量出嚟嘅差距極大：
#     純粹瞄準（拇指張開）      tip_gap = 1.52
#     手指槍拇指壓到最實        tip_gap = 0.81
#     拇指肚貼食指 PIP          tip_gap = 0.68
#     真・捏合（指尖貼指尖）    tip_gap = 0.02
# 用 0.16 做門檻：同「最實嘅手指槍」仲有 0.65 距離，同真捏合就有 0.14 餘量，
# 兩邊都夠安全。呢個門檻亦順便同 main.py 畫面一直寫住嘅
# 「pinch thumb+index to fire」對齊 —— 之前 UI 講有、程式其實冇。
PINCH_FIRE_GAP = 0.16          # 拇指尖↔食指尖距離 <= 呢個 = 捏埋（開火）
PINCH_OFF_GAP = 0.30           # >= 呢個 = 放開（遲滯 0.14，同 press 一致）

# 姿勢門控：食指伸直 + 中指/無名指/尾指至少幾隻屈曲
INDEX_EXTEND_RATIO = 1.35      # 指尖↔手腕 / MCP↔手腕 大過佢 = 伸直（同 OPEN_PALM 一致）
CURL_MIN_FINGERS = 2           # 其餘三隻手指最少幾隻要屈曲先算「手指槍」

# 兼容名（舊版 / 其他工具讀呢幾個名；新邏輯只用上面嘅比例）
PINCH_ON_RATIO = 0.11          # 舊捏合條件（已停用，只留嚟讀）
PINCH_OFF_RATIO = 0.70
TRIGGER_ON_RATIO = PRESS_ON_RATIO    # 舊名對應新扳機門檻
TRIGGER_OFF_RATIO = PRESS_OFF_RATIO
FIST_FOLD_RATIO = 0.60         # 舊握拳條件（已停用，只留嚟讀）
TRIGGER_PRESS_GAIN = 0.0       # 舊「下壓加分」（已停用，progress 直接由比例計）
THUMB_EXTEND_RATIO = 0.75
TRIGGER_DAMP_AT = 0.65         # trigger_progress 超過呢個就加強阻尼（臨門防手震）
OPEN_PALM_THUMB_RATIO = 0.75   # 換彈：拇指要離食指夠遠先算張開手掌

# ---- 2) 短暫失蹤寬限 -----------------------------------------------------
GRACE_S = 0.12                 # 手甩咗幾秒之內仍然當「見到」（保留 aim / trigger）
GATE_HOLD_S = 0.10             # 姿勢門控跌落之後嘅寬限（防 joint 抖動令按住都連發）

# ---- 3) 舒適區映射 + 速度自適應平滑 --------------------------------------
COMFORT_LO = 0.14              # 舒適區左下（歸一化）
COMFORT_HI = 0.86              # 舒適區右上
ALPHA_MIN = 0.18               # 手慢：大力穩住（爆頭用）
ALPHA_MAX = 0.62               # 手快掃：跟手唔拖尾
SLOW_SPEED = 0.8               # 每秒歸一化位移，細過就當「慢」
FAST_SPEED = 4.0               # 大過就當「快掃」
DAMP_FACTOR = 0.45             # 臨近開火時平滑乘幾多
DAMP_ALPHA_FLOOR = 0.10        # 阻尼之後嘅地板，唔好完全凍住

# ---- 4) 換彈備用動作：五指齊伸 ------------------------------------------
OPEN_PALM_HOLD_S = 0.18        # 張開手掌要維持幾耐先算換彈（放寬）
OPEN_PALM_EXTEND_RATIO = 1.35  # 指尖↔手腕 / PIP↔手腕 嘅比例，大過佢 = 伸直（放寬）
OPEN_PALM_MIN_FINGERS = 4      # 至少幾多隻手指伸直先算「五指齊伸」

# ---------------------------------------------------------------------------
# 模型路徑 / 建立 landmarker
# ---------------------------------------------------------------------------

def _here() -> str:
    """本檔所在資料夾（唔受 cwd 影響）。"""
    return os.path.dirname(os.path.abspath(__file__))


def _models_dir() -> str:
    return os.path.join(_here(), "models")


def _model_path() -> str:
    return os.path.join(_models_dir(), MODEL_FILENAME)


MODEL_PATH = _model_path()


def _valid_file(path: str) -> bool:
    try:
        return os.path.isfile(path) and os.path.getsize(path) >= MIN_MODEL_BYTES
    except OSError:
        return False


def _import_models():
    """同資料夾嘅 models.py；冇 / 爆錯就回 None（唔可以因此死機）。"""
    try:
        if _here() not in sys.path:
            sys.path.insert(0, _here())
        import models  # type: ignore  # noqa: F401
        return models
    except Exception:
        return None


_MODELS = _import_models()


def _ensure_model_file() -> str:
    """確保 hand_landmarker.task 存在，回傳絕對路徑。"""
    if _MODELS is not None and hasattr(_MODELS, "get_model_path"):
        try:
            return os.path.abspath(_MODELS.get_model_path("hand"))
        except Exception:
            pass                                    # models.py 出事就自己搞

    path = _model_path()
    if _valid_file(path):
        return path

    os.makedirs(_models_dir(), exist_ok=True)
    tmp = path + ".part"
    try:
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            got = 0
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                got += len(chunk)
                if total:
                    print(f"\r[hand_control] 下載模型 {got * 100 // total:3d}%"
                          f"  {got / 1048576:.1f} / {total / 1048576:.1f} MB",
                          end="", file=sys.stderr, flush=True)
        if os.path.getsize(tmp) < MIN_MODEL_BYTES:
            raise IOError(f"下載到嘅檔案太細（{os.path.getsize(tmp)} bytes）")
        os.replace(tmp, path)
        print("", file=sys.stderr)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return path


def _create_hand_landmarker(num_hands: int = 1):
    """建立 HandLandmarker（VIDEO 模式、CPU）。優先借 models.py，否則自己建。"""
    if _MODELS is not None and hasattr(_MODELS, "create_landmarker"):
        try:
            return _MODELS.create_landmarker("hand", num_hands=num_hands)
        except Exception:
            pass                                    # 落到下面自己建

    path = _ensure_model_file()
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        HandLandmarker,
        HandLandmarkerOptions,
        RunningMode,
    )

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=path,
                                 delegate=BaseOptions.Delegate.CPU),
        running_mode=RunningMode.VIDEO,
        num_hands=int(num_hands),
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return HandLandmarker.create_from_options(options)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _dist(a, b) -> float:
    """兩個 landmark 喺（已 aspect 修正嘅）度量空間嘅 2D 距離（只用 x / y）。"""
    return math.hypot(float(a.x) - float(b.x), float(a.y) - float(b.y))


def _dist3(a, b) -> float:
    """兩點嘅真 3D 距離（x / y / z 一齊計）。

    注意：**唔會**再乘 aspect。所有 aspect 換算已經喺 `_to_metric()` 做咗一次，
    呢度嘅輸入一律係「已經統一尺度」嘅度量空間座標。重複乘就會把 16:9 再放大
    一次，比例又會漂。
    """
    ax = float(a.x) - float(b.x)
    ay = float(a.y) - float(b.y)
    az = float(getattr(a, "z", 0.0)) - float(getattr(b, "z", 0.0))
    return math.sqrt(ax * ax + ay * ay + az * az)


def _dist2(a, b) -> float:
    """兩個 landmark 嘅 2D 距離（假設已經喺 aspect 修正後嘅度量空間）。

    留低做舊名兼容；新 code 請直接用 `_dist`（同一個意思）。
    """
    return _dist(a, b)


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * float(t)


def _palm_scale(lm) -> float:
    """手掌尺度 = max(dist(0,9), dist(5,17), PALM_MIN)。

    手近鏡頭 → 所有距離一齊變大；除以呢個尺度之後，扳機比例同距離無關。
    注意：傳入嘅 lm 應該已經過 aspect 修正（見 _to_metric），否則比例會隨
    鏡頭 aspect 漂移。
    """
    try:
        return max(_dist(lm[WRIST], lm[9]), _dist(lm[5], lm[17]), PALM_MIN)
    except Exception:
        return PALM_MIN


class _MetricLandmark:
    """把 normalized landmark 轉成「以畫面高度為單位」嘅真實尺度座標。

    x / z 乘 aspect，y 不變。之後所有距離、角度都用同一把尺，比例就同鏡頭
    aspect 無關。刻意做得似 MediaPipe 嘅 landmark（有 .x/.y/.z），咁下游
    `_dist` / `_seg_perp` / `_finger_extended` 全部唔使改。
    """

    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __repr__(self) -> str:                              # pragma: no cover
        return f"_MetricLandmark({self.x:.4f}, {self.y:.4f}, {self.z:.4f})"


def _to_metric(lm, aspect: float):
    """21 點 → aspect 修正後嘅度量空間（list[_MetricLandmark]）。"""
    a = float(aspect) if aspect and float(aspect) > 0 else 1.0
    return [_MetricLandmark(float(p.x) * a, float(p.y),
                            float(getattr(p, "z", 0.0)) * a) for p in lm]


def _to_norm(pts, aspect: float = DEFAULT_ASPECT):
    """物理尺度嘅 (x, y) → 鏡頭 normalized 座標（x ÷ aspect）。

    真實鏡頭就係咁樣出座標：同一段真實長度，喺 x 方向佔嘅 normalized 比例
    只有 y 方向嘅 1/aspect。測試／示範手要行同一條路，先驗證得到 aspect
    修正係啱嘅（見 _to_metric）。
    """
    a = float(aspect) if aspect and float(aspect) > 0 else 1.0
    return [(float(x) / a, float(y)) for x, y in pts]


def _comfort_map(v: float, lo: float = COMFORT_LO, hi: float = COMFORT_HI) -> float:
    """舒適區 [lo, hi] 線性放大 + clamp 到 [0, 1]；正中依然係正中。"""
    v = float(v)
    if hi - lo < 1e-6:
        return _clamp01(v)
    return _clamp01((v - lo) / (hi - lo))


def _finger_extended(lm, f: int, palm: float) -> bool:
    """手指 f（5=食指…17=尾指）伸直未。

    比對「指尖↔手腕」同「MCP↔手腕」：伸直時指尖明顯更遠（約 1.7 倍），
    屈曲時指尖縮返近手腕（約 0.7 倍）。比純用 PIP 更穩，唔受手指長短影響。

    再加一層「3D 補救」：玩家將手指槍指向鏡頭（本遊戲就係要指住螢幕）時，
    食指喺 2D 嚴重透視壓縮，長度比例會跌到 ~1.0 而誤判「未伸直」→ 姿勢
    門控擋死開火。所以 2D 比例 >= FINGER_EXTEND_3D_RESCUE（只差少少）時，
    准用埋 z 軸再判一次。**只補救、唔放寬**：2D 比例低過門檻（真屈曲）就
    無論 z 幾大都當屈曲，握拳／屈曲反例照樣擋住。
    """
    try:
        wrist = lm[WRIST]
        d_tip = _dist(lm[f + 3], wrist)
        d_mcp = max(_dist(lm[f], wrist), 1e-6)
        ratio = d_tip / d_mcp
        if ratio > OPEN_PALM_EXTEND_RATIO:
            return True
        if ratio < FINGER_EXTEND_3D_RESCUE:
            return False                                   # 真屈曲：唔准用 z 救
        d_tip3 = _dist3(lm[f + 3], wrist)
        d_mcp3 = max(_dist3(lm[f], wrist), 1e-6)
        return d_tip3 / d_mcp3 > OPEN_PALM_EXTEND_RATIO
    except Exception:
        return False


def _seg_perp(p, a, b):
    """點 p 到線段 a→b 嘅垂直距離同投影參數 t（t 可以 <0 / >1 = 落喺線段外）。

    回傳 (dist, t)；t=0 喺 a、t=1 喺 b。距離用「真垂直距離」而唔係「到最近
    端點嘅距離」，咁拇指橫向壓向食指側邊同「拇指掂到指尖」就會分得開。

    呢個版本用埋 z（3D）。手向側面轉（yaw）嘅時候，拇指同食指近節嘅分離
    主要係喺 z 方向；只睇 2D 投影嘅話，兩點喺畫面上會疊埋，press 由 0.57
    塌到 0.05 —— 拇指明明張開都會被當成「扣到最實」而亂開火（實測 yaw 65°
    已經誤觸）。用 3D 距離就唔受手部轉向影響。
    """
    ax, ay, az = float(a.x), float(a.y), float(getattr(a, "z", 0.0))
    bx, by, bz = float(b.x), float(b.y), float(getattr(b, "z", 0.0))
    px, py, pz = float(p.x), float(p.y), float(getattr(p, "z", 0.0))
    vx, vy, vz = bx - ax, by - ay, bz - az
    length2 = vx * vx + vy * vy + vz * vz
    if length2 < 1e-12:
        return math.sqrt((px - ax) ** 2 + (py - ay) ** 2 + (pz - az) ** 2), 0.0
    t = ((px - ax) * vx + (py - ay) * vy + (pz - az) * vz) / length2
    cx = ax + t * vx
    cy = ay + t * vy
    cz = az + t * vz                           # 線段上嘅投影點（t 可以超出）
    return math.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2), t


def _press_metrics(lm, palm: float) -> dict:
    """量度「手指槍扣扳機」嘅幾個比例（全部除以手掌尺度，遠近都一樣）。

    回傳 dict：
        press   拇指尖(4) 到食指近節線段 5→6 嘅垂直距離 / palm（越細 = 按得越實）
        t       投影參數（0=食指 MCP(5)，1=食指 PIP(6)）
        joint   拇指尖到 PIP(6)/DIP(7)/指尖(8) 最短距離 / palm（捏合會好細）
        tip_gap 拇指尖到食指指尖(8) 嘅距離 / palm

    全部用 3D 距離（見 _seg_perp / _dist3）：手向側面轉嘅時候，拇指同食指嘅
    分離主要喺 z 方向，只睇 2D 投影會令 press 塌向 0 = 假扣扳機。

    2026-12 修正（用戶投訴「手指開火唔準」）：
        press 只量「投影到線段嘅垂直距離」，所以拇指喺 5→6 線段**任何位置**
        嘅投影（包括凌空）都會得出細數。實測（_probe_fire9）：
            手指槍瞄準（拇指張開）  press = 0.567
            拇指壓到最實            press = 0.040
            凌空 0.30 palm          press = 0.300  <-- 一樣過門檻 0.40
        即係呢個量**冇足夠動態範圍**分「壓實」同「差少少」。
        所以 `_update_trigger()` 而家除咗 press，仲要 joint 夠細（真接觸）
        先算扣落 —— 見 PRESS_CONTACT_MAX。兩個量一齊用先分得開：
            狀態                      press    joint
            壓到最實                  0.040    0.162
            半扣（唔應該開火）        0.470    0.497
            凌空 0.30 palm（唔應該）  0.300    0.341
            瞄準（拇指張開）          0.567    0.951
    """
    scale = max(float(palm), PALM_MIN)
    press, t = _seg_perp(lm[THUMB_TIP], lm[5], lm[6])
    joint = min(_dist3(lm[THUMB_TIP], lm[j]) for j in (6, 7, 8)) / scale
    return {
        "press": press / scale,
        "t": t,
        "joint": joint,
        "tip_gap": _dist3(lm[THUMB_TIP], lm[INDEX_TIP]) / scale,
    }


def _curled_count(lm, palm: float) -> int:
    """中指 / 無名指 / 尾指有幾隻屈曲（0..3）。食指唔計，因為佢要伸直瞄準。"""
    try:
        return sum(1 for f in (9, 13, 17) if not _finger_extended(lm, f, palm))
    except Exception:
        return 0


def _is_open_palm(lm, palm: float) -> bool:
    """五指齊伸（張開手掌）＝食指 / 中指 / 無名指 / 尾指伸直，拇指亦張開。

    拇指嗰關用 **3D** 距離，同 `_press_metrics()` 一致。原因同 press 一樣：
    手掌向側面轉（yaw）嘅時候，拇指外張嗰段主要喺 z 方向，2D 投影會塌。
    實測（aspect 16:9、open palm 手勢）：
        yaw   0°  20°  40°  55°  70°  85°
        2D  0.964 .918 .792 .662 .532 .451   <- yaw>=55° 跌穿 0.75，換唔到彈
        3D  0.964 .964 .964 .964 .964 .964   <- 全程穩定
    反例「四指伸直但拇指收埋貼 PIP」3D 只有 0.052，唔會誤收（threshold 0.75
    有 14 倍餘量），所以改 3D 純粹係修漏判、冇放寬。
    """
    try:
        n = sum(1 for f in (5, 9, 13, 17) if _finger_extended(lm, f, palm))
        if n < OPEN_PALM_MIN_FINGERS:
            return False
        # 拇指要張開：拇指尖離食指 PIP 要遠（同「扣扳機」相反）
        return (_dist3(lm[THUMB_TIP], lm[INDEX_PIP]) / max(palm, PALM_MIN)) > \
            OPEN_PALM_THUMB_RATIO
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 主體
# ---------------------------------------------------------------------------

class HandController:
    """手指槍輸入。每幀呼叫一次 process()，回傳瞄準 / 開火 / 換彈狀態。"""

    def __init__(self, *, num_hands: int = 1, alpha: float = AIM_ALPHA,
                 mirror: bool = False, aspect: float | None = None):
        self.num_hands = int(num_hands)
        self.alpha = float(alpha)
        #: True = 像鏡子一樣左右反轉（前鏡頭預覽通常要開，先唔會「手左邊、準星右邊」）
        self.mirror = bool(mirror)
        #: 畫面闊高比 W/H。None（預設）= 每幀由傳入嘅 frame 自己度 —— 最穩陣，
        #: 換鏡頭 / 改解析度都唔會錯。所有手形比例都用佢把 normalized x 換算成
        #: 「畫面高度」單位，比例先同鏡頭 aspect 無關（見 _to_metric）。
        self.aspect = None if aspect is None else (
            float(aspect) if float(aspect) > 0 else DEFAULT_ASPECT)
        #: 今幀實際用咗邊個 aspect（state["aspect"] 會回報，方便 debug / 重算）
        self._aspect_used = self.aspect or DEFAULT_ASPECT
        self._landmarker = _create_hand_landmarker(self.num_hands)

        # 平滑後嘅瞄準（None = 仲未見過手）
        self._aim = None
        self._aim_raw = None
        self._aim_raw_prev = None       # 上一幀映射後嘅原始點（計手速用）
        self._aim_speed = 0.0           # 每秒歸一化位移（自適應平滑用）

        # 開火
        self._trigger = False               # 而家扳機按住未（比例遲滯）
        self._trigger_progress = 0.0        # 0.0=鬆開 .. 1.0=扣實
        self._last_fire_t = -1e9
        self._fire_pulse = False
        # 扳機原始比例（debug / HUD / fire_test 用）
        self._press = 1.0                   # 拇指尖到食指近節線段嘅垂直距離 / palm
        self._press_t = -1.0                # 投影參數 t（0=食指 MCP，1=食指 PIP）
        self._press_joint = 0.0             # 拇指尖到 PIP/DIP/指尖最短距 / palm
        self._press_gap = 0.0               # 拇指尖到食指指尖 / palm
        self._armed = False                 # 姿勢門控有冇過
        self._pinch_gap = 9.9               # 拇指尖↔食指尖（診斷用；捏合路徑靠佢）
        self._index_ext = False             # 食指伸直（門控第一條件）
        self._curled = 0                    # 其餘屈曲手指數
        self._press_smooth = None           # press 嘅 EMA（None = 未初始化）
        # 扳機行程狀態（見 PRESS_TRAVEL_MIN）：近期最高 press + 時間、當前行程、
        # 以及「拇指有冇真係掂到食指」旗標（畀 HUD 顯示，唔參與開火判斷）。
        self._press_peak = None             # 近期最高 press（行程起點）
        self._press_peak_t = -1e9           # 個峰值幾時量到
        self._press_travel = 0.0            # 由峰值跌落幾多（>=PRESS_TRAVEL_MIN = 扣落去）
        self._press_contact = False         # joint 夠細 = 拇指掂到食指近節
        self._armed_since = -1e9            # 對上一次姿勢合格嘅時間
        self._gate_ok_until = -1e9          # 姿勢門控寬限到幾時（GATE_HOLD_S）

        # 換彈：手腕 y 嘅短時間歷史 + 五指齊伸計時
        self._wrist_hist = deque(maxlen=64)
        self._last_reload_t = -1e9
        self._reload_pulse = False
        self._palm_open_since = None        # 幾時開始「五指齊伸」
        self._reload_hold = 0.0             # 0..1 蓄力（夠 1.0 就換彈）
        self._open_palm = False

        # 舉槍開火（手腕向上抬）：獨立歷史，同換彈個 hist 分開
        self._raise_hist = deque(maxlen=64)
        self._last_raise_t = -1e9
        self._raise_lift = 0.0              # 診斷用：現時量到嘅向上位移
        self._raise_armed = False           # 已舉起未回落（擋連發）

        # 短暫失蹤寬限
        self._last_seen_t = None            # 最後一次真係見到手嘅時間
        self._grace = False

        # landmarker 時間戳（VIDEO 模式要求嚴格遞增）
        self._last_ts_ms = 0
        self._last_t = None             # 上一幀時間（計 dt 做速度自適應）

        # 上一幀嘅 21 點（draw() 用）
        self._landmarks = []
        self._handedness = ""
        self._visible = False

        # 手掌尺度（debug / HUD）
        self._palm = PALM_MIN

        # draw() 用嘅字型快取
        self._font = None
        self._font_size = 0

    # -- 收工 ---------------------------------------------------------------
    def close(self) -> None:
        lm = self._landmarker
        self._landmarker = None
        if lm is not None:
            try:
                lm.close()
            except Exception:
                pass

    def __enter__(self) -> "HandController":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- 每幀推論 -----------------------------------------------------------
    def process(self, bgr_frame, t_now: float | None = None) -> dict:
        """餵一張 BGR frame，回傳 state dict（見模組 docstring）。

        t_now 只係為咗自檢 / 重播可以注入時間；正常玩就唔好傳。
        """
        now = time.perf_counter() if t_now is None else float(t_now)

        # 呢兩個係「脈衝」，每幀重新計，唔會殘留
        self._fire_pulse = False
        self._reload_pulse = False
        self._grace = False

        if self._landmarker is None:
            return self._make_state(now, visible=False)

        if bgr_frame is None or not isinstance(bgr_frame, np.ndarray) or bgr_frame.size == 0:
            return self._handle_miss(now)

        # MediaPipe Tasks 只食 SRGB 排列 —— 一定要 BGR -> RGB
        if bgr_frame.ndim == 2:                                  # 灰階都頂得住
            frame = cv2.cvtColor(bgr_frame, cv2.COLOR_GRAY2BGR)
        else:
            frame = bgr_frame
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        import mediapipe as mp  # 延遲 import，模組層唔綁死版本

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(self._last_ts_ms + 1, int(now * 1000.0))      # 必須嚴格遞增
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(image, ts_ms)

        hands = getattr(result, "hand_landmarks", None) or []
        if not hands:
            return self._handle_miss(now)

        lm = hands[0]
        self._last_seen_t = now
        self._visible = True
        self._landmarks = [(float(p.x), float(p.y)) for p in lm]

        handed = getattr(result, "handedness", None) or []
        try:
            self._handedness = handed[0][0].category_name if handed and handed[0] else ""
        except Exception:
            self._handedness = ""

        # 所有幾何量度都要喺「aspect 修正後」嘅度量空間做，比例先唔會隨鏡頭
        # 闊高比漂移（16:9 之下 raw press 只有 4:3 嘅 58%，半扣就踩中門檻）。
        self._aspect_used = self._aspect_for(frame)
        metric = _to_metric(lm, self._aspect_used)
        self._palm = palm = _palm_scale(metric)
        dt = self._dt(now)

        self._update_aim(lm, now, dt)
        self._update_trigger(metric, palm, now)
        self._update_raise(metric, palm, now, self._index_ext)
        self._update_reload(metric, palm, now)

        return self._make_state(now, visible=True)

    # -- 分步：失蹤 / 時間步長 ----------------------------------------------
    def _aspect_for(self, frame) -> float:
        """今幀用邊個 aspect：明確指定就照用，否則由 frame 尺寸自己度。

        自己度最穩陣 —— 換鏡頭、改 ANALYSIS_W/H、或者 --no-mirror 之後
        frame 大細變咗，比例都唔會靜靜雞錯。
        """
        if self.aspect is not None:
            return self.aspect
        try:
            h, w = int(frame.shape[0]), int(frame.shape[1])
            if h > 0 and w > 0:
                return w / float(h)
        except Exception:
            pass
        return DEFAULT_ASPECT

    def _dt(self, now: float) -> float:
        """由上一幀到呢一幀嘅秒數（自檢注入時間都準；異常值夾到 1/120..0.5）。"""
        last = self._last_t
        self._last_t = now
        if last is None:
            return 1.0 / 30.0
        return min(0.5, max(1.0 / 120.0, now - last))

    def _handle_miss(self, now: float) -> dict:
        """見唔到手：先試 0.12s 寬限，過咗先真正清零。"""
        last = self._last_seen_t
        if last is not None and self._aim is not None and (now - last) <= GRACE_S:
            # 寬限區：aim / trigger / 手勢計時全部原封不動，只係標記 grace
            self._grace = True
            self._visible = True
            return self._make_state(now, visible=True)

        # 真係甩咗手：清乾淨
        self._visible = False
        self._landmarks = []
        self._handedness = ""
        self._trigger = False
        self._trigger_progress = 0.0
        self._armed = False
        self._wrist_hist.clear()
        self._palm_open_since = None
        self._reload_hold = 0.0
        self._open_palm = False
        # press 嘅 EMA 一定要重設：唔重設嘅話，手離開畫面超過寬限再返嚟，
        # 第一幀會同「好幾秒前」嘅舊值混埋（0.7 新 + 0.3 舊）。最壞情況係
        # 之前按住（press≈0.05）→ 手離開 → 再舉起瞄準（press≈1.0），
        # 算出嚟 0.715 仍然偏高唔會誤開火，但反向（舊 press 高、新 press 低）
        # 第一幀就會即刻開一槍。重設之後每次重新見到手都由真實值開始。
        self._press_smooth = None
        self._pinch_gap = 9.9
        # 斷手 = 冇得量行程，清空峰值，下次見返隻手由頭嚟過
        # （唔清就會記住斷手前嗰個高點，一出現就當「扣落去」）
        self._press_peak = None
        self._press_peak_t = -1e9
        self._press_travel = 0.0
        self._press_contact = False
        # 舉槍開火：斷手之後一定要清，否則下次見返隻手會記住斷手前個谷底，
        # 對比之下 lift 突然變大 → 一出現就開一槍。
        self._raise_hist.clear()
        self._raise_lift = 0.0
        self._raise_armed = False
        return self._make_state(now, visible=False)

    # -- 分步：瞄準（舒適區映射 + 速度自適應平滑 + 臨門阻尼）----------------
    def _update_aim(self, lm, now: float, dt: float) -> None:
        tip = lm[INDEX_TIP]
        mx = 1.0 - float(tip.x) if self.mirror else float(tip.x)
        raw = (_comfort_map(mx), _comfort_map(tip.y))

        # 手速（每秒歸一化位移），用映射後嘅點計，判斷「慢穩住」定「快跟手」
        if self._aim_raw_prev is not None and dt > 0.0:
            step = math.hypot(raw[0] - self._aim_raw_prev[0],
                              raw[1] - self._aim_raw_prev[1])
            inst = step / dt
            self._aim_speed = 0.65 * self._aim_speed + 0.35 * inst   # 再平滑一次
        self._aim_raw_prev = raw
        self._aim_raw = raw

        if self._aim is None:
            self._aim = raw                                   # 第一幀直接就位
            return

        # 速度 → alpha（慢 = 細 alpha 穩，快 = 大 alpha 跟手）
        k = _clamp01((self._aim_speed - SLOW_SPEED) / max(1e-6, FAST_SPEED - SLOW_SPEED))
        alpha = _lerp(ALPHA_MIN, ALPHA_MAX, k)
        alpha = alpha if self.alpha == AIM_ALPHA else self.alpha   # 尊重自訂 alpha
        # 臨近開火 / 已經扣住：加強阻尼，防手震走位
        if self._trigger_progress > TRIGGER_DAMP_AT or self._trigger:
            alpha = max(DAMP_ALPHA_FLOOR, alpha * DAMP_FACTOR)

        self._aim = (alpha * raw[0] + (1.0 - alpha) * self._aim[0],
                     alpha * raw[1] + (1.0 - alpha) * self._aim[1])

    # -- 分步：比例化扳機 ----------------------------------------------------
    def _update_trigger(self, lm, palm: float, now: float) -> None:
        # 只有一個開火動作：手指槍扣扳機（食指伸直瞄準 + 拇指橫向壓向食指近節）。
        # 姿勢門控行先：姿勢唔啱，之後點按都唔會開火 —— 呢點係解決中立誤觸嘅關鍵。
        # lm 係 aspect 修正後嘅度量空間（見 _to_metric），所以呢度所有比例
        # 都同鏡頭闊高比無關。
        metrics = _press_metrics(lm, palm)
        # 時間平滑：z 噪聲會令 press 喺 ON 門檻附近抖，未平滑之前「半扣」
        # 會隨機觸發（見 PRESS_SMOOTH_ALPHA 註解）。只平滑 press 呢個純量，
        # 幾何量度本身唔郁。
        raw_press = float(metrics["press"])
        if self._press_smooth is None:
            self._press_smooth = raw_press
        else:
            a = PRESS_SMOOTH_ALPHA
            self._press_smooth = a * raw_press + (1.0 - a) * self._press_smooth
        metrics = dict(metrics, press=self._press_smooth)

        self._press = metrics["press"]
        self._press_t = metrics["t"]
        self._press_joint = metrics["joint"]
        self._press_gap = metrics["tip_gap"]

        index_ext = _finger_extended(lm, 5, palm)
        curled = _curled_count(lm, palm)
        gate = index_ext and curled >= CURL_MIN_FINGERS
        self._index_ext = bool(index_ext)
        self._curled = int(curled)

        in_zone = PRESS_ZONE_LO <= metrics["t"] <= PRESS_ZONE_HI
        clear = (metrics["joint"] >= PRESS_JOINT_MIN
                 and metrics["tip_gap"] >= PRESS_TIP_GAP_MIN)
        # 真接觸：拇指尖要真係掂到食指近節（joint 夠細）。
        # press 量嘅係「投影距離」，拇指凌空都量得到細數（實測凌空 0.30
        # palm → press=0.300 < 門檻 0.40），所以淨係靠 press 會喺手勢未做實
        # 嘅時候就開火 = 用戶講嘅「開火唔準」。呢個條件補返呢個缺口。
        contact = metrics["joint"] <= PRESS_CONTACT_MAX
        self._press_contact = bool(contact)

        # ---- 第二條路徑：拇指食指捏合 --------------------------------------
        # 幾何上「捏合」同「手指槍拇指壓實」都係拇指尖貼近食指，但量度上
        # 可以乾淨分開：捏合係指尖對指尖（gap≈0.02、t≈2.9），手指槍係拇指
        # 側面壓近節（gap≈0.81、t≈0.5）。所以捏合唔使過 zone / clear 嗰幾關，
        # 只要「食指伸直」呢個基本形狀仲喺度（避免淨係握拳都當捏合）。
        pinch_gap = float(metrics["tip_gap"])
        self._pinch_gap = pinch_gap
        pinch_ok = index_ext and pinch_gap <= PINCH_FIRE_GAP

        gun_ok = gate and in_zone and clear
        armed = gun_ok or pinch_ok             # 姿勢合格 = 可以扣扳機
        self._armed = bool(armed)

        # trigger_progress：0.0 = 拇指張開，1.0 = 按到最實（只用嚟畫蓄力條）
        if armed:
            self._trigger_progress = _clamp01(
                (PRESS_OFF_RATIO - metrics["press"]) /
                max(1e-6, PRESS_OFF_RATIO - PRESS_ON_RATIO)
            )
        else:
            self._trigger_progress = 0.0

        # ---- 扳機行程（見 PRESS_TRAVEL_MIN 嘅長註解）------------------------
        # 追蹤近期最高 press = 拇指最張開嘅位；由嗰點跌落夠多先算「扣落去」。
        # 咁樣「拇指靠住／凌空唔郁」就算 press 已經細過門檻都唔會開火。
        press_now = float(metrics["press"])
        if (self._press_peak is None
                or press_now > self._press_peak
                or (now - self._press_peak_t) > PRESS_TRAVEL_WINDOW):
            self._press_peak = press_now
            self._press_peak_t = now
        travel = float(self._press_peak) - press_now
        self._press_travel = travel
        # 深按通道：真係壓到實就唔理行程（手一出現就按實都開得到）
        deep = press_now <= PRESS_DEEP_RATIO
        traveled = travel >= PRESS_TRAVEL_MIN

        # 按下沿只出一槍；要「放開」之後先可以再開（再加 0.2s 冷卻）。
        #
        # 姿勢門控遲滯（GATE_HOLD_S）：MediaPipe 逐幀嘅 joint 抖一兩格，就會令
        # armed 喺門檻兩邊彈（armed False → 扳機被強制放開 → 下一幀 armed True
        # 又踩 ON 門檻 = 又開一槍）。按住唔放都連發，就係咁嚟。所以 armed 跌
        # 落之後，准佢喺 GATE_HOLD_S 內仍然當合格，唔會即刻斷扳機。
        if armed:
            self._armed_since = now
            self._gate_ok_until = now + GATE_HOLD_S
        if self._trigger:
            # 已經扣住：靠 armed（連 GATE_HOLD_S 寬限）決定繼唔繼住
            still_armed = armed or (now <= self._gate_ok_until)
            # 捏住唔放 = 一直扣住（放開要 gap 升穿 PINCH_OFF_GAP，遲滯 0.14）
            if pinch_gap < PINCH_OFF_GAP:
                pressed = True
            else:
                pressed = still_armed and metrics["press"] < PRESS_OFF_RATIO
        else:
            # 新一下扳機：除咗 press 過門檻，仲要真係「由張開按落去」
            # （或者壓到夠深）。呢個就係擋住「拇指靠住／凌空」誤開火嘅關卡。
            pressed = (armed and (metrics["press"] <= PRESS_ON_RATIO or pinch_ok)
                       and (traveled or deep or pinch_ok))

        was_pressed = self._trigger
        self._trigger = pressed

        if pressed and not was_pressed and (now - self._last_fire_t) >= FIRE_COOLDOWN_S:
            self._fire_pulse = True
            self._last_fire_t = now

    # -- 分步：換彈（只認張開五指停留；上揮已改為開火，見 §0b）-------------
    def _update_reload(self, lm, palm: float, now: float) -> None:
        cooling = (now - self._last_reload_t) < RELOAD_COOLDOWN_S

        # a) 手掌向【下】揮：手腕 y 上升 ≥ RELOAD_DROP_RATIO × 手掌尺度
        #    【2026-12 改動】原本係向上揮換彈，但用戶要求「手向上抬 = 開槍」，
        #    所以呢個方向改成向【下】揮（wy > top），向上已經交咗畀
        #    _update_raise 做開火。兩者用同一個 _wrist_hist，但方向相反，
        #    所以同一下動作唔會同時觸發兩個。
        #    用比例而唔用絕對值，坐遠坐近都一樣換得到彈（見 RELOAD_DROP_RATIO）。
        wy = float(lm[WRIST].y)
        self._wrist_hist.append((now, wy))
        cutoff = now - RELOAD_WINDOW_S
        while self._wrist_hist and self._wrist_hist[0][0] < cutoff:
            self._wrist_hist.popleft()
        swung = False
        if len(self._wrist_hist) >= 3 and not cooling:
            low = min(y for _t, y in self._wrist_hist)         # 呢段時間最低位置
            drop_need = max(RELOAD_DROP_FLOOR, RELOAD_DROP_RATIO * float(palm))
            swung = (wy - low) >= drop_need

        # b) 五指齊伸張開手掌，維持 OPEN_PALM_HOLD_S
        #    【2026-12 改動】呢條路由「備用」升為【主要】換彈方式 ——
        #    因為上揮方向已經讓咗畀開火，張開手掌係唯一唔會同開火撞嘅動作。
        self._open_palm = _is_open_palm(lm, palm)
        if self._open_palm:
            if self._palm_open_since is None:
                self._palm_open_since = now
            held = now - self._palm_open_since
        else:
            self._palm_open_since = None                            # 合返手掌 = 重設
            held = 0.0
        self._reload_hold = _clamp01(held / OPEN_PALM_HOLD_S)
        palm_done = self._open_palm and held >= OPEN_PALM_HOLD_S and not cooling

        if swung or palm_done:
            self._reload_pulse = True
            self._last_reload_t = now
            self._wrist_hist.clear()                               # 一次動作 = 一次換彈
            self._palm_open_since = None                           # 要合手先可以再換彈
            self._reload_hold = 0.0

    # -- 分步：舉槍開火（手腕向上抬）----------------------------------------
    def _update_raise(self, lm, palm: float, now: float, index_ext: bool) -> None:
        """手腕向上抬 = 開槍（用戶 2026-12-10 指定嘅開火動作）。

        同 `_update_trigger` 嘅兩條路徑（手指槍 / 捏合）並列，係第三條。

        量度：`lift = 近期最低 wrist y - 現時 wrist y`
              正數 = 手腕升咗。用「近期最低點」而唔用「上一幀」，
              咁樣就算抬嘅過程中間有一兩幀抖返落去都唔會斷。

        重設（re-arm）：舉完之後手腕要回落 `RAISE_REARM_RATIO` × 之前升幅
        先准再舉。冇呢個就會「舉住唔放連發」—— 因為 lift 一直維持喺高位。
        """
        wy = float(lm[WRIST].y)
        self._raise_hist.append((now, wy))
        cutoff = now - RAISE_WINDOW_S
        while self._raise_hist and self._raise_hist[0][0] < cutoff:
            self._raise_hist.popleft()

        cooling = (now - self._last_raise_t) < RAISE_COOLDOWN_S
        lift = 0.0
        if len(self._raise_hist) >= 2:
            # y 向下遞增 → 近期 y 最大 = 手腕最低位置 = 呢下抬升嘅起點。
            low_pt = max(y for _t, y in self._raise_hist)
            lift = low_pt - wy                                # 正數 = 高過起點
        self._raise_lift = lift

        need = max(RAISE_LIFT_FLOOR, RAISE_LIFT_RATIO * float(palm))
        lifted = lift >= need

        # 姿勢門控：食指要伸直（見 RAISE_NEED_INDEX_EXT 註解）
        shaped = bool(index_ext) or not RAISE_NEED_INDEX_EXT

        if self._raise_armed:
            # 已舉起：要回落夠多先准再舉（一次性，見上面 re-arm 註解）
            if lift <= need * (1.0 - RAISE_REARM_RATIO):
                self._raise_armed = False
                self._raise_hist.clear()          # 清走舊谷底，下次由新位置重算
        else:
            if shaped and lifted and not cooling:
                self._raise_armed = True
                self._fire_pulse = True
                self._last_raise_t = now
                # 唔清 _raise_hist：留住個谷底，令 lift 繼續顯示（HUD 睇得到），
                # 但 armed=True 會擋住連發，直到 wrist 回落為止。

    def _make_state(self, now: float, *, visible: bool) -> dict:
        ax, ay = self._aim if self._aim is not None else (0.5, 0.5)
        return {
            "aim_x": float(_clamp01(ax)),
            "aim_y": float(_clamp01(ay)),
            "fire": bool(self._fire_pulse),
            "reload": bool(self._reload_pulse),
            "visible": bool(visible),
            "trigger": bool(self._trigger),
            "trigger_progress": float(_clamp01(self._trigger_progress)),
            "grace": bool(self._grace),
            "open_palm": bool(self._open_palm),
            "reload_hold": float(_clamp01(self._reload_hold)),
            "palm": float(self._palm),
            "armed": bool(self._armed),
            "aspect": float(self._aspect_used),
            # 以下幾個係 hand_control 自己計出嚟嘅原始量度（已 aspect 修正 + 3D）。
            # 外部分析（fire_test / 調參工具）應該直接讀呢啲，唔好自己再算一次
            # —— 重算好容易同內部實作漂移（舊版 fire_test 就係咁樣）。
            "press": float(self._press),
            "press_t": float(self._press_t),
            "press_joint": float(self._press_joint),
            "press_gap": float(self._press_gap),
            "pinch_gap": float(self._pinch_gap),
            "raise_lift": float(self._raise_lift),
            "raise_armed": bool(self._raise_armed),
            "index_ext": bool(self._index_ext),
            "curled": int(self._curled),
            "handedness": self._handedness if visible else "",
            "landmarks": list(self._landmarks) if visible else [],
        }

    # -- 重設（例如一局完咗）-------------------------------------------------
    def reset(self) -> None:
        self._aim = None
        self._aim_raw = None
        self._aim_raw_prev = None
        self._aim_speed = 0.0
        self._trigger = False
        self._trigger_progress = 0.0
        self._wrist_hist.clear()
        self._fire_pulse = False
        self._reload_pulse = False
        self._palm_open_since = None
        self._reload_hold = 0.0
        self._open_palm = False
        self._last_seen_t = None
        self._grace = False
        self._palm = PALM_MIN
        self._last_t = None
        self._landmarks = []
        self._handedness = ""
        self._visible = False
        self._armed_since = -1e9
        self._gate_ok_until = -1e9
        self._index_ext = False
        self._curled = 0
        self._pinch_gap = 9.9
        self._press_smooth = None
        self._press_peak = None
        self._press_peak_t = -1e9
        self._press_travel = 0.0
        self._press_contact = False
        self._raise_hist.clear()
        self._raise_lift = 0.0
        self._raise_armed = False
        self._last_raise_t = -1e9

    # -- 像素座標（畀 main.py 直接畫 / 做 hit-test 用）------------------------
    def screen_pos(self, state: dict, w: int, h: int, origin=(0, 0)):
        """把 state 嘅 aim_x / aim_y 換成畫面像素 (px, py)。

        origin 可以係 (ofx, ofy) 或者 (ofx, ofy, dw, dh)，主流程若將鏡頭畫面
        縮細 / 加黑邊再畫，就傳埋實際顯示區尺寸，準星先會對得正。
        """
        try:
            st = state if isinstance(state, dict) else {}
            ax = _clamp01(float(st.get("aim_x", 0.5)))
            ay = _clamp01(float(st.get("aim_y", 0.5)))
            if origin and len(origin) >= 4:
                ofx, ofy, dw, dh = (float(origin[0]), float(origin[1]),
                                    float(origin[2]), float(origin[3]))
            elif origin and len(origin) >= 2:
                ofx, ofy = float(origin[0]), float(origin[1])
                dw, dh = float(w) - ofx, float(h) - ofy
            else:
                ofx, ofy, dw, dh = 0.0, 0.0, float(w), float(h)
            return int(round(ofx + ax * dw)), int(round(ofy + ay * dh))
        except Exception:
            return int(w) // 2, int(h) // 2

    def _font_obj(self, size: int):
        """建立 / 快取某個字級嘅字型；冇 pygame 或者冇字型就回 None。"""
        try:
            import pygame
            if not pygame.font.get_init():
                pygame.font.init()
            if self._font is None or self._font_size != size:
                self._font = pygame.font.SysFont("consolas,monospace", max(9, size),
                                                 bold=True)
                self._font_size = size
            return self._font
        except Exception:
            return None

    def render(self, state: dict, w: int, h: int):
        """唔要 surface：回傳一段人眼睇得明嘅狀態文字（HUD / log 用）。"""
        st = state if isinstance(state, dict) else {}
        prog = float(st.get("trigger_progress", 0.0))
        return (f"aim {float(st.get('aim_x', 0.5)):.3f},{float(st.get('aim_y', 0.5)):.3f}"
                f"  {'HAND' if st.get('visible') else 'no hand'}"
                f"  trig {prog:.2f}"
                f"{'  FIRE' if st.get('fire') else ''}"
                f"{'  RELOAD' if st.get('reload') else ''}")

    # -- debug / HUD 疊層 ----------------------------------------------------
    def draw(self, pygame_surface, state, w, h, show_skeleton: bool = False) -> None:
        """喺 pygame surface 畫戰術 AR 準星（＋可選手骨架、FIRE / RELOAD 文字）。

        預設唔畫綠色手骨架（會遮住遊戲畫面），只有 show_skeleton=True 先畫。

        純繪圖：任何問題（pygame 冇 init、字型冇、surface 唔啱、state 爛）都
        靜靜食掉，絕對唔可以拖死 main loop。
        """
        try:
            import pygame
        except Exception:
            return

        try:
            if pygame_surface is None:
                return
            w = int(w) or 1
            h = int(h) or 1
            st = state if isinstance(state, dict) else {}

            visible = bool(st.get("visible", False))
            firing = bool(st.get("fire", False))
            reloading = bool(st.get("reload", False))
            grace = bool(st.get("grace", False))
            try:
                prog = _clamp01(float(st.get("trigger_progress", 0.0)))
            except Exception:
                prog = 0.0
            try:
                hold = _clamp01(float(st.get("reload_hold", 0.0)))
            except Exception:
                hold = 0.0
            try:
                ax = _clamp01(float(st.get("aim_x", 0.5)))
                ay = _clamp01(float(st.get("aim_y", 0.5)))
            except Exception:
                ax = ay = 0.5
            cx, cy = int(ax * w), int(ay * h)

            # 準星尺度：跟畫面大細縮放，1080p 都唔會變螞蟻
            scale = max(0.55, min(2.2, h / 720.0))

            # 顏色：綠（待機）→ 橙（蓄力）→ 紅（開火）
            if firing:
                col = (255, 66, 66)
            elif not visible:
                col = (128, 128, 132)
            elif grace:
                col = (150, 210, 190)                       # 寬限區：淡化
            elif prog > 0.65:
                col = (255, 148, 46)                        # 臨近開火：橙
            elif prog > 0.25:
                col = (206, 226, 110)                       # 蓄力中
            else:
                col = (110, 255, 150)                       # 待機：綠

            # 1) （可選）手骨架 —— 只有 debug 才開
            lm = st.get("landmarks") or self._landmarks
            if show_skeleton and visible and len(lm) >= 21:
                bone = (90, 235, 130)
                joint = (255, 250, 200)
                for a, b in _HAND_CONNECTIONS:
                    pa, pb = lm[a], lm[b]
                    pygame.draw.line(
                        pygame_surface, bone,
                        (int(pa[0] * w), int(pa[1] * h)),
                        (int(pb[0] * w), int(pb[1] * h)), 2)
                for i, p in enumerate(lm):
                    rad = 5 if i in (WRIST, THUMB_TIP, INDEX_PIP, INDEX_TIP) else 3
                    c = (255, 90, 60) if i == INDEX_TIP else joint
                    pygame.draw.circle(pygame_surface, c,
                                       (int(p[0] * w), int(p[1] * h)), rad, 1)
                # 拇指尖 <-> 食指 PIP：扣扳機嘅「測距線」
                pygame.draw.line(
                    pygame_surface, (255, 140, 0) if not firing else (255, 60, 60),
                    (int(lm[THUMB_TIP][0] * w), int(lm[THUMB_TIP][1] * h)),
                    (int(lm[INDEX_PIP][0] * w), int(lm[INDEX_PIP][1] * h)), 1)

            # 2) 外圈圓環（開火時收窄，蓄力時微微縮）
            r_out = int((16.0 + 4.0 * prog) * scale)
            if firing:
                r_out = int(12.0 * scale)
            pygame.draw.circle(pygame_surface, col, (cx, cy), r_out,
                               max(1, int(2 * scale)))

            # 3) 中心點
            rdot = max(1, int((2.0 + 2.0 * prog) * scale))
            pygame.draw.circle(pygame_surface, col, (cx, cy), rdot)

            # 4) 蓄力弧形條：由 12 點鐘方向順時針掃，長度 = trigger_progress
            #    用折線自己砌（pygame.draw.arc 線寬粗時會斷開／起角），順便加
            #    一層淡淡嘅「預載刻度」，等玩家知道仲差幾多。
            if prog > 0.02:
                arc_r = float(r_out + 6.0 * scale)
                arc_w = max(2, int(3 * scale))
                steps = max(8, int(48 * prog))
                pts = []
                for k in range(steps + 1):
                    a = math.pi / 2.0 - (2.0 * math.pi * prog) * (k / steps)
                    pts.append((cx + arc_r * math.cos(a),
                                cy - arc_r * math.sin(a)))
                if len(pts) >= 2:
                    pygame.draw.lines(pygame_surface, col, False, pts, arc_w)
                tip_x = pts[-1][0] if pts else cx
                tip_y = pts[-1][1] if pts else cy
                pygame.draw.circle(pygame_surface, col,
                                   (int(tip_x), int(tip_y)),
                                   max(2, int(3 * scale)))

            # 5) 四段準星臂（斷手 = 張開虛位大，代表「冇追蹤」）
            if firing:
                gap, arm = 6 * scale, 14 * scale
            elif not visible:
                gap, arm = 15 * scale, 9 * scale
            else:
                gap = (8.0 + 4.0 * (1.0 - prog)) * scale    # 蓄力越多，臂越貼近中心
                arm = 11 * scale
            gap_i, arm_i = int(gap), int(arm)
            lw = max(1, int(2 * scale))
            pygame.draw.line(pygame_surface, col, (cx - gap_i - arm_i, cy),
                             (cx - gap_i, cy), lw)
            pygame.draw.line(pygame_surface, col, (cx + gap_i, cy),
                             (cx + gap_i + arm_i, cy), lw)
            pygame.draw.line(pygame_surface, col, (cx, cy - gap_i - arm_i),
                             (cx, cy - gap_i), lw)
            pygame.draw.line(pygame_surface, col, (cx, cy + gap_i),
                             (cx, cy + gap_i + arm_i), lw)

            # 6) 開火：外圈紅閃一環
            if firing:
                pygame.draw.circle(pygame_surface, (255, 66, 66), (cx, cy),
                                   int(24 * scale), max(1, int(2 * scale)))

            # 7) 文字
            font = self._get_font(visible, h)
            lines = []
            if not visible:
                lines.append(("NO HAND", (170, 170, 170)))
            elif grace:
                lines.append(("TRACKING", (150, 210, 190)))
            if firing:
                lines.append(("FIRE", (255, 66, 66)))
            if reloading:
                lines.append(("RELOAD", (255, 210, 60)))
            elif hold > 0.02:
                lines.append((f"RELOAD {int(hold * 100):3d}%", (255, 210, 60)))
            if font is not None:
                y = max(6, int(h * 0.02))
                for text, c in lines:
                    surf = font.render(text, True, c)
                    pygame_surface.blit(surf, (max(6, cx - surf.get_width() // 2), y))
                    y += surf.get_height() + 2
        except Exception:
            return

    def _get_font(self, visible: bool, h: int):
        """懶建立 pygame 字型；失敗回 None（draw() 就只畫圖唔畫字）。"""
        want = max(14, int(h * 0.028))
        if self._font is not None and self._font_size == want:
            return self._font
        try:
            import pygame
            if not pygame.font.get_init():
                pygame.font.init()
            self._font = pygame.font.SysFont("consolas,monospace", want, bold=True)
            self._font_size = want
            return self._font
        except Exception:
            return None


# ---------------------------------------------------------------------------
# 內建自檢（唔開 webcam、唔開視窗）
# ---------------------------------------------------------------------------

class _StubLandmarker:
    """假 landmarker：畀自檢用，餵乜嘢手就回乜嘢（唔跑 MediaPipe）。

    factory 回傳嘅點已經係 normalized 座標（同真 landmarker 一樣）。自檢嘅
    示範手係喺「aspect = 1.0」嘅空間砌（x / y 同一把尺），所以
    `_offline_controller()` 亦會將 controller 嘅 aspect 設成 1.0，兩邊對齊。
    想驗 aspect 不變性，就自己用 `_to_norm()` + 指定 aspect 砌 controller。
    """

    def __init__(self, landmarks_factory):
        self._factory = landmarks_factory
        self.calls = 0
        self.ts = []

    def detect_for_video(self, image, timestamp_ms):
        self.calls += 1
        self.ts.append(timestamp_ms)
        pts = self._factory()
        hands = []
        if pts is not None:
            hands = [type("P", (), {"x": float(x), "y": float(y), "z": 0.0})()
                     for x, y in pts]

        class _Cat:
            category_name = "Right"

        class _Result:
            hand_landmarks = [hands] if hands else []
            handedness = [[_Cat()]] if hands else []

        return _Result()

    def close(self):
        pass


def _demo_hand(*, closed: bool = False, wrist_y: float = 0.90, tip_x: float = 0.38,
               tip_y: float = 0.32, scale: float = 1.0,
               open_palm: bool = False, press: float | None = None):
    """砌一隻合理解剖嘅 21 點手（食指指住左上，拇指橫向壓向食指近節）。

    closed=True    -> 拇指按到最實（等於 press=1.0）
    press          -> 0.0 = 拇指張開（只瞄準），1.0 = 完全按落食指側邊
    open_palm=True -> 四指伸直 + 拇指張開 = 「換彈」備用動作
    scale          -> 手整體放大 / 縮細（模擬手遠離鏡頭），比例要保持不變
    """
    if press is None:
        press = 1.0 if closed else 0.0
    press = _clamp01(float(press))
    s = max(1e-3, float(scale))
    WY = 0.90                                   # 標準姿態手腕 y

    def dot(a, b, n, t):                        # 由 a 插值到 b（標準姿態）
        return (a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n)

    std = [(0.0, 0.0)] * 21                     # 先砌標準姿態，最後一次過變換
    std[WRIST] = (0.50, WY)

    # 食指（伸直）：MCP 5 -> TIP 8
    mcp = (0.46, WY - 0.30)
    std[5] = mcp
    tip = (float(tip_x), float(tip_y))
    std[6] = dot(mcp, tip, 3, 1)                # PIP
    std[7] = dot(mcp, tip, 3, 2)                # DIP
    std[8] = tip                                # TIP

    # 中指 9..12 / 無名指 13..16 / 尾指 17..20
    for base, dx, dy in ((9, 0.05, 0.30), (13, 0.10, 0.28), (17, 0.14, 0.24)):
        root = (mcp[0] + dx, WY - dy)
        std[base] = root
        if open_palm:                           # 伸直：指尖一路離開手腕
            for k in (1, 2, 3):
                std[base + k] = (root[0] + 0.006 * k, root[1] - 0.07 * k)
        else:                                   # 收埋：指尖屈向掌心
            for k in (1, 2, 3):
                std[base + k] = (root[0] + 0.01 * k, root[1] + 0.03 * k)

    # 拇指 1..4
    cmc = (0.56, WY - 0.10)
    std[1] = cmc
    if open_palm:                               # 拇指張開到外側
        thumb_tip = (cmc[0] + 0.13, cmc[1] - 0.16)
    else:
        # 「按落」點 = 食指近節(5→6) 中段嘅正側面 —— 呢個就係扳機位。
        # 拇指由「側面離開 ~0.18 個手掌」慢慢橫向壓過去（垂直按壓，唔係插向 PIP：
        # 插向 PIP／指尖係捏合，唔應該開火）。
        mid = ((std[5][0] + std[6][0]) * 0.5, (std[5][1] + std[6][1]) * 0.5)
        vx, vy = std[6][0] - std[5][0], std[6][1] - std[5][1]
        seg = max(1e-6, math.hypot(vx, vy))
        side = (vy / seg, -vx / seg)            # 5→6 嘅單位法線（指向食指右側）
        rest_gap = 0.18                         # 拇指休息時離近節幾遠（× 手掌尺度）
        press_gap = 0.012                       # 按到最實時幾乎貼住近節側面
        gap = rest_gap + (press_gap - rest_gap) * press
        thumb_tip = (mid[0] + side[0] * gap, mid[1] + side[1] * gap)
    std[4] = thumb_tip
    std[2] = dot(cmc, thumb_tip, 3, 1)
    std[3] = dot(cmc, thumb_tip, 3, 2)

    # 最後一次過：縮放（以手腕為中心）+ 平移到 wrist_y
    out = []
    for x, y in std:
        out.append((0.50 + ((x - 0.50) * s),
                    wrist_y + ((y - WY) * s)))
    return out


def _blank_frame(w: int = 640, h: int = 480) -> np.ndarray:
    return np.full((h, w, 3), 40, dtype=np.uint8)


def _offline_controller(factory) -> "HandController":
    """唔載入真模型，砌一個接咗假 landmarker 嘅 HandController（自檢用）。

    直接抄 __init__ 嘅欄位初始值，避免載入 MediaPipe 模型（要 5 秒 + 需要網絡）。
    """
    hc = HandController.__new__(HandController)
    hc.num_hands = 1
    hc.alpha = AIM_ALPHA
    hc.mirror = False
    #: 示範手（_demo_hand）係喺 aspect=1.0 嘅空間砌，所以 controller 亦用
    #: 1.0，兩邊尺度對齊。真實鏡頭由 main.py 傳 WIDTH/HEIGHT（16:9）。
    hc.aspect = 1.0
    hc._landmarker = _StubLandmarker(factory)

    hc._aim = None
    hc._aim_raw = None
    hc._aim_raw_prev = None
    hc._aim_speed = 0.0

    hc._trigger = False
    hc._trigger_progress = 0.0
    hc._last_fire_t = -1e9
    hc._fire_pulse = False
    hc._press = 1.0
    hc._press_t = -1.0
    hc._press_joint = 0.0
    hc._press_gap = 0.0
    hc._armed = False
    hc._index_ext = False
    hc._curled = 0
    hc._press_smooth = None
    hc._press_peak = None
    hc._press_peak_t = -1e9
    hc._press_travel = 0.0
    hc._press_contact = False
    hc._armed_since = -1e9
    hc._gate_ok_until = -1e9

    hc._wrist_hist = deque(maxlen=64)
    hc._last_reload_t = -1e9
    hc._reload_pulse = False
    hc._palm_open_since = None
    hc._reload_hold = 0.0
    hc._open_palm = False

    # 舉槍開火（同 __init__ 保持同步 —— 呢個係手抄清單，漏一個就 AttributeError）
    hc._raise_hist = deque(maxlen=64)
    hc._last_raise_t = -1e9
    hc._raise_lift = 0.0
    hc._raise_armed = False

    hc._last_seen_t = None
    hc._grace = False

    hc._last_ts_ms = 0
    hc._last_t = None

    hc._landmarks = []
    hc._handedness = ""
    hc._visible = False
    hc._palm = PALM_MIN
    hc._aspect_used = hc.aspect or DEFAULT_ASPECT

    hc._font = None
    hc._font_size = 0
    return hc


def _utf8_console() -> None:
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


def _fmt(state: dict) -> str:
    return (f"aim=({state['aim_x']:.3f},{state['aim_y']:.3f}) "
            f"fire={state['fire']:<5} reload={state['reload']:<5} "
            f"visible={state['visible']:<5} trig={state.get('trigger')!s:<5} "
            f"prog={state.get('trigger_progress', 0.0):.2f}")


def _selfcheck_gestures() -> bool:
    """用手勢腳本餵 process()，確認 dict 同動作一致。"""
    print("=" * 72)
    print(" 1) 手勢腳本自檢（假 landmarker，唔使鏡頭）")
    print("=" * 72)

    mode = {"closed": False, "wrist": 0.90, "tip": (0.38, 0.32), "none": False,
            "scale": 1.0, "press": None, "open_palm": False}

    def factory():
        if mode["none"]:
            return None
        press = mode["press"]
        if press is None:
            press = 1.0 if mode["closed"] else 0.0
        return _demo_hand(wrist_y=mode["wrist"],
                          tip_x=mode["tip"][0], tip_y=mode["tip"][1],
                          scale=mode["scale"], press=press,
                          open_palm=mode["open_palm"])

    hc = _offline_controller(factory)

    frame = _blank_frame()
    t = 100.0
    ok = True

    def step(dt=1 / 30, expect=None, note=""):
        nonlocal t, ok
        t += dt
        s = hc.process(frame, t_now=t)
        got = _fmt(s)
        mark = ""
        if expect:
            bad = [k for k, v in expect.items() if s[k] != v]
            if bad:
                ok = False
                mark = f"   <-- 唔啱: {bad}"
        print(f"   t={t:7.3f}s  {note:22s} {got}{mark}")
        return s

    # 1. 舉起手指槍：瞄準要跟食指指尖，唔可以開火
    mode["none"] = False
    s = step(note="舉手指槍（拇指張開）", expect={"visible": True, "fire": False})
    # 2. 食指慢慢移右：平滑要跟，但唔可以一步跳到底
    mode["tip"] = (0.62, 0.30)
    s = step(note="食指移右", expect={"visible": True, "fire": False})
    if abs(s["aim_x"] - _comfort_map(0.62)) < 1e-6 or s["aim_x"] <= _comfort_map(0.38):
        ok = False
        print("      <-- 平滑冇生效（唔應該一步跳到目標）")
    for _ in range(18):                                     # 收斂
        step(1 / 30, note="…繼續瞄準")
    want = _comfort_map(0.62)
    if abs(hc._aim[0] - want) > 0.02:
        ok = False
        print(f"      <-- 平滑收斂唔到 {want:.3f}（實得 {hc._aim[0]:.3f}）")

    # 3. 扣扳機：fire 只出一個脈衝
    mode["closed"] = True
    s = step(note="拇指扣落 PIP", expect={"fire": True, "visible": True})
    s2 = step(note="繼續扣住", expect={"fire": False})
    if not s["trigger"] or not s2["trigger"]:
        ok = False
        print("      <-- trigger 應該保持按住")
    # 4. 0.1s 內放開再扣：debounce 要壓住
    mode["closed"] = False
    step(0.05, note="快速放開")
    mode["closed"] = True
    s = step(0.05, note="0.1s 內再扣（要擋）", expect={"fire": False})
    # 5. 過咗 0.2s 再扣：要出火
    #    注意：press 有 EMA 平滑（PRESS_SMOOTH_ALPHA=0.7），放手一格只會把
    #    press 由 0.04 拉返到 0.43，未夠 0.54（OFF）→ 真手放手會連續幾格，
    #    所以呢度要餵 3 格（≈0.1s）令扳機真正斷開，否則測唔到上升沿。
    mode["closed"] = False
    for _ in range(3):
        step(1 / 30, note="再放開")
    step(0.20, note="等冷卻")
    mode["closed"] = True
    s = step(1 / 30, note="隔夠 0.2s 再扣", expect={"fire": True})

    # 6. 比例扳機：同一個比例之下，手遠離鏡頭（scale 0.45）都要扣得到
    mode["closed"] = False
    mode["scale"] = 1.0
    mode["none"] = True
    step(0.30, note="手離開")
    mode["none"] = False
    mode["scale"] = 0.45                                    # 手縮到細一截
    mode["closed"] = True
    s = step(note="遠距離手指槍扣扳機", expect={"fire": True, "visible": True})
    if not s.get("trigger"):
        ok = False
        print("      <-- 比例扳機失效（遠距離扣唔到）")
    else:
        print(f"      -> 手縮到 0.45 倍仍然開火（ratio 已歸一化）")
    mode["closed"] = False
    for _ in range(3):                                      # 放手要幾格（EMA）
        step(1 / 30, note="放開")
    mode["scale"] = 1.0
    mode["tip"] = (0.38, 0.32)                              # 手指返去中央，方便測比例

    # 7. trigger_progress / 遲滯
    #    _demo_hand 嘅 press 參數唔等於量到嘅 press：param 0.232 -> 量到 0.4698，
    #    啱啱好喺 ON(0.40) 同 OFF(0.54) 之間 = 真正嘅「半扣」。
    mode["press"] = 0.232
    s = step(0.3, note="半扣（量到 press≈0.47）")
    mid = s["trigger_progress"]
    if not (0.15 < mid < 0.95):
        ok = False
        print(f"      <-- trigger_progress 半扣唔合理：{mid:.2f}")
    else:
        print(f"      -> trigger_progress 半扣 = {mid:.2f}")
    if s["trigger"]:
        ok = False
        print("      <-- 半扣未過 ON 門檻就當扣咗扳機")
    mode["press"] = 1.0
    s = step(0.3, note="扣實（量到 press≈0.04）", expect={"trigger": True, "fire": True})
    if s["trigger_progress"] < 0.95:
        ok = False
        print(f"      <-- 扣實時 trigger_progress 應該接近 1：{s['trigger_progress']:.2f}")
    # 遲滯：回彈到 OFF 之前，trigger 要仍然按住
    mode["press"] = 0.232
    s = step(0.1, note="回彈到半扣（遲滯區）")
    if not s["trigger"]:
        ok = False
        print("      <-- 遲滯失效（未過 OFF 就放開咗扳機）")
    else:
        print("      -> 遲滯保持：回彈到半扣仍然扣住")
    mode["press"] = 0.0
    rel = []
    for _ in range(3):
        rel.append(step(1 / 30, note="完全放開"))
    # press 有 EMA 平滑，放手之後第一格 press 仲喺 0.53 附近（未過 OFF）→
    # 扳機要 2 格（≈67ms）先真正斷開。呢個係刻意嘅：真手放手都係連續幾格。
    s = rel[-1]
    if s["trigger"] or s["fire"]:
        ok = False
        print(f"      <-- 放手 3 格後扳機未斷（trig={s['trigger']} fire={s['fire']}）")
    else:
        n = next(i for i, r in enumerate(rel) if not r["trigger"]) + 1
        print(f"      -> 放手 {n} 格（≈{n * 33}ms）後扳機斷開")

    # 8. 【2026-12 改動】手掌【向上】抬 = 開火（唔再係換彈）
    #    用戶指定：「我隻手指向上抬嘅開槍動作」。舊版測試 8 係「上揮 → reload」，
    #    而家係「上抬 → fire」，換彈交咗畀測試 10（張開手掌）。
    mode["press"] = 0.0
    mode["wrist"] = 0.90
    step(0.10, note="準備舉槍")
    fired_raise = False
    lift_at = 0.0
    for i in range(6):
        mode["wrist"] = 0.90 - 0.033 * (i + 1)     # 手腕向上升
        s = step(1 / 30, note=f"手腕上抬 第{i + 1}格")
        if s["fire"]:
            fired_raise = True
            lift_at = mode["wrist"]
    if not fired_raise:
        ok = False
        print(f"      <-- 手腕上抬冇觸發開火（lift={s.get('raise_lift', 0.0):.3f}）")
    else:
        print(f"      -> 上抬開火觸發（wrist y 升到 {lift_at:.3f}，"
              f"lift={s.get('raise_lift', 0.0):.3f}）")

    # 9. 【2026-12 改動】舉住唔放唔可以連發
    mode["wrist"] = 0.70
    s = step(0.30, note="舉住唔放")
    if s["fire"]:
        ok = False
        print("      <-- 舉住唔放仍然連發（_raise_armed 重設條件失效）")
    else:
        print("      -> 舉住唔放冇連發（一次性，正確）")

    # 10. 換彈備用動作：五指齊伸維持 0.25s
    mode["wrist"] = 0.90
    step(0.5, note="等 cooldown 過")
    mode["open_palm"] = True
    got_hold = False
    fired_palm = False
    for i in range(12):                                     # 12 格 × 1/30 ≈ 0.40s
        s = step(1 / 30, note=f"張開手掌 第{i + 1}格")
        got_hold = got_hold or s["open_palm"]
        if s["reload"]:
            fired_palm = True
            print(f"      -> 張開手掌 reload 觸發（hold {s['reload_hold']:.2f}）")
            break
    if not got_hold or not fired_palm:
        ok = False
        print(f"      <-- 張開手掌冇換彈（open_palm={got_hold}, reload={fired_palm}）")
    mode["open_palm"] = False
    # 合返手掌之後，短時間內唔可以再換彈（0.6s cooldown）
    mode["open_palm"] = True
    s = step(1 / 30, note="即刻再張開（要擋）", expect={"reload": False})
    mode["open_palm"] = False

    # 11. 短暫失蹤寬限：甩手 0.06s 內 aim / trigger 要保留
    mode["wrist"] = 0.90
    mode["press"] = 1.0
    step(0.3, note="扣住扳機")
    aim_before = hc._aim
    mode["none"] = True
    s = step(0.05, note="甩手 0.05s（寬限期內）")
    if not s["visible"] or not s["grace"]:
        ok = False
        print(f"      <-- 寬限期失效（visible={s['visible']}, grace={s.get('grace')}）")
    else:
        print("      -> 寬限期內仍然 visible=True、grace=True")
    if abs(s["aim_x"] - aim_before[0]) > 1e-9:
        ok = False
        print("      <-- 寬限期內 aim 唔應該變")
    # 過咗 0.12s 就真正斷手
    mode["wrist"] = 0.90
    s = step(0.15, note="繼續甩手 0.15s", expect={"visible": False, "fire": False,
                                                 "reload": False})
    if abs(s["aim_x"] - aim_before[0]) > 1e-9:
        ok = False
        print("      <-- 斷手時 aim 應該保留最後位置（唔好跳走）")
    mode["none"] = False

    # 12. 爛 frame 唔可以爆（None / 空 array / 灰階）
    for bad in (None, np.zeros((0, 0, 3), np.uint8),
                np.full((120, 160), 30, np.uint8)):
        try:
            s = hc.process(bad, t_now=t + 0.1)
            if set(s) < {"aim_x", "aim_y", "fire", "reload", "visible",
                         "trigger_progress"}:
                ok = False
                print(f"      <-- 回傳 dict 唔齊 key: {sorted(s)}")
        except Exception as exc:                            # noqa: BLE001
            ok = False
            print(f"      <-- 爛 frame 爆咗 ({type(bad).__name__}): "
                  f"{type(exc).__name__}: {exc}")

    # 13. 舒適區映射：鏡頭正中依然正中，舒適區邊界要去到畫面角落
    if abs(_comfort_map(0.5) - 0.5) > 1e-9:
        ok = False
        print(f"      <-- 舒適區映射破壞咗中心（{_comfort_map(0.5):.3f}）")
    if abs(_comfort_map(COMFORT_LO) - 0.0) > 1e-9 or abs(_comfort_map(COMFORT_HI) - 1.0) > 1e-9:
        ok = False
        print("      <-- 舒適區邊界冇映射到 0 / 1")
    if not (_comfort_map(0.60) > 0.60 and _comfort_map(0.40) < 0.40):
        ok = False
        print("      <-- 舒適區冇放大（0.60 應該 > 0.60）")
    if _comfort_map(0.0) != 0.0 or _comfort_map(1.0) != 1.0:
        ok = False
        print("      <-- 舒適區映射冇 clamp")
    print("      -> 舒適區映射 OK（中心不動、邊界放大、超範圍 clamp）")

    # 14. mirror=True：食指喺畫面左邊，要瞄向左邊（x 反轉）
    hc4 = _offline_controller(
        lambda: _demo_hand(closed=False, tip_x=0.20, tip_y=0.40))
    hc4.mirror = True
    s = hc4.process(_blank_frame(), t_now=200.0)
    want = _comfort_map(1.0 - 0.20)
    if abs(s["aim_x"] - want) > 1e-6:
        ok = False
        print(f"      <-- mirror=True 冇反轉 x（aim_x={s['aim_x']:.3f}，"
              f"預期 {want:.3f}）")
    else:
        print(f"      -> mirror=True 正確反轉 x（0.20 -> {want:.3f}）")
    hc4._landmarker = None

    # 15. reset()：aim / 脈衝 / 新欄位全部歸零
    hc.reset()
    st = hc._make_state(0.0, visible=False)
    if (st["visible"] or st["fire"] or st["reload"] or hc._aim is not None
            or st["trigger"] or st["trigger_progress"] != 0.0
            or st["grace"] or st["open_palm"] or st["reload_hold"] != 0.0):
        ok = False
        print(f"      <-- reset() 之後仲有殘留: {st}")
    else:
        print("      -> reset() 清乾淨（含 trigger_progress / grace / open_palm）")

    # 16. aspect 不變性：同一個物理手勢，喺 4:3 / 16:10 / 16:9 鏡頭之下
    #     量到嘅 press 比例必須一樣。呢個就係修復前嘅 bug：舊版直接喺
    #     normalized 空間量距離，16:9 之下半扣 press=0.55 只有 0.260，
    #     剛剛好踩中 ON 門檻 → 半扣都開火。
    print("\n   -- aspect 不變性（同一隻手，唔同鏡頭闊高比）--")
    # `_demo_hand(press=...)` 嘅參數唔等於量到嘅 press：param 0.232 -> 量到
    # 0.4698（喺 ON 0.40 同 OFF 0.54 之間）。用呢個深度做「半扣」探針，
    # 兩邊都有約 0.07 / 0.07 嘅餘量，唔會因為 aspect 而踩界。
    probe_press = 0.232                      # 半扣：修復前 16:9 會誤開火
    baseline_ratio = None
    for aspect in (4 / 3.0, 16 / 10.0, 16 / 9.0, 21 / 9.0):
        phys = _demo_hand(press=probe_press)
        norm = _to_norm(phys, aspect)        # 模擬真鏡頭出嘅 normalized 座標
        hc_a = _offline_controller(lambda p=norm: p)
        hc_a.aspect = aspect                 # 明確指定，唔靠 frame 尺寸
        st_a = hc_a.process(_blank_frame(), t_now=300.0)
        ratio = float(st_a["press"])
        if baseline_ratio is None:
            baseline_ratio = ratio
        drift = abs(ratio - baseline_ratio)
        good = drift <= 0.02
        print(f"      aspect {aspect:.3f}: press={ratio:.3f}  "
              f"（漂移 {drift:+.3f}）{'OK' if good else '  <-- 漂移超標'}")
        if not good:
            ok = False
        if st_a["fire"]:
            ok = False
            print(f"      <-- aspect {aspect:.3f} 半扣竟然開火（應該擋住）")
        hc_a._landmarker = None
    # 同一個 aspect 之下「扣實」一定要開得到火（同時驗證唔係一律擋死）
    for aspect in (4 / 3.0, 16 / 9.0):
        phys = _demo_hand(press=1.0)
        norm = _to_norm(phys, aspect)
        hc_b = _offline_controller(lambda p=norm: p)
        hc_b.aspect = aspect
        st_b = hc_b.process(_blank_frame(), t_now=320.0)
        if not st_b["fire"]:
            ok = False
            print(f"      <-- aspect {aspect:.3f} 扣實竟然開唔到火")
        else:
            print(f"      aspect {aspect:.3f}: 扣實正常開火")
        hc_b._landmarker = None

    # 17. 姿勢門控遲滯：食指一幀抖到「唔夠直」唔可以令按住嘅扳機斷開再開火
    print("\n   -- 姿勢門控遲滯（防按住連發）--")
    jitter_mode = ["ok"]                     # 用 list 做可變容器（closure 共享）

    def jitter_factory():
        # 第 3 幀模擬 MediaPipe 抖動：食指短咗少少（未夠直）
        if jitter_mode[0] == "weak":
            return _demo_hand(press=1.0, tip_y=0.62, tip_x=0.42)
        return _demo_hand(press=1.0)

    hc_j = _offline_controller(jitter_factory)
    tj = 400.0
    fires = 0
    sj = None
    for i in range(14):
        jitter_mode[0] = "weak" if i == 3 else "ok"
        tj += 1 / 30.0
        sj = hc_j.process(_blank_frame(), t_now=tj)
        if sj["fire"]:
            fires += 1
    held_at_end = bool(sj["trigger"]) if sj else False
    if fires == 1 and held_at_end:
        print(f"      -> 抖一幀之後仍然按住，全段只出 {fires} 槍（正確）")
    else:
        ok = False
        print(f"      <-- 抖一幀就變成 {fires} 槍、trigger={held_at_end}"
              f"（應該 1 槍 + 仍然按住）")
    hc_j._landmarker = None

    # 18. 換彈上揮門檻唔可以距離依賴
    #     舊版寫死「手腕 y 跌 0.15 個畫面高度」。手細（坐遠）嗰陣 0.15 等於
    #     手掌高度嘅 47% —— 幾乎要整隻手掃過半個畫面先換到彈；坐近就只需 16%
    #     —— 手一郁就誤換彈。同 dodge 舊版 raw_dy 係一模一樣嘅 bug。
    print("\n   -- 換彈上揮門檻：唔可以距離依賴 --")
    seen = []
    for s in (0.60, 1.00, 1.55):
        hand = _demo_hand(closed=False, scale=s)
        span = abs(max(y for _x, y in hand) - min(y for _x, y in hand))
        from types import SimpleNamespace as _NS
        lm = [_NS(x=x, y=y, z=0.0) for x, y in hand]
        palm = _palm_scale(_to_metric(lm, 16 / 9.0))
        need = max(RELOAD_DROP_FLOOR, RELOAD_DROP_RATIO * float(palm))
        seen.append(100.0 * need / span)
        print(f"      scale={s:.2f}  門檻 = 手掌跨度嘅 {100.0 * need / span:.1f}%")
    spread = max(seen) - min(seen)
    if spread <= 0.5:
        print(f"      -> 三個距離都係 {min(seen):.1f}%（差異 {spread:.2f}%，正確）")
    else:
        ok = False
        print(f"      <-- 門檻隨距離漂移 {spread:.1f}%（應該 < 0.5%）")

    # 19. 開掌換彈嘅拇指判斷唔可以受 yaw（手側轉）影響
    #
    #     同 press 同一個病因：拇指外張嗰段喺側轉時主要喺 z 方向，用 2D 距離
    #     會塌。實測（open palm、aspect 16:9）：2D 由 yaw 0° 嘅 0.964 跌到
    #     85° 嘅 0.451，yaw >= 55° 就跌穿 0.75 門檻 → 手側住張開都換唔到彈。
    #     改用 3D 之後全程 0.964。同時要守住反例：四指伸直但拇指收埋貼 PIP，
    #     3D 只有 0.052，唔可以誤判成開掌。
    print("   -- 開掌換彈唔可以受手向側轉（yaw）影響 --")
    open_pts = _demo_hand(open_palm=True)
    tuck_pts = list(open_pts)
    tuck_pts[4] = (tuck_pts[6][0] + 0.012, tuck_pts[6][1] + 0.010)
    tuck_pts[3] = ((tuck_pts[2][0] + tuck_pts[4][0]) * 0.5,
                   (tuck_pts[2][1] + tuck_pts[4][1]) * 0.5)

    def _yaw_metric(pts2, deg):
        a = math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        out = []
        for x, y in pts2:
            X, Z = x * ca, -x * sa                      # 繞 y 軸轉（手掌側轉）
            out.append(_MetricLandmark(X, y, Z))
        return out

    yaw_bad = []
    for deg in (0, 30, 55, 85):
        met = _yaw_metric(open_pts, deg)
        palm_s = _palm_scale(met)
        got = _is_open_palm(met, palm_s)
        ratio2 = _dist(met[THUMB_TIP], met[INDEX_PIP]) / max(palm_s, PALM_MIN)
        ratio3 = _dist3(met[THUMB_TIP], met[INDEX_PIP]) / max(palm_s, PALM_MIN)
        if not got:
            yaw_bad.append(deg)
        print(f"      yaw={deg:3d}°  開掌={('OK' if got else 'NO')}  "
              f"拇指/PIP 2D={ratio2:.3f} 3D={ratio3:.3f}")
    if yaw_bad:
        ok = False
        print(f"      <-- 呢啲 yaw 角度換唔到彈：{yaw_bad}")
    else:
        print("      -> yaw 0–85° 都換得到彈（3D 判斷，全程穩定）")

    met_tuck = _yaw_metric(tuck_pts, 55)
    if _is_open_palm(met_tuck, _palm_scale(met_tuck)):
        ok = False
        print("      <-- 拇指收埋（貼 PIP）都被當成開掌，會誤換彈")
    else:
        tuck_ratio = _dist3(met_tuck[THUMB_TIP], met_tuck[INDEX_PIP]) / max(
            _palm_scale(met_tuck), PALM_MIN)
        print(f"      -> 拇指收埋照樣擋住（3D={tuck_ratio:.3f} < "
              f"{OPEN_PALM_THUMB_RATIO}）")

    print(f"\n  手勢自檢：{'PASS' if ok else 'FAIL'}\n")
    return ok


def _selfcheck_draw() -> bool:
    """draw() 喺冇 pygame.display 之下都唔可以 throw。"""
    print("=" * 72)
    print(" 2) draw() 自檢（SDL dummy driver，唔開真視窗）")
    print("=" * 72)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    try:
        import pygame
    except Exception as exc:                                # noqa: BLE001
        print(f"   [..] 冇 pygame（{exc}），跳過 draw() 自檢\n")
        return True

    ok = True
    try:
        pygame.init()
        surf = pygame.Surface((640, 480))
        surf.fill((20, 24, 28))
    except Exception as exc:                                # noqa: BLE001
        print(f"   [..] pygame surface 都開唔到（{exc}），跳過\n")
        return True

    hc = _offline_controller(lambda: _demo_hand(closed=True))
    hc._landmarker = None

    lm = _demo_hand(closed=True)
    cases = [
        ("見手 + 開火", dict(aim_x=0.38, aim_y=0.32, fire=True, reload=False,
                             visible=True, landmarks=lm, trigger_progress=1.0)),
        ("見手 + 換彈", dict(aim_x=0.5, aim_y=0.5, fire=False, reload=True,
                             visible=True, landmarks=lm, trigger_progress=0.0,
                             reload_hold=1.0)),
        ("見手 + 半扣蓄力", dict(aim_x=0.5, aim_y=0.5, fire=False, reload=False,
                                 visible=True, landmarks=lm, trigger_progress=0.55)),
        ("寬限期（grace）", dict(aim_x=0.5, aim_y=0.5, visible=True, grace=True,
                                 landmarks=lm, trigger_progress=0.0)),
        ("斷手", dict(aim_x=0.5, aim_y=0.5, fire=False, reload=False,
                      visible=False, landmarks=[])),
        ("爛 state", None),
        ("空 dict", {}),
        ("state 數值爛（字串）", dict(aim_x="x", aim_y=None, visible=True,
                                      trigger_progress="y")),
        ("landmarks 唔夠 21 點", dict(aim_x=0.1, aim_y=0.1, visible=True,
                                     landmarks=[(0.1, 0.1)])),
        ("aim 超範圍", dict(aim_x=2.0, aim_y=-3.0, visible=True, landmarks=lm)),
    ]
    for name, st in cases:
        try:
            hc.draw(surf, st, 640, 480)
            print(f"   [OK] {name}")
        except Exception as exc:                            # noqa: BLE001
            ok = False
            print(f"   [!!] {name} 爆咗: {type(exc).__name__}: {exc}")

    # 有冇真係畫到嘢？（準星周圍應該有別於底色嘅像素）
    try:
        surf.fill((20, 24, 28))
        hc.draw(surf, dict(aim_x=0.5, aim_y=0.5, fire=True, reload=False,
                           visible=True, landmarks=lm), 640, 480)
        touched = 0
        for dx in range(-30, 31):
            for dy in range(-30, 31):
                if tuple(surf.get_at((320 + dx, 240 + dy)))[:3] != (20, 24, 28):
                    touched += 1
        print(f"   [{'OK' if touched >= 20 else '!!'}] 準星有畫上 surface"
              f"（準星區 {touched} 個像素非底色）")
        ok = ok and touched >= 20
    except Exception as exc:                                # noqa: BLE001
        ok = False
        print(f"   [!!] 像素檢查爆咗: {type(exc).__name__}: {exc}")

    # show_skeleton：預設唔應該畫綠骨架（畫面應該乾淨過 show_skeleton=True）
    try:
        def green_count(show_skel: bool) -> int:
            surf.fill((20, 24, 28))
            # 用開火狀態（準星係紅色），咁樣任何綠像素都只可能嚟自骨架
            hc.draw(surf, dict(aim_x=0.5, aim_y=0.5, fire=True, reload=False,
                               visible=True, trigger_progress=1.0,
                               landmarks=lm), 640, 480,
                    show_skeleton=show_skel)
            n = 0
            for px in range(0, 640, 4):
                for py in range(0, 480, 4):
                    r, g, b = tuple(surf.get_at((px, py)))[:3]
                    if g > 180 and r < 160 and b < 180:
                        n += 1
            return n

        no_skel = green_count(False)
        with_skel = green_count(True)
        print(f"   [{'OK' if no_skel == 0 else '!!'}] show_skeleton=False 冇畫綠骨架"
              f"（綠像素 {no_skel}）")
        print(f"   [{'OK' if with_skel > 40 else '!!'}] show_skeleton=True 畫到骨架"
              f"（綠像素 {with_skel}）")
        ok = ok and no_skel == 0 and with_skel > 40
    except Exception as exc:                                # noqa: BLE001
        ok = False
        print(f"   [!!] show_skeleton 檢查爆咗: {type(exc).__name__}: {exc}")

    # 冇 init 過 font 嘅情況
    try:
        pygame.font.quit()
        hc2 = HandController.__new__(HandController)
        hc2._font, hc2._font_size = None, 0
        hc2.draw(surf, dict(aim_x=0.5, aim_y=0.5, visible=True, landmarks=lm), 640, 480)
        print("   [OK] pygame.font 未 init 都冇爆")
    except Exception as exc:                                # noqa: BLE001
        ok = False
        print(f"   [!!] pygame.font 未 init 時爆咗: {type(exc).__name__}: {exc}")

    # screen_pos()：main.py 用嘅像素轉換（含黑邊 / 縮放區）
    sp_ok = True
    hc3 = HandController.__new__(HandController)
    W, H = 640, 480
    checks = [
        (dict(aim_x=0.0, aim_y=0.0), (0, 0), (0, 0)),
        (dict(aim_x=1.0, aim_y=1.0, visible=True), (0, 0), (W, H)),
        (dict(aim_x=0.5, aim_y=0.5), None, (320, 240)),
        (dict(aim_x=0.5, aim_y=0.5), (40, 30, 400, 300), (240, 180)),
        (dict(aim_x=9.9, aim_y=-9.9), (0, 0), (W, 0)),      # 超範圍要 clamp
    ]
    for st, origin, want in checks:
        try:
            got = tuple(hc3.screen_pos(st, W, H, origin=origin or (0, 0)))
            if got != tuple(want):
                sp_ok = False
                print(f"   [!!] screen_pos({st}, origin={origin}) -> {got}，預期 {want}")
        except Exception as exc:                            # noqa: BLE001
            sp_ok = False
            print(f"   [!!] screen_pos 爆咗: {type(exc).__name__}: {exc}")
    try:
        got = tuple(hc3.screen_pos(None, W, H))             # 爛 state -> 畫面正中間
        if got != (W // 2, H // 2):
            sp_ok = False
            print(f"   [!!] screen_pos(None) -> {got}，預期正中")
    except Exception as exc:                                # noqa: BLE001
        sp_ok = False
        print(f"   [!!] screen_pos(None) 爆咗: {type(exc).__name__}: {exc}")
    print(f"   [{'OK' if sp_ok else '!!'}] screen_pos() 像素對位")
    ok = ok and sp_ok
    try:
        txt = hc3.render(dict(aim_x=0.25, aim_y=0.75, fire=True, visible=True), W, H)
        print(f"   [OK] render(): {txt}")
    except Exception as exc:                                # noqa: BLE001
        ok = False
        print(f"   [!!] render() 爆咗: {type(exc).__name__}: {exc}")

    try:
        pygame.quit()
    except Exception:
        pass
    print(f"\n  draw() 自檢：{'PASS' if ok else 'FAIL'}\n")
    return ok


def _selfcheck_testimage() -> bool:
    """用官方測試圖跑真 landmarker，證明 process() 接得到 MediaPipe 輸出。"""
    print("=" * 72)
    print(" 3) 真 landmarker + 官方測試圖")
    print("=" * 72)
    img = os.path.join(_models_dir(), "_testdata", "right_hands.jpg")
    if not os.path.exists(img):
        img = os.path.join(_models_dir(), "right_hands.jpg")
        if not os.path.exists(img):
            print("   [..] 冇測試圖 models/_testdata/right_hands.jpg，跳過\n")
            return True
    bgr = cv2.imread(img)
    if bgr is None:
        print(f"   [..] 讀唔到 {img}，跳過\n")
        return True

    try:
        hc = HandController()
    except Exception as exc:                                # noqa: BLE001
        print(f"   [!!] 載入 HandLandmarker 失敗: {type(exc).__name__}: {exc}\n")
        return False

    ok = True
    try:
        bgr = cv2.resize(bgr, (640, 480))
        for i in range(3):                                 # 連續幾幀（VIDEO 模式）
            s = hc.process(bgr, t_now=1.0 + i / 30.0)
            print(f"   frame {i}: {_fmt(s)}")
            if i == 2 and not s["visible"]:
                print("      <-- 測試圖上應該見到手")
                ok = False
        print(f"   hint 慣用手: {hc._handedness or '(未知)'}")
    except Exception as exc:                                # noqa: BLE001
        ok = False
        print(f"   [!!] process() 爆咗: {type(exc).__name__}: {exc}")
    finally:
        hc.close()

    print(f"\n   真 landmarker 自檢：{'PASS' if ok else 'FAIL'}\n")
    return ok


def _main(argv: list[str]) -> int:
    _utf8_console()
    only_img = "--testimg" in argv
    results = []
    if not only_img:
        results.append(("手勢腳本", _selfcheck_gestures()))
        results.append(("draw()", _selfcheck_draw()))
    results.append(("真 landmarker", _selfcheck_testimage()))

    print("=" * 72)
    for name, ok in results:
        print(f"  {name:12s} {'PASS' if ok else 'FAIL'}")
    print("=" * 72)
    return 0 if all(ok for _n, ok in results) else 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
