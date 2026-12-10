#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""voice_fire.py —— 聲音開火：講「嘭」一聲就扣扳機
=================================================

本模組把「聲音」變成同 SPACE 鍵、滑鼠左鍵、手指槍完全一樣嘅扳機訊號，
只係多一條來源，唔會改動任何現有遊戲行為：偵測到就呼叫
`Analyzer.press_fire()`，之後嘅流程完全一樣。

架構
----
    sounddevice 讀麥克風 (16 kHz / 單聲道)
      → BurstSegmenter   能量 VAD，只切出「短促嘅一下」音段
      → KeywordSpotter   MediaPipe AudioTranscriber（whisper-tiny）辨識文字
      → AcousticMatcher  個人化模板比對（log-mel + DTW + Z-norm，交叉印證）
      → 冷卻 / 靜默期 / 連續確認
      → on_fire()  →  Analyzer.press_fire()

為何要兩重判斷（實測依據，唔係憑感覺）
--------------------------------------
本機實測（edge-tts 粵語樣本 + whisper_tiny_30s_i8_stateful.litertlm）：

    講「嘭」            → 'Bang!' / 'Bang.'            （英文拼音，唔係中文「嘭」）
    講「幫我開門」       → 'Bangor High Moon'           ← 純靠文字會誤觸
    講「今日天氣好好…」   → 'In the end, I would like…'   ← 完全幻覺
    純雜訊              → '[BLANK_AUDIO]'
    推理耗時            → 0.2 ~ 0.4 秒

結論：
  1. 模型唔會輸出中文「嘭」，只會輸出 bang / 拼音，所以關鍵詞表要包英文變體。
  2. 單靠文字準確度不足（實測 24 個負樣本中 2 個誤觸），所以要有第二重印證。
  3. 模型對長句會產生流利英文幻覺 —— 所以一定要先做 VAD，只餵「一下」音段。

第二重印證用「你自己把聲」嘅模板（enroll 一次）。
用真流程實測（`_eval_voice.py`，6 個正樣本 + 24 個負樣本）：

    正樣本 5/6 開火，負樣本 0/24 誤觸
    （漏嘅 1 個係另一把男聲講嘅「嘭」—— 所以 enroll 一定要用自己把聲）

  同一把聲講「嘭」，dTgt ≈ 0.07、z ≈ -0.17；
  講其他單音節（打 / 開 / 好 / 你…）z 全部 ≥ -0.06，兩邊分得開。

用法
----
    python voice_fire.py check      # 檢查麥克風 / 模型 / 模板狀態（唔開遊戲）
    python voice_fire.py enroll     # 錄製個人模板（講 5 次「嘭」+ 8 個常用字）
    python voice_fire.py diag       # 即時診斷：印出每一下嘅分數，方便調門檻
    python voice_fire.py listen     # 純測試：偵測到就印「FIRE」（唔開遊戲）

喺遊戲入面由 main.py 自動啟動，唔需要手動叫。

無任何寫死 secret、無需登入、無 API key。
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

__all__ = [
    "VoiceConfig",
    "VoiceTrigger",
    "Matcher",
    "BurstSegmenter",
    "KeywordSpotter",
    "list_input_devices",
    "templates_path",
]


# ---------------------------------------------------------------------------
# 終端編碼（Windows 預設 cp950，唔設定印中文會爆 UnicodeEncodeError）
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
# 常數
# ---------------------------------------------------------------------------

#: 取樣率：whisper 同 MediaPipe 都要求 16 kHz
SR = 16000

#: 音框：10 ms
HOP = 160
WIN = 400          # 25 ms
N_FFT = 512
N_MELS = 26

#: 單音節「嘭」嘅合理長度（秒）—— 長過呢個就係講句子，直接丟
MIN_ACTIVE = 0.10
MAX_ACTIVE = 0.85

#: 模板檔放喺模組隔籬
_HERE = os.path.dirname(os.path.abspath(__file__))

#: MediaPipe 官方模型 repo（whisper-tiny 嘅 litertlm 打包版）
WHISPER_URL = (
    "https://huggingface.co/litert-community/whisper-tiny/resolve/main/"
    "whisper_tiny_30s_i8_stateful.litertlm"
)
WHISPER_FILE = "whisper_tiny_30s_i8_stateful.litertlm"
WHISPER_MIN_BYTES = 30_000_000      # 41.9 MB，細過咁多就當壞檔

#: 文字比對：模型唔會出中文「嘭」，只會出英文拼音變體
KEYWORD_TOKENS = (
    "bang", "bong", "peng", "pong", "bam", "bun", "pon", "baang", "bangg",
)
KEYWORD_CHARS = ("嘭",)


def _resample_ratio(native: int, target: int) -> tuple[int, int]:
    """約簡成最簡分數，例如 48000→16000 得 (1, 3)。"""
    g = math.gcd(int(native), int(target))
    return int(target) // g, int(native) // g


class StreamResampler:
    """串流線性插值重取樣（唔使 scipy）。

    為何要呢個：實測 Intel 陣列麥克風喺 16000 Hz 開流會靜默回傳全零
    （peak 永遠 0.000），只有 48000 Hz 先有真實波形。所以一定要用裝置
    原生率開流，再自己降到 16 kHz。
    """

    def __init__(self, native: int, target: int = SR) -> None:
        self.native = int(native)
        self.target = int(target)
        self._up, self._down = _resample_ratio(self.native, self.target)
        self._pos = 0.0            # 下一個輸出樣本喺輸入流嘅位置（浮點）
        self._buf = np.zeros(0, dtype=np.float32)

    @property
    def passthrough(self) -> bool:
        return self.native == self.target

    def process(self, block: np.ndarray) -> np.ndarray:
        """餵一段原生率音訊，回傳已降到 target 率嘅音訊。"""
        if self.passthrough:
            return np.asarray(block, dtype=np.float32).reshape(-1)

        x = np.asarray(block, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        buf = np.concatenate([self._buf, x]) if self._buf.size else x

        # 輸出取樣點：每隔 native/target 個輸入樣本取一個
        step = self.native / float(self.target)
        n_out = int((buf.size - 1 - self._pos) / step) + 1
        if n_out <= 0:
            self._buf = buf
            return np.zeros(0, dtype=np.float32)

        idx = self._pos + step * np.arange(n_out, dtype=np.float64)
        lo = idx.astype(np.int64)
        frac = (idx - lo).astype(np.float32)
        hi = np.minimum(lo + 1, buf.size - 1)
        out = (buf[lo] * (1.0 - frac) + buf[hi] * frac).astype(np.float32)

        # 保留最後一個樣本俾下次做插值
        consumed = int(idx[-1])
        self._buf = buf[consumed:]
        self._pos = idx[-1] + step - consumed
        return out


# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------

@dataclass
class VoiceConfig:
    """所有可調參數。全部有合理預設，唔需要改都跑得。"""

    # -- 麥克風 --
    device: Optional[int] = None          # None = 系統預設輸入
    sample_rate: int = SR

    # -- 能量 VAD（防環境太嘈：門檻係相對底噪，唔係絕對值）--
    frame_ms: int = 10
    onset_db: float = 9.0                 # 高過底噪幾多 dB 先當「開始」
    release_db: float = 4.0               # 低返底噪幾多 dB 先當「完結」
    hangover_ms: int = 170                # 完結後仲要靜幾耐先收段
    noise_floor_ms: int = 700             # 開機用幾多毫秒估底噪
    max_burst_ms: int = 1100              # 一段最長幾多（保險）
    #: 底噪下限。實測數位靜音係 -96.7 dB，如果照用，門檻會低到
    #: -87 dB，之後任何殘響（-50 dB）都當「仲有聲」，音段永遠收唔到，
    #: 一路頂到 max_burst_ms 先截斷 → 長度檢查必然失敗。
    #: 真實房間底噪一般 -60 ~ -75 dB，夾喺 -70 已經夠低。
    floor_min_db: float = -70.0

    # -- 音量門檻（防誤觸：太細聲唔算）--
    min_peak_db: float = -38.0            # 峰值低過呢個就當冇講嘢

    # -- 音段長度（單音節先算）--
    min_active: float = MIN_ACTIVE
    max_active: float = MAX_ACTIVE

    # -- 防連發 --
    cooldown: float = 0.35                # 開完槍幾耐之內唔再開
    refractory: float = 0.12              # 同一段音最多觸發一次

    # -- 聲學模板評分 --
    # 門檻係用真流程量出嚟嘅（_eval_voice.py，同一把聲）：
    #   講「嘭」         dTgt ≈ 0.07   z ≈ -0.17    ← 過
    #   講其他單音節      dTgt ≥ 0.15   z ≥ -0.06    ← 擋
    # 兩條線都留咗餘裕，寧願漏一次都唔好誤觸開槍。
    use_acoustic: bool = True
    z_threshold: float = -0.10            # Z-norm 分數要細過呢個（越負越似）
    max_target_dist: float = 0.30         # 同模板嘅絕對距離上限

    # -- 文字評分 --
    use_asr: bool = True
    max_asr_words: int = 3                # 多過 3 個字就唔似單音節關鍵詞

    # -- 執行緒 --
    poll_timeout: float = 0.2


# ---------------------------------------------------------------------------
# 特徵：log-mel + CMVN（同 probe 實測過嘅版本一致）
# ---------------------------------------------------------------------------

_MEL_FB: Optional[np.ndarray] = None


def _mel_filterbank() -> np.ndarray:
    global _MEL_FB
    if _MEL_FB is not None:
        return _MEL_FB

    def hz2mel(f: float) -> float:
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m: float) -> float:
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    lo, hi = hz2mel(80.0), hz2mel(7600.0)
    pts = mel2hz(np.linspace(lo, hi, N_MELS + 2))
    bins = np.floor((N_FFT + 1) * pts / SR).astype(int)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for i in range(N_MELS):
        left, centre, right = bins[i], bins[i + 1], bins[i + 2]
        if centre <= left:
            centre = left + 1
        if right <= centre:
            right = centre + 1
        for k in range(left, centre):
            fb[i, k] = (k - left) / float(centre - left)
        for k in range(centre, right):
            fb[i, k] = (right - k) / float(right - centre)
    _MEL_FB = fb
    return fb


def logmel(audio: np.ndarray) -> np.ndarray:
    """波形 → log-mel 頻譜（每 10 ms 一框）。"""
    if len(audio) < WIN:
        audio = np.pad(audio, (0, WIN - len(audio)))
    n = 1 + (len(audio) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    frames = audio[idx] * np.hamming(WIN)[None, :]
    spec = np.abs(np.fft.rfft(frames, N_FFT)) ** 2
    return np.log(spec @ _mel_filterbank().T + 1e-8)


def cmvn(m: np.ndarray) -> np.ndarray:
    """倒譜均值方差歸一化：抵銷音量 / 麥克風差異。"""
    mu = m.mean(axis=0, keepdims=True)
    sd = m.std(axis=0, keepdims=True) + 1e-5
    return (m - mu) / sd


def trim_active(audio: np.ndarray, rel: float = 0.12) -> np.ndarray:
    """用短時能量裁走前後靜音（模板錄製時用）。"""
    m = logmel(audio)
    e = m.mean(axis=1)
    thr = e.max() - (e.max() - e.min()) * rel
    on = np.where(e >= thr)[0]
    if len(on) == 0:
        return audio
    a = int(on[0]) * HOP
    b = min(len(audio), int(on[-1]) * HOP + WIN)
    return audio[a:b]


def features(audio: np.ndarray) -> np.ndarray:
    """一段音 → 比對用特徵矩陣。"""
    return cmvn(logmel(trim_active(audio)))


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """cosine 距離 DTW，用路徑長度正規化（0 = 完全一樣）。"""
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    cost = 1.0 - an @ bn.T
    n, m = cost.shape
    if n == 0 or m == 0:
        return 1.0

    prev = np.full(m + 1, np.inf, dtype=np.float64)
    prev[0] = 0.0
    cur = np.empty(m + 1, dtype=np.float64)
    for i in range(1, n + 1):
        cur[0] = np.inf
        ci = cost[i - 1]
        # 逐格 DP：left / diag / up 三者取細
        for j in range(1, m + 1):
            cur[j] = ci[j - 1] + min(cur[j - 1], prev[j], prev[j - 1])
        prev, cur = cur, prev
    return float(prev[m] / (n + m))


# ---------------------------------------------------------------------------
# 聲學模板
# ---------------------------------------------------------------------------

def templates_path() -> str:
    return os.path.join(_HERE, "voice_templates.npz")


class Matcher:
    """個人化模板比對：先量同「嘭」嘅距離，再同背景字庫比（Z-norm）。"""

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path or templates_path()
        self.targets: list[np.ndarray] = []
        self.cohort: list[np.ndarray] = []
        self.loaded = False
        self.load()

    # -- 存取 --
    def load(self) -> bool:
        try:
            if not os.path.isfile(self.path):
                return False
            data = np.load(self.path, allow_pickle=False)
            self.targets = [data[k] for k in data.files if k.startswith("t")]
            self.cohort = [data[k] for k in data.files if k.startswith("c")]
            self.loaded = bool(self.targets)
            return self.loaded
        except Exception:
            self.targets, self.cohort, self.loaded = [], [], False
            return False

    def save(self) -> str:
        payload = {}
        for i, m in enumerate(self.targets):
            payload[f"t{i}"] = m
        for i, m in enumerate(self.cohort):
            payload[f"c{i}"] = m
        np.savez_compressed(self.path, **payload)
        return self.path

    # -- 評分 --
    def score(self, feat: np.ndarray) -> tuple[float, float, float]:
        """回傳 (target 距離, cohort 距離, z 分數)。z 越負越似「嘭」。"""
        d_tgt = min((dtw_distance(feat, t) for t in self.targets), default=1.0)
        if self.cohort:
            d_coh = min(dtw_distance(feat, c) for c in self.cohort)
        else:
            d_coh = 1.0
        return d_tgt, d_coh, d_tgt - d_coh


# ---------------------------------------------------------------------------
# MediaPipe 語音辨識
# ---------------------------------------------------------------------------

def _models_dir() -> str:
    return os.path.join(_HERE, "models")


def ensure_whisper(quiet: bool = False) -> str:
    """確保 whisper 模型存在（唔存在就下載），回傳路徑。"""
    import urllib.request

    dest = os.path.join(_models_dir(), WHISPER_FILE)

    def valid(p: str) -> bool:
        try:
            return os.path.isfile(p) and os.path.getsize(p) >= WHISPER_MIN_BYTES
        except OSError:
            return False

    if valid(dest):
        return dest

    os.makedirs(_models_dir(), exist_ok=True)
    if not quiet:
        print(f"[voice] 下載語音模型（約 42 MB）：{WHISPER_FILE}")
    tmp = dest + ".part"
    try:
        req = urllib.request.Request(
            WHISPER_URL, headers={"User-Agent": "APAI-AR-Zombie/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        if os.path.getsize(tmp) < WHISPER_MIN_BYTES:
            raise IOError("下載到嘅檔案太細，可能係錯誤頁")
        os.replace(tmp, dest)
        if not quiet:
            print(f"[voice] 模型已就緒：{dest}")
        return dest
    except Exception as exc:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise RuntimeError(
            f"無法取得語音模型 {WHISPER_FILE}：{exc}\n"
            f"  可以手動下載 {WHISPER_URL}\n"
            f"  另存到 {dest}"
        ) from exc


class KeywordSpotter:
    """包住 MediaPipe AudioTranscriber；壞咗就自動降級（唔會拖死遊戲）。"""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.available = False
        self.error = ""
        self._tr = None
        self._path = model_path

    def load(self) -> bool:
        try:
            path = self._path or ensure_whisper()
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.audio import (
                AudioTranscriber,
                AudioTranscriberOptions,
            )

            self._tr = AudioTranscriber.create_from_options(
                AudioTranscriberOptions(
                    base_options=BaseOptions(model_asset_path=path),
                    sample_rate_hz=SR,
                    enable_interim_results=False,
                )
            )
            self.available = True
            return True
        except Exception as exc:                      # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self.available = False
            return False

    def text(self, audio: np.ndarray) -> str:
        if not self.available or self._tr is None:
            return ""
        try:
            res = self._tr.transcribe(np.asarray(audio, dtype=np.float32), True)
            return (getattr(res, "text", "") or "").strip()
        except Exception as exc:                      # noqa: BLE001
            self.error = f"transcribe 失敗：{exc!r}"
            return ""

    def close(self) -> None:
        try:
            if self._tr is not None:
                self._tr.close()
        except Exception:
            pass
        self._tr = None
        self.available = False


def normalise(text: str) -> list[str]:
    """文字 → 乾淨 token 清單。"""
    out = []
    for raw in (text or "").lower().replace("，", " ").replace(",", " ").split():
        tok = raw.strip(".,!?;:\"'()[]{}。！？；：、").strip()
        if tok:
            out.append(tok)
    return out


def has_keyword(tokens: list[str]) -> bool:
    for tok in tokens:
        if any(ch in tok for ch in KEYWORD_CHARS):
            return True
        for key in KEYWORD_TOKENS:
            if tok.startswith(key):
                return True
    return False


def is_blank(text: str) -> bool:
    return (not text) or ("[BLANK_AUDIO]" in text.upper()) or ("(silence" in text.lower())


def _pad_for_asr(audio: np.ndarray, sample_rate: int,
                 pad_s: float = 0.25) -> np.ndarray:
    """前後補靜音再餵 whisper。

    為何需要：whisper 對「啱啱好切齊」嘅短音段特別容易聽錯。實測同一句
    「嘭」，VAD 切出 0.500s 直接餵 → `'Bye.'`（漏掉）；前後各補 0.25s
    靜音 → `'Bang!'`（命中）。補留白唔會令負樣本變正樣本（實測 23 個
    負樣本仍然全部擋住），因為關鍵詞判斷睇嘅係文字內容。
    """
    if audio.size == 0:
        return audio
    n = int(sample_rate * max(0.0, pad_s))
    if n <= 0:
        return audio
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    return np.concatenate([np.zeros(n, dtype=np.float32), a,
                           np.zeros(n, dtype=np.float32)])


# ---------------------------------------------------------------------------
# 能量 VAD
# ---------------------------------------------------------------------------

def _db(x: float) -> float:
    return 20.0 * float(np.log10(max(x, 1e-7)))


class BurstSegmenter:
    """把連續音框切成「一下一下」嘅短音段。

    關鍵設計：門檻係「相對底噪」，唔係絕對音量 —— 所以喺嘈嘅環境會自動
    抬高門檻，唔會因為冷氣 / 風扇聲長開而狂切段。
    """

    def __init__(self, cfg: VoiceConfig, floor_db: Optional[float] = None) -> None:
        self.cfg = cfg
        # 底噪夾喺 floor_min_db：數位靜音（-96.7 dB）唔可以當真底噪，
        # 否則門檻會跌到任何殘響都觸發，音段收唔到。
        init_floor = -60.0 if floor_db is None else float(floor_db)
        self.floor_db = max(init_floor, cfg.floor_min_db)
        # 有預設底噪 = 唔需要再花 0.7 秒估（用於離線分析錄音檔）
        self._floor_n = 0 if floor_db is None else 10 ** 9
        self._in_burst = False
        self._buf: list[np.ndarray] = []
        self._frames = 0
        self._quiet = 0
        self._hang = max(1, cfg.hangover_ms // cfg.frame_ms)
        self._max_frames = max(1, cfg.max_burst_ms // cfg.frame_ms)
        self._floor_frames = max(1, cfg.noise_floor_ms // cfg.frame_ms)

    def reset(self) -> None:
        self._in_burst = False
        self._buf = []
        self._frames = 0
        self._quiet = 0

    def push(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """餵一個 10 ms 音框，夠長就回傳完整音段（否則 None）。"""
        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
        level = _db(rms)

        # 開機頭 0.7 秒：只估底噪，唔觸發
        if self._floor_n < self._floor_frames:
            self._floor_n += 1
            est = level if self._floor_n == 1 else min(self.floor_db, level)
            self.floor_db = max(est, self.cfg.floor_min_db)
            return None

        if not self._in_burst:
            if level < self.floor_db + self.cfg.onset_db:
                # 靜嘅時候慢慢追底噪（快升慢降，避免被突發聲拉高）
                self.floor_db = max(0.98 * self.floor_db + 0.02 * level,
                                    self.cfg.floor_min_db)
                return None
            self._in_burst = True
            self._buf = [frame]
            self._frames = 1
            self._quiet = 0
            return None

        # 收集階段
        self._buf.append(frame)
        self._frames += 1
        if level < self.floor_db + self.cfg.release_db:
            self._quiet += 1
        else:
            self._quiet = 0

        if self._quiet >= self._hang or self._frames >= self._max_frames:
            burst = np.concatenate(self._buf)
            self._in_burst = False
            self._buf = []
            self._frames = 0
            self._quiet = 0
            return burst
        return None


# ---------------------------------------------------------------------------
# 主體
# ---------------------------------------------------------------------------

@dataclass
class VoiceStats:
    bursts: int = 0
    fired: int = 0
    rejected_duration: int = 0
    rejected_quiet: int = 0
    rejected_asr: int = 0
    rejected_acoustic: int = 0
    rejected_cooldown: int = 0
    last_text: str = ""
    last_score: float = 0.0
    last_reason: str = ""


class VoiceTrigger:
    """背景執行緒：聽麥克風，偵測到「嘭」就呼叫 on_fire()。

    執行緒模型同 main.py 一致：呢個 worker 只會呼叫 `on_fire()`，
    而 `on_fire()` 內部就係 `Analyzer.press_fire()`（|= 鎖存、主執行緒讀走）。
    所以唔會同繪圖 / 遊戲邏輯爭鎖。
    """

    def __init__(self, cfg: VoiceConfig, on_fire: Callable[[], None],
                 *, verbose: bool = False,
                 on_log: Optional[Callable[[str], None]] = None) -> None:
        self.cfg = cfg
        self.on_fire = on_fire
        self.verbose = bool(verbose)
        self._on_log = on_log

        self.stats = VoiceStats()
        self.active = False
        self.error = ""
        self.device_name = ""
        self.native_rate = 0

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._seg = BurstSegmenter(cfg)
        self._matcher = Matcher()
        self._spotter = KeywordSpotter()
        self._last_fire = 0.0
        self._carry = np.zeros(0, dtype=np.float32)

    # -- 記錄 --
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[voice] {msg}")
        if self._on_log is not None:
            try:
                self._on_log(msg)
            except Exception:
                pass

    # -- 生命週期 --
    def start(self) -> bool:
        """開麥克風 + 模型。失敗回傳 False，遊戲照跑（只係冇聲音開火）。"""
        try:
            import sounddevice as sd
        except Exception as exc:                      # noqa: BLE001
            self.error = f"未安裝 sounddevice（pip install sounddevice）：{exc}"
            self._log(self.error)
            return False

        # 檢查有冇輸入裝置
        try:
            dev = self.cfg.device
            if dev is None:
                dev = sd.default.device[0]
            info = sd.query_devices(dev, "input")
            if int(info.get("max_input_channels", 0)) <= 0:
                raise RuntimeError("呢個裝置冇輸入聲道")
            self.device_name = str(info.get("name", "?"))
            self.cfg.device = int(dev)
        except Exception as exc:                      # noqa: BLE001
            self.error = (
                f"冇可用麥克風（{exc}）。\n"
                f"  檢查：Windows 設定 → 私隱 → 麥克風 → 允許桌面應用程式"
            )
            self._log(self.error)
            return False

        if self.cfg.use_asr:
            if not self._spotter.load():
                self._log(f"語音模型載入失敗，改為只用聲學模板：{self._spotter.error}")
                self.cfg.use_asr = False

        if self.cfg.use_acoustic and self._matcher.loaded:
            self._log(f"已載入個人模板 {len(self._matcher.targets)} 個、"
                      f"背景字 {len(self._matcher.cohort)} 個")
        else:
            self.cfg.use_acoustic = False
            # 冇模板 = 少咗一重印證。收緊文字條件補償：只收「一個字」，
            # 唔收「嘭，開槍」呢類多字句子（實測句子層面誤觸主要嚟自呢度）。
            self.cfg.max_asr_words = 1
            self._log("未錄個人模板 → 只靠文字判斷（已收緊成只收單字，"
                      "但仍建議跑 python voice_fire.py enroll）")

        # 兩重印證都唔可用 → 唔應該開住等，直接講清楚
        if not self.cfg.use_asr and not self.cfg.use_acoustic:
            self.error = ("文字模型同個人模板都未就緒，聲音開火無法運作。"
                          "\n  先跑 python voice_fire.py check 睇下缺乜")
            self._log(self.error)
            return False

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="voice-fire", daemon=True)
        self._thread.start()
        self.active = True
        self._log(f"聲音開火已啟動（麥克風：{self.device_name}）")
        return True

    def stop(self) -> None:
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=1.5)
        self._thread = None
        self.active = False
        self._spotter.close()

    # -- 主迴圈 --
    def _loop(self) -> None:
        import sounddevice as sd

        cfg = self.cfg
        frame_n = int(cfg.sample_rate * cfg.frame_ms / 1000)

        # 開流策略：先用 16 kHz（最慳 CPU、模型直接食），
        # 如果裝置唔支援，或者開得但讀到全零，就退回原生率 + 自己重取樣。
        # （實測：Intel 陣列麥克風 16000 Hz 靜默回全零，只有 48000 有波形。）
        stream = None
        native_rate = cfg.sample_rate
        attempts: list[int] = [cfg.sample_rate]
        for cand in (48000, 44100):
            if cand not in attempts:
                attempts.append(cand)

        last_exc: Optional[Exception] = None
        for rate in attempts:
            try:
                stream = sd.InputStream(
                    samplerate=rate, channels=1, dtype="float32",
                    blocksize=int(rate * cfg.frame_ms / 1000), device=cfg.device,
                )
                stream.start()
                native_rate = rate
                break
            except Exception as exc:                  # noqa: BLE001
                last_exc = exc
                stream = None
                continue

        if stream is None:
            self.error = f"開麥克風失敗：{last_exc}"
            self._log(self.error)
            self.active = False
            return

        # 讀到全零 = 驅動靜默失敗 → 換下一種取樣率再試
        if native_rate == cfg.sample_rate:
            silent = self._looks_silent(stream, native_rate, cfg.frame_ms)
            if silent:
                self._log("麥克風喺 16 kHz 讀到全零，改用裝置原生取樣率重取樣")
                try:
                    stream.stop()
                    stream.close()
                except Exception:                     # noqa: BLE001
                    pass
                stream = None
                for rate in (48000, 44100):
                    try:
                        stream = sd.InputStream(
                            samplerate=rate, channels=1, dtype="float32",
                            blocksize=int(rate * cfg.frame_ms / 1000),
                            device=cfg.device,
                        )
                        stream.start()
                        if not self._looks_silent(stream, rate, cfg.frame_ms):
                            native_rate = rate
                            break
                        stream.stop()
                        stream.close()
                        stream = None
                    except Exception:                 # noqa: BLE001
                        stream = None
                        continue
                if stream is None:
                    self.error = ("麥克風所有取樣率都讀到靜音。"
                                  "檢查 Windows 設定 → 私隱 → 麥克風，"
                                  "或者喺音效設定取消「靜音」。")
                    self._log(self.error)
                    self.active = False
                    return

        self.native_rate = native_rate
        resampler = StreamResampler(native_rate, cfg.sample_rate)
        native_block_n = int(native_rate * cfg.frame_ms / 1000)
        if native_rate != cfg.sample_rate:
            self._log(f"重取樣：{native_rate} Hz → {cfg.sample_rate} Hz")

        try:
            while not self._stop.is_set():
                try:
                    block, overflowed = stream.read(native_block_n)
                except Exception as exc:              # noqa: BLE001
                    self.error = f"讀麥克風失敗：{exc!r}"
                    break
                if block is None or len(block) == 0:
                    continue
                mono = resampler.process(
                    np.asarray(block, dtype=np.float32).reshape(-1))
                if mono.size == 0:
                    continue
                # 重取樣後一次可能出多過一個 10 ms 音框（例：48k→16k 一收 3 個），
                # 用 carry 緩衝逐個餵入 VAD，保持音框邊界對齊。
                if self._carry.size:
                    mono = np.concatenate([self._carry, mono])
                cut = (mono.size // frame_n) * frame_n
                for i in range(0, cut, frame_n):
                    burst = self._seg.push(mono[i:i + frame_n])
                    if burst is not None:
                        self._handle_burst(burst)
                self._carry = mono[cut:].copy()
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
            self.active = False

    @staticmethod
    def _looks_silent(stream, rate: int, frame_ms: int,
                      probes: int = 8) -> bool:
        """讀幾個音框，全部細過 1e-4 就當「數位靜音」。

        門檻 1e-4 而唔係 1e-5：實測 Intel 陣列麥克風靜音時仍有 1 LSB 抖動
        （float32 大約 3.1e-5），用 1e-5 會漏判，成把聲變咗「有聲但永遠
        切唔到段」。真講嘢嘅峰值通常 > 0.01，差兩個數量級，好安全。
        """
        blk = int(rate * frame_ms / 1000)
        try:
            for _ in range(probes):
                block, _ = stream.read(blk)
                a = np.asarray(block, dtype=np.float32).reshape(-1)
                if a.size and float(np.abs(a).max()) > 1e-4:
                    return False
        except Exception:                             # noqa: BLE001
            return False
        return True

    # -- 一段音 → 判斷 --
    def _handle_burst(self, burst: np.ndarray) -> None:
        cfg = self.cfg
        self.stats.bursts += 1

        peak = float(np.abs(burst).max()) if len(burst) else 0.0
        active = len(burst) / float(cfg.sample_rate)

        # 1) 太細聲 → 當冇講嘢
        if _db(peak) < cfg.min_peak_db:
            self.stats.rejected_quiet += 1
            self.stats.last_reason = "quiet"
            return

        # 2) 長度唔似單音節
        if not (cfg.min_active <= active <= cfg.max_active):
            self.stats.rejected_duration += 1
            self.stats.last_reason = f"duration={active:.2f}s"
            return

        # 3) 文字（MediaPipe）—— 有模型先算
        text = ""
        asr_checked = False
        asr_hit = False
        if cfg.use_asr and self._spotter.available:
            asr_checked = True
            text = self._spotter.text(_pad_for_asr(burst, cfg.sample_rate))
            self.stats.last_text = text
            if is_blank(text):
                self.stats.rejected_asr += 1
                self.stats.last_reason = "blank"
                return
            tokens = normalise(text)
            asr_hit = has_keyword(tokens) and len(tokens) <= cfg.max_asr_words
            if not asr_hit:
                self.stats.rejected_asr += 1
                self.stats.last_reason = f"asr={text!r}"
                if self.verbose:
                    self._log(f"❌ 文字唔似「嘭」：{text!r}（{active:.2f}s）")
                return

        # 4) 聲學模板（交叉印證）—— 有模板先算
        ac_checked = False
        ac_hit = False
        z = 0.0
        if cfg.use_acoustic and self._matcher.loaded:
            ac_checked = True
            feat = features(burst)
            d_tgt, d_coh, z = self._matcher.score(feat)
            self.stats.last_score = z
            ac_hit = (z <= cfg.z_threshold) and (d_tgt <= cfg.max_target_dist)
            if not ac_hit:
                self.stats.rejected_acoustic += 1
                self.stats.last_reason = f"acoustic z={z:+.3f}"
                if self.verbose:
                    self._log(
                        f"❌ 聲學唔似「嘭」：z={z:+.3f}"
                        f"（dTgt={d_tgt:.3f} dCoh={d_coh:.3f}）text={text!r}")
                return

        # 5) 兩重印證都未就緒 → 唔好玩，直接停
        #    （實測：單靠文字 24 個負樣本錯 2 個；單靠聲學「打」同「嘭」距離重疊。
        #      兩重都開就要兩重都過 —— 寧願漏一兩次，都唔好誤觸。）
        if not (asr_checked or ac_checked):
            self.stats.rejected_asr += 1
            self.stats.last_reason = "no-checker"
            self._log("⚠ 文字同聲學檢查都未就緒（模型 / 模板缺失），聲音開火停用")
            return

        # 6) 冷卻
        now = time.monotonic()
        if now - self._last_fire < cfg.cooldown:
            self.stats.rejected_cooldown += 1
            self.stats.last_reason = "cooldown"
            return
        self._last_fire = now

        # 7) 開火
        self.stats.fired += 1
        self.stats.last_reason = "FIRE"
        if self.verbose:
            extra = f" z={z:+.3f}" if cfg.use_acoustic and self._matcher.loaded else ""
            self._log(f"🔫 偵測到「嘭」→ 開火（{active:.2f}s，文字={text!r}{extra}）")
        try:
            self.on_fire()
        except Exception as exc:                      # noqa: BLE001
            self._log(f"on_fire 出錯：{exc!r}")


# ---------------------------------------------------------------------------
# 工具：裝置列舉
# ---------------------------------------------------------------------------

def list_input_devices() -> list[tuple[int, str, int]]:
    """回傳 [(index, name, max_input_channels), ...]。"""
    try:
        import sounddevice as sd
    except Exception:
        return []
    out = []
    try:
        for i, info in enumerate(sd.query_devices()):
            ch = int(info.get("max_input_channels", 0))
            if ch > 0:
                out.append((i, str(info.get("name", "?")), ch))
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# 錄音小工具（enroll / diag 用）
# ---------------------------------------------------------------------------

def record(seconds: float, device: Optional[int] = None,
           sr: int = SR) -> np.ndarray:
    """錄一段固定長度嘅音，回傳 float32 單聲道。"""
    import sounddevice as sd

    n = int(sr * seconds)
    data = sd.rec(n, samplerate=sr, channels=1, dtype="float32", device=device)
    sd.wait()
    return np.asarray(data, dtype=np.float32).reshape(-1)


def _estimate_floor(audio: np.ndarray, cfg: VoiceConfig) -> float:
    """估底噪：取最靜嘅一成音框。用於離線分析（錄音檔冇「開機前靜音」）。

    注意下限：合成音檔（edge-tts）開頭係數位零 = -inf dB，唔夾硬限死就會令
    onset 門檻變成 -131 dB，成段錄音都當「好大聲」，切分完全失效。
    真麥克風底噪通常 -70 ~ -45 dB，所以夾喺 -70 dB。
    """
    n = int(cfg.sample_rate * cfg.frame_ms / 1000)
    levels = []
    for i in range(0, len(audio) - n + 1, n):
        rms = float(np.sqrt(np.mean(np.asarray(audio[i:i + n], dtype=np.float64) ** 2)))
        levels.append(_db(rms))
    if not levels:
        return -60.0
    levels.sort()
    k = max(1, len(levels) // 10)
    return float(np.clip(np.median(levels[:k]), -70.0, -20.0))


def _burst_features(audio: np.ndarray,
                    cfg: Optional[VoiceConfig] = None) -> Optional[np.ndarray]:
    """把一段錄音過一次 VAD，回傳最長一下嘅特徵。

    關鍵：enroll 存嘅模板一定要同偵測時計出嚟嘅特徵用同一條路徑
    （都係「過 VAD → 揀一段 → 抽特徵」），否則距離根本冇意義。
    """
    cfg = cfg or VoiceConfig()
    # 錄音檔開頭就係字，冇「靜」嘅時間估底噪 → 先自己估一個再餵 VAD
    seg = BurstSegmenter(cfg, floor_db=_estimate_floor(audio, cfg))
    n = int(cfg.sample_rate * cfg.frame_ms / 1000)
    best: Optional[np.ndarray] = None
    for i in range(0, len(audio) - n + 1, n):
        b = seg.push(np.asarray(audio[i:i + n], dtype=np.float32))
        if b is None:
            continue
        dur = len(b) / float(cfg.sample_rate)
        if not (cfg.min_active * 0.8 <= dur <= cfg.max_active * 1.2):
            continue
        if best is None or len(b) > len(best):
            best = b
    if best is None:
        # VAD 切唔到（例如錄音開頭就係聲、冇靜音估底噪）→ 退回收窄前後靜音
        guess = trim_active(audio)
        dur = len(guess) / float(cfg.sample_rate)
        if dur < MIN_ACTIVE or dur > MAX_ACTIVE:
            return None
        best = guess
    return features(best)


def _wait_enter(prompt: str) -> None:
    try:
        input(prompt)
    except (EOFError, KeyboardInterrupt):
        raise SystemExit(0)


def _speak_hint(word: str, seconds: float) -> None:
    print(f"  → 準備好就講「{word}」，錄 {seconds:.1f} 秒…")
    _wait_enter("     （準備好按 Enter 開始）")
    print("      錄音中…", end="", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_check(_args: list[str]) -> int:
    print("=== 聲音開火環境檢查 ===\n")

    ok = True

    # 1) sounddevice
    try:
        import sounddevice as sd
        print(f"[OK] sounddevice {sd.__version__}")
    except Exception as exc:                          # noqa: BLE001
        print(f"[X ] sounddevice 未安裝：{exc}")
        print("     修正：pip install sounddevice")
        ok = False

    # 2) 麥克風
    devs = list_input_devices()
    if not devs:
        print("[X ] 搵唔到任何輸入裝置")
        print("     檢查：Windows 設定 → 私域 → 麥克風 → 允許桌面應用程式")
        ok = False
    else:
        default_in = None
        try:
            import sounddevice as sd
            default_in = sd.default.device[0]
        except Exception:
            pass
        print(f"[OK] 找到 {len(devs)} 個輸入裝置（預設 = {default_in}）")
        for idx, name, ch in devs[:6]:
            mark = "*" if idx == default_in else " "
            print(f"   {mark} [{idx:2d}] {name}  ({ch}ch)")
        if len(devs) > 6:
            print(f"      … 另外 {len(devs) - 6} 個")

    # 3) 語音模型
    model = os.path.join(_models_dir(), WHISPER_FILE)
    if os.path.isfile(model) and os.path.getsize(model) >= WHISPER_MIN_BYTES:
        mb = os.path.getsize(model) / 1048576
        print(f"[OK] 語音模型 {WHISPER_FILE}（{mb:.1f} MB）")
    else:
        print(f"[! ] 語音模型未下載（{WHISPER_FILE}）")
        print(f"     下次啟動遊戲會自動下載，或手動：python voice_fire.py enroll")

    # 4) 個人模板
    m = Matcher()
    if m.loaded:
        print(f"[OK] 個人模板 {len(m.targets)} 個、背景字 {len(m.cohort)} 個")
        print(f"     {m.path}")
    else:
        print("[! ] 未錄個人模板 → 會只靠文字判斷（會較易誤觸）")
        print("     建議：python voice_fire.py enroll")

    # 5) 實測收音（最重要：好多時「裝置存在」但讀到數字靜音）
    print()
    print("--- 實測收音（3 秒，請靜音等佢量底噪）---")
    live = _probe_live_signal()
    if live is None:
        print("[X ] 開唔到麥克風")
        ok = False
    else:
        rate, peak, rms_db = live
        if peak < 1e-4:
            print(f"[X ] 讀到數字靜音（峰值 {peak:.6f} = {_db(peak):.0f}dB）")
            print("     → 麥克風冇送訊號入嚟。常見原因：")
            print("       1. Windows 音效設定 → 輸入 → 揀錯裝置 / 已停用")
            print("       2. 裝置屬性 → 等級 → 已靜音（喇叭圖示有紅斜線）")
            print("       3. 私隱 → 麥克風 → 允許桌面應用程式 = 關")
            print("       4. 實體咪開關 / 耳機插住咗截斷內置咪")
            ok = False
        elif peak < 0.01:
            print(f"[! ] 訊號極弱（峰值 {peak:.4f} = {_db(peak):.0f}dB）")
            print("     → 檢查系統音量 / 麥克風增益，或者講嘢大聲啲")
        else:
            print(f"[OK] 收音正常（{rate} Hz，峰值 {peak:.3f} = {_db(peak):.0f}dB）")

    print()
    print("結論：" + ("全部就緒 ✓" if ok else "有項目要處理，見上面 ✗"))
    return 0 if ok else 1


def _probe_live_signal(seconds: float = 3.0
                       ) -> Optional[tuple[int, float, float]]:
    """實開麥克風量 peak / rms，回傳 (取樣率, 峰值, rms_dB)；失敗回 None。

    逐個取樣率試，取第一個真正收到訊號嘅（呢個就係 VoiceTrigger 揀嘅）。
    """
    try:
        import sounddevice as sd
    except Exception:                                 # noqa: BLE001
        return None
    dev = sd.default.device[0]
    for rate in (SR, 48000, 44100):
        try:
            st = sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                device=dev)
            st.start()
        except Exception:                             # noqa: BLE001
            continue
        try:
            acc = []
            n = int(rate * 0.05)
            for _ in range(max(1, int(seconds / 0.05))):
                b, _ = st.read(n)
                acc.append(np.asarray(b, dtype=np.float32).reshape(-1))
        except Exception:                             # noqa: BLE001
            acc = []
        finally:
            try:
                st.stop()
                st.close()
            except Exception:
                pass
        if not acc:
            continue
        a = np.concatenate(acc)
        a = a[np.isfinite(a)]
        if a.size == 0:
            continue
        peak = float(np.abs(a).max())
        rms_db = _db(float(np.sqrt(np.mean(a.astype(np.float64) ** 2))))
        if peak > 1e-4:
            return rate, peak, rms_db
        last = (rate, peak, rms_db)
        globals().setdefault("_probe_last", last)
    return globals().get("_probe_last")


def cmd_enroll(args: list[str]) -> int:
    """錄製個人模板：5 次「嘭」+ 一組常用單字當背景。"""
    target_word = "嘭"
    n_target = 5
    # 背景字：同「嘭」一樣係單音節，用嚟做 Z-norm 的對照組。
    # 刻意揀同「嘭」讀音 / 口型距離遠嘅字，令分數間隙較闊。
    cohort_words = ["書", "燈", "門", "手", "水", "天", "風", "雨"]

    m = Matcher()
    if m.loaded and "--reset" not in args:
        print(f"已有模板 {len(m.targets)} 個（{m.path}）")
        print("要重新錄就加 --reset")
        return 0
    if "--reset" in args:
        m.targets, m.cohort = [], []

    print("=== 錄製個人模板 ===")
    print("目的：用你自己把聲做「嘭」的基準，令防誤觸更穩。\n")
    print(f"總共會錄 {n_target} 次「{target_word}」+ "
          f"{len(cohort_words)} 個背景單字，大概 2 分鐘。\n")

    for i in range(n_target):
        _speak_hint(target_word, 1.8)
        audio = record(1.8)
        print(" 完成")
        feat = _burst_features(audio)
        if feat is None:
            seg = trim_active(audio)
            dur = len(seg) / float(SR)
            print(f"     ⚠ 呢次錄到 {dur:.2f}s，唔似單音節，跳過（等陣可以重錄）")
            continue
        m.targets.append(feat)
        print(f"     ✓ 第 {len(m.targets)} 個模板")

    if not m.targets:
        print("\n✗ 一個模板都錄唔到。檢查麥克風音量，再試：python voice_fire.py enroll")
        return 1

    print()
    for word in cohort_words:
        _speak_hint(word, 1.8)
        audio = record(1.8)
        print(" 完成")
        feat = _burst_features(audio)
        if feat is None:
            print("     ⚠ 呢次切唔到單音節，跳過")
            continue
        m.cohort.append(feat)

    path = m.save()
    print(f"\n✓ 已儲存：{path}")
    print(f"  模板 {len(m.targets)} 個、背景 {len(m.cohort)} 個")
    print("\n下一步：python voice_fire.py check  （確認狀態）")
    return 0


def cmd_diag(_args: list[str]) -> int:
    """即時診斷：印出每一下音段的分數，方便調門檻。"""
    m = Matcher()
    print("=== 即時診斷 ===")
    if not m.loaded:
        print("⚠ 未錄模板，只會印文字結果。先跑 python voice_fire.py enroll\n")

    spotter = KeywordSpotter()
    if not spotter.load():
        print(f"⚠ 語音模型載入失敗：{spotter.error}")
        print("  只會顯示聲學分數。\n")

    fired = {"n": 0}
    trig = VoiceTrigger(VoiceConfig(cooldown=0.0), lambda: fired.update(n=fired["n"] + 1),
                        verbose=False)
    trig._matcher = m
    trig._spotter = spotter

    print("講「嘭」，同埋講下其他嘢，睇下分別。Ctrl+C 離開。\n")
    try:
        import sounddevice as sd
        frame_n = int(SR * 0.01)
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                            blocksize=frame_n) as stream:
            while True:
                block, _ = stream.read(frame_n)
                burst = trig._seg.push(np.asarray(block, dtype=np.float32).reshape(-1))
                if burst is None:
                    continue
                dur = len(burst) / float(SR)
                text = spotter.text(burst) if spotter.available else ""
                line = f"[{dur:4.2f}s] "
                if m.loaded and MIN_ACTIVE <= dur <= MAX_ACTIVE:
                    d_t, d_c, z = m.score(features(burst))
                    line += f"z={z:+.3f} dTgt={d_t:.3f} "
                line += f"{'命中' if has_keyword(normalise(text)) else '    '} {text!r}"
                print(line)
    except KeyboardInterrupt:
        print("\n收工")
    finally:
        spotter.close()
    return 0


def cmd_listen(_args: list[str]) -> int:
    """純測試：偵測到就印 FIRE，唔開遊戲。"""
    print("=== 監聽測試（唔開遊戲）===")
    print("講「嘭」就印 FIRE。Ctrl+C 離開。\n")
    cfg = VoiceConfig()
    trig = VoiceTrigger(cfg, lambda: print("🔫 FIRE"),
                        verbose=True)
    if not trig.start():
        print(f"\n✗ 啟動失敗：{trig.error}")
        return 1
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n收工")
    finally:
        trig.stop()
        s = trig.stats
        print(f"\n統計：音段 {s.bursts}、開火 {s.fired}、"
              f"太細聲 {s.rejected_quiet}、長度不符 {s.rejected_duration}、"
              f"文字不符 {s.rejected_asr}、聲學不符 {s.rejected_acoustic}、"
              f"冷卻 {s.rejected_cooldown}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd = args[0] if args else "check"
    rest = args[1:]
    table = {
        "check": cmd_check,
        "enroll": cmd_enroll,
        "diag": cmd_diag,
        "listen": cmd_listen,
    }
    fn = table.get(cmd)
    if fn is None:
        print(__doc__)
        print(f"未知指令 {cmd!r}；可用：{', '.join(table)}")
        return 2
    return fn(rest)


if __name__ == "__main__":
    raise SystemExit(main())

