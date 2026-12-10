"""hud.py -- AR tactical HUD, threat warnings, magazine readout and emotion trace.

This module only *paints*.  Nothing here opens a window, a webcam or a main
loop; the caller owns the pygame display, the clock and the frame loop.

Public API (backwards compatible)
---------------------------------
Hud(width=1280, height=720, margin=16, chart_window=30.0)
    .draw(surface, state=None, emotion_index=None, fps=0.0,
          dodge_state="none", ammo=0) -> None
    .draw_chart(surface, series, rect, window=None,
                title="EMOTION TRACE") -> pygame.Rect
    .draw_hitmarker(surface, x, y, progress=0.0, headshot=False) -> pygame.Rect | None
    .text(surface, text, pos, size=14, color=WHITE, bold=False,
          anchor="topleft") -> pygame.Rect

Layout rules
------------
* Labels are ASCII and rendered through ``pygame.font.SysFont``.  The threat
  card additionally pairs a Cantonese action word with its English equivalent
  ("閃左 / DODGE L"), but only when a CJK system font is found *and* verified to
  really contain the glyph.  Otherwise the card silently degrades to English
  only -- no font file is shipped and no empty box is ever emitted.
* Threat cards are graded by *time to impact* (``1.0 - t``, the same ``t`` that
  ``zombies.py`` uses to resolve the hit at ``t >= 1.0``) so the player can tell
  at a glance which zombie will land the hit *now* and which is still far away.
* Corner reticles sit on the screen frame; all panels and threat cards are
  inset by ``margin + 52`` px from the screen edge so nothing is clipped at the
  right/bottom border.

Run ``python hud.py`` for a headless self-check (dummy SDL driver, no window).
"""

from __future__ import annotations

import math
import os

import pygame

__all__ = ["Hud"]

# --------------------------------------------------------------------------- #
# palette -- deep ink-blue panels with high-contrast bright edges
# --------------------------------------------------------------------------- #
WHITE = (236, 241, 249)
DIM = (146, 158, 176)
FAINT = (88, 100, 120)
PANEL_BG = (8, 14, 28, 202)          # semi-transparent deep ink navy
PANEL_EDGE = (96, 196, 240, 185)     # bright cyan edge
ACCENT = (150, 232, 255)             # brightest highlight (reticles, ticks)
PLOT_BG = (6, 10, 18)
GRID = (32, 40, 54)

HP_GOOD = (88, 216, 132)
HP_WARN = (255, 196, 66)
HP_BAD = (240, 76, 76)

CYAN = (94, 210, 255)
AMBER = (255, 190, 64)
RED = (255, 96, 96)
GREEN = (96, 226, 158)
GOLD = (255, 214, 92)

EMO_ORDER = ("startle", "frustration", "joy")
EMO_COLOR = {"startle": AMBER, "frustration": RED, "joy": GREEN}
EMO_LABEL = {"startle": "STARTLE", "frustration": "FRUSTRATION", "joy": "JOY"}

DIRECTIONS = ("left", "right", "high", "low")
DODGE_TEXT = {
    "none": "STANDING",
    "left": "DODGE L",
    "right": "DODGE R",
    "duck": "DUCK",
    "lean": "LEAN",
}
DODGE_COLOR = {
    "none": DIM,
    "left": CYAN,
    "right": CYAN,
    "duck": AMBER,
    "lean": GREEN,
}

# what the player must physically do to avoid each attack direction
#
# [改動] "low" 提示由 "SIDE/DUCK" 改成 "DUCK"，ACTION_CANTON 由「側身」
# 改成「低頭」。原因：zombies.DODGE_RULE["low"] 已由
# ("lean", "duck", "left", "right") 收窄成 ("duck",) —— 側身唔再算數。
# 提示必須同判定一致，唔可以叫玩家做一個冇用嘅動作。
ACTION_HINT = {
    "left": "DODGE L",
    "right": "DODGE R",
    "high": "DUCK",
    "low": "DUCK",
}

#: Cantonese action word shown *above* the English hint on a CRITICAL card, so a
#: player who does not read English still knows what to do.  Only drawn when a
#: CJK system font is found AND verified to contain these glyphs.
ACTION_CANTON = {
    "left": "閃左",
    "right": "閃右",
    "high": "低頭",
    "low": "低頭",
}

#: Short plain-language label for the direction, drawn on the right of the card
#: header so the card reads "CRITICAL .......... 左邊" rather than a bare arrow.
DIRECTION_WORD = {
    "left": "FROM L",
    "right": "FROM R",
    "high": "OVERHEAD",
    "low": "LOW SWEEP",
}

#: Cantonese name for the side the hit comes from -- paired with the English
#: above so "which way" is readable even without English.  Same font guard as
#: `ACTION_CANTON`: skipped entirely when no verified CJK font exists.
DIRECTION_CANTON = {
    "left": "左邊",
    "right": "右邊",
    "high": "上面",
    "low": "下面",
}

# --------------------------------------------------------------------------- #
# urgency grading for the threat cards
#
# ``zombies.py`` advances ``t`` from 0.0 to 1.0 over ``duration`` (4.2 - 7.0 s)
# and resolves the hit at ``t >= 1.0``, so ``t`` is *normalised progress*, not
# seconds: the real heads-up is ``(1.0 - t) * duration`` ~= 1.2 - 2.0 s at the
# CRITICAL threshold.  ``scale`` is tied to it as ``scale = 0.15 + 1.0 * t``, so
# the thresholds below are kept consistent between the two fields.
#
#   t >= 0.72  (scale >= 0.87)  -> CRITICAL: move in the next ~1.2-2.0 s
#   t >= 0.45  (scale >= 0.60)  -> NEAR: it is coming, get ready
#   t >= 0.22  (scale >= 0.37)  -> FAR: corner chip only
#   below that                  -> IDLE: nothing is drawn at all
WARN_CRIT_T = 0.72        # t     >= this            -> CRITICAL
WARN_NEAR_T = 0.45        # t     >= this (but < c)  -> NEAR
WARN_HINT_T = 0.22        # t     >= this (but < n)  -> FAR chip
WARN_CRIT_SCALE = 0.87    # scale >= this            -> CRITICAL
WARN_NEAR_SCALE = 0.60    # scale >= this (but < c)  -> NEAR
WARN_HINT_SCALE = 0.37    # scale >= this (but < n)  -> FAR chip
WARN_LEVELS = ("CRITICAL", "NEAR", "FAR")
URGENCY_COLOR = {"CRITICAL": RED, "NEAR": AMBER, "FAR": CYAN}
#: card size in 720p design pixels -- multiplied by the layout scale ``k``
URGENCY_CARD = {"CRITICAL": (264, 138), "NEAR": (196, 70), "FAR": (140, 44)}

#: CJK families we try, in order, for the bilingual action word.
CJK_FONT_CANDIDATES = (
    "microsoftyahei",
    "microsoftjhenghei",
    "microsoftyaheimicrosoftyaheiui",
    "msyh",
    "simhei",
    "dengxian",
    "simsun",
    "nsimsun",
    "fangsong",
    "kaiti",
    "pingfangsc",
    "stheiti",
    "heiti",
    "notosanscjksc",
    "notosanscjkhk",
    "notosansmonocjksc",
    "sourcehansanssc",
    "arialunicodems",
    "droidsansfallback",
)
#: cheap filter for the fallback scan over every installed family
CJK_NAME_HINTS = ("yahei", "jhenghei", "hei", "song", "ming", "kai", "gothic",
                  "pingfang", "notosanscjk", "sourcehan", "han", "cjk")
#: every character the cards can emit -- all must be present in the font
CJK_PROBE = "閃右左低頭側身邊上面"

SAFE_INSET = 52          # extra inset (px @720p) that keeps edge warnings clear
#: width (720p px) of the emotion chart that ``main.py`` paints in the
#: bottom-left corner *after* the HUD.  The bottom-centre LOW card is nudged to
#: the right of this strip so the chart never paints over it.
CHART_RESERVE_W = 548
MAG_SLOTS = 6            # bullet slots in the magazine readout


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _clamp01(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def _num(value, default=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


def _fade(color, factor):
    """Scale an RGB colour towards black (used for pulsing / glow)."""
    factor = max(0.0, min(1.0, float(factor)))
    return tuple(int(max(0, min(255, c * factor))) for c in color[:3])


def _risk_color(scale):
    if scale >= 0.7:
        return RED
    if scale >= 0.4:
        return AMBER
    return CYAN


def _warn_level(scale, t=0.0, attacking=False):
    """Grade one zombie's attack as ``CRITICAL`` / ``NEAR`` / ``FAR`` / ``IDLE``.

    ``t`` is *normalised* progress (0.0 -> 1.0 over the zombie's ``duration``)
    and ``zombies.py`` resolves the hit at ``t >= 1.0``, so ``t`` is the best
    "when do I have to move" signal available here.  ``scale`` is tied to it as
    ``scale = 0.15 + 1.0 * t`` and only acts as a fallback for callers that
    cannot supply ``t``.  ``IDLE`` means "too far away to bother showing".
    Never raises on odd input.
    """
    try:
        s = _num(scale, 0.0)
        p = _num(t, 0.0)
        if bool(attacking):
            return "CRITICAL"
        if p >= WARN_CRIT_T or s >= WARN_CRIT_SCALE:
            return "CRITICAL"
        if p >= WARN_NEAR_T or s >= WARN_NEAR_SCALE:
            return "NEAR"
        if p >= WARN_HINT_T or s >= WARN_HINT_SCALE:
            return "FAR"
        return "IDLE"
    except Exception:
        return "IDLE"


def _impact_fraction(scale, t=0.0):
    """0.0 at the CRITICAL threshold -> 1.0 when the hit actually lands.

    Drives the CRITICAL card's fill bar: it sweeps from empty to full over the
    last stretch of the dive, so the player can *see* the hit closing in.
    """
    try:
        p = (_num(t, 0.0) - WARN_CRIT_T) / max(1e-6, 1.0 - WARN_CRIT_T)
        s = (_num(scale, 0.0) - WARN_CRIT_SCALE) / max(1e-6, 1.15 - WARN_CRIT_SCALE)
        return _clamp01(max(p, s))
    except Exception:
        return 0.0


def _ammo_pair(ammo):
    """Accept ``12``, ``(12, 30)``, ``[12, 30]`` or ``{"mag":12,"cap":30}``."""
    if isinstance(ammo, dict):
        cur = ammo.get("mag", ammo.get("ammo", ammo.get("current", 0)))
        cap = ammo.get("cap", ammo.get("max", ammo.get("size", 0)))
        return int(_num(cur)), int(_num(cap))
    if isinstance(ammo, (tuple, list)):
        if len(ammo) >= 2:
            return int(_num(ammo[0])), int(_num(ammo[1]))
        if len(ammo) == 1:
            return int(_num(ammo[0])), 0
        return 0, 0
    if isinstance(ammo, (int, float)):
        return int(_num(ammo)), 0
    return 0, 0


def _series_points(series):
    """Turn ``[(t, startle, frustration, joy), ...]`` into clean float tuples."""
    points = []
    for item in series or ():
        try:
            if isinstance(item, dict):
                t = _num(item.get("t", 0.0))
                s = _num(item.get("startle", 0.0))
                f = _num(item.get("frustration", 0.0))
                j = _num(item.get("joy", 0.0))
            elif isinstance(item, (tuple, list)) and len(item) >= 4:
                t, s, f, j = (_num(item[0]), _num(item[1]), _num(item[2]), _num(item[3]))
            else:
                continue
        except (TypeError, ValueError):
            continue
        points.append((t, s, f, j))
    points.sort(key=lambda p: p[0])
    return points


class Hud:
    """Draws the 2D AR overlay on top of the camera / zombie scene."""

    def __init__(self, width=1280, height=720, margin=16, chart_window=30.0):
        pygame.font.init()
        self.width = int(width)
        self.height = int(height)
        self.margin = int(margin)
        self.chart_window = float(chart_window)
        self._fonts = {}
        self._text_cache = {}
        self._panel_cache = {}
        self._cjk_fonts = {}
        self._cjk_path_tried = False
        self._cjk_path = None
        self._cjk_ok = False

    # -- resources ---------------------------------------------------------- #
    def _font(self, size, bold=False):
        key = (int(size), bool(bold))
        font = self._fonts.get(key)
        if font is None:
            font = pygame.font.SysFont(
                "segoeui,arial,helvetica,dejavusans,freesans", int(size), bold=bool(bold)
            )
            self._fonts[key] = font
        return font

    @staticmethod
    def _font_has_cjk(font):
        """True only when ``font`` really draws every glyph in ``CJK_PROBE``.

        A missing glyph usually falls back to the font's ``notdef`` box, which
        for the same font renders byte-identically to a private-use codepoint
        such as ``\ue000``.  Comparing the two catches that case, and an empty
        surface catches fonts that silently draw nothing.
        """
        try:
            ref = font.render("\ue000", True, (255, 255, 255))
            ref_bytes = pygame.image.tostring(ref, "RGBA")
            for ch in CJK_PROBE:
                surf = font.render(ch, True, (255, 255, 255))
                if surf.get_width() <= 1 or surf.get_height() <= 1:
                    return False
                if surf.get_size() == ref.get_size():
                    if pygame.image.tostring(surf, "RGBA") == ref_bytes:
                        return False
            return True
        except Exception:
            return False

    def _find_cjk_path(self):
        """Locate a system CJK font file once; ``None`` when there is none."""
        if self._cjk_path_tried:
            return self._cjk_path
        self._cjk_path_tried = True
        try:
            found = []
            for family in CJK_FONT_CANDIDATES:
                try:
                    path = pygame.font.match_font(family)
                except Exception:
                    path = None
                if path:
                    found.append(path)
            if not found:
                # last resort: scan installed families for a CJK-sounding name
                for name in pygame.font.get_fonts():
                    low = str(name).lower()
                    if any(hint in low for hint in CJK_NAME_HINTS):
                        try:
                            path = pygame.font.match_font(low)
                        except Exception:
                            path = None
                        if path:
                            found.append(path)
            seen = set()
            for path in found:
                if path in seen:
                    continue
                seen.add(path)
                try:
                    probe = pygame.font.Font(path, 20)
                except Exception:
                    continue
                if self._font_has_cjk(probe):
                    self._cjk_path = path
                    self._cjk_ok = True
                    break
        except Exception:
            self._cjk_path, self._cjk_ok = None, False
        return self._cjk_path

    def _cjk_font(self, size, bold=False):
        """A CJK-capable font at ``size``, or ``None`` to fall back to ASCII."""
        key = (int(size), bool(bold))
        if key in self._cjk_fonts:
            return self._cjk_fonts[key]
        font = None
        try:
            path = self._find_cjk_path()
            if path:
                cand = pygame.font.Font(path, max(9, int(size)))
                try:
                    cand.set_bold(bool(bold))
                except Exception:
                    pass
                if self._font_has_cjk(cand):
                    font = cand
        except Exception:
            font = None
        self._cjk_fonts[key] = font
        return font

    def _render_cjk(self, text, size, color, bold=False):
        """Cached CJK render, or ``None`` when no usable CJK font exists."""
        font = self._cjk_font(size, bold)
        if font is None:
            return None
        key = ("cjk", str(text), int(size), bool(bold), tuple(color[:3]))
        surf = self._text_cache.get(key)
        if surf is None:
            try:
                surf = font.render(str(text), True, tuple(color[:3]))
            except Exception:
                return None
            if len(self._text_cache) > 512:
                self._text_cache.clear()
            self._text_cache[key] = surf
        return surf

    def _render(self, text, size, color, bold=False):
        key = (str(text), int(size), bool(bold), tuple(color[:3]))
        surf = self._text_cache.get(key)
        if surf is None:
            surf = self._font(size, bold).render(str(text), True, tuple(color[:3]))
            if len(self._text_cache) > 512:
                self._text_cache.clear()
            self._text_cache[key] = surf
        return surf

    def text(self, surface, text, pos, size=14, color=WHITE, bold=False, anchor="topleft"):
        """Blit one cached label; returns the placed rect."""
        surf = self._render(text, size, color, bold)
        rect = surf.get_rect()
        setattr(rect, anchor, (int(pos[0]), int(pos[1])))
        surface.blit(surf, rect)
        return rect

    @staticmethod
    def _grid(surface, surface_h):
        k = max(0.6, min(2.4, surface_h / 720.0))
        return k

    # -- primitives --------------------------------------------------------- #
    def _panel(self, surface, rect, bg=PANEL_BG, edge=PANEL_EDGE, radius=9, accent=None):
        """Ink panel with a bright rim. Cached when the style is static."""
        rect = pygame.Rect(rect)
        if rect.w <= 0 or rect.h <= 0:
            return rect
        radius = max(0, int(radius))
        key = (
            rect.w,
            rect.h,
            tuple(bg) if bg is not None else None,
            tuple(edge) if edge is not None else None,
            radius,
            tuple(accent) if accent is not None else None,
        )
        layer = self._panel_cache.get(key)
        if layer is None:
            layer = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
            if bg is not None:
                pygame.draw.rect(layer, bg, layer.get_rect(), border_radius=radius)
            if edge is not None:
                pygame.draw.rect(layer, edge, layer.get_rect(), 1, border_radius=radius)
            if accent is not None:
                tick = max(2, min(4, rect.h // 26))
                arm = max(6, min(rect.w, rect.h) // 3)
                pygame.draw.line(layer, accent, (1, 1), (arm, 1), tick)
                pygame.draw.line(layer, accent, (1, 1), (1, arm), tick)
                pygame.draw.line(layer, accent, (rect.w - arm - 1, rect.h - 2), (rect.w - 2, rect.h - 2), tick)
                pygame.draw.line(layer, accent, (rect.w - 2, rect.h - arm - 1), (rect.w - 2, rect.h - 2), tick)
            if len(self._panel_cache) > 96:
                self._panel_cache.clear()
            self._panel_cache[key] = layer
        surface.blit(layer, rect.topleft)
        return rect

    def _bar(self, surface, rect, fraction, color, back=(36, 42, 54, 230), radius=5):
        rect = pygame.Rect(rect)
        if rect.w <= 0 or rect.h <= 0:
            return rect
        layer = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        pygame.draw.rect(layer, back, layer.get_rect(), border_radius=radius)
        frac = _clamp01(fraction)
        if frac > 0.0:
            w = max(2, int(round(rect.w * frac)))
            pygame.draw.rect(layer, color, pygame.Rect(0, 0, w, rect.h), border_radius=radius)
        surface.blit(layer, rect.topleft)
        return rect

    @staticmethod
    def _hline(surface, x0, x1, y, color):
        x0, x1 = int(x0), int(x1)
        if x1 > x0:
            pygame.draw.line(surface, color, (x0, int(y)), (x1, int(y)), 1)

    def _arrow(self, surface, direction, cx, cy, size, color, phase):
        """One inward-pointing chevron built from two triangles."""
        a = max(6.0, float(size))
        if direction == "left":
            outer = [(cx + a * 1.7, cy), (cx - a * 0.15, cy - a * 0.95), (cx - a * 0.15, cy + a * 0.95)]
            inner = [(cx + a * 0.95, cy), (cx - a * 0.25, cy - a * 0.55), (cx + a * 0.25, cy + a * 0.55)]
        elif direction == "right":
            outer = [(cx - a * 1.7, cy), (cx + a * 0.15, cy - a * 0.95), (cx + a * 0.15, cy + a * 0.95)]
            inner = [(cx - a * 0.95, cy), (cx + a * 0.25, cy - a * 0.55), (cx + a * 0.25, cy + a * 0.55)]
        elif direction == "high":
            outer = [(cx, cy + a * 1.7), (cx - a * 0.95, cy - a * 0.15), (cx + a * 0.95, cy - a * 0.15)]
            inner = [(cx, cy + a * 0.95), (cx - a * 0.55, cy + a * 0.25), (cx + a * 0.55, cy + a * 0.25)]
        else:  # "low"
            outer = [(cx, cy - a * 1.7), (cx - a * 0.95, cy + a * 0.15), (cx + a * 0.95, cy + a * 0.15)]
            inner = [(cx, cy - a * 0.95), (cx - a * 0.55, cy - a * 0.25), (cx + a * 0.55, cy - a * 0.25)]
        pygame.draw.polygon(surface, _fade(color, 0.30 + 0.30 * phase), outer)
        pygame.draw.polygon(surface, _fade(color, 0.80 + 0.20 * phase), inner)

    # -- AR frame ------------------------------------------------------------ #
    def _draw_frame(self, surface, w, h, k, pulse):
        """Corner reticles + edge ticks: the AR viewfinder frame."""
        px = lambda v: max(1, int(round(v * k)))  # noqa: E731
        inset = px(7)
        arm = px(46)
        t = max(2, px(2))

        # faint outer hairline
        pygame.draw.rect(
            surface,
            (34, 64, 92),
            pygame.Rect(px(3), px(3), max(1, w - px(6)), max(1, h - px(6))),
            1,
        )

        bright = _fade(ACCENT, 0.58 + 0.22 * pulse)
        glow = _fade(ACCENT, 0.20 + 0.08 * pulse)
        corners = (
            (inset, inset, 1, 1),
            (w - inset - 1, inset, -1, 1),
            (inset, h - inset - 1, 1, -1),
            (w - inset - 1, h - inset - 1, -1, -1),
        )
        for x, y, sx, sy in corners:
            pygame.draw.line(surface, glow, (x, y), (x + sx * arm, y), t * 3)
            pygame.draw.line(surface, glow, (x, y), (x, y + sy * arm), t * 3)
            pygame.draw.line(surface, bright, (x, y), (x + sx * arm, y), t)
            pygame.draw.line(surface, bright, (x, y), (x, y + sy * arm), t)
            # inner notch tick
            pygame.draw.line(
                surface,
                _fade(ACCENT, 0.40),
                (x + sx * px(8), y + sy * px(4)),
                (x + sx * px(8), y + sy * px(16)),
                1,
            )

        # centre edge ticks (top / bottom / left / right)
        midx, midy = w // 2, h // 2
        tick = px(20)
        for y in (px(5), h - px(5) - 1):
            pygame.draw.line(surface, _fade(ACCENT, 0.45), (midx - tick, y), (midx + tick, y), 1)
        for x in (px(5), w - px(5) - 1):
            pygame.draw.line(surface, _fade(ACCENT, 0.45), (x, midy - tick), (x, midy + tick), 1)

    # -- magazine ------------------------------------------------------------ #
    def _bullet_slots(self, surface, x, y, mag, cap, k, pulse):
        """Six solid / hollow bullet slots; returns the row rect."""
        px = lambda v: max(1, int(round(v * k)))  # noqa: E731
        sw, sh, gap = px(9), px(15), px(5)
        mag = max(0, int(mag))
        cap = max(0, int(cap))

        if cap > 0:
            ratio = _clamp01(float(mag) / float(cap))
            filled = int(round(MAG_SLOTS * ratio))
            if mag > 0 and filled < 1:
                filled = 1
        else:
            filled = min(MAG_SLOTS, mag)
        filled = max(0, min(MAG_SLOTS, filled))

        if mag <= 0:
            solid = _fade(RED, 0.55 + 0.45 * pulse)
        elif cap > 0 and mag <= max(1, cap // 6):
            solid = RED
        else:
            solid = AMBER
        hollow_edge = _fade(RED, 0.35 + 0.45 * pulse) if mag <= 0 else (78, 96, 120)

        row = pygame.Rect(x, y, MAG_SLOTS * sw + (MAG_SLOTS - 1) * gap, sh)
        for i in range(MAG_SLOTS):
            cell = pygame.Rect(x + i * (sw + gap), y, sw, sh)
            if i < filled:
                pygame.draw.rect(surface, solid, cell, border_radius=max(1, px(2)))
                pygame.draw.line(
                    surface,
                    _fade(WHITE, 0.85),
                    (cell.x + max(1, px(2)), cell.y + max(1, px(2))),
                    (cell.x + max(1, px(2)), cell.y + sh // 3),
                    1,
                )
            else:
                pygame.draw.rect(surface, (16, 22, 34), cell, border_radius=max(1, px(2)))
                pygame.draw.rect(surface, hollow_edge, cell, 1, border_radius=max(1, px(2)))
        return row

    # -- main HUD ----------------------------------------------------------- #
    def draw(self, surface, state=None, emotion_index=None, fps=0.0, dodge_state="none", ammo=0):
        """Paint the whole overlay for one frame (never raises on odd input)."""
        state = state if isinstance(state, dict) else {}
        emotion_index = emotion_index if isinstance(emotion_index, dict) else {}
        if isinstance(dodge_state, dict):
            dodge_state = dodge_state.get("state", "none")
        dodge_state = str(dodge_state or "none").lower()
        if dodge_state not in DODGE_TEXT:
            dodge_state = "none"

        w, h = surface.get_size()
        k = self._grid(surface, h)
        px = lambda v: max(1, int(round(v * k)))  # noqa: E731
        fs = lambda v: max(9, int(round(v * k)))  # noqa: E731

        now = pygame.time.get_ticks()
        pulse = 0.5 + 0.5 * math.sin(now * 0.009)

        M = px(self.margin)
        INSET = M + px(SAFE_INSET)      # nothing is drawn closer than this
        PAD = px(10)
        GAP = px(10)

        hp_max = _num(state.get("hp_max", state.get("max_hp", 100.0)), 100.0)
        if hp_max <= 0:
            hp_max = 100.0
        hp = _num(state.get("hp", hp_max), hp_max)
        hp_frac = _clamp01(hp / hp_max)
        hp_color = HP_GOOD if hp_frac > 0.6 else (HP_WARN if hp_frac > 0.3 else HP_BAD)
        score = int(_num(state.get("score", 0)))
        wave = int(_num(state.get("wave", 1)))
        incoming = state.get("incoming") or []
        if not isinstance(incoming, (list, tuple)):
            incoming = []

        threats = {}
        n_in = 0
        for item in incoming:
            if isinstance(item, dict):
                direction = str(item.get("direction", "")).lower()
                scale = _num(item.get("scale", 0.2), 0.2)
                t = _num(item.get("t", 0.0), 0.0)
                attacking = bool(item.get("attacking", False))
                tid = item.get("id")
            elif isinstance(item, str):
                # bare direction with no timing info: still show a far chip so
                # the player knows something is coming, but never over-claim
                direction, scale, t, attacking = item.lower(), WARN_HINT_SCALE, WARN_HINT_T, False
                tid = None
            else:
                continue
            if direction not in DIRECTIONS:
                continue
            n_in += 1
            # keep the most advanced *approach* per direction: the one about to
            # land is the one the player has to react to.
            prev = threats.get(direction)
            if prev is None or (t, scale) > (prev[1], prev[0]):
                threats[direction] = (scale, t, attacking, tid)

        # fold each direction down to the numbers the card needs
        graded = {}
        for direction, (scale, t, attacking, tid) in threats.items():
            graded[direction] = {
                "scale": scale,
                "t": t,
                "level": _warn_level(scale, t, attacking),
                "impact": _impact_fraction(scale, t),
                "attacking": attacking,
                "id": tid,
            }
        urgent = sum(1 for g in graded.values() if g["level"] == "CRITICAL")

        mag, cap = _ammo_pair(ammo)

        # ---- AR frame ---------------------------------------------------- #
        self._draw_frame(surface, w, h, k, pulse)

        # ---- layout ------------------------------------------------------ #
        top_h = px(110)
        left_w = min(px(330), max(px(170), int(w * 0.42)))
        right_w = min(px(310), max(px(170), int(w * 0.40)))
        avail = w - 2 * INSET - 2 * px(14)
        if left_w + right_w > avail:
            half = max(px(120), avail // 2)
            left_w = right_w = half

        # ---- top-left: hp / score / wave --------------------------------- #
        lp = self._panel(surface, pygame.Rect(INSET, INSET, left_w, top_h), accent=_fade(ACCENT, 0.9))

        row1 = lp.y + px(9)
        self.text(surface, "HP", (lp.x + PAD, row1 + px(2)), fs(12), DIM, bold=True)
        bar_x = lp.x + PAD + px(28)
        bar_w = max(px(40), left_w - 2 * PAD - px(28) - px(74))
        self._bar(surface, pygame.Rect(bar_x, row1, bar_w, px(16)), hp_frac, hp_color)
        self.text(
            surface,
            "%d/%d" % (max(0, int(hp)), int(hp_max)),
            (lp.right - PAD, row1 - px(1)),
            fs(13),
            hp_color if hp_frac <= 0.3 else WHITE,
            bold=True,
            anchor="topright",
        )

        row2 = lp.y + px(36)
        self.text(surface, "SCORE", (lp.x + PAD, row2 + px(6)), fs(11), DIM, bold=True)
        self.text(surface, "%d" % score, (lp.x + PAD + px(50), row2 - px(3)), fs(24), WHITE, bold=True)
        self.text(
            surface,
            "WAVE %d" % wave,
            (lp.right - PAD, row2 + px(3)),
            fs(15),
            CYAN,
            bold=True,
            anchor="topright",
        )

        sep_y = lp.y + px(78)
        self._hline(surface, lp.x + PAD, lp.right - PAD, sep_y, (46, 66, 90))
        row3 = sep_y + px(5)
        if hp_frac <= 0.3:
            self.text(surface, "HP CRITICAL", (lp.x + PAD, row3), fs(11), _fade(RED, 0.6 + 0.4 * pulse), bold=True)
        elif hp_frac <= 0.6:
            self.text(surface, "HP LOW", (lp.x + PAD, row3), fs(11), AMBER, bold=True)
        else:
            self.text(surface, "HP STABLE", (lp.x + PAD, row3), fs(11), _fade(GREEN, 0.75), bold=True)
        if n_in:
            self.text(
                surface,
                "%d HOSTILE%s" % (n_in, "" if n_in == 1 else "S"),
                (lp.right - PAD, row3),
                fs(11),
                _fade(RED, 0.7 + 0.3 * pulse),
                bold=True,
                anchor="topright",
            )
        else:
            self.text(surface, "NO CONTACT", (lp.right - PAD, row3), fs(11), FAINT, bold=True, anchor="topright")

        # ---- top-right: fps / ammo / dodge ------------------------------- #
        rp = self._panel(surface, pygame.Rect(w - INSET - right_w, INSET, right_w, top_h), accent=_fade(ACCENT, 0.9))

        rowA = rp.y + px(8)
        self.text(surface, "FPS", (rp.x + PAD, rowA + px(2)), fs(10), DIM, bold=True)
        self.text(surface, "%.1f" % _num(fps, 0.0), (rp.x + PAD + px(30), rowA - px(3)), fs(17), WHITE, bold=True)

        ammo_color = RED if mag <= 0 else WHITE
        ammo_text = "%d/%d" % (mag, cap) if cap > 0 else "%d" % mag
        ammo_rect = self._render(ammo_text, fs(17), ammo_color, True).get_rect(
            topright=(rp.right - PAD, rowA - px(3))
        )
        self.text(surface, "AMMO", (ammo_rect.left - px(8), rowA + px(3)), fs(10), DIM, bold=True, anchor="topright")
        surface.blit(self._render(ammo_text, fs(17), ammo_color, True), ammo_rect)

        self._bullet_slots(surface, rp.x + PAD, rp.y + px(31), mag, cap, k, pulse)

        rowC = rp.y + px(56)
        self.text(surface, "DODGE", (rp.x + PAD, rowC + px(4)), fs(11), DIM, bold=True)
        self.text(
            surface,
            DODGE_TEXT[dodge_state],
            (rp.x + PAD + px(58), rowC),
            fs(16),
            DODGE_COLOR.get(dodge_state, DIM),
            bold=True,
        )
        # trigger/pinch readiness -- only when the caller supplies the fields
        if "armed" in state or "pinch_gap" in state:
            armed = bool(state.get("armed", False))
            self.text(
                surface,
                "READY" if armed else "SHOW GUN",
                (rp.right - PAD, rowC + px(2)),
                fs(11),
                _fade(GREEN, 0.85) if armed else _fade(AMBER, 0.60 + 0.25 * pulse),
                bold=True,
                anchor="topright",
            )

        rowD = rp.y + px(84)
        self._hline(surface, rp.x + PAD, rp.right - PAD, rowD - px(4), (46, 66, 90))
        if mag <= 0:
            # loud reload banner: filled strip across the panel, pulsing
            strip = pygame.Rect(rp.x + PAD, rowD - px(2), max(px(60), right_w - 2 * PAD), px(19))
            sheen = pygame.Surface((strip.w, strip.h), pygame.SRCALPHA)
            pygame.draw.rect(sheen, _fade(AMBER, 0.16 + 0.16 * pulse) + (255,), sheen.get_rect(), border_radius=px(4))
            surface.blit(sheen, strip.topleft)
            pygame.draw.rect(surface, _fade(AMBER, 0.65 + 0.35 * pulse), strip, 1, border_radius=px(4))
            self.text(
                surface,
                "RELOAD: SWIPE UP",
                strip.center,
                fs(12),
                _fade(AMBER, 0.75 + 0.25 * pulse),
                bold=True,
                anchor="center",
            )
        else:
            if n_in:
                self.text(
                    surface,
                    "INCOMING %d" % n_in if not urgent else "HIT INCOMING",
                    (rp.x + PAD, rowD),
                    fs(11),
                    _fade(RED, 0.7 + 0.3 * pulse) if urgent else _fade(AMBER, 0.75),
                    bold=True,
                )
            else:
                self.text(surface, "INCOMING 0", (rp.x + PAD, rowD), fs(11), FAINT, bold=True)
            if cap > 0 and mag <= max(1, cap // 6):
                self.text(
                    surface,
                    "LOW AMMO",
                    (rp.right - PAD, rowD - px(1)),
                    fs(11),
                    _fade(AMBER, 0.7 + 0.3 * pulse),
                    bold=True,
                    anchor="topright",
                )

        # ---- emotion indices --------------------------------------------- #
        emo_h = px(106)
        emo_y = min(INSET + top_h + GAP, max(INSET, h - emo_h - INSET))
        ep = self._panel(surface, pygame.Rect(w - INSET - right_w, emo_y, right_w, emo_h), accent=None)
        self.text(surface, "EMOTION INDEX", (ep.x + PAD, ep.y + px(8)), fs(10), DIM, bold=True)

        row_y = ep.y + px(26)
        step = px(25)
        label_off = px(86)
        bar_w = max(px(30), right_w - 2 * PAD - label_off - px(42))
        for key in EMO_ORDER:
            color = EMO_COLOR[key]
            value = _clamp01(emotion_index.get(key, 0.0))
            self.text(surface, EMO_LABEL[key], (ep.x + PAD, row_y + px(3)), fs(10), color, bold=True)
            self._bar(
                surface,
                pygame.Rect(ep.x + PAD + label_off, row_y + px(4), bar_w, px(9)),
                value,
                color,
                back=(34, 40, 52, 220),
            )
            self.text(
                surface,
                "%.2f" % value,
                (ep.right - PAD, row_y + px(1)),
                fs(11),
                WHITE,
                bold=True,
                anchor="topright",
            )
            row_y += step

        # ---- threat warnings --------------------------------------------- #
        # keep the side cards clear of the panels that are already on screen
        warn_limits = {
            "left": int(INSET + top_h + GAP),
            "right": int(max(INSET + top_h + GAP, ep.bottom + GAP)),
            "high": int(INSET + top_h + GAP),
        }
        self._draw_incoming(surface, graded, w, h, k, pulse, warn_limits)

    # -- threat warning cards ------------------------------------------------ #
    def _card_rect(self, direction, level, w, h, k, limits=None):
        """Where the card for ``direction`` at ``level`` lives on screen.

        ``limits`` carries the lowest y that is still clear of the panels above
        (``{"left": y, "right": y, "high": y}``) so a card never lands on top of
        the HP / stats / emotion panels on a small window.
        """
        px = lambda v: max(1, int(round(v * k)))  # noqa: E731
        gap = px(self.margin) + px(SAFE_INSET)      # >= margin + 52 px from the edge
        limits = limits if isinstance(limits, dict) else {}
        dw, dh = URGENCY_CARD.get(level, URGENCY_CARD["NEAR"])
        card_w = min(px(dw), max(px(96), w - 2 * gap))
        card_h = px(dh)
        card_h = min(card_h, max(px(30), h - 2 * px(12)))

        def clamp_y(y, key, ceiling=None):
            lo = int(limits.get(key, 0) or 0)
            hi = h - gap - card_h
            if ceiling is not None:
                hi = min(hi, int(ceiling))
            if hi < lo:
                lo = hi
            return max(px(4), min(max(y, lo), hi))

        if direction == "right":
            y = clamp_y(int(h * 0.5) - card_h // 2, "right")
            rect = pygame.Rect(w - gap - card_w, y, card_w, card_h)
        elif direction == "left":
            y = clamp_y(int(h * 0.5) - card_h // 2, "left")
            rect = pygame.Rect(gap, y, card_w, card_h)
        elif direction == "high":
            # top centre, but below the top panels and above the middle
            y = clamp_y(px(12), "high", ceiling=max(px(12), int(h * 0.5) - card_h))
            rect = pygame.Rect((w - card_w) // 2, y, card_w, card_h)
        else:  # "low"
            # bottom centre, shifted right of main.py's emotion chart so the two
            # never overlap (the chart is painted after this HUD frame)
            y = max(px(12), h - px(12) - card_h)
            chart_right = px(self.margin) + px(CHART_RESERVE_W) + px(10)
            cx = (w + chart_right) // 2 if chart_right + card_w <= w - gap else w // 2
            x = max(gap, min(cx - card_w // 2, w - gap - card_w))
            rect = pygame.Rect(x, y, card_w, card_h)
        return rect

    def _fit_font(self, text, size, color, bold, avail, floor=10):
        """Shrink ``size`` until ``text`` fits ``avail`` px (never below floor)."""
        size = int(size)
        while size > floor:
            try:
                if self._render(text, size, color, bold).get_width() <= avail:
                    break
            except Exception:
                break
            size -= 1
        return max(floor, size)

    def _fit_cjk_font(self, text, size, color, bold, avail, floor=10):
        """Same as `_fit_font` but through the CJK renderer."""
        size = int(size)
        while size > floor:
            try:
                surf = self._render_cjk(text, size, color, bold)
                if surf is None or surf.get_width() <= avail:
                    break
            except Exception:
                break
            size -= 1
        return max(floor, size)

    def _warning_card(self, surface, direction, scale, w, h, k, pulse, info=None, limits=None):
        """One threat card, sized and coloured by its urgency level.

        ``info`` is the graded dict built in `draw`; when it is missing (old
        callers, direct calls) the level is derived from ``scale`` alone so the
        method keeps working.
        """
        try:
            return self._warning_card_impl(surface, direction, scale, w, h, k, pulse, info, limits)
        except Exception:
            # the HUD must never take the main loop down for a bad threat entry
            return None

    def _warning_card_impl(self, surface, direction, scale, w, h, k, pulse, info, limits=None):
        px = lambda v: max(1, int(round(v * k)))  # noqa: E731
        fs = lambda v: max(9, int(round(v * k)))  # noqa: E731

        direction = str(direction).lower()
        if direction not in ACTION_HINT:
            return None

        info = info if isinstance(info, dict) else {}
        scale = _num(scale, info.get("scale", 0.0))
        t = _num(info.get("t", 0.0), 0.0)
        attacking = bool(info.get("attacking", False))
        level = info.get("level")
        if level not in URGENCY_CARD:
            level = _warn_level(scale, t, attacking)
        if level == "IDLE":
            return None           # nothing to warn about yet
        impact = _clamp01(info.get("impact", _impact_fraction(scale, t)))
        color = URGENCY_COLOR.get(level, CYAN)
        critical = level == "CRITICAL"
        near = level == "NEAR"

        rect = self._card_rect(direction, level, w, h, k, limits)

        # a CRITICAL card breathes faster as the hit closes in (0.85 -> 1.0)
        if critical:
            speed = 0.020 + 0.045 * impact
            hot_pulse = 0.5 + 0.5 * math.sin(pygame.time.get_ticks() * speed)
        else:
            hot_pulse = 0.5 + 0.5 * pulse

        if critical:
            bg = (34, 8, 12, 232)
            edge = _fade(RED, 0.50 + 0.50 * hot_pulse)
        elif near:
            bg = (26, 18, 8, 214)
            edge = _fade(AMBER, 0.55 + 0.35 * hot_pulse)
        else:
            bg = PANEL_BG
            edge = _fade(CYAN, 0.55)

        card = self._panel(surface, rect, bg=bg, edge=edge, radius=px(8), accent=None)

        if critical:
            # triple frame + outer glow ring: unmissable at a glance
            for i, alpha in ((0, 0.85), (px(3), 0.45), (px(6), 0.20)):
                r = card.inflate(i * 2, i * 2)
                pygame.draw.rect(
                    surface,
                    _fade(RED, alpha * (0.45 + 0.55 * hot_pulse)),
                    r,
                    max(1, px(2) if i == 0 else 1),
                    border_radius=px(9),
                )
        elif near:
            pygame.draw.rect(surface, _fade(AMBER, 0.55), card, 2, border_radius=px(8))

        # chevron in its own gutter on the left of the card, pointing inward
        gutter = px(40) if critical else px(30)
        a_size = (px(13) if critical else px(9)) * (0.8 + 0.5 * _clamp01(scale))
        self._arrow(surface, direction, card.x + gutter // 2 + px(4), card.centery,
                    a_size, color, hot_pulse)

        x0 = card.x + gutter + px(4)
        avail = max(px(24), card.right - px(10) - x0)

        # -- header row: urgency word + where it comes from ---------------- #
        head_color = _fade(color, 0.85 + 0.15 * hot_pulse) if critical else _fade(color, 0.85)
        head_size = fs(11) if critical else fs(10)
        tag = level if (critical or near) else ""
        if tag:
            self.text(surface, tag, (x0, card.y + px(6)), head_size, head_color, bold=True)
        # "which side" on the right of the header; Cantonese appended when the
        # CRTICIAL card has a working CJK font, English alone otherwise
        side = DIRECTION_WORD.get(direction, direction.upper())
        side_cjk = DIRECTION_CANTON.get(direction, "")
        side_size = head_size
        side_surf = None
        if critical and side_cjk and self._cjk_font(side_size, False) is not None:
            side_surf = self._render_cjk(side_cjk, side_size, _fade(color, 0.70), False)
        side_w = self._render(side, side_size, _fade(color, 0.70)).get_width()
        total_w = side_w + (side_surf.get_width() + px(3) if side_surf is not None else 0)
        if total_w <= avail:
            if side_surf is not None:
                surface.blit(side_surf, (card.right - px(10) - side_surf.get_width(), card.y + px(6)))
                self.text(surface, side,
                          (card.right - px(10) - side_surf.get_width() - px(3), card.y + px(6)),
                          side_size, _fade(color, 0.70), anchor="topright")
            else:
                self.text(surface, side, (card.right - px(10), card.y + px(6)),
                          side_size, _fade(color, 0.70), anchor="topright")
        else:
            self.text(surface, side, (card.right - px(10), card.y + px(6)),
                      side_size, _fade(color, 0.70), anchor="topright")

        # -- the action instruction (the whole point of the card) ---------- #
        action = ACTION_HINT[direction]
        cantonese = ACTION_CANTON.get(direction, "")

        if critical:
            # Cantonese first -- a player who does not read English still gets
            # it -- with the English wording directly underneath.
            text_top = card.y + px(24)
            bar_y = card.bottom - px(12)
            inner_h = max(px(20), bar_y - px(4) - text_top)
            cjk = None
            cjk_size = 0
            if cantonese:
                cjk_size = self._fit_cjk_font(
                    cantonese, fs(30), _fade(color, 0.85 + 0.15 * hot_pulse), True, avail, floor=fs(12)
                )
                if self._cjk_font(cjk_size, True) is not None:
                    cjk = self._render_cjk(
                        cantonese, cjk_size, _fade(color, 0.85 + 0.15 * hot_pulse), True
                    )
            if cjk is not None:
                # fit the pair into the space we actually have
                en_size = self._fit_font(action, fs(22), WHITE, True, avail, floor=fs(10))
                total = cjk.get_height() + px(1) + self._render(action, en_size, WHITE, True).get_height()
                if total > inner_h:
                    shrink = max(0.55, (inner_h - px(12)) / float(max(1, total)))
                    cjk_size = max(fs(11), int(cjk_size * shrink))
                    en_size = max(fs(9), int(en_size * shrink))
                    cjk = self._render_cjk(
                        cantonese, cjk_size, _fade(color, 0.85 + 0.15 * hot_pulse), True
                    )
                if cjk is not None:
                    surface.blit(cjk, (x0, text_top))
                    self.text(
                        surface,
                        action,
                        (x0, text_top + cjk.get_height() + px(1)),
                        en_size,
                        _fade(WHITE, 0.92 + 0.08 * hot_pulse),
                        bold=True,
                    )
            else:
                # no CJK font on this machine: English only, still enormous
                en_size = self._fit_font(action, fs(34), WHITE, True, avail, floor=fs(12))
                self.text(surface, action, (x0, text_top), en_size, _fade(WHITE, 0.92 + 0.08 * hot_pulse),
                          bold=True)
        elif near:
            size = self._fit_font(action, fs(18), WHITE, True, avail, floor=fs(10))
            self.text(surface, action, (x0, card.y + px(24)), size, _fade(AMBER, 0.92), bold=True)
        else:
            size = self._fit_font(action, fs(13), WHITE, True, avail, floor=fs(9))
            self.text(surface, action, (x0, card.y + px(22)), size, _fade(CYAN, 0.85), bold=True)

        # -- how soon it lands -------------------------------------------- #
        bar = pygame.Rect(x0, card.bottom - px(11), avail, px(6) if critical else px(4))
        if critical:
            # fills 0 -> 1 over the last quarter second before the hit lands
            self._bar(surface, bar, impact, _fade(color, 0.70 + 0.30 * hot_pulse),
                      back=(46, 14, 18, 235), radius=2)
            tick = bar.x + int(bar.w * impact)
            pygame.draw.line(
                surface, _fade(WHITE, 0.75 + 0.25 * hot_pulse),
                (tick, bar.y - px(2)), (tick, bar.bottom + px(2)), max(1, px(2)),
            )
            if impact >= 0.92:
                self.text(
                    surface,
                    "NOW",
                    (card.right - px(10), card.bottom - px(19)),
                    fs(11),
                    _fade(RED, 0.65 + 0.35 * hot_pulse),
                    bold=True,
                    anchor="bottomright",
                )
        elif near:
            # progress through the whole dive, so NEAR still reads as "closing"
            self._bar(surface, bar, _clamp01(_num(t, 0.0)), color,
                      back=(30, 30, 40, 215), radius=2)
        else:
            self._bar(surface, bar, _clamp01(scale), color, back=(28, 34, 46, 210), radius=2)
        return card

    def _draw_incoming(self, surface, threats, w, h, k, pulse, limits=None):
        """Threat cards, most urgent first; distant ones collapse to a corner chip."""
        if not threats:
            return
        try:
            def rank(item):
                info = item[1] if isinstance(item[1], dict) else {"scale": item[1], "level": "FAR"}
                order = {"CRITICAL": 0, "NEAR": 1, "FAR": 2}.get(info.get("level"), 3)
                # within a level the one closest to landing comes first
                return (order, -_num(info.get("t", 0.0)), -_num(info.get("scale", 0.0)))

            ordered = sorted(threats.items(), key=rank)
            far = []
            shown = []
            for direction, info in ordered:
                level = info.get("level") if isinstance(info, dict) else "FAR"
                if level == "IDLE":
                    continue          # still far away: do not clutter the AR view
                if level == "FAR":
                    far.append((direction, info))
                else:
                    shown.append((direction, info))
            for direction, info in shown:
                scale = _num(info.get("scale", 0.0)) if isinstance(info, dict) else _num(info, 0.0)
                self._warning_card(surface, direction, scale, w, h, k, pulse, info, limits)
            if far:
                self._far_chips(surface, far, w, h, k, pulse)
        except Exception:
            return

    def _far_chips(self, surface, far, w, h, k, pulse):
        """Distinct but tiny corner chips for threats that are still far away."""
        try:
            px = lambda v: max(1, int(round(v * k)))  # noqa: E731
            fs = lambda v: max(9, int(round(v * k)))  # noqa: E731
            gap = px(self.margin) + px(SAFE_INSET)
            cw, ch = px(46), px(30)
            x = w - gap - cw
            # bottom-right corner, stacked upward: the only area that is never
            # claimed by the side cards, the emotion panel or main.py's chart
            y_bottom = h - gap - ch
            for i, (direction, info) in enumerate(far[:4]):
                rect = pygame.Rect(x, y_bottom - i * (ch + px(5)), cw, ch)
                if rect.right > w or rect.left < 0 or rect.top < px(8):
                    continue
                self._panel(surface, rect, bg=(10, 16, 28, 190),
                            edge=_fade(CYAN, 0.45 + 0.15 * pulse), radius=px(6))
                self._arrow(surface, direction, rect.centerx, rect.centery,
                            px(9), _fade(CYAN, 0.55 + 0.25 * pulse), pulse)
        except Exception:
            return

    # -- hit marker ---------------------------------------------------------- #
    def draw_hitmarker(self, surface, x, y, progress=0.0, headshot=False):
        """White X for a body hit, gold double X for a headshot.

        ``progress`` runs 0 (impact) -> 1 (gone); a full marker expands over the
        first 30% then fades out.  Nothing is drawn at progress >= 1.
        """
        p = _clamp01(progress)
        if p >= 1.0:
            return None
        w, h = surface.get_size()
        k = self._grid(surface, h)
        px = lambda v: max(1, int(round(v * k)))  # noqa: E731

        cx = max(0, min(w - 1, int(round(_num(x, 0.0)))))
        cy = max(0, min(h - 1, int(round(_num(y, 0.0)))))
        headshot = bool(headshot)

        grow = min(1.0, p / 0.30) if p > 0.0 else 0.0
        fade = 1.0 if p <= 0.60 else max(0.0, 1.0 - (p - 0.60) / 0.40)
        alpha = max(0, min(255, int(round(255.0 * fade))))
        if alpha <= 0:
            return None

        base = px(26) if headshot else px(19)
        s = max(4.0, base * (0.55 + 0.75 * grow))
        color = GOLD if headshot else WHITE
        t = max(2, px(4) if headshot else px(3))
        pad = int(s * 1.55) + t + px(5)
        layer = pygame.Surface((pad * 2, pad * 2), pygame.SRCALPHA)
        mid = pad

        def stroke(radius, width, alpha_mul, dim=1.0):
            a = max(0, min(255, int(alpha * alpha_mul)))
            col = (_fade(color, dim)[0], _fade(color, dim)[1], _fade(color, dim)[2], a)
            pygame.draw.line(layer, col, (mid - radius, mid - radius), (mid + radius, mid + radius), width)
            pygame.draw.line(layer, col, (mid - radius, mid + radius), (mid + radius, mid - radius), width)

        if headshot:
            # soft glow, bold outer X, tighter inner X -> the "double X"
            stroke(s * 1.12, t + px(4), 0.22)
            stroke(s, t, 1.0)
            stroke(s * 0.50, max(2, t - px(1)), 1.0, dim=1.15)
            pygame.draw.circle(
                layer,
                (color[0], color[1], color[2], max(0, int(alpha * 0.45))),
                (mid, mid),
                int(s * 1.20),
                max(1, t // 2),
            )
        else:
            stroke(s * 1.10, t + px(3), 0.20)
            stroke(s, t, 1.0)

        rect = pygame.Rect(cx - mid, cy - mid, mid * 2, mid * 2)
        surface.blit(layer, rect.topleft)
        return rect

    # -- emotion trace chart ------------------------------------------------- #
    def draw_chart(self, surface, series, rect, window=None, title="EMOTION TRACE"):
        """Three-colour line chart of (t, startle, frustration, joy) samples."""
        r = self._panel(surface, pygame.Rect(rect), bg=(8, 13, 25, 208), accent=_fade(ACCENT, 0.85))
        w, h = surface.get_size()
        k = self._grid(surface, h)
        px = lambda v: max(1, int(round(v * k)))  # noqa: E731
        fs = lambda v: max(9, int(round(v * k)))  # noqa: E731

        self.text(surface, title, (r.x + px(9), r.y + px(6)), fs(10), DIM, bold=True)
        if r.w < px(130) or r.h < px(80):
            return r

        points = _series_points(series)
        plot = pygame.Rect(
            r.x + px(34),
            r.y + px(24),
            r.w - px(34) - px(10),
            r.h - px(24) - px(18),
        )
        if plot.w < px(30) or plot.h < px(24):
            return r
        pygame.draw.rect(surface, PLOT_BG, plot)

        # grid + y labels
        for i in range(5):
            y = int(round(plot.top + plot.h * i / 4.0))
            pygame.draw.line(surface, GRID, (plot.left, y), (plot.right - 1, y), 1)
        for frac, label in ((0.0, "1.0"), (0.5, "0.5"), (1.0, "0.0")):
            y = int(round(plot.top + plot.h * frac))
            self.text(surface, label, (plot.left - px(6), y), fs(9), FAINT, anchor="midright")
        pygame.draw.line(surface, (58, 70, 88), (plot.left, plot.bottom - 1), (plot.right - 1, plot.bottom - 1), 1)

        if not points:
            self.text(
                surface,
                "WAITING FOR EMOTION DATA",
                (plot.centerx, plot.centery),
                fs(10),
                FAINT,
                bold=True,
                anchor="center",
            )
            return r

        t_first, t_last = points[0][0], points[-1][0]
        win = _num(window if window else self.chart_window, 30.0)
        win = max(1.0, win)
        span = t_last - t_first
        if span <= 1e-6:
            # single sample (or all samples on one timestamp): show a full window
            t0, span = t_last - win, win
        elif span > win:
            t0, span = t_last - win, win
        else:
            t0 = t_first
        t1 = t0 + span

        visible = [p for p in points if p[0] >= t0 - 1e-6]
        if len(visible) < len(points):
            # keep the segment that starts just left of the window
            idx = 0
            for i, p in enumerate(points):
                if p[0] <= t0:
                    idx = i
            visible = points[idx:]

        def to_xy(t, v):
            x = plot.left + (t - t0) / span * plot.w
            y = plot.bottom - _clamp01(v) * plot.h
            return (int(round(x)), int(round(y)))

        for key_index, key in enumerate(EMO_ORDER, start=1):
            color = EMO_COLOR[key]
            xy = [to_xy(p[0], p[key_index]) for p in visible]
            if len(xy) >= 2:
                pygame.draw.lines(surface, color, False, xy, px(2))
            elif len(xy) == 1:
                pygame.draw.circle(surface, color, xy[0], max(2, px(2)))
            if xy:
                last = xy[-1]
                pygame.draw.circle(surface, color, last, max(2, px(3)))

        # legend (top-right of the panel)
        legend_w = sum(
            px(9) + px(4) + self._render(EMO_LABEL[key], fs(9), EMO_COLOR[key]).get_width() + px(12)
            for key in EMO_ORDER
        )
        if r.w > legend_w + px(150):
            x = r.right - px(9) - legend_w
            y = r.y + px(8)
            for key in EMO_ORDER:
                color = EMO_COLOR[key]
                pygame.draw.line(surface, color, (x, y + px(4)), (x + px(9), y + px(4)), px(2))
                surf = self._render(EMO_LABEL[key], fs(9), color)
                surface.blit(surf, (x + px(13), y - px(1)))
                x += px(9) + px(4) + surf.get_width() + px(12)

        # x-axis time labels
        self.text(surface, "%.1fs" % t0, (plot.left, plot.bottom + px(3)), fs(9), FAINT, anchor="topleft")
        self.text(surface, "%.1fs" % t1, (plot.right, plot.bottom + px(3)), fs(9), FAINT, anchor="topright")
        self.text(surface, "NOW", (plot.right - px(2), plot.top + px(2)), fs(9), FAINT, anchor="topright")
        return r


# --------------------------------------------------------------------------- #
# self-check:  python hud.py
# Renders the warning cards headless (dummy SDL driver) and asserts the grading
# rules, so a change here can be validated without a window or a webcam.
# --------------------------------------------------------------------------- #
def _selfcheck():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    screen = pygame.display.set_mode((1280, 720))
    hud = Hud(1280, 720)

    def frame(incoming, **state):
        st = {"hp": 70, "hp_max": 100, "score": 100, "wave": 2, "incoming": incoming}
        st.update(state)
        hud.draw(screen, st, {"startle": 0.2, "frustration": 0.1, "joy": 0.4},
                 fps=60.0, dodge_state="none", ammo=(12, 30))

    stage = [
        {"id": 1, "direction": "left", "scale": 0.98, "t": 0.83, "attacking": False},
        {"id": 2, "direction": "right", "scale": 0.66, "t": 0.51, "attacking": False},
        {"id": 3, "direction": "high", "scale": 0.28, "t": 0.34, "attacking": False},
    ]
    assert [_warn_level(i["scale"], i["t"], i["attacking"]) for i in stage] == \
        ["CRITICAL", "NEAR", "FAR"], "grading broke"
    for level, (scale, t) in (("CRITICAL", (0.95, 0.80)), ("NEAR", (0.62, 0.45)),
                              ("FAR", (0.20, 0.34)), ("IDLE", (0.20, 0.05))):
        for direction in DIRECTIONS:
            frame([{"id": 1, "direction": direction, "scale": scale, "t": t, "attacking": False}])
    assert _warn_level(0.30, 0.20, True) == "CRITICAL", "attacking must be CRITICAL"

    for incoming in (None, [], ["left"], ["right", "high", "low", "left"],
                     {}, 0, "left", 3.5,
                     [None, 7, {"direction": "up"}, {}]):
        frame(incoming)
    frame(None)
    frame([{"id": 9, "direction": "left", "scale": "abc", "t": None, "attacking": "yes"},
           {"id": 10, "direction": "low", "scale": float("inf"), "t": float("nan")}])
    hud.draw(screen, None, None, fps=0.0, dodge_state=None, ammo=0)

    for direction in DIRECTIONS:
        for scale, t in ((1.05, 0.97), (0.95, 0.80), (0.62, 0.45), (0.22, 0.34)):
            frame([{"id": 1, "direction": direction, "scale": scale, "t": t,
                    "attacking": t > 0.95}])

    for size in ((1920, 1080), (1280, 720), (800, 600), (640, 480)):
        surf = pygame.display.set_mode(size)
        Hud(*size).draw(surf, {"hp": 50, "incoming": [
            {"id": 1, "direction": "left", "scale": 1.0, "t": 0.95, "attacking": True},
            {"id": 2, "direction": "right", "scale": 0.6, "t": 0.5},
            {"id": 3, "direction": "high", "scale": 0.25, "t": 0.33},
        ]})

    print("hud.py self-check OK -- grading %s, CJK font %s" % (
        "/".join(WARN_LEVELS), "found" if hud._find_cjk_path() else "absent (English only)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(_selfcheck())
