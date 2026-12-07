from __future__ import annotations

import datetime as dt
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .core import APP_NAME, BAD, GOOD, LABEL, WARN, fmt_duration, fmt_minutes
from .camera import camera_label
from .pose import L_EAR, L_SHOULDER, NOSE, R_EAR, R_SHOULDER, in_frame, visibility
from .posture import EDGE_TIP, ISSUE_NAMES
from .history import RIBBON_MIN_TICKS, TICK_MIN
from .theme import (
    CAP_HEIGHT,
    COLOR,
    C_BAD,
    C_BG,
    C_CHECK,
    C_CHIP,
    C_DIM,
    C_EYE,
    C_EYE_BG,
    C_EYE_TRACK,
    C_FIG_BG,
    C_FIG_GRID,
    C_GOOD,
    C_INK,
    C_LINE,
    C_MUTED_BAR,
    C_NEUTRAL,
    C_PAUSE_BG,
    C_PAUSE_RING,
    C_SLOUCH_SOFT,
    C_SOFT,
    C_TEXT,
    C_TILE,
    C_TRACK,
    C_VIDEO,
    DOT,
    FONT,
    bgr,
    fill_solid,
    pct_color,
)


CAMERA_TIP_AFTER_S = 10.0
FIGURE_CAPTION = {
    "neck": "Head lower than your ghost",
    "phone": "Looking down at your phone",
    "lean": "Leaning toward the screen",
    "shoulders": "Shoulders not level",
    "head_tilt": "Head tilted to one side",
}


KEY_HELP = [
    ("C", "Calibrate (sit upright first)"),
    ("M", "Mute / unmute chimes"),
    ("P", "Pause / resume"),
    ("H", "History tab"),
    (",", "Settings tab"),
    ("I", "Info: how it works, privacy"),
    ("N", "Next camera"),
    ("G", "GoPro front-screen alerts"),
    ("V", "Peek at the real camera for 8 s"),
    ("F", "Fullscreen"),
    ("?", "Show / hide this help"),
    ("Q", "Quit Plumbline"),
]


def calibrated_note(stamp: str) -> str:
    try:
        moment = dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return ""
    days = (dt.date.today() - moment.date()).days
    when = "today" if days == 0 else "yesterday" if days == 1 else moment.strftime("%d %b")
    return f"Calibrated {when} {moment:%H:%M}"


@dataclass
class HudState:
    level: Optional[int]
    tip: str
    sub_tip: str
    issue: Optional[str]
    slouch_s: float
    slouch_alerting: bool
    streak_s: float
    today_pct: Optional[float]
    yesterday_pct: Optional[float]
    week: list
    today: dict
    top_issue: Optional[tuple]
    sit_s: float
    break_s: float
    sound_note: str
    sound_on: bool
    front_screen: bool
    calibrated: bool
    calibrating_left: Optional[float]
    toast: Optional[str]
    camera_name: str
    camera_ok: bool
    paused: Optional[str]
    pause_until: Optional[float]
    eye_left: Optional[float]
    eye_total: float
    tab: str
    show_help: bool
    baseline_ear_y: Optional[float]
    chime_next_s: Optional[float]
    pulse: bool
    away_reset_s: float
    settings_rows: list = field(default_factory=list)
    demo: bool = False
    eye_next_s: Optional[float] = None
    sound_name: str = "Bubbles"
    moved: bool = False
    moved_text: str = ""
    camera_menu: list = field(default_factory=list)
    framing: Optional[str] = None
    edge: bool = False
    camera_view: str = "figure"
    framing_s: float = 0.0
    camera_choices: int = 2
    peek: bool = False
    ghost: Optional[dict] = None
    unsure: bool = False
    calibrated_at: Optional[str] = None
    on_call: bool = False
    checks: list = field(default_factory=list)
    ticks: list = field(default_factory=list)


class Hud:
    W, H = 1024, 600
    VX0, VY0, VX1, VY1 = 21, 21, 621, 579
    PX0, PX1 = 631, 1003

    def __init__(self, width: int, height: int, mirror: bool, fit: str):
        self.w, self.h = width, height
        self.mirror = mirror
        self.fit = fit
        self.tile_mode = ""
        self.s = min(width / self.W, height / self.H)
        self.ox = (width - self.W * self.s) / 2
        self.oy = (height - self.H * self.s) / 2
        self._masks: dict = {}
        self.buttons: list[tuple[float, float, float, float, str]] = []
        self.hover: Optional[tuple[float, float]] = None
        self.now = 0.0
        self.shown_color: Optional[np.ndarray] = None
        self.level_color = C_NEUTRAL
        self.coach_issue: Optional[str] = None
        self.coach_last: Optional[str] = None
        self.coach_alpha = 0.0
        self.coach_start = 0.0
        self.lively = True
        self.camera_chip: Optional[tuple] = None
        self._coach_candidate: Optional[str] = None
        self._coach_candidate_since = 0.0

    def update_coach(self, st: "HudState", now: float) -> None:
        wanted = st.issue if st.level in (WARN, BAD) else None
        if wanted == self.coach_issue:
            self._coach_candidate = None
            return
        if wanted != self._coach_candidate:
            self._coach_candidate = wanted
            self._coach_candidate_since = now
        elif now - self._coach_candidate_since >= 1.0:
            if wanted is not None:
                self.coach_last = wanted
                if self.coach_issue is None or wanted != self.coach_issue:
                    self.coach_start = now
            self.coach_issue = wanted
            self._coach_candidate = None

    def button_at(self, px: int, py: int) -> Optional[str]:
        for x0, y0, x1, y1, action in reversed(self.buttons):
            if x0 <= px <= x1 and y0 <= py <= y1:
                return action
        return None

    def button_center(self, action: str) -> Optional[tuple[int, int]]:
        for x0, y0, x1, y1, name in self.buttons:
            if name == action:
                return (x0 + x1) // 2, (y0 + y1) // 2
        return None

    def _register(self, x0, y0, x1, y1, action: str) -> None:
        self.buttons.append((self.X(x0), self.Y(y0), self.X(x1), self.Y(y1), action))

    def _hovered(self, x0, y0, x1, y1) -> bool:
        return self.hover is not None and self.X(x0) <= self.hover[0] <= self.X(x1) and self.Y(y0) <= self.hover[1] <= self.Y(y1)

    COACH_TEXT = {
        None: ("HOW TO SIT", "Ears over shoulders", "over hips. Back on the chair."),
        "neck": ("HOW TO FIX", "Pull your chin back", "Ears over your shoulders."),
        "forward_head": ("HOW TO FIX", "Pull your chin back", "Ears over your shoulders."),
        "lean": ("HOW TO FIX", "Sit back", "Back against the chair."),
        "shoulders": ("HOW TO FIX", "Level your shoulders", "Drop the high side, relax."),
        "head_tilt": ("HOW TO FIX", "Straighten your head", "Eyes level with the screen."),
        "phone": ("LOOKING DOWN", "Lift your phone up", "Eye level, chin back."),
    }

    @staticmethod
    def coach_blend(now: float, period: float = 5.0) -> float:
        u = (now % period) / period

        def ease(v: float) -> float:
            v = max(0.0, min(1.0, v))
            return v * v * (3 - 2 * v)

        if u < 0.3:
            return 0.0
        if u < 0.45:
            return ease((u - 0.3) / 0.15)
        if u < 0.88:
            return 1.0
        return 1.0 - ease((u - 0.88) / 0.12)

    @staticmethod
    def mix(a, b, t: float):
        return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))

    @staticmethod
    def rotate(p, pivot, deg: float):
        r = math.radians(deg)
        c, s_ = math.cos(r), math.sin(r)
        dx, dy = p[0] - pivot[0], p[1] - pivot[1]
        return pivot[0] + dx * c - dy * s_, pivot[1] + dx * s_ + dy * c

    def coach_card(self, canvas, x0, y0, x1, y1, issue: Optional[str], now: float, bg, fg, sub) -> None:
        self.box(canvas, x0, y0, x1, y1, 12, bg)
        b = self.coach_blend(now - self.coach_start)
        guide = self.mix(C_BAD, C_GOOD, b)
        art_w = min(170.0, (x1 - x0) * 0.5)
        ax0, ay0, ax1, ay1 = x0 + 8, y0 + 8, x0 + 8 + art_w, y1 - 8
        if issue in ("shoulders", "head_tilt"):
            self.coach_front(canvas, (ax0, ay0, ax1, ay1), issue, b, guide)
        else:
            self.coach_side(canvas, (ax0, ay0, ax1, ay1), issue, b, guide)
        label, line1, line2 = self.COACH_TEXT.get(issue, self.COACH_TEXT[None])
        tx = ax1 + 12
        tw = x1 - tx - 12
        cy = (y0 + y1) / 2
        self.text(canvas, label, tx, cy - 22, 11, sub, 2)
        self.text(canvas, line1, tx, cy + 4, 16, fg, 3, max_w=tw)
        self.text(canvas, line2, tx, cy + 26, 12, sub, 1, max_w=tw)

    def _art_mapper(self, box, vx0, vy0, vw, vh):
        ax0, ay0, ax1, ay1 = box
        scale = min((ax1 - ax0) / vw, (ay1 - ay0) / vh)
        ox = ax0 + ((ax1 - ax0) - vw * scale) / 2
        oy = ay0 + ((ay1 - ay0) - vh * scale) / 2

        def P(p):
            return self.X(ox + (p[0] - vx0) * scale), self.Y(oy + (p[1] - vy0) * scale)

        return P, scale

    def coach_side(self, canvas, box, issue: Optional[str], b: float, guide) -> None:
        P, sc = self._art_mapper(box, 60, 30, 300, 250)
        lw = lambda w: max(1, int(round(w * sc * self.s)))
        furniture = C_PAUSE_RING
        body = C_SOFT
        for a, c in (((96, 92), (96, 186)), ((96, 186), (194, 186)), ((110, 186), (110, 270)), ((184, 186), (184, 270)),
                     ((236, 156), (352, 156)), ((248, 156), (248, 270)), ((340, 156), (340, 270)), ((330, 156), (330, 140)), ((318, 140), (342, 140))):
            cv2.line(canvas, P(a), P(c), furniture, lw(8), cv2.LINE_AA)
        cv2.line(canvas, P((60, 272)), P((360, 272)), C_LINE, lw(2), cv2.LINE_AA)
        cv2.rectangle(canvas, P((324, 62)), P((334, 140)), C_MUTED_BAR, -1, cv2.LINE_AA)
        hip = (116, 176)
        cv2.polylines(canvas, [np.array([P(hip), P((190, 176)), P((196, 262)), P((222, 264))])], False, body, lw(16), cv2.LINE_AA)
        torso_deg, head_shift, head_deg = {
            "lean": (24, (0, 0), 4),
            "neck": (8, (14, 6), 18),
            "forward_head": (8, (14, 6), 18),
            "phone": (10, (8, 10), 38),
        }.get(issue, (17, (10, 4), 14))
        k = 1.0 - b
        neck_base = (120, 104)

        def head_pt(p):
            moved = self.rotate(p, neck_base, head_deg * k)
            return moved[0] + head_shift[0] * k, moved[1] + head_shift[1] * k

        def body_pt(p, is_head=False):
            q = head_pt(p) if is_head else p
            return self.rotate(q, hip, torso_deg * k)

        shoulder = body_pt((118, 108))
        cv2.line(canvas, P(hip), P(body_pt((118, 106))), body, lw(18), cv2.LINE_AA)
        if issue == "phone":
            hand = self.mix(body_pt((176, 150)), (178, 84), b)
            arm = [body_pt((120, 112)), self.mix(body_pt((140, 156)), (140, 120), b), hand]
        else:
            arm = [body_pt((120, 112)), body_pt((134, 152)), (236, 148) if b > 0.5 else body_pt((236, 148))]
        cv2.polylines(canvas, [np.array([P(p) for p in arm])], False, body, lw(12), cv2.LINE_AA)
        if issue == "phone":
            angle = 70 * b + 10
            corners = [self.rotate((hand[0] + dx, hand[1] + dy), hand, -angle) for dx, dy in ((-3, -14), (5, -14), (5, 14), (-3, 14))]
            cv2.fillPoly(canvas, [np.array([P(c) for c in corners])], C_EYE, cv2.LINE_AA)
        cv2.line(canvas, P(body_pt((119, 104), True)), P(body_pt((121, 92), True)), body, lw(12), cv2.LINE_AA)
        head = body_pt((122, 74), True)
        cv2.circle(canvas, P(head), lw(19), body, -1, cv2.LINE_AA)
        ear = body_pt((118, 76), True)
        self.dashed(canvas, P((116, 38)), P((116, 186)), guide, lw(2), lw(5), lw(6))
        for p in (ear, shoulder, hip):
            cv2.circle(canvas, P(p), lw(5), C_INK, -1, cv2.LINE_AA)
            cv2.circle(canvas, P(p), lw(5), guide, lw(3), cv2.LINE_AA)

    def coach_front(self, canvas, box, issue: str, b: float, guide) -> None:
        P, sc = self._art_mapper(box, 20, 20, 160, 180)
        lw = lambda w: max(1, int(round(w * sc * self.s)))
        body = C_SOFT
        k = 1.0 - b
        center = (100, 110)
        tilt = 11 * k if issue == "shoulders" else 0
        roll = 16 * k if issue == "head_tilt" else 3 * k
        ls, rs = self.rotate((58, 110), center, tilt), self.rotate((142, 110), center, tilt)
        torso = np.array([P(ls), P(rs), P((132, 196)), P((68, 196))])
        cv2.fillPoly(canvas, [torso], C_MUTED_BAR, cv2.LINE_AA)
        neck_base = self.rotate((100, 110), center, tilt)
        neck_top = self.rotate((100, 88), neck_base, roll)
        cv2.line(canvas, P(neck_base), P(neck_top), body, lw(14), cv2.LINE_AA)
        head = self.rotate((100, 64), neck_base, roll)
        cv2.circle(canvas, P(head), lw(24), body, -1, cv2.LINE_AA)
        cv2.line(canvas, P(ls), P(rs), body, lw(10), cv2.LINE_AA)
        if issue == "shoulders":
            self.dashed(canvas, P((30, 110)), P((170, 110)), guide, lw(2), lw(5), lw(6))
            dots = (ls, rs)
        else:
            self.dashed(canvas, P((100, 28)), P((100, 120)), guide, lw(2), lw(5), lw(6))
            dots = (head, neck_base)
        for p in dots:
            cv2.circle(canvas, P(p), lw(5), C_INK, -1, cv2.LINE_AA)
            cv2.circle(canvas, P(p), lw(5), guide, lw(3), cv2.LINE_AA)

    def compact_button(self, canvas, x0, y0, x1, y1, label: str, action: str, bg=C_TILE, fg=None) -> None:
        hovered = self._hovered(x0, y0, x1, y1)
        if fg is not None:
            fill = tuple(min(255, int(c * 1.12)) for c in bg) if hovered else bg
        else:
            fill = (C_PAUSE_RING if bg == C_TRACK else C_TRACK) if hovered else bg
        self.box(canvas, x0, y0, x1, y1, 9, fill)
        self.text(canvas, label, (x0 + x1) / 2, (y0 + y1) / 2 + 5, 13, fg or (C_TEXT if hovered else C_SOFT), 2, max_w=x1 - x0 - 10, align="center")
        self._register(x0, y0, x1, y1, action)

    def button(self, canvas, x0, y0, x1, y1, label: str, key: str, action: str) -> None:
        hovered = self._hovered(x0, y0, x1, y1)
        self.box(canvas, x0, y0, x1, y1, 10, C_TRACK if hovered else C_TILE)
        self.text(canvas, label, x0 + 14, (y0 + y1) / 2 + 5, 14, C_TEXT if hovered else C_SOFT, 2)
        if key:
            self.text(canvas, key, x1 - 14, (y0 + y1) / 2 + 5, 13, C_DIM, 2, align="right")
        self._register(x0, y0, x1, y1, action)

    def X(self, v: float) -> int:
        return int(round(self.ox + v * self.s))

    def Y(self, v: float) -> int:
        return int(round(self.oy + v * self.s))

    def L(self, v: float) -> int:
        return max(1, int(round(v * self.s)))

    def _font(self, size: float, weight: int) -> tuple[float, int]:
        cap = size * 0.72 * self.s
        scale = cap / CAP_HEIGHT
        ratio = {1: 22.0, 2: 15.0, 3: 11.0}[weight]
        return scale, max(1, int(round(cap / ratio)))

    def text_w(self, text: str, size: float, weight: int = 1) -> int:
        scale, thick = self._font(size, weight)
        return cv2.getTextSize(text, FONT, scale, thick)[0][0]

    def text(self, img, text: str, x: float, y: float, size: float, color, weight: int = 1, max_w: Optional[float] = None, align: str = "left") -> int:
        scale, thick = self._font(size, weight)
        tw = cv2.getTextSize(text, FONT, scale, thick)[0][0]
        if max_w is not None and tw > self.L(max_w):
            scale *= self.L(max_w) / tw
            tw = cv2.getTextSize(text, FONT, scale, thick)[0][0]
        px = self.X(x)
        if align == "right":
            px -= tw
        elif align == "center":
            px -= tw // 2
        cv2.putText(img, text, (px, self.Y(y)), FONT, scale, color, thick, cv2.LINE_AA)
        return tw

    @staticmethod
    def _rrect(img, x0: int, y0: int, x1: int, y1: int, r: int, color, thickness: int = -1) -> None:
        r = max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
        if thickness < 0:
            cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
            cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
            for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
                cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
            return
        t = thickness
        cv2.line(img, (x0 + r, y0), (x1 - r, y0), color, t, cv2.LINE_AA)
        cv2.line(img, (x0 + r, y1), (x1 - r, y1), color, t, cv2.LINE_AA)
        cv2.line(img, (x0, y0 + r), (x0, y1 - r), color, t, cv2.LINE_AA)
        cv2.line(img, (x1, y0 + r), (x1, y1 - r), color, t, cv2.LINE_AA)
        cv2.ellipse(img, (x0 + r, y0 + r), (r, r), 180, 0, 90, color, t, cv2.LINE_AA)
        cv2.ellipse(img, (x1 - r, y0 + r), (r, r), 270, 0, 90, color, t, cv2.LINE_AA)
        cv2.ellipse(img, (x1 - r, y1 - r), (r, r), 0, 0, 90, color, t, cv2.LINE_AA)
        cv2.ellipse(img, (x0 + r, y1 - r), (r, r), 90, 0, 90, color, t, cv2.LINE_AA)

    def box(self, img, x0, y0, x1, y1, r, color, thickness: int = -1) -> None:
        self._rrect(img, self.X(x0), self.Y(y0), self.X(x1), self.Y(y1), self.L(r), color, thickness if thickness < 0 else self.L(thickness))

    def shade(self, img, x0, y0, x1, y1, r, color, alpha) -> None:
        px0, py0, px1, py1 = max(0, self.X(x0)), max(0, self.Y(y0)), min(self.w, self.X(x1)), min(self.h, self.Y(y1))
        if px1 <= px0 or py1 <= py0:
            return
        roi = img[py0:py1, px0:px1]
        layer = roi.copy()
        self._rrect(layer, 0, 0, px1 - px0 - 1, py1 - py0 - 1, self.L(r), color)
        img[py0:py1, px0:px1] = cv2.addWeighted(layer, alpha, roi, 1 - alpha, 0)

    def pill(self, img, text: str, cx: float, cy: float, size: float, fg, bg, alpha: float = 1.0, weight: int = 2, pad: float = 12) -> None:
        tw = self.text_w(text, size, weight) / self.s
        half_h = size * 0.72 / 2 + pad * 0.6
        x0, x1 = cx - tw / 2 - pad, cx + tw / 2 + pad
        if alpha >= 1.0:
            self.box(img, x0, cy - half_h, x1, cy + half_h, half_h, bg)
        else:
            self.shade(img, x0, cy - half_h, x1, cy + half_h, half_h, bg, alpha)
        self.text(img, text, cx, cy + size * 0.36, size, fg, weight, align="center")

    def round_corners(self, area: np.ndarray, r: int) -> None:
        if r <= 0:
            return
        key = ("corner", r)
        if key not in self._masks:
            patch = np.zeros((r, r), dtype=np.uint8)
            cv2.circle(patch, (r, r), r, 255, -1, cv2.LINE_AA)
            self._masks[key] = (patch < 128)
        outside = self._masks[key]
        h, w = area.shape[:2]
        for ys, xs, flip in ((slice(0, r), slice(0, r), (False, False)), (slice(0, r), slice(w - r, w), (False, True)),
                             (slice(h - r, h), slice(0, r), (True, False)), (slice(h - r, h), slice(w - r, w), (True, True))):
            m = outside
            if flip[0]:
                m = m[::-1]
            if flip[1]:
                m = m[:, ::-1]
            area[ys, xs][m] = C_BG

    def rounded_mask(self, w: int, h: int, r: int) -> np.ndarray:
        key = (w, h, r)
        if key not in self._masks:
            mask = np.zeros((h, w), dtype=np.uint8)
            self._rrect(mask, 0, 0, w - 1, h - 1, r, 255)
            self._masks[key] = mask > 127
        return self._masks[key]

    def dashed(self, img, p0, p1, color, thick: int, dash: int, gap: int) -> None:
        x0, y0 = p0
        x1, y1 = p1
        length = math.hypot(x1 - x0, y1 - y0)
        if length < 1:
            return
        dx, dy = (x1 - x0) / length, (y1 - y0) / length
        pos = 0.0
        while pos < length:
            end = min(length, pos + dash)
            cv2.line(img, (int(x0 + dx * pos), int(y0 + dy * pos)), (int(x0 + dx * end), int(y0 + dy * end)), color, thick, cv2.LINE_AA)
            pos += dash + gap

    def glyph(self, img, kind: str, cx: float, cy: float, r: float, color) -> None:
        t = self.L(r * 0.24)

        def P(fx, fy):
            return self.X(cx + fx * r), self.Y(cy + fy * r)

        if kind == "check":
            cv2.polylines(img, [np.array([P(-0.5, 0.02), P(-0.14, 0.4), P(0.52, -0.36)])], False, color, t, cv2.LINE_AA)
        elif kind == "bang":
            cv2.line(img, P(0, -0.5), P(0, 0.12), color, t, cv2.LINE_AA)
            cv2.circle(img, P(0, 0.45), max(1, t // 2 + 1), color, -1, cv2.LINE_AA)
        elif kind == "up":
            cv2.line(img, P(0, 0.5), P(0, -0.45), color, t, cv2.LINE_AA)
            cv2.polylines(img, [np.array([P(-0.45, 0.0), P(0, -0.47), P(0.45, 0.0)])], False, color, t, cv2.LINE_AA)
        elif kind == "dash":
            cv2.line(img, P(-0.4, 0), P(0.4, 0), color, t, cv2.LINE_AA)
        elif kind == "pause":
            cv2.line(img, P(-0.25, -0.45), P(-0.25, 0.45), color, t, cv2.LINE_AA)
            cv2.line(img, P(0.25, -0.45), P(0.25, 0.45), color, t, cv2.LINE_AA)
        elif kind == "play":
            cv2.fillPoly(img, [np.array([P(-0.3, -0.5), P(0.5, 0), P(-0.3, 0.5)])], color, cv2.LINE_AA)
        elif kind in ("sound", "muted"):
            body = np.array([P(-0.6, -0.2), P(-0.3, -0.2), P(0.05, -0.5), P(0.05, 0.5), P(-0.3, 0.2), P(-0.6, 0.2)])
            cv2.fillPoly(img, [body], color, cv2.LINE_AA)
            if kind == "muted":
                cv2.line(img, P(0.25, -0.22), P(0.65, 0.22), color, t, cv2.LINE_AA)
                cv2.line(img, P(0.25, 0.22), P(0.65, -0.22), color, t, cv2.LINE_AA)
            else:
                cv2.ellipse(img, P(0.05, 0), (self.L(r * 0.38), self.L(r * 0.38)), 0, -50, 50, color, t, cv2.LINE_AA)

    def icon_button(self, canvas, x0, y0, x1, y1, kind: str, action: str, color=None) -> None:
        hovered = self._hovered(x0, y0, x1, y1)
        if hovered:
            cv2.circle(canvas, (self.X((x0 + x1) / 2), self.Y((y0 + y1) / 2)), self.L((x1 - x0) / 2), C_TRACK, -1, cv2.LINE_AA)
        self.glyph(canvas, kind, (x0 + x1) / 2, (y0 + y1) / 2, 8, color or (C_TEXT if hovered else C_SOFT))
        self._register(x0, y0, x1, y1, action)

    def status_badge(self, img, level: Optional[int], cx: float, cy: float, r: float, color, kind: Optional[str] = None) -> None:
        cv2.circle(img, (self.X(cx), self.Y(cy)), self.L(r), color, -1, cv2.LINE_AA)
        kind = kind or {GOOD: "check", WARN: "bang", BAD: "up"}.get(level, "dash")
        self.glyph(img, kind, cx, cy, r * 0.55, C_INK)

    def video_transform(self, shape):
        x0, y0, x1, y1 = self.X(self.VX0), self.Y(self.VY0), self.X(self.VX1), self.Y(self.VY1)
        vw, vh = x1 - x0, y1 - y0
        fh, fw = shape[:2]
        scale = min(vw / fw, vh / fh) if self.fit == "fit" else max(vw / fw, vh / fh)
        rw, rh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        offx, offy = (rw - vw) // 2, (rh - vh) // 2

        def to_canvas(nx: float, ny: float) -> tuple[int, int]:
            nx = 1 - nx if self.mirror else nx
            return int(x0 + nx * rw - offx), int(y0 + ny * rh - offy)

        return x0, y0, x1, y1, scale, rw, rh, offx, offy, to_canvas

    def place_figure(self, canvas, shape):
        x0, y0, x1, y1, *_, to_canvas = self.video_transform(shape)
        area = canvas[y0:y1, x0:x1]
        fill_solid(area, C_FIG_BG)
        step = self.L(43)
        for gx in range(self.L(28), x1 - x0, step):
            cv2.line(area, (gx, 0), (gx, y1 - y0), C_FIG_GRID, 1)
        for gy in range(self.L(22), y1 - y0, step):
            cv2.line(area, (0, gy), (x1 - x0, gy), C_FIG_GRID, 1)
        self.round_corners(area, self.L(14))
        return to_canvas

    def dashed_circle(self, img, center, r: int, color, thick: int) -> None:
        for a in range(0, 360, 30):
            cv2.ellipse(img, center, (r, r), 0, a, a + 15, color, thick, cv2.LINE_AA)

    def anchored_ghost(self, lm, st: HudState, min_vis: float) -> dict:
        g = dict(st.ghost or {})
        if not all(g.get(k) is not None for k in ("mid_x", "shoulder_y", "ear_y")):
            return g
        hidden = st.level is None and st.framing == "shoulders"
        if hidden or lm is None or not all(visibility(lm, i) >= min_vis and in_frame(lm, i) for i in (L_SHOULDER, R_SHOULDER)):
            return g
        mx = (lm[L_SHOULDER].x + lm[R_SHOULDER].x) / 2
        my = (lm[L_SHOULDER].y + lm[R_SHOULDER].y) / 2
        g["ear_y"] += my - g["shoulder_y"]
        g["mid_x"], g["shoulder_y"] = mx, my
        ears = [i for i in (L_EAR, R_EAR) if visibility(lm, i) >= min_vis and in_frame(lm, i)]
        if ears:
            g["ear_x"] = sum(lm[i].x for i in ears) / len(ears)
        return g

    def figure_transform(self, shape, lm, st: HudState, min_vis: float, x0, y0, x1, y1):
        fh, fw = shape[:2]
        xs, ys = [], []

        def add(cx: float, cy: float, sw: float) -> None:
            r = sw * 0.2
            xs.extend((cx - sw / 2, cx + sw / 2, cx - r, cx + r))
            ys.extend((cy - r * 1.3,))

        g = self.anchored_ghost(lm, st, min_vis)
        if all(g.get(k) is not None for k in ("mid_x", "shoulder_y", "shoulder_width", "ear_y")):
            sw = g["shoulder_width"] * fw
            add(g.get("ear_x", g["mid_x"]) * fw, g["ear_y"] * fh, sw)
            ys.append(g["shoulder_y"] * fh + sw * 0.06)
        hidden = st.level is None and st.framing == "shoulders"
        ear_ids = [i for i in (L_EAR, R_EAR) if lm is not None and visibility(lm, i) >= min_vis and in_frame(lm, i)]
        if hidden and len(ear_ids) == 2:
            ex = (lm[L_EAR].x + lm[R_EAR].x) / 2 * fw
            ey = (lm[L_EAR].y + lm[R_EAR].y) / 2 * fh
            er = abs(lm[L_EAR].x - lm[R_EAR].x) * fw * 0.9
            xs.extend((ex - er, ex + er))
            ys.extend((ey - er * 1.3, ey + er * 2.5))
        if not hidden and lm is not None and all(visibility(lm, i) >= min_vis and in_frame(lm, i) for i in (L_SHOULDER, R_SHOULDER)):
            ears = ear_ids
            if ears:
                lx, ly = lm[L_SHOULDER].x * fw, lm[L_SHOULDER].y * fh
                rx, ry = lm[R_SHOULDER].x * fw, lm[R_SHOULDER].y * fh
                sw = math.hypot(lx - rx, ly - ry)
                add(sum(lm[i].x for i in ears) / len(ears) * fw, sum(lm[i].y for i in ears) / len(ears) * fh, sw)
                xs.extend((lx, rx))
                ys.extend((ly + sw * 0.06, ry + sw * 0.06))
        ax0, ax1, ay0, ay1 = x0 + 24, x1 - 24, y0 + 46, y1 - 80
        if len(xs) >= 2 and len(ys) >= 2:
            bw, bh = max(1.0, max(xs) - min(xs)), max(1.0, max(ys) - min(ys))
            want = (max(1e-3, min((ax1 - ax0) / bw, (ay1 - ay0) / bh)), (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
            prev = getattr(self, "_fig_view", None)
            if prev is None or abs(want[0] / prev[0] - 1) > 0.6:
                self._fig_view = want
            else:
                self._fig_view = tuple(p + (w - p) * 0.15 for p, w in zip(prev, want))
        view = getattr(self, "_fig_view", None) or (min((ax1 - ax0) / fw, (ay1 - ay0) / fh), fw / 2, fh / 2)
        scale, cx_img, cy_img = view
        acx, acy = (ax0 + ax1) / 2, (ay0 + ay1) / 2
        flip = -1 if self.mirror else 1

        def to_canvas(nx: float, ny: float) -> tuple[int, int]:
            return self.X(acx + flip * (nx * fw - cx_img) * scale), self.Y(acy + (ny * fh - cy_img) * scale)

        return to_canvas

    def draw_figure(self, canvas, lm, to_canvas, st: HudState, min_vis: float, x0, y0, x1, y1) -> None:
        color = self.level_color
        fig_bg = C_FIG_BG

        def soft(c, k: float):
            return tuple(int(c[i] * k + fig_bg[i] * (1 - k)) for i in range(3))

        g = self.anchored_ghost(lm, st, min_vis)
        ghost_base = C_NEUTRAL if st.unsure else C_EYE
        ghost_fill, ghost_edge = soft(ghost_base, 0.16), soft(ghost_base, 0.34)
        if all(g.get(k) is not None for k in ("mid_x", "shoulder_y", "shoulder_width", "ear_y")):
            gl = to_canvas(g["mid_x"] - g["shoulder_width"] / 2, g["shoulder_y"])
            gr = to_canvas(g["mid_x"] + g["shoulder_width"] / 2, g["shoulder_y"])
            gh = to_canvas(g.get("ear_x", g["mid_x"]), g["ear_y"])
            gr_px = max(self.L(8), int(abs(gr[0] - gl[0]) * 0.2))
            band = max(self.L(10), int(gr_px * 0.55))
            for col, grow in ((ghost_edge, self.L(2)), (ghost_fill, 0)):
                cv2.line(canvas, gl, gr, col, band + 2 * grow, cv2.LINE_AA)
                cv2.line(canvas, (gh[0], gh[1]), (gh[0], gl[1]), col, int(band * 0.8) + 2 * grow, cv2.LINE_AA)
                cv2.circle(canvas, gh, gr_px + self.L(4) + grow, col, -1, cv2.LINE_AA)
        pts = {}
        hidden = st.level is None and st.framing == "shoulders"
        if lm is not None:
            pts = {i: to_canvas(lm[i].x, lm[i].y) for i in (L_EAR, R_EAR, L_SHOULDER, R_SHOULDER) if visibility(lm, i) >= min_vis and in_frame(lm, i)}
        if hidden:
            pts.pop(L_SHOULDER, None)
            pts.pop(R_SHOULDER, None)
            if L_EAR in pts and R_EAR in pts:
                (ax, ay), (bx2, by2) = pts[L_EAR], pts[R_EAR]
                hx, hy = (ax + bx2) // 2, (ay + by2) // 2
                r = max(self.L(10), int(abs(ax - bx2) * 0.9))
                cv2.circle(canvas, (hx, hy), r, soft(C_SOFT, 0.14), -1, cv2.LINE_AA)
                cv2.circle(canvas, (hx, hy), r, C_SOFT, self.L(3), cv2.LINE_AA)
                for e in (pts[L_EAR], pts[R_EAR]):
                    cv2.circle(canvas, e, self.L(4), C_SOFT, -1, cv2.LINE_AA)
                tip_y = self.Y(y1 - 82)
                if tip_y > hy + r + self.L(16):
                    self.dashed(canvas, (hx, hy + r + self.L(4)), (hx, tip_y), C_SOFT, self.L(3), self.L(5), self.L(5))
                    cv2.line(canvas, (hx - self.L(9), tip_y - self.L(9)), (hx, tip_y), C_SOFT, self.L(3), cv2.LINE_AA)
                    cv2.line(canvas, (hx + self.L(9), tip_y - self.L(9)), (hx, tip_y), C_SOFT, self.L(3), cv2.LINE_AA)
            pts = {}
        ears = [pts[i] for i in (L_EAR, R_EAR) if i in pts]
        bubble = None
        if ears and L_SHOULDER in pts and R_SHOULDER in pts:
            ls, rs = pts[L_SHOULDER], pts[R_SHOULDER]
            hx = sum(p[0] for p in ears) // len(ears)
            hy = sum(p[1] for p in ears) // len(ears)
            mx, my = (ls[0] + rs[0]) // 2, (ls[1] + rs[1]) // 2
            r = max(self.L(8), int(math.hypot(ls[0] - rs[0], ls[1] - rs[1]) * 0.2))
            issue = st.issue if st.level in (WARN, BAD) and not st.unsure else None
            glow = soft(color, 0.3)
            if issue in ("neck", "phone", "lean"):
                cv2.line(canvas, (hx, hy + r), (mx, my), glow, self.L(16), cv2.LINE_AA)
            if issue == "shoulders":
                cv2.line(canvas, ls, rs, glow, self.L(14), cv2.LINE_AA)
            if issue == "head_tilt":
                cv2.circle(canvas, (hx, hy), r + self.L(6), glow, self.L(8), cv2.LINE_AA)
            cv2.circle(canvas, (hx, hy), r, soft(color, 0.14), -1, cv2.LINE_AA)
            cv2.circle(canvas, (hx, hy), r, color, self.L(3), cv2.LINE_AA)
            for e in ears:
                cv2.circle(canvas, e, self.L(4), color, -1, cv2.LINE_AA)
            if lm is not None and visibility(lm, NOSE) >= min_vis and in_frame(lm, NOSE):
                nose = to_canvas(lm[NOSE].x, lm[NOSE].y)
                if math.hypot(nose[0] - hx, nose[1] - hy) < r * 1.2:
                    cv2.circle(canvas, nose, self.L(5), color, -1, cv2.LINE_AA)
            cv2.line(canvas, (hx, hy + r), (mx, my), color, self.L(5), cv2.LINE_AA)
            cv2.line(canvas, ls, rs, color, self.L(5), cv2.LINE_AA)
            for p in (ls, rs):
                cv2.circle(canvas, p, self.L(5), C_INK, -1, cv2.LINE_AA)
                cv2.circle(canvas, p, self.L(5), color, self.L(2), cv2.LINE_AA)
            left, right = sorted((ls, rs))
            slope = math.degrees(math.atan2(right[1] - left[1], max(1, right[0] - left[0])))
            base = float(g.get("shoulder_tilt") or 0.0) * (-1 if self.mirror else 1)
            bubble = slope - base
        cx = (x0 + x1) / 2
        by = y1 - 60
        self.box(canvas, cx - 70, by - 8, cx + 70, by + 8, 8, C_TILE)
        for sx in (cx - 10, cx + 10):
            cv2.line(canvas, (self.X(sx), self.Y(by - 8)), (self.X(sx), self.Y(by + 8)), C_PAUSE_RING, 1, cv2.LINE_AA)
        bcol, bx = C_NEUTRAL, cx
        if bubble is not None:
            bx = cx - max(-1.0, min(1.0, bubble / 8.0)) * 52
            if not st.unsure:
                shoulders_bad = st.issue == "shoulders" and st.level in (WARN, BAD)
                bcol = color if shoulders_bad else C_GOOD if abs(bubble) < 3 else C_CHECK
        cv2.circle(canvas, (self.X(bx), self.Y(by)), self.L(6), bcol, -1, cv2.LINE_AA)
        dot = color if pts else C_NEUTRAL
        if st.toast:
            caption, dot = st.toast, C_EYE
        elif st.unsure:
            caption = "Ghost is from your old spot"
        elif not st.calibrated:
            caption = "Calibrate to set your ghost"
        elif not pts or st.level is None:
            caption = {"shoulders": "Shoulders below the picture", "turned": "Turn to face the screen"}.get(st.framing, "Sit in front of the camera")
        elif st.level == GOOD:
            caption = "Lined up with your ghost"
        else:
            caption = FIGURE_CAPTION.get(st.issue or "", st.tip)
        self.box(canvas, x0 + 12, y1 - 42, x1 - 12, y1 - 10, 10, C_TILE)
        cv2.circle(canvas, (self.X(x0 + 30), self.Y(y1 - 26)), self.L(5), dot, -1, cv2.LINE_AA)
        self.text(canvas, caption, x0 + 44, y1 - 21, 13, C_TEXT, 2, max_w=x1 - x0 - 64)

    def place_video(self, canvas, frame):
        x0, y0, x1, y1, scale, rw, rh, offx, offy, to_canvas = self.video_transform(frame.shape)
        vw, vh = x1 - x0, y1 - y0
        if self.mirror:
            frame = cv2.flip(frame, 1)
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        area = canvas[y0:y1, x0:x1]
        src = resized[max(0, offy) : max(0, offy) + vh, max(0, offx) : max(0, offx) + vw]
        dx, dy = max(0, -offx), max(0, -offy)
        if src.shape[0] < vh or src.shape[1] < vw:
            fill_solid(area, C_VIDEO)
        area[dy : dy + src.shape[0], dx : dx + src.shape[1]] = src
        self.round_corners(area, self.L(14))
        return to_canvas

    def draw_pose(self, canvas, lm, to_canvas, color, min_vis: float, st: HudState) -> None:
        pts = {i: to_canvas(lm[i].x, lm[i].y) for i in (L_EAR, R_EAR, L_SHOULDER, R_SHOULDER) if visibility(lm, i) >= min_vis and in_frame(lm, i)}
        thick = self.L(2.5)
        if L_SHOULDER in pts and R_SHOULDER in pts:
            mx = (pts[L_SHOULDER][0] + pts[R_SHOULDER][0]) // 2
            my = (pts[L_SHOULDER][1] + pts[R_SHOULDER][1]) // 2
            self.dashed(canvas, (mx, self.Y(self.VY0 + 10)), (mx, my), (150, 145, 140), self.L(1.2), self.L(3), self.L(5))
            if st.baseline_ear_y is not None:
                by = to_canvas(0.5, st.baseline_ear_y)[1]
                half = self.L(70)
                self.dashed(canvas, (mx - half, by), (mx + half, by), (125, 120, 115), self.L(1.2), self.L(5), self.L(5))
            bob = np.array([(mx, my + self.L(3)), (mx - self.L(6), my - self.L(7)), (mx, my - self.L(11)), (mx + self.L(6), my - self.L(7))])
            cv2.fillPoly(canvas, [bob], color, cv2.LINE_AA)
        for a, b in ((L_EAR, R_EAR), (L_EAR, L_SHOULDER), (R_EAR, R_SHOULDER), (L_SHOULDER, R_SHOULDER)):
            if a in pts and b in pts:
                cv2.line(canvas, pts[a], pts[b], color, thick, cv2.LINE_AA)
        for p in pts.values():
            cv2.circle(canvas, p, self.L(4), C_INK, -1, cv2.LINE_AA)
            cv2.circle(canvas, p, self.L(4), color, self.L(2), cv2.LINE_AA)

    def tile(self, canvas, x0, y0, x1, y1, label: str, value: str, value_color=C_TEXT, label_right: Optional[str] = None) -> None:
        self.box(canvas, x0, y0, x1, y1, 12, C_TILE)
        self.text(canvas, label, x0 + 14, y0 + 21, 12, C_DIM, 2, max_w=x1 - x0 - 28)
        if label_right:
            self.text(canvas, label_right, x1 - 14, y0 + 21, 12, C_DIM, 2, align="right")
        self.text(canvas, value, x0 + 14, y0 + 61, 34, value_color, 2, max_w=x1 - x0 - 28)

    def history_view(self, canvas, st: HudState) -> None:
        x0, x1 = self.VX0, self.VX1
        self.box(canvas, x0, self.VY0, x1, self.VY1, 14, C_TILE)
        self.text(canvas, "Good posture, last 7 days", x0 + 22, 60, 26, C_TEXT, 3)
        self.button(canvas, x1 - 132, 36, x1 - 16, 72, "Close", "H", "history")
        lx = x0 + 22
        for color, label in ((C_GOOD, "80%+ good"), (C_CHECK, "60-79%"), (C_BAD, "under 60%")):
            self.box(canvas, lx, 77, lx + 10, 87, 2, color)
            lx += 16 + self.text(canvas, label, lx + 16, 87, 12, C_DIM, 1) / self.s + 16
        top, bottom = 118, 516
        span = (bottom - top) * 0.9
        cx0, cx1 = x0 + 26, x1 - 26
        goal_y = bottom - span * 0.8
        self.dashed(canvas, (self.X(cx0), self.Y(goal_y)), (self.X(cx1), self.Y(goal_y)), C_LINE, self.L(1), self.L(4), self.L(4))
        self.text(canvas, "goal 80%", cx0, goal_y - 5, 11, C_DIM, 1)
        cv2.line(canvas, (self.X(cx0), self.Y(bottom)), (self.X(cx1), self.Y(bottom)), C_LINE, self.L(1))
        n = len(st.week)
        gap = 14
        slot = (cx1 - cx0 - gap * (n - 1)) / n
        for i, (day, pct) in enumerate(st.week):
            bx0 = cx0 + i * (slot + gap)
            is_today = i == n - 1
            text_color = C_TEXT if is_today else C_DIM
            if pct is None:
                self.box(canvas, bx0, bottom - 2, bx0 + slot, bottom, 1, C_LINE)
                self.text(canvas, "-", bx0 + slot / 2, bottom - 8, 14, C_DIM, 2, align="center")
            else:
                bar_top = bottom - span * pct / 100
                self.box(canvas, bx0, bar_top, bx0 + slot, bottom + 6, 6, pct_color(pct))
                cv2.rectangle(canvas, (self.X(bx0), self.Y(bottom)), (self.X(bx0 + slot), self.Y(bottom + 6)), C_TILE, -1)
                self.text(canvas, f"{pct:.0f}%", bx0 + slot / 2, bar_top - 8, 14, text_color, 2, align="center")
            name = "Today" if is_today else day.strftime("%a")
            self.text(canvas, name, bx0 + slot / 2, bottom + 24, 13, text_color, 2 if is_today else 1, align="center")

        px0, px1 = self.PX0, self.PX1
        self.box(canvas, px0, 25, px1, 130, 12, C_TILE)
        self.text(canvas, "TODAY", px0 + 16, 48, 12, C_DIM, 2)
        pct_text = "--" if st.today_pct is None else f"{st.today_pct:.0f}%"
        w = self.text(canvas, pct_text, px0 + 16, 104, 48, pct_color(st.today_pct), 3) / self.s
        if st.today_pct is not None and st.yesterday_pct is not None:
            diff = st.today_pct - st.yesterday_pct
            note = f"good {DOT} {diff:+.0f} pt vs yesterday"
        else:
            note = "good posture"
        self.text(canvas, note, px0 + 16 + w + 10, 104, 14, C_DIM, 1, max_w=px1 - px0 - w - 42)
        mid = (px0 + px1) / 2
        today = st.today
        cells = (
            ("SLOUCH ALERTS", str(int(today.get("slouch_alerts", 0)))),
            ("BEST STREAK", fmt_duration(today.get("best_streak_s", 0))),
            ("BREAKS", str(int(today.get("breaks", 0)))),
            ("EYE BREAKS", str(int(today.get("eye_breaks", 0)))),
        )
        for i, (label, value) in enumerate(cells):
            col, row = i % 2, i // 2
            tx0 = px0 if col == 0 else mid + 5
            tx1 = mid - 5 if col == 0 else px1
            ty0 = 140 + row * 93
            self.tile(canvas, tx0, ty0, tx1, ty0 + 83, label, value)
        self.box(canvas, px0, 326, px1, 412, 12, C_TILE)
        self.text(canvas, "MOST COMMON ISSUE", px0 + 14, 347, 12, C_DIM, 2)
        if st.top_issue:
            issue, hour = st.top_issue
            self.text(canvas, ISSUE_NAMES[issue], px0 + 14, 376, 17, C_TEXT, 2)
            if hour is not None:
                self.text(canvas, f"Mostly around {hour:02d}:00", px0 + 14, 398, 13, C_DIM, 1)
        else:
            self.text(canvas, "Not enough data yet", px0 + 14, 376, 17, C_DIM, 2)

    def help_overlay(self, canvas) -> None:
        self.shade(canvas, 0, 0, self.W, self.H, 0, C_BG, 0.9)
        self.text(canvas, "Keys", 60, 90, 30, C_TEXT, 3)
        per_col = math.ceil(len(KEY_HELP) / 2)
        step = min(64.0, 360.0 / per_col)
        for i, (key, desc) in enumerate(KEY_HELP):
            col, row = i // per_col, i % per_col
            x = 60 + col * 470
            y = 150 + row * step
            self.box(canvas, x, y - 30, x + 44, y + 10, 8, C_TILE)
            self.text(canvas, key, x + 22, y - 2, 18, C_TEXT, 3, align="center")
            self.text(canvas, desc, x + 62, y - 2, 18, C_SOFT, 1)
        self.text(canvas, "Press ? to close", 60, 540, 14, C_DIM, 1)

    @contextmanager
    def video_rect(self, x0: float, y0: float, x1: float, y1: float):
        self.VX0, self.VY0, self.VX1, self.VY1 = x0, y0, x1, y1
        try:
            yield
        finally:
            for name in ("VX0", "VY0", "VX1", "VY1"):
                self.__dict__.pop(name, None)

    @contextmanager
    def content_area(self, top: float):
        saved = (self.ox, self.oy, self.s)
        k = (self.H - 20 - top) / (self.H - 21 - 21)
        new_s = self.s * k
        self.ox = saved[0] + (self.W * saved[2] - self.W * new_s) / 2
        self.oy = saved[1] + top * saved[2] - 21 * new_s
        self.s = new_s
        try:
            yield
        finally:
            self.ox, self.oy, self.s = saved

    def brand(self, canvas, st: HudState, x: float) -> float:
        color = C_NEUTRAL if st.paused or st.level is None else self.level_color
        cx = x + 9
        cv2.line(canvas, (self.X(cx), self.Y(24)), (self.X(cx), self.Y(30)), C_SOFT, self.L(2), cv2.LINE_AA)
        diamond = np.array([(self.X(cx), self.Y(30)), (self.X(cx - 7), self.Y(39)), (self.X(cx), self.Y(49)), (self.X(cx + 7), self.Y(39))])
        cv2.fillPoly(canvas, [diamond], color, cv2.LINE_AA)
        return x + 24 + self.text(canvas, APP_NAME, x + 24, 43, 16, C_TEXT, 3) / self.s

    def tabs(self, canvas, st: HudState) -> None:
        x = self.brand(canvas, st, 24.0) + 24
        items = (("dashboard", "Dashboard"), ("history", "History"), ("settings", "Settings"), ("info", "Info"))
        widths = [self.text_w(label, 13, 2) / self.s + 28 for _, label in items]
        self.box(canvas, x, 20, x + sum(widths) + 6, 54, 17, C_TILE)
        x += 3
        for (key, label), w in zip(items, widths):
            active = st.tab == key
            hovered = self._hovered(x, 23, x + w, 51)
            if active or hovered:
                self.box(canvas, x, 23, x + w, 51, 14, C_TRACK if active else C_LINE)
            self.text(canvas, label, x + w / 2, 42, 13, C_TEXT if active else C_DIM, 2, align="center")
            self._register(x, 20, x + w, 54, f"tab:{key}")
            x += w
        muted = st.sound_note == "Muted"
        controls = (
            ("play" if st.paused else "pause", "pause", C_GOOD if st.paused else None),
            ("muted" if muted else "sound", "mute", C_CHECK if muted else None),
            ("dash", "hide", None),
        )
        pill0 = 1004 - len(controls) * 32 - 6
        self.box(canvas, pill0, 20, 1004, 54, 17, C_TILE)
        for i, (kind, action, color) in enumerate(controls):
            cx0 = pill0 + 3 + i * 32
            if i:
                cv2.line(canvas, (self.X(cx0), self.Y(29)), (self.X(cx0), self.Y(45)), C_LINE, self.L(1), cv2.LINE_AA)
            self.icon_button(canvas, cx0 + 1, 22, cx0 + 31, 52, kind, action, color)
        right = pill0 - 34.0
        dot = C_GOOD if st.camera_ok and not st.paused else C_NEUTRAL
        live = st.camera_ok and not st.paused
        cam = camera_label(st.camera_name) if live else f"{camera_label(st.camera_name)} {DOT} off"
        tw = self.text_w(cam, 12, 2) / self.s
        choosable = st.camera_choices > 1
        if not choosable:
            right += 16
        chip0, chip1 = right - tw - 22, right + 20
        if choosable and (st.camera_menu or self._hovered(chip0, 22, chip1, 52)):
            self.box(canvas, chip0, 22, chip1, 52, 15, C_TRACK if st.camera_menu else C_TILE)
        self.text(canvas, cam, right, 42, 12, C_SOFT, 2, align="right")
        cv2.circle(canvas, (self.X(right - tw - 10), self.Y(37.5)), self.L(4), dot, -1, cv2.LINE_AA)
        if choosable:
            chevron = np.array([(self.X(right + 6), self.Y(35)), (self.X(right + 10), self.Y(40)), (self.X(right + 14), self.Y(35))])
            cv2.polylines(canvas, [chevron], False, C_SOFT, self.L(1.6), cv2.LINE_AA)
            self._register(chip0, 22, chip1, 52, "camera_menu")
        self.camera_chip = (chip0, chip1)
        if not st.sound_on:
            note = st.sound_note
            self.text(canvas, note, right - tw - 26, 42, 12, C_CHECK, 2, align="right")

    def camera_menu(self, canvas, st: HudState) -> None:
        x1 = self.camera_chip[1] if self.camera_chip else 906
        x0 = x1 - 260
        y0 = 58
        row_h = 40
        y1 = y0 + 12 + row_h * len(st.camera_menu)
        self.shade(canvas, x0 + 3, y0 + 4, x1 + 3, y1 + 4, 12, (0, 0, 0), 0.5)
        self.box(canvas, x0, y0, x1, y1, 12, C_CHIP)
        self.box(canvas, x0, y0, x1, y1, 12, C_LINE, 1)
        for i, (value, label, note, selected) in enumerate(st.camera_menu):
            ry = y0 + 6 + i * row_h
            if self._hovered(x0 + 6, ry, x1 - 6, ry + row_h):
                self.box(canvas, x0 + 6, ry, x1 - 6, ry + row_h, 8, C_TRACK)
            if selected:
                self.glyph(canvas, "check", x0 + 24, ry + row_h / 2, 9, C_GOOD)
            self.text(canvas, label, x0 + 42, ry + 26, 14, C_TEXT if selected else C_SOFT, 2, max_w=150)
            if note:
                self.text(canvas, note, x1 - 18, ry + 26, 11, C_DIM, 1, align="right")
            self._register(x0 + 6, ry, x1 - 6, ry + row_h, f"camsel:{value}")

    def hero(self, canvas, st: HudState, mode: str, x0, y0, x1, y1) -> None:
        bg = C_TILE
        color = self.level_color
        badge = st.level
        label = LABEL[st.level]
        tip = st.tip
        tip_color = C_TEXT
        right_label, right_value = None, None
        sub = ""
        sub_color = C_SLOUCH_SOFT
        if mode == "paused":
            badge, label, color = None, "Paused", C_SOFT
            if st.paused == "locked":
                tip = "Screen locked. Resumes when you unlock."
            elif st.paused == "timed" and st.pause_until:
                tip = f"Until {time.strftime('%H:%M', time.localtime(st.pause_until))}. Camera released."
            else:
                tip = "Camera released. Press play at the top, or P."
        elif mode == "nocam" and st.on_call:
            badge, label, color, tip = None, "On a call", C_SOFT, "Camera is busy. Plumbline continues after the call."
        elif mode == "nocam":
            badge, label, color, tip = None, "Camera", C_NEUTRAL, "Camera not available. Reconnecting..."
        elif mode == "eye":
            bg, badge, label, color = C_EYE_BG, None, "Look far away", C_EYE
            tip = "Find something 6 m / 20 ft away and relax your eyes."
            sub, sub_color = "Blink slowly a few times.", C_DIM
        elif st.calibrating_left is not None:
            badge, label, color = None, "Hold still", C_EYE
            tip = "Sit upright and stay still"
            if st.edge:
                sub, sub_color = EDGE_TIP, C_DIM
            right_label, right_value = "CALIBRATING", str(math.ceil(st.calibrating_left))
            if st.calibrating_left <= 0:
                tip, right_value = "Waiting to see your shoulders", "..."
        elif not st.calibrated:
            badge, label, color = None, "Set up", C_NEUTRAL
            tip = "Sit upright, then press Calibrate"
        elif st.unsure:
            badge, label, color = None, "Recalibrate", C_EYE
            tip, tip_color = (st.moved_text or "Recalibrate to continue").replace(" Recalibrate?", ""), C_TEXT
            sub = "Sit upright, then press Recalibrate. Alerts wait until then."
            sub_color = C_DIM
        elif st.level is None and st.framing == "shoulders":
            badge, label, color = None, "Can't see you", C_SOFT
            tip = "Shoulders out of view. Sit back or tilt the screen down."
            sub, sub_color = "Posture isn't judged until your shoulders are back in view.", C_DIM
        elif st.level is None and st.framing == "turned":
            badge, label, color = None, "Turned away", C_SOFT
            tip = "Face the screen to be checked."
            sub, sub_color = "Posture isn't judged while you're turned.", C_DIM
        elif st.level is None:
            tip = "Sit in front of the camera"
        elif mode == "slouch":
            bg = bgr("2A1513")
            right_label, right_value = "SLOUCHING FOR", fmt_duration(st.slouch_s)
            sub = "Moved your seat or camera? Press Recalibrate." if st.moved else st.sub_tip
        elif st.moved:
            tip, tip_color = st.moved_text or "Looks like you moved. Recalibrate?", C_EYE
        elif st.edge:
            sub, sub_color = EDGE_TIP, C_DIM
        if mode in ("live", "slouch") and st.calibrated and st.calibrating_left is None and st.break_s > 0 and st.sit_s >= st.break_s and mode != "slouch":
            tip, tip_color = f"Time to stand up {DOT} sitting {int(st.sit_s // 60)} min", C_CHECK
        stats = mode == "live" and not right_value and st.calibrated and st.calibrating_left is None
        self.box(canvas, x0, y0, x1, y1, 16, bg)
        self.status_badge(canvas, badge, x0 + 40, y0 + 46, 22, color, "pause" if mode == "paused" else None)
        self.text(canvas, label, x0 + 74, y0 + 66, 52, color, 3, max_w=(x1 - x0) - 74 - (270 if stats else 190 if right_value else 24))
        self.text(canvas, tip, x0 + 22, y0 + 104, 19, tip_color, 2, max_w=x1 - x0 - 44 - (250 if stats else 150 if right_value else 0))
        if sub:
            self.text(canvas, sub, x0 + 22, y0 + 126, 13, sub_color, 1, max_w=x1 - x0 - 200)
        if stats:
            self.hero_stats(canvas, st, x1 - 22, y0 + 20, y1)
        if stats and st.calibrated_at:
            self.text(canvas, calibrated_note(st.calibrated_at), x1 - 22, y1 - 16, 11, C_DIM, 1, align="right")
        if mode == "eye" and st.eye_left is not None:
            cx, cy, r = x1 - 64, (y0 + y1) / 2, 40
            cv2.circle(canvas, (self.X(cx), self.Y(cy)), self.L(r), C_EYE_TRACK, self.L(7), cv2.LINE_AA)
            frac = max(0.0, min(1.0, st.eye_left / st.eye_total)) if st.eye_total else 0
            if frac > 0:
                cv2.ellipse(canvas, (self.X(cx), self.Y(cy)), (self.L(r), self.L(r)), -90, 0, 360 * frac, C_EYE, self.L(7), cv2.LINE_AA)
            self.text(canvas, str(math.ceil(st.eye_left)), cx, cy + 12, 32, C_TEXT, 3, align="center")
        elif right_value:
            self.text(canvas, right_label, x1 - 22, y0 + 34, 11, C_SLOUCH_SOFT if mode == "slouch" else C_DIM, 2, align="right")
            self.text(canvas, right_value, x1 - 22, y0 + 92, 52, (255, 255, 255), 3, align="right")

    def hero_stats(self, canvas, st: HudState, right, top, bottom) -> None:
        ratio = st.sit_s / st.break_s if st.break_s > 0 else 0
        sit_color = C_TEXT if ratio < 0.85 else C_CHECK if ratio < 1 else C_BAD
        cols = ((f"SITTING / {int(st.break_s // 60)} M", fmt_duration(st.sit_s), sit_color, True), ("GOOD STREAK", fmt_duration(st.streak_s), C_TEXT, False))
        x = right
        for label, value, color, note in cols:
            w = 104
            self.text(canvas, label, x, top + 14, 11, C_DIM, 2, align="right")
            self.text(canvas, value, x, top + 52, 30, color, 3, align="right")
            if note:
                self.box(canvas, x - w, top + 62, x, top + 66, 2, C_TRACK)
                fill = w * min(1.0, ratio)
                if fill > 3:
                    self.box(canvas, x - w, top + 62, x - w + fill, top + 66, 2, sit_color)
            x -= w + 28

    def stat_tiles(self, canvas, st: HudState, x0, y0, x1, y1) -> None:
        gap = 10
        w = (x1 - x0 - 2 * gap) / 3
        a0, a1 = x0, x0 + w
        pct_text = "--" if st.today_pct is None else f"{st.today_pct:.0f}%"
        note = None
        if st.today_pct is not None and st.yesterday_pct is not None:
            diff = round(st.today_pct - st.yesterday_pct)
            note = "same as yday" if diff == 0 else f"{'+' if diff > 0 else '-'}{abs(diff)} vs yday"
        self.tile(canvas, a0, y0, a1, y1, "TODAY GOOD", pct_text, pct_color(st.today_pct) if st.today_pct is not None else C_TEXT, note)
        bx0, bx1 = a0 + 14, a1 - 14
        self.box(canvas, bx0, y1 - 16, bx1, y1 - 11, 2.5, C_TRACK)
        if st.today_pct is None:
            self.text(canvas, "needs 1 min at desk", a0 + 14, y1 - 24, 11, C_DIM, 1)
        elif st.today_pct > 0:
            self.box(canvas, bx0, y1 - 16, bx0 + max(5, (bx1 - bx0) * st.today_pct / 100), y1 - 11, 2.5, pct_color(st.today_pct))
        gx = bx0 + (bx1 - bx0) * 0.8
        self.box(canvas, gx - 1, y1 - 20, gx + 1, y1 - 7, 1, C_TEXT)
        self.text(canvas, "80% goal", gx, y1 - 24, 10, C_DIM, 1, align="center")
        b0 = a1 + gap
        b1 = b0 + w
        self.box(canvas, b0, y0, b1, y1, 12, C_TILE)
        self.text(canvas, "TOP ISSUE TODAY", b0 + 14, y0 + 21, 12, C_DIM, 2, max_w=w - 28)
        if st.top_issue:
            issue, hour = st.top_issue
            self.text(canvas, ISSUE_NAMES[issue], b0 + 14, y0 + 52, 17, C_TEXT, 3, max_w=w - 28)
            bent = int(float(st.today.get("bent_s", 0)) // 60)
            parts = ([f"{bent} min head down"] if bent else []) + ([f"~{hour:02d}:00"] if hour is not None else [])
            if parts:
                self.text(canvas, f" {DOT} ".join(parts), b0 + 14, y1 - 14, 12, C_DIM, 1, max_w=w - 28)
        else:
            self.text(canvas, "Nothing yet", b0 + 14, y0 + 52, 17, C_DIM, 3)
        c0 = b1 + gap
        today = st.today
        alerts = int(today.get("slouch_alerts", 0))
        self.tile(canvas, c0, y0, x1, y1, "ALERTS", str(alerts), C_TEXT)
        breaks, eyes = int(today.get("breaks", 0)), int(today.get("eye_breaks", 0))
        self.text(canvas, f"{breaks} break{'s' if breaks != 1 else ''} {DOT} {eyes} eye break{'s' if eyes != 1 else ''}", c0 + 14, y1 - 14, 12, C_DIM, 1, max_w=x1 - c0 - 28)

    def week_card(self, canvas, st: HudState, x0, y0, x1, y1) -> None:
        self.box(canvas, x0, y0, x1, y1, 14, C_TILE)
        self.text(canvas, "LAST 7 DAYS", x0 + 14, y0 + 22, 11, C_DIM, 2)
        n = len(st.week)
        gap = 8
        bw = (x1 - x0 - 28 - gap * (n - 1)) / n
        top, bottom = y0 + 34, y1 - 26
        goal = bottom - (bottom - top) * 0.8
        self.dashed(canvas, (self.X(x0 + 14), self.Y(goal)), (self.X(x1 - 14), self.Y(goal)), C_LINE, self.L(1), self.L(3), self.L(4))
        self.text(canvas, "80% goal", x1 - 14, y0 + 22, 10, C_DIM, 1, align="right")
        for i, (day, pct) in enumerate(st.week):
            bx = x0 + 14 + i * (bw + gap)
            today = i == n - 1
            if pct is None:
                self.box(canvas, bx, bottom - 3, bx + bw, bottom, 1.5, C_LINE)
            else:
                bt = bottom - (bottom - top) * pct / 100
                self.box(canvas, bx, bt, bx + bw, bottom, 4, pct_color(pct))
                if bottom - bt >= 22:
                    self.text(canvas, f"{pct:.0f}", bx + bw / 2, bt + 15, 11, C_INK, 3, align="center")
            self.text(canvas, "Today" if today else day.strftime("%a")[:2], bx + bw / 2, y1 - 9, 10, C_TEXT if today else C_DIM, 2 if today else 1, align="center")

    def strip_card(self, canvas, st: HudState, x0, y0, x1, y1) -> None:
        self.box(canvas, x0, y0, x1, y1, 14, C_TILE)
        ix0, ix1 = x0 + 14, x1 - 14
        parts = [float(st.today.get(k, 0)) for k in ("good_s", "warn_s", "bad_s")]
        desk = sum(parts)
        hours, minutes = divmod(int(desk // 60), 60)
        self.text(canvas, "TODAY AT DESK", ix0, y0 + 22, 11, C_DIM, 2)
        self.text(canvas, f"{hours} h {minutes:02d} m" if hours else f"{minutes} m", ix1, y0 + 22, 13, C_TEXT, 2, align="right")
        if desk < 60:
            self.text(canvas, "Your sitting time shows here, colored by posture", (ix0 + ix1) / 2, (y0 + y1) / 2, 13, C_DIM, 1, align="center")
            return
        by0, by1 = y0 + 58, y0 + 66
        gap = 4
        shown = [(level, part) for level, part in zip((GOOD, WARN, BAD), parts) if part > 0]
        usable = max(1.0, ix1 - ix0 - gap * (len(shown) - 1))
        widths = [max(4.0, usable * part / desk) for _, part in shown]
        widths = [w * usable / sum(widths) for w in widths]
        bx, label_x = ix0, ix0
        for (level, part), w in zip(shown, widths):
            self.box(canvas, bx, by0, bx + w, by1, 4, COLOR[level])
            lx = max(bx, label_x)
            pct = f"{100 * part / desk:.0f}%"
            need = (self.text_w(pct, 16, 3) + self.text_w(LABEL[level], 11, 2)) / self.s + 6
            if lx + need <= ix1:
                pw = self.text(canvas, pct, lx, y0 + 50, 16, COLOR[level], 3) / self.s
                nw = self.text(canvas, LABEL[level], lx + pw + 6, y0 + 50, 11, C_DIM, 2) / self.s
                mw = self.text(canvas, fmt_minutes(part), lx, y0 + 84, 11, C_SOFT, 2) / self.s
                label_x = lx + max(pw + 6 + nw, mw) + 14
            bx += w + gap
        ticks = st.ticks or []
        now = dt.datetime.now()
        last = (now.hour * 60 + now.minute) // TICK_MIN
        used = [i for i, t in enumerate(ticks[: last + 1]) if sum(t) >= 30]
        first = max(0, min(used[0] if used else last, last - RIBBON_MIN_TICKS + 1))
        span = last - first + 1
        ry0, ry1 = y0 + 104, y1 - 66
        tw = (ix1 - ix0) / span
        gap = 2 if tw >= 8 else 1 if tw >= 4 else 0
        gap_start = None
        for k in range(span + 1):
            t = ticks[first + k] if k < span and first + k < len(ticks) else None
            on = t is not None and sum(t) >= 30
            tx0 = ix0 + k * tw
            if on:
                total = sum(t)
                yb = ry1
                for level in (GOOD, WARN, BAD):
                    h = (ry1 - ry0) * t[level] / total
                    if h >= 1:
                        self.box(canvas, tx0, yb - h, tx0 + tw - gap, yb, 0, COLOR[level])
                        yb -= h
            elif k < span:
                self.box(canvas, tx0, ry1 - 3, tx0 + tw - gap, ry1, 0, C_LINE)
            if not on and k < span and any(sum(ticks[i]) >= 30 for i in range(first, first + k)):
                gap_start = k if gap_start is None else gap_start
            elif gap_start is not None:
                if on and k - gap_start >= 2:
                    self.text(canvas, "break", ix0 + (gap_start + k) / 2 * tw, ry1 - 12, 10, C_DIM, 1, align="center")
                gap_start = None
        labels = 4 if ix1 - ix0 > 400 else 2
        for n in range(labels):
            k = int(span * n / labels)
            minute = (first + k) * TICK_MIN
            self.text(canvas, f"{minute // 60:02d}:{minute % 60:02d}", ix0 + k * tw, ry1 + 18, 10, C_DIM, 1)
        self.text(canvas, "now", ix1, ry1 + 18, 10, C_TEXT, 1, align="right")
        halves = []
        per = 30 // TICK_MIN
        for h0 in range(first - first % per, last + 1, per):
            chunk = ticks[h0:h0 + per]
            total = sum(sum(t) for t in chunk)
            if total >= 600:
                halves.append((100 * sum(t[0] for t in chunk) / total, h0 * TICK_MIN))
        if len(halves) >= 2:
            best, worst = max(halves), min(halves)
            line = f"Best {best[1] // 60:02d}:{best[1] % 60:02d} {best[0]:.0f}% good {DOT} Worst {worst[1] // 60:02d}:{worst[1] % 60:02d} {worst[0]:.0f}%"
            self.text(canvas, line, ix0, y1 - 14, 12, C_SOFT, 1, max_w=ix1 - ix0)

    def camera_tile(self, canvas, frame, landmarks, st: HudState, mode: str, min_vis: float, x0, y0, x1, y1) -> None:
        with self.video_rect(x0, y0, x1, y1):
            if mode in ("live", "slouch", "eye") and frame is not None and st.camera_view == "figure" and not st.peek:
                self.tile_mode = "figure"
                self.place_figure(canvas, frame.shape)
                to_canvas = self.figure_transform(frame.shape, landmarks, st, min_vis, x0, y0, x1, y1)
                self.draw_figure(canvas, landmarks, to_canvas, st, min_vis, x0, y0, x1, y1)
                return
            if mode in ("live", "slouch", "eye") and frame is not None:
                self.tile_mode = "photo"
                to_canvas = self.place_video(canvas, frame)
                if landmarks is not None:
                    self.draw_pose(canvas, landmarks, to_canvas, self.level_color, min_vis, st)
            else:
                self.box(canvas, x0, y0, x1, y1, 14, C_PAUSE_BG)
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                if mode == "paused":
                    cv2.circle(canvas, (self.X(cx), self.Y(cy)), self.L(30), C_PAUSE_RING, self.L(2), cv2.LINE_AA)
                    self.glyph(canvas, "pause", cx, cy, 13, C_SOFT)
                else:
                    self.text(canvas, "Camera in use" if st.on_call else "No camera", cx, cy + 6, 16, C_DIM, 2, align="center")
        if st.toast:
            self.pill(canvas, st.toast, (x0 + x1) / 2, y1 - 22, 12, C_TEXT, C_BG, alpha=0.85, pad=10)

    def camera_tip_card(self, canvas, st: HudState, x0, y0, x1, y1) -> None:
        self.box(canvas, x0, y0, x1, y1, 14, C_TILE)
        self.text(canvas, "CAMERA TIP", x0 + 14, y0 + 22, 11, C_DIM, 2)
        builtin = "facetime" in st.camera_name.lower() or "built-in" in st.camera_name.lower()
        title = "Camera sees only your face" if builtin else "Camera can't see your shoulders"
        self.text(canvas, title, x0 + 14, y0 + 52, 17, C_TEXT, 2, max_w=x1 - x0 - 28)
        lines = ("Tilt the screen back a little", "Or sit about 60 cm away", "Or use an iPhone or the GoPro")
        for i, line in enumerate(lines):
            ly = y0 + 82 + i * 24
            cv2.circle(canvas, (self.X(x0 + 20), self.Y(ly - 5)), self.L(3), C_SOFT, -1, cv2.LINE_AA)
            self.text(canvas, line, x0 + 32, ly, 14, C_SOFT, 1, max_w=x1 - x0 - 46)
        if st.camera_choices < 2:
            self.text(canvas, "Only this camera is connected.", x0 + 14, y1 - 26, 13, C_DIM, 1, max_w=x1 - x0 - 28)
            return
        bx0, by0, bx1, by1 = x0 + 14, y1 - 50, x1 - 14, y1 - 14
        hovered = self._hovered(bx0, by0, bx1, by1)
        self.box(canvas, bx0, by0, bx1, by1, 10, C_LINE if hovered else C_TRACK)
        self.text(canvas, "Switch camera", (bx0 + bx1) / 2, (by0 + by1) / 2 + 5, 14, C_TEXT, 2, align="center")
        self._register(bx0, by0, bx1, by1, "camera_menu")

    def now_card(self, canvas, st: HudState, x0, y0, x1, y1) -> None:
        self.box(canvas, x0, y0, x1, y1, 14, C_TILE)
        self.text(canvas, "RIGHT NOW", x0 + 14, y0 + 22, 11, C_DIM, 2)
        self.text(canvas, "vs ghost", x1 - 14, y0 + 22, 10, C_DIM, 1, align="right")
        if not st.checks:
            self.text(canvas, "Shows when you're in view", x0 + 14, (y0 + y1) / 2 + 12, 13, C_DIM, 1, max_w=x1 - x0 - 28)
            return
        rows = st.checks
        row_h = (y1 - y0 - 36) / len(rows)
        for i, row in enumerate(rows):
            cy = y0 + 32 + i * row_h + row_h / 2
            color = COLOR[row.level] if row.level != GOOD else C_GOOD
            cv2.circle(canvas, (self.X(x0 + 19), self.Y(cy)), self.L(4), color, -1, cv2.LINE_AA)
            self.text(canvas, row.label, x0 + 32, cy + 5, 13, C_SOFT if row.level == GOOD else C_TEXT, 2)
            self.text(canvas, row.value, x1 - 14, cy + 5, 13, C_SOFT if row.level == GOOD else color, 2, align="right")

    def up_next_card(self, canvas, st: HudState, mode: str, x0, y0, x1, y1) -> None:
        self.box(canvas, x0, y0, x1, y1, 14, C_TILE)
        self.text(canvas, "UP NEXT", x0 + 14, y0 + 22, 11, C_DIM, 2)

        def until(seconds: Optional[float]) -> str:
            if seconds is None:
                return "Off"
            if seconds <= 0:
                return "now"
            return f"in {max(1, math.ceil(seconds / 60))} min"

        if mode == "paused":
            rows = [("Monitoring", "paused", C_SOFT)]
            if st.pause_until:
                rows.append(("Resumes", time.strftime("%H:%M", time.localtime(st.pause_until)), C_TEXT))
        else:
            stand = st.break_s - st.sit_s if st.break_s > 0 else None
            rows = [
                ("Stand up", until(stand), C_CHECK if stand is not None and stand <= 0 else C_TEXT),
                ("Eye break", "now" if st.eye_left is not None else until(st.eye_next_s), C_EYE if st.eye_left is not None else C_TEXT),
            ]
            if not st.sound_on and st.sound_note != "Muted":
                rows.append(("Chimes", st.sound_note, C_CHECK))
        row_h = (y1 - y0 - 32) / max(2, len(rows))
        for i, (label, value, color) in enumerate(rows):
            ry = y0 + 30 + i * row_h
            if i:
                cv2.line(canvas, (self.X(x0 + 14), self.Y(ry)), (self.X(x1 - 14), self.Y(ry)), C_LINE, 1, cv2.LINE_AA)
            self.text(canvas, label, x0 + 14, ry + row_h / 2 + 5, 14, C_SOFT, 2)
            self.text(canvas, value, x1 - 14, ry + row_h / 2 + 5, 14, color, 2, align="right")

    def dashboard(self, canvas, frame, landmarks, st: HudState, mode: str, min_vis: float) -> None:
        self.hero(canvas, st, mode, 20, 64, 650, 200)
        self.stat_tiles(canvas, st, 20, 210, 650, 304)
        if sum(1 for _, pct in st.week if pct is not None) >= 2:
            self.week_card(canvas, st, 20, 314, 300, 580)
            self.strip_card(canvas, st, 310, 314, 650, 580)
        else:
            self.strip_card(canvas, st, 20, 314, 650, 580)
        self.camera_tile(canvas, frame, landmarks, st, mode, min_vis, 660, 64, 1004, 322)
        live = mode in ("live", "slouch") and st.calibrating_left is None
        ask = None
        if live and not st.calibrated:
            ask = ("Calibrate", C_GOOD)
        elif live and (st.moved or st.unsure):
            ask = ("Recalibrate", C_EYE)
        card_y1 = 520 if ask else 580
        if not st.demo and (self.coach_alpha < 0.99 or self.coach_last is None):
            if st.framing == "shoulders" and st.framing_s >= CAMERA_TIP_AFTER_S and mode == "live":
                self.camera_tip_card(canvas, st, 660, 332, 1004, card_y1)
            elif ask or mode == "paused":
                self.up_next_card(canvas, st, mode, 660, 332, 1004, card_y1) if mode == "paused" else self.now_card(canvas, st, 660, 332, 1004, card_y1)
            else:
                self.now_card(canvas, st, 660, 332, 1004, 476)
                self.up_next_card(canvas, st, mode, 660, 486, 1004, 580)
        issue = None if st.demo else self.coach_last
        alpha = 1.0 if st.demo else self.coach_alpha
        if alpha > 0.01 and (st.demo or self.coach_last is not None):
            bx0, by0, bx1, by1 = 660, 332, 1004, card_y1
            bg, fg, sub = (bgr("2A1513"), (255, 255, 255), C_SLOUCH_SOFT) if mode == "slouch" else (C_TILE, C_TEXT, C_DIM)
            px0, py0, px1, py1 = self.X(bx0) - 1, self.Y(by0) - 1, self.X(bx1) + 1, self.Y(by1) + 1
            before = canvas[py0:py1, px0:px1].copy()
            self.coach_card(canvas, bx0, by0, bx1, by1, issue, self.now, bg, fg, sub)
            if alpha < 0.99:
                canvas[py0:py1, px0:px1] = cv2.addWeighted(canvas[py0:py1, px0:px1], alpha, before, 1 - alpha, 0)
        if ask:
            self.compact_button(canvas, 660, 530, 1004, 580, ask[0], "calibrate", ask[1], C_INK)

    def settings_view(self, canvas, st: HudState) -> None:
        cols = {0: (20.0, 504.0), 1: (520.0, 1004.0)}
        ys = {0: 66.0, 1: 66.0}
        for row in st.settings_rows:
            col = row.get("col", 0)
            x0, x1 = cols[col]
            y = ys[col]
            kind = row["kind"]
            if kind == "header":
                self.text(canvas, row["label"], x0 + 4, y + 22, 11, C_DIM, 2)
                ys[col] = y + 30
                continue
            h = 40.0
            if kind == "action":
                self.compact_button(canvas, x0, y, x1, y + h, row["label"], row["action"])
                ys[col] = y + h + 4
                continue
            self.box(canvas, x0, y, x1, y + h, 10, C_TILE)
            self.text(canvas, row["label"], x0 + 14, y + 25, 14, C_TEXT, 2, max_w=(x1 - x0) * 0.5)
            if kind == "toggle":
                on = bool(row["value"])
                tx1, tx0 = x1 - 14, x1 - 60
                self.box(canvas, tx0, y + 9, tx1, y + 31, 11, C_GOOD if on else C_LINE)
                knob = tx1 - 11 if on else tx0 + 11
                cv2.circle(canvas, (self.X(knob), self.Y(y + 20)), self.L(8.5), (255, 255, 255) if on else C_SOFT, -1, cv2.LINE_AA)
                if self._hovered(x0, y, x1, y + h):
                    self.box(canvas, x0, y, x1, y + h, 10, C_TRACK, 1)
                self._register(x0, y, x1, y + h, row["action"])
            elif kind == "stepper":
                self.compact_button(canvas, x1 - 52, y + 6, x1 - 10, y + h - 6, "+", row["action"] + ":+", C_TRACK)
                self.text(canvas, row["value"], x1 - 100, y + 26, 15, C_TEXT, 2, align="center")
                self.compact_button(canvas, x1 - 190, y + 6, x1 - 148, y + h - 6, "-", row["action"] + ":-", C_TRACK)
            elif kind == "segment":
                ox = x1 - 10
                for value, label, selected in reversed(row["options"]):
                    w = self.text_w(label, 12, 2) / self.s + 22
                    bx0 = ox - w
                    hovered = self._hovered(bx0, y + 7, ox, y + h - 7)
                    if selected or hovered:
                        self.box(canvas, bx0, y + 7, ox, y + h - 7, 8, C_TRACK if selected else C_LINE)
                    self.text(canvas, label, bx0 + w / 2, y + 25, 12, C_TEXT if selected else C_DIM, 2, align="center")
                    self._register(bx0, y + 7, ox, y + h - 7, f"{row['action']}:={value}")
                    ox = bx0 - 4
            ys[col] = y + h + 4

    INFO_STEPS = (
        ("Camera", "10 frames a second, shrunk to 640 px.", "Kept in memory only, then dropped."),
        ("Find you", "MediaPipe Pose runs on this Mac and", "finds 5 points: nose, ears, shoulders."),
        ("Compare", "Head height, distance, shoulder level,", "head tilt, looking down vs. calibration."),
        ("Decide", "A change must hold 1.2 s to show. The chime", "waits for your delay (half when on phone)."),
    )
    INFO_PRIVACY = (
        ("Video stays on this Mac", "Never uploaded or saved. Tile shows a figure, not your face."),
        ("No account, no tracking", "No analytics, no ads, no cloud."),
        ("Internet: once", "Pose model download from Google. GoPro talks over the USB cable."),
        ("Saved: numbers only", "config.json: settings, calibration. history.json: minutes per day."),
        ("Camera off when paused", "Pause or screen lock releases the camera."),
    )

    def info_figure(self, canvas, x0, y0, x1, y1) -> None:
        self.box(canvas, x0, y0, x1, y1, 12, C_TILE)
        self.text(canvas, "WHAT IT LOOKS AT", x0 + 14, y0 + 22, 11, C_DIM, 2)
        cx, cy = x0 + 96, y0 + 96
        cv2.ellipse(canvas, (self.X(cx), self.Y(cy - 28)), (self.L(26), self.L(32)), 0, 0, 360, C_TRACK, -1, cv2.LINE_AA)
        body = np.array([(cx - 70, y1 - 10), (cx - 60, cy + 22), (cx - 46, cy + 12), (cx + 46, cy + 12), (cx + 60, cy + 22), (cx + 70, y1 - 10)])
        cv2.fillPoly(canvas, [np.array([(self.X(px), self.Y(py)) for px, py in body])], C_TRACK, cv2.LINE_AA)
        pts = {"nose": (cx, cy - 22), "le": (cx - 26, cy - 30), "re": (cx + 26, cy - 30), "ls": (cx - 46, cy + 14), "rs": (cx + 46, cy + 14)}
        for a, b in (("le", "re"), ("le", "ls"), ("re", "rs"), ("ls", "rs")):
            cv2.line(canvas, (self.X(pts[a][0]), self.Y(pts[a][1])), (self.X(pts[b][0]), self.Y(pts[b][1])), C_GOOD, self.L(2), cv2.LINE_AA)
        for p in pts.values():
            cv2.circle(canvas, (self.X(p[0]), self.Y(p[1])), self.L(4.5), C_INK, -1, cv2.LINE_AA)
            cv2.circle(canvas, (self.X(p[0]), self.Y(p[1])), self.L(4.5), C_GOOD, self.L(2), cv2.LINE_AA)
        tx = x0 + 200
        self.text(canvas, "Only 5 points.", tx, y0 + 64, 15, C_TEXT, 3)
        self.text(canvas, "No face recognition,", tx, y0 + 88, 12, C_SOFT, 1)
        self.text(canvas, "no identity, no photos.", tx, y0 + 106, 12, C_SOFT, 1)
        self.text(canvas, "The green camera light shows", tx, y0 + 132, 11, C_DIM, 1)
        self.text(canvas, "when the camera is on.", tx, y0 + 148, 11, C_DIM, 1)

    def info_view(self, canvas, st: HudState) -> None:
        x0, x1 = 20.0, 504.0
        self.text(canvas, "HOW IT WORKS", x0 + 4, 88, 11, C_DIM, 2)
        y = 98.0
        for i, (title, line1, line2) in enumerate(self.INFO_STEPS):
            self.box(canvas, x0, y, x1, y + 112, 12, C_TILE)
            cv2.circle(canvas, (self.X(x0 + 34), self.Y(y + 34)), self.L(16), C_TRACK, -1, cv2.LINE_AA)
            self.text(canvas, str(i + 1), x0 + 34, y + 40, 15, C_TEXT, 3, align="center")
            self.text(canvas, title, x0 + 62, y + 40, 17, C_TEXT, 3)
            self.text(canvas, line1, x0 + 62, y + 70, 13, C_SOFT, 1, max_w=x1 - x0 - 76)
            self.text(canvas, line2, x0 + 62, y + 92, 13, C_SOFT, 1, max_w=x1 - x0 - 76)
            y += 120
        rx0, rx1 = 520.0, 1004.0
        self.text(canvas, "PRIVACY", rx0 + 4, 88, 11, C_DIM, 2)
        self.info_figure(canvas, rx0, 98, rx1, 266)
        y = 274.0
        for title, line in self.INFO_PRIVACY:
            self.box(canvas, rx0, y, rx1, y + 56, 10, C_TILE)
            cv2.circle(canvas, (self.X(rx0 + 26), self.Y(y + 28)), self.L(11), C_GOOD, -1, cv2.LINE_AA)
            self.glyph(canvas, "check", rx0 + 26, y + 28, 11, C_INK)
            self.text(canvas, title, rx0 + 48, y + 24, 14, C_TEXT, 3, max_w=rx1 - rx0 - 62)
            self.text(canvas, line, rx0 + 48, y + 44, 11, C_DIM, 1, max_w=rx1 - rx0 - 62)
            y += 62

    def render(self, frame, landmarks, st: HudState, min_vis: float, now: float) -> np.ndarray:
        canvas = np.empty((self.h, self.w, 3), dtype=np.uint8)
        self.buttons = []
        dt_s = min(0.5, max(0.0, now - self.now)) if self.now else 0.0
        self.now = now
        target = np.array(C_EYE if st.unsure else COLOR[st.level] if st.calibrated else C_NEUTRAL, dtype=np.float64)
        if self.shown_color is None:
            self.shown_color = target
        else:
            self.shown_color = self.shown_color + (target - self.shown_color) * (1 - math.exp(-dt_s / 0.12))
        self.level_color = tuple(int(c) for c in self.shown_color)
        self.update_coach(st, now)
        target_alpha = 1.0 if self.coach_issue is not None else 0.0
        self.coach_alpha += (target_alpha - self.coach_alpha) * (1 - math.exp(-dt_s / 0.15))
        fading = abs(target_alpha - self.coach_alpha) > 0.01 or float(np.abs(target - self.shown_color).max()) > 1
        if st.paused:
            mode = "paused"
        elif not st.camera_ok:
            mode = "nocam"
        elif st.eye_left is not None:
            mode = "eye"
        elif st.level == BAD and st.slouch_s > 0 and st.calibrated:
            mode = "slouch"
        else:
            mode = "live"
        self.lively = fading or st.demo or st.calibrating_left is not None or mode in ("slouch", "eye")

        if mode == "slouch":
            frame_color, frame_w = C_BAD, 7
            if st.pulse and st.slouch_alerting:
                phase = 0.5 + 0.5 * math.sin(now * 2 * math.pi * 1.2)
                frame_color = tuple(int(c * (0.7 + 0.3 * phase)) for c in C_BAD)
        elif mode == "eye":
            frame_color, frame_w = C_EYE, 5
        elif mode in ("paused", "nocam"):
            frame_color, frame_w = C_LINE, 5
        else:
            frame_color, frame_w = self.level_color, 5
        fill_solid(canvas, frame_color)
        self.box(canvas, frame_w, frame_w, self.W - frame_w, self.H - frame_w, 18, C_BG)

        self.tabs(canvas, st)
        if st.tab == "history":
            with self.content_area(66):
                self.history_view(canvas, st)
        elif st.tab == "settings":
            self.settings_view(canvas, st)
        elif st.tab == "info":
            self.info_view(canvas, st)
        else:
            self.dashboard(canvas, frame, landmarks, st, mode, min_vis)

        if st.camera_menu:
            self.camera_menu(canvas, st)
        if st.toast and st.tab != "dashboard":
            self.pill(canvas, st.toast, self.W / 2, self.H - 40, 14, C_TEXT, C_BG, alpha=0.9)
        if st.show_help:
            self.help_overlay(canvas)
        return canvas
