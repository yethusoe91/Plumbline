from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Optional

import cv2
import numpy as np

from ..core import APP_NAME, BAD, GOOD, WARN
from ..theme import CAP_HEIGHT, C_BG, C_DIM, C_INK, C_NEUTRAL, C_PAUSE_RING, C_SOFT, C_TEXT, C_TILE, C_TRACK, FONT
from .state import HudState


class Canvas:
    W, H = 1024, 600
    VX0, VY0, VX1, VY1 = 21, 21, 621, 579
    PX0, PX1 = 631, 1003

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
    def mix(a, b, t: float):
        return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))

    @staticmethod
    def rotate(p, pivot, deg: float):
        r = math.radians(deg)
        c, s_ = math.cos(r), math.sin(r)
        dx, dy = p[0] - pivot[0], p[1] - pivot[1]
        return pivot[0] + dx * c - dy * s_, pivot[1] + dx * s_ + dy * c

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

    def dashed_circle(self, img, center, r: int, color, thick: int) -> None:
        for a in range(0, 360, 30):
            cv2.ellipse(img, center, (r, r), 0, a, a + 15, color, thick, cv2.LINE_AA)

    def tile(self, canvas, x0, y0, x1, y1, label: str, value: str, value_color=C_TEXT, label_right: Optional[str] = None) -> None:
        self.box(canvas, x0, y0, x1, y1, 12, C_TILE)
        self.text(canvas, label, x0 + 14, y0 + 21, 12, C_DIM, 2, max_w=x1 - x0 - 28)
        if label_right:
            self.text(canvas, label_right, x1 - 14, y0 + 21, 12, C_DIM, 2, align="right")
        self.text(canvas, value, x0 + 14, y0 + 61, 34, value_color, 2, max_w=x1 - x0 - 28)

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
