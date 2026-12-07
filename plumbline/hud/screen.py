from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..core import BAD
from ..theme import COLOR, C_BAD, C_BG, C_EYE, C_LINE, C_NEUTRAL, C_TEXT, fill_solid
from .canvas import Canvas
from .dashboard import DashboardMixin
from .figure import FigureMixin
from .pages import PagesMixin
from .state import HudState


class Hud(PagesMixin, DashboardMixin, FigureMixin, Canvas):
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
