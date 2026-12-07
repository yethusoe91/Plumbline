from __future__ import annotations

import math

import cv2
import numpy as np

from ..camera import camera_label
from ..core import fmt_duration
from ..posture import ISSUE_NAMES
from ..theme import (
    C_BAD,
    C_BG,
    C_CHECK,
    C_CHIP,
    C_DIM,
    C_GOOD,
    C_INK,
    C_LINE,
    C_NEUTRAL,
    C_SOFT,
    C_TEXT,
    C_TILE,
    C_TRACK,
    DOT,
    pct_color,
)
from .state import HudState, KEY_HELP


class PagesMixin:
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
