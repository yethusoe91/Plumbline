from __future__ import annotations

import datetime as dt
import math
import time
from typing import Optional

import cv2

from ..core import BAD, GOOD, LABEL, WARN, fmt_duration, fmt_minutes
from ..history import RIBBON_MIN_TICKS, TICK_MIN
from ..posture import EDGE_TIP, ISSUE_NAMES
from ..theme import (
    COLOR,
    C_BAD,
    C_CHECK,
    C_DIM,
    C_EYE,
    C_EYE_BG,
    C_EYE_TRACK,
    C_GOOD,
    C_INK,
    C_LINE,
    C_NEUTRAL,
    C_SLOUCH_SOFT,
    C_SOFT,
    C_TEXT,
    C_TILE,
    C_TRACK,
    DOT,
    bgr,
    pct_color,
)
from .state import CAMERA_TIP_AFTER_S, HudState, calibrated_note


class DashboardMixin:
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
