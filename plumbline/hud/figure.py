from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Optional

import cv2
import numpy as np

from ..core import BAD, GOOD, WARN
from ..pose import L_EAR, L_SHOULDER, NOSE, R_EAR, R_SHOULDER, in_frame, visibility
from ..theme import (
    C_BAD,
    C_BG,
    C_CHECK,
    C_DIM,
    C_EYE,
    C_FIG_BG,
    C_FIG_GRID,
    C_GOOD,
    C_INK,
    C_LINE,
    C_MUTED_BAR,
    C_NEUTRAL,
    C_PAUSE_BG,
    C_PAUSE_RING,
    C_SOFT,
    C_TEXT,
    C_TILE,
    C_TRACK,
    C_VIDEO,
    fill_solid,
)
from .state import FIGURE_CAPTION, HudState


class FigureMixin:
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

    @contextmanager
    def video_rect(self, x0: float, y0: float, x1: float, y1: float):
        self.VX0, self.VY0, self.VX1, self.VY1 = x0, y0, x1, y1
        try:
            yield
        finally:
            for name in ("VX0", "VY0", "VX1", "VY1"):
                self.__dict__.pop(name, None)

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
