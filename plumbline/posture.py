from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Optional

import numpy as np

from .core import BAD, DEG, GOOD, WARN
from .pose import L_EAR, L_SHOULDER, NOSE, R_EAR, R_SHOULDER, in_frame, line_angle, point, visibility


@dataclass
class Metrics:
    neck_ratio: Optional[float] = None
    shoulder_width: Optional[float] = None
    shoulder_tilt: Optional[float] = None
    head_roll: Optional[float] = None
    side_angle: Optional[float] = None
    ear_y: Optional[float] = None
    shoulder_y: Optional[float] = None
    mid_x: Optional[float] = None
    head_pitch: Optional[float] = None


EDGE_TIP = "Shoulders near the edge. Tilt the screen down a little."
EDGE_Y = 0.92
EDGE_RELEASE = 0.04


MIN_SHOULDER_TO_EAR = 1.4
SHOULDER_JUMP = 0.12
EAR_STILL = 0.06
GUESS_WIDTH = 0.85
TURNED_WIDTH = 0.6
STILL_MOVE = 0.04


RELEASE = 0.8


CALIB_MAX_SPREAD = 0.03


def framing_problem(lm, view: str, min_vis: float) -> Optional[str]:
    if lm is None or view == "side":
        return None
    ears = [i for i in (L_EAR, R_EAR) if visibility(lm, i) >= min_vis and in_frame(lm, i)]
    if not ears:
        return None
    shoulders_ok = all(visibility(lm, i) >= min_vis and in_frame(lm, i) for i in (L_SHOULDER, R_SHOULDER))
    if not shoulders_ok:
        return "shoulders"
    ear_y = sum(lm[i].y for i in ears) / len(ears)
    if (lm[L_SHOULDER].y + lm[R_SHOULDER].y) / 2 <= ear_y:
        return "shoulders"
    if len(ears) == 2:
        ear_dx = abs(lm[L_EAR].x - lm[R_EAR].x)
        if abs(lm[L_SHOULDER].x - lm[R_SHOULDER].x) < MIN_SHOULDER_TO_EAR * ear_dx:
            return "shoulders"
    return None


def near_edge(lm, view: str, was: bool = False) -> bool:
    if lm is None or view == "side":
        return False
    return (lm[L_SHOULDER].y + lm[R_SHOULDER].y) / 2 > EDGE_Y - (EDGE_RELEASE if was else 0.0)


def implausible(m, baseline: Optional[dict]) -> bool:
    if m is None or not baseline or m.shoulder_y is None or m.ear_y is None:
        return False
    sy, ey, sw = baseline.get("shoulder_y"), baseline.get("ear_y"), baseline.get("shoulder_width")
    if sy is None or ey is None:
        return False
    if sw is None or m.shoulder_width is None:
        return False
    narrower = m.shoulder_width < sw * GUESS_WIDTH
    return m.shoulder_y < sy - SHOULDER_JUMP and abs(m.ear_y - ey) < EAR_STILL and narrower


def turned_away(m, baseline: Optional[dict]) -> bool:
    sw = (baseline or {}).get("shoulder_width")
    return bool(m is not None and sw and m.shoulder_width is not None and m.shoulder_width < sw * TURNED_WIDTH)


def calibration_problem(samples: list, baseline: dict, view: str) -> Optional[str]:
    if view == "side":
        return None
    if (baseline.get("shoulder_y") or 0) > EDGE_Y:
        return "Shoulders too low. Tilt the screen back, try again"
    for key in ("shoulder_y", "ear_y"):
        values = [getattr(m, key) for m in samples if getattr(m, key) is not None]
        if len(values) > 2 and float(np.std(values)) > CALIB_MAX_SPREAD:
            return "You moved. Sit still for 3 s, try again"
    return None


def compute_metrics(lm, w: int, h: int, view: str, min_vis: float) -> Optional[Metrics]:
    if view == "side":
        sides = [(L_EAR, L_SHOULDER), (R_EAR, R_SHOULDER)]
        ear_i, sh_i = max(sides, key=lambda s: min(visibility(lm, s[0]), visibility(lm, s[1])))
        if min(visibility(lm, ear_i), visibility(lm, sh_i)) < min_vis:
            return None
        ear, sh = point(lm, ear_i, w, h), point(lm, sh_i, w, h)
        angle = math.degrees(math.atan2(abs(ear[0] - sh[0]), max(sh[1] - ear[1], 1e-6)))
        return Metrics(side_angle=angle, ear_y=ear[1] / h, shoulder_y=sh[1] / h, mid_x=sh[0] / w)

    if framing_problem(lm, view, min_vis) is not None:
        return None
    if visibility(lm, L_SHOULDER) < min_vis or visibility(lm, R_SHOULDER) < min_vis:
        return None
    ls, rs = point(lm, L_SHOULDER, w, h), point(lm, R_SHOULDER, w, h)
    width_px = float(np.linalg.norm(ls - rs))
    if width_px < 1e-3:
        return None
    ears = [i for i in (L_EAR, R_EAR) if visibility(lm, i) >= min_vis]
    if not ears:
        return None
    ear_mid = np.mean([point(lm, i, w, h) for i in ears], axis=0)
    shoulder_mid = (ls + rs) / 2
    head_roll = line_angle(point(lm, L_EAR, w, h), point(lm, R_EAR, w, h)) if len(ears) == 2 else None
    head_pitch = float((point(lm, NOSE, w, h)[1] - ear_mid[1]) / width_px) if visibility(lm, NOSE) >= min_vis else None
    return Metrics(
        head_pitch=head_pitch,
        neck_ratio=float((shoulder_mid[1] - ear_mid[1]) / width_px),
        shoulder_width=width_px / w,
        shoulder_tilt=line_angle(ls, rs),
        head_roll=head_roll,
        ear_y=float(ear_mid[1] / h),
        shoulder_y=float(shoulder_mid[1] / h),
        mid_x=float(shoulder_mid[0] / w),
    )


class MetricSmoother:
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.state: Optional[Metrics] = None

    def update(self, m: Optional[Metrics]) -> Optional[Metrics]:
        if m is None:
            self.state = None
            return None
        if self.state is None:
            self.state = Metrics(**vars(m))
            return self.state
        for f in fields(Metrics):
            new = getattr(m, f.name)
            old = getattr(self.state, f.name)
            if new is None:
                value = None
            elif old is None:
                value = new
            else:
                value = old + self.alpha * (new - old)
            setattr(self.state, f.name, value)
        return self.state


def median_metrics(samples: list[Metrics]) -> dict:
    baseline = {}
    for f in fields(Metrics):
        values = [getattr(s, f.name) for s in samples if getattr(s, f.name) is not None]
        if values:
            baseline[f.name] = float(np.median(values))
    return baseline


@dataclass
class MetricRow:
    label: str
    value: str
    level: int


@dataclass
class Assessment:
    level: int
    reason: str
    rows: list[MetricRow]
    issue: Optional[str] = None
    sub_tip: str = ""


ISSUE_NAMES = {
    "neck": "Head forward / down",
    "lean": "Leaning in",
    "shoulders": "Uneven shoulders",
    "head_tilt": "Head tilted",
    "forward_head": "Head forward",
    "phone": "Looking down at phone",
}
ISSUE_SUB_TIPS = {
    "neck": "Ears over shoulders, then hold for 3 s.",
    "lean": "Slide back until your back meets the chair.",
    "shoulders": "Drop both shoulders and let them relax.",
    "head_tilt": "Look straight ahead at the screen.",
    "forward_head": "Ears over shoulders, then hold for 3 s.",
    "phone": "Hold it up, or put it down for a minute.",
}


def side_word(delta: float) -> str:
    return "left" if delta > 0 else "right"


def grade(value: float, warn: float, bad: float) -> int:
    if value >= bad:
        return BAD
    if value >= warn:
        return WARN
    return GOOD


def assess(m: Metrics, baseline: Optional[dict], p: dict, view: str, sticky: Optional[str] = None) -> Assessment:
    def rate(value: float, warn: float, bad: float, issue: str) -> int:
        k = RELEASE if issue == sticky else 1.0
        return grade(value, warn * k, bad * k)

    checks: list[tuple[str, str, str, int, str]] = []
    base = baseline or {}
    if view == "side":
        delta = m.side_angle - base.get("side_angle", p["side_angle_default"])
        checks.append(("Chin back - ears over shoulders", "Head fwd", f"{delta:+.0f}{DEG}", rate(delta, p["side_angle_warn"], p["side_angle_bad"], "forward_head"), "forward_head"))
    else:
        if base.get("head_pitch") is not None and m.head_pitch is not None:
            down = m.head_pitch - base["head_pitch"]
            checks.append(("Lift your phone to eye level", "Looking down", f"{down * 100:+.0f}", rate(down, p["look_down_warn"], p["look_down_bad"], "phone"), "phone"))
        if base.get("neck_ratio") and m.neck_ratio is not None:
            drop = 1 - m.neck_ratio / base["neck_ratio"]
            checks.append(("Chin back, lift your head", "Neck", f"{-drop * 100:+.0f}%", rate(drop, p["neck_drop_warn"], p["neck_drop_bad"], "neck"), "neck"))
        if base.get("shoulder_width") and m.shoulder_width is not None:
            lean = m.shoulder_width / base["shoulder_width"] - 1
            checks.append(("Sit back - too close to screen", "Lean-in", f"{lean * 100:+.0f}%", rate(lean, p["lean_in_warn"], p["lean_in_bad"], "lean"), "lean"))
        if m.shoulder_tilt is not None:
            delta = m.shoulder_tilt - base.get("shoulder_tilt", 0.0)
            tip = f"Level shoulders - {side_word(delta)} is low"
            checks.append((tip, "Shoulders", f"{abs(delta):.0f}{DEG}", rate(abs(delta), p["shoulder_tilt_warn"], p["shoulder_tilt_bad"], "shoulders"), "shoulders"))
        if m.head_roll is not None:
            delta = m.head_roll - base.get("head_roll", 0.0)
            tip = f"Straighten head - tilting {side_word(delta)}"
            checks.append((tip, "Head tilt", f"{abs(delta):.0f}{DEG}", rate(abs(delta), p["head_roll_warn"], p["head_roll_bad"], "head_tilt"), "head_tilt"))

    rows = [MetricRow(label, value, level) for _, label, value, level, _ in checks]
    worst = max(checks, key=lambda c: c[3], default=None)
    if worst is None or worst[3] == GOOD:
        return Assessment(GOOD, "Nice and upright", rows)
    return Assessment(worst[3], worst[0], rows, issue=worst[4], sub_tip=ISSUE_SUB_TIPS[worst[4]])


class StillWatch:
    def __init__(self, away_s: float):
        self.away_s = away_s
        self.anchor: Optional[tuple] = None
        self.since: Optional[float] = None
        self.seen = 0.0

    def update(self, m, now: float) -> None:
        if m is None or m.ear_y is None or m.shoulder_y is None or m.mid_x is None:
            return
        point = (m.mid_x, m.ear_y, m.shoulder_y)
        away = now - self.seen > self.away_s
        self.seen = now
        if away or self.anchor is None or max(abs(a - b) for a, b in zip(point, self.anchor)) > STILL_MOVE:
            self.anchor, self.since = point, now

    def due(self, now: float, limit_s: float) -> bool:
        if limit_s <= 0 or self.since is None or now - self.seen > self.away_s or now - self.since < limit_s:
            return False
        self.since = now
        return True


class StatusFilter:
    def __init__(self, hold_s: float):
        self.hold_s = hold_s
        self.level: Optional[int] = None
        self._candidate: Optional[int] = None
        self._since = 0.0

    def update(self, raw: Optional[int], now: float) -> Optional[int]:
        if raw == self.level:
            self._candidate = None
            return self.level
        if raw is None or (self.level is None and raw == GOOD):
            self.level = raw
            self._candidate = None
            return self.level
        start = GOOD if self.level is None else self.level
        if raw != self._candidate:
            self._candidate = raw
            self._since = now
        elif now - self._since >= (self.hold_s if raw > start else min(0.4, self.hold_s)):
            self.level = raw
            self._candidate = None
        return self.level


class MoveDetector:
    SHIFT_X = 0.12
    SHIFT_Y = 0.12
    FARTHER = 0.75
    HOLD_S = 15.0
    STUCK_S = 180.0

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.moved = False
        self.shifted = False
        self._off_since: Optional[float] = None
        self._ok_since: Optional[float] = None
        self._bad_since: Optional[float] = None

    def off(self, m: Metrics, base: dict) -> bool:
        if base.get("mid_x") is not None and m.mid_x is not None and abs(m.mid_x - base["mid_x"]) > self.SHIFT_X:
            return True
        if base.get("shoulder_y") is not None and m.shoulder_y is not None and abs(m.shoulder_y - base["shoulder_y"]) > self.SHIFT_Y:
            return True
        if base.get("shoulder_width") and m.shoulder_width is not None and m.shoulder_width / base["shoulder_width"] < self.FARTHER:
            return True
        return False

    def update(self, m: Optional[Metrics], base: Optional[dict], level: Optional[int], now: float) -> bool:
        if m is None or not base:
            self._off_since = self._ok_since = None
            return self.moved
        if self.off(m, base):
            self._ok_since = None
            self._off_since = self._off_since or now
        else:
            self._off_since = None
            self._ok_since = self._ok_since or now
        if level in (WARN, BAD):
            self._bad_since = self._bad_since or now
        else:
            self._bad_since = None
        stuck = self._bad_since is not None and now - self._bad_since >= self.STUCK_S
        shifted = self._off_since is not None and now - self._off_since >= self.HOLD_S
        if shifted or stuck:
            self.moved = True
            self.shifted = self.shifted or shifted
        elif self.moved and self._ok_since is not None and now - self._ok_since >= 5.0 and (level == GOOD or self.shifted):
            self.moved = False
            self.shifted = False
        return self.moved
