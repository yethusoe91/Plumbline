from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from ..core import STATE_PATH


LOST_GRACE_S = 2.0

CALIB_MIN_SAMPLES = 8
CALIB_MAX_S = 10.0

PEEK_S = 8.0
INPUT_SLICE_MS = 15
CALM_FRAME_S = 0.18
LIVELY_AFTER_INPUT_S = 2.0

STATS_TTL_S = 2.0
GRABBER_JOIN_S = 1.5
CAMERA_PROBE_S = 60.0


class CommandInbox:
    def __init__(self, path: Path):
        self.path = path
        try:
            path.write_text("")
        except OSError:
            pass
        self.offset = 0

    def poll(self) -> list[dict]:
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size < self.offset:
            self.offset = 0
        if size == self.offset:
            return []
        with self.path.open("rb") as fh:
            fh.seek(self.offset)
            data = fh.read()
        end = data.rfind(b"\n") + 1
        if end == 0:
            return []
        self.offset += end
        commands = []
        for line in data[:end].splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict):
                commands.append(item)
        return commands


def write_state(state: dict) -> None:
    try:
        tmp = STATE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(STATE_PATH)
    except OSError:
        pass


SENSITIVITY = {"low": 1.4, "normal": 1.0, "high": 0.7}
SENSITIVITY_KEYS = (
    "neck_drop_warn", "neck_drop_bad", "lean_in_warn", "lean_in_bad",
    "shoulder_tilt_warn", "shoulder_tilt_bad", "head_roll_warn", "head_roll_bad",
    "look_down_warn", "look_down_bad",
    "side_angle_warn", "side_angle_bad",
)
STEPPERS = {
    "alerts.slouch_alert_s": (5, 60, 5, "{:.0f} s"),
    "alerts.repeat_s": (30, 600, 30, "{:.0f} s"),
    "alerts.break_after_min": (15, 120, 5, "{:.0f} min"),
    "alerts.eye_break_min": (0, 60, 5, "{:.0f} min"),
    "alerts.still_min": (0, 60, 5, "{:.0f} min"),
}


def next_morning(hour: int = 6) -> float:
    tomorrow = dt.date.today() + dt.timedelta(days=1)
    return dt.datetime.combine(tomorrow, dt.time(hour, 0)).timestamp()
