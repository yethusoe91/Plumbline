from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Optional

from .core import BAD, GOOD, LABEL, WARN
from .posture import ISSUE_NAMES


TICK_MIN = 5
RIBBON_MIN_TICKS = 24
BENT_ISSUES = ("neck", "phone", "forward_head")
FADE_DAYS = 3
FADE_PCT = 80.0
FADE_FACTOR = 2.0


PHONE_ALERT_FACTOR = 0.5


def slot_index(moment: dt.datetime) -> int:
    return moment.hour * 2 + moment.minute // 30


class History:
    FIELDS = ("good_s", "warn_s", "bad_s", "slouch_alerts", "breaks", "eye_breaks", "best_streak_s", "bent_s")
    LEVEL_KEYS = {GOOD: "good_s", WARN: "warn_s", BAD: "bad_s"}

    def __init__(self, path: Path):
        self.path = path
        self.days: dict[str, dict] = {}
        self.meta: dict = {}
        self._last_save = time.monotonic()
        if path.exists():
            try:
                self.days = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[history] could not read {path}: {exc}", file=sys.stderr)
        self.meta = self.days.pop("_meta", {})

    def today(self) -> dict:
        day = self.days.setdefault(dt.date.today().isoformat(), {})
        for key in self.FIELDS:
            day.setdefault(key, 0)
        for key in ("slots", "issues", "bad_hours", "ticks"):
            day.setdefault(key, {})
        return day

    def add_time(self, level: int, seconds: float, issue: Optional[str] = None) -> None:
        if seconds <= 0:
            return
        now = dt.datetime.now()
        day = self.today()
        day[self.LEVEL_KEYS[level]] += seconds
        slot = day["slots"].setdefault(str(slot_index(now)), [0.0, 0.0, 0.0])
        slot[level] += seconds
        tick = day["ticks"].setdefault(str((now.hour * 60 + now.minute) // TICK_MIN), [0.0, 0.0, 0.0])
        tick[level] += seconds
        if level in (WARN, BAD) and issue:
            day["issues"][issue] = day["issues"].get(issue, 0.0) + seconds
        if level in (WARN, BAD) and issue in BENT_ISSUES:
            day["bent_s"] += seconds
        if level == BAD:
            hour = str(now.hour)
            day["bad_hours"][hour] = day["bad_hours"].get(hour, 0.0) + seconds

    def bump(self, key: str) -> None:
        self.today()[key] += 1

    def record_max(self, key: str, value: float) -> None:
        day = self.today()
        day[key] = max(day[key], value)

    @staticmethod
    def good_percent(day: dict) -> Optional[float]:
        total = day.get("good_s", 0) + day.get("warn_s", 0) + day.get("bad_s", 0)
        return None if total < 60 else 100.0 * day.get("good_s", 0) / total

    def day_record(self, day: dt.date) -> dict:
        return self.days.get(day.isoformat(), {})

    def last_days(self, n: int) -> list[tuple[dt.date, Optional[float]]]:
        today = dt.date.today()
        out = []
        for offset in range(n - 1, -1, -1):
            day = today - dt.timedelta(days=offset)
            out.append((day, self.good_percent(self.day_record(day))))
        return out

    def today_ticks(self) -> list[tuple[float, float, float]]:
        day = self.day_record(dt.date.today())
        ticks, slots = day.get("ticks", {}), day.get("slots", {})
        per_slot = 30 // TICK_MIN
        out = []
        for i in range(24 * 60 // TICK_MIN):
            if str(i) in ticks:
                out.append(tuple(float(v) for v in ticks[str(i)]))
                continue
            slot = str(i // per_slot)
            filled = any(str(j) in ticks for j in range(i // per_slot * per_slot, (i // per_slot + 1) * per_slot))
            if slot in slots and not filled:
                out.append(tuple(float(v) / per_slot for v in slots[slot]))
            else:
                out.append((0.0, 0.0, 0.0))
        return out

    def doing_well(self, days: int = FADE_DAYS) -> bool:
        past = self.last_days(days + 1)[:-1]
        return all(pct is not None and pct >= FADE_PCT for _, pct in past)

    def top_issue(self, days: int = 1) -> Optional[tuple[str, Optional[int]]]:
        issues: dict[str, float] = {}
        hours: dict[str, float] = {}
        for back in range(days):
            record = self.day_record(dt.date.today() - dt.timedelta(days=back))
            for key, value in record.get("issues", {}).items():
                issues[key] = issues.get(key, 0.0) + value
            for key, value in record.get("bad_hours", {}).items():
                hours[key] = hours.get(key, 0.0) + value
        if not issues or max(issues.values()) < 30:
            return None
        top = max(issues, key=issues.get)
        hour = int(max(hours, key=hours.get)) if hours else None
        return top, hour

    def week_summary(self) -> Optional[str]:
        days = [(d, p) for d, p in self.last_days(7) if p is not None]
        if not days:
            return None
        average = sum(p for _, p in days) / len(days)
        best_day, best_pct = max(days, key=lambda item: item[1])
        breaks = sum(int(self.day_record(dt.date.today() - dt.timedelta(days=b)).get("breaks", 0)) for b in range(7))
        lines = [
            f"Good posture: {average:.0f}% on average",
            f"Best day: {best_day.strftime('%A')}, {best_pct:.0f}%",
            f"Breaks: {breaks}",
        ]
        issue = self.top_issue(7)
        if issue:
            lines.append(f"Most common issue: {ISSUE_NAMES[issue[0]].lower()}")
        return "\n".join(lines)

    def save(self, force: bool = False) -> None:
        if not force and time.monotonic() - self._last_save < 60:
            return
        self._last_save = time.monotonic()
        try:
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({**self.days, "_meta": self.meta}, indent=1, sort_keys=True))
            tmp.replace(self.path)
        except OSError as exc:
            print(f"[history] save failed: {exc}", file=sys.stderr)


class Session:
    def __init__(self, alerts: dict, history: History):
        self.cfg = alerts
        self.history = history
        self.fade = 1.0
        self.reset(time.monotonic())

    def reset(self, now: float) -> None:
        self._last_update: Optional[float] = None
        self.sit_start: Optional[float] = None
        self.last_seen: Optional[float] = None
        self.slouch_start: Optional[float] = None
        self._last_bad: Optional[float] = None
        self.bad_issue: Optional[str] = None
        self._last_slouch_alert: Optional[float] = None
        self._last_break_alert: Optional[float] = None
        self.streak_start: Optional[float] = None
        self._last_good: Optional[float] = None
        self.eye_present_s = 0.0

    def end_sitting(self) -> None:
        if self.sit_start is not None and self._last_update is not None and self._last_update - self.sit_start >= 60:
            self.history.bump("breaks")
        self.sit_start = None
        self._last_break_alert = None
        self.slouch_start = None
        self.streak_start = None
        self.eye_present_s = 0.0

    def skip(self, gap_s: float, now: float) -> None:
        if gap_s >= self.cfg["away_reset_s"]:
            self.end_sitting()
        self.slouch_start = None
        self.streak_start = None
        self._last_update = None
        self.last_seen = now

    def update(self, now: float, level: Optional[int], issue: Optional[str] = None, present: Optional[bool] = None) -> None:
        dt_s = 0.0 if self._last_update is None else min(now - self._last_update, 1.0)
        self._last_update = now
        grace = self.cfg["slouch_grace_s"]
        if self.slouch_start is not None and level != BAD and now - self._last_bad > grace:
            self.slouch_start = None
            self._last_slouch_alert = None
        if self.streak_start is not None and (level is None or (level != GOOD and now - self._last_good > grace)):
            self.streak_start = None
        if level is None:
            if present:
                if self.sit_start is None:
                    self.sit_start = now
                self.last_seen = now
                self.eye_present_s += dt_s
                return
            if self.last_seen is not None and now - self.last_seen > self.cfg["away_reset_s"] and self.sit_start is not None:
                self.end_sitting()
            return
        self.history.add_time(level, dt_s, issue)
        self.eye_present_s += dt_s
        if self.sit_start is None:
            self.sit_start = now
        self.last_seen = now
        if level == GOOD:
            self._last_good = now
            if self.streak_start is None:
                self.streak_start = now
            self.history.record_max("best_streak_s", now - self.streak_start)
        if level == BAD:
            self._last_bad = now
            self.bad_issue = issue
            if self.slouch_start is None:
                self.slouch_start = now

    def streak_seconds(self, now: float) -> float:
        return 0.0 if self.streak_start is None else now - self.streak_start

    def slouch_seconds(self, now: float) -> float:
        return 0.0 if self.slouch_start is None else now - self.slouch_start

    def sitting_seconds(self, now: float) -> float:
        return 0.0 if self.sit_start is None else now - self.sit_start

    def alert_after(self) -> float:
        base = float(self.cfg["slouch_alert_s"]) * self.fade
        return base * PHONE_ALERT_FACTOR if self.bad_issue == "phone" else base

    def slouch_alerting(self, now: float) -> bool:
        return self.slouch_start is not None and self.slouch_seconds(now) >= self.alert_after()

    def break_due(self, now: float) -> bool:
        return self.sitting_seconds(now) >= self.cfg["break_after_min"] * 60

    def repeat_s(self) -> float:
        return float(self.cfg["repeat_s"]) * self.fade

    def next_slouch_chime(self, now: float) -> Optional[float]:
        if self._last_slouch_alert is None:
            return None
        return max(0.0, self.repeat_s() - (now - self._last_slouch_alert))

    def take_slouch_alert(self, now: float) -> bool:
        if not self.slouch_alerting(now) or self._last_bad is None or now - self._last_bad > 0.3:
            return False
        if self._last_slouch_alert is None or now - self._last_slouch_alert >= self.repeat_s():
            self._last_slouch_alert = now
            return True
        return False

    def take_break_alert(self, now: float) -> bool:
        if not self.break_due(now):
            return False
        if self._last_break_alert is None or now - self._last_break_alert >= self.cfg["break_repeat_min"] * 60:
            self._last_break_alert = now
            return True
        return False


class MetricsLog:
    FIELDS = ("neck_ratio", "head_pitch", "shoulder_tilt", "head_roll", "shoulder_width", "shoulder_y", "ear_y", "mid_x")

    def __init__(self, path: Optional[Path]):
        self.fh = None
        self.last = 0.0
        if path is None:
            return
        new = not path.exists()
        self.fh = path.open("a", buffering=1)
        if new:
            self.fh.write("time,level,issue,unsure,framing," + ",".join(self.FIELDS) + "\n")

    def write(self, now: float, level: Optional[int], issue: Optional[str], unsure: bool, framing: Optional[str], metrics) -> None:
        if self.fh is None or now - self.last < 1.0:
            return
        self.last = now
        values = ["" if metrics is None or getattr(metrics, f) is None else f"{getattr(metrics, f):.4f}" for f in self.FIELDS]
        label = "" if level is None else LABEL[level].lower()
        self.fh.write(f"{time.strftime('%H:%M:%S')},{label},{issue or ''},{int(unsure)},{framing or ''}," + ",".join(values) + "\n")

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
