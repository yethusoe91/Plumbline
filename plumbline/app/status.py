from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
import time
from typing import Optional

from ..alerts import SOUND_STYLES
from ..core import APP_NAME, BAD, DATA, FROZEN, GOOD, ROOT, SYSTEM, WARN
from ..history import History
from ..hud import HudState
from ..icons import make_menubar_icons
from ..system import APP_BUNDLE, login_enabled, set_login
from .common import STATS_TTL_S, next_morning, write_state


class StatusMixin:
    def start_menubar(self) -> None:
        if SYSTEM != "Darwin":
            return
        import importlib.util

        if importlib.util.find_spec("rumps") is None:
            return
        try:
            make_menubar_icons()
            entry = ["--menubar"] if FROZEN else [str(ROOT / "menubar.py")]
            self.menubar = subprocess.Popen([sys.executable, *entry, "--parent", str(os.getpid()), "--data", str(DATA)])
        except OSError as exc:
            print(f"[menubar] failed to start: {exc}", file=sys.stderr)
            self.menubar = None

    def menubar_alive(self) -> bool:
        return self.menubar is not None and self.menubar.poll() is None

    def watch_menubar(self, now: float) -> None:
        if self.menubar is None or now - self._last_menubar_check < 10:
            return
        self._last_menubar_check = now
        if not self.menubar_alive() and self._menubar_restarts < 3:
            self._menubar_restarts += 1
            self.start_menubar()

    def send_weekly(self, force: bool = False) -> None:
        text = self.history.week_summary()
        if text:
            self.alerter.notify(f"{APP_NAME} weekly summary", text.replace("\n", " · "))
        elif force:
            self.alerter.notify(APP_NAME, "Not enough posture data yet for a weekly summary.")
        self.history.meta["weekly_sent"] = dt.date.today().isoformat()
        self.history.save(force=True)

    def check_weekly(self, now: float) -> None:
        if now - self._last_weekly_check < 60:
            return
        self._last_weekly_check = now
        alerts = self.config["alerts"]
        if not alerts["weekly_summary"]:
            return
        today = dt.datetime.now()
        if today.weekday() != int(alerts["weekly_day"]) or today.hour < int(alerts["weekly_hour"]):
            return
        if self.history.meta.get("weekly_sent") == today.date().isoformat():
            return
        self.send_weekly()

    def handle_command(self, cmd: dict) -> None:
        name = cmd.get("cmd")
        cam = self.config["camera"]
        if name == "quit":
            self.quit_requested = True
        elif name == "calibrate":
            self.window_visible = True
            self.start_calibration()
        elif name == "history":
            self.window_visible = True
            self.toggle_tab("history")
        elif name == "open_tab" and cmd.get("tab") in ("dashboard", "history", "settings", "info"):
            self.window_visible = True
            self.tab = cmd["tab"]
        elif name == "how_to_sit":
            self.window_visible = True
            self.tab = "dashboard"
            self.demo_until = time.monotonic() + 20
        elif name == "toggle_window":
            self.window_visible = not self.window_visible
        elif name == "pause":
            if cmd.get("until") == "tomorrow":
                self.pause("timed", next_morning())
            else:
                minutes = float(cmd.get("minutes", 30))
                self.pause("timed", time.time() + max(1.0, minutes) * 60)
        elif name == "resume":
            self.resume()
        elif name == "mute":
            self.toggle_mute()
        elif name == "gopro":
            self.toggle_gopro()
        elif name == "camera":
            try:
                index = int(cmd.get("index"))
            except (TypeError, ValueError):
                return
            cam["index"], cam["auto_select"] = index, False
            self.persist()
            self.switch_requested = True
        elif name == "camera_auto":
            cam["auto_select"] = True
            self.persist()
            self.switch_requested = True
        elif name == "login":
            set_login(not login_enabled())
        elif name == "settings":
            self.window_visible = True
            self.tab = "settings"
        elif name == "weekly":
            self.send_weekly(force=True)

    def recalibrate_hint(self) -> Optional[str]:
        if self.calib_until is not None or self.baseline is None:
            return None
        if self.camera_changed():
            return "New camera. Recalibrate?"
        if self.mover.moved:
            return "Looks like you moved. Recalibrate?"
        return None

    def status_key(self, camera_ok: bool) -> str:
        if self.paused:
            return "paused"
        if self.grabber is None and self.camera_index is None:
            return "waiting"
        if not camera_ok:
            return "nocam"
        if self.calib_until is not None:
            return "calibrating"
        if self.unreliable():
            return "recalibrate"
        return {GOOD: "good", WARN: "check", BAD: "slouch"}.get(self.level, "noperson")

    def publish_state(self, now: float, camera_ok: bool, force: bool = False) -> None:
        if not force and now - self._last_state < 1.0:
            return
        self._last_state = now
        status = self.status_key(camera_ok)
        labels = {
            "paused": "Paused",
            "waiting": "Waiting for GoPro",
            "nocam": "Camera reconnecting",
            "calibrating": "Calibrating",
            "recalibrate": "Recalibrate",
            "noperson": "No person",
            "good": "Good",
            "check": "Check",
            "slouch": "Slouch",
        }
        tip = self.current_tip() if status in ("good", "check", "slouch") else ""
        if status == "recalibrate":
            tip = self.recalibrate_hint() or ""
        if status == "noperson" and self.framing == "shoulders":
            labels["noperson"], tip = "Can't see you", "Shoulders out of view. Sit back or tilt the screen down."
        if status == "noperson" and self.framing == "turned":
            labels["noperson"], tip = "Turned away", "Face the screen to be checked."
        if status == "nocam" and self.alerter.calls.mic_in_use():
            labels["nocam"], tip = "On a call", "Camera busy. Continues after the call."
        if status in ("good", "check", "slouch") and self.baseline is None:
            tip = "Not calibrated - choose Calibrate now"
        cam = self.config["camera"]
        write_state({
            "ts": time.time(),
            "pid": os.getpid(),
            "status": status,
            "label": labels[status],
            "tip": tip,
            "today_pct": History.good_percent(self.history.today()),
            "streak_s": self.session.streak_seconds(now),
            "sit_s": self.session.sitting_seconds(now),
            "break_s": self.config["alerts"]["break_after_min"] * 60,
            "slouch_s": self.session.slouch_seconds(now),
            "slouch_alert_s": self.session.alert_after(),
            "muted": self.alerter.muted,
            "silence": self.alerter.silence_reason(),
            "gopro_screen": self.gopro.enabled,
            "auto_camera": bool(cam["auto_select"]),
            "camera_index": self.camera_index,
            "cameras": {str(i): n for i, n in self.cameras.items()},
            "paused": self.paused,
            "pause_until": self.pause_until,
            "window_visible": self.window_visible,
            "moved": self.recalibrate_hint() is not None,
            "login": login_enabled(),
            "login_available": APP_BUNDLE.exists(),
            "settings": True,
            "week_summary": self.history.week_summary(),
            "show_pct": bool(self.config["menubar"]["show_pct"]),
        })

    def current_tip(self) -> str:
        shown = self.shown_reason.get(self.level)
        return shown.reason if shown is not None else self.assessment.reason

    def history_stats(self, now: float) -> dict:
        day = dt.date.today()
        if self._stats is None or now - self._stats[0] > STATS_TTL_S or self._stats[2] != day or self._stats[3] is not self.history.today():
            self._stats = (now, {
                "week": self.history.last_days(7),
                "top_issue": self.history.top_issue(1),
                "ticks": self.history.today_ticks(),
            }, day, self.history.today())
        return self._stats[1]

    def build_hud_state(self, now: float, camera_ok: bool) -> HudState:
        alerts = self.config["alerts"]
        today = self.history.today()
        yesterday = self.history.day_record(dt.date.today() - dt.timedelta(days=1))
        silence = self.alerter.silence_reason()
        baseline = self.baseline or {}
        unsure = self.unreliable()
        return HudState(
            unsure=unsure,
            level=None if unsure else self.level,
            checks=[] if unsure or self.level is None or self.baseline is None else list(self.assessment.rows),
            tip=self.current_tip(),
            sub_tip=self.shown_reason.get(self.level, self.assessment).sub_tip,
            issue=self.shown_reason.get(self.level, self.assessment).issue,
            slouch_s=self.session.slouch_seconds(now),
            slouch_alerting=self.session.slouch_alerting(now),
            streak_s=self.session.streak_seconds(now),
            today_pct=History.good_percent(today),
            yesterday_pct=History.good_percent(yesterday),
            today=today,
            **self.history_stats(now),
            sit_s=self.session.sitting_seconds(now),
            break_s=alerts["break_after_min"] * 60,
            sound_note=silence or "Sound on",
            sound_on=silence is None,
            front_screen=self.gopro.enabled,
            calibrated=self.baseline is not None,
            calibrating_left=None if self.calib_until is None else max(0.0, self.calib_started + float(self.config["calibration"]["seconds"]) - now),
            toast=self.toast,
            camera_name=self.cameras.get(self.camera_index, f"Camera {self.camera_index}") if self.camera_index is not None else "Camera",
            camera_ok=camera_ok,
            paused=self.paused,
            pause_until=self.pause_until,
            eye_left=None if self.eye_until is None else max(0.0, self.eye_until - now),
            eye_total=float(alerts["eye_break_s"]),
            tab=self.tab,
            show_help=self.show_help,
            baseline_ear_y=baseline.get("ear_y"),
            chime_next_s=self.session.next_slouch_chime(now),
            pulse=bool(alerts["border_pulse"]),
            away_reset_s=float(alerts["away_reset_s"]),
            settings_rows=self.settings_rows() if self.tab == "settings" else [],
            demo=self.demo_until is not None and now < self.demo_until,
            eye_next_s=max(0.0, float(alerts["eye_break_min"]) * 60 - self.session.eye_present_s) if float(alerts["eye_break_min"]) > 0 else None,
            sound_name=SOUND_STYLES[self.alerter.style][0],
            moved=self.recalibrate_hint() is not None,
            moved_text=self.recalibrate_hint() or "",
            camera_menu=self.camera_menu_rows() if self.camera_menu_open else [],
            camera_choices=self.camera_choices(),
            framing=self.framing if self.level is None else None,
            edge=self.edge,
            framing_s=now - self.framing_since if self.framing_since is not None and self.level is None else 0.0,
            camera_view=self.config["display"].get("camera_view", "figure"),
            peek=now < self.peek_until,
            ghost=baseline or None,
            calibrated_at=baseline.get("calibrated_at"),
            on_call=not camera_ok and self.alerter.calls.mic_in_use(),
        )
