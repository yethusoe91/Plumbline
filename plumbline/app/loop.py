from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..alerts import Alerter
from ..camera import FrameGrabber
from ..config import save_config
from ..core import APP_NAME, BAD, COMMAND_PATH, GOOD, HISTORY_PATH, STATE_PATH, WARN
from ..gopro import GoProScreen
from ..history import FADE_FACTOR, History, MetricsLog, Session
from ..hud import Hud
from ..pose import PoseDetector
from ..posture import (
    Assessment,
    MetricSmoother,
    Metrics,
    MoveDetector,
    StatusFilter,
    StillWatch,
    assess,
    calibration_problem,
    compute_metrics,
    framing_problem,
    implausible,
    median_metrics,
    near_edge,
    turned_away,
)
from ..system import Display, ScreenLockProbe
from .cameras import CameraMixin
from .common import CALIB_MAX_S, CALIB_MIN_SAMPLES, CommandInbox, LOST_GRACE_S
from .settings import SettingsMixin
from .status import StatusMixin
from .window import WindowMixin


class App(StatusMixin, CameraMixin, SettingsMixin, WindowMixin):
    def __init__(self, config: dict, config_path: Path, max_scan: int, metrics_log: Optional[Path] = None):
        self.config = config
        self.config_path = config_path
        self.max_scan = max_scan
        cam, disp, proc = config["camera"], config["display"], config["processing"]
        self.view = config["posture"]["view"]
        self.min_vis = proc["min_visibility"]
        self.pose = PoseDetector(proc["model"], proc["inference_width"])
        self.smoother = MetricSmoother(proc["smoothing"])
        self.status = StatusFilter(config["posture"]["status_hold_s"])
        self._fade_checked = -1e9
        self._stats: Optional[tuple] = None
        self._stopped_grabber: Optional[FrameGrabber] = None
        self.still = StillWatch(float(config["alerts"]["away_reset_s"]))
        self.history = History(HISTORY_PATH)
        self.session = Session(config["alerts"], self.history)
        self.alerter = Alerter(config["alerts"])
        self.hud = Hud(disp["width"], disp["height"], cam["mirror"], disp["video_fit"])
        self.lock_probe = ScreenLockProbe()
        self.gopro = GoProScreen(config["gopro_screen"])
        self.inbox = CommandInbox(COMMAND_PATH)
        self.tab = "dashboard"
        self.demo_until: Optional[float] = None
        self.mover = MoveDetector()
        self.camera_menu_open = False
        self.framing: Optional[str] = None
        self.edge = False
        self.framing_since: Optional[float] = None
        self.last_metrics_at = 0.0
        self.peek_until = 0.0
        self.metrics_log = MetricsLog(metrics_log)
        self.menubar: Optional[subprocess.Popen] = None
        self._menubar_restarts = 0
        self._last_menubar_check = 0.0
        self.fullscreen = bool(disp["fullscreen"])
        self.mini_display: Optional[Display] = None
        self.grabber: Optional[FrameGrabber] = None
        self.camera_index: Optional[int] = None
        self.cameras: dict[int, str] = {}
        self.calib_until: Optional[float] = None
        self.calib_started = 0.0
        self.calib_samples: list[Metrics] = []
        self.toast: Optional[str] = None
        self.toast_until = 0.0
        self.fps = 0.0
        self.paused: Optional[str] = None
        self.pause_until: Optional[float] = None
        self._pause_wall = 0.0
        self.show_help = False
        self.eye_until: Optional[float] = None
        self._streak_milestone = 0.0
        self.window_visible = True
        self.window_open = False
        self.quit_requested = False
        self.switch_requested = False
        self._probe: Optional[threading.Thread] = None
        self._probe_result: Optional[tuple[float, dict[int, str], dict[int, str]]] = None
        self._last_probe = 0.0
        self._better_asked: Optional[float] = None
        self._gone_asked: Optional[float] = None
        self.camera_uid: Optional[str] = None
        self._last_state = 0.0
        self._last_weekly_check = 0.0
        self.assessment = Assessment(GOOD, "", [])
        self.level: Optional[int] = None
        self._styled = False
        self._nswindow = None
        self.render_scale = 1
        self._last_scale_check = 0.0
        self._shown_canvas: Optional[np.ndarray] = None
        self._shown_at = 0.0
        self._input_at = 0.0
        self.clicks: list[str] = []
        self.shown_reason: dict = {}

    @property
    def baseline(self) -> Optional[dict]:
        return self.config["calibration"]["baselines"].get(self.view)

    def show_toast(self, text: str, seconds: float = 2.5) -> None:
        self.toast = text
        self.toast_until = time.monotonic() + seconds

    def persist(self) -> None:
        try:
            save_config(self.config_path, self.config)
        except OSError as exc:
            print(f"[config] save failed: {exc}", file=sys.stderr)

    def start_calibration(self) -> None:
        if self.paused or self.grabber is None:
            return
        self.calib_samples = []
        self.calib_started = time.monotonic()
        self.calib_until = self.calib_started + float(self.config["calibration"]["seconds"])

    def finish_calibration(self) -> None:
        if len(self.calib_samples) < CALIB_MIN_SAMPLES and time.monotonic() - self.calib_started < CALIB_MAX_S:
            self.calib_until = time.monotonic() + 0.5
            return
        self.calib_until = None
        required = ("side_angle",) if self.view == "side" else ("neck_ratio", "shoulder_width", "shoulder_tilt")
        baseline = median_metrics(self.calib_samples)
        if len(self.calib_samples) < CALIB_MIN_SAMPLES or any(k not in baseline for k in required):
            self.show_toast("Calibration failed - stay in view", 3.5)
            return
        problem = calibration_problem(self.calib_samples, baseline, self.view)
        if problem:
            self.show_toast(problem, 6.0)
            return
        baseline["calibrated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        baseline["camera"] = self.current_camera_name()
        self.config["calibration"]["baselines"][self.view] = baseline
        self.persist()
        self.smoother.state = None
        self.alerter.chime("break")
        self.mover.reset()
        self.show_toast("Calibrated - baseline saved", 3.0)

    def pause(self, reason: str, until: Optional[float] = None) -> None:
        if self.paused and not (reason == "timed" and self.paused != "locked"):
            return
        was_paused = bool(self.paused)
        self.paused = reason
        self.pause_until = until
        if not was_paused:
            self._pause_wall = time.time()
        self.release_camera()
        self.calib_until = None
        self.eye_until = None
        self.smoother.state = None
        self.status.update(None, time.monotonic())
        self.history.save(force=True)

    def resume(self) -> None:
        if not self.paused:
            return
        self.paused = None
        self.pause_until = None
        self.session.skip(time.time() - self._pause_wall, time.monotonic())
        if self.camera_index is not None:
            self.open_camera(self.camera_index)

    def toggle_pause(self) -> None:
        if self.paused:
            self.resume()
            self.show_toast("Resumed")
        else:
            self.pause("manual")

    def toggle_mute(self) -> None:
        muted = self.alerter.toggle_mute()
        self.persist()
        self.show_toast("Chimes muted" if muted else "Chimes on")

    def unreliable(self) -> bool:
        if self.calib_until is not None or self.baseline is None:
            return False
        return self.camera_changed() or self.mover.shifted

    def run_alerts(self, now: float, reason: str) -> None:
        alerts = self.config["alerts"]
        if now - self._fade_checked > 60:
            self._fade_checked = now
            self.session.fade = FADE_FACTOR if alerts.get("fade", True) and self.history.doing_well() else 1.0
        if self.session.take_slouch_alert(now):
            self.history.bump("slouch_alerts")
            self.alerter.chime("slouch")
            if alerts["notify_on_slouch"]:
                self.alerter.notify(APP_NAME, f"Slouching: {reason}")
        if self.session.take_break_alert(now):
            self.alerter.chime("break")
            if alerts["notify_on_break"]:
                minutes = int(self.session.sitting_seconds(now) // 60)
                self.alerter.notify(APP_NAME, f"You've been sitting {minutes} min - stand up and move for 2 min")
        if not self.unreliable() and self.still.due(now, float(alerts.get("still_min", 0)) * 60):
            self.alerter.chime("break")
            self.show_toast(f"Still for {int(float(alerts['still_min']))} min - shift or roll your shoulders", 6.0)
        eye_min = float(alerts["eye_break_min"])
        if eye_min > 0 and self.eye_until is None and self.session.eye_present_s >= eye_min * 60:
            self.session.eye_present_s = 0.0
            self.eye_until = now + float(alerts["eye_break_s"])
            self.history.bump("eye_breaks")
            self.alerter.chime("eye")
        if self.eye_until is not None and now >= self.eye_until:
            self.eye_until = None
        streak = self.session.streak_seconds(now)
        step = float(alerts["streak_toast_min"]) * 60
        if step > 0:
            if streak < step:
                self._streak_milestone = step
            elif streak >= self._streak_milestone:
                self.show_toast(f"Great posture - {int(self._streak_milestone // 60)} min streak!", 4.0)
                self._streak_milestone += step

    def run(self, index: int) -> str:
        self.open_camera(index)
        alerts = self.config["alerts"]
        target_dt = 1.0 / max(1, int(self.config["processing"]["fps"]))
        last_fid = -1
        frame = None
        landmarks = None
        self.assessment = Assessment(GOOD, "", [])
        self.level = None
        fps_t, fps_n = time.monotonic(), 0
        last_frame_seen = time.monotonic()
        last_reopen = 0.0
        last_gone_check = 0.0
        last_lock_check = 0.0
        last_wall = time.time()
        result = "quit"
        while True:
            loop_start = time.monotonic()
            for cmd in self.inbox.poll():
                self.handle_command(cmd)
            if self.quit_requested:
                result = "quit"
                break
            if self.switch_requested:
                self.switch_requested = False
                result = "switch"
                break
            if self.window_visible and not self.window_open:
                self.setup_window()
            elif not self.window_visible and self.window_open:
                self.close_window()

            wall = time.time()
            if wall - last_wall > 30 and not self.paused:
                self.session.skip(wall - last_wall, loop_start)
            last_wall = wall
            if self.paused == "timed" and self.pause_until and wall >= self.pause_until:
                self.resume()
                self.show_toast("Pause over - welcome back")

            if alerts["auto_pause_on_lock"] and loop_start - last_lock_check > 2.0:
                last_lock_check = loop_start
                locked = self.lock_probe.locked()
                if locked and not self.paused:
                    self.pause("locked")
                elif not locked and self.paused == "locked":
                    self.resume()

            camera_ok = False
            if not self.paused and self.grabber is not None:
                fid, latest, frame_time = self.grabber.latest()
                camera_ok = latest is not None and loop_start - frame_time < 3.0
                if camera_ok:
                    self._gone_asked = None
                if camera_ok and fid != last_fid:
                    last_fid = fid
                    last_frame_seen = loop_start
                    frame = latest
                    detection = self.pose.detect(frame)
                    raw_metrics = None
                    landmarks = None
                    framing = None
                    if detection is not None:
                        landmarks, iw, ih = detection
                        framing = framing_problem(landmarks, self.view, self.min_vis)
                        raw_metrics = compute_metrics(landmarks, iw, ih, self.view, self.min_vis)
                        if self.calib_until is None and not self.unreliable() and implausible(raw_metrics, self.baseline):
                            raw_metrics, framing = None, "shoulders"
                        elif self.calib_until is None and not self.unreliable() and turned_away(raw_metrics, self.baseline):
                            raw_metrics, framing = None, "turned"
                    if raw_metrics is not None:
                        self.last_metrics_at = loop_start
                        self.framing = None
                        self.edge = near_edge(landmarks, self.view, self.edge)
                    elif loop_start - self.last_metrics_at >= LOST_GRACE_S:
                        self.framing = framing
                        self.edge = False
                    if self.framing != "shoulders":
                        self.framing_since = None
                    elif self.framing_since is None:
                        self.framing_since = loop_start
                    if self.calib_until is None:
                        self.still.update(raw_metrics, loop_start)
                    if self.calib_until is not None and raw_metrics is not None:
                        self.calib_samples.append(raw_metrics)
                    holding = raw_metrics is None and loop_start - self.last_metrics_at < LOST_GRACE_S
                    metrics = None if holding else self.smoother.update(raw_metrics)
                    if metrics is None and not holding:
                        self.level = self.status.update(None, loop_start)
                    elif metrics is not None:
                        held = self.shown_reason.get(self.level).issue if self.level in (WARN, BAD) and self.level in self.shown_reason else None
                        self.assessment = assess(metrics, self.baseline, self.config["posture"], self.view, held)
                        self.shown_reason[self.assessment.level] = self.assessment
                        self.level = self.status.update(self.assessment.level, loop_start)
                        if self.calib_until is None:
                            self.mover.update(metrics, self.baseline, self.level, loop_start)
                    shown = self.shown_reason.get(self.level, self.assessment)
                    self.metrics_log.write(loop_start, self.level, shown.issue if self.level in (WARN, BAD) else None, self.unreliable(), self.framing, raw_metrics)
                    fps_n += 1
            if self.paused or not camera_ok:
                self.framing, self.framing_since = None, None
            if self.paused:
                self.level, landmarks = None, None
                last_frame_seen = loop_start
            elif not camera_ok:
                self.level = self.status.update(None, loop_start)
                landmarks = None
                stalled = loop_start - last_frame_seen
                if stalled > 6.0 and loop_start - last_gone_check > 5.0:
                    gone = self.camera_gone(loop_start)
                    if gone is not None:
                        last_gone_check = loop_start
                    if gone:
                        result = "lost"
                        break
                if stalled > 8.0 and loop_start - last_reopen > 8.0 and self.camera_index is not None:
                    last_reopen = loop_start
                    self.open_camera(self.camera_index, wait=False)

            now = time.monotonic()
            if self.calib_until is not None and now >= self.calib_until:
                self.finish_calibration()
            if now - fps_t >= 1.0:
                self.fps = fps_n / (now - fps_t)
                fps_t, fps_n = now, 0

            if not self.paused:
                unsure = self.unreliable()
                shown_level = None if unsure else self.level
                issue = self.assessment.issue if shown_level in (WARN, BAD) else None
                self.session.update(now, shown_level, issue, present=self.level is not None)
                self.run_alerts(now, self.assessment.reason)
            self.gopro.set_wanted(not self.paused and not self.unreliable() and self.using_gopro() and self.front_screen_wanted(now, self.level), now)
            self.history.save()
            self.publish_state(now, camera_ok)
            self.check_weekly(now)
            self.watch_menubar(now)
            self.watch_for_better_camera(now)

            if self.toast and now > self.toast_until:
                self.toast = None
            budget = 0.5 if self.paused else target_dt
            if self.window_open:
                state = self.build_hud_state(now, camera_ok)
                self.present(self.hud.render(frame if camera_ok else None, landmarks, state, self.min_vis, now), now)
                if not self._styled:
                    self.style_window()
                elif now - self._last_scale_check > 2.0:
                    self._last_scale_check = now
                    self.match_screen_scale()
                quit_now, acted = self.wait_for_input(loop_start + budget)
                if quit_now:
                    result = "quit"
                    break
                if acted and self.window_open:
                    redraw = time.monotonic()
                    self._input_at = redraw
                    self.present(self.hud.render(frame if camera_ok else None, landmarks, self.build_hud_state(redraw, camera_ok), self.min_vis, redraw), redraw)
                    if not self.handle_key(cv2.waitKey(1)):
                        result = "quit"
                        break
                if self.window_closed():
                    self.window_open = False
                    if self.menubar_alive():
                        self.window_visible = False
                    else:
                        result = "quit"
                        break
            else:
                time.sleep(max(0.0, budget - (time.monotonic() - loop_start)))
        self.release_camera()
        self.history.save(force=True)
        self.close_window()
        self.camera_index = None
        return result

    def shutdown(self) -> None:
        self.metrics_log.close()
        self.gopro.close()
        self.release_camera()
        self.history.save(force=True)
        self.pose.close()
        self.close_window()
        if self.menubar_alive():
            self.menubar.terminate()
        STATE_PATH.unlink(missing_ok=True)
