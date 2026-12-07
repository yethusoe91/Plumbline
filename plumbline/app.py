from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .core import (
    APP_NAME,
    BAD,
    COMMAND_PATH,
    DATA,
    DEFAULT_CONFIG_PATH,
    FROZEN,
    GOOD,
    HISTORY_PATH,
    MENUBAR_ICONS,
    ROOT,
    STATE_PATH,
    SYSTEM,
    WARN,
    WINDOW,
)
from .config import DEFAULT_CONFIG, get_path, load_config, save_config, set_path
from .system import (
    APP_BUNDLE,
    Display,
    ScreenLockProbe,
    acquire_single_instance,
    find_mini_display,
    list_displays,
    login_enabled,
    quiet_opencv_logs,
    set_login,
)
from .gopro import GoProScreen
from .camera import (
    CAMERA_UIDS,
    CAPTURE_FPS,
    FrameGrabber,
    PREFERRED_CAMERA_WORDS,
    SKIP_CAMERA_WORDS,
    camera_label,
    camera_names,
    is_builtin_camera,
    probe_cameras,
    resolve_camera,
)
from .pose import PoseDetector
from .posture import (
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
from .history import FADE_FACTOR, History, MetricsLog, Session
from .alerts import Alerter, SOUND_STYLES, parse_clock
from .icons import make_menubar_icons
from .hud import Hud, HudState


CAMERA_HINT = (
    "Check: GoPro Webcam app shows the camera as connected; "
    + ("macOS camera permission is granted to your terminal app (System Settings > Privacy & Security > Camera)." if SYSTEM == "Darwin" else "no other app is using the camera.")
)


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


class App:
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

    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        self._input_at = time.monotonic()
        if event == cv2.EVENT_MOUSEMOVE:
            self.hud.hover = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            action = self.hud.button_at(x, y)
            if action:
                self.clicks.append(action)
            elif self.camera_menu_open:
                self.clicks.append("dismiss")

    def wait_for_input(self, deadline: float) -> tuple[bool, bool]:
        while True:
            left_ms = int((deadline - time.monotonic()) * 1000)
            key = cv2.waitKey(max(1, min(INPUT_SLICE_MS, left_ms)))
            if not self.handle_key(key):
                return True, False
            pressed = key not in (-1, 255)
            if self.clicks or pressed or left_ms <= INPUT_SLICE_MS:
                break
        acted = pressed or bool(self.clicks)
        while self.clicks:
            self.handle_click(self.clicks.pop(0))
        return False, acted

    def handle_click(self, action: str) -> None:
        was_open = self.camera_menu_open
        self.camera_menu_open = False
        if action == "camera_menu":
            self.camera_menu_open = not was_open and self.camera_choices() > 1
        elif action.startswith("camsel:"):
            self.apply_setting(f"camera:={action[7:]}")
        elif action == "calibrate":
            self.tab = "dashboard"
            self.start_calibration()
        elif action == "pause":
            self.toggle_pause()
        elif action == "history":
            self.toggle_tab("history")
        elif action == "mute":
            self.toggle_mute()
        elif action == "hide":
            self.hide_window()
        elif action == "quit":
            self.quit_requested = True
        elif action.startswith("tab:"):
            self.tab = action[4:]
        elif action.startswith("set:"):
            self.apply_setting(action[4:])

    def toggle_tab(self, tab: str) -> None:
        self.tab = "dashboard" if self.tab == tab else tab

    def settings_rows(self) -> list[dict]:
        cfg = self.config
        alerts, cam = cfg["alerts"], cfg["camera"]
        rows: list[dict] = [{"col": 0, "kind": "header", "label": "ALERTS"}]
        labels = {
            "alerts.slouch_alert_s": "Chime after slouching",
            "alerts.repeat_s": "Repeat the chime every",
            "alerts.break_after_min": "Stand-up reminder after",
            "alerts.eye_break_min": "Eye break every",
            "alerts.still_min": "Shift position after still",
        }
        for key, (_, _, _, fmt) in STEPPERS.items():
            value = float(get_path(cfg, key))
            shown = "Off" if key in ("alerts.eye_break_min", "alerts.still_min") and value == 0 else fmt.format(value)
            rows.append({"col": 0, "kind": "stepper", "label": labels[key], "value": shown, "action": f"set:{key}"})
        quiet = alerts["quiet_hours"]
        rows += [
            {"col": 0, "kind": "header", "label": "QUIET"},
            {"col": 0, "kind": "toggle", "label": "Sound", "value": not alerts["muted"], "action": "set:sound"},
            {"col": 0, "kind": "toggle", "label": "Mute during calls", "value": alerts["mute_during_calls"], "action": "set:alerts.mute_during_calls"},
            {"col": 0, "kind": "toggle", "label": "Quiet hours", "value": quiet["enabled"], "action": "set:alerts.quiet_hours.enabled"},
            {"col": 0, "kind": "stepper", "label": "Quiet from", "value": quiet["start"], "action": "set:quiet.start"},
            {"col": 0, "kind": "stepper", "label": "Quiet until", "value": quiet["end"], "action": "set:quiet.end"},
        ]
        level = cfg["posture"].get("sensitivity", "normal")
        camera_options = [("auto", "Auto", bool(cam["auto_select"]))]
        for index, name in sorted(self.cameras.items()):
            if any(w in name.lower() for w in SKIP_CAMERA_WORDS):
                continue
            camera_options.append((str(index), camera_label(name), not cam["auto_select"] and cam["index"] == index))
        rows += [
            {"col": 1, "kind": "header", "label": "POSTURE AND SOUND"},
            {"col": 1, "kind": "segment", "label": "Sensitivity", "action": "set:sensitivity",
             "options": [(k, k.capitalize(), k == level) for k in ("low", "normal", "high")]},
        ]
        if len(camera_options) > 2:
            rows.append({"col": 1, "kind": "segment", "label": "Camera", "action": "set:camera", "options": camera_options})
        rows += [
            {"col": 1, "kind": "segment", "label": "Camera tile", "action": "set:camera_view",
             "options": [(k, k.capitalize(), k == cfg["display"].get("camera_view", "figure")) for k in ("figure", "photo")]},
            {"col": 1, "kind": "segment", "label": "Alert sound", "action": "set:sound_style",
             "options": [(k, v[0], k == self.alerter.style) for k, v in SOUND_STYLES.items()]},
            {"col": 1, "kind": "toggle", "label": "Fewer chimes when doing well", "value": alerts.get("fade", True), "action": "set:alerts.fade"},
            {"col": 1, "kind": "header", "label": "GOPRO AND APP"},
            {"col": 1, "kind": "toggle", "label": "GoPro front-screen alerts" if self.using_gopro() else "GoPro screen (GoPro not in use)", "value": self.gopro.enabled, "action": "set:gopro"},
            {"col": 1, "kind": "toggle", "label": "Start at login", "value": login_enabled(), "action": "set:login"},
            {"col": 1, "kind": "toggle", "label": "Show % in menu bar", "value": cfg["menubar"]["show_pct"], "action": "set:menubar.show_pct"},
            {"col": 1, "kind": "toggle", "label": "Weekly summary", "value": alerts["weekly_summary"], "action": "set:alerts.weekly_summary"},
            {"col": 1, "kind": "action", "label": "Quit Plumbline", "action": "quit"},
        ]
        return rows

    def apply_setting(self, spec: str) -> None:
        cfg = self.config
        key, _, op = spec.rpartition(":") if spec.count(":") else (spec, "", "")
        if not key:
            key, op = spec, ""
        if key in STEPPERS and op in ("+", "-"):
            low, high, step, _ = STEPPERS[key]
            value = float(get_path(cfg, key)) + (step if op == "+" else -step)
            set_path(cfg, key, max(low, min(high, value)))
        elif key in ("quiet.start", "quiet.end") and op in ("+", "-"):
            quiet = cfg["alerts"]["quiet_hours"]
            field_name = key.split(".")[1]
            current = parse_clock(quiet[field_name]) or dt.time(0, 0)
            hour = (current.hour + (1 if op == "+" else -1)) % 24
            quiet[field_name] = f"{hour:02d}:00"
        elif key == "sound":
            self.alerter.toggle_mute()
        elif key == "gopro":
            self.gopro.toggle()
        elif key == "login":
            set_login(not login_enabled())
        elif key in ("alerts.mute_during_calls", "alerts.quiet_hours.enabled", "menubar.show_pct", "alerts.weekly_summary", "alerts.fade"):
            set_path(cfg, key, not get_path(cfg, key))
        elif key == "sound_style" and op.startswith("=") and op[1:] in SOUND_STYLES:
            cfg["alerts"]["sound"] = op[1:]
            self.alerter.chime("slouch", force=True)
        elif key == "camera_view" and op[1:] in ("figure", "photo"):
            cfg["display"]["camera_view"] = op[1:]
            self.peek_until = 0.0
        elif key == "sensitivity" and op.startswith("=") and op[1:] in SENSITIVITY:
            factor = SENSITIVITY[op[1:]]
            cfg["posture"]["sensitivity"] = op[1:]
            for name in SENSITIVITY_KEYS:
                cfg["posture"][name] = DEFAULT_CONFIG["posture"][name] * factor
        elif key == "camera" and op.startswith("="):
            cam = cfg["camera"]
            before = (cam["auto_select"], cam["index"])
            if op[1:] == "auto":
                cam["auto_select"] = True
            elif op[1:].isdigit() and int(op[1:]) in self.cameras:
                cam["auto_select"], cam["index"] = False, int(op[1:])
            if (cam["auto_select"], cam["index"]) != before:
                self.switch_requested = True
        else:
            return
        self.persist()

    def hide_window(self) -> None:
        if self.menubar_alive():
            self.window_visible = False
            return
        if self._nswindow is not None:
            self._nswindow.miniaturize_(None)

    def style_window(self) -> None:
        self._styled = True
        if SYSTEM != "Darwin":
            return
        try:
            from AppKit import NSApplication, NSColor

            for window in NSApplication.sharedApplication().windows():
                if window.title() != WINDOW:
                    continue
                self._nswindow = window
                window.setStyleMask_(window.styleMask() | (1 << 15))
                window.setTitlebarAppearsTransparent_(True)
                window.setTitleVisibility_(1)
                window.setMovableByWindowBackground_(True)
                window.setBackgroundColor_(NSColor.colorWithSRGBRed_green_blue_alpha_(11 / 255, 13 / 255, 16 / 255, 1.0))
                for button in (0, 1, 2):
                    control = window.standardWindowButton_(button)
                    if control is not None:
                        control.setHidden_(True)
                disp = self.config["display"]
                if not self.fullscreen:
                    window.setContentSize_((disp["width"], disp["height"]))
                NSApplication.sharedApplication().deactivate()
        except Exception as exc:
            print(f"[display] window styling failed: {exc}", file=sys.stderr)
        self.match_screen_scale()

    def match_screen_scale(self) -> None:
        window = self._nswindow
        if window is None:
            return
        try:
            scale = max(1, min(2, int(round(float(window.backingScaleFactor())))))
        except Exception:
            return
        if scale == self.render_scale:
            return
        self.render_scale = scale
        disp, cam = self.config["display"], self.config["camera"]
        self.hud = Hud(disp["width"] * scale, disp["height"] * scale, cam["mirror"], disp["video_fit"])

    def set_dock_icon(self) -> None:
        if SYSTEM != "Darwin":
            return
        try:
            from AppKit import NSApplication, NSImage

            image = NSImage.alloc().initWithContentsOfFile_(str(MENUBAR_ICONS / "app.png"))
            if image is not None:
                NSApplication.sharedApplication().setApplicationIconImage_(image)
        except Exception:
            pass

    def release_camera(self) -> None:
        if self.grabber is not None:
            self.grabber.stop()
            self._stopped_grabber = self.grabber
            self.grabber = None

    def open_camera(self, index: int, wait: bool = True) -> bool:
        self.release_camera()
        if wait and self._stopped_grabber is not None:
            self._stopped_grabber.wait(GRABBER_JOIN_S)
            self._stopped_grabber = None
        cam = self.config["camera"]
        self.camera_index = index
        self.camera_uid = CAMERA_UIDS.get(index)
        self.grabber = FrameGrabber(index, cam["width"], cam["height"], CAPTURE_FPS)
        return True

    def next_camera(self) -> None:
        cam = self.config["camera"]
        self.release_camera()
        indices = [c.index for c in probe_cameras(self.max_scan, cam["width"], cam["height"])]
        if not indices:
            self.show_toast("No cameras found")
            return
        later = [i for i in indices if i > (self.camera_index if self.camera_index is not None else -1)]
        target = later[0] if later else indices[0]
        if self.open_camera(target):
            cam["index"], cam["auto_select"] = target, False
            self.persist()
            self.show_toast(f"Camera: {self.cameras.get(target, target)}")

    def window_origin(self) -> Optional[tuple[int, int]]:
        disp = self.config["display"]
        if disp["x"] is not None and disp["y"] is not None:
            return int(disp["x"]), int(disp["y"])
        if self.mini_display is not None:
            return self.mini_display.x, self.mini_display.y
        return None

    def present(self, canvas: np.ndarray, now: float) -> None:
        last = self._shown_canvas
        if last is not None and last.shape == canvas.shape and np.array_equal(last, canvas):
            return
        calm = not self.hud.lively and now - self._input_at > LIVELY_AFTER_INPUT_S
        if calm and last is not None and now - self._shown_at < CALM_FRAME_S:
            return
        cv2.imshow(WINDOW, canvas)
        self._shown_canvas, self._shown_at = canvas, now

    def setup_window(self) -> None:
        self._shown_canvas = None
        disp = self.config["display"]
        self.fullscreen = bool(disp["fullscreen"])
        self.mini_display = None
        if disp["auto_place"] and (disp["x"] is None or disp["y"] is None):
            self.mini_display = find_mini_display(list_displays())
            if self.mini_display is not None:
                d = self.mini_display
                print(f"[display] mini display '{d.name}' {d.width}x{d.height} at ({d.x}, {d.y})", flush=True)
                if disp["auto_fullscreen"]:
                    self.fullscreen = True
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        cv2.resizeWindow(WINDOW, disp["width"], disp["height"])
        origin = self.window_origin()
        if origin is not None:
            cv2.moveWindow(WINDOW, *origin)
        if self.fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        self.window_open = True
        self._styled = False
        self.set_dock_icon()

    def close_window(self) -> None:
        self._nswindow = None
        if self.window_open:
            cv2.destroyAllWindows()
            for _ in range(5):
                cv2.waitKey(1)
        self.window_open = False

    def toggle_fullscreen(self) -> None:
        if not self.window_open:
            return
        self.fullscreen = not self.fullscreen
        disp = self.config["display"]
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
        if not self.fullscreen:
            cv2.resizeWindow(WINDOW, disp["width"], disp["height"])
            origin = self.window_origin()
            if origin is not None:
                cv2.moveWindow(WINDOW, *origin)
        if self.mini_display is None:
            disp["fullscreen"] = self.fullscreen
            self.persist()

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

    def toggle_gopro(self) -> None:
        on = self.gopro.toggle()
        self.persist()
        self.show_toast("GoPro front screen: alerts only" if on else "GoPro front screen control off")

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

    def handle_key(self, key: int) -> bool:
        if key in (-1, 255):
            return True
        ch = chr(key & 0xFF).lower()
        now = time.monotonic()
        if key == 27 and self.camera_menu_open:
            self.camera_menu_open = False
            return True
        if ch == "q" or key == 27:
            return False
        if ch == "?" or ch == "/":
            self.show_help = not self.show_help
        elif ch == "p":
            self.toggle_pause()
        elif ch == "h":
            self.toggle_tab("history")
        elif ch == ",":
            self.toggle_tab("settings")
        elif ch == "i":
            self.toggle_tab("info")
        elif key == 9:
            order = ["dashboard", "history", "settings", "info"]
            self.tab = order[(order.index(self.tab) + 1) % len(order)]
        elif ch == "m":
            self.toggle_mute()
        elif ch == "g":
            self.toggle_gopro()
        elif ch == "v":
            self.toggle_peek(now)
        elif self.paused:
            return True
        elif ch == "c":
            self.start_calibration()
        elif ch == "r":
            self.session.reset(now)
            self.show_toast("Session timers reset")
        elif ch == "f":
            self.toggle_fullscreen()
        elif ch == "n":
            self.next_camera()
        return True

    def toggle_peek(self, now: float) -> None:
        if self.config["display"].get("camera_view", "figure") != "figure":
            return
        if now < self.peek_until:
            self.peek_until = 0.0
        else:
            self.peek_until = now + PEEK_S
            self.show_toast(f"Camera photo for {int(PEEK_S)} s", 2.0)

    def window_closed(self) -> bool:
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def start_probe(self) -> None:
        if self._probe is not None and self._probe.is_alive():
            return

        def probe() -> None:
            names = camera_names()
            self._probe_result = (time.monotonic(), names, dict(CAMERA_UIDS))

        self._probe = threading.Thread(target=probe, daemon=True)
        self._probe.start()

    def probe_since(self, asked: float) -> Optional[tuple[dict[int, str], dict[int, str]]]:
        result = self._probe_result
        if result is None or result[0] < asked:
            self.start_probe()
            return None
        return result[1], result[2]

    def camera_gone(self, now: float) -> Optional[bool]:
        if self._gone_asked is None:
            self._gone_asked = now
            self.start_probe()
            return None
        found = self.probe_since(self._gone_asked)
        if found is None:
            return None
        self._gone_asked = None
        names, uids = found
        current = self.current_camera_name()
        if not names:
            return None
        self.cameras = names
        if self.camera_uid and uids:
            return self.camera_uid not in uids.values()
        return bool(current) and current not in names.values()

    def camera_menu_rows(self) -> list[tuple]:
        cam = self.config["camera"]
        rows = [("auto", "Auto", "GoPro first", bool(cam["auto_select"]))]
        for index, name in sorted(self.cameras.items()):
            if any(w in name.lower() for w in SKIP_CAMERA_WORDS):
                continue
            if index == self.camera_index:
                note = "live"
            elif is_builtin_camera(name, cam["ignore_words"]):
                note = "built-in"
            else:
                note = ""
            rows.append((str(index), camera_label(name) if camera_label(name) == "iPhone" else name, note, not cam["auto_select"] and cam["index"] == index))
        return rows

    def camera_choices(self) -> int:
        return len(self.camera_menu_rows()) - 1

    def current_camera_name(self) -> str:
        return self.cameras.get(self.camera_index, "") if self.camera_index is not None else ""

    def camera_changed(self) -> bool:
        base = self.baseline or {}
        name = self.current_camera_name()
        return bool(base.get("camera")) and bool(name) and base["camera"] != name

    def unreliable(self) -> bool:
        if self.calib_until is not None or self.baseline is None:
            return False
        return self.camera_changed() or self.mover.shifted

    def recalibrate_hint(self) -> Optional[str]:
        if self.calib_until is not None or self.baseline is None:
            return None
        if self.camera_changed():
            return "New camera. Recalibrate?"
        if self.mover.moved:
            return "Looks like you moved. Recalibrate?"
        return None

    def using_gopro(self) -> bool:
        name = self.cameras.get(self.camera_index, "") if self.camera_index is not None else ""
        return any(word in name.lower() for word in PREFERRED_CAMERA_WORDS)

    def front_screen_wanted(self, now: float, level: Optional[int]) -> bool:
        if self.session.break_due(now):
            return True
        show_on = self.config["gopro_screen"]["show_on"]
        if show_on == "check":
            return level in (WARN, BAD)
        if show_on == "alert":
            return self.session.slouch_alerting(now)
        return self.session.slouch_seconds(now) > 0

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

    def wait_for_camera(self) -> Optional[int]:
        cam = self.config["camera"]
        announced = False
        next_check = 0.0
        self.camera_index = None
        self.level = None
        while True:
            for cmd in self.inbox.poll():
                self.handle_command(cmd)
            if self.quit_requested:
                return None
            self.switch_requested = False
            now = time.monotonic()
            if now >= next_check:
                self.cameras = camera_names()
                index = resolve_camera(cam, self.max_scan, self.cameras)
                if index is not None:
                    print(f"[camera] using {self.cameras.get(index, f'index {index}')} (index {index})", flush=True)
                    return index
                if not announced:
                    kind = "an external camera (e.g. GoPro)" if cam["require_external"] else "a camera"
                    print(f"[camera] waiting for {kind} to be connected...", flush=True)
                    announced = True
                next_check = now + max(1.0, float(cam["poll_s"]))
            self.publish_state(now, False)
            self.check_weekly(now)
            self.watch_menubar(now)
            time.sleep(0.5)

    def watch_for_better_camera(self, now: float) -> None:
        cam = self.config["camera"]
        if not cam["auto_select"] or self.camera_index is None:
            return
        if self._better_asked is not None:
            found = self.probe_since(self._better_asked)
            if found is None:
                return
            self._better_asked = None
            names, _ = found
            self.cameras = names or self.cameras
            best = resolve_camera(cam, self.max_scan, self.cameras)
            if best is not None and best != self.camera_index and not is_builtin_camera(self.cameras.get(best, ""), cam["ignore_words"]):
                print(f"[camera] {self.cameras[best]} connected, switching", flush=True)
                self.switch_requested = True
            return
        current = self.cameras.get(self.camera_index, "")
        if not is_builtin_camera(current, cam["ignore_words"]) or now - self._last_probe < CAMERA_PROBE_S:
            return
        self._last_probe = now
        self._better_asked = now
        self.start_probe()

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


def parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = text.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError("size must look like 1024x600")


def raise_keyboard_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="plumbline", description="Local real-time sitting posture monitor (MediaPipe Pose + OpenCV).")
    p.add_argument("--camera", type=int, help="camera index to use; disables auto-select (saved)")
    p.add_argument("--auto-camera", action="store_true", help="go back to auto-selecting the camera (saved)")
    p.add_argument("--any-camera", action="store_true", help="also allow the built-in camera instead of waiting for an external one (saved)")
    p.add_argument("--list-cameras", action="store_true", help="list working camera indices and exit")
    p.add_argument("--list-displays", action="store_true", help="list connected displays and their positions, then exit")
    p.add_argument("--no-auto-place", action="store_true", help="do not auto-move to a secondary (mini) display")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="config file path")
    p.add_argument("--view", choices=["front", "side"], help="camera placement: facing you or from the side (saved)")
    p.add_argument("--window-pos", nargs=2, type=int, metavar=("X", "Y"), help="window position, e.g. on the mini display (saved)")
    p.add_argument("--size", type=parse_size, help="HUD size WxH, default 1024x600 (saved)")
    p.add_argument("--fullscreen", action="store_true", help="start fullscreen")
    p.add_argument("--fps", type=int, help="processing frame rate cap (default 10)")
    p.add_argument("--model", choices=["lite", "full"], help="pose model: lite = fastest, full = more accurate")
    p.add_argument("--mute", action="store_true", help="start muted")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror the preview")
    p.add_argument("--alert-seconds", type=float, help="seconds of continuous slouching before the chime")
    p.add_argument("--break-minutes", type=float, help="minutes of continuous sitting before the stand-up reminder")
    p.add_argument("--max-scan", type=int, help="highest camera index to probe (exclusive)")
    p.add_argument("--log-metrics", type=Path, help="append one CSV row of posture numbers per second (no images) to this file")
    return p


def main() -> None:
    args = build_parser().parse_args()
    quiet_opencv_logs()
    config_path: Path = args.config.expanduser().resolve()
    config = load_config(config_path)
    cam = config["camera"]
    max_scan = args.max_scan or int(cam["max_scan"])

    if args.list_displays:
        displays = list_displays()
        mini = find_mini_display(displays)
        if not displays:
            print("Could not detect displays.")
        for d in displays:
            tag = "  [primary]" if d.primary else "  [auto-placement target]" if d is mini else ""
            print(f"  {d.name}: {d.width}x{d.height} at ({d.x}, {d.y}){tag}")
        return

    if args.list_cameras:
        cameras = probe_cameras(max_scan, cam["width"], cam["height"])
        names = camera_names()
        if not cameras:
            print(f"No working cameras found. {CAMERA_HINT}")
        for c in cameras:
            note = "  (black frame - is the GoPro Webcam app streaming?)" if c.black else ""
            builtin = "  [built-in]" if is_builtin_camera(names.get(c.index, ""), cam["ignore_words"]) else ""
            print(f"  index {c.index}: {names.get(c.index, '?')} {c.width}x{c.height}{builtin}{note}")
        return

    persist = False
    if args.camera is not None:
        cam["index"], cam["auto_select"], persist = args.camera, False, True
    if args.auto_camera:
        cam["auto_select"], persist = True, True
    if args.any_camera:
        cam["require_external"], persist = False, True
    if args.view:
        config["posture"]["view"], persist = args.view, True
    if args.window_pos:
        config["display"]["x"], config["display"]["y"] = args.window_pos
        persist = True
    if args.size:
        config["display"]["width"], config["display"]["height"] = args.size
        persist = True
    if args.fullscreen:
        config["display"]["fullscreen"] = True
    if args.no_auto_place:
        config["display"]["auto_place"] = False
    if args.fps:
        config["processing"]["fps"] = args.fps
    if args.model:
        config["processing"]["model"] = args.model
    if args.mute:
        config["alerts"]["muted"] = True
    if args.no_mirror:
        cam["mirror"] = False
    if args.alert_seconds is not None:
        config["alerts"]["slouch_alert_s"] = args.alert_seconds
    if args.break_minutes is not None:
        config["alerts"]["break_after_min"] = args.break_minutes

    if persist or not config_path.exists():
        save_config(config_path, config)

    instance = acquire_single_instance()
    if instance is None:
        raise SystemExit("Plumbline is already running.")

    signal.signal(signal.SIGTERM, raise_keyboard_interrupt)
    app = App(config, config_path, max_scan, args.log_metrics)
    app.start_menubar()
    try:
        while True:
            index = app.wait_for_camera()
            if index is None:
                break
            result = app.run(index)
            if result == "quit":
                break
            if result == "lost":
                print("[camera] camera disconnected", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()
