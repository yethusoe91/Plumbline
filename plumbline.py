#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import ctypes
import datetime as dt
import json
import math
import os
import platform
import re
import secrets
import shutil
import signal
import html as html_lib
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

APP_NAME = "Plumbline"
WINDOW = "Plumbline"
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
SOUNDS_DIR = ROOT / "sounds"
DEFAULT_CONFIG_PATH = ROOT / "config.json"
HISTORY_PATH = ROOT / "history.json"
LOCK_PATH = ROOT / ".plumbline.lock"
STATE_PATH = ROOT / ".state.json"
COMMAND_PATH = ROOT / ".commands.jsonl"
MENUBAR_ICONS = ROOT / "menubar_icons"
APP_BUNDLE = Path.home() / "Applications" / "Plumbline.app"
LOGIN_AGENT_ID = "com.plumbline.login"
LOGIN_AGENT = Path.home() / "Library" / "LaunchAgents" / f"{LOGIN_AGENT_ID}.plist"
SYSTEM = platform.system()
CAMERA_HINT = (
    "Check: GoPro Webcam app shows the camera as connected; "
    + ("macOS camera permission is granted to your terminal app (System Settings > Privacy & Security > Camera)." if SYSTEM == "Darwin" else "no other app is using the camera.")
)
DEG = "°" if int(cv2.__version__.split(".")[0]) >= 5 else " deg"

MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}

GOOD, WARN, BAD = 0, 1, 2
NOSE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER = 0, 7, 8, 11, 12

DEFAULT_CONFIG = {
    "camera": {
        "index": None,
        "auto_select": True,
        "require_external": True,
        "ignore_words": ["facetime", "built-in", "desk view", "iphone"],
        "poll_s": 5,
        "width": None,
        "height": None,
        "mirror": True,
        "max_scan": 6,
    },
    "display": {"width": 1024, "height": 600, "x": None, "y": None, "fullscreen": False, "video_fit": "fill", "auto_place": True, "auto_fullscreen": True},
    "processing": {"fps": 15, "inference_width": 640, "model": "lite", "smoothing": 0.35, "min_visibility": 0.5},
    "posture": {
        "view": "front",
        "status_hold_s": 1.2,
        "neck_drop_warn": 0.10,
        "neck_drop_bad": 0.20,
        "lean_in_warn": 0.10,
        "lean_in_bad": 0.20,
        "shoulder_tilt_warn": 4.0,
        "shoulder_tilt_bad": 8.0,
        "head_roll_warn": 9.0,
        "head_roll_bad": 16.0,
        "side_angle_warn": 8.0,
        "side_angle_bad": 15.0,
        "side_angle_default": 5.0,
    },
    "alerts": {
        "muted": False,
        "slouch_alert_s": 10,
        "slouch_grace_s": 2.0,
        "repeat_s": 60,
        "border_pulse": True,
        "notify_on_slouch": False,
        "notify_on_break": True,
        "break_after_min": 45,
        "break_repeat_min": 5,
        "away_reset_s": 90,
        "auto_pause_on_lock": True,
        "eye_break_min": 20,
        "eye_break_s": 20,
        "streak_toast_min": 20,
        "mute_during_calls": True,
        "quiet_hours": {"enabled": False, "start": "22:00", "end": "09:00"},
        "weekly_summary": True,
        "weekly_day": 6,
        "weekly_hour": 20,
    },
    "calibration": {"seconds": 3.0, "baselines": {}},
    "gopro_screen": {
        "enabled": True,
        "host": None,
        "show_on": "slouch",
        "on_mode": 3,
        "off_mode": 0,
        "min_on_s": 4.0,
        "restore_on_exit": True,
        "apply_on_connect": {"159": 1, "158": 0, "86": 0, "87": 0},
    },
    "menubar": {"show_pct": False},
}

GOPRO_FRONT_LCD_SETTING = 154


def deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path) -> dict:
    if not path.exists():
        return copy.deepcopy(DEFAULT_CONFIG)
    try:
        with path.open() as fh:
            return deep_merge(DEFAULT_CONFIG, json.load(fh))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[config] could not read {path}: {exc}; using defaults", file=sys.stderr)
        return copy.deepcopy(DEFAULT_CONFIG)


def save_config(path: Path, config: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w") as fh:
        json.dump(config, fh, indent=2)
        fh.write("\n")
    tmp.replace(path)


def fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def capture_backend() -> int:
    if SYSTEM == "Darwin":
        return cv2.CAP_AVFOUNDATION
    if SYSTEM == "Windows":
        return cv2.CAP_DSHOW
    return cv2.CAP_V4L2


@dataclass
class Display:
    name: str
    x: int
    y: int
    width: int
    height: int
    primary: bool


JXA_SCREENS = r"""
ObjC.import("AppKit");
var screens = $.NSScreen.screens, out = [];
var primaryHeight = screens.objectAtIndex(0).frame.size.height;
for (var i = 0; i < screens.count; i++) {
  var s = screens.objectAtIndex(i), f = s.frame;
  out.push([s.localizedName.js, f.origin.x, primaryHeight - f.origin.y - f.size.height, f.size.width, f.size.height, i === 0].join("\t"));
}
out.join("\n");
"""


def list_displays() -> list[Display]:
    try:
        if SYSTEM == "Darwin":
            out = subprocess.run(["osascript", "-l", "JavaScript", "-e", JXA_SCREENS], capture_output=True, text=True, timeout=5).stdout
            displays = []
            for line in out.strip().splitlines():
                name, x, y, w, h, primary = line.split("\t")
                displays.append(Display(name, int(float(x)), int(float(y)), int(float(w)), int(float(h)), primary == "true"))
            return displays
        if SYSTEM == "Linux" and shutil.which("xrandr"):
            import re

            out = subprocess.run(["xrandr", "--query"], capture_output=True, text=True, timeout=5).stdout
            pattern = re.compile(r"^(\S+) connected (primary )?(\d+)x(\d+)\+(-?\d+)\+(-?\d+)", re.M)
            return [Display(m[1], int(m[5]), int(m[6]), int(m[3]), int(m[4]), bool(m[2])) for m in pattern.finditer(out)]
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return []


def find_mini_display(displays: list[Display]) -> Optional[Display]:
    secondary = [d for d in displays if not d.primary]
    return min(secondary, key=lambda d: d.width * d.height) if secondary else None


def find_gopro_host() -> Optional[str]:
    try:
        out = subprocess.run(["/sbin/ifconfig"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"inet (172\.2\d\.1\d\d)\.\d+", out)
    return f"{match[1]}.51" if match else None


class GoProScreen:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._cond = threading.Condition()
        self._want: Optional[bool] = None
        self._applied: Optional[bool] = None
        self._original: Optional[int] = None
        self._host: Optional[str] = None
        self._configured_host: Optional[str] = None
        self._on_since = 0.0
        self._stopping = False
        self._thread: Optional[threading.Thread] = None
        if cfg["enabled"]:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    @property
    def enabled(self) -> bool:
        return bool(self.cfg["enabled"])

    def toggle(self) -> bool:
        self.cfg["enabled"] = not self.cfg["enabled"]
        if self.cfg["enabled"] and self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        if not self.cfg["enabled"]:
            self.restore()
        return self.enabled

    def set_wanted(self, on: bool, now: float) -> None:
        if not self.enabled:
            return
        with self._cond:
            if on == self._want:
                return
            if not on and self._want and now - self._on_since < float(self.cfg["min_on_s"]):
                return
            self._want = on
            if on:
                self._on_since = now
            self._cond.notify()

    def _request(self, path: str) -> Optional[dict]:
        if self._host is None:
            self._host = self.cfg["host"] or find_gopro_host()
            if self._host is None:
                return None
        try:
            with urllib.request.urlopen(f"http://{self._host}:8080{path}", timeout=2) as resp:
                body = resp.read()
            return json.loads(body) if body.strip() else {}
        except (OSError, ValueError):
            self._host = None
            self._configured_host = None
            return None

    def _configure(self) -> None:
        if self._host is None or self._host == self._configured_host:
            return
        for setting, option in self.cfg["apply_on_connect"].items():
            self._request(f"/gopro/camera/setting?setting={setting}&option={option}")
        self._configured_host = self._host

    def _apply(self, mode: int) -> bool:
        return self._request(f"/gopro/camera/setting?setting={GOPRO_FRONT_LCD_SETTING}&option={mode}") is not None

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._stopping or (self.enabled and self._want is not None and self._want != self._applied), timeout=10)
                if self._stopping:
                    return
                want = self._want
            if not self.enabled or want is None or want == self._applied:
                continue
            if self._original is None:
                state = self._request("/gopro/camera/state")
                if state is None:
                    continue
                self._original = int(state.get("settings", {}).get(str(GOPRO_FRONT_LCD_SETTING), self.cfg["on_mode"]))
            self._configure()
            mode = self.cfg["on_mode"] if want else self.cfg["off_mode"]
            if self._apply(int(mode)):
                self._applied = want
            else:
                self._applied = None
                time.sleep(2)

    def restore(self) -> None:
        with self._cond:
            self._want = None
            self._applied = None
        if self.cfg["restore_on_exit"] and self._original is not None:
            self._apply(self._original)

    def close(self) -> None:
        self.restore()
        with self._cond:
            self._stopping = True
            self._cond.notify()


class ScreenLockProbe:
    def __init__(self):
        self._ok = False
        if SYSTEM != "Darwin":
            return
        try:
            self._cg = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            self._cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            self._cg.CGSessionCopyCurrentDictionary.restype = ctypes.c_void_p
            self._cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            self._cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
            self._cf.CFDictionaryGetValue.restype = ctypes.c_void_p
            self._cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self._cf.CFBooleanGetValue.argtypes = [ctypes.c_void_p]
            self._cf.CFRelease.argtypes = [ctypes.c_void_p]
            self._key = self._cf.CFStringCreateWithCString(None, b"CGSSessionScreenIsLocked", 0x08000100)
            self._ok = bool(self._key)
        except (OSError, AttributeError):
            self._ok = False

    def locked(self) -> bool:
        if not self._ok:
            return False
        session = self._cg.CGSessionCopyCurrentDictionary()
        if not session:
            return False
        try:
            value = self._cf.CFDictionaryGetValue(session, self._key)
            return bool(value) and bool(self._cf.CFBooleanGetValue(value))
        finally:
            self._cf.CFRelease(session)


def acquire_single_instance() -> Optional[object]:
    try:
        import fcntl
    except ImportError:
        return object()
    handle = open(LOCK_PATH, "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def quiet_opencv_logs() -> None:
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass


def open_capture(index: int, width: Optional[int], height: Optional[int]) -> Optional[cv2.VideoCapture]:
    cap = cv2.VideoCapture(index, capture_backend())
    if not cap.isOpened():
        cap.release()
        return None
    if width and height:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


@dataclass
class CameraInfo:
    index: int
    width: int
    height: int
    black: bool


def probe_cameras(max_index: int, width: int, height: int) -> list[CameraInfo]:
    found = []
    for index in range(max_index):
        cap = open_capture(index, width, height)
        if cap is None:
            continue
        frame = None
        for _ in range(10):
            ok, candidate = cap.read()
            if ok and candidate is not None:
                frame = candidate
                if candidate.mean() > 3:
                    break
            time.sleep(0.03)
        cap.release()
        if frame is not None:
            h, w = frame.shape[:2]
            found.append(CameraInfo(index, w, h, bool(frame.mean() <= 3)))
    return found


PREFERRED_CAMERA_WORDS = ("gopro", "hero")


def camera_names() -> dict[int, str]:
    if SYSTEM != "Darwin":
        return {}
    try:
        out = subprocess.run(["system_profiler", "SPCameraDataType"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    devices, name = [], None
    for line in out.splitlines():
        stripped = line.strip()
        if line.startswith("    ") and not line.startswith("      ") and stripped.endswith(":"):
            name = stripped[:-1]
        elif stripped.startswith("Unique ID:") and name:
            devices.append((stripped.split(":", 1)[1].strip(), name))
            name = None
    return {i: n for i, (_, n) in enumerate(sorted(devices))}


def is_builtin_camera(name: str, ignore_words: list[str]) -> bool:
    lowered = name.lower()
    return any(w in lowered for w in ignore_words)


def resolve_camera(cam: dict, max_scan: int, names: Optional[dict[int, str]] = None) -> Optional[int]:
    names = camera_names() if names is None else names
    if not names:
        if not cam["auto_select"] and cam["index"] is not None:
            return int(cam["index"])
        return pick_camera(probe_cameras(max_scan, cam["width"], cam["height"]), {})
    if not cam["auto_select"] and cam["index"] in names:
        return int(cam["index"])
    usable = {i: n for i, n in names.items() if not cam["require_external"] or not is_builtin_camera(n, cam["ignore_words"])}
    if not usable:
        return None
    preferred = [i for i, n in usable.items() if any(w in n.lower() for w in PREFERRED_CAMERA_WORDS)]
    return preferred[0] if preferred else min(usable)


def pick_camera(cameras: list[CameraInfo], names: dict[int, str]) -> Optional[int]:
    live = [c for c in cameras if not c.black] or cameras
    if not live:
        return None
    preferred = [c for c in live if any(w in names.get(c.index, "").lower() for w in PREFERRED_CAMERA_WORDS)]
    if preferred:
        return preferred[0].index
    return max(live, key=lambda c: c.index).index


class FrameGrabber:
    def __init__(self, index: int, width: Optional[int], height: Optional[int]):
        self.index = index
        self._size = (width, height)
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._frame_time = 0.0
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        cap = open_capture(self.index, *self._size)
        if cap is None:
            print(f"[camera] cannot open camera {self.index}", file=sys.stderr, flush=True)
            return
        announced = False
        try:
            while self._running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.05)
                    continue
                if not announced:
                    print(f"[camera] streaming {frame.shape[1]}x{frame.shape[0]} from index {self.index}", flush=True)
                    announced = True
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
                    self._frame_time = time.monotonic()
        finally:
            cap.release()

    def latest(self) -> tuple[int, Optional[np.ndarray], float]:
        with self._lock:
            return self._frame_id, self._frame, self._frame_time

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)


@contextmanager
def silenced_stderr():
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def ensure_model(name: str) -> Path:
    url = MODEL_URLS[name]
    path = MODELS_DIR / Path(url).name
    if path.exists() and path.stat().st_size > 0:
        return path
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[model] downloading {path.name} (one-time, ~6-10 MB)...")
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"[model] download failed: {exc}\nDownload manually:\n  {url}\ninto {MODELS_DIR}/")
    return path


class PoseDetector:
    def __init__(self, model: str, inference_width: int):
        from mediapipe.tasks.python import BaseOptions, vision

        import mediapipe as mp

        self._mp = mp
        self.inference_width = inference_width
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model))),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=2,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        with silenced_stderr():
            self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        if w > self.inference_width:
            scale = self.inference_width / w
            frame_bgr = cv2.resize(frame_bgr, (self.inference_width, int(h * scale)), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self._last_ts + 1)
        if self._last_ts < 0:
            with silenced_stderr():
                result = self.landmarker.detect_for_video(image, ts)
        else:
            result = self.landmarker.detect_for_video(image, ts)
        self._last_ts = ts
        if not result.pose_landmarks:
            return None
        nearest = max(result.pose_landmarks, key=lambda lm: abs(lm[L_SHOULDER].x - lm[R_SHOULDER].x))
        return nearest, rgb.shape[1], rgb.shape[0]

    def close(self) -> None:
        with silenced_stderr():
            self.landmarker.close()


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


def visibility(lm, i: int) -> float:
    value = getattr(lm[i], "visibility", None)
    return 1.0 if value is None else float(value)


def point(lm, i: int, w: int, h: int) -> np.ndarray:
    return np.array([lm[i].x * w, lm[i].y * h], dtype=np.float64)


def line_angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.atan2(a[1] - b[1], abs(a[0] - b[0]) + 1e-6))


def compute_metrics(lm, w: int, h: int, view: str, min_vis: float) -> Optional[Metrics]:
    if view == "side":
        sides = [(L_EAR, L_SHOULDER), (R_EAR, R_SHOULDER)]
        ear_i, sh_i = max(sides, key=lambda s: min(visibility(lm, s[0]), visibility(lm, s[1])))
        if min(visibility(lm, ear_i), visibility(lm, sh_i)) < min_vis:
            return None
        ear, sh = point(lm, ear_i, w, h), point(lm, sh_i, w, h)
        angle = math.degrees(math.atan2(abs(ear[0] - sh[0]), max(sh[1] - ear[1], 1e-6)))
        return Metrics(side_angle=angle, ear_y=ear[1] / h, shoulder_y=sh[1] / h, mid_x=sh[0] / w)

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
    return Metrics(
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
    neck_change: Optional[float] = None


ISSUE_NAMES = {
    "neck": "Head forward / down",
    "lean": "Leaning in",
    "shoulders": "Uneven shoulders",
    "head_tilt": "Head tilted",
    "forward_head": "Head forward",
}
ISSUE_SUB_TIPS = {
    "neck": "Ears over shoulders, then hold for 3 s.",
    "lean": "Slide back until your back meets the chair.",
    "shoulders": "Drop both shoulders and let them relax.",
    "head_tilt": "Look straight ahead at the screen.",
    "forward_head": "Ears over shoulders, then hold for 3 s.",
}


def side_word(delta: float) -> str:
    return "left" if delta > 0 else "right"


def grade(value: float, warn: float, bad: float) -> int:
    if value >= bad:
        return BAD
    if value >= warn:
        return WARN
    return GOOD


def assess(m: Metrics, baseline: Optional[dict], p: dict, view: str) -> Assessment:
    checks: list[tuple[str, str, str, int, str]] = []
    base = baseline or {}
    neck_change = None
    if view == "side":
        delta = m.side_angle - base.get("side_angle", p["side_angle_default"])
        checks.append(("Chin back - ears over shoulders", "Head fwd", f"{delta:+.0f}{DEG}", grade(delta, p["side_angle_warn"], p["side_angle_bad"]), "forward_head"))
    else:
        if base.get("neck_ratio") and m.neck_ratio is not None:
            drop = 1 - m.neck_ratio / base["neck_ratio"]
            neck_change = -drop * 100
            checks.append(("Chin back, lift your head", "Neck", f"{neck_change:+.0f}%", grade(drop, p["neck_drop_warn"], p["neck_drop_bad"]), "neck"))
        if base.get("shoulder_width") and m.shoulder_width is not None:
            lean = m.shoulder_width / base["shoulder_width"] - 1
            checks.append(("Sit back - too close to screen", "Lean-in", f"{lean * 100:+.0f}%", grade(lean, p["lean_in_warn"], p["lean_in_bad"]), "lean"))
        if m.shoulder_tilt is not None:
            delta = m.shoulder_tilt - base.get("shoulder_tilt", 0.0)
            tip = f"Level shoulders - {side_word(delta)} is low"
            checks.append((tip, "Shoulders", f"{abs(delta):.0f}{DEG}", grade(abs(delta), p["shoulder_tilt_warn"], p["shoulder_tilt_bad"]), "shoulders"))
        if m.head_roll is not None:
            delta = m.head_roll - base.get("head_roll", 0.0)
            tip = f"Straighten head - tilting {side_word(delta)}"
            checks.append((tip, "Head tilt", f"{abs(delta):.0f}{DEG}", grade(abs(delta), p["head_roll_warn"], p["head_roll_bad"]), "head_tilt"))

    rows = [MetricRow(label, value, level) for _, label, value, level, _ in checks]
    worst = max(checks, key=lambda c: c[3], default=None)
    if worst is None or worst[3] == GOOD:
        return Assessment(GOOD, "Nice and upright", rows, neck_change=neck_change)
    return Assessment(worst[3], worst[0], rows, issue=worst[4], sub_tip=ISSUE_SUB_TIPS[worst[4]], neck_change=neck_change)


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
        if self.level is None or raw is None:
            self.level = raw
            self._candidate = None
            return self.level
        if raw != self._candidate:
            self._candidate = raw
            self._since = now
        elif now - self._since >= (self.hold_s if raw > self.level else min(0.4, self.hold_s)):
            self.level = raw
            self._candidate = None
        return self.level


def slot_index(moment: dt.datetime) -> int:
    return moment.hour * 2 + moment.minute // 30


class History:
    FIELDS = ("good_s", "warn_s", "bad_s", "slouch_alerts", "breaks", "eye_breaks", "best_streak_s")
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
        for key in ("slots", "issues", "bad_hours"):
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
        if level in (WARN, BAD) and issue:
            day["issues"][issue] = day["issues"].get(issue, 0.0) + seconds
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

    def last_slots(self, n: int = 48) -> list[tuple[float, float, float]]:
        now = dt.datetime.now()
        out = []
        for back in range(n - 1, -1, -1):
            moment = now - dt.timedelta(minutes=30 * back)
            slot = self.day_record(moment.date()).get("slots", {}).get(str(slot_index(moment)), [0.0, 0.0, 0.0])
            out.append((float(slot[0]), float(slot[1]), float(slot[2])))
        return out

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
        self.reset(time.monotonic())

    def reset(self, now: float) -> None:
        self._last_update: Optional[float] = None
        self.sit_start: Optional[float] = None
        self.last_seen: Optional[float] = None
        self.slouch_start: Optional[float] = None
        self._last_bad: Optional[float] = None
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

    def update(self, now: float, level: Optional[int], issue: Optional[str] = None) -> None:
        dt_s = 0.0 if self._last_update is None else min(now - self._last_update, 1.0)
        self._last_update = now
        grace = self.cfg["slouch_grace_s"]
        if self.slouch_start is not None and level != BAD and now - self._last_bad > grace:
            self.slouch_start = None
            self._last_slouch_alert = None
        if self.streak_start is not None and (level is None or (level != GOOD and now - self._last_good > grace)):
            self.streak_start = None
        if level is None:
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
            if self.slouch_start is None:
                self.slouch_start = now

    def streak_seconds(self, now: float) -> float:
        return 0.0 if self.streak_start is None else now - self.streak_start

    def slouch_seconds(self, now: float) -> float:
        return 0.0 if self.slouch_start is None else now - self.slouch_start

    def sitting_seconds(self, now: float) -> float:
        return 0.0 if self.sit_start is None else now - self.sit_start

    def slouch_alerting(self, now: float) -> bool:
        return self.slouch_seconds(now) >= self.cfg["slouch_alert_s"]

    def break_due(self, now: float) -> bool:
        return self.sitting_seconds(now) >= self.cfg["break_after_min"] * 60

    def next_slouch_chime(self, now: float) -> Optional[float]:
        if self._last_slouch_alert is None:
            return None
        return max(0.0, self.cfg["repeat_s"] - (now - self._last_slouch_alert))

    def take_slouch_alert(self, now: float) -> bool:
        if not self.slouch_alerting(now) or self._last_bad is None or now - self._last_bad > 0.3:
            return False
        if self._last_slouch_alert is None or now - self._last_slouch_alert >= self.cfg["repeat_s"]:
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


def synth_chime(path: Path, notes: list[float], spacing: float = 0.22, volume: float = 0.22, rate: int = 44100) -> None:
    tail = 0.9
    total = np.zeros(int(rate * (spacing * (len(notes) - 1) + tail)))
    t = np.arange(int(rate * tail)) / rate
    envelope = np.exp(-t * 5.5) * np.minimum(1.0, t / 0.012)
    for i, freq in enumerate(notes):
        tone = (np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(4 * np.pi * freq * t)) * envelope
        start = int(rate * spacing * i)
        total[start : start + len(tone)] += tone
    total = total / np.max(np.abs(total)) * volume
    pcm = (total * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())


class CallDetector:
    def __init__(self):
        self._ok = False
        self._cached = (0.0, False)
        if SYSTEM != "Darwin":
            return
        try:
            self._ca = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")

            class Address(ctypes.Structure):
                _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32)]

            self._Address = Address
            self._ca.AudioObjectGetPropertyData.argtypes = [
                ctypes.c_uint32,
                ctypes.POINTER(Address),
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
            ]
            self._ok = True
        except (OSError, AttributeError):
            self._ok = False

    @staticmethod
    def _code(text: str) -> int:
        return struct.unpack(">I", text.encode())[0]

    def _get(self, obj: int, selector: str) -> Optional[int]:
        address = self._Address(self._code(selector), self._code("glob"), 0)
        value = ctypes.c_uint32(0)
        size = ctypes.c_uint32(4)
        status = self._ca.AudioObjectGetPropertyData(obj, ctypes.byref(address), 0, None, ctypes.byref(size), ctypes.byref(value))
        return value.value if status == 0 else None

    def mic_in_use(self) -> bool:
        if not self._ok:
            return False
        now = time.monotonic()
        if now - self._cached[0] < 2.0:
            return self._cached[1]
        device = self._get(1, "dIn ")
        running = bool(device and self._get(device, "gone"))
        self._cached = (now, running)
        return running


def parse_clock(text: str) -> Optional[dt.time]:
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", str(text).strip())
    if not match or int(match[1]) > 23 or int(match[2]) > 59:
        return None
    return dt.time(int(match[1]), int(match[2]))


def in_quiet_hours(quiet: dict, moment: Optional[dt.datetime] = None) -> bool:
    if not quiet.get("enabled"):
        return False
    start, end = parse_clock(quiet.get("start", "")), parse_clock(quiet.get("end", ""))
    if start is None or end is None or start == end:
        return False
    now = (moment or dt.datetime.now()).time()
    return start <= now < end if start < end else now >= start or now < end


class Alerter:
    SOUNDS = {"slouch": [659.25, 523.25], "break": [523.25, 659.25, 783.99], "eye": [783.99, 1046.5]}

    def __init__(self, alerts: dict):
        self.cfg = alerts
        self.calls = CallDetector()
        self.paths = {}
        for name, notes in self.SOUNDS.items():
            path = SOUNDS_DIR / f"chime_{name}.wav"
            if not path.exists():
                synth_chime(path, notes)
            self.paths[name] = path

    @property
    def muted(self) -> bool:
        return bool(self.cfg["muted"])

    def toggle_mute(self) -> bool:
        self.cfg["muted"] = not self.cfg["muted"]
        return self.muted

    def silence_reason(self) -> Optional[str]:
        if self.muted:
            return "Muted"
        if in_quiet_hours(self.cfg["quiet_hours"]):
            return "Quiet hours"
        if self.cfg["mute_during_calls"] and self.calls.mic_in_use():
            return "On a call"
        return None

    def chime(self, kind: str) -> None:
        if self.silence_reason():
            return
        path = str(self.paths[kind])
        try:
            if SYSTEM == "Darwin":
                self._spawn(["afplay", path])
            elif SYSTEM == "Windows":
                import winsound

                winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            else:
                player = shutil.which("paplay") or shutil.which("aplay")
                if player:
                    self._spawn([player, path])
                else:
                    print("\a", end="", flush=True)
        except Exception as exc:
            print(f"[alert] sound failed: {exc}", file=sys.stderr)

    def notify(self, title: str, message: str) -> None:
        try:
            if SYSTEM == "Darwin":
                esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')
                self._spawn(["osascript", "-e", f'display notification "{esc(message)}" with title "{esc(title)}"'])
            elif SYSTEM == "Linux" and shutil.which("notify-send"):
                self._spawn(["notify-send", "-a", APP_NAME, title, message])
        except Exception as exc:
            print(f"[alert] notification failed: {exc}", file=sys.stderr)

    @staticmethod
    def _spawn(cmd: list[str]) -> None:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def bgr(code: str) -> tuple[int, int, int]:
    code = code.lstrip("#")
    return int(code[4:6], 16), int(code[2:4], 16), int(code[0:2], 16)


C_BG = bgr("0B0D10")
C_VIDEO = bgr("181C22")
C_TILE = bgr("14171C")
C_TRACK = bgr("262B33")
C_LINE = bgr("2C323B")
C_MUTED_BAR = bgr("4A525E")
C_TEXT = bgr("F2F4F7")
C_DIM = bgr("A3ACB9")
C_SOFT = bgr("C3CAD3")
C_INK = bgr("0B0D10")
C_GOOD = bgr("3DDC97")
C_CHECK = bgr("FFB547")
C_BAD = bgr("FF6B5E")
C_EYE = bgr("7CC4FF")
C_NEUTRAL = bgr("6B7380")
C_SLOUCH_PANEL = bgr("24120F")
C_SLOUCH_SOFT = bgr("F0B8B2")
C_EYE_BG = bgr("0F1A26")
C_EYE_TRACK = bgr("1E3347")
C_EYE_SOFT = bgr("D7E7F5")
C_PAUSE_BG = bgr("101318")
C_PAUSE_RING = bgr("3A414C")
C_CHIP = bgr("1A1E24")
COLOR = {GOOD: C_GOOD, WARN: C_CHECK, BAD: C_BAD, None: C_NEUTRAL}
LABEL = {GOOD: "Good", WARN: "Check", BAD: "Slouch", None: "No person"}
FONT = cv2.FONT_HERSHEY_DUPLEX
CAP_HEIGHT = cv2.getTextSize("H", FONT, 1.0, 1)[0][1]
DOT = "·" if DEG == "°" else "-"
KEY_HELP = [
    ("C", "Calibrate (sit upright first)"),
    ("M", "Mute / unmute chimes"),
    ("P", "Pause / resume"),
    ("H", "History"),
    ("F", "Fullscreen"),
    ("N", "Next camera"),
    ("G", "GoPro front-screen alerts"),
    ("R", "Reset session timers"),
    ("?", "Show / hide this help"),
    ("Q", "Quit Plumbline"),
]


def pct_color(pct: Optional[float]) -> tuple[int, int, int]:
    if pct is None:
        return C_TEXT
    return C_GOOD if pct >= 80 else C_CHECK if pct >= 60 else C_BAD


@dataclass
class HudState:
    level: Optional[int]
    tip: str
    sub_tip: str
    issue: Optional[str]
    neck_change: Optional[float]
    slouch_s: float
    slouch_alerting: bool
    streak_s: float
    today_pct: Optional[float]
    yesterday_pct: Optional[float]
    week: list
    today: dict
    top_issue: Optional[tuple]
    slots: list
    sit_s: float
    break_s: float
    sound_note: str
    sound_on: bool
    front_screen: bool
    calibrated: bool
    calibrating_left: Optional[float]
    toast: Optional[str]
    camera_name: str
    camera_ok: bool
    paused: Optional[str]
    pause_until: Optional[float]
    eye_left: Optional[float]
    eye_total: float
    show_history: bool
    show_help: bool
    baseline_ear_y: Optional[float]
    chime_next_s: Optional[float]
    pulse: bool
    away_reset_s: float


class Hud:
    W, H = 1024, 600
    VX0, VY0, VX1, VY1 = 21, 21, 621, 579
    PX0, PX1 = 631, 1003

    def __init__(self, width: int, height: int, mirror: bool, fit: str):
        self.w, self.h = width, height
        self.mirror = mirror
        self.fit = fit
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
        self._coach_candidate: Optional[str] = None
        self._coach_candidate_since = 0.0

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

    def to_design(self, px: int, py: int) -> tuple[float, float]:
        return (px - self.ox) / self.s, (py - self.oy) / self.s

    def button_at(self, px: int, py: int) -> Optional[str]:
        x, y = self.to_design(px, py)
        for x0, y0, x1, y1, action in self.buttons:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return action
        return None

    COACH_TEXT = {
        None: ("HOW TO SIT", "Ears over shoulders", "over hips. Back on the chair."),
        "neck": ("HOW TO FIX", "Pull your chin back", "Ears over your shoulders."),
        "forward_head": ("HOW TO FIX", "Pull your chin back", "Ears over your shoulders."),
        "lean": ("HOW TO FIX", "Sit back", "Back against the chair."),
        "shoulders": ("HOW TO FIX", "Level your shoulders", "Drop the high side, relax."),
        "head_tilt": ("HOW TO FIX", "Straighten your head", "Eyes level with the screen."),
    }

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

    @staticmethod
    def mix(a, b, t: float):
        return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))

    @staticmethod
    def rotate(p, pivot, deg: float):
        r = math.radians(deg)
        c, s_ = math.cos(r), math.sin(r)
        dx, dy = p[0] - pivot[0], p[1] - pivot[1]
        return pivot[0] + dx * c - dy * s_, pivot[1] + dx * s_ + dy * c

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
        arm = [body_pt((120, 112)), body_pt((134, 152)), (236, 148) if b > 0.5 else body_pt((236, 148))]
        cv2.polylines(canvas, [np.array([P(p) for p in arm])], False, body, lw(12), cv2.LINE_AA)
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

    def compact_button(self, canvas, x0, y0, x1, y1, label: str, action: str) -> None:
        hovered = self.hover is not None and x0 <= self.hover[0] <= x1 and y0 <= self.hover[1] <= y1
        self.box(canvas, x0, y0, x1, y1, 9, C_TRACK if hovered else C_TILE)
        self.text(canvas, label, (x0 + x1) / 2, (y0 + y1) / 2 + 4, 12, C_TEXT if hovered else C_SOFT, 2, max_w=x1 - x0 - 10, align="center")
        self.buttons.append((x0, y0, x1, y1, action))

    def button(self, canvas, x0, y0, x1, y1, label: str, key: str, action: str) -> None:
        hovered = self.hover is not None and x0 <= self.hover[0] <= x1 and y0 <= self.hover[1] <= y1
        self.box(canvas, x0, y0, x1, y1, 10, C_TRACK if hovered else C_TILE)
        self.text(canvas, label, x0 + 14, (y0 + y1) / 2 + 5, 14, C_TEXT if hovered else C_SOFT, 2)
        if key:
            self.text(canvas, key, x1 - 14, (y0 + y1) / 2 + 5, 13, C_DIM, 2, align="right")
        self.buttons.append((x0, y0, x1, y1, action))

    def X(self, v: float) -> int:
        return int(round(self.ox + v * self.s))

    def Y(self, v: float) -> int:
        return int(round(self.oy + v * self.s))

    def L(self, v: float) -> int:
        return max(1, int(round(v * self.s)))

    def _font(self, size: float, weight: int) -> tuple[float, int]:
        cap = size * 0.72 * self.s
        scale = cap / CAP_HEIGHT
        ratio = {1: 22.0, 2: 15.0, 3: 11.0}[weight]
        return scale, max(1, int(round(cap / ratio)))

    def text_w(self, text: str, size: float, weight: int = 1) -> int:
        scale, thick = self._font(size, weight)
        return cv2.getTextSize(text, FONT, scale, thick)[0][0]

    def text(self, img, text: str, x: float, y: float, size: float, color, weight: int = 1, max_w: Optional[float] = None, align: str = "left") -> int:
        scale, thick = self._font(size, weight)
        tw = cv2.getTextSize(text, FONT, scale, thick)[0][0]
        if max_w is not None and tw > self.L(max_w):
            scale *= self.L(max_w) / tw
            tw = cv2.getTextSize(text, FONT, scale, thick)[0][0]
        px = self.X(x)
        if align == "right":
            px -= tw
        elif align == "center":
            px -= tw // 2
        cv2.putText(img, text, (px, self.Y(y)), FONT, scale, color, thick, cv2.LINE_AA)
        return tw

    @staticmethod
    def _rrect(img, x0: int, y0: int, x1: int, y1: int, r: int, color, thickness: int = -1) -> None:
        r = max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
        if thickness < 0:
            cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
            cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
            for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
                cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
            return
        t = thickness
        cv2.line(img, (x0 + r, y0), (x1 - r, y0), color, t, cv2.LINE_AA)
        cv2.line(img, (x0 + r, y1), (x1 - r, y1), color, t, cv2.LINE_AA)
        cv2.line(img, (x0, y0 + r), (x0, y1 - r), color, t, cv2.LINE_AA)
        cv2.line(img, (x1, y0 + r), (x1, y1 - r), color, t, cv2.LINE_AA)
        cv2.ellipse(img, (x0 + r, y0 + r), (r, r), 180, 0, 90, color, t, cv2.LINE_AA)
        cv2.ellipse(img, (x1 - r, y0 + r), (r, r), 270, 0, 90, color, t, cv2.LINE_AA)
        cv2.ellipse(img, (x1 - r, y1 - r), (r, r), 0, 0, 90, color, t, cv2.LINE_AA)
        cv2.ellipse(img, (x0 + r, y1 - r), (r, r), 90, 0, 90, color, t, cv2.LINE_AA)

    def box(self, img, x0, y0, x1, y1, r, color, thickness: int = -1) -> None:
        self._rrect(img, self.X(x0), self.Y(y0), self.X(x1), self.Y(y1), self.L(r), color, thickness if thickness < 0 else self.L(thickness))

    def shade(self, img, x0, y0, x1, y1, r, color, alpha) -> None:
        px0, py0, px1, py1 = max(0, self.X(x0)), max(0, self.Y(y0)), min(self.w, self.X(x1)), min(self.h, self.Y(y1))
        if px1 <= px0 or py1 <= py0:
            return
        roi = img[py0:py1, px0:px1]
        layer = roi.copy()
        self._rrect(layer, 0, 0, px1 - px0 - 1, py1 - py0 - 1, self.L(r), color)
        img[py0:py1, px0:px1] = cv2.addWeighted(layer, alpha, roi, 1 - alpha, 0)

    def pill(self, img, text: str, cx: float, cy: float, size: float, fg, bg, alpha: float = 1.0, weight: int = 2, pad: float = 12) -> None:
        tw = self.text_w(text, size, weight) / self.s
        half_h = size * 0.72 / 2 + pad * 0.6
        x0, x1 = cx - tw / 2 - pad, cx + tw / 2 + pad
        if alpha >= 1.0:
            self.box(img, x0, cy - half_h, x1, cy + half_h, half_h, bg)
        else:
            self.shade(img, x0, cy - half_h, x1, cy + half_h, half_h, bg, alpha)
        self.text(img, text, cx, cy + size * 0.36, size, fg, weight, align="center")

    def round_corners(self, area: np.ndarray, r: int) -> None:
        if r <= 0:
            return
        key = ("corner", r)
        if key not in self._masks:
            patch = np.zeros((r, r), dtype=np.uint8)
            cv2.circle(patch, (r, r), r, 255, -1, cv2.LINE_AA)
            self._masks[key] = (patch < 128)
        outside = self._masks[key]
        h, w = area.shape[:2]
        for ys, xs, flip in ((slice(0, r), slice(0, r), (False, False)), (slice(0, r), slice(w - r, w), (False, True)),
                             (slice(h - r, h), slice(0, r), (True, False)), (slice(h - r, h), slice(w - r, w), (True, True))):
            m = outside
            if flip[0]:
                m = m[::-1]
            if flip[1]:
                m = m[:, ::-1]
            area[ys, xs][m] = C_BG

    def rounded_mask(self, w: int, h: int, r: int) -> np.ndarray:
        key = (w, h, r)
        if key not in self._masks:
            mask = np.zeros((h, w), dtype=np.uint8)
            self._rrect(mask, 0, 0, w - 1, h - 1, r, 255)
            self._masks[key] = mask > 127
        return self._masks[key]

    def dashed(self, img, p0, p1, color, thick: int, dash: int, gap: int) -> None:
        x0, y0 = p0
        x1, y1 = p1
        length = math.hypot(x1 - x0, y1 - y0)
        if length < 1:
            return
        dx, dy = (x1 - x0) / length, (y1 - y0) / length
        pos = 0.0
        while pos < length:
            end = min(length, pos + dash)
            cv2.line(img, (int(x0 + dx * pos), int(y0 + dy * pos)), (int(x0 + dx * end), int(y0 + dy * end)), color, thick, cv2.LINE_AA)
            pos += dash + gap

    def glyph(self, img, kind: str, cx: float, cy: float, r: float, color) -> None:
        t = self.L(r * 0.24)

        def P(fx, fy):
            return self.X(cx + fx * r), self.Y(cy + fy * r)

        if kind == "check":
            cv2.polylines(img, [np.array([P(-0.5, 0.02), P(-0.14, 0.4), P(0.52, -0.36)])], False, color, t, cv2.LINE_AA)
        elif kind == "bang":
            cv2.line(img, P(0, -0.5), P(0, 0.12), color, t, cv2.LINE_AA)
            cv2.circle(img, P(0, 0.45), max(1, t // 2 + 1), color, -1, cv2.LINE_AA)
        elif kind == "up":
            cv2.line(img, P(0, 0.5), P(0, -0.45), color, t, cv2.LINE_AA)
            cv2.polylines(img, [np.array([P(-0.45, 0.0), P(0, -0.47), P(0.45, 0.0)])], False, color, t, cv2.LINE_AA)
        elif kind == "dash":
            cv2.line(img, P(-0.4, 0), P(0.4, 0), color, t, cv2.LINE_AA)
        elif kind == "pause":
            cv2.line(img, P(-0.25, -0.45), P(-0.25, 0.45), color, t, cv2.LINE_AA)
            cv2.line(img, P(0.25, -0.45), P(0.25, 0.45), color, t, cv2.LINE_AA)

    def status_badge(self, img, level: Optional[int], cx: float, cy: float, r: float, color) -> None:
        cv2.circle(img, (self.X(cx), self.Y(cy)), self.L(r), color, -1, cv2.LINE_AA)
        kind = {GOOD: "check", WARN: "bang", BAD: "up"}.get(level, "dash")
        self.glyph(img, kind, cx, cy, r * 0.55, C_INK)

    def speaker(self, img, x: float, y: float, color, on: bool) -> None:
        pts = np.array([(self.X(x), self.Y(y - 2)), (self.X(x + 3), self.Y(y - 2)), (self.X(x + 7), self.Y(y - 6)), (self.X(x + 7), self.Y(y + 6)), (self.X(x + 3), self.Y(y + 2)), (self.X(x), self.Y(y + 2))])
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
        if on:
            cv2.ellipse(img, (self.X(x + 8), self.Y(y)), (self.L(4), self.L(5)), 0, -60, 60, color, self.L(1.5), cv2.LINE_AA)
        else:
            cv2.line(img, (self.X(x + 9), self.Y(y - 4)), (self.X(x + 14), self.Y(y + 4)), color, self.L(1.5), cv2.LINE_AA)
            cv2.line(img, (self.X(x + 14), self.Y(y - 4)), (self.X(x + 9), self.Y(y + 4)), color, self.L(1.5), cv2.LINE_AA)

    def camera_icon(self, img, x: float, y: float, color) -> None:
        self._rrect(img, self.X(x), self.Y(y - 5), self.X(x + 10), self.Y(y + 5), self.L(2), color, self.L(1.4))
        pts = np.array([(self.X(x + 11), self.Y(y - 1)), (self.X(x + 15), self.Y(y - 4)), (self.X(x + 15), self.Y(y + 4)), (self.X(x + 11), self.Y(y + 1))])
        cv2.polylines(img, [pts], True, color, self.L(1.4), cv2.LINE_AA)

    def place_video(self, canvas, frame):
        x0, y0, x1, y1 = self.X(self.VX0), self.Y(self.VY0), self.X(self.VX1), self.Y(self.VY1)
        vw, vh = x1 - x0, y1 - y0
        fh, fw = frame.shape[:2]
        if self.mirror:
            frame = cv2.flip(frame, 1)
        scale = min(vw / fw, vh / fh) if self.fit == "fit" else max(vw / fw, vh / fh)
        rw, rh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        area = canvas[y0:y1, x0:x1]
        offx, offy = (rw - vw) // 2, (rh - vh) // 2
        src = resized[max(0, offy) : max(0, offy) + vh, max(0, offx) : max(0, offx) + vw]
        dx, dy = max(0, -offx), max(0, -offy)
        if src.shape[0] < vh or src.shape[1] < vw:
            area[:] = C_VIDEO
        area[dy : dy + src.shape[0], dx : dx + src.shape[1]] = src
        self.round_corners(area, self.L(14))

        def to_canvas(nx: float, ny: float) -> tuple[int, int]:
            nx = 1 - nx if self.mirror else nx
            return int(x0 + nx * rw - offx), int(y0 + ny * rh - offy)

        return to_canvas

    def draw_pose(self, canvas, lm, to_canvas, color, min_vis: float, st: HudState) -> None:
        pts = {i: to_canvas(lm[i].x, lm[i].y) for i in (L_EAR, R_EAR, L_SHOULDER, R_SHOULDER) if visibility(lm, i) >= min_vis}
        thick = self.L(3)
        if L_SHOULDER in pts and R_SHOULDER in pts:
            mx = (pts[L_SHOULDER][0] + pts[R_SHOULDER][0]) // 2
            my = (pts[L_SHOULDER][1] + pts[R_SHOULDER][1]) // 2
            self.dashed(canvas, (mx, self.Y(60)), (mx, my), (150, 145, 140), self.L(1.5), self.L(4), self.L(6))
            if st.baseline_ear_y is not None:
                by = to_canvas(0.5, st.baseline_ear_y)[1]
                half = self.L(130)
                self.dashed(canvas, (mx - half, by), (mx + half, by), (125, 120, 115), self.L(1.5), self.L(6), self.L(6))
                cv2.putText(canvas, "baseline", (mx + half + self.L(6), by + self.L(4)), FONT, self._font(11, 1)[0], C_SOFT, 1, cv2.LINE_AA)
                if st.level == BAD and st.issue == "neck" and st.neck_change is not None:
                    label = f"{st.neck_change:.0f}% neck"
                    lx = (mx + half + self.L(6) - self.ox) / self.s + 20
                    ly = (by - self.oy) / self.s + 30
                    tw = self.text_w(label, 12, 2) / self.s
                    self.pill(canvas, label, min(lx + tw / 2, self.VX1 - tw / 2 - 20), ly, 12, C_INK, C_BAD, weight=2, pad=8)
            bob = np.array([(mx, my + self.L(4)), (mx - self.L(9), my - self.L(10)), (mx, my - self.L(16)), (mx + self.L(9), my - self.L(10))])
            cv2.fillPoly(canvas, [bob], color, cv2.LINE_AA)
        for a, b in ((L_EAR, R_EAR), (L_EAR, L_SHOULDER), (R_EAR, R_SHOULDER), (L_SHOULDER, R_SHOULDER)):
            if a in pts and b in pts:
                cv2.line(canvas, pts[a], pts[b], color, thick, cv2.LINE_AA)
        for p in pts.values():
            cv2.circle(canvas, p, self.L(6), C_INK, -1, cv2.LINE_AA)
            cv2.circle(canvas, p, self.L(6), color, self.L(3), cv2.LINE_AA)

    def draw_strip(self, canvas, st: HudState, live_color) -> None:
        for i, alpha in enumerate((0.2, 0.4, 0.6, 0.8)):
            top = self.VY1 - 84 + i * 21
            px0, py0, px1, py1 = self.X(self.VX0), self.Y(top), self.X(self.VX1), self.Y(top + 21)
            roi = canvas[py0:py1, px0:px1]
            canvas[py0:py1, px0:px1] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, C_BG), alpha, 0)
        x0, x1 = self.VX0 + 14, self.VX1 - 14
        totals = [sum(slot) for slot in st.slots]
        desk = sum(totals)
        good = sum(slot[0] for slot in st.slots)
        hours, minutes = divmod(int(desk // 60), 60)
        desk_text = f"{hours} h {minutes:02d} m" if hours else f"{minutes} m"
        right = f"{desk_text} at desk"
        if desk >= 60:
            right += f" {DOT} {100 * good / desk:.0f}% good"
        self.text(canvas, "Last 24 h", x0, self.VY1 - 51, 11, C_TEXT, 2)
        self.text(canvas, right, x1, self.VY1 - 51, 11, C_SOFT, 1, align="right")
        gap = 2
        n = len(st.slots)
        bw = (x1 - x0 - gap * (n - 1)) / n
        bottom = self.VY1 - 28
        for i, slot in enumerate(st.slots):
            bx0 = x0 + i * (bw + gap)
            if i == n - 1 and live_color is not None:
                color, height = live_color, 14
            elif totals[i] < 60:
                color, height = C_LINE, 4
            else:
                color, height = COLOR[int(np.argmax(slot))], 14
            self.box(canvas, bx0, bottom - height, bx0 + bw, bottom, 2, color)
        now = dt.datetime.now()
        for i in (0, 12, 24, 36):
            moment = now - dt.timedelta(minutes=30 * (n - 1 - i))
            label = f"{moment.hour:02d}:{0 if moment.minute < 30 else 30:02d}"
            self.text(canvas, label, x0 + i * (bw + gap), self.VY1 - 12, 10, C_DIM, 1)
        self.text(canvas, "now", x1, self.VY1 - 12, 10, C_TEXT, 1, align="right")

    def tile(self, canvas, x0, y0, x1, y1, label: str, value: str, value_color=C_TEXT, label_right: Optional[str] = None) -> None:
        self.box(canvas, x0, y0, x1, y1, 12, C_TILE)
        self.text(canvas, label, x0 + 14, y0 + 21, 12, C_DIM, 2, max_w=x1 - x0 - 28)
        if label_right:
            self.text(canvas, label_right, x1 - 14, y0 + 21, 12, C_DIM, 2, align="right")
        self.text(canvas, value, x0 + 14, y0 + 61, 34, value_color, 2, max_w=x1 - x0 - 28)

    def footer(self, canvas, st: HudState, x0: float, x1: float, color) -> None:
        y = self.VY1 - 8
        self.speaker(canvas, x0, y - 4, C_CHECK if not st.sound_on else color, st.sound_on)
        w = self.text(canvas, st.sound_note, x0 + 20, y, 12, C_CHECK if not st.sound_on else color, 1) / self.s
        cx = x0 + 20 + w + 16
        self.camera_icon(canvas, cx, y - 4, color)
        self.text(canvas, "Front screen: " + ("alerts" if st.front_screen else "off"), cx + 20, y, 12, color, 1)
        self.text(canvas, "? keys", x1, y, 12, color, 1, align="right")

    def panel_live(self, canvas, st: HudState, eye_mode: bool) -> None:
        x0, x1 = self.PX0 + 10, self.PX1 - 8
        color = self.level_color
        badge_level, label = st.level, LABEL[st.level]
        if st.calibrating_left is not None:
            badge_level, label, color = None, "Hold still", C_EYE
        elif not st.calibrated:
            badge_level, label, color = None, "Set up", C_NEUTRAL
        self.status_badge(canvas, badge_level, x0 + 20, 55, 20, color)
        self.text(canvas, label, x0 + 52, 76, 60, color, 3, max_w=x1 - x0 - 52)
        tip = st.tip
        if st.calibrating_left is not None:
            tip = "Sit upright and hold still"
        elif not st.calibrated:
            tip = "Sit upright, then press C"
        elif st.level is None:
            tip = "Sit in front of the camera"
        self.text(canvas, tip, x0, 108, 19, C_TEXT, 2, max_w=x1 - x0)
        mid = (x0 + x1) / 2
        if eye_mode:
            self.tile(canvas, x0, 134, mid - 5, 218, "EYE BREAKS", str(int(st.today.get("eye_breaks", 0))))
        else:
            self.tile(canvas, x0, 134, mid - 5, 218, "GOOD STREAK", fmt_duration(st.streak_s))
        pct_text = "--" if st.today_pct is None else f"{st.today_pct:.0f}%"
        self.tile(canvas, mid + 5, 134, x1, 218, "TODAY", pct_text)
        bx = x1 - 14 - 7 * 5 - 6 * 3
        for i, (_, pct) in enumerate(st.week):
            height = 6 if pct is None else max(4, 30 * pct / 100)
            bar_color = C_TEXT if i == len(st.week) - 1 else C_MUTED_BAR
            self.box(canvas, bx + i * 8, 202 - height, bx + i * 8 + 5, 202, 2, bar_color)
        ratio = st.sit_s / st.break_s if st.break_s > 0 else 0
        sit_color = C_TEXT if ratio < 0.85 else C_CHECK if ratio < 1 else C_BAD
        self.tile(canvas, x0, 228, x1, 326, "SITTING", fmt_duration(st.sit_s), sit_color, f"BREAK AT {fmt_duration(st.break_s)}")
        self.box(canvas, x0 + 14, 306, x1 - 14, 312, 3, C_TRACK)
        fill = (x1 - 28 - x0) * min(1.0, ratio)
        if fill > 3:
            self.box(canvas, x0 + 14, 306, x0 + 14 + fill, 312, 3, sit_color)
        if self.coach_alpha > 0.01 and self.coach_last is not None:
            px0, py0, px1, py1 = self.X(x0) - 1, self.Y(336) - 1, self.X(x1) + 1, self.Y(494) + 1
            before = canvas[py0:py1, px0:px1].copy()
            self.coach_card(canvas, x0, 336, x1, 494, self.coach_last, self.now, C_TILE, C_TEXT, C_DIM)
            if self.coach_alpha < 0.99:
                canvas[py0:py1, px0:px1] = cv2.addWeighted(canvas[py0:py1, px0:px1], self.coach_alpha, before, 1 - self.coach_alpha, 0)
        mute_label = "Unmute" if st.sound_note == "Muted" else "Mute"
        actions = (("Calibrate", "calibrate"), ("Pause", "pause"), ("History", "history"), (mute_label, "mute"))
        gap = 6
        bw = (x1 - x0 - gap * (len(actions) - 1)) / len(actions)
        for i, (label, action) in enumerate(actions):
            bx = x0 + i * (bw + gap)
            self.compact_button(canvas, bx, 502, bx + bw, 542, label, action)
        self.text(canvas, "? keys", x0 + 2, self.VY1 - 8, 12, C_DIM, 1)
        self.compact_button(canvas, x1 - 110, 551, x1, 577, "Hide window", "hide")

    def panel_slouch(self, canvas, st: HudState) -> None:
        self.box(canvas, self.PX0, self.VY0, self.PX1, self.VY1, 14, C_SLOUCH_PANEL)
        x0, x1 = self.PX0 + 12, self.PX1 - 10
        self.status_badge(canvas, BAD, x0 + 20, 55, 20, C_BAD)
        self.text(canvas, "Slouch", x0 + 52, 76, 60, C_BAD, 3)
        self.text(canvas, "SLOUCHING FOR", x0, 116, 12, C_SLOUCH_SOFT, 2)
        self.text(canvas, fmt_duration(st.slouch_s), x0, 186, 88, (255, 255, 255), 3)
        self.box(canvas, x0, 210, x1, 318, 12, C_BAD)
        self.text(canvas, "DO THIS", x0 + 16, 236, 12, C_INK, 2)
        self.text(canvas, st.tip, x0 + 16, 268, 24, C_INK, 3, max_w=x1 - x0 - 32)
        self.text(canvas, st.sub_tip, x0 + 16, 296, 14, C_INK, 2, max_w=x1 - x0 - 32)
        self.coach_card(canvas, x0, 330, x1, 520, self.coach_issue or st.issue, self.now, bgr("33191A"), (255, 255, 255), C_SLOUCH_SOFT)
        if not st.sound_on:
            note = f"{st.sound_note} {DOT} no chime"
        elif st.chime_next_s is not None:
            note = f"Chime played {DOT} next in {int(st.chime_next_s)} s"
        else:
            note = "Chime after 10 s"
        y = self.VY1 - 8
        self.text(canvas, note, x0, y, 12, C_SLOUCH_SOFT, 1)
        self.text(canvas, "M to unmute" if st.sound_note == "Muted" else "M to mute", x1, y, 12, C_SLOUCH_SOFT, 1, align="right")

    def left_eye(self, canvas, st: HudState) -> None:
        self.box(canvas, self.VX0, self.VY0, self.VX1, self.VY1, 14, C_EYE_BG)
        cx, cy, r = (self.VX0 + self.VX1) / 2, 200, 88
        center = (self.X(cx), self.Y(cy))
        cv2.circle(canvas, center, self.L(r), C_EYE_TRACK, self.L(10), cv2.LINE_AA)
        frac = 0.0 if not st.eye_total else max(0.0, min(1.0, (st.eye_left or 0) / st.eye_total))
        if frac > 0:
            cv2.ellipse(canvas, center, (self.L(r), self.L(r)), -90, 0, 360 * frac, C_EYE, self.L(10), cv2.LINE_AA)
        self.text(canvas, str(math.ceil(st.eye_left or 0)), cx, cy + 22, 72, C_TEXT, 3, align="center")
        self.text(canvas, "seconds", cx, cy + 48, 13, (245, 217, 185), 1, align="center")
        self.text(canvas, "Look far away", cx, cy + 142, 40, C_EYE, 3, align="center")
        self.text(canvas, "Find something 6 m / 20 ft away", cx, cy + 180, 18, C_EYE_SOFT, 1, align="center")
        self.text(canvas, "and let your eyes relax.", cx, cy + 206, 18, C_EYE_SOFT, 1, align="center")

    def left_paused(self, canvas, st: HudState) -> None:
        self.box(canvas, self.VX0, self.VY0, self.VX1, self.VY1, 14, C_PAUSE_BG)
        cx, cy = (self.VX0 + self.VX1) / 2, 210
        cv2.circle(canvas, (self.X(cx), self.Y(cy)), self.L(48), C_PAUSE_RING, self.L(2), cv2.LINE_AA)
        self.glyph(canvas, "pause", cx, cy, 20, C_SOFT)
        self.text(canvas, "Paused", cx, cy + 100, 44, C_SOFT, 3, align="center")
        if st.paused == "locked":
            lines = ("Screen locked. Camera released.", "Resumes when you unlock.")
        elif st.paused == "timed" and st.pause_until:
            lines = (f"Paused until {time.strftime('%H:%M', time.localtime(st.pause_until))}. Camera released.", "Press P to resume now.")
        else:
            lines = ("Camera released.", "Press P to resume.")
        self.text(canvas, lines[0], cx, cy + 140, 18, C_DIM, 1, align="center", max_w=560)
        self.text(canvas, lines[1], cx, cy + 166, 18, C_DIM, 1, align="center")
        self.pill(canvas, f"Away {int(st.away_reset_s)} s+ counts as a break", cx, cy + 208, 13, C_SOFT, C_CHIP, weight=1)

    def left_message(self, canvas, title: str, line: str) -> None:
        self.box(canvas, self.VX0, self.VY0, self.VX1, self.VY1, 14, C_PAUSE_BG)
        cx = (self.VX0 + self.VX1) / 2
        self.text(canvas, title, cx, 290, 26, C_SOFT, 3, align="center")
        self.text(canvas, line, cx, 322, 16, C_DIM, 1, align="center")

    def panel_paused(self, canvas, st: HudState) -> None:
        x0, x1 = self.PX0 + 10, self.PX1 - 8
        self.text(canvas, "SO FAR TODAY", x0, 48, 12, C_DIM, 2)
        pct_text = "--" if st.today_pct is None else f"{st.today_pct:.0f}%"
        w = self.text(canvas, pct_text, x0, 100, 60, pct_color(st.today_pct), 3) / self.s
        self.text(canvas, "good posture", x0 + w + 10, 100, 15, C_DIM, 1)
        mid = (x0 + x1) / 2
        self.tile(canvas, x0, 124, mid - 5, 208, "BREAKS", str(int(st.today.get("breaks", 0))))
        self.tile(canvas, mid + 5, 124, x1, 208, "BEST STREAK", fmt_duration(st.today.get("best_streak_s", 0)))
        for i, (label, key, action) in enumerate((("Resume now", "P", "pause"), ("History", "H", "history"), ("Hide window", "", "hide"))):
            top = self.VY1 - 140 + i * 48
            self.button(canvas, x0, top, x1, top + 40, label, key, action)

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
        for i, (key, desc) in enumerate(KEY_HELP):
            col, row = i // 5, i % 5
            x = 60 + col * 470
            y = 150 + row * 64
            self.box(canvas, x, y - 30, x + 44, y + 10, 8, C_TILE)
            self.text(canvas, key, x + 22, y - 2, 18, C_TEXT, 3, align="center")
            self.text(canvas, desc, x + 62, y - 2, 18, C_SOFT, 1)
        self.text(canvas, "Press ? to close", 60, 540, 14, C_DIM, 1)

    def render(self, frame, landmarks, st: HudState, min_vis: float, now: float) -> np.ndarray:
        canvas = np.empty((self.h, self.w, 3), dtype=np.uint8)
        canvas[:] = C_BG
        self.buttons = []
        dt_s = min(0.5, max(0.0, now - self.now)) if self.now else 0.0
        self.now = now
        target = np.array(COLOR[st.level] if st.calibrated else C_NEUTRAL, dtype=np.float64)
        if self.shown_color is None:
            self.shown_color = target
        else:
            self.shown_color = self.shown_color + (target - self.shown_color) * (1 - math.exp(-dt_s / 0.12))
        self.level_color = tuple(int(c) for c in self.shown_color)
        self.update_coach(st, now)
        target_alpha = 1.0 if self.coach_issue is not None else 0.0
        self.coach_alpha += (target_alpha - self.coach_alpha) * (1 - math.exp(-dt_s / 0.15))
        if st.show_history:
            mode = "history"
        elif st.paused:
            mode = "paused"
        elif not st.camera_ok:
            mode = "nocam"
        elif st.eye_left is not None:
            mode = "eye"
        else:
            mode = "live"
        slouching = mode == "live" and st.level == BAD and st.slouch_s > 0

        if mode == "history":
            self.history_view(canvas, st)
        elif mode == "paused":
            self.left_paused(canvas, st)
            self.panel_paused(canvas, st)
        elif mode == "nocam":
            self.left_message(canvas, "Camera not available", "Reconnecting...")
            self.panel_live(canvas, st, False)
        elif mode == "eye":
            self.left_eye(canvas, st)
            self.panel_live(canvas, st, True)
        else:
            if frame is not None:
                to_canvas = self.place_video(canvas, frame)
                if landmarks is not None:
                    self.draw_pose(canvas, landmarks, to_canvas, self.level_color, min_vis, st)
            else:
                self.box(canvas, self.VX0, self.VY0, self.VX1, self.VY1, 14, C_VIDEO)
            cx = (self.VX0 + self.VX1) / 2
            self.pill(canvas, f"{st.camera_name} {DOT} live", self.VX0 + 14 + self.text_w(f"{st.camera_name} {DOT} live", 12, 2) / self.s / 2 + 12, 44, 12, C_SOFT, C_BG, alpha=0.72)
            if st.calibrating_left is not None:
                self.pill(canvas, f"Hold still  {math.ceil(st.calibrating_left)}", cx, 260, 28, C_INK, C_EYE, weight=3, pad=20)
            elif not st.calibrated:
                self.pill(canvas, "Sit upright, then press C to calibrate", cx, 90, 15, C_TEXT, C_BG, alpha=0.8)
            elif st.level is None:
                self.pill(canvas, "No person detected", cx, 260, 20, C_TEXT, C_BG, alpha=0.8, weight=2, pad=16)
            if st.break_s > 0 and st.sit_s >= st.break_s:
                self.pill(canvas, f"Time to stand up {DOT} sitting {int(st.sit_s // 60)} min", cx, self.VY1 - 108, 16, C_INK, C_CHECK, weight=3, pad=16)
            self.draw_strip(canvas, st, self.level_color if st.level is not None else None)
            if slouching:
                self.panel_slouch(canvas, st)
            else:
                self.panel_live(canvas, st, False)

        if mode in ("live", "eye") and not slouching:
            border_color, border = (C_EYE if mode == "eye" else self.level_color), 3
        elif slouching:
            border_color, border = C_BAD, 6
        else:
            border_color, border = C_LINE, 3
        if slouching and st.pulse and st.slouch_alerting:
            phase = 0.5 + 0.5 * math.sin(now * 2 * math.pi * 1.2)
            glow = tuple(int(c * (0.25 + 0.35 * phase)) for c in C_BAD)
            self.box(canvas, 3, 3, self.W - 3, self.H - 3, 26, glow, 4)
        self.box(canvas, 8 + border / 2, 8 + border / 2, self.W - 8 - border / 2, self.H - 8 - border / 2, 22, border_color, border)

        if st.toast:
            target_x = (self.VX0 + self.VX1) / 2 if mode in ("live", "eye") else self.W / 2
            self.pill(canvas, st.toast, target_x, self.VY1 - 150 if mode == "live" else self.H - 60, 15, C_TEXT, C_BG, alpha=0.85)
        if st.show_help:
            self.help_overlay(canvas)
        return canvas


def make_icon_image(size: int, color, filled: bool, dashed: bool, background: bool = False, level: Optional[float] = None) -> np.ndarray:
    big = size * 8
    img = np.zeros((big, big, 4), dtype=np.uint8)
    if background:
        radius = int(big * 0.22)
        bg = (*C_BG, 255)
        cv2.rectangle(img, (radius, 0), (big - radius, big), bg, -1)
        cv2.rectangle(img, (0, radius), (big, big - radius), bg, -1)
        for cx, cy in ((radius, radius), (big - radius, radius), (radius, big - radius), (big - radius, big - radius)):
            cv2.circle(img, (cx, cy), radius, bg, -1, cv2.LINE_AA)
        inset, span = big * 0.18, big * 0.64
    else:
        inset, span = 0.0, float(big)

    def P(fx, fy):
        return int(inset + fx * span), int(inset + fy * span)

    string_color = (237, 233, 230, 255)
    cv2.line(img, P(0.5, 0.0), P(0.5, 0.36), string_color, max(1, int(span * 0.09)), cv2.LINE_AA)
    diamond = np.array([P(0.5, 0.98), P(0.12, 0.55), P(0.5, 0.36), P(0.88, 0.55)])
    paint = (*color, 255)
    if level is not None:
        mask = np.zeros((big, big), dtype=np.uint8)
        cv2.fillPoly(mask, [diamond], 255, cv2.LINE_AA)
        top, bottom = diamond[:, 1].min(), diamond[:, 1].max()
        cut = int(bottom - (bottom - top) * level)
        fill = np.zeros_like(img)
        fill[:] = paint
        region = mask.copy()
        region[:cut] = 0
        img[region > 0] = fill[region > 0]
        cv2.polylines(img, [diamond], True, paint, max(1, int(span * 0.08)), cv2.LINE_AA)
    elif filled:
        cv2.fillPoly(img, [diamond], paint, cv2.LINE_AA)
    elif dashed:
        pts = list(diamond) + [diamond[0]]
        for a, b in zip(pts, pts[1:]):
            for k in range(0, 10, 2):
                p0 = a + (b - a) * k / 10
                p1 = a + (b - a) * (k + 1) / 10
                cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), paint, max(1, int(span * 0.08)), cv2.LINE_AA)
    else:
        cv2.polylines(img, [diamond], True, paint, max(1, int(span * 0.08)), cv2.LINE_AA)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def make_menubar_icons() -> None:
    MENUBAR_ICONS.mkdir(exist_ok=True)
    grey = bgr("A9B1BD")
    specs = {
        "good": (C_GOOD, True, False),
        "check": (C_CHECK, True, False),
        "slouch": (C_BAD, True, False),
        "paused": (grey, False, False),
        "waiting": (grey, False, True),
    }
    for name, (color, filled, dashed) in specs.items():
        cv2.imwrite(str(MENUBAR_ICONS / f"{name}.png"), make_icon_image(36, color, filled, dashed))
    for step in range(SLOUCH_STEPS + 1):
        cv2.imwrite(str(MENUBAR_ICONS / f"slouch_{step}.png"), make_icon_image(36, C_BAD, False, False, level=step / SLOUCH_STEPS))
    cv2.imwrite(str(MENUBAR_ICONS / "app.png"), make_icon_image(256, C_GOOD, True, False, background=True))


SLOUCH_STEPS = 6

LOGIN_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{label}</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/open</string>
    <string>-g</string>
    <string>{app}</string>
  </array>
  <key>RunAtLoad</key><true/>
</dict>
</plist>
"""


def login_enabled() -> bool:
    return LOGIN_AGENT.exists()


def set_login(enabled: bool) -> bool:
    if enabled:
        if not APP_BUNDLE.exists():
            return False
        LOGIN_AGENT.parent.mkdir(parents=True, exist_ok=True)
        LOGIN_AGENT.write_text(LOGIN_PLIST.format(label=LOGIN_AGENT_ID, app=html_lib.escape(str(APP_BUNDLE))))
        return True
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LOGIN_AGENT_ID}"], capture_output=True)
    LOGIN_AGENT.unlink(missing_ok=True)
    return True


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


SETTINGS_FIELDS = [
    ("alerts", "Alerts and timers", False, [
        ("alerts.slouch_alert_s", "Chime after slouching for (seconds)", "float", 1, 120),
        ("alerts.repeat_s", "Repeat the chime every (seconds)", "float", 10, 900),
        ("alerts.break_after_min", "Stand-up reminder after sitting (minutes)", "float", 5, 240),
        ("alerts.eye_break_min", "Eye break every (minutes, 0 = off)", "float", 0, 120),
        ("alerts.eye_break_s", "Eye break length (seconds)", "float", 5, 120),
        ("alerts.streak_toast_min", "Celebrate a good streak every (minutes, 0 = off)", "float", 0, 240),
        ("alerts.away_reset_s", "Time away that counts as a break (seconds)", "float", 10, 1800),
        ("alerts.notify_on_slouch", "Desktop notification when slouching", "bool"),
        ("alerts.notify_on_break", "Desktop notification for stand-up breaks", "bool"),
    ]),
    ("quiet", "Quiet", False, [
        ("alerts.mute_during_calls", "Mute chimes while the microphone is in use (calls)", "bool"),
        ("alerts.quiet_hours.enabled", "Quiet hours (no chimes)", "bool"),
        ("alerts.quiet_hours.start", "Quiet from", "time"),
        ("alerts.quiet_hours.end", "Quiet until", "time"),
    ]),
    ("gopro", "GoPro front screen", False, [
        ("gopro_screen.enabled", "Light the GoPro front screen when posture needs attention", "bool"),
        ("gopro_screen.show_on", "Turn it on", "choice", [("slouch", "As soon as you slouch"), ("alert", "Only when the chime plays"), ("check", "On Check or Slouch")]),
        ("gopro_screen.on_mode", "Show", "choice", [(3, "Your live view, full screen"), (2, "Your live view"), (1, "Status icons only")]),
        ("gopro_screen.min_on_s", "Keep it on for at least (seconds)", "float", 1, 60),
    ]),
    ("general", "General", False, [
        ("menubar.show_pct", "Show today's % next to the menu-bar icon", "bool"),
        ("alerts.weekly_summary", "Weekly summary notification (Sunday 20:00)", "bool"),
        ("camera.require_external", "Never use the built-in camera automatically", "bool"),
    ]),
    ("sensitivity", "Posture sensitivity", True, [
        ("posture.neck_drop_warn", "Neck drop: Check at (%)", "pct", 2, 60),
        ("posture.neck_drop_bad", "Neck drop: Slouch at (%)", "pct", 5, 80),
        ("posture.lean_in_warn", "Lean-in: Check at (%)", "pct", 2, 80),
        ("posture.lean_in_bad", "Lean-in: Slouch at (%)", "pct", 5, 100),
        ("posture.shoulder_tilt_warn", "Shoulder tilt: Check at (degrees)", "float", 1, 30),
        ("posture.shoulder_tilt_bad", "Shoulder tilt: Slouch at (degrees)", "float", 2, 40),
        ("posture.head_roll_warn", "Head tilt: Check at (degrees)", "float", 2, 40),
        ("posture.head_roll_bad", "Head tilt: Slouch at (degrees)", "float", 4, 60),
        ("posture.status_hold_s", "Hold before the status changes (seconds)", "float", 0, 5),
    ]),
]

SIT_TIPS = [
    ("Ears over shoulders, shoulders over hips.", "This is the line Plumbline checks."),
    ("Back against the chair.", "Keep a small curve in your lower back."),
    ("Feet flat on the floor.", "Knees about level with your hips."),
    ("Elbows near 90 degrees, close to your body.", "Shoulders relaxed, not lifted."),
    ("Top of the screen at or just below eye level.", "About an arm's length away (50-70 cm)."),
    ("Move every 30-45 minutes.", "The best posture is your next one."),
]

SIT_SVG = """
<svg class='sit' viewBox='0 0 380 300' role='img' aria-labelledby='sit-title sit-desc'>
<title id='sit-title'>How to sit</title>
<desc id='sit-desc'>A seated figure moves from a slouched pose, with the head forward and back rounded, to an upright pose with ear, shoulder and hip on one vertical line.</desc>
<line x1='20' y1='272' x2='360' y2='272' stroke='#2C323B' stroke-width='2'/>
<g stroke='#3A414C' stroke-width='8' stroke-linecap='round' fill='none'>
<path d='M96 92 L96 186 L194 186'/>
<path d='M110 186 L110 270 M184 186 L184 270'/>
<path d='M236 156 L352 156 M248 156 L248 270 M340 156 L340 270'/>
<path d='M330 156 L330 140 M318 140 L342 140'/>
</g>
<rect x='324' y='62' width='10' height='78' rx='3' fill='#4A525E'/>
<g class='legs' stroke='#C3CAD3' stroke-width='16' stroke-linecap='round' fill='none'>
<path d='M116 176 L190 176 L196 262 L222 264'/>
</g>
<g class='body'>
<g stroke='#C3CAD3' stroke-width='18' stroke-linecap='round' fill='none'>
<path class='spine' d='M116 176 L118 106'/>
<path d='M120 112 L134 152 L236 148' stroke-width='12'/>
</g>
<g class='head'>
<line x1='119' y1='104' x2='121' y2='92' stroke='#C3CAD3' stroke-width='12' stroke-linecap='round'/>
<circle cx='122' cy='74' r='19' fill='#C3CAD3'/>
<circle class='ear dot' cx='118' cy='76' r='5'/>
</g>
<circle class='shoulder dot' cx='118' cy='108' r='5'/>
</g>
<circle class='hip dot' cx='116' cy='176' r='5'/>
<line class='plumb' x1='116' y1='38' x2='116' y2='186' stroke-width='2' stroke-dasharray='5 6'/>
<path class='bob' d='M116 196 l-7 -10 l7 -5 l7 5 Z'/>
</svg>
"""

SETTINGS_CSS = """
*{box-sizing:border-box}
body{margin:0;background:#0B0D10;color:#F2F4F7;font:15px/1.5 -apple-system,BlinkMacSystemFont,Inter,sans-serif}
a{color:#7CC4FF}
.wrap{max-width:980px;margin:0 auto;padding:32px 24px 120px;display:grid;grid-template-columns:200px minmax(0,1fr);gap:32px}
nav{position:sticky;top:24px;align-self:start;display:flex;flex-direction:column;gap:2px}
nav .brand{font-weight:700;font-size:18px;margin:0 0 14px 10px}
nav a{color:#A3ACB9;text-decoration:none;padding:8px 10px;border-radius:8px;min-height:36px}
nav a:hover,nav a:focus-visible{background:#14171C;color:#F2F4F7;outline:none}
h1{font-size:28px;margin:0 0 4px;letter-spacing:-.01em}
p.lead{color:#A3ACB9;margin:0 0 24px}
section{background:#14171C;border-radius:16px;padding:22px 24px;margin-bottom:18px;scroll-margin-top:24px}
h2{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:#A3ACB9;margin:0 0 14px;font-weight:600}
.row{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:10px 0;border-top:1px solid #23272E}
.row:first-of-type{border-top:0}
label{flex:1;cursor:pointer}
input[type=number],input[type=time],select{background:#0B0D10;color:#F2F4F7;border:1px solid #3A404A;border-radius:8px;padding:8px 10px;font:inherit;min-width:130px;min-height:40px}
input[type=checkbox],input[type=radio]{width:22px;height:22px;accent-color:#3DDC97;cursor:pointer}
input:focus-visible,select:focus-visible,button:focus-visible,summary:focus-visible{outline:2px solid #7CC4FF;outline-offset:2px}
details summary{cursor:pointer;color:#A3ACB9;font-size:13px;letter-spacing:.06em;text-transform:uppercase;font-weight:600;list-style:none;min-height:32px}
details summary::after{content:' +';color:#6B7380}
details[open] summary::after{content:' -'}
details[open] summary{margin-bottom:10px}
.savebar{position:fixed;left:0;right:0;bottom:0;background:rgba(11,13,16,.92);border-top:1px solid #23272E;padding:14px 24px;display:flex;justify-content:center;gap:16px;align-items:center;backdrop-filter:blur(8px)}
button{background:#3DDC97;color:#0B0D10;border:0;border-radius:10px;padding:12px 26px;font:600 15px inherit;cursor:pointer;min-height:44px}
.saved{color:#9FF0C9}
.sit-grid{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:24px;align-items:center}
.stage{background:#0B0D10;border-radius:14px;padding:12px}
svg.sit{width:100%;height:auto;display:block}
.caption{display:flex;justify-content:center;gap:8px;margin-top:6px;font-size:14px;font-weight:600;min-height:22px;position:relative}
.caption span{position:absolute;transition:none}
.cap-bad{color:#FF6B5E}.cap-good{color:#3DDC97}
ol.tips{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:12px}
ol.tips li{display:grid;grid-template-columns:28px 1fr;gap:10px}
ol.tips .n{width:26px;height:26px;border-radius:50%;background:#1E2A24;color:#3DDC97;display:inline-flex;align-items:center;justify-content:center;font-size:13px;font-weight:700}
ol.tips b{display:block;font-weight:600}
ol.tips small{color:#A3ACB9;font-size:13px}
.note{margin:16px 0 0;color:#A3ACB9;font-size:14px}
.dot{fill:#0B0D10;stroke-width:3}
.body{transform-box:view-box;transform-origin:116px 176px;animation:body 7s ease-in-out infinite}
.head{transform-box:view-box;transform-origin:120px 104px;animation:head 7s ease-in-out infinite}
.plumb{animation:line 7s ease-in-out infinite}
.bob,.dot{animation:fill 7s ease-in-out infinite}
.dot{animation-name:ring}
.cap-bad{animation:showbad 7s ease-in-out infinite}
.cap-good{animation:showgood 7s ease-in-out infinite}
@keyframes body{0%,28%{transform:rotate(17deg)}42%,90%{transform:rotate(0)}100%{transform:rotate(17deg)}}
@keyframes head{0%,28%{transform:translate(10px,4px) rotate(14deg)}42%,90%{transform:none}100%{transform:translate(10px,4px) rotate(14deg)}}
@keyframes line{0%,30%{stroke:#FF6B5E}42%,90%{stroke:#3DDC97}100%{stroke:#FF6B5E}}
@keyframes fill{0%,30%{fill:#FF6B5E}42%,90%{fill:#3DDC97}100%{fill:#FF6B5E}}
@keyframes ring{0%,30%{stroke:#FF6B5E}42%,90%{stroke:#3DDC97}100%{stroke:#FF6B5E}}
@keyframes showbad{0%,30%{opacity:1}36%,94%{opacity:0}100%{opacity:1}}
@keyframes showgood{0%,30%{opacity:0}40%,90%{opacity:1}96%,100%{opacity:0}}
@media (prefers-reduced-motion: reduce){
.body,.head,.plumb,.bob,.dot,.cap-bad,.cap-good{animation:none}
.plumb,.dot{stroke:#3DDC97}.bob{fill:#3DDC97}.cap-bad{opacity:0}
}
.week{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px;align-items:end}
.bars{display:flex;gap:10px;align-items:flex-end;height:150px}
.bar{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;gap:6px;height:100%;font-size:12px;color:#A3ACB9}
.bar i{display:block;width:100%;border-radius:6px 6px 2px 2px;min-height:3px}
.bar.today{color:#F2F4F7;font-weight:600}
.facts{margin:0;display:grid;grid-template-columns:auto 1fr;gap:8px 16px}
.facts dt{color:#A3ACB9}.facts dd{margin:0;font-weight:600}
@media (max-width:760px){.wrap{grid-template-columns:1fr}nav{position:static;flex-direction:row;flex-wrap:wrap}nav .brand{width:100%}.sit-grid,.week{grid-template-columns:1fr}}
"""


def get_path(cfg: dict, dotted: str):
    node = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def set_path(cfg: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


class SettingsServer:
    def __init__(self, app: "App"):
        self.app = app
        self.token = secrets.token_urlsafe(18)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/{self.token}/"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def field_html(self, spec) -> str:
        esc = html_lib.escape
        path, label, kind = spec[0], spec[1], spec[2]
        field_id = "f_" + path.replace(".", "_")
        value = get_path(self.app.config, path)
        out = [f"<div class='row'><label for='{field_id}'>{esc(label)}</label>"]
        if kind == "bool":
            out.append(f"<input type='checkbox' id='{field_id}' name='{esc(path)}' value='1'{' checked' if value else ''}>")
        elif kind == "time":
            out.append(f"<input type='time' id='{field_id}' name='{esc(path)}' value='{esc(str(value))}'>")
        elif kind == "choice":
            options = "".join(f"<option value='{esc(str(v))}'{' selected' if str(v) == str(value) else ''}>{esc(text)}</option>" for v, text in spec[3])
            out.append(f"<select id='{field_id}' name='{esc(path)}'>{options}</select>")
        else:
            shown = round(float(value) * 100, 1) if kind == "pct" else value
            out.append(f"<input type='number' id='{field_id}' name='{esc(path)}' value='{esc(str(shown))}' min='{spec[3]}' max='{spec[4]}' step='any'>")
        out.append("</div>")
        return "".join(out)

    def sit_html(self) -> str:
        tips = "".join(f"<li><span class='n'>{i}</span><span><b>{html_lib.escape(t)}</b><small>{html_lib.escape(s)}</small></span></li>" for i, (t, s) in enumerate(SIT_TIPS, 1))
        return (
            "<section id='sit' aria-labelledby='sit-h'><h2 id='sit-h'>How to sit</h2><div class='sit-grid'>"
            f"<div class='stage'>{SIT_SVG}<div class='caption' aria-hidden='true'><span class='cap-bad'>Slouched: head forward, back rounded</span>"
            "<span class='cap-good'>Upright: ear, shoulder and hip in one line</span></div></div>"
            f"<ol class='tips'>{tips}</ol></div>"
            "<p class='note'>Sit like this, then press <b>Calibrate now</b> in the menu (or C on the mini screen). Plumbline measures against that posture.</p></section>"
        )

    def week_html(self) -> str:
        history = self.app.history
        bars = []
        days = history.last_days(7)
        for i, (day, pct) in enumerate(days):
            name = "Today" if i == len(days) - 1 else day.strftime("%a")
            if pct is None:
                bar = "<i style='height:3px;background:#2C323B'></i>"
                label = "-"
            else:
                color = "#3DDC97" if pct >= 80 else "#FFB547" if pct >= 60 else "#FF6B5E"
                bar = f"<i style='height:{max(3, pct):.0f}%;background:{color}'></i>"
                label = f"{pct:.0f}%"
            today_cls = " today" if i == len(days) - 1 else ""
            bars.append(f"<div class='bar{today_cls}'><span>{label}</span>{bar}<span>{name}</span></div>")
        summary = history.week_summary()
        if summary:
            facts = "".join(
                f"<dt>{html_lib.escape(k)}</dt><dd>{html_lib.escape(v)}</dd>" for k, v in (line.split(": ", 1) for line in summary.split("\n"))
            )
            facts_html = f"<dl class='facts'>{facts}</dl>"
        else:
            facts_html = "<p class='note'>Not enough posture data yet. Check back after a day at your desk.</p>"
        return (
            "<section id='week' aria-labelledby='week-h'><h2 id='week-h'>This week</h2><div class='week'>"
            f"<div class='bars' role='img' aria-label='Good posture per day, last 7 days'>{''.join(bars)}</div>{facts_html}</div></section>"
        )

    def camera_html(self) -> str:
        esc = html_lib.escape
        cam = self.app.config["camera"]
        auto = bool(cam["auto_select"])
        rows = [
            "<div class='row'><label for='cam_auto'>Auto (prefer the GoPro)</label>"
            f"<input type='radio' id='cam_auto' name='camera.choice' value='auto'{' checked' if auto else ''}></div>"
        ]
        for index, name in sorted(self.app.cameras.items()):
            in_use = " - in use" if index == self.app.camera_index else ""
            checked = " checked" if not auto and cam["index"] == index else ""
            rows.append(
                f"<div class='row'><label for='cam_{index}'>{esc(name)}{esc(in_use)}</label>"
                f"<input type='radio' id='cam_{index}' name='camera.choice' value='{index}'{checked}></div>"
            )
        login = (
            "<div class='row'><label for='f_login'>Start Plumbline at login</label>"
            f"<input type='checkbox' id='f_login' name='login' value='1'{' checked' if login_enabled() else ''}></div>"
            if APP_BUNDLE.exists()
            else ""
        )
        return f"<section id='camera' aria-labelledby='camera-h'><h2 id='camera-h'>Camera</h2>{''.join(rows)}{login}</section>"

    def render(self, saved: bool) -> bytes:
        esc = html_lib.escape
        nav = [("sit", "How to sit"), ("week", "This week"), ("camera", "Camera")] + [(key, title) for key, title, _, _ in SETTINGS_FIELDS]
        parts = [
            "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Plumbline</title><style>{SETTINGS_CSS}</style></head><body><div class='wrap'>"
            "<nav aria-label='Sections'><div class='brand'>Plumbline</div>"
            + "".join(f"<a href='#{key}'>{esc(title)}</a>" for key, title in nav)
            + "</nav><main><h1>Plumbline</h1><p class='lead'>Settings are saved on this Mac only and apply right away.</p>"
        ]
        parts.append(self.sit_html())
        parts.append(self.week_html())
        parts.append("<form method='post'>")
        parts.append(self.camera_html())
        for key, title, collapsed, fields_ in SETTINGS_FIELDS:
            rows = "".join(self.field_html(spec) for spec in fields_)
            if collapsed:
                parts.append(f"<section id='{key}'><details><summary>{esc(title)}</summary>{rows}</details></section>")
            else:
                parts.append(f"<section id='{key}' aria-labelledby='{key}-h'><h2 id='{key}-h'>{esc(title)}</h2>{rows}</section>")
        status = "<span class='saved' role='status'>Saved</span>" if saved else "<span role='status'></span>"
        parts.append(f"<div class='savebar'>{status}<button type='submit'>Save settings</button></div></form></main></div></body></html>")
        return "".join(parts).encode()

    def apply(self, form: dict) -> None:
        cfg = self.app.config
        for _, _, _, fields_ in SETTINGS_FIELDS:
            for spec in fields_:
                path, kind = spec[0], spec[2]
                raw = form.get(path, [None])[0]
                if kind == "bool":
                    set_path(cfg, path, raw == "1")
                    continue
                if raw is None:
                    continue
                if kind == "time":
                    if parse_clock(raw):
                        set_path(cfg, path, raw)
                elif kind == "choice":
                    allowed = {str(v): v for v, _ in spec[3]}
                    if raw in allowed:
                        set_path(cfg, path, allowed[raw])
                else:
                    try:
                        number = float(raw)
                    except ValueError:
                        continue
                    if not math.isfinite(number):
                        continue
                    number = max(spec[3], min(spec[4], number))
                    set_path(cfg, path, number / 100 if kind == "pct" else number)
        cam = cfg["camera"]
        choice = form.get("camera.choice", [None])[0]
        before = (cam["auto_select"], cam["index"])
        if choice == "auto":
            cam["auto_select"] = True
        elif choice is not None and choice.isdigit() and int(choice) in self.app.cameras:
            cam["auto_select"], cam["index"] = False, int(choice)
        if (cam["auto_select"], cam["index"]) != before:
            self.app.switch_requested = True
        if APP_BUNDLE.exists():
            wanted = form.get("login", [None])[0] == "1"
            if wanted != login_enabled():
                set_login(wanted)
        self.app.status.hold_s = float(cfg["posture"]["status_hold_s"])
        self.app.persist()

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _allowed(self) -> bool:
                return self.headers.get("Host") == f"127.0.0.1:{server.port}" and self.path.split("?")[0] == f"/{server.token}/"

            def do_GET(self) -> None:
                if not self._allowed():
                    self.send_error(404)
                    return
                body = server.render("saved=1" in self.path)
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; img-src data:; form-action 'self'")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if not self._allowed():
                    self.send_error(404)
                    return
                origin = self.headers.get("Origin")
                if origin and origin != f"http://127.0.0.1:{server.port}":
                    self.send_error(403)
                    return
                length = int(self.headers.get("Content-Length") or 0)
                if length > 65536:
                    self.send_error(413)
                    return
                server.apply(parse_qs(self.rfile.read(length).decode("utf-8", "replace")))
                self.send_response(303)
                self.send_header("Location", f"/{server.token}/?saved=1")
                self.end_headers()

        return Handler


def open_url(url: str) -> None:
    opener = "open" if SYSTEM == "Darwin" else "xdg-open" if SYSTEM == "Linux" else None
    if opener:
        subprocess.Popen([opener, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def next_morning(hour: int = 6) -> float:
    tomorrow = dt.date.today() + dt.timedelta(days=1)
    return dt.datetime.combine(tomorrow, dt.time(hour, 0)).timestamp()


class App:
    def __init__(self, config: dict, config_path: Path, max_scan: int):
        self.config = config
        self.config_path = config_path
        self.max_scan = max_scan
        cam, disp, proc = config["camera"], config["display"], config["processing"]
        self.view = config["posture"]["view"]
        self.min_vis = proc["min_visibility"]
        self.pose = PoseDetector(proc["model"], proc["inference_width"])
        self.smoother = MetricSmoother(proc["smoothing"])
        self.status = StatusFilter(config["posture"]["status_hold_s"])
        self.history = History(HISTORY_PATH)
        self.session = Session(config["alerts"], self.history)
        self.alerter = Alerter(config["alerts"])
        self.hud = Hud(disp["width"], disp["height"], cam["mirror"], disp["video_fit"])
        self.lock_probe = ScreenLockProbe()
        self.gopro = GoProScreen(config["gopro_screen"])
        self.inbox = CommandInbox(COMMAND_PATH)
        try:
            self.settings: Optional[SettingsServer] = SettingsServer(self)
        except OSError as exc:
            print(f"[settings] server failed: {exc}", file=sys.stderr)
            self.settings = None
        self.menubar: Optional[subprocess.Popen] = None
        self._menubar_restarts = 0
        self._last_menubar_check = 0.0
        self.fullscreen = bool(disp["fullscreen"])
        self.mini_display: Optional[Display] = None
        self.grabber: Optional[FrameGrabber] = None
        self.camera_index: Optional[int] = None
        self.cameras: dict[int, str] = {}
        self.calib_until: Optional[float] = None
        self.calib_samples: list[Metrics] = []
        self.toast: Optional[str] = None
        self.toast_until = 0.0
        self.fps = 0.0
        self.paused: Optional[str] = None
        self.pause_until: Optional[float] = None
        self._pause_wall = 0.0
        self.show_history = False
        self.show_help = False
        self.eye_until: Optional[float] = None
        self._streak_milestone = 0.0
        self.window_visible = True
        self.window_open = False
        self.quit_requested = False
        self.switch_requested = False
        self._last_state = 0.0
        self._last_weekly_check = 0.0
        self.assessment = Assessment(GOOD, "", [])
        self.level: Optional[int] = None
        self._styled = False
        self._nswindow = None
        self.render_scale = 1
        self._last_scale_check = 0.0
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
            self.menubar = subprocess.Popen([sys.executable, str(ROOT / "menubar.py"), "--parent", str(os.getpid())])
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
        if event == cv2.EVENT_MOUSEMOVE:
            self.hud.hover = self.hud.to_design(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            action = self.hud.button_at(x, y)
            if action:
                self.clicks.append(action)

    def handle_click(self, action: str) -> None:
        if action == "calibrate":
            self.start_calibration()
        elif action == "pause":
            self.toggle_pause()
        elif action == "history":
            self.show_history = not self.show_history
        elif action == "mute":
            self.toggle_mute()
        elif action == "hide":
            self.hide_window()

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
            self.grabber = None

    def open_camera(self, index: int) -> bool:
        self.release_camera()
        cam = self.config["camera"]
        self.camera_index = index
        self.grabber = FrameGrabber(index, cam["width"], cam["height"])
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

    def setup_window(self) -> None:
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
        self.calib_until = time.monotonic() + float(self.config["calibration"]["seconds"])

    def finish_calibration(self) -> None:
        self.calib_until = None
        required = ("side_angle",) if self.view == "side" else ("neck_ratio", "shoulder_width", "shoulder_tilt")
        baseline = median_metrics(self.calib_samples)
        if len(self.calib_samples) < 8 or any(k not in baseline for k in required):
            self.show_toast("Calibration failed - stay in view", 3.5)
            return
        baseline["calibrated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.config["calibration"]["baselines"][self.view] = baseline
        self.persist()
        self.smoother.state = None
        self.alerter.chime("break")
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
            self.show_history = not self.show_history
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
        elif name == "settings" and self.settings:
            section = str(cmd.get("section", ""))
            open_url(self.settings.url + (f"#{section}" if section.isalnum() else ""))
        elif name == "weekly":
            self.send_weekly(force=True)

    def handle_key(self, key: int) -> bool:
        if key in (-1, 255):
            return True
        ch = chr(key & 0xFF).lower()
        now = time.monotonic()
        if ch == "q" or key == 27:
            return False
        if ch == "?" or ch == "/":
            self.show_help = not self.show_help
        elif ch == "p":
            self.toggle_pause()
        elif ch == "h":
            self.show_history = not self.show_history
        elif ch == "m":
            self.toggle_mute()
        elif ch == "g":
            self.toggle_gopro()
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

    def window_closed(self) -> bool:
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def camera_gone(self) -> bool:
        cam = self.config["camera"]
        self.cameras = camera_names() or self.cameras
        return bool(cam["require_external"] or not cam["auto_select"]) and resolve_camera(cam, self.max_scan, self.cameras) is None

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
        if self.session.take_slouch_alert(now):
            self.history.bump("slouch_alerts")
            self.alerter.chime("slouch")
            if alerts["notify_on_slouch"]:
                self.alerter.notify(APP_NAME, f"Slouching: {reason}")
        if self.session.take_break_alert(now):
            self.alerter.chime("break")
            if alerts["notify_on_break"]:
                minutes = int(self.session.sitting_seconds(now) // 60)
                self.alerter.notify(APP_NAME, f"You've been sitting {minutes} min - stand up and stretch")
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
            "noperson": "No person",
            "good": "Good",
            "check": "Check",
            "slouch": "Slouch",
        }
        tip = self.current_tip() if status in ("good", "check", "slouch") else ""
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
            "slouch_alert_s": float(self.config["alerts"]["slouch_alert_s"]),
            "muted": self.alerter.muted,
            "silence": self.alerter.silence_reason(),
            "gopro_screen": self.gopro.enabled,
            "auto_camera": bool(cam["auto_select"]),
            "camera_index": self.camera_index,
            "cameras": {str(i): n for i, n in self.cameras.items()},
            "paused": self.paused,
            "pause_until": self.pause_until,
            "window_visible": self.window_visible,
            "login": login_enabled(),
            "login_available": APP_BUNDLE.exists(),
            "settings": bool(self.settings),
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

    def current_tip(self) -> str:
        shown = self.shown_reason.get(self.level)
        return shown.reason if shown is not None else self.assessment.reason

    def build_hud_state(self, now: float, camera_ok: bool) -> HudState:
        alerts = self.config["alerts"]
        today = self.history.today()
        yesterday = self.history.day_record(dt.date.today() - dt.timedelta(days=1))
        silence = self.alerter.silence_reason()
        baseline = self.baseline or {}
        return HudState(
            level=self.level,
            tip=self.current_tip(),
            sub_tip=self.shown_reason.get(self.level, self.assessment).sub_tip,
            issue=self.shown_reason.get(self.level, self.assessment).issue,
            neck_change=self.assessment.neck_change,
            slouch_s=self.session.slouch_seconds(now),
            slouch_alerting=self.session.slouch_alerting(now),
            streak_s=self.session.streak_seconds(now),
            today_pct=History.good_percent(today),
            yesterday_pct=History.good_percent(yesterday),
            week=self.history.last_days(7),
            today=today,
            top_issue=self.history.top_issue(1),
            slots=self.history.last_slots(48),
            sit_s=self.session.sitting_seconds(now),
            break_s=alerts["break_after_min"] * 60,
            sound_note=silence or "Sound on",
            sound_on=silence is None,
            front_screen=self.gopro.enabled,
            calibrated=self.baseline is not None,
            calibrating_left=None if self.calib_until is None else max(0.0, self.calib_until - now),
            toast=self.toast,
            camera_name=self.cameras.get(self.camera_index, f"Camera {self.camera_index}") if self.camera_index is not None else "Camera",
            camera_ok=camera_ok,
            paused=self.paused,
            pause_until=self.pause_until,
            eye_left=None if self.eye_until is None else max(0.0, self.eye_until - now),
            eye_total=float(alerts["eye_break_s"]),
            show_history=self.show_history,
            show_help=self.show_help,
            baseline_ear_y=baseline.get("ear_y"),
            chime_next_s=self.session.next_slouch_chime(now),
            pulse=bool(alerts["border_pulse"]),
            away_reset_s=float(alerts["away_reset_s"]),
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
                if camera_ok and fid != last_fid:
                    last_fid = fid
                    last_frame_seen = loop_start
                    frame = latest
                    detection = self.pose.detect(frame)
                    raw_metrics = None
                    landmarks = None
                    if detection is not None:
                        landmarks, iw, ih = detection
                        raw_metrics = compute_metrics(landmarks, iw, ih, self.view, self.min_vis)
                    if self.calib_until is not None and raw_metrics is not None:
                        self.calib_samples.append(raw_metrics)
                    metrics = self.smoother.update(raw_metrics)
                    if metrics is None:
                        self.level = self.status.update(None, loop_start)
                    else:
                        self.assessment = assess(metrics, self.baseline, self.config["posture"], self.view)
                        self.shown_reason[self.assessment.level] = self.assessment
                        self.level = self.status.update(self.assessment.level, loop_start)
                    fps_n += 1
            if self.paused:
                self.level, landmarks = None, None
                last_frame_seen = loop_start
            elif not camera_ok:
                self.level = self.status.update(None, loop_start)
                landmarks = None
                stalled = loop_start - last_frame_seen
                if stalled > 6.0 and loop_start - last_gone_check > 5.0:
                    last_gone_check = loop_start
                    if self.camera_gone():
                        result = "lost"
                        break
                if stalled > 8.0 and loop_start - last_reopen > 8.0 and self.camera_index is not None:
                    last_reopen = loop_start
                    self.open_camera(self.camera_index)

            now = time.monotonic()
            if self.calib_until is not None and now >= self.calib_until:
                self.finish_calibration()
            if now - fps_t >= 1.0:
                self.fps = fps_n / (now - fps_t)
                fps_t, fps_n = now, 0

            if not self.paused:
                issue = self.assessment.issue if self.level in (WARN, BAD) else None
                self.session.update(now, self.level, issue)
                self.run_alerts(now, self.assessment.reason)
            self.gopro.set_wanted(not self.paused and self.front_screen_wanted(now, self.level), now)
            self.history.save()
            self.publish_state(now, camera_ok)
            self.check_weekly(now)
            self.watch_menubar(now)

            if self.toast and now > self.toast_until:
                self.toast = None
            budget = 0.5 if self.paused else target_dt
            if self.window_open:
                state = self.build_hud_state(now, camera_ok)
                cv2.imshow(WINDOW, self.hud.render(frame if camera_ok else None, landmarks, state, self.min_vis, now))
                if not self._styled:
                    self.style_window()
                elif now - self._last_scale_check > 2.0:
                    self._last_scale_check = now
                    self.match_screen_scale()
                wait_ms = max(1, int((budget - (time.monotonic() - loop_start)) * 1000))
                if not self.handle_key(cv2.waitKey(wait_ms)):
                    result = "quit"
                    break
                while self.clicks:
                    self.handle_click(self.clicks.pop(0))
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
        self.gopro.close()
        self.release_camera()
        self.history.save(force=True)
        self.pose.close()
        self.close_window()
        if self.settings:
            self.settings.close()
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
    p = argparse.ArgumentParser(description="Local real-time sitting posture monitor (MediaPipe Pose + OpenCV).")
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
    p.add_argument("--fps", type=int, help="processing frame rate cap (default 15)")
    p.add_argument("--model", choices=["lite", "full"], help="pose model: lite = fastest, full = more accurate")
    p.add_argument("--mute", action="store_true", help="start muted")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror the preview")
    p.add_argument("--alert-seconds", type=float, help="seconds of continuous slouching before the chime")
    p.add_argument("--break-minutes", type=float, help="minutes of continuous sitting before the stand-up reminder")
    p.add_argument("--max-scan", type=int, help="highest camera index to probe (exclusive)")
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
    app = App(config, config_path, max_scan)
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


if __name__ == "__main__":
    main()
