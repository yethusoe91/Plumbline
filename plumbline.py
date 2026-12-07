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
import shutil
import signal
import html as html_lib
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

APP_NAME = "Plumbline"
WINDOW = "Plumbline"
SYSTEM = platform.system()
FROZEN = bool(getattr(sys, "frozen", False))
ROOT = Path(__file__).resolve().parent


def data_home() -> Path:
    override = os.environ.get("PLUMBLINE_HOME")
    if override:
        return Path(override).expanduser()
    if not FROZEN:
        return ROOT
    if SYSTEM == "Darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if SYSTEM == "Windows":
        return Path(os.environ.get("APPDATA", str(Path.home()))) / APP_NAME
    return Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "plumbline"


def app_bundle() -> Path:
    exe = Path(sys.executable).resolve()
    if FROZEN and len(exe.parents) > 2 and exe.parents[2].suffix == ".app":
        return exe.parents[2]
    return Path.home() / "Applications" / "Plumbline.app"


DATA = data_home()
DATA.mkdir(parents=True, exist_ok=True)
BUNDLED_MODELS_DIR = ROOT / "models"
MODELS_DIR = DATA / "models"
SOUNDS_DIR = DATA / "sounds"
DEFAULT_CONFIG_PATH = DATA / "config.json"
HISTORY_PATH = DATA / "history.json"
LOCK_PATH = DATA / ".plumbline.lock"
STATE_PATH = DATA / ".state.json"
COMMAND_PATH = DATA / ".commands.jsonl"
MENUBAR_ICONS = DATA / "menubar_icons"
APP_BUNDLE = app_bundle()
LOGIN_AGENT_ID = "com.plumbline.login"
LOGIN_AGENT = Path.home() / "Library" / "LaunchAgents" / f"{LOGIN_AGENT_ID}.plist"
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
        "ignore_words": ["facetime", "built-in"],
        "poll_s": 5,
        "width": None,
        "height": None,
        "mirror": True,
        "max_scan": 6,
    },
    "display": {"width": 1024, "height": 600, "x": None, "y": None, "fullscreen": False, "video_fit": "fill", "camera_view": "figure", "auto_place": True, "auto_fullscreen": True},
    "processing": {"fps": 10, "inference_width": 640, "model": "lite", "smoothing": 0.35, "min_visibility": 0.5},
    "posture": {
        "view": "front",
        "status_hold_s": 1.2,
        "sensitivity": "normal",
        "look_down_warn": 0.08,
        "look_down_bad": 0.14,
        "neck_drop_warn": 0.12,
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
        "sound": "bubbles",
        "slouch_alert_s": 30,
        "slouch_grace_s": 2.0,
        "repeat_s": 60,
        "border_pulse": True,
        "notify_on_slouch": False,
        "notify_on_break": True,
        "break_after_min": 30,
        "break_repeat_min": 5,
        "away_reset_s": 90,
        "auto_pause_on_lock": True,
        "eye_break_min": 20,
        "still_min": 25,
        "fade": True,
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
            config = deep_merge(DEFAULT_CONFIG, json.load(fh))
        words = config["camera"]["ignore_words"]
        config["camera"]["ignore_words"] = [w for w in words if w not in ("iphone", "desk view")]
        return config
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[config] could not read {path}: {exc}; using defaults", file=sys.stderr)
        return copy.deepcopy(DEFAULT_CONFIG)


def save_config(path: Path, config: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w") as fh:
        json.dump(config, fh, indent=2)
        fh.write("\n")
    tmp.replace(path)


def fmt_minutes(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60} h {minutes % 60:02d} m" if minutes >= 60 else f"{minutes} m"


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


GOPRO_SEARCH_S = 30.0
GOPRO_RETRY_S = 5.0
GOPRO_JOIN_S = 3.0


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
        self._searched = -GOPRO_SEARCH_S
        self._gen = 0
        self._io = threading.Lock()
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
        if self._host is None and self.cfg["host"]:
            self._host = self.cfg["host"]
        if self._host is None:
            if time.monotonic() - self._searched < GOPRO_SEARCH_S:
                return None
            self._searched = time.monotonic()
            self._host = find_gopro_host()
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
                gen = self._gen
            if not self.enabled or want is None or want == self._applied:
                continue
            if self._original is None:
                state = self._request("/gopro/camera/state")
                if state is None:
                    self._idle(GOPRO_RETRY_S)
                    continue
                self._original = int(state.get("settings", {}).get(str(GOPRO_FRONT_LCD_SETTING), self.cfg["on_mode"]))
            self._configure()
            mode = self.cfg["on_mode"] if want else self.cfg["off_mode"]
            with self._io:
                if gen != self._gen or not self.enabled:
                    continue
                ok = self._apply(int(mode))
            with self._cond:
                if gen == self._gen:
                    self._applied = want if ok else None
            if not ok:
                self._idle(GOPRO_RETRY_S)

    def _idle(self, seconds: float) -> None:
        with self._cond:
            want = self._want
            self._cond.wait_for(lambda: self._stopping or self._want != want, timeout=seconds)

    def restore(self) -> None:
        with self._cond:
            self._gen += 1
            self._want = None
            self._applied = None
            self._cond.notify()
        if self.cfg["restore_on_exit"] and self._original is not None:
            with self._io:
                self._apply(self._original)

    def close(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify()
        if self._thread is not None:
            self._thread.join(GOPRO_JOIN_S)
        self.restore()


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


def open_capture(index: int, width: Optional[int], height: Optional[int], fps: Optional[int] = None) -> Optional[cv2.VideoCapture]:
    cap = cv2.VideoCapture(index, capture_backend())
    if not cap.isOpened():
        cap.release()
        return None
    width, height = (width, height) if width and height else CAPTURE_SIZE
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps:
        cap.set(cv2.CAP_PROP_FPS, fps)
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
PHONE_CAMERA_WORDS = ("iphone", "continuity")
SKIP_CAMERA_WORDS = ("desk view",)


def camera_label(name: str) -> str:
    lowered = name.lower()
    if any(w in lowered for w in PHONE_CAMERA_WORDS):
        return "iPhone"
    if "facetime" in lowered:
        return "FaceTime"
    return name.split()[0] if name.split() else name


def camera_rank(name: str) -> int:
    lowered = name.lower()
    if any(w in lowered for w in PREFERRED_CAMERA_WORDS):
        return 0
    if any(w in lowered for w in PHONE_CAMERA_WORDS):
        return 1
    return 2


CAMERA_UIDS: dict[int, str] = {}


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
    devices.sort()
    CAMERA_UIDS.clear()
    CAMERA_UIDS.update({i: uid for i, (uid, _) in enumerate(devices)})
    return {i: n for i, (_, n) in enumerate(devices)}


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
    usable = {i: n for i, n in names.items() if not any(w in n.lower() for w in SKIP_CAMERA_WORDS)}
    external = {i: n for i, n in usable.items() if not is_builtin_camera(n, cam["ignore_words"])}
    pool = external or (usable if cam["auto_select"] or not cam["require_external"] else {})
    if not pool:
        return None
    return min(pool, key=lambda i: (camera_rank(pool[i]), i))


def pick_camera(cameras: list[CameraInfo], names: dict[int, str]) -> Optional[int]:
    live = [c for c in cameras if not c.black] or cameras
    if not live:
        return None
    preferred = [c for c in live if any(w in names.get(c.index, "").lower() for w in PREFERRED_CAMERA_WORDS)]
    if preferred:
        return preferred[0].index
    return max(live, key=lambda c: c.index).index


class FrameGrabber:
    def __init__(self, index: int, width: Optional[int], height: Optional[int], fps: Optional[int] = None):
        self.index = index
        self._size = (width, height, fps)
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
        period = 1.0 / self._size[2] if self._size[2] else 0.0
        next_at = time.monotonic()
        try:
            while self._running:
                wait = next_at - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                next_at = max(next_at + period, time.monotonic() - period)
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

    def wait(self, timeout: float) -> None:
        self._thread.join(timeout)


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
    bundled = BUNDLED_MODELS_DIR / Path(url).name
    if bundled.exists() and bundled.stat().st_size > 0:
        return bundled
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
        nearest = max(result.pose_landmarks, key=pose_score)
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
    head_pitch: Optional[float] = None


def visibility(lm, i: int) -> float:
    value = getattr(lm[i], "visibility", None)
    return 1.0 if value is None else float(value)


def point(lm, i: int, w: int, h: int) -> np.ndarray:
    return np.array([lm[i].x * w, lm[i].y * h], dtype=np.float64)


def line_angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.atan2(a[1] - b[1], abs(a[0] - b[0]) + 1e-6))


KEY_POINTS = (NOSE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER)
FRAME_MARGIN = 0.02
EDGE_TIP = "Shoulders near the edge. Tilt the screen down a little."
EDGE_Y = 0.92
EDGE_RELEASE = 0.04
LOST_GRACE_S = 2.0
MIN_SHOULDER_TO_EAR = 1.4
SHOULDER_JUMP = 0.12
EAR_STILL = 0.06
GUESS_WIDTH = 0.85
TURNED_WIDTH = 0.6
STILL_MOVE = 0.04
TICK_MIN = 5
RIBBON_MIN_TICKS = 24
BENT_ISSUES = ("neck", "phone", "forward_head")
FADE_DAYS = 3
FADE_PCT = 80.0
FADE_FACTOR = 2.0
RELEASE = 0.8
CALIB_MIN_SAMPLES = 8
CALIB_MAX_S = 10.0
CALIB_MAX_SPREAD = 0.03


def in_frame(lm, i: int) -> bool:
    p = lm[i]
    return -FRAME_MARGIN <= p.x <= 1 + FRAME_MARGIN and -FRAME_MARGIN <= p.y <= 1 - FRAME_MARGIN


def pose_score(lm) -> float:
    return sum(visibility(lm, i) for i in KEY_POINTS if in_frame(lm, i))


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
PHONE_ALERT_FACTOR = 0.5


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


def _note(kind: str, freq: float, rate: int) -> np.ndarray:
    if kind == "boop":
        t = np.arange(int(rate * 0.22)) / rate
        f = freq * (1 + 0.55 * np.minimum(t / 0.07, 1.0))
        phase = 2 * np.pi * np.cumsum(f) / rate
        env = np.minimum(1.0, t / 0.004) * np.exp(-t * 16)
        return (np.sin(phase) + 0.12 * np.sin(2 * phase)) * env
    if kind == "bell":
        t = np.arange(int(rate * 1.1)) / rate
        attack = np.minimum(1.0, t / 0.003)
        out = np.zeros_like(t)
        for ratio, amp, decay in ((1.0, 1.0, 4.0), (2.0, 0.28, 7.0), (3.0, 0.12, 9.0), (4.2, 0.06, 14.0)):
            out += amp * np.sin(2 * np.pi * freq * ratio * t) * np.exp(-t * decay)
        return out * attack * (1 + 0.04 * np.sin(2 * np.pi * 5 * t))
    t = np.arange(int(rate * 0.9)) / rate
    env = np.exp(-t * 5.5) * np.minimum(1.0, t / 0.012)
    return (np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(4 * np.pi * freq * t)) * env


SOUND_STYLES = {
    "bubbles": ("Bubbles", "boop", {
        "slouch": [(0.0, 784.0), (0.13, 1046.5)],
        "break": [(0.0, 784.0), (0.12, 988.0), (0.24, 1175.0), (0.36, 1568.0)],
        "eye": [(0.0, 1318.5), (0.09, 1568.0), (0.18, 2093.0)],
    }),
    "music_box": ("Music box", "bell", {
        "slouch": [(0.0, 1568.0), (0.16, 1318.5)],
        "break": [(0.0, 1046.5), (0.15, 1318.5), (0.30, 1568.0), (0.45, 2093.0)],
        "eye": [(0.0, 1318.5), (0.12, 1568.0), (0.24, 2093.0)],
    }),
    "classic": ("Classic", "chime", {
        "slouch": [(0.0, 659.25), (0.22, 523.25)],
        "break": [(0.0, 523.25), (0.22, 659.25), (0.44, 783.99)],
        "eye": [(0.0, 783.99), (0.22, 1046.5)],
    }),
}
SOUND_VERSION = 2


def synth_sound(path: Path, style: str, kind: str, volume: float = 0.24, rate: int = 44100) -> None:
    _, voice, kinds = SOUND_STYLES[style]
    notes = [(int(rate * start), _note(voice, freq, rate)) for start, freq in kinds[kind]]
    total = np.zeros(max(start + len(tone) for start, tone in notes))
    for start, tone in notes:
        total[start : start + len(tone)] += tone
    fade = min(len(total), int(rate * 0.02))
    total[-fade:] *= np.linspace(1, 0, fade)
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
    def __init__(self, alerts: dict):
        self.cfg = alerts
        self.calls = CallDetector()
        self.sound_path(self.style, "slouch")

    @property
    def style(self) -> str:
        style = self.cfg.get("sound", "bubbles")
        return style if style in SOUND_STYLES else "bubbles"

    @staticmethod
    def sound_path(style: str, kind: str) -> Path:
        path = SOUNDS_DIR / f"v{SOUND_VERSION}_{style}_{kind}.wav"
        if not path.exists():
            synth_sound(path, style, kind)
        return path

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

    def chime(self, kind: str, force: bool = False) -> None:
        if self.silence_reason() and not force:
            return
        try:
            path = str(self.sound_path(self.style, kind))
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


def fill_solid(img: np.ndarray, color) -> None:
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), color, -1)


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
C_FIG_BG = bgr("0E1116")
C_FIG_GRID = bgr("1A1F26")
PEEK_S = 8.0
INPUT_SLICE_MS = 15
CALM_FRAME_S = 0.18
LIVELY_AFTER_INPUT_S = 2.0
CAPTURE_SIZE = (1280, 720)
CAPTURE_FPS = 12
STATS_TTL_S = 2.0
GRABBER_JOIN_S = 1.5
CAMERA_PROBE_S = 60.0
CAMERA_TIP_AFTER_S = 10.0
FIGURE_CAPTION = {
    "neck": "Head lower than your ghost",
    "phone": "Looking down at your phone",
    "lean": "Leaning toward the screen",
    "shoulders": "Shoulders not level",
    "head_tilt": "Head tilted to one side",
}
COLOR = {GOOD: C_GOOD, WARN: C_CHECK, BAD: C_BAD, None: C_NEUTRAL}
LABEL = {GOOD: "Good", WARN: "Check", BAD: "Slouch", None: "No person"}
FONT = cv2.FONT_HERSHEY_DUPLEX
CAP_HEIGHT = cv2.getTextSize("H", FONT, 1.0, 1)[0][1]
DOT = "·" if DEG == "°" else "-"
KEY_HELP = [
    ("C", "Calibrate (sit upright first)"),
    ("M", "Mute / unmute chimes"),
    ("P", "Pause / resume"),
    ("H", "History tab"),
    (",", "Settings tab"),
    ("I", "Info: how it works, privacy"),
    ("N", "Next camera"),
    ("G", "GoPro front-screen alerts"),
    ("V", "Peek at the real camera for 8 s"),
    ("F", "Fullscreen"),
    ("?", "Show / hide this help"),
    ("Q", "Quit Plumbline"),
]


def pct_color(pct: Optional[float]) -> tuple[int, int, int]:
    if pct is None:
        return C_TEXT
    return C_GOOD if pct >= 80 else C_CHECK if pct >= 60 else C_BAD


def calibrated_note(stamp: str) -> str:
    try:
        moment = dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return ""
    days = (dt.date.today() - moment.date()).days
    when = "today" if days == 0 else "yesterday" if days == 1 else moment.strftime("%d %b")
    return f"Calibrated {when} {moment:%H:%M}"


@dataclass
class HudState:
    level: Optional[int]
    tip: str
    sub_tip: str
    issue: Optional[str]
    slouch_s: float
    slouch_alerting: bool
    streak_s: float
    today_pct: Optional[float]
    yesterday_pct: Optional[float]
    week: list
    today: dict
    top_issue: Optional[tuple]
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
    tab: str
    show_help: bool
    baseline_ear_y: Optional[float]
    chime_next_s: Optional[float]
    pulse: bool
    away_reset_s: float
    settings_rows: list = field(default_factory=list)
    demo: bool = False
    eye_next_s: Optional[float] = None
    sound_name: str = "Bubbles"
    moved: bool = False
    moved_text: str = ""
    camera_menu: list = field(default_factory=list)
    framing: Optional[str] = None
    edge: bool = False
    camera_view: str = "figure"
    framing_s: float = 0.0
    camera_choices: int = 2
    peek: bool = False
    ghost: Optional[dict] = None
    unsure: bool = False
    calibrated_at: Optional[str] = None
    on_call: bool = False
    checks: list = field(default_factory=list)
    ticks: list = field(default_factory=list)


class Hud:
    W, H = 1024, 600
    VX0, VY0, VX1, VY1 = 21, 21, 621, 579
    PX0, PX1 = 631, 1003

    def __init__(self, width: int, height: int, mirror: bool, fit: str):
        self.w, self.h = width, height
        self.mirror = mirror
        self.fit = fit
        self.tile_mode = ""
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
        self.lively = True
        self.camera_chip: Optional[tuple] = None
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

    def button_at(self, px: int, py: int) -> Optional[str]:
        for x0, y0, x1, y1, action in reversed(self.buttons):
            if x0 <= px <= x1 and y0 <= py <= y1:
                return action
        return None

    def button_center(self, action: str) -> Optional[tuple[int, int]]:
        for x0, y0, x1, y1, name in self.buttons:
            if name == action:
                return (x0 + x1) // 2, (y0 + y1) // 2
        return None

    def _register(self, x0, y0, x1, y1, action: str) -> None:
        self.buttons.append((self.X(x0), self.Y(y0), self.X(x1), self.Y(y1), action))

    def _hovered(self, x0, y0, x1, y1) -> bool:
        return self.hover is not None and self.X(x0) <= self.hover[0] <= self.X(x1) and self.Y(y0) <= self.hover[1] <= self.Y(y1)

    COACH_TEXT = {
        None: ("HOW TO SIT", "Ears over shoulders", "over hips. Back on the chair."),
        "neck": ("HOW TO FIX", "Pull your chin back", "Ears over your shoulders."),
        "forward_head": ("HOW TO FIX", "Pull your chin back", "Ears over your shoulders."),
        "lean": ("HOW TO FIX", "Sit back", "Back against the chair."),
        "shoulders": ("HOW TO FIX", "Level your shoulders", "Drop the high side, relax."),
        "head_tilt": ("HOW TO FIX", "Straighten your head", "Eyes level with the screen."),
        "phone": ("LOOKING DOWN", "Lift your phone up", "Eye level, chin back."),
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

    def compact_button(self, canvas, x0, y0, x1, y1, label: str, action: str, bg=C_TILE, fg=None) -> None:
        hovered = self._hovered(x0, y0, x1, y1)
        if fg is not None:
            fill = tuple(min(255, int(c * 1.12)) for c in bg) if hovered else bg
        else:
            fill = (C_PAUSE_RING if bg == C_TRACK else C_TRACK) if hovered else bg
        self.box(canvas, x0, y0, x1, y1, 9, fill)
        self.text(canvas, label, (x0 + x1) / 2, (y0 + y1) / 2 + 5, 13, fg or (C_TEXT if hovered else C_SOFT), 2, max_w=x1 - x0 - 10, align="center")
        self._register(x0, y0, x1, y1, action)

    def button(self, canvas, x0, y0, x1, y1, label: str, key: str, action: str) -> None:
        hovered = self._hovered(x0, y0, x1, y1)
        self.box(canvas, x0, y0, x1, y1, 10, C_TRACK if hovered else C_TILE)
        self.text(canvas, label, x0 + 14, (y0 + y1) / 2 + 5, 14, C_TEXT if hovered else C_SOFT, 2)
        if key:
            self.text(canvas, key, x1 - 14, (y0 + y1) / 2 + 5, 13, C_DIM, 2, align="right")
        self._register(x0, y0, x1, y1, action)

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
        elif kind == "play":
            cv2.fillPoly(img, [np.array([P(-0.3, -0.5), P(0.5, 0), P(-0.3, 0.5)])], color, cv2.LINE_AA)
        elif kind in ("sound", "muted"):
            body = np.array([P(-0.6, -0.2), P(-0.3, -0.2), P(0.05, -0.5), P(0.05, 0.5), P(-0.3, 0.2), P(-0.6, 0.2)])
            cv2.fillPoly(img, [body], color, cv2.LINE_AA)
            if kind == "muted":
                cv2.line(img, P(0.25, -0.22), P(0.65, 0.22), color, t, cv2.LINE_AA)
                cv2.line(img, P(0.25, 0.22), P(0.65, -0.22), color, t, cv2.LINE_AA)
            else:
                cv2.ellipse(img, P(0.05, 0), (self.L(r * 0.38), self.L(r * 0.38)), 0, -50, 50, color, t, cv2.LINE_AA)

    def icon_button(self, canvas, x0, y0, x1, y1, kind: str, action: str, color=None) -> None:
        hovered = self._hovered(x0, y0, x1, y1)
        if hovered:
            cv2.circle(canvas, (self.X((x0 + x1) / 2), self.Y((y0 + y1) / 2)), self.L((x1 - x0) / 2), C_TRACK, -1, cv2.LINE_AA)
        self.glyph(canvas, kind, (x0 + x1) / 2, (y0 + y1) / 2, 8, color or (C_TEXT if hovered else C_SOFT))
        self._register(x0, y0, x1, y1, action)

    def status_badge(self, img, level: Optional[int], cx: float, cy: float, r: float, color, kind: Optional[str] = None) -> None:
        cv2.circle(img, (self.X(cx), self.Y(cy)), self.L(r), color, -1, cv2.LINE_AA)
        kind = kind or {GOOD: "check", WARN: "bang", BAD: "up"}.get(level, "dash")
        self.glyph(img, kind, cx, cy, r * 0.55, C_INK)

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

    def dashed_circle(self, img, center, r: int, color, thick: int) -> None:
        for a in range(0, 360, 30):
            cv2.ellipse(img, center, (r, r), 0, a, a + 15, color, thick, cv2.LINE_AA)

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

    def tile(self, canvas, x0, y0, x1, y1, label: str, value: str, value_color=C_TEXT, label_right: Optional[str] = None) -> None:
        self.box(canvas, x0, y0, x1, y1, 12, C_TILE)
        self.text(canvas, label, x0 + 14, y0 + 21, 12, C_DIM, 2, max_w=x1 - x0 - 28)
        if label_right:
            self.text(canvas, label_right, x1 - 14, y0 + 21, 12, C_DIM, 2, align="right")
        self.text(canvas, value, x0 + 14, y0 + 61, 34, value_color, 2, max_w=x1 - x0 - 28)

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

    @contextmanager
    def video_rect(self, x0: float, y0: float, x1: float, y1: float):
        self.VX0, self.VY0, self.VX1, self.VY1 = x0, y0, x1, y1
        try:
            yield
        finally:
            for name in ("VX0", "VY0", "VX1", "VY1"):
                self.__dict__.pop(name, None)

    @contextmanager
    def content_area(self, top: float):
        saved = (self.ox, self.oy, self.s)
        k = (self.H - 20 - top) / (self.H - 21 - 21)
        new_s = self.s * k
        self.ox = saved[0] + (self.W * saved[2] - self.W * new_s) / 2
        self.oy = saved[1] + top * saved[2] - 21 * new_s
        self.s = new_s
        try:
            yield
        finally:
            self.ox, self.oy, self.s = saved

    def brand(self, canvas, st: HudState, x: float) -> float:
        color = C_NEUTRAL if st.paused or st.level is None else self.level_color
        cx = x + 9
        cv2.line(canvas, (self.X(cx), self.Y(24)), (self.X(cx), self.Y(30)), C_SOFT, self.L(2), cv2.LINE_AA)
        diamond = np.array([(self.X(cx), self.Y(30)), (self.X(cx - 7), self.Y(39)), (self.X(cx), self.Y(49)), (self.X(cx + 7), self.Y(39))])
        cv2.fillPoly(canvas, [diamond], color, cv2.LINE_AA)
        return x + 24 + self.text(canvas, APP_NAME, x + 24, 43, 16, C_TEXT, 3) / self.s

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

    INFO_STEPS = (
        ("Camera", "10 frames a second, shrunk to 640 px.", "Kept in memory only, then dropped."),
        ("Find you", "MediaPipe Pose runs on this Mac and", "finds 5 points: nose, ears, shoulders."),
        ("Compare", "Head height, distance, shoulder level,", "head tilt, looking down vs. calibration."),
        ("Decide", "A change must hold 1.2 s to show. The chime", "waits for your delay (half when on phone)."),
    )
    INFO_PRIVACY = (
        ("Video stays on this Mac", "Never uploaded or saved. Tile shows a figure, not your face."),
        ("No account, no tracking", "No analytics, no ads, no cloud."),
        ("Internet: once", "Pose model download from Google. GoPro talks over the USB cable."),
        ("Saved: numbers only", "config.json: settings, calibration. history.json: minutes per day."),
        ("Camera off when paused", "Pause or screen lock releases the camera."),
    )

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

    def render(self, frame, landmarks, st: HudState, min_vis: float, now: float) -> np.ndarray:
        canvas = np.empty((self.h, self.w, 3), dtype=np.uint8)
        self.buttons = []
        dt_s = min(0.5, max(0.0, now - self.now)) if self.now else 0.0
        self.now = now
        target = np.array(C_EYE if st.unsure else COLOR[st.level] if st.calibrated else C_NEUTRAL, dtype=np.float64)
        if self.shown_color is None:
            self.shown_color = target
        else:
            self.shown_color = self.shown_color + (target - self.shown_color) * (1 - math.exp(-dt_s / 0.12))
        self.level_color = tuple(int(c) for c in self.shown_color)
        self.update_coach(st, now)
        target_alpha = 1.0 if self.coach_issue is not None else 0.0
        self.coach_alpha += (target_alpha - self.coach_alpha) * (1 - math.exp(-dt_s / 0.15))
        fading = abs(target_alpha - self.coach_alpha) > 0.01 or float(np.abs(target - self.shown_color).max()) > 1
        if st.paused:
            mode = "paused"
        elif not st.camera_ok:
            mode = "nocam"
        elif st.eye_left is not None:
            mode = "eye"
        elif st.level == BAD and st.slouch_s > 0 and st.calibrated:
            mode = "slouch"
        else:
            mode = "live"
        self.lively = fading or st.demo or st.calibrating_left is not None or mode in ("slouch", "eye")

        if mode == "slouch":
            frame_color, frame_w = C_BAD, 7
            if st.pulse and st.slouch_alerting:
                phase = 0.5 + 0.5 * math.sin(now * 2 * math.pi * 1.2)
                frame_color = tuple(int(c * (0.7 + 0.3 * phase)) for c in C_BAD)
        elif mode == "eye":
            frame_color, frame_w = C_EYE, 5
        elif mode in ("paused", "nocam"):
            frame_color, frame_w = C_LINE, 5
        else:
            frame_color, frame_w = self.level_color, 5
        fill_solid(canvas, frame_color)
        self.box(canvas, frame_w, frame_w, self.W - frame_w, self.H - frame_w, 18, C_BG)

        self.tabs(canvas, st)
        if st.tab == "history":
            with self.content_area(66):
                self.history_view(canvas, st)
        elif st.tab == "settings":
            self.settings_view(canvas, st)
        elif st.tab == "info":
            self.info_view(canvas, st)
        else:
            self.dashboard(canvas, frame, landmarks, st, mode, min_vis)

        if st.camera_menu:
            self.camera_menu(canvas, st)
        if st.toast and st.tab != "dashboard":
            self.pill(canvas, st.toast, self.W / 2, self.H - 40, 14, C_TEXT, C_BG, alpha=0.9)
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


NATIVE_ICON_PX = 36
NATIVE_DOTS = {
    "good": C_GOOD,
    "check": C_CHECK,
    "slouch": C_BAD,
    "recalibrate": C_EYE,
    "grey": bgr("8A929E"),
    "none": None,
}
NATIVE_INK = {"dark": (255, 255, 255, 235), "light": (0, 0, 0, 220)}


def native_icon(ink, dot) -> np.ndarray:
    k = 8
    n = NATIVE_ICON_PX * k

    def p(x: float, y: float) -> tuple[int, int]:
        return int(x * k), int(y * k)

    img = np.zeros((n, n, 4), np.uint8)
    cv2.line(img, p(18, 1), p(18, 10), ink, int(2.4 * k), cv2.LINE_AA)
    diamond = np.array([p(18, 10), p(8, 22), p(18, 34), p(28, 22)])
    if dot is None:
        cv2.polylines(img, [diamond], True, ink, int(2.6 * k), cv2.LINE_AA)
    else:
        fill = (int(dot[0]), int(dot[1]), int(dot[2]), 255)
        cv2.fillPoly(img, [diamond], fill, cv2.LINE_AA)
        cv2.polylines(img, [diamond], True, fill, int(1.2 * k), cv2.LINE_AA)
    return cv2.resize(img, (NATIVE_ICON_PX, NATIVE_ICON_PX), interpolation=cv2.INTER_AREA)


def make_menubar_icons() -> None:
    MENUBAR_ICONS.mkdir(exist_ok=True)
    for mode, ink in NATIVE_INK.items():
        for name, dot in NATIVE_DOTS.items():
            cv2.imwrite(str(MENUBAR_ICONS / f"native_{name}_{mode}.png"), native_icon(ink, dot))
    cv2.imwrite(str(MENUBAR_ICONS / "app.png"), make_icon_image(256, C_GOOD, True, False, background=True))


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


if __name__ == "__main__":
    main()
