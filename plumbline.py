#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import shutil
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
    "camera": {"index": None, "width": 1280, "height": 720, "mirror": True, "max_scan": 6},
    "display": {"width": 1024, "height": 600, "x": None, "y": None, "fullscreen": False, "video_fit": "fill", "auto_place": True, "auto_fullscreen": True},
    "processing": {"fps": 15, "inference_width": 640, "model": "lite", "smoothing": 0.35, "min_visibility": 0.5},
    "posture": {
        "view": "front",
        "status_hold_s": 0.8,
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
    },
    "calibration": {"seconds": 3.0, "baselines": {}},
}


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


def quiet_opencv_logs() -> None:
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass


def open_capture(index: int, width: int, height: int) -> Optional[cv2.VideoCapture]:
    cap = cv2.VideoCapture(index, capture_backend())
    if not cap.isOpened():
        cap.release()
        return None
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


def pick_camera(cameras: list[CameraInfo], names: dict[int, str]) -> Optional[int]:
    live = [c for c in cameras if not c.black] or cameras
    if not live:
        return None
    preferred = [c for c in live if any(w in names.get(c.index, "").lower() for w in PREFERRED_CAMERA_WORDS)]
    if preferred:
        return preferred[0].index
    return max(live, key=lambda c: c.index).index


class FrameGrabber:
    def __init__(self, index: int, width: int, height: int):
        self.index = index
        self.cap = open_capture(index, width, height)
        if self.cap is None:
            raise RuntimeError(f"cannot open camera {index}")
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._frame_time = 0.0
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1
                self._frame_time = time.monotonic()

    def latest(self) -> tuple[int, Optional[np.ndarray], float]:
        with self._lock:
            return self._frame_id, self._frame, self._frame_time

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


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
        return Metrics(side_angle=angle)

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


def grade(value: float, warn: float, bad: float) -> int:
    if value >= bad:
        return BAD
    if value >= warn:
        return WARN
    return GOOD


def assess(m: Metrics, baseline: Optional[dict], p: dict, view: str) -> Assessment:
    checks: list[tuple[str, str, int]] = []
    if view == "side":
        base = (baseline or {}).get("side_angle", p["side_angle_default"])
        delta = m.side_angle - base
        checks.append(("Forward head", "Head fwd", f"{delta:+.0f}{DEG}", grade(delta, p["side_angle_warn"], p["side_angle_bad"])))
    else:
        if baseline and baseline.get("neck_ratio") and m.neck_ratio is not None:
            drop = 1 - m.neck_ratio / baseline["neck_ratio"]
            checks.append(("Head forward / down", "Neck", f"{-drop * 100:+.0f}%", grade(drop, p["neck_drop_warn"], p["neck_drop_bad"])))
        if baseline and baseline.get("shoulder_width") and m.shoulder_width is not None:
            lean = m.shoulder_width / baseline["shoulder_width"] - 1
            checks.append(("Leaning in / too close", "Lean-in", f"{lean * 100:+.0f}%", grade(lean, p["lean_in_warn"], p["lean_in_bad"])))
        if m.shoulder_tilt is not None:
            tilt = abs(m.shoulder_tilt - (baseline or {}).get("shoulder_tilt", 0.0))
            checks.append(("Uneven shoulders", "Shoulders", f"{tilt:.0f}{DEG}", grade(tilt, p["shoulder_tilt_warn"], p["shoulder_tilt_bad"])))
        if m.head_roll is not None:
            roll = abs(m.head_roll - (baseline or {}).get("head_roll", 0.0))
            checks.append(("Head tilted", "Head tilt", f"{roll:.0f}{DEG}", grade(roll, p["head_roll_warn"], p["head_roll_bad"])))

    rows = [MetricRow(label, value, level) for _, label, value, level in checks]
    worst = max(checks, key=lambda c: c[3], default=None)
    if worst is None or worst[3] == GOOD:
        return Assessment(GOOD, "Nice and upright", rows)
    return Assessment(worst[3], worst[0], rows)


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
        elif now - self._since >= self.hold_s:
            self.level = raw
            self._candidate = None
        return self.level


class Session:
    def __init__(self, alerts: dict):
        self.cfg = alerts
        self.reset(time.monotonic())

    def reset(self, now: float) -> None:
        self.durations = {GOOD: 0.0, WARN: 0.0, BAD: 0.0}
        self._last_update: Optional[float] = None
        self.sit_start: Optional[float] = None
        self.last_seen: Optional[float] = None
        self.slouch_start: Optional[float] = None
        self._last_bad: Optional[float] = None
        self._last_slouch_alert: Optional[float] = None
        self._last_break_alert: Optional[float] = None

    def update(self, now: float, level: Optional[int]) -> None:
        dt = 0.0 if self._last_update is None else min(now - self._last_update, 1.0)
        self._last_update = now
        if self.slouch_start is not None and level != BAD and now - self._last_bad > self.cfg["slouch_grace_s"]:
            self.slouch_start = None
            self._last_slouch_alert = None
        if level is None:
            if self.last_seen is not None and now - self.last_seen > self.cfg["away_reset_s"]:
                self.sit_start = None
                self._last_break_alert = None
            return
        self.durations[level] += dt
        if self.sit_start is None:
            self.sit_start = now
        self.last_seen = now
        if level == BAD:
            self._last_bad = now
            if self.slouch_start is None:
                self.slouch_start = now

    def slouch_seconds(self, now: float) -> float:
        return 0.0 if self.slouch_start is None else now - self.slouch_start

    def sitting_seconds(self, now: float) -> float:
        return 0.0 if self.sit_start is None else now - self.sit_start

    def good_percent(self) -> Optional[float]:
        total = sum(self.durations.values())
        return None if total < 1 else 100.0 * self.durations[GOOD] / total

    def slouch_alerting(self, now: float) -> bool:
        return self.slouch_seconds(now) >= self.cfg["slouch_alert_s"]

    def break_due(self, now: float) -> bool:
        return self.sitting_seconds(now) >= self.cfg["break_after_min"] * 60

    def take_slouch_alert(self, now: float) -> bool:
        if not self.slouch_alerting(now):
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


class Alerter:
    SOUNDS = {"slouch": [659.25, 523.25], "break": [523.25, 659.25, 783.99]}

    def __init__(self, alerts: dict):
        self.cfg = alerts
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

    def chime(self, kind: str) -> None:
        if self.muted:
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


COLOR = {GOOD: (80, 200, 60), WARN: (0, 205, 255), BAD: (60, 60, 235), None: (130, 130, 130)}
LABEL = {GOOD: "GOOD", WARN: "CHECK", BAD: "SLOUCH", None: "NO PERSON"}
BG = (22, 22, 26)
FG = (240, 240, 240)
DIM = (150, 150, 156)
ACCENT = (0, 140, 255)
FONT = cv2.FONT_HERSHEY_DUPLEX


@dataclass
class HudState:
    level: Optional[int]
    reason: str
    rows: list[MetricRow]
    slouch_s: float
    slouch_alerting: bool
    good_pct: Optional[float]
    sit_s: float
    break_s: float
    muted: bool
    calibrated: bool
    calibrating_left: Optional[float]
    toast: Optional[str]
    camera_index: Optional[int]
    camera_ok: bool
    fps: float
    view: str
    pulse: bool


class Hud:
    def __init__(self, width: int, height: int, mirror: bool, fit: str):
        self.w, self.h = width, height
        self.mirror = mirror
        self.fit = fit
        self.s = min(width / 1024, height / 600)
        self.border = max(6, int(round(12 * self.s)))
        self.panel_w = int(width * 0.33)
        self.video_w = width - 2 * self.border - self.panel_w
        self.video_h = height - 2 * self.border

    def text(self, img, text, org, scale, color, thick=1, max_w=None):
        scale *= self.s
        thick = max(1, int(round(thick * self.s)))
        if max_w:
            (tw, _), _ = cv2.getTextSize(text, FONT, scale, thick)
            if tw > max_w:
                scale *= max_w / tw
        cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)

    def text_size(self, text, scale, thick=1):
        (tw, th), _ = cv2.getTextSize(text, FONT, scale * self.s, max(1, int(round(thick * self.s))))
        return tw, th

    @staticmethod
    def shade(img, x0, y0, x1, y1, color=(0, 0, 0), alpha=0.55):
        x0, y0 = max(0, x0), max(0, y0)
        roi = img[y0:y1, x0:x1]
        if roi.size:
            img[y0:y1, x0:x1] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, color), alpha, 0)

    def place_video(self, canvas, frame):
        fh, fw = frame.shape[:2]
        vw, vh = self.video_w, self.video_h
        if self.mirror:
            frame = cv2.flip(frame, 1)
        if self.fit == "fit":
            scale = min(vw / fw, vh / fh)
        else:
            scale = max(vw / fw, vh / fh)
        rw, rh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        ox, oy = (rw - vw) // 2, (rh - vh) // 2
        b = self.border
        src = resized[max(0, oy) : max(0, oy) + vh, max(0, ox) : max(0, ox) + vw]
        dx, dy = b + max(0, -ox), b + max(0, -oy)
        canvas[dy : dy + src.shape[0], dx : dx + src.shape[1]] = src

        def to_canvas(x: float, y: float) -> tuple[int, int]:
            x = 1 - x if self.mirror else x
            return int(x * rw - ox + b), int(y * rh - oy + b)

        return to_canvas

    def draw_skeleton(self, canvas, lm, to_canvas, color, min_vis):
        thick = max(2, int(round(2.5 * self.s)))
        r = max(4, int(round(6 * self.s)))
        pts = {i: to_canvas(lm[i].x, lm[i].y) for i in (NOSE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER) if visibility(lm, i) >= min_vis}
        for a, b in ((L_SHOULDER, R_SHOULDER), (L_EAR, L_SHOULDER), (R_EAR, R_SHOULDER), (L_EAR, R_EAR)):
            if a in pts and b in pts:
                cv2.line(canvas, pts[a], pts[b], color, thick, cv2.LINE_AA)
        if L_SHOULDER in pts and R_SHOULDER in pts:
            mid = ((pts[L_SHOULDER][0] + pts[R_SHOULDER][0]) // 2, (pts[L_SHOULDER][1] + pts[R_SHOULDER][1]) // 2)
            top = (mid[0], max(self.border, mid[1] - int(abs(pts[L_SHOULDER][0] - pts[R_SHOULDER][0]) * 0.9)))
            for y in range(top[1], mid[1], max(6, int(12 * self.s))):
                cv2.line(canvas, (mid[0], y), (mid[0], min(mid[1], y + int(6 * self.s))), (220, 220, 220), 1, cv2.LINE_AA)
        for i, p in pts.items():
            cv2.circle(canvas, p, r, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, p, r, color, max(1, thick - 1), cv2.LINE_AA)

    def video_banner(self, canvas, text, y_center, color, scale=0.9, bg_alpha=0.6):
        b = self.border
        tw, th = self.text_size(text, scale, 2)
        pad = int(12 * self.s)
        y0, y1 = y_center - th // 2 - pad, y_center + th // 2 + pad
        self.shade(canvas, b, y0, b + self.video_w, y1, (0, 0, 0), bg_alpha)
        x = b + max(pad, (self.video_w - min(tw, self.video_w - 2 * pad)) // 2)
        self.text(canvas, text, (x, y_center + th // 2), scale, color, 2, max_w=self.video_w - 2 * pad)

    def stat(self, canvas, x, y, label, value, color, max_w):
        self.text(canvas, label, (x, y), 0.5, DIM, 1)
        _, vh = self.text_size(value, 1.25, 2)
        self.text(canvas, value, (x, y + vh + int(10 * self.s)), 1.25, color, 2, max_w=max_w)
        return y + vh + int(36 * self.s)

    def draw_panel(self, canvas, st: HudState):
        b, s = self.border, self.s
        x0 = b + self.video_w
        x1 = self.w - b
        canvas[b : self.h - b, x0:x1] = BG
        pad = int(16 * s)
        x = x0 + pad
        max_w = x1 - x0 - 2 * pad
        status_color = COLOR[st.level]

        label = "CALIBRATING" if st.calibrating_left is not None else LABEL[st.level]
        if not st.camera_ok:
            label, status_color = "NO CAMERA", COLOR[None]
        _, th = self.text_size(label, 1.6, 3)
        y = b + pad + th
        self.text(canvas, label, (x, y), 1.6, status_color, 3, max_w=max_w)
        y += int(28 * s)
        reason = st.reason if st.level is not None else "Sit in front of the camera"
        if st.calibrating_left is not None:
            reason = "Sit upright and hold still"
        elif not st.calibrated:
            reason = "Press C to calibrate"
        self.text(canvas, reason, (x, y), 0.55, FG if st.level != GOOD else DIM, 1, max_w=max_w)
        y += int(16 * s)
        cv2.line(canvas, (x, y), (x1 - pad, y), (60, 60, 66), 1)
        y += int(28 * s)

        slouch_color = COLOR[BAD] if st.slouch_s > 0 else FG
        y = self.stat(canvas, x, y, "SLOUCHING FOR", fmt_duration(st.slouch_s), slouch_color, max_w)
        if st.good_pct is None:
            pct_text, pct_color = "--", FG
        else:
            pct_text = f"{st.good_pct:.0f}%"
            pct_color = COLOR[GOOD] if st.good_pct >= 80 else COLOR[WARN] if st.good_pct >= 60 else COLOR[BAD]
        y = self.stat(canvas, x, y, "GOOD POSTURE (SESSION)", pct_text, pct_color, max_w)

        ratio = st.sit_s / st.break_s if st.break_s > 0 else 0
        sit_color = FG if ratio < 0.85 else COLOR[WARN] if ratio < 1 else COLOR[BAD]
        self.text(canvas, f"SITTING  /  BREAK AT {fmt_duration(st.break_s)}", (x, y), 0.5, DIM, 1, max_w=max_w)
        _, vh = self.text_size("0", 1.25, 2)
        y += vh + int(10 * s)
        self.text(canvas, fmt_duration(st.sit_s), (x, y), 1.25, sit_color, 2, max_w=max_w)
        y += int(14 * s)
        bar_h = max(6, int(8 * s))
        cv2.rectangle(canvas, (x, y), (x1 - pad, y + bar_h), (55, 55, 60), -1)
        fill = int((x1 - pad - x) * min(1.0, ratio))
        if fill > 0:
            cv2.rectangle(canvas, (x, y), (x + fill, y + bar_h), sit_color if ratio >= 0.85 else COLOR[GOOD], -1)
        y += bar_h + int(26 * s)

        for row in st.rows:
            if y > self.h - b - int(70 * s):
                break
            self.text(canvas, row.label, (x, y), 0.5, DIM, 1)
            vw, _ = self.text_size(row.value, 0.55, 1)
            self.text(canvas, row.value, (x1 - pad - vw, y), 0.55, COLOR[row.level], 1)
            y += int(24 * s)

        footer_y = self.h - b - pad
        sound = "MUTED" if st.muted else "SOUND ON"
        cam = f"CAM {st.camera_index}" if st.camera_index is not None else "CAM -"
        self.text(canvas, f"{sound}  {cam}  {st.view.upper()}  {st.fps:.0f}fps", (x, footer_y - int(22 * s)), 0.42, COLOR[BAD] if st.muted else DIM, 1, max_w=max_w)
        self.text(canvas, "C cal  M mute  R reset  F full  N cam  Q quit", (x, footer_y), 0.42, DIM, 1, max_w=max_w)

    def render(self, frame, landmarks, st: HudState, min_vis: float, now: float) -> np.ndarray:
        canvas = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        b = self.border
        if frame is not None and st.camera_ok:
            to_canvas = self.place_video(canvas, frame)
            if landmarks is not None:
                self.draw_skeleton(canvas, landmarks, to_canvas, COLOR[st.level], min_vis)
        else:
            canvas[b : self.h - b, b : b + self.video_w] = (12, 12, 12)
            self.video_banner(canvas, "Camera not available - reconnecting...", self.h // 2, FG)

        if st.camera_ok:
            if st.calibrating_left is not None:
                self.video_banner(canvas, f"Hold still...  {math.ceil(st.calibrating_left)}", self.h // 2, ACCENT, 1.4)
            elif not st.calibrated:
                self.video_banner(canvas, "Sit upright, then press C to calibrate", b + int(36 * self.s), FG, 0.7)
            elif st.level is None:
                self.video_banner(canvas, "No person detected", self.h // 2, FG)

        if st.break_s > 0 and st.sit_s >= st.break_s:
            flash = int(now * 1.5) % 2 == 0
            self.video_banner(canvas, "STAND UP & STRETCH", self.h - b - int(48 * self.s), (255, 255, 255) if flash else ACCENT, 1.2, 0.75)

        if st.toast:
            self.video_banner(canvas, st.toast, self.h - b - int(120 * self.s), FG, 0.7)

        self.draw_panel(canvas, st)

        color = COLOR[st.level] if st.camera_ok else COLOR[None]
        thick = b
        if st.pulse and st.slouch_alerting:
            phase = 0.5 + 0.5 * math.sin(now * 2 * math.pi * 1.2)
            color = tuple(int(c * (0.45 + 0.55 * phase)) for c in color)
            thick = int(b * (1.0 + 0.8 * phase))
        cv2.rectangle(canvas, (thick // 2, thick // 2), (self.w - 1 - thick // 2, self.h - 1 - thick // 2), color, thick)
        return canvas


class App:
    def __init__(self, config: dict, config_path: Path, camera_index: int, max_scan: int):
        self.config = config
        self.config_path = config_path
        self.max_scan = max_scan
        cam, disp, proc = config["camera"], config["display"], config["processing"]
        self.view = config["posture"]["view"]
        self.min_vis = proc["min_visibility"]
        self.pose = PoseDetector(proc["model"], proc["inference_width"])
        self.smoother = MetricSmoother(proc["smoothing"])
        self.status = StatusFilter(config["posture"]["status_hold_s"])
        self.session = Session(config["alerts"])
        self.alerter = Alerter(config["alerts"])
        self.hud = Hud(disp["width"], disp["height"], cam["mirror"], disp["video_fit"])
        self.fullscreen = bool(disp["fullscreen"])
        self.mini_display: Optional[Display] = None
        self.grabber: Optional[FrameGrabber] = None
        self.camera_index = camera_index
        self._last_reopen = 0.0
        self.calib_until: Optional[float] = None
        self.calib_samples: list[Metrics] = []
        self.toast: Optional[str] = None
        self.toast_until = 0.0
        self.fps = 0.0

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

    def open_camera(self, index: int) -> bool:
        if self.grabber is not None:
            self.grabber.stop()
            self.grabber = None
        cam = self.config["camera"]
        try:
            self.grabber = FrameGrabber(index, cam["width"], cam["height"])
            self.camera_index = index
            return True
        except RuntimeError as exc:
            print(f"[camera] {exc}", file=sys.stderr)
            return False

    def next_camera(self) -> None:
        cam = self.config["camera"]
        if self.grabber is not None:
            self.grabber.stop()
            self.grabber = None
        indices = [c.index for c in probe_cameras(self.max_scan, cam["width"], cam["height"])]
        if not indices:
            self.show_toast("No cameras found")
            return
        later = [i for i in indices if i > (self.camera_index if self.camera_index is not None else -1)]
        target = later[0] if later else indices[0]
        if self.open_camera(target):
            cam["index"] = target
            self.persist()
            self.show_toast(f"Camera {target}")

    def window_origin(self) -> Optional[tuple[int, int]]:
        disp = self.config["display"]
        if disp["x"] is not None and disp["y"] is not None:
            return int(disp["x"]), int(disp["y"])
        if self.mini_display is not None:
            return self.mini_display.x, self.mini_display.y
        return None

    def setup_window(self) -> None:
        disp = self.config["display"]
        if disp["auto_place"] and (disp["x"] is None or disp["y"] is None):
            self.mini_display = find_mini_display(list_displays())
            if self.mini_display is not None:
                d = self.mini_display
                print(f"[display] mini display '{d.name}' {d.width}x{d.height} at ({d.x}, {d.y})")
                if disp["auto_fullscreen"]:
                    self.fullscreen = True
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, disp["width"], disp["height"])
        origin = self.window_origin()
        if origin is not None:
            cv2.moveWindow(WINDOW, *origin)
        if self.fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def toggle_fullscreen(self) -> None:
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

    def handle_key(self, key: int) -> bool:
        if key in (-1, 255):
            return True
        ch = chr(key & 0xFF).lower()
        now = time.monotonic()
        if ch == "q" or key == 27:
            return False
        if ch == "c":
            self.start_calibration()
        elif ch == "m":
            muted = self.alerter.toggle_mute()
            self.persist()
            self.show_toast("Sound muted" if muted else "Sound on")
        elif ch == "r":
            self.session.reset(now)
            self.show_toast("Session stats reset")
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

    def run(self) -> None:
        if self.camera_index is not None:
            self.open_camera(self.camera_index)
        self.setup_window()
        alerts = self.config["alerts"]
        target_dt = 1.0 / max(1, int(self.config["processing"]["fps"]))
        last_fid = -1
        frame = None
        landmarks = None
        assessment = Assessment(GOOD, "", [])
        level: Optional[int] = None
        fps_t, fps_n = time.monotonic(), 0
        while True:
            loop_start = time.monotonic()
            camera_ok = False
            if self.grabber is not None:
                fid, latest, frame_time = self.grabber.latest()
                camera_ok = latest is not None and loop_start - frame_time < 3.0
                if camera_ok and fid != last_fid:
                    last_fid = fid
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
                        level = self.status.update(None, loop_start)
                    else:
                        assessment = assess(metrics, self.baseline, self.config["posture"], self.view)
                        level = self.status.update(assessment.level, loop_start)
                    fps_n += 1
            if not camera_ok:
                level = self.status.update(None, loop_start)
                landmarks = None
                if loop_start - self._last_reopen > 3.0 and self.camera_index is not None:
                    self._last_reopen = loop_start
                    if self.grabber is None or loop_start - self.grabber.latest()[2] > 5.0:
                        self.open_camera(self.camera_index)

            now = time.monotonic()
            if self.calib_until is not None and now >= self.calib_until:
                self.finish_calibration()
            if now - fps_t >= 1.0:
                self.fps = fps_n / (now - fps_t)
                fps_t, fps_n = now, 0

            self.session.update(now, level)
            if self.session.take_slouch_alert(now):
                self.alerter.chime("slouch")
                if alerts["notify_on_slouch"]:
                    self.alerter.notify(APP_NAME, f"Slouching: {assessment.reason}")
            if self.session.take_break_alert(now):
                self.alerter.chime("break")
                if alerts["notify_on_break"]:
                    minutes = int(self.session.sitting_seconds(now) // 60)
                    self.alerter.notify(APP_NAME, f"You've been sitting {minutes} min - stand up and stretch")

            if self.toast and now > self.toast_until:
                self.toast = None
            state = HudState(
                level=level,
                reason=assessment.reason,
                rows=assessment.rows if level is not None else [],
                slouch_s=self.session.slouch_seconds(now),
                slouch_alerting=self.session.slouch_alerting(now),
                good_pct=self.session.good_percent(),
                sit_s=self.session.sitting_seconds(now),
                break_s=alerts["break_after_min"] * 60,
                muted=self.alerter.muted,
                calibrated=self.baseline is not None,
                calibrating_left=None if self.calib_until is None else max(0.0, self.calib_until - now),
                toast=self.toast,
                camera_index=self.camera_index,
                camera_ok=camera_ok,
                fps=self.fps,
                view=self.view,
                pulse=bool(alerts["border_pulse"]),
            )
            cv2.imshow(WINDOW, self.hud.render(frame, landmarks, state, self.min_vis, now))

            wait_ms = max(1, int((target_dt - (time.monotonic() - loop_start)) * 1000))
            if not self.handle_key(cv2.waitKey(wait_ms)) or self.window_closed():
                break
        self.close()

    def close(self) -> None:
        if self.grabber is not None:
            self.grabber.stop()
        self.pose.close()
        cv2.destroyAllWindows()


def parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = text.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError("size must look like 1024x600")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Local real-time sitting posture monitor (MediaPipe Pose + OpenCV).")
    p.add_argument("--camera", type=int, help="camera index to use (saved to config)")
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
            print(f"  index {c.index}: {names.get(c.index, '?')} {c.width}x{c.height}{note}")
        return

    persist = False
    if args.camera is not None:
        cam["index"], persist = args.camera, True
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

    index = cam["index"]
    if index is None:
        print("[camera] scanning...")
        cameras = probe_cameras(max_scan, cam["width"], cam["height"])
        deadline = time.monotonic() + 30
        while not cameras and time.monotonic() < deadline:
            print("[camera] none yet - waiting (click Allow if macOS asks for camera access)...")
            time.sleep(3)
            cameras = probe_cameras(max_scan, cam["width"], cam["height"])
        names = camera_names()
        for c in cameras:
            print(f"  index {c.index}: {names.get(c.index, '?')} {c.width}x{c.height}{'  (black)' if c.black else ''}")
        index = pick_camera(cameras, names)
        if index is None:
            raise SystemExit(f"No camera found. {CAMERA_HINT}")
        print(f"[camera] using index {index} (override with --camera N, or press N in the app)")

    if persist or not config_path.exists():
        save_config(config_path, config)

    App(config, config_path, index, max_scan).run()


if __name__ == "__main__":
    main()
