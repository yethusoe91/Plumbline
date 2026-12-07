from __future__ import annotations

import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .core import SYSTEM


def capture_backend() -> int:
    if SYSTEM == "Darwin":
        return cv2.CAP_AVFOUNDATION
    if SYSTEM == "Windows":
        return cv2.CAP_DSHOW
    return cv2.CAP_V4L2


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


CAPTURE_SIZE = (1280, 720)
CAPTURE_FPS = 12


def make_grabber(index: int, width: Optional[int], height: Optional[int], fps: Optional[int] = None, uid: Optional[str] = None, backend: str = "auto"):
    if SYSTEM == "Darwin" and backend != "opencv":
        try:
            from .avf import NativeFrameGrabber

            return NativeFrameGrabber(index, width, height, fps, uid)
        except Exception as exc:
            print(f"[camera] native capture unavailable ({exc}); using OpenCV", file=sys.stderr, flush=True)
    return FrameGrabber(index, width, height, fps)
