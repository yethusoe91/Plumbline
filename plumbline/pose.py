from __future__ import annotations

import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .core import BUNDLED_MODELS_DIR, MODELS_DIR, silenced_stderr


MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}


NOSE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER = 0, 7, 8, 11, 12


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


def visibility(lm, i: int) -> float:
    value = getattr(lm[i], "visibility", None)
    return 1.0 if value is None else float(value)


def point(lm, i: int, w: int, h: int) -> np.ndarray:
    return np.array([lm[i].x * w, lm[i].y * h], dtype=np.float64)


def line_angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.atan2(a[1] - b[1], abs(a[0] - b[0]) + 1e-6))


KEY_POINTS = (NOSE, L_EAR, R_EAR, L_SHOULDER, R_SHOULDER)
FRAME_MARGIN = 0.02


def in_frame(lm, i: int) -> bool:
    p = lm[i]
    return -FRAME_MARGIN <= p.x <= 1 + FRAME_MARGIN and -FRAME_MARGIN <= p.y <= 1 - FRAME_MARGIN


def pose_score(lm) -> float:
    return sum(visibility(lm, i) for i in KEY_POINTS if in_frame(lm, i))
