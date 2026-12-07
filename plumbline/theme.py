from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .core import BAD, DEG, GOOD, WARN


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


COLOR = {GOOD: C_GOOD, WARN: C_CHECK, BAD: C_BAD, None: C_NEUTRAL}


FONT = cv2.FONT_HERSHEY_DUPLEX
CAP_HEIGHT = cv2.getTextSize("H", FONT, 1.0, 1)[0][1]
DOT = "·" if DEG == "°" else "-"


def pct_color(pct: Optional[float]) -> tuple[int, int, int]:
    if pct is None:
        return C_TEXT
    return C_GOOD if pct >= 80 else C_CHECK if pct >= 60 else C_BAD
