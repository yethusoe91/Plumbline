from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .core import MENUBAR_ICONS
from .theme import C_BAD, C_BG, C_CHECK, C_EYE, C_GOOD, bgr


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
