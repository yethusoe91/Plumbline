import sys
from pathlib import Path

import cv2
import numpy as np


def draw(size: int) -> np.ndarray:
    scale = 4
    s = size * scale
    img = np.zeros((s, s, 4), dtype=np.uint8)
    radius = int(s * 0.22)
    bg = (38, 30, 24, 255)
    cv2.rectangle(img, (radius, 0), (s - radius, s), bg, -1)
    cv2.rectangle(img, (0, radius), (s, s - radius), bg, -1)
    for cx, cy in ((radius, radius), (s - radius, radius), (radius, s - radius), (s - radius, s - radius)):
        cv2.circle(img, (cx, cy), radius, bg, -1, cv2.LINE_AA)
    green = (80, 200, 60, 255)
    cx = s // 2
    cv2.line(img, (cx, int(s * 0.16)), (cx, int(s * 0.58)), (235, 235, 235, 255), max(2, s // 60), cv2.LINE_AA)
    cv2.circle(img, (cx, int(s * 0.16)), s // 30, (235, 235, 235, 255), -1, cv2.LINE_AA)
    bob = np.array([[cx, int(s * 0.84)], [cx - int(s * 0.13), int(s * 0.62)], [cx, int(s * 0.56)], [cx + int(s * 0.13), int(s * 0.62)]], np.int32)
    cv2.fillPoly(img, [bob], green, cv2.LINE_AA)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for base in (16, 32, 128, 256, 512):
        cv2.imwrite(str(out / f"icon_{base}x{base}.png"), draw(base))
        cv2.imwrite(str(out / f"icon_{base}x{base}@2x.png"), draw(base * 2))


if __name__ == "__main__":
    main(sys.argv[1])
