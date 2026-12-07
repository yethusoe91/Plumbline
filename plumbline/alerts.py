from __future__ import annotations

import datetime as dt
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from .core import APP_NAME, SOUNDS_DIR, SYSTEM
from .system import CallDetector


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
