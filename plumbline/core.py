from __future__ import annotations

import os
import platform
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2


APP_NAME = "Plumbline"
WINDOW = "Plumbline"
SYSTEM = platform.system()
FROZEN = bool(getattr(sys, "frozen", False))
ROOT = Path(__file__).resolve().parent.parent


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


DEG = "°" if int(cv2.__version__.split(".")[0]) >= 5 else " deg"


GOOD, WARN, BAD = 0, 1, 2


def fmt_minutes(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60} h {minutes % 60:02d} m" if minutes >= 60 else f"{minutes} m"


def fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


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


LABEL = {GOOD: "Good", WARN: "Check", BAD: "Slouch", None: "No person"}
