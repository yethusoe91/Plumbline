from __future__ import annotations

import ctypes
import html as html_lib
import os
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2

from .core import FROZEN, LOCK_PATH, SYSTEM


def app_bundle() -> Path:
    exe = Path(sys.executable).resolve()
    if FROZEN and len(exe.parents) > 2 and exe.parents[2].suffix == ".app":
        return exe.parents[2]
    return Path.home() / "Applications" / "Plumbline.app"


APP_BUNDLE = app_bundle()
LOGIN_AGENT_ID = "com.plumbline.login"
LOGIN_AGENT = Path.home() / "Library" / "LaunchAgents" / f"{LOGIN_AGENT_ID}.plist"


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
