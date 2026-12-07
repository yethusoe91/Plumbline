#!/usr/bin/env python3
from __future__ import annotations

import copy
import dataclasses
import importlib
import json
import math
import os
import pkgutil
import sys
import tempfile
import time as real_time
import traceback
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import plumbline  # noqa: E402

MODULES = [plumbline] + [importlib.import_module(m.name) for m in pkgutil.walk_packages(plumbline.__path__, "plumbline.") if m.name != "plumbline.__main__"]


class Package:
    def __getattr__(self, name):
        for mod in MODULES:
            if name in vars(mod):
                return vars(mod)[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        for mod in MODULES:
            if name in vars(mod):
                setattr(mod, name, value)


P = Package()

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="plumbline-sim-"))
OUT.mkdir(parents=True, exist_ok=True)
WORK = Path(tempfile.mkdtemp(prefix="plumbline-work-"))
FRAME = np.zeros((1080, 1920, 3), dtype=np.uint8)
FRAME[:] = (40, 36, 34)
cv2.circle(FRAME, (960, 420), 150, (70, 64, 60), -1)


class Clock:
    def __init__(self):
        self.mono = 1000.0
        self.wall = real_time.time()
        self.start = self.mono

    @property
    def t(self) -> float:
        return self.mono - self.start

    def advance(self, seconds: float) -> None:
        self.mono += seconds
        self.wall += seconds


CLOCK = Clock()


class FakeTime:
    @staticmethod
    def monotonic() -> float:
        return CLOCK.mono

    @staticmethod
    def time() -> float:
        return CLOCK.wall

    @staticmethod
    def sleep(seconds: float) -> None:
        tick(seconds)

    strftime = staticmethod(real_time.strftime)
    localtime = staticmethod(real_time.localtime)


class LM:
    def __init__(self, x: float, y: float):
        self.x, self.y, self.visibility = x, y, 0.99


def make_pose(neck: float = 0.0, lean: float = 0.0, tilt: float = 0.0, roll: float = 0.0, look: float = 0.0):
    W, H = 1920, 1080
    width = 0.32 * W * (1 + lean)
    cx, sy = 960.0, 0.62 * H
    r0 = (0.62 - 0.36) * H / (0.32 * W)
    ear_y = sy - r0 * (1 - neck) * width
    dy = width / 2 * math.tan(math.radians(tilt))
    ear_dx = 0.06 * W * (1 + lean)
    er = ear_dx * math.tan(math.radians(roll))
    lm = [LM(0.5, 0.9) for _ in range(33)]
    lm[P.L_SHOULDER] = LM((cx + width / 2) / W, (sy + dy) / H)
    lm[P.R_SHOULDER] = LM((cx - width / 2) / W, (sy - dy) / H)
    lm[P.L_EAR] = LM((cx + ear_dx) / W, (ear_y + er) / H)
    lm[P.R_EAR] = LM((cx - ear_dx) / W, (ear_y - er) / H)
    lm[P.NOSE] = LM(cx / W, (ear_y + (0.03 + look) * width) / H)
    return lm


def too_close_pose():
    lm = make_pose()
    for i in (P.L_SHOULDER, P.R_SHOULDER):
        lm[i] = LM(lm[i].x, 1.03)
    for i in (P.L_EAR, P.R_EAR, P.NOSE):
        lm[i] = LM(lm[i].x, lm[i].y + 0.2)
    return lm


def squeezed_pose():
    lm = make_pose()
    lm[P.L_SHOULDER] = LM(0.53, lm[P.L_SHOULDER].y)
    lm[P.R_SHOULDER] = LM(0.47, lm[P.R_SHOULDER].y)
    return lm


def chin_shoulders_pose():
    lm = make_pose()
    for i in (P.L_SHOULDER, P.R_SHOULDER):
        lm[i] = LM(0.5 + (lm[i].x - 0.5) * 0.7, lm[i].y - 0.18)
    return lm


def edge_pose():
    lm = make_pose()
    for i in (P.L_SHOULDER, P.R_SHOULDER, P.L_EAR, P.R_EAR, P.NOSE):
        lm[i] = LM(lm[i].x, lm[i].y + 0.33)
    return lm


POSES = {
    "upright": make_pose(),
    "neck": make_pose(neck=0.3),
    "tilt": make_pose(tilt=6),
    "lean": make_pose(lean=0.15),
    "roll": make_pose(roll=12),
    "phone": make_pose(neck=0.12, look=0.22),
    "too_close": too_close_pose(),
    "edge": edge_pose(),
    "squeezed": squeezed_pose(),
    "chin_shoulders": chin_shoulders_pose(),
    "away": None,
}


class Sim:
    def __init__(self):
        self.pose = "upright"
        self.connected = {0: True, 1: True}
        self.locked = False
        self.mic = False
        self.keys: list[int] = []
        self.events: list[tuple[float, str, object]] = []
        self.spawned: list[tuple[float, list[str]]] = []
        self.gopro: list[tuple[float, bool]] = []
        self.captures: dict[str, float] = {}
        self.captured: dict[str, Path] = {}
        self.results: list[tuple[bool, str]] = []
        self.marks: dict[str, float] = {}
        self.app: P.App | None = None
        self.grabbers: list[int] = []
        self.http: dict = {}

    def at(self, t: float, fn) -> None:
        self.events.append((t, fn.__name__ if hasattr(fn, "__name__") else "fn", fn))
        self.events.sort(key=lambda e: e[0])

    def check(self, ok: bool, text: str) -> None:
        self.results.append((bool(ok), text))
        print(("PASS " if ok else "FAIL ") + text, flush=True)

    def chimes(self, kind: str, since: float = 0.0, until: float = 1e12) -> int:
        return sum(1 for t, cmd in self.spawned if cmd[0] == "afplay" and cmd[1].endswith(f"_{kind}.wav") and since <= t <= until)

    def notes(self, since: float = 0.0) -> list[str]:
        return [cmd[2] for t, cmd in self.spawned if cmd[0] == "osascript" and t >= since]


SIM = Sim()


def tick(seconds: float) -> None:
    CLOCK.advance(seconds)
    while SIM.events and SIM.events[0][0] <= CLOCK.t:
        _, _, fn = SIM.events.pop(0)
        fn()


class FakeGrabber:
    def __init__(self, index: int, width, height, fps=None):
        self.index = index
        self.fid = 0
        SIM.grabbers.append(index)

    def latest(self):
        if not SIM.connected.get(self.index):
            return self.fid, None, 0.0
        self.fid += 1
        return self.fid, FRAME, CLOCK.mono

    def wait(self, timeout: float) -> None:
        pass

    def stop(self) -> None:
        pass


class FakeDetector:
    def __init__(self, model, width):
        pass

    def detect(self, frame):
        name = SIM.pose
        if name == "flicker":
            name = "upright" if int(CLOCK.mono / 0.6) % 2 == 0 else "too_close"
        lm = POSES[name]
        return None if lm is None else (lm, 1920, 1080)

    def close(self) -> None:
        pass


class FakeGoPro:
    def __init__(self, cfg):
        self.cfg = cfg
        self.on = None

    @property
    def enabled(self) -> bool:
        return bool(self.cfg["enabled"])

    def toggle(self) -> bool:
        self.cfg["enabled"] = not self.cfg["enabled"]
        return self.enabled

    def set_wanted(self, on: bool, now: float) -> None:
        if on != self.on:
            self.on = on
            SIM.gopro.append((CLOCK.t, on))

    def close(self) -> None:
        pass


class FakeLock:
    def locked(self) -> bool:
        return SIM.locked


class FakeCalls:
    def mic_in_use(self) -> bool:
        return SIM.mic


def fake_names() -> dict[int, str]:
    names = {0: "HERO9 Black", 1: "FaceTime HD Camera"}
    return {i: n for i, n in names.items() if SIM.connected.get(i)}


ORIGINAL_RENDER = P.Hud.render
DUMMY = np.zeros((600, 1024, 3), dtype=np.uint8)


def render(self, frame, landmarks, st, min_vis, now):
    due = [(name, t) for name, t in SIM.captures.items() if name not in SIM.captured and t - 4.0 <= CLOCK.t]
    if not due:
        return DUMMY
    img = ORIGINAL_RENDER(self, frame, landmarks, st, min_vis, now)
    for name, t in due:
        if CLOCK.t >= t:
            path = OUT / f"{len(SIM.captured) + 1:02d}_{name}.png"
            cv2.imwrite(str(path), img)
            SIM.captured[name] = path
            if SIM.app is not None:
                SIM.http.setdefault("states", {})[name] = json.loads(P.STATE_PATH.read_text())
    return img


def wait_key(ms: int = 0) -> int:
    tick(max(1, ms) / 1000.0)
    return SIM.keys.pop(0) if SIM.keys else -1


def patch() -> None:
    P.time = FakeTime
    P.HISTORY_PATH = WORK / "history.json"
    P.CAMERA_PROBE_S = 15.0
    P.STATE_PATH = WORK / ".state.json"
    P.COMMAND_PATH = WORK / ".commands.jsonl"
    P.FrameGrabber = FakeGrabber
    P.make_grabber = lambda index, width, height, fps=None, uid=None, backend="auto": FakeGrabber(index, width, height, fps)
    P.PoseDetector = FakeDetector
    P.GoProScreen = FakeGoPro
    P.ScreenLockProbe = FakeLock
    P.CallDetector = FakeCalls
    P.camera_names = fake_names
    P.probe_cameras = lambda *a, **k: [P.CameraInfo(i, 1920, 1080, False) for i in fake_names()]
    P.list_displays = lambda: []
    P.open_url = lambda url: SIM.http.setdefault("opened", []).append(url)
    P.login_enabled = lambda: SIM.http.get("login", True)
    P.set_login = lambda on: SIM.http.__setitem__("login", on) or True
    P.Alerter._spawn = staticmethod(lambda cmd: SIM.spawned.append((CLOCK.t, cmd)))
    P.Hud.render = render
    P.App.style_window = lambda self: setattr(self, "_styled", True)
    P.App.set_dock_icon = lambda self: None
    for name in ("namedWindow", "resizeWindow", "moveWindow", "setWindowProperty", "imshow", "destroyAllWindows", "setMouseCallback"):
        setattr(P.cv2, name, lambda *a, **k: None)
    P.cv2.waitKey = wait_key
    P.cv2.getWindowProperty = lambda *a, **k: 1.0


def key(ch: str):
    def press():
        SIM.keys.append(ord(ch))
    press.__name__ = f"key_{ch}"
    return press


def key_code(code: int):
    def press():
        SIM.keys.append(code)
    press.__name__ = f"key_{code}"
    return press


def pose(name: str):
    def set_pose():
        SIM.pose = name
        SIM.marks.setdefault(f"pose_{name}", CLOCK.t)
    set_pose.__name__ = f"pose_{name}"
    return set_pose


def command(payload: dict):
    def send():
        with P.COMMAND_PATH.open("a") as fh:
            fh.write(json.dumps(payload) + "\n")
    send.__name__ = f"cmd_{payload.get('cmd')}"
    return send


def click(x: int, y: int):
    def do_click():
        SIM.app.on_mouse(P.cv2.EVENT_MOUSEMOVE, x, y, 0, None)
        SIM.app.on_mouse(P.cv2.EVENT_LBUTTONUP, x, y, 0, None)
    do_click.__name__ = f"click_{x}_{y}"
    return do_click


def click_action(action: str):
    def do_click():
        pos = SIM.app.hud.button_center(action)
        if pos is None:
            SIM.check(False, f"button '{action}' is on screen")
            return
        SIM.app.on_mouse(P.cv2.EVENT_MOUSEMOVE, pos[0], pos[1], 0, None)
        SIM.app.on_mouse(P.cv2.EVENT_LBUTTONUP, pos[0], pos[1], 0, None)
    do_click.__name__ = f"click_{action}"
    return do_click


def capture(name: str, t: float) -> None:
    SIM.captures[name] = t


def state() -> dict:
    return json.loads(P.STATE_PATH.read_text())


def level_now():
    return SIM.app.level


def build_scenario() -> None:
    at = SIM.at
    check = SIM.check

    capture("01_not_calibrated", 0.8)
    at(1.0, key("c"))
    at(1.5, lambda: check(SIM.app.calib_until is not None, "C starts calibration"))

    def metrics_log_check():
        path = WORK / "metrics.csv"
        log = P.MetricsLog(path)
        log.write(10.0, P.GOOD, None, False, None, P.Metrics(neck_ratio=0.5, shoulder_y=0.6))
        log.write(10.5, P.BAD, "neck", False, None, None)
        log.write(11.2, P.BAD, "neck", False, None, None)
        log.close()
        rows = path.read_text().splitlines()
        check(len(rows) == 3 and rows[1].split(",")[1] == "good" and "0.5000" in rows[1] and rows[2].split(",")[2] == "neck", "metrics log writes one numbers-only row per second")

    at(2.0, metrics_log_check)
    at(5.0, lambda: check(SIM.app.baseline is not None and "neck_ratio" in SIM.app.baseline, "calibration saved a baseline after 3 s"))
    capture("02_good", 8.0)
    at(8.0, lambda: check(level_now() == P.GOOD, "upright posture shows Good"))
    at(9.5, lambda: check(SIM.app.hud.coach_issue is None and SIM.app.hud.coach_alpha < 0.05, "no how-to-sit card while Good"))

    at(10.0, pose("neck"))
    at(10.6, lambda: check(level_now() == P.GOOD, "slouch not shown before the 1.2 s hold (no flicker)"))
    at(11.6, lambda: check(level_now() == P.BAD, "head-down slouch shows Slouch after ~1.2 s"))
    capture("03_slouch_7s", 16.0)
    at(16.0, lambda: check(SIM.app.hud.coach_issue == "neck", "slouch shows the chin-back coach animation"))
    at(17.0, pose("upright"))
    at(18.0, lambda: check(level_now() == P.GOOD, "sitting up shows Good within 1 s"))
    at(25.0, lambda: check(SIM.chimes("slouch", 10, 25) == 0, "no chime when you sit up after 7 s of slouching"))
    at(25.5, lambda: check(any(on for t, on in SIM.gopro if 10 <= t <= 18), "GoPro front screen turned on during the slouch"))
    at(25.6, lambda: check(SIM.gopro[-1][1] is False, "GoPro front screen off again after sitting up"))
    capture("03b_after_fix", 26.0)
    at(26.0, lambda: check(SIM.app.hud.coach_alpha < 0.05, "how-to-sit card hidden again after sitting up"))

    at(30.0, pose("neck"))
    capture("04_slouch_panel", 36.0)
    at(36.0, lambda: check(state()["status"] == "slouch" and state()["slouch_s"] > 3, "menu-bar state reports slouch with its time"))
    at(46.0, lambda: check(SIM.chimes("slouch", 30, 46) == 1, "exactly one chime after 10 s of continuous slouching"))
    at(46.0, pose("upright"))
    at(60.0, lambda: check(SIM.app.history.today().get("slouch_alerts", 0) == 1, "slouch alert counted in today's history"))

    at(60.0, pose("tilt"))
    capture("05_check_shoulders", 66.0)
    at(66.0, lambda: check(level_now() == P.WARN and SIM.app.hud.coach_issue == "shoulders", "uneven shoulders shows Check with the shoulder animation"))
    at(70.0, pose("lean"))
    capture("06_check_lean", 76.0)
    at(76.0, lambda: check(level_now() == P.WARN and SIM.app.hud.coach_issue == "lean", "leaning in shows Check with the sit-back animation"))
    at(80.0, pose("roll"))
    capture("07_check_head_tilt", 86.0)
    at(86.0, lambda: check(level_now() == P.WARN and SIM.app.hud.coach_issue == "head_tilt", "head tilt shows Check with the head animation"))
    at(89.0, lambda: check(SIM.chimes("slouch", 60, 89) == 0, "Check (not Slouch) never chimes"))
    at(90.0, pose("upright"))

    at(100.0, pose("away"))
    capture("08_no_person", 103.0)
    at(103.0, lambda: check(level_now() is None and state()["status"] == "noperson", "leaving the frame shows No person"))
    at(105.0, pose("upright"))

    at(120.0, key("m"))
    at(121.0, lambda: check(SIM.app.alerter.muted and state()["muted"], "M mutes chimes"))
    at(125.0, pose("neck"))
    capture("09_slouch_muted", 138.0)
    at(141.0, pose("upright"))
    at(142.0, lambda: check(SIM.chimes("slouch", 120, 142) == 0, "muted: no chime during a long slouch"))
    at(142.5, key("m"))

    at(150.0, lambda: setattr(SIM, "mic", True))
    at(155.0, pose("neck"))
    at(160.0, lambda: check(SIM.app.alerter.silence_reason() == "On a call", "microphone in use shows 'On a call'"))
    at(171.0, pose("upright"))
    at(172.0, lambda: check(SIM.chimes("slouch", 150, 172) == 0, "on a call: no chime during a long slouch"))
    at(172.5, lambda: setattr(SIM, "mic", False))

    def quiet_on():
        now = P.dt.datetime.now()
        start = (now - P.dt.timedelta(hours=1)).strftime("%H:%M")
        end = (now + P.dt.timedelta(hours=1)).strftime("%H:%M")
        SIM.app.config["alerts"]["quiet_hours"] = {"enabled": True, "start": start, "end": end}

    at(180.0, quiet_on)
    at(185.0, pose("neck"))
    at(190.0, lambda: check(SIM.app.alerter.silence_reason() == "Quiet hours", "quiet hours active"))
    at(201.0, pose("upright"))
    at(202.0, lambda: check(SIM.chimes("slouch", 180, 202) == 0, "quiet hours: no chime during a long slouch"))
    at(202.5, lambda: SIM.app.config["alerts"]["quiet_hours"].__setitem__("enabled", False))

    def eye_check():
        check(SIM.app.history.today().get("eye_breaks", 0) >= 1, "20-20-20 eye break triggered after 20 min at the screen")
        check(SIM.chimes("eye") >= 1, "eye-break chime played")

    at(220.0, pose("phone"))
    at(223.0, lambda: check(level_now() == P.BAD and SIM.app.assessment.issue == "phone", "looking down at a phone is detected as 'phone'"))
    capture("09b_phone", 224.0)
    at(224.0, lambda: check(SIM.app.hud.coach_issue == "phone", "phone shows the lift-your-phone coach"))
    at(228.5, lambda: check(SIM.chimes("slouch", 220, 228.5) == 1, "phone chime comes after half the delay (5 s of 10)"))
    at(229.0, pose("upright"))
    at(232.0, lambda: check(SIM.app.history.top_issue(1) is not None, "issues still tracked after phone use"))
    at(234.0, pose("too_close"))
    at(240.0, lambda: check(level_now() is None and SIM.app.framing == "shoulders", "shoulders below the image: 'Can't see you', not Slouch"))
    at(240.2, lambda: check(state()["label"] == "Can't see you", "menu bar says Can't see you"))
    capture("09c_too_close", 240.5)
    at(252.0, lambda: check(SIM.chimes("slouch", 234, 252) == 0, "no chime while shoulders are out of view"))
    at(252.5, pose("upright"))

    flicker_levels: list = []
    at(256.0, pose("flicker"))
    for k in range(40):
        at(257.0 + k * 0.25, lambda: flicker_levels.append(level_now()))
    at(267.0, lambda: check(None not in flicker_levels, "shoulders flicker at the edge: no 'Can't see you' blinking"))
    old_baseline: dict = {}
    at(267.5, lambda: old_baseline.update(ref=SIM.app.baseline))
    at(268.0, key("c"))
    at(282.0, lambda: check(SIM.app.calib_until is None and SIM.app.baseline is not old_baseline["ref"], "Calibrate still works while shoulders flicker"))
    at(283.0, pose("upright"))
    at(285.0, pose("too_close"))
    at(286.0, lambda: check(level_now() is not None, "short loss of shoulders (1 s) keeps the last verdict"))
    at(288.5, lambda: check(level_now() is None and SIM.app.framing == "shoulders", "shoulders gone over 2 s: 'Can't see you'"))
    at(289.0, pose("upright"))
    at(291.0, pose("edge"))
    at(294.0, lambda: check(SIM.app.edge and SIM.app.build_hud_state(P.time.monotonic(), True).edge, "shoulders near the bottom edge: edge hint shown"))
    capture("09d_edge_hint", 294.5)
    edge_base: dict = {}
    at(291.4, lambda: edge_base.update(ref=SIM.app.baseline))
    at(291.5, key("c"))
    at(295.5, lambda: check(SIM.app.baseline is edge_base["ref"] and "Tilt the screen back" in (SIM.app.toast or ""), "calibrating with shoulders at the bottom edge is refused with a tip"))

    def calib_spread_check():
        still = [P.Metrics(shoulder_y=0.70, ear_y=0.40) for _ in range(10)]
        moving = [P.Metrics(shoulder_y=0.70 + (0.08 if i % 2 else 0), ear_y=0.40) for i in range(10)]
        check(P.calibration_problem(still, {"shoulder_y": 0.70}, "front") is None and "moved" in (P.calibration_problem(moving, {"shoulder_y": 0.74}, "front") or ""), "calibration refuses when you move during the 3 s")

    at(295.6, calib_spread_check)

    def guard_checks():
        base = {"shoulder_y": 0.80, "ear_y": 0.40, "shoulder_width": 0.40}
        guessed = P.Metrics(shoulder_y=0.64, ear_y=0.41, shoulder_width=0.27)
        shrug = P.Metrics(shoulder_y=0.66, ear_y=0.41, shoulder_width=0.40)
        check(P.implausible(guessed, base) and not P.implausible(shrug, base), "guessed chin shoulders are dropped, a real shrug is kept")
        check(P.turned_away(P.Metrics(shoulder_width=0.2), base) and not P.turned_away(P.Metrics(shoulder_width=0.3), base), "turned body (half-width shoulders) is not judged")
        f = P.StatusFilter(1.2)
        f.update(P.GOOD, 0.0)
        f.update(None, 1.0)
        early = f.update(P.BAD, 1.1)
        f.update(P.BAD, 1.5)
        late = f.update(P.BAD, 2.4)
        check(early is None and late == P.BAD, "coming back after a blank still waits the hold before Slouch")
        app = SIM.app
        saved = (app.camera_uid, app._probe_result, app._gone_asked, app.cameras)
        app.camera_uid = "uid-b"
        app._gone_asked = 1.0
        app._probe_result = (2.0, {0: "Cam", 1: "Cam"}, {0: "uid-a", 1: "uid-c"})
        gone = app.camera_gone(3.0)
        app._gone_asked = 1.0
        app._probe_result = (2.0, {0: "Cam", 1: "Cam"}, {0: "uid-a", 1: "uid-b"})
        kept = app.camera_gone(3.0)
        app._gone_asked = 1.0
        app._probe_result = (2.0, {}, {})
        blank = app.camera_gone(3.0)
        app.camera_uid, app._probe_result, app._gone_asked, app.cameras = saved
        check(blank is None, "an empty camera probe does not drop the working camera")
        check(gone is True and kept is False, "two cameras with the same name: unplugging ours is noticed by its unique ID")

    at(295.7, guard_checks)
    at(296.0, pose("upright"))
    at(298.0, lambda: check(not SIM.app.edge, "edge hint gone when sitting back"))
    at(300.0, pose("away"))
    at(301.0, key("c"))
    at(305.0, lambda: check(SIM.app.calib_until is not None, "calibration waits for you up to 10 s"))
    at(313.0, lambda: check(SIM.app.calib_until is None and "failed" in (SIM.app.toast or ""), "nobody in view for 10 s: calibration fails with a message"))
    at(316.0, pose("upright"))
    at(318.0, pose("squeezed"))
    at(321.0, lambda: check(level_now() is None and SIM.app.framing == "shoulders", "shoulders narrower than the head (bad guess): 'Can't see you', not Slouch"))
    at(322.0, pose("upright"))

    def one_camera_check():
        hud = SIM.app.hud
        st = SIM.app.build_hud_state(P.time.monotonic(), True)
        ORIGINAL_RENDER(hud, FRAME, None, dataclasses.replace(st, camera_choices=1), 0.5, P.time.monotonic())
        alone = hud.button_center("camera_menu")
        ORIGINAL_RENDER(hud, FRAME, None, dataclasses.replace(st, camera_choices=2), 0.5, P.time.monotonic())
        check(alone is None and hud.button_center("camera_menu") is not None, "only one camera: no camera menu in the top bar")
        cams = SIM.app.cameras
        SIM.app.cameras = {1: "FaceTime HD Camera"}
        rows = SIM.app.settings_rows()
        SIM.app.cameras = cams
        check(not any(r.get("label") == "Camera" for r in rows), "only one camera: no camera picker in Settings")

    at(322.5, one_camera_check)
    at(324.0, pose("chin_shoulders"))
    at(327.0, lambda: check(level_now() is None and SIM.app.framing == "shoulders", "shoulders jump up while ears stay (guessed on the chin): 'Can't see you', not Slouch"))
    at(328.0, pose("upright"))
    capture("10_eye_break", 1212.0)
    at(1240.0, eye_check)

    capture("11_stand_up", 2730.0)

    def break_check():
        check(SIM.chimes("break", 2600, 2740) >= 1, "stand-up chime after 45 min of sitting")
        check(any("stand up" in n for n in SIM.notes(2600)), "stand-up desktop notification sent")

    at(2740.0, break_check)
    at(2750.0, pose("away"))
    at(2890.0, lambda: check(SIM.app.session.sitting_seconds(CLOCK.mono) == 0, "2 min away resets the sitting timer"))
    at(2890.5, lambda: check(SIM.app.history.today().get("breaks", 0) >= 1, "time away counted as a break"))
    at(2891.0, pose("upright"))

    at(2900.0, key("p"))
    capture("12_paused", 2905.0)
    at(2905.0, lambda: check(SIM.app.paused == "manual" and SIM.app.grabber is None, "P pauses and releases the camera"))
    at(2905.2, lambda: check(SIM.app.framing_since is None, "pausing clears the Can't see you timer"))
    at(2906.0, lambda: check(SIM.gopro[-1][1] is False, "GoPro front screen off while paused"))
    at(2910.0, key("p"))
    at(2912.0, lambda: check(SIM.app.paused is None and SIM.app.grabber is not None, "P resumes and reopens the camera"))

    at(2920.0, lambda: setattr(SIM, "locked", True))
    capture("13_locked", 2926.0)
    at(2926.0, lambda: check(SIM.app.paused == "locked", "locking the Mac pauses"))
    at(2930.0, lambda: setattr(SIM, "locked", False))
    at(2934.0, lambda: check(SIM.app.paused is None, "unlocking resumes"))

    at(2940.0, command({"cmd": "pause", "minutes": 30}))
    capture("14_paused_30min", 2945.0)
    at(2945.0, lambda: check(SIM.app.paused == "timed" and state()["status"] == "paused", "menu 'Pause for 30 min' pauses"))
    at(2940.0 + 1805.0, lambda: check(SIM.app.paused is None, "timed pause ends by itself after 30 min"))

    t = 4760.0
    at(t, key("h"))
    capture("15_history", t + 2)
    at(t + 3, lambda: check(SIM.app.tab == "history", "H opens the History tab"))
    at(t + 4, key("h"))
    at(t + 5, lambda: check(SIM.app.tab == "dashboard", "H again goes back to the dashboard"))
    at(t + 6, key("?"))
    capture("16_keys_help", t + 8)
    at(t + 9, key("?"))

    capture("17_buttons", t + 14)
    capture("17b_paused_buttons", t + 28)
    at(t + 12, click_action("mute"))
    at(t + 12.04, lambda: check(SIM.app.alerter.muted, "Mute click takes effect within 40 ms"))
    at(t + 13, lambda: check(SIM.app.alerter.muted, "clicking the Mute button mutes"))
    at(t + 15, click_action("mute"))
    at(t + 16, lambda: check(not SIM.app.alerter.muted, "clicking Unmute unmutes"))
    at(t + 17.5, lambda: check(SIM.app.hud.button_center("calibrate") is None, "no Calibrate button while calibration is fine"))
    at(t + 18, key("c"))
    at(t + 19, lambda: check(SIM.app.calib_until is not None, "C starts calibration from the dashboard"))
    at(t + 24, click_action("pause"))
    at(t + 25, lambda: check(SIM.app.paused == "manual", "clicking Pause pauses"))
    at(t + 26, click_action("pause"))
    at(t + 27, lambda: check(SIM.app.paused is None, "clicking Resume resumes"))

    capture("18_settings", t + 31)
    at(t + 28.2, key("i"))
    capture("18a_info", t + 28.4)
    at(t + 28.5, lambda: check(SIM.app.tab == "info", "I opens the Info tab"))
    at(t + 28.7, key("i"))
    at(t + 29, click_action("tab:settings"))
    at(t + 30, lambda: check(SIM.app.tab == "settings", "clicking the Settings tab opens settings"))
    at(t + 31.5, click_action("set:alerts.slouch_alert_s:+"))
    at(t + 32, lambda: check(SIM.app.config["alerts"]["slouch_alert_s"] == 15, "Settings + raises the chime delay to 15 s"))
    at(t + 32.2, click_action("set:sensitivity:=high"))
    at(t + 32.6, lambda: check(abs(SIM.app.config["posture"]["neck_drop_warn"] - 0.084) < 1e-6, "Sensitivity High tightens the thresholds"))
    at(t + 32.8, click_action("set:sensitivity:=normal"))
    at(t + 32.85, click_action("set:sound_style:=music_box"))
    at(t + 32.9, lambda: check(SIM.app.config["alerts"]["sound"] == "music_box" and SIM.spawned[-1][1][1].endswith("music_box_slouch.wav"), "picking Music box saves it and plays a preview"))
    at(t + 32.95, click_action("set:sound_style:=bubbles"))
    at(t + 32.955, lambda: check(SIM.app.config["display"]["camera_view"] == "figure", "camera tile defaults to the figure view"))
    at(t + 32.96, click_action("set:camera_view:=photo"))
    at(t + 32.985, lambda: check(SIM.app.config["display"]["camera_view"] == "photo", "Camera tile: Photo switches to the camera image"))
    at(t + 32.995, click_action("set:camera_view:=figure"))
    at(t + 33.0, click_action("set:sound"))
    at(t + 33.2, lambda: check(SIM.app.alerter.muted, "Sound switch off mutes"))
    at(t + 33.4, click_action("set:sound"))
    at(t + 33.5, click_action("set:alerts.quiet_hours.enabled"))
    at(t + 33.6, lambda: check(SIM.app.config["alerts"]["quiet_hours"]["enabled"], "Quiet hours switch turns on"))
    at(t + 33.7, click_action("set:alerts.quiet_hours.enabled"))
    at(t + 33.75, lambda: SIM.app.config["alerts"]["quiet_hours"].__setitem__("start", "22:00"))
    at(t + 33.8, click_action("set:quiet.start:+"))
    at(t + 33.9, lambda: check(SIM.app.config["alerts"]["quiet_hours"]["start"] == "23:00", "Quiet from + moves the start to 23:00"))
    at(t + 34.0, lambda: check(json.loads((WORK / "config.json").read_text())["alerts"]["slouch_alert_s"] == 15, "settings are saved to config.json"))
    at(t + 34.2, click_action("set:camera:=1"))
    at(t + 34.4, lambda: check(SIM.app.switch_requested or SIM.grabbers[-1] == 1, "choosing FaceTime in settings asks for a camera switch"))
    at(t + 35, click_action("tab:dashboard"))
    at(t + 35.5, lambda: check(SIM.app.hud.tile_mode == "figure", "dashboard camera tile draws the figure, not the photo"))
    at(t + 35.6, key("v"))
    capture("18b_peek_photo", t + 36.5)
    capture("18c_figure_again", t + 44.9)
    at(t + 36.6, lambda: check(SIM.app.hud.tile_mode == "photo", "V peeks at the real camera"))
    at(t + 45.0, lambda: check(SIM.app.hud.tile_mode == "figure", "photo peek ends by itself after 8 s"))

    def native_icon_check():
        light = P.native_icon(P.NATIVE_INK["light"], P.C_GOOD)
        dark = P.native_icon(P.NATIVE_INK["dark"], None)
        bob = light[22, 18]
        check(bob[3] > 200 and abs(int(bob[1]) - P.C_GOOD[1]) < 20 and dark[22, 18][3] == 0 and dark[10, 18][3] > 0 and light[4, 18][0] < 60, "native icon: bob filled by status color, white outline when paused")

    at(t + 45.5, native_icon_check)

    def packaged_paths_check():
        saved = (P.FROZEN, os.environ.pop("PLUMBLINE_HOME", None), P.BUNDLED_MODELS_DIR, P.MODELS_DIR)
        try:
            P.FROZEN = True
            home = P.data_home()
            want = Path.home() / "Library" / "Application Support" / "Plumbline" if P.SYSTEM == "Darwin" else home
            P.FROZEN = False
            dev = P.data_home()
            os.environ["PLUMBLINE_HOME"] = str(WORK / "elsewhere")
            env = P.data_home()
            bundled = WORK / "bundled_models"
            bundled.mkdir(exist_ok=True)
            (bundled / "pose_landmarker_lite.task").write_bytes(b"x")
            P.BUNDLED_MODELS_DIR, P.MODELS_DIR = bundled, WORK / "no_models"
            model = P.ensure_model("lite")
        finally:
            P.FROZEN, home_env, P.BUNDLED_MODELS_DIR, P.MODELS_DIR = saved
            os.environ.pop("PLUMBLINE_HOME", None)
            if home_env is not None:
                os.environ["PLUMBLINE_HOME"] = home_env
        check(home == want and dev == P.ROOT and env == WORK / "elsewhere" and model.parent == bundled, "packaged app keeps data in Application Support and uses the bundled model")

    at(t + 45.6, packaged_paths_check)
    at(t + 36, lambda: check(SIM.grabbers[-1] == 1, "camera switched to FaceTime after choosing it"))
    at(t + 36.1, lambda: check(SIM.app.recalibrate_hint() == "New camera. Recalibrate?", "switching camera asks to recalibrate"))
    capture("19b_recalibrate_button", t + 38.4)
    at(t + 38.5, lambda: check(SIM.app.hud.button_center("calibrate") is not None, "new camera: blue Recalibrate button appears"))
    at(t + 38.0, lambda: check(state()["status"] == "recalibrate" and SIM.app.build_hud_state(P.time.monotonic(), True).level is None, "new camera: shows Recalibrate, no posture verdict"))
    at(t + 36.2, lambda: check(not SIM.app.using_gopro() and (not SIM.gopro or SIM.gopro[-1][1] is False), "GoPro screen alerts are off while using FaceTime"))
    at(t + 40, command({"cmd": "camera_auto"}))
    at(t + 46, lambda: check(SIM.grabbers[-1] == 0, "Auto camera goes back to the GoPro"))
    at(t + 46.2, lambda: check(SIM.app.recalibrate_hint() is None, "back on the calibrated camera: no recalibrate hint"))
    at(t + 47.0, click_action("camera_menu"))
    capture("19a_camera_menu", t + 47.3)
    at(t + 47.2, lambda: check(SIM.app.camera_menu_open, "clicking the camera name opens the camera menu"))
    at(t + 47.4, key_code(27))
    at(t + 47.5, lambda: check(SIM.app.camera_menu_open is False and not SIM.app.quit_requested, "Esc closes the camera menu (does not quit)"))
    at(t + 47.7, click_action("camera_menu"))
    at(t + 48.0, click_action("camsel:auto"))
    at(t + 48.2, lambda: check(not SIM.app.camera_menu_open and SIM.app.config["camera"]["auto_select"], "picking Auto in the menu closes it and keeps Auto"))

    at(t + 50, lambda: SIM.connected.__setitem__(0, False))
    at(t + 70, lambda: check(SIM.grabbers[-1] == 1 and state()["status"] != "waiting", "unplugging the GoPro: Auto falls back to the FaceTime camera"))
    at(t + 71, lambda: check(SIM.app.camera_choices() == 1, "only FaceTime left: camera menu hidden"))
    at(t + 72, lambda: SIM.connected.__setitem__(0, True))
    at(t + 92, lambda: check(SIM.grabbers[-1] == 0, "plugging the GoPro back in: Auto switches to it by itself"))

    def hide_click():
        SIM.app.menubar_alive = lambda: True
        click_action("hide")()

    capture("18_before_hide", t + 93)
    at(t + 93.5, hide_click)
    at(t + 94.5, lambda: check(not SIM.app.window_visible, "clicking Hide window hides the mini screen"))
    def unhide():
        del SIM.app.menubar_alive
        SIM.app.window_visible = True

    at(t + 94.6, unhide)
    at(t + 95.5, command({"cmd": "settings"}))
    at(t + 96.5, lambda: check(SIM.app.tab == "settings", "menu 'Settings' opens the Settings tab"))
    at(t + 96.8, command({"cmd": "how_to_sit"}))
    capture("19_how_to_sit", t + 98.5)
    at(t + 98.5, lambda: check(SIM.app.tab == "dashboard" and SIM.app.demo_until is not None, "menu 'How to sit' plays the demo on the dashboard"))
    at(t + 99.2, command({"cmd": "toggle_window"}))
    at(t + 100, lambda: check(not SIM.app.window_open and state()["window_visible"] is False, "menu 'Hide mini screen' closes the window"))
    at(t + 100.5, command({"cmd": "toggle_window"}))
    at(t + 102, lambda: check(SIM.app.window_open, "menu 'Show mini screen' opens it again"))

    def history_checks():
        day = SIM.app.history.today()
        check(sum(sum(v) for v in day.get("slots", {}).values()) > 2500, "24 h strip has half-hour data")
        check("neck" in day.get("issues", {}) and "shoulders" in day.get("issues", {}), "issues are tracked for 'most common issue'")
        summary = SIM.app.history.week_summary() or ""
        check("Good posture:" in summary and "Breaks:" in summary, "weekly summary text is built")

    at(t + 103, history_checks)
    at(t + 110, command({"cmd": "quit"}))


def menubar_checks(states: dict) -> None:
    try:
        import menubar as M
    except Exception as exc:
        SIM.check(False, f"menu bar module loads ({exc})")
        return
    P.make_menubar_icons()
    menu = M.PlumblineMenu(0)
    M.STATE_PATH = WORK / "mb_state.json"

    def feed(st: dict) -> None:
        st = dict(st, ts=real_time.time())
        M.STATE_PATH.write_text(json.dumps(st))
        menu.refresh(None)

    if "02_good" in states:
        feed(states["02_good"])
        SIM.check(Path(menu.icon).name.startswith("native_good_"), "menu-bar icon: outline bob with a green dot when Good")
        SIM.check(menu.pause30_item._menuitem.isHidden() is False and menu.resume_item._menuitem.isHidden(), "menu shows Pause, hides Resume while running")
    if "04_slouch_panel" in states:
        feed(states["04_slouch_panel"])
        SIM.check(Path(menu.icon).name.startswith("native_slouch_"), f"menu-bar icon has a red dot while slouching ({Path(menu.icon).name})")
        SIM.check(menu.status_item._menuitem.attributedTitle().string() == "Slouch", "menu header says Slouch")
    if "12_paused" in states:
        feed(states["12_paused"])
        SIM.check(Path(menu.icon).name.startswith("native_none_"), "menu-bar icon has no dot while paused")
        SIM.check(menu.pause30_item._menuitem.isHidden() and not menu.resume_item._menuitem.isHidden(), "menu shows Resume, hides Pause while paused")


def main() -> None:
    patch()
    cfg = copy.deepcopy(P.DEFAULT_CONFIG)
    cfg["calibration"]["baselines"] = {}
    SIM.check(cfg["alerts"]["slouch_alert_s"] == 30, "default chime delay is 30 s")
    SIM.check(cfg["alerts"]["break_after_min"] == 30, "default stand-up reminder is 30 min")
    w = P.StillWatch(90)
    still = P.Metrics(mid_x=0.5, ear_y=0.4, shoulder_y=0.7)
    for t in range(0, 1500, 10):
        w.update(still, t)
    fired = w.due(1500, 1500)
    w.update(P.Metrics(mid_x=0.56, ear_y=0.4, shoulder_y=0.7), 1510)
    SIM.check(fired and not w.due(1520, 1500), "still 25 min fires once, a real move resets it")
    class _L:
        def __init__(self, y): self.x, self.y, self.visibility = 0.5, y, 0.99
    def _lm(y):
        pts = [_L(0.5) for _ in range(33)]
        pts[P.L_SHOULDER] = _L(y); pts[P.R_SHOULDER] = _L(y)
        return pts
    SIM.check(P.near_edge(_lm(0.93), "front") and P.near_edge(_lm(0.90), "front", True) and not P.near_edge(_lm(0.90), "front"), "edge tip has hysteresis, no blinking at the line")
    import tempfile, datetime as _dt
    h = P.History(Path(tempfile.mkdtemp()) / "h.json")
    for back in (1, 2, 3):
        h.days[(_dt.date.today() - _dt.timedelta(days=back)).isoformat()] = {"good_s": 900, "warn_s": 100, "bad_s": 0}
    well = h.doing_well()
    h.days[(_dt.date.today() - _dt.timedelta(days=2)).isoformat()]["bad_s"] = 900
    SIM.check(well and not h.doing_well(), "chimes fade only after 3 days at 80%+")
    h.add_time(P.WARN, 30, "neck")
    h.add_time(P.WARN, 30, "shoulders")
    SIM.check(h.today()["bent_s"] == 30, "head-down minutes count neck, not shoulders")
    cam = copy.deepcopy(cfg["camera"])
    phone_names = {0: "FaceTime HD Camera", 1: "Yethu's iPhone Desk View Camera", 2: "Yethu's iPhone Camera"}
    SIM.check(P.resolve_camera(cam, 6, phone_names) == 2, "Auto picks the iPhone (not Desk View, not FaceTime) when no GoPro")
    SIM.check(P.resolve_camera(cam, 6, {**phone_names, 3: "HERO9 Black"}) == 3, "Auto still prefers the GoPro over the iPhone")
    SIM.check(P.resolve_camera(cam, 6, {0: "FaceTime HD Camera", 1: "Yethu's iPhone Desk View Camera"}) == 0, "Desk View is never used; Auto falls back to FaceTime")
    SIM.check(P.resolve_camera(cam, 6, {1: "Yethu's iPhone Desk View Camera"}) is None, "Desk View alone is never used")
    SIM.check(P.camera_label("Yethu's iPhone Camera") == "iPhone" and P.camera_label("HERO9 Black") == "HERO9", "camera buttons say iPhone / HERO9")
    old = WORK / "old_config.json"
    old.write_text(json.dumps({"camera": {"ignore_words": ["facetime", "built-in", "desk view", "iphone"]}}))
    SIM.check("iphone" not in P.load_config(old)["camera"]["ignore_words"], "old configs stop ignoring the iPhone")
    cfg["alerts"]["slouch_alert_s"] = 10
    cfg["alerts"]["muted"] = False
    cfg["alerts"]["quiet_hours"]["enabled"] = False
    config_path = WORK / "config.json"
    P.save_config(config_path, cfg)
    config = P.load_config(config_path)
    build_scenario()
    app = P.App(config, config_path, 6)
    SIM.app = app
    started = real_time.time()
    try:
        while True:
            index = app.wait_for_camera()
            if index is None:
                break
            result = app.run(index)
            if result == "quit":
                break
            if CLOCK.t > 6000:
                SIM.check(False, "simulation ran past its end")
                break
    except Exception:
        traceback.print_exc()
        SIM.check(False, "app crashed during the simulation")
    finally:
        app.shutdown()
    SIM.check(not SIM.events, f"all scenario steps ran ({len(SIM.events)} left)")
    menubar_checks(SIM.http.get("states", {}))
    passed = sum(ok for ok, _ in SIM.results)
    print(f"\n{passed}/{len(SIM.results)} checks passed, simulated {CLOCK.t / 60:.0f} min in {real_time.time() - started:.0f} s")
    print(f"screenshots: {OUT}")
    sys.exit(0 if passed == len(SIM.results) else 1)


if __name__ == "__main__":
    main()
