#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import rumps
from AppKit import NSApplication, NSAttributedString, NSColor, NSFont, NSFontAttributeName, NSBaselineOffsetAttributeName, NSForegroundColorAttributeName

ROOT = Path(__file__).resolve().parent
STATE_PATH = ROOT / ".state.json"
COMMAND_PATH = ROOT / ".commands.jsonl"
ICONS = ROOT / "menubar_icons"
ICON_FOR = {
    "good": "good",
    "check": "check",
    "slouch": "slouch",
    "calibrating": "check",
    "paused": "paused",
    "waiting": "waiting",
    "nocam": "waiting",
    "noperson": "waiting",
}
ACCESSORY_POLICY = 1
ICON_POINTS = 15
TITLE_POINTS = 11
PREFS_PATH = ROOT / ".menubar.json"
STATUS_RGB = {
    "good": (0x3D, 0xDC, 0x97),
    "check": (0xFF, 0xB5, 0x47),
    "calibrating": (0xFF, 0xB5, 0x47),
    "slouch": (0xFF, 0x6B, 0x5E),
}


def rich(item, text: str, size: float = 13, weight: float = 0.0, rgb=None, secondary: bool = False) -> None:
    if rgb is not None:
        color = NSColor.colorWithSRGBRed_green_blue_alpha_(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, 1.0)
    else:
        color = NSColor.secondaryLabelColor() if secondary else NSColor.labelColor()
    attrs = {NSFontAttributeName: NSFont.menuFontOfSize_(size) if weight == 0 else NSFont.systemFontOfSize_weight_(size, weight), NSForegroundColorAttributeName: color}
    item._menuitem.setAttributedTitle_(NSAttributedString.alloc().initWithString_attributes_(text, attrs))


def hide(item, hidden: bool) -> None:
    item._menuitem.setHidden_(hidden)


def fmt(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def send(cmd: str, **extra) -> None:
    with COMMAND_PATH.open("a") as fh:
        fh.write(json.dumps({"cmd": cmd, **extra}) + "\n")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class PlumblineMenu(rumps.App):
    def __init__(self, parent_pid: int):
        super().__init__("Plumbline", icon=str(ICONS / "waiting.png"), template=False, quit_button=None)
        self.parent_pid = parent_pid
        self.state: dict = {}
        self.sized = False
        self.shown_title: str | None = None
        self.show_pct = self.load_prefs().get("show_pct", False)
        self.pct_item = rumps.MenuItem("Show % in menu bar", callback=self.toggle_pct)
        self.pct_item.state = int(self.show_pct)
        self.camera_signature: tuple = ()
        self.status_item = rumps.MenuItem("Starting...")
        self.detail_item = rumps.MenuItem("")
        self.today_item = rumps.MenuItem("")
        self.sitting_item = rumps.MenuItem("")
        self.window_item = rumps.MenuItem("Show mini screen", callback=lambda _: send("toggle_window"), key="1")
        self.calibrate_item = rumps.MenuItem("Calibrate now", callback=lambda _: send("calibrate"))
        self.history_item = rumps.MenuItem("History\u2026", callback=lambda _: send("history"))
        self.camera_header = rumps.MenuItem("Camera")
        self.pause30_item = rumps.MenuItem("Pause for 30 min", callback=lambda _: send("pause", minutes=30))
        self.pause_tomorrow_item = rumps.MenuItem("Pause until tomorrow", callback=lambda _: send("pause", until="tomorrow"))
        self.resume_item = rumps.MenuItem("Resume now", callback=lambda _: send("resume"))
        self.mute_item = rumps.MenuItem("Mute chimes", callback=lambda _: send("mute"))
        self.gopro_item = rumps.MenuItem("GoPro front-screen alerts", callback=lambda _: send("gopro"))
        self.login_item = rumps.MenuItem("Start at login", callback=lambda _: send("login"))
        self.weekly_item = rumps.MenuItem("This week's summary\u2026", callback=self.show_week)
        self.settings_item = rumps.MenuItem("Settings\u2026", callback=lambda _: send("settings"), key=",")
        self.quit_item = rumps.MenuItem("Quit Plumbline", callback=self.quit, key="q")
        for item in (self.status_item, self.detail_item, self.today_item, self.sitting_item):
            item.set_callback(None)
        self.build_menu([])

    def build_menu(self, cameras: list[tuple[str, str]]) -> None:
        self.menu.clear()
        camera_items = [rumps.MenuItem("Auto (prefer GoPro)", callback=lambda _: send("camera_auto"))]
        for index, name in cameras:
            camera_items.append(rumps.MenuItem(name, callback=lambda _, i=index: send("camera", index=int(i))))
        self.camera_items = camera_items
        self.menu = [
            self.status_item,
            self.detail_item,
            self.today_item,
            self.sitting_item,
            None,
            self.window_item,
            self.calibrate_item,
            self.history_item,
            None,
            self.camera_header,
            *camera_items,
            None,
            self.pause30_item,
            self.pause_tomorrow_item,
            self.resume_item,
            self.mute_item,
            self.gopro_item,
            None,
            self.login_item,
            self.pct_item,
            self.weekly_item,
            self.settings_item,
            self.quit_item,
        ]
        self.camera_header.set_callback(None)

    def set_icon(self, path: Path) -> None:
        self.icon = str(path)
        if self._icon_nsimage is not None:
            self._icon_nsimage.setSize_((ICON_POINTS, ICON_POINTS))
            try:
                self._nsapp.setStatusBarIcon()
            except AttributeError:
                pass

    @staticmethod
    def load_prefs() -> dict:
        try:
            return json.loads(PREFS_PATH.read_text())
        except (OSError, ValueError):
            return {}

    def toggle_pct(self, _) -> None:
        self.show_pct = not self.show_pct
        self.pct_item.state = int(self.show_pct)
        PREFS_PATH.write_text(json.dumps({"show_pct": self.show_pct}))
        self.shown_title = None

    def set_title(self, text: str) -> None:
        if text == self.shown_title:
            return
        try:
            button = self._nsapp.nsstatusitem.button()
        except AttributeError:
            return
        self.shown_title = text
        button.setImagePosition_(2)
        if not text:
            button.setTitle_("")
            return
        attrs = {
            NSFontAttributeName: NSFont.monospacedDigitSystemFontOfSize_weight_(TITLE_POINTS, 0.23),
            NSBaselineOffsetAttributeName: 0.5,
        }
        button.setAttributedTitle_(NSAttributedString.alloc().initWithString_attributes_(" " + text, attrs))

    def show_week(self, _) -> None:
        text = self.state.get("week_summary") or "Not enough posture data yet. Check back after a day at your desk."
        rumps.alert(title="This week", message=text, ok="OK")

    def quit(self, _) -> None:
        send("quit")
        rumps.quit_application()

    @rumps.timer(1)
    def refresh(self, _) -> None:
        NSApplication.sharedApplication().setActivationPolicy_(ACCESSORY_POLICY)
        if self.parent_pid and not alive(self.parent_pid):
            rumps.quit_application()
            return
        try:
            state = json.loads(STATE_PATH.read_text())
        except (OSError, ValueError):
            return
        if time.time() - state.get("ts", 0) > 15:
            self.set_icon(ICONS / "waiting.png")
            self.set_title("")
            rich(self.status_item, "Plumbline not responding", 14, 0.4)
            return
        self.state = state
        status = state.get("status", "waiting")
        icon = ICONS / f"{ICON_FOR.get(status, 'waiting')}.png"
        if str(icon) != self.icon or not self.sized:
            self.sized = True
            self.set_icon(icon)
        pct = state.get("today_pct")
        if status == "slouch" and state.get("slouch_s", 0) > 0:
            self.set_title(fmt(state["slouch_s"]))
        elif status == "paused":
            self.set_title("")
        elif status in ("waiting", "nocam"):
            self.set_title("")
        else:
            self.set_title("" if pct is None or not self.show_pct else f"{pct:.0f}%")

        rich(self.status_item, state.get("label", ""), 15, 0.5, STATUS_RGB.get(status))
        detail = state.get("tip") or ""
        if status in ("good", "check") and state.get("streak_s", 0) >= 60:
            detail = f"Streak {fmt(state['streak_s'])} \u00b7 {detail}" if detail else f"Streak {fmt(state['streak_s'])}"
        elif status == "paused" and state.get("pause_until"):
            detail = "Until " + time.strftime("%a %H:%M", time.localtime(state["pause_until"]))
        silence = state.get("silence")
        if silence and silence != "Muted":
            detail = f"{detail} ({silence.lower()})" if detail else silence
        rich(self.detail_item, detail.replace(" - ", " \u2013 ") or " ")
        hide(self.detail_item, not detail)
        rich(self.today_item, "Today: " + ("not enough data yet" if pct is None else f"{pct:.0f}% good posture"), secondary=True)
        rich(self.sitting_item, f"Sitting {fmt(state.get('sit_s', 0))} \u00b7 break at {fmt(state.get('break_s', 0))}", secondary=True)
        hide(self.sitting_item, status in ("paused", "waiting", "nocam"))

        cameras = sorted(state.get("cameras", {}).items(), key=lambda kv: int(kv[0]))
        signature = tuple(cameras)
        if signature != self.camera_signature:
            self.camera_signature = signature
            self.build_menu(cameras)
        auto = state.get("auto_camera", True)
        current = state.get("camera_index")
        self.camera_items[0].state = int(auto)
        for item, (index, name) in zip(self.camera_items[1:], cameras):
            in_use = current is not None and int(index) == int(current)
            item.state = int(not auto and in_use)
            item.title = f"{name} \u00b7 in use" if in_use else name

        paused = bool(state.get("paused"))
        self.window_item.title = "Hide mini screen" if state.get("window_visible") else "Show mini screen"
        hide(self.resume_item, not paused or state.get("paused") == "locked")
        hide(self.pause30_item, paused)
        hide(self.pause_tomorrow_item, paused)
        hide(self.calibrate_item, paused or status in ("waiting", "nocam"))
        self.mute_item.state = int(bool(state.get("muted")))
        self.gopro_item.state = int(bool(state.get("gopro_screen")))
        self.login_item.state = int(bool(state.get("login")))
        self.login_item.set_callback((lambda _: send("login")) if state.get("login_available") else None)
        self.settings_item.set_callback((lambda _: send("settings")) if state.get("settings") else None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=int, default=0)
    args = parser.parse_args()
    NSApplication.sharedApplication().setActivationPolicy_(ACCESSORY_POLICY)
    PlumblineMenu(args.parent).run()


if __name__ == "__main__":
    main()
