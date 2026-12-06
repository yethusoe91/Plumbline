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
    "recalibrate": "waiting",
    "paused": "paused",
    "waiting": "waiting",
    "nocam": "waiting",
    "noperson": "waiting",
}
ACCESSORY_POLICY = 1
ICON_POINTS = 15
LIVE_POINTS = 22
SLOUCH_STEPS = 6
TITLE_POINTS = 11
FIGURE_POINTS = (172, 112)
STATUS_RGB = {
    "good": (0x3D, 0xDC, 0x97),
    "check": (0xFF, 0xB5, 0x47),
    "calibrating": (0xFF, 0xB5, 0x47),
    "slouch": (0xFF, 0x6B, 0x5E),
    "recalibrate": (0x7C, 0xC4, 0xFF),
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
        self.figure_item = rumps.MenuItem("")
        self.figure_shown: str | None = None
        self.status_item = rumps.MenuItem("Starting\u2026")
        self.detail_item = rumps.MenuItem("")
        self.today_item = rumps.MenuItem("")
        self.sitting_item = rumps.MenuItem("")
        self.window_item = rumps.MenuItem("Show mini screen", callback=lambda _: send("toggle_window"))
        self.calibrate_item = rumps.MenuItem("Calibrate now", callback=lambda _: send("calibrate"))
        self.history_item = rumps.MenuItem("History", callback=lambda _: send("history"))
        self.pause30_item = rumps.MenuItem("Pause for 30 min", callback=lambda _: send("pause", minutes=30))
        self.pause_tomorrow_item = rumps.MenuItem("Pause until tomorrow", callback=lambda _: send("pause", until="tomorrow"))
        self.resume_item = rumps.MenuItem("Resume now", callback=lambda _: send("resume"))
        self.mute_item = rumps.MenuItem("Mute chimes", callback=lambda _: send("mute"))
        self.sit_item = rumps.MenuItem("How to sit\u2026", callback=lambda _: send("how_to_sit"))
        self.settings_item = rumps.MenuItem("Settings\u2026", callback=lambda _: send("settings"), key=",")
        self.quit_item = rumps.MenuItem("Quit Plumbline", callback=self.quit, key="q")
        for item in (self.figure_item, self.status_item, self.detail_item, self.today_item, self.sitting_item):
            item.set_callback(None)
        hide(self.figure_item, True)
        self.menu = [
            self.figure_item,
            self.status_item,
            self.detail_item,
            self.today_item,
            self.sitting_item,
            None,
            self.window_item,
            self.calibrate_item,
            self.history_item,
            None,
            self.pause30_item,
            self.pause_tomorrow_item,
            self.resume_item,
            self.mute_item,
            None,
            self.sit_item,
            self.settings_item,
            self.quit_item,
        ]

    def set_icon(self, path: Path, points: float = ICON_POINTS) -> None:
        self.icon = str(path)
        if self._icon_nsimage is not None:
            self._icon_nsimage.setSize_((points, points))
            try:
                self._nsapp.setStatusBarIcon()
            except AttributeError:
                pass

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
        live = state.get("live_icon")
        if live and Path(live).exists():
            icon = Path(live)
        elif status == "slouch":
            limit = max(1.0, float(state.get("slouch_alert_s", 10)))
            step = min(SLOUCH_STEPS, int(SLOUCH_STEPS * state.get("slouch_s", 0) / limit) + 1)
            candidate = ICONS / f"slouch_{step}.png"
            if candidate.exists():
                icon = candidate
        if str(icon) != self.icon or not self.sized:
            self.sized = True
            self.set_icon(icon, LIVE_POINTS if ".menubar_live_" in str(icon) else ICON_POINTS)
        pct = state.get("today_pct")
        if status == "paused":
            self.set_title("")
        elif status in ("waiting", "nocam"):
            self.set_title("")
        else:
            self.set_title("" if pct is None or not state.get("show_pct") else f"{pct:.0f}%")

        figure = state.get("figure_img")
        if figure and Path(figure).exists():
            if figure != self.figure_shown:
                self.figure_item.set_icon(figure, dimensions=FIGURE_POINTS, template=False)
                self.figure_shown = figure
            hide(self.figure_item, False)
        else:
            hide(self.figure_item, True)
        rich(self.status_item, state.get("label", ""), 15, 0.5, STATUS_RGB.get(status))
        detail = state.get("tip") or ""
        if status in ("good", "check") and state.get("streak_s", 0) >= 60:
            detail = f"Streak {fmt(state['streak_s'])} \u00b7 {detail}" if detail else f"Streak {fmt(state['streak_s'])}"
        elif status == "paused" and state.get("pause_until"):
            detail = "Until " + time.strftime("%a %H:%M", time.localtime(state["pause_until"]))
        if state.get("moved") and status in ("good", "check", "slouch"):
            detail = "You moved? Recalibrate for correct alerts"
        silence = state.get("silence")
        if silence and silence != "Muted":
            detail = f"{detail} ({silence.lower()})" if detail else silence
        rich(self.detail_item, detail.replace(" - ", " \u2013 ") or " ")
        hide(self.detail_item, not detail)
        rich(self.today_item, "Today: " + ("not enough data yet" if pct is None else f"{pct:.0f}% good posture"), secondary=True)
        rich(self.sitting_item, f"Sitting {fmt(state.get('sit_s', 0))} \u00b7 break at {fmt(state.get('break_s', 0))}", secondary=True)
        hide(self.sitting_item, status in ("paused", "waiting", "nocam"))

        paused = bool(state.get("paused"))
        self.window_item.title = "Hide mini screen" if state.get("window_visible") else "Show mini screen"
        hide(self.resume_item, not paused or state.get("paused") == "locked")
        hide(self.pause30_item, paused)
        hide(self.pause_tomorrow_item, paused)
        hide(self.calibrate_item, paused or status in ("waiting", "nocam"))
        self.mute_item.state = int(bool(state.get("muted")))
        self.settings_item.set_callback((lambda _: send("settings")) if state.get("settings") else None)
        self.sit_item.set_callback((lambda _: send("how_to_sit")) if state.get("settings") else None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=int, default=0)
    args = parser.parse_args()
    NSApplication.sharedApplication().setActivationPolicy_(ACCESSORY_POLICY)
    PlumblineMenu(args.parent).run()


if __name__ == "__main__":
    main()
