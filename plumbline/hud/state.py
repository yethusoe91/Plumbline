from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Optional


CAMERA_TIP_AFTER_S = 10.0
FIGURE_CAPTION = {
    "neck": "Head lower than your ghost",
    "phone": "Looking down at your phone",
    "lean": "Leaning toward the screen",
    "shoulders": "Shoulders not level",
    "head_tilt": "Head tilted to one side",
}


KEY_HELP = [
    ("C", "Calibrate (sit upright first)"),
    ("M", "Mute / unmute chimes"),
    ("P", "Pause / resume"),
    ("H", "History tab"),
    (",", "Settings tab"),
    ("I", "Info: how it works, privacy"),
    ("N", "Next camera"),
    ("G", "GoPro front-screen alerts"),
    ("V", "Peek at the real camera for 8 s"),
    ("F", "Fullscreen"),
    ("?", "Show / hide this help"),
    ("Q", "Quit Plumbline"),
]


def calibrated_note(stamp: str) -> str:
    try:
        moment = dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return ""
    days = (dt.date.today() - moment.date()).days
    when = "today" if days == 0 else "yesterday" if days == 1 else moment.strftime("%d %b")
    return f"Calibrated {when} {moment:%H:%M}"


@dataclass
class HudState:
    level: Optional[int]
    tip: str
    sub_tip: str
    issue: Optional[str]
    slouch_s: float
    slouch_alerting: bool
    streak_s: float
    today_pct: Optional[float]
    yesterday_pct: Optional[float]
    week: list
    today: dict
    top_issue: Optional[tuple]
    sit_s: float
    break_s: float
    sound_note: str
    sound_on: bool
    front_screen: bool
    calibrated: bool
    calibrating_left: Optional[float]
    toast: Optional[str]
    camera_name: str
    camera_ok: bool
    paused: Optional[str]
    pause_until: Optional[float]
    eye_left: Optional[float]
    eye_total: float
    tab: str
    show_help: bool
    baseline_ear_y: Optional[float]
    chime_next_s: Optional[float]
    pulse: bool
    away_reset_s: float
    settings_rows: list = field(default_factory=list)
    demo: bool = False
    eye_next_s: Optional[float] = None
    sound_name: str = "Bubbles"
    moved: bool = False
    moved_text: str = ""
    camera_menu: list = field(default_factory=list)
    framing: Optional[str] = None
    edge: bool = False
    camera_view: str = "figure"
    framing_s: float = 0.0
    camera_choices: int = 2
    peek: bool = False
    ghost: Optional[dict] = None
    unsure: bool = False
    calibrated_at: Optional[str] = None
    on_call: bool = False
    checks: list = field(default_factory=list)
    ticks: list = field(default_factory=list)
