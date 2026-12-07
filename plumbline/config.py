from __future__ import annotations

import copy
import json
import sys
from pathlib import Path


DEFAULT_CONFIG = {
    "camera": {
        "index": None,
        "auto_select": True,
        "require_external": True,
        "ignore_words": ["facetime", "built-in"],
        "poll_s": 5,
        "width": None,
        "height": None,
        "mirror": True,
        "max_scan": 6,
        "backend": "auto",
    },
    "display": {"width": 1024, "height": 600, "x": None, "y": None, "fullscreen": False, "video_fit": "fill", "camera_view": "figure", "auto_place": True, "auto_fullscreen": True},
    "processing": {"fps": 10, "inference_width": 640, "model": "lite", "smoothing": 0.35, "min_visibility": 0.5},
    "posture": {
        "view": "front",
        "status_hold_s": 1.2,
        "sensitivity": "normal",
        "look_down_warn": 0.08,
        "look_down_bad": 0.14,
        "neck_drop_warn": 0.12,
        "neck_drop_bad": 0.20,
        "lean_in_warn": 0.10,
        "lean_in_bad": 0.20,
        "shoulder_tilt_warn": 4.0,
        "shoulder_tilt_bad": 8.0,
        "head_roll_warn": 9.0,
        "head_roll_bad": 16.0,
        "side_angle_warn": 8.0,
        "side_angle_bad": 15.0,
        "side_angle_default": 5.0,
    },
    "alerts": {
        "muted": False,
        "sound": "bubbles",
        "slouch_alert_s": 30,
        "slouch_grace_s": 2.0,
        "repeat_s": 60,
        "border_pulse": True,
        "notify_on_slouch": False,
        "notify_on_break": True,
        "break_after_min": 30,
        "break_repeat_min": 5,
        "away_reset_s": 90,
        "auto_pause_on_lock": True,
        "eye_break_min": 20,
        "still_min": 25,
        "fade": True,
        "eye_break_s": 20,
        "streak_toast_min": 20,
        "mute_during_calls": True,
        "quiet_hours": {"enabled": False, "start": "22:00", "end": "09:00"},
        "weekly_summary": True,
        "weekly_day": 6,
        "weekly_hour": 20,
    },
    "calibration": {"seconds": 3.0, "baselines": {}},
    "gopro_screen": {
        "enabled": True,
        "host": None,
        "show_on": "slouch",
        "on_mode": 3,
        "off_mode": 0,
        "min_on_s": 4.0,
        "restore_on_exit": True,
        "apply_on_connect": {"159": 1, "158": 0, "86": 0, "87": 0},
    },
    "menubar": {"show_pct": False},
}


def deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path) -> dict:
    if not path.exists():
        return copy.deepcopy(DEFAULT_CONFIG)
    try:
        with path.open() as fh:
            config = deep_merge(DEFAULT_CONFIG, json.load(fh))
        words = config["camera"]["ignore_words"]
        config["camera"]["ignore_words"] = [w for w in words if w not in ("iphone", "desk view")]
        return config
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[config] could not read {path}: {exc}; using defaults", file=sys.stderr)
        return copy.deepcopy(DEFAULT_CONFIG)


def save_config(path: Path, config: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w") as fh:
        json.dump(config, fh, indent=2)
        fh.write("\n")
    tmp.replace(path)


def get_path(cfg: dict, dotted: str):
    node = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def set_path(cfg: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value
