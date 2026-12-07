from __future__ import annotations

import datetime as dt

from ..alerts import SOUND_STYLES, parse_clock
from ..camera import SKIP_CAMERA_WORDS, camera_label
from ..config import DEFAULT_CONFIG, get_path, set_path
from ..system import login_enabled, set_login
from .common import SENSITIVITY, SENSITIVITY_KEYS, STEPPERS


class SettingsMixin:
    def settings_rows(self) -> list[dict]:
        cfg = self.config
        alerts, cam = cfg["alerts"], cfg["camera"]
        rows: list[dict] = [{"col": 0, "kind": "header", "label": "ALERTS"}]
        labels = {
            "alerts.slouch_alert_s": "Chime after slouching",
            "alerts.repeat_s": "Repeat the chime every",
            "alerts.break_after_min": "Stand-up reminder after",
            "alerts.eye_break_min": "Eye break every",
            "alerts.still_min": "Shift position after still",
        }
        for key, (_, _, _, fmt) in STEPPERS.items():
            value = float(get_path(cfg, key))
            shown = "Off" if key in ("alerts.eye_break_min", "alerts.still_min") and value == 0 else fmt.format(value)
            rows.append({"col": 0, "kind": "stepper", "label": labels[key], "value": shown, "action": f"set:{key}"})
        quiet = alerts["quiet_hours"]
        rows += [
            {"col": 0, "kind": "header", "label": "QUIET"},
            {"col": 0, "kind": "toggle", "label": "Sound", "value": not alerts["muted"], "action": "set:sound"},
            {"col": 0, "kind": "toggle", "label": "Mute during calls", "value": alerts["mute_during_calls"], "action": "set:alerts.mute_during_calls"},
            {"col": 0, "kind": "toggle", "label": "Quiet hours", "value": quiet["enabled"], "action": "set:alerts.quiet_hours.enabled"},
            {"col": 0, "kind": "stepper", "label": "Quiet from", "value": quiet["start"], "action": "set:quiet.start"},
            {"col": 0, "kind": "stepper", "label": "Quiet until", "value": quiet["end"], "action": "set:quiet.end"},
        ]
        level = cfg["posture"].get("sensitivity", "normal")
        camera_options = [("auto", "Auto", bool(cam["auto_select"]))]
        for index, name in sorted(self.cameras.items()):
            if any(w in name.lower() for w in SKIP_CAMERA_WORDS):
                continue
            camera_options.append((str(index), camera_label(name), not cam["auto_select"] and cam["index"] == index))
        rows += [
            {"col": 1, "kind": "header", "label": "POSTURE AND SOUND"},
            {"col": 1, "kind": "segment", "label": "Sensitivity", "action": "set:sensitivity",
             "options": [(k, k.capitalize(), k == level) for k in ("low", "normal", "high")]},
        ]
        if len(camera_options) > 2:
            rows.append({"col": 1, "kind": "segment", "label": "Camera", "action": "set:camera", "options": camera_options})
        rows += [
            {"col": 1, "kind": "segment", "label": "Camera tile", "action": "set:camera_view",
             "options": [(k, k.capitalize(), k == cfg["display"].get("camera_view", "figure")) for k in ("figure", "photo")]},
            {"col": 1, "kind": "segment", "label": "Alert sound", "action": "set:sound_style",
             "options": [(k, v[0], k == self.alerter.style) for k, v in SOUND_STYLES.items()]},
            {"col": 1, "kind": "toggle", "label": "Fewer chimes when doing well", "value": alerts.get("fade", True), "action": "set:alerts.fade"},
            {"col": 1, "kind": "header", "label": "GOPRO AND APP"},
            {"col": 1, "kind": "toggle", "label": "GoPro front-screen alerts" if self.using_gopro() else "GoPro screen (GoPro not in use)", "value": self.gopro.enabled, "action": "set:gopro"},
            {"col": 1, "kind": "toggle", "label": "Start at login", "value": login_enabled(), "action": "set:login"},
            {"col": 1, "kind": "toggle", "label": "Show % in menu bar", "value": cfg["menubar"]["show_pct"], "action": "set:menubar.show_pct"},
            {"col": 1, "kind": "toggle", "label": "Weekly summary", "value": alerts["weekly_summary"], "action": "set:alerts.weekly_summary"},
            {"col": 1, "kind": "action", "label": "Quit Plumbline", "action": "quit"},
        ]
        return rows

    def apply_setting(self, spec: str) -> None:
        cfg = self.config
        key, _, op = spec.rpartition(":") if spec.count(":") else (spec, "", "")
        if not key:
            key, op = spec, ""
        if key in STEPPERS and op in ("+", "-"):
            low, high, step, _ = STEPPERS[key]
            value = float(get_path(cfg, key)) + (step if op == "+" else -step)
            set_path(cfg, key, max(low, min(high, value)))
        elif key in ("quiet.start", "quiet.end") and op in ("+", "-"):
            quiet = cfg["alerts"]["quiet_hours"]
            field_name = key.split(".")[1]
            current = parse_clock(quiet[field_name]) or dt.time(0, 0)
            hour = (current.hour + (1 if op == "+" else -1)) % 24
            quiet[field_name] = f"{hour:02d}:00"
        elif key == "sound":
            self.alerter.toggle_mute()
        elif key == "gopro":
            self.gopro.toggle()
        elif key == "login":
            set_login(not login_enabled())
        elif key in ("alerts.mute_during_calls", "alerts.quiet_hours.enabled", "menubar.show_pct", "alerts.weekly_summary", "alerts.fade"):
            set_path(cfg, key, not get_path(cfg, key))
        elif key == "sound_style" and op.startswith("=") and op[1:] in SOUND_STYLES:
            cfg["alerts"]["sound"] = op[1:]
            self.alerter.chime("slouch", force=True)
        elif key == "camera_view" and op[1:] in ("figure", "photo"):
            cfg["display"]["camera_view"] = op[1:]
            self.peek_until = 0.0
        elif key == "sensitivity" and op.startswith("=") and op[1:] in SENSITIVITY:
            factor = SENSITIVITY[op[1:]]
            cfg["posture"]["sensitivity"] = op[1:]
            for name in SENSITIVITY_KEYS:
                cfg["posture"][name] = DEFAULT_CONFIG["posture"][name] * factor
        elif key == "camera" and op.startswith("="):
            cam = cfg["camera"]
            before = (cam["auto_select"], cam["index"])
            if op[1:] == "auto":
                cam["auto_select"] = True
            elif op[1:].isdigit() and int(op[1:]) in self.cameras:
                cam["auto_select"], cam["index"] = False, int(op[1:])
            if (cam["auto_select"], cam["index"]) != before:
                self.switch_requested = True
        else:
            return
        self.persist()
