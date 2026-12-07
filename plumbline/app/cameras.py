from __future__ import annotations

import threading
import time
from typing import Optional

from ..camera import (
    CAMERA_UIDS,
    CAPTURE_FPS,
    PREFERRED_CAMERA_WORDS,
    SKIP_CAMERA_WORDS,
    camera_label,
    camera_names,
    is_builtin_camera,
    make_grabber,
    probe_cameras,
    resolve_camera,
)
from ..core import BAD, WARN
from .common import CAMERA_PROBE_S, GRABBER_JOIN_S


class CameraMixin:
    def release_camera(self) -> None:
        if self.grabber is not None:
            self.grabber.stop()
            self._stopped_grabber = self.grabber
            self.grabber = None

    def open_camera(self, index: int, wait: bool = True) -> bool:
        self.release_camera()
        if wait and self._stopped_grabber is not None:
            self._stopped_grabber.wait(GRABBER_JOIN_S)
            self._stopped_grabber = None
        cam = self.config["camera"]
        self.camera_index = index
        self.camera_uid = CAMERA_UIDS.get(index)
        self.grabber = make_grabber(index, cam["width"], cam["height"], CAPTURE_FPS, self.camera_uid, cam.get("backend", "auto"))
        return True

    def next_camera(self) -> None:
        cam = self.config["camera"]
        self.release_camera()
        indices = [c.index for c in probe_cameras(self.max_scan, cam["width"], cam["height"])]
        if not indices:
            self.show_toast("No cameras found")
            return
        later = [i for i in indices if i > (self.camera_index if self.camera_index is not None else -1)]
        target = later[0] if later else indices[0]
        if self.open_camera(target):
            cam["index"], cam["auto_select"] = target, False
            self.persist()
            self.show_toast(f"Camera: {self.cameras.get(target, target)}")

    def toggle_gopro(self) -> None:
        on = self.gopro.toggle()
        self.persist()
        self.show_toast("GoPro front screen: alerts only" if on else "GoPro front screen control off")

    def start_probe(self) -> None:
        if self._probe is not None and self._probe.is_alive():
            return

        def probe() -> None:
            names = camera_names()
            self._probe_result = (time.monotonic(), names, dict(CAMERA_UIDS))

        self._probe = threading.Thread(target=probe, daemon=True)
        self._probe.start()

    def probe_since(self, asked: float) -> Optional[tuple[dict[int, str], dict[int, str]]]:
        result = self._probe_result
        if result is None or result[0] < asked:
            self.start_probe()
            return None
        return result[1], result[2]

    def camera_gone(self, now: float) -> Optional[bool]:
        if self._gone_asked is None:
            self._gone_asked = now
            self.start_probe()
            return None
        found = self.probe_since(self._gone_asked)
        if found is None:
            return None
        self._gone_asked = None
        names, uids = found
        current = self.current_camera_name()
        if not names:
            return None
        self.cameras = names
        if self.camera_uid and uids:
            return self.camera_uid not in uids.values()
        return bool(current) and current not in names.values()

    def camera_menu_rows(self) -> list[tuple]:
        cam = self.config["camera"]
        rows = [("auto", "Auto", "GoPro first", bool(cam["auto_select"]))]
        for index, name in sorted(self.cameras.items()):
            if any(w in name.lower() for w in SKIP_CAMERA_WORDS):
                continue
            if index == self.camera_index:
                note = "live"
            elif is_builtin_camera(name, cam["ignore_words"]):
                note = "built-in"
            else:
                note = ""
            rows.append((str(index), camera_label(name) if camera_label(name) == "iPhone" else name, note, not cam["auto_select"] and cam["index"] == index))
        return rows

    def camera_choices(self) -> int:
        return len(self.camera_menu_rows()) - 1

    def current_camera_name(self) -> str:
        return self.cameras.get(self.camera_index, "") if self.camera_index is not None else ""

    def camera_changed(self) -> bool:
        base = self.baseline or {}
        name = self.current_camera_name()
        return bool(base.get("camera")) and bool(name) and base["camera"] != name

    def using_gopro(self) -> bool:
        name = self.cameras.get(self.camera_index, "") if self.camera_index is not None else ""
        return any(word in name.lower() for word in PREFERRED_CAMERA_WORDS)

    def front_screen_wanted(self, now: float, level: Optional[int]) -> bool:
        if self.session.break_due(now):
            return True
        show_on = self.config["gopro_screen"]["show_on"]
        if show_on == "check":
            return level in (WARN, BAD)
        if show_on == "alert":
            return self.session.slouch_alerting(now)
        return self.session.slouch_seconds(now) > 0

    def wait_for_camera(self) -> Optional[int]:
        cam = self.config["camera"]
        announced = False
        next_check = 0.0
        self.camera_index = None
        self.level = None
        while True:
            for cmd in self.inbox.poll():
                self.handle_command(cmd)
            if self.quit_requested:
                return None
            self.switch_requested = False
            now = time.monotonic()
            if now >= next_check:
                self.cameras = camera_names()
                index = resolve_camera(cam, self.max_scan, self.cameras)
                if index is not None:
                    print(f"[camera] using {self.cameras.get(index, f'index {index}')} (index {index})", flush=True)
                    return index
                if not announced:
                    kind = "an external camera (e.g. GoPro)" if cam["require_external"] else "a camera"
                    print(f"[camera] waiting for {kind} to be connected...", flush=True)
                    announced = True
                next_check = now + max(1.0, float(cam["poll_s"]))
            self.publish_state(now, False)
            self.check_weekly(now)
            self.watch_menubar(now)
            time.sleep(0.5)

    def watch_for_better_camera(self, now: float) -> None:
        cam = self.config["camera"]
        if not cam["auto_select"] or self.camera_index is None:
            return
        if self._better_asked is not None:
            found = self.probe_since(self._better_asked)
            if found is None:
                return
            self._better_asked = None
            names, _ = found
            self.cameras = names or self.cameras
            best = resolve_camera(cam, self.max_scan, self.cameras)
            if best is not None and best != self.camera_index and not is_builtin_camera(self.cameras.get(best, ""), cam["ignore_words"]):
                print(f"[camera] {self.cameras[best]} connected, switching", flush=True)
                self.switch_requested = True
            return
        current = self.cameras.get(self.camera_index, "")
        if not is_builtin_camera(current, cam["ignore_words"]) or now - self._last_probe < CAMERA_PROBE_S:
            return
        self._last_probe = now
        self._better_asked = now
        self.start_probe()
