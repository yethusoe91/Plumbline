from __future__ import annotations

import json
import re
import subprocess
import threading
import time
import urllib.request
from typing import Optional


GOPRO_FRONT_LCD_SETTING = 154


GOPRO_SEARCH_S = 30.0
GOPRO_RETRY_S = 5.0
GOPRO_JOIN_S = 3.0


def find_gopro_host() -> Optional[str]:
    try:
        out = subprocess.run(["/sbin/ifconfig"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"inet (172\.2\d\.1\d\d)\.\d+", out)
    return f"{match[1]}.51" if match else None


class GoProScreen:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._cond = threading.Condition()
        self._want: Optional[bool] = None
        self._applied: Optional[bool] = None
        self._original: Optional[int] = None
        self._host: Optional[str] = None
        self._configured_host: Optional[str] = None
        self._on_since = 0.0
        self._searched = -GOPRO_SEARCH_S
        self._gen = 0
        self._io = threading.Lock()
        self._stopping = False
        self._thread: Optional[threading.Thread] = None
        if cfg["enabled"]:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    @property
    def enabled(self) -> bool:
        return bool(self.cfg["enabled"])

    def toggle(self) -> bool:
        self.cfg["enabled"] = not self.cfg["enabled"]
        if self.cfg["enabled"] and self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        if not self.cfg["enabled"]:
            self.restore()
        return self.enabled

    def set_wanted(self, on: bool, now: float) -> None:
        if not self.enabled:
            return
        with self._cond:
            if on == self._want:
                return
            if not on and self._want and now - self._on_since < float(self.cfg["min_on_s"]):
                return
            self._want = on
            if on:
                self._on_since = now
            self._cond.notify()

    def _request(self, path: str) -> Optional[dict]:
        if self._host is None and self.cfg["host"]:
            self._host = self.cfg["host"]
        if self._host is None:
            if time.monotonic() - self._searched < GOPRO_SEARCH_S:
                return None
            self._searched = time.monotonic()
            self._host = find_gopro_host()
            if self._host is None:
                return None
        try:
            with urllib.request.urlopen(f"http://{self._host}:8080{path}", timeout=2) as resp:
                body = resp.read()
            return json.loads(body) if body.strip() else {}
        except (OSError, ValueError):
            self._host = None
            self._configured_host = None
            return None

    def _configure(self) -> None:
        if self._host is None or self._host == self._configured_host:
            return
        for setting, option in self.cfg["apply_on_connect"].items():
            self._request(f"/gopro/camera/setting?setting={setting}&option={option}")
        self._configured_host = self._host

    def _apply(self, mode: int) -> bool:
        return self._request(f"/gopro/camera/setting?setting={GOPRO_FRONT_LCD_SETTING}&option={mode}") is not None

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._stopping or (self.enabled and self._want is not None and self._want != self._applied), timeout=10)
                if self._stopping:
                    return
                want = self._want
                gen = self._gen
            if not self.enabled or want is None or want == self._applied:
                continue
            if self._original is None:
                state = self._request("/gopro/camera/state")
                if state is None:
                    self._idle(GOPRO_RETRY_S)
                    continue
                self._original = int(state.get("settings", {}).get(str(GOPRO_FRONT_LCD_SETTING), self.cfg["on_mode"]))
            self._configure()
            mode = self.cfg["on_mode"] if want else self.cfg["off_mode"]
            with self._io:
                if gen != self._gen or not self.enabled:
                    continue
                ok = self._apply(int(mode))
            with self._cond:
                if gen == self._gen:
                    self._applied = want if ok else None
            if not ok:
                self._idle(GOPRO_RETRY_S)

    def _idle(self, seconds: float) -> None:
        with self._cond:
            want = self._want
            self._cond.wait_for(lambda: self._stopping or self._want != want, timeout=seconds)

    def restore(self) -> None:
        with self._cond:
            self._gen += 1
            self._want = None
            self._applied = None
            self._cond.notify()
        if self.cfg["restore_on_exit"] and self._original is not None:
            with self._io:
                self._apply(self._original)

    def close(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify()
        if self._thread is not None:
            self._thread.join(GOPRO_JOIN_S)
        self.restore()
