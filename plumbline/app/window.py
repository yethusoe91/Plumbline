from __future__ import annotations

import sys
import time
from typing import Optional

import cv2
import numpy as np

from ..core import MENUBAR_ICONS, SYSTEM, WINDOW
from ..hud import Hud
from ..system import find_mini_display, list_displays
from .common import CALM_FRAME_S, INPUT_SLICE_MS, LIVELY_AFTER_INPUT_S, PEEK_S


class WindowMixin:
    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        self._input_at = time.monotonic()
        if event == cv2.EVENT_MOUSEMOVE:
            self.hud.hover = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            action = self.hud.button_at(x, y)
            if action:
                self.clicks.append(action)
            elif self.camera_menu_open:
                self.clicks.append("dismiss")

    def wait_for_input(self, deadline: float) -> tuple[bool, bool]:
        while True:
            left_ms = int((deadline - time.monotonic()) * 1000)
            key = cv2.waitKey(max(1, min(INPUT_SLICE_MS, left_ms)))
            if not self.handle_key(key):
                return True, False
            pressed = key not in (-1, 255)
            if self.clicks or pressed or left_ms <= INPUT_SLICE_MS:
                break
        acted = pressed or bool(self.clicks)
        while self.clicks:
            self.handle_click(self.clicks.pop(0))
        return False, acted

    def handle_click(self, action: str) -> None:
        was_open = self.camera_menu_open
        self.camera_menu_open = False
        if action == "camera_menu":
            self.camera_menu_open = not was_open and self.camera_choices() > 1
        elif action.startswith("camsel:"):
            self.apply_setting(f"camera:={action[7:]}")
        elif action == "calibrate":
            self.tab = "dashboard"
            self.start_calibration()
        elif action == "pause":
            self.toggle_pause()
        elif action == "history":
            self.toggle_tab("history")
        elif action == "mute":
            self.toggle_mute()
        elif action == "hide":
            self.hide_window()
        elif action == "quit":
            self.quit_requested = True
        elif action.startswith("tab:"):
            self.tab = action[4:]
        elif action.startswith("set:"):
            self.apply_setting(action[4:])

    def toggle_tab(self, tab: str) -> None:
        self.tab = "dashboard" if self.tab == tab else tab

    def hide_window(self) -> None:
        if self.menubar_alive():
            self.window_visible = False
            return
        if self._nswindow is not None:
            self._nswindow.miniaturize_(None)

    def style_window(self) -> None:
        self._styled = True
        if SYSTEM != "Darwin":
            return
        try:
            from AppKit import NSApplication, NSColor

            for window in NSApplication.sharedApplication().windows():
                if window.title() != WINDOW:
                    continue
                self._nswindow = window
                window.setStyleMask_(window.styleMask() | (1 << 15))
                window.setTitlebarAppearsTransparent_(True)
                window.setTitleVisibility_(1)
                window.setMovableByWindowBackground_(True)
                window.setBackgroundColor_(NSColor.colorWithSRGBRed_green_blue_alpha_(11 / 255, 13 / 255, 16 / 255, 1.0))
                for button in (0, 1, 2):
                    control = window.standardWindowButton_(button)
                    if control is not None:
                        control.setHidden_(True)
                disp = self.config["display"]
                if not self.fullscreen:
                    window.setContentSize_((disp["width"], disp["height"]))
                NSApplication.sharedApplication().deactivate()
        except Exception as exc:
            print(f"[display] window styling failed: {exc}", file=sys.stderr)
        self.match_screen_scale()

    def match_screen_scale(self) -> None:
        window = self._nswindow
        if window is None:
            return
        try:
            scale = max(1, min(2, int(round(float(window.backingScaleFactor())))))
        except Exception:
            return
        if scale == self.render_scale:
            return
        self.render_scale = scale
        disp, cam = self.config["display"], self.config["camera"]
        self.hud = Hud(disp["width"] * scale, disp["height"] * scale, cam["mirror"], disp["video_fit"])

    def set_dock_icon(self) -> None:
        if SYSTEM != "Darwin":
            return
        try:
            from AppKit import NSApplication, NSImage

            image = NSImage.alloc().initWithContentsOfFile_(str(MENUBAR_ICONS / "app.png"))
            if image is not None:
                NSApplication.sharedApplication().setApplicationIconImage_(image)
        except Exception:
            pass

    def window_origin(self) -> Optional[tuple[int, int]]:
        disp = self.config["display"]
        if disp["x"] is not None and disp["y"] is not None:
            return int(disp["x"]), int(disp["y"])
        if self.mini_display is not None:
            return self.mini_display.x, self.mini_display.y
        return None

    def present(self, canvas: np.ndarray, now: float) -> None:
        last = self._shown_canvas
        if last is not None and last.shape == canvas.shape and np.array_equal(last, canvas):
            return
        calm = not self.hud.lively and now - self._input_at > LIVELY_AFTER_INPUT_S
        if calm and last is not None and now - self._shown_at < CALM_FRAME_S:
            return
        cv2.imshow(WINDOW, canvas)
        self._shown_canvas, self._shown_at = canvas, now

    def setup_window(self) -> None:
        self._shown_canvas = None
        disp = self.config["display"]
        self.fullscreen = bool(disp["fullscreen"])
        self.mini_display = None
        if disp["auto_place"] and (disp["x"] is None or disp["y"] is None):
            self.mini_display = find_mini_display(list_displays())
            if self.mini_display is not None:
                d = self.mini_display
                print(f"[display] mini display '{d.name}' {d.width}x{d.height} at ({d.x}, {d.y})", flush=True)
                if disp["auto_fullscreen"]:
                    self.fullscreen = True
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        cv2.resizeWindow(WINDOW, disp["width"], disp["height"])
        origin = self.window_origin()
        if origin is not None:
            cv2.moveWindow(WINDOW, *origin)
        if self.fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        self.window_open = True
        self._styled = False
        self.set_dock_icon()

    def close_window(self) -> None:
        self._nswindow = None
        if self.window_open:
            cv2.destroyAllWindows()
            for _ in range(5):
                cv2.waitKey(1)
        self.window_open = False

    def toggle_fullscreen(self) -> None:
        if not self.window_open:
            return
        self.fullscreen = not self.fullscreen
        disp = self.config["display"]
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
        if not self.fullscreen:
            cv2.resizeWindow(WINDOW, disp["width"], disp["height"])
            origin = self.window_origin()
            if origin is not None:
                cv2.moveWindow(WINDOW, *origin)
        if self.mini_display is None:
            disp["fullscreen"] = self.fullscreen
            self.persist()

    def handle_key(self, key: int) -> bool:
        if key in (-1, 255):
            return True
        ch = chr(key & 0xFF).lower()
        now = time.monotonic()
        if key == 27 and self.camera_menu_open:
            self.camera_menu_open = False
            return True
        if ch == "q" or key == 27:
            return False
        if ch == "?" or ch == "/":
            self.show_help = not self.show_help
        elif ch == "p":
            self.toggle_pause()
        elif ch == "h":
            self.toggle_tab("history")
        elif ch == ",":
            self.toggle_tab("settings")
        elif ch == "i":
            self.toggle_tab("info")
        elif key == 9:
            order = ["dashboard", "history", "settings", "info"]
            self.tab = order[(order.index(self.tab) + 1) % len(order)]
        elif ch == "m":
            self.toggle_mute()
        elif ch == "g":
            self.toggle_gopro()
        elif ch == "v":
            self.toggle_peek(now)
        elif self.paused:
            return True
        elif ch == "c":
            self.start_calibration()
        elif ch == "r":
            self.session.reset(now)
            self.show_toast("Session timers reset")
        elif ch == "f":
            self.toggle_fullscreen()
        elif ch == "n":
            self.next_camera()
        return True

    def toggle_peek(self, now: float) -> None:
        if self.config["display"].get("camera_view", "figure") != "figure":
            return
        if now < self.peek_until:
            self.peek_until = 0.0
        else:
            self.peek_until = now + PEEK_S
            self.show_toast(f"Camera photo for {int(PEEK_S)} s", 2.0)

    def window_closed(self) -> bool:
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True
