from __future__ import annotations

import argparse
import signal
from pathlib import Path

from .core import DEFAULT_CONFIG_PATH, SYSTEM
from .config import load_config, save_config
from .system import acquire_single_instance, find_mini_display, list_displays, quiet_opencv_logs
from .camera import camera_names, is_builtin_camera, probe_cameras
from .app import App


CAMERA_HINT = (
    "Check: GoPro Webcam app shows the camera as connected; "
    + ("macOS camera permission is granted to your terminal app (System Settings > Privacy & Security > Camera)." if SYSTEM == "Darwin" else "no other app is using the camera.")
)


def parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = text.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError("size must look like 1024x600")


def raise_keyboard_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="plumbline", description="Local real-time sitting posture monitor (MediaPipe Pose + OpenCV).")
    p.add_argument("--camera", type=int, help="camera index to use; disables auto-select (saved)")
    p.add_argument("--auto-camera", action="store_true", help="go back to auto-selecting the camera (saved)")
    p.add_argument("--any-camera", action="store_true", help="also allow the built-in camera instead of waiting for an external one (saved)")
    p.add_argument("--list-cameras", action="store_true", help="list working camera indices and exit")
    p.add_argument("--list-displays", action="store_true", help="list connected displays and their positions, then exit")
    p.add_argument("--no-auto-place", action="store_true", help="do not auto-move to a secondary (mini) display")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="config file path")
    p.add_argument("--view", choices=["front", "side"], help="camera placement: facing you or from the side (saved)")
    p.add_argument("--window-pos", nargs=2, type=int, metavar=("X", "Y"), help="window position, e.g. on the mini display (saved)")
    p.add_argument("--size", type=parse_size, help="HUD size WxH, default 1024x600 (saved)")
    p.add_argument("--fullscreen", action="store_true", help="start fullscreen")
    p.add_argument("--fps", type=int, help="processing frame rate cap (default 10)")
    p.add_argument("--model", choices=["lite", "full"], help="pose model: lite = fastest, full = more accurate")
    p.add_argument("--mute", action="store_true", help="start muted")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror the preview")
    p.add_argument("--alert-seconds", type=float, help="seconds of continuous slouching before the chime")
    p.add_argument("--break-minutes", type=float, help="minutes of continuous sitting before the stand-up reminder")
    p.add_argument("--max-scan", type=int, help="highest camera index to probe (exclusive)")
    p.add_argument("--log-metrics", type=Path, help="append one CSV row of posture numbers per second (no images) to this file")
    return p


def main() -> None:
    args = build_parser().parse_args()
    quiet_opencv_logs()
    config_path: Path = args.config.expanduser().resolve()
    config = load_config(config_path)
    cam = config["camera"]
    max_scan = args.max_scan or int(cam["max_scan"])

    if args.list_displays:
        displays = list_displays()
        mini = find_mini_display(displays)
        if not displays:
            print("Could not detect displays.")
        for d in displays:
            tag = "  [primary]" if d.primary else "  [auto-placement target]" if d is mini else ""
            print(f"  {d.name}: {d.width}x{d.height} at ({d.x}, {d.y}){tag}")
        return

    if args.list_cameras:
        cameras = probe_cameras(max_scan, cam["width"], cam["height"])
        names = camera_names()
        if not cameras:
            print(f"No working cameras found. {CAMERA_HINT}")
        for c in cameras:
            note = "  (black frame - is the GoPro Webcam app streaming?)" if c.black else ""
            builtin = "  [built-in]" if is_builtin_camera(names.get(c.index, ""), cam["ignore_words"]) else ""
            print(f"  index {c.index}: {names.get(c.index, '?')} {c.width}x{c.height}{builtin}{note}")
        return

    persist = False
    if args.camera is not None:
        cam["index"], cam["auto_select"], persist = args.camera, False, True
    if args.auto_camera:
        cam["auto_select"], persist = True, True
    if args.any_camera:
        cam["require_external"], persist = False, True
    if args.view:
        config["posture"]["view"], persist = args.view, True
    if args.window_pos:
        config["display"]["x"], config["display"]["y"] = args.window_pos
        persist = True
    if args.size:
        config["display"]["width"], config["display"]["height"] = args.size
        persist = True
    if args.fullscreen:
        config["display"]["fullscreen"] = True
    if args.no_auto_place:
        config["display"]["auto_place"] = False
    if args.fps:
        config["processing"]["fps"] = args.fps
    if args.model:
        config["processing"]["model"] = args.model
    if args.mute:
        config["alerts"]["muted"] = True
    if args.no_mirror:
        cam["mirror"] = False
    if args.alert_seconds is not None:
        config["alerts"]["slouch_alert_s"] = args.alert_seconds
    if args.break_minutes is not None:
        config["alerts"]["break_after_min"] = args.break_minutes

    if persist or not config_path.exists():
        save_config(config_path, config)

    instance = acquire_single_instance()
    if instance is None:
        raise SystemExit("Plumbline is already running.")

    signal.signal(signal.SIGTERM, raise_keyboard_interrupt)
    app = App(config, config_path, max_scan, args.log_metrics)
    app.start_menubar()
    try:
        while True:
            index = app.wait_for_camera()
            if index is None:
                break
            result = app.run(index)
            if result == "quit":
                break
            if result == "lost":
                print("[camera] camera disconnected", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()
