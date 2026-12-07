import subprocess
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).parent
TAG = subprocess.run(["git", "describe", "--tags", "--abbrev=0"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
VERSION = TAG.lstrip("v") or "0"

datas, binaries, hidden = [], [], ["menubar", "plumbline"]
for pkg in ("mediapipe",):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h
datas.append((str(ROOT / "models" / "pose_landmarker_lite.task"), "models"))
if sys.platform == "darwin":
    hidden += ["rumps", "AppKit", "Foundation", "objc", "AVFoundation", "CoreMedia", "Quartz", "libdispatch"]

a = Analysis(
    [str(ROOT / "launcher.py")],
    pathex=[str(ROOT)],
    datas=datas,
    binaries=binaries,
    hiddenimports=hidden,
    excludes=["tkinter", "IPython", "jax", "tensorflow", "torch"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Plumbline", console=False, argv_emulation=False)
coll = COLLECT(exe, a.binaries, a.datas, name="Plumbline")

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Plumbline.app",
        icon=str(ROOT / "build" / "Plumbline.icns"),
        bundle_identifier="com.plumbline.app",
        info_plist={
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "LSMinimumSystemVersion": "12.0",
            "LSUIElement": True,
            "NSCameraUsageDescription": "Plumbline watches your sitting posture. Video stays on this Mac.",
            "NSCameraUseContinuityCameraDeviceType": True,
            "NSHighResolutionCapable": True,
        },
    )
