#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PYTHON:-python3}"
VENV="$REPO/build/venv"
"$PY" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r requirements.txt pyinstaller
"$VENV/bin/python" -c 'import plumbline; plumbline.ensure_model("lite")'

BUILD="$REPO/build/linux"
rm -rf "$BUILD" "$REPO/dist/linux"
mkdir -p "$BUILD"
"$VENV/bin/python" scripts/make_icon.py "$BUILD/icons"
"$VENV/bin/python" -m PyInstaller --noconfirm --clean --log-level WARN --workpath "$BUILD/pyi" --distpath "$REPO/dist/linux" packaging/plumbline.spec

ARCH="$(dpkg --print-architecture)"
TAG="$(git describe --tags --always 2>/dev/null || echo 0)"
VERSION="${TAG#v}"
[[ "$VERSION" =~ ^[0-9] ]] || VERSION="0+$VERSION"
ROOTFS="$BUILD/deb"
mkdir -p "$ROOTFS/DEBIAN" "$ROOTFS/opt" "$ROOTFS/usr/bin" "$ROOTFS/usr/share/applications" "$ROOTFS/usr/share/icons/hicolor/256x256/apps"
cp -a "$REPO/dist/linux/Plumbline" "$ROOTFS/opt/plumbline"
ln -s /opt/plumbline/Plumbline "$ROOTFS/usr/bin/plumbline"
cp "$BUILD/icons/icon_256x256.png" "$ROOTFS/usr/share/icons/hicolor/256x256/apps/plumbline.png"
cat > "$ROOTFS/usr/share/applications/plumbline.desktop" <<DESK
[Desktop Entry]
Type=Application
Name=Plumbline
Comment=Sitting posture monitor
Exec=plumbline
Icon=plumbline
Terminal=false
Categories=Utility;
DESK
cat > "$ROOTFS/DEBIAN/control" <<CTRL
Package: plumbline
Version: $VERSION
Architecture: $ARCH
Maintainer: Ye Thu Soe <487033+yethusoe91@users.noreply.github.com>
Depends: libgl1, libegl1, libgles2, libglib2.0-0, libnotify-bin, pulseaudio-utils | alsa-utils
Section: utils
Priority: optional
Installed-Size: $(du -sk "$ROOTFS" | cut -f1)
Description: Sitting posture monitor
 Watches your posture with a webcam and chimes when you slouch.
 Video stays on this computer.
CTRL
mkdir -p "$REPO/dist"
OUT="$REPO/dist/plumbline_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group -Zxz "$ROOTFS" "$OUT" >/dev/null
ls -lh "$OUT"
