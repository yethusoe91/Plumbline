#!/bin/zsh
set -euo pipefail

REPO="${0:A:h:h}"
cd "$REPO"
PY="$REPO/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  "${PYTHON:-python3}" -m venv "$REPO/.venv"
  "$PY" -m pip install -q -r requirements.txt
fi
"$PY" -m pip install -q pyinstaller
"$PY" -c 'import plumbline; plumbline.ensure_model("lite")'

rm -rf build dist
mkdir -p build
ICONSET="build/Plumbline.iconset"
"$PY" scripts/make_icon.py "$ICONSET"
iconutil -c icns "$ICONSET" -o build/Plumbline.icns

"$PY" -m PyInstaller --noconfirm --clean --log-level WARN --workpath build/pyi --distpath dist packaging/plumbline.spec
codesign --force --deep --sign - dist/Plumbline.app

VERSION="$(git describe --tags --always 2>/dev/null || echo dev)"
STAGE="build/dmg"
mkdir -p "$STAGE"
cp -R dist/Plumbline.app "$STAGE/"
ln -s /Applications "$STAGE/Applications"
DMG="dist/Plumbline-$VERSION-mac-$(uname -m).dmg"
for try in 1 2 3; do
  hdiutil create -quiet -volname Plumbline -srcfolder "$STAGE" -ov -format ULMO "$DMG" && break
  [[ $try == 3 ]] && exit 1
  sleep 5
done
ls -lh dist/*.dmg
du -sh dist/Plumbline.app
