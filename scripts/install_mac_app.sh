#!/bin/zsh
set -euo pipefail

REPO="${0:A:h:h}"
APP="$HOME/Applications/Plumbline.app"
AGENT_ID="com.plumbline.login"
AGENT="$HOME/Library/LaunchAgents/$AGENT_ID.plist"
LOG="$HOME/Library/Logs/Plumbline.log"

uninstall() {
  launchctl bootout "gui/$(id -u)/$AGENT_ID" 2>/dev/null || true
  rm -f "$AGENT"
  rm -rf "$APP"
  echo "Removed $APP and the login agent."
}

if [[ "${1:-}" == "--uninstall" ]]; then
  uninstall
  exit 0
fi

if [[ ! -x "$REPO/.venv/bin/python" ]]; then
  echo "Creating virtualenv..."
  "$(command -v python3.12 || command -v python3.11 || command -v python3)" -m venv "$REPO/.venv"
  "$REPO/.venv/bin/pip" install -q -r "$REPO/requirements.txt"
fi

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"

ICONSET="$(mktemp -d)/Plumbline.iconset"
"$REPO/.venv/bin/python" "$REPO/scripts/make_icon.py" "$ICONSET"
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/Plumbline.icns"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Plumbline</string>
  <key>CFBundleDisplayName</key><string>Plumbline</string>
  <key>CFBundleIdentifier</key><string>com.plumbline.app</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>Plumbline</string>
  <key>CFBundleIconFile</key><string>Plumbline</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>LSUIElement</key><true/>
  <key>NSCameraUsageDescription</key><string>Plumbline watches your sitting posture. Video stays on this Mac.</string>
  <key>NSCameraUseContinuityCameraDeviceType</key><true/>
</dict>
</plist>
PLIST

cat > "$APP/Contents/MacOS/Plumbline" <<LAUNCH
#!/bin/zsh
cd "$REPO"
exec "$REPO/.venv/bin/python" -m plumbline >> "$LOG" 2>&1
LAUNCH
chmod +x "$APP/Contents/MacOS/Plumbline"
codesign --force --deep --sign - "$APP" >/dev/null 2>&1 || true

cat > "$AGENT" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$AGENT_ID</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/open</string>
    <string>-g</string>
    <string>$APP</string>
  </array>
  <key>RunAtLoad</key><true/>
</dict>
</plist>
PLIST

launchctl bootout "gui/$(id -u)/$AGENT_ID" 2>/dev/null || true
if [[ "${1:-}" != "--no-login" ]]; then
  launchctl bootstrap "gui/$(id -u)" "$AGENT"
  echo "Login agent installed: Plumbline starts at login and waits for the GoPro."
else
  rm -f "$AGENT"
fi

echo "Installed $APP"
echo "Log: $LOG"
