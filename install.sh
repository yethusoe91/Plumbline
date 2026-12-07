#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OS="$(uname -s)"
LOGIN=0
UNINSTALL=0
for arg in "$@"; do
  case "$arg" in
    --login) LOGIN=1 ;;
    --uninstall) UNINSTALL=1 ;;
    -h|--help)
      echo "Usage: ./install.sh [--login] [--uninstall]"
      echo "  --login      start Plumbline when you log in"
      echo "  --uninstall  remove the app launcher and login item (keeps your history)"
      exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

DESKTOP="$HOME/.local/share/applications/plumbline.desktop"
AUTOSTART="$HOME/.config/autostart/plumbline.desktop"
ICON="$HOME/.local/share/icons/hicolor/256x256/apps/plumbline.png"

say() { printf '\033[1;32m==>\033[0m %s\n' "$1"; }
fail() { printf '\033[1;31mError:\033[0m %s\n' "$1" >&2; exit 1; }

if [[ $UNINSTALL == 1 ]]; then
  if [[ $OS == Darwin ]]; then
    "$REPO/scripts/install_mac_app.sh" --uninstall
  else
    rm -f "$DESKTOP" "$AUTOSTART" "$ICON"
    echo "Removed launcher and login item."
  fi
  echo "Your settings and history are still in $REPO (config.json, history.json)."
  exit 0
fi

find_python() {
  for cmd in python3.12 python3.11 python3.10 python3; do
    if command -v "$cmd" >/dev/null 2>&1 &&
      "$cmd" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 12)))' 2>/dev/null; then
      echo "$cmd"
      return
    fi
  done
}

case "$OS" in
  Darwin) ;;
  Linux)
    command -v apt-get >/dev/null 2>&1 || say "Not Ubuntu/Debian: install Python 3.10-3.12, venv, libGL and libnotify yourself."
    missing=()
    ldconfig -p 2>/dev/null | grep -q 'libGL.so.1' || missing+=(libgl1)
    ldconfig -p 2>/dev/null | grep -q 'libEGL.so.1' || missing+=(libegl1)
    ldconfig -p 2>/dev/null | grep -q 'libGLESv2.so.2' || missing+=(libgles2)
    ldconfig -p 2>/dev/null | grep -q 'libglib-2.0.so.0' || missing+=(libglib2.0-0)
    command -v notify-send >/dev/null 2>&1 || missing+=(libnotify-bin)
    command -v paplay >/dev/null 2>&1 || command -v aplay >/dev/null 2>&1 || missing+=(pulseaudio-utils)
    py="$(find_python || true)"
    if [[ -z "$py" ]]; then
      missing+=(python3 python3-venv)
    elif ! "$py" -c 'import ensurepip' >/dev/null 2>&1; then
      missing+=(python3-venv)
    fi
    if [[ ${#missing[@]} -gt 0 ]]; then
      fail "missing system packages. Run:
  sudo apt install ${missing[*]}
then run ./install.sh again."
    fi ;;
  *) fail "unsupported OS: $OS (macOS and Ubuntu only)" ;;
esac

PY="$(find_python || true)"
if [[ -z "$PY" ]]; then
  if [[ $OS == Darwin ]]; then
    fail "need Python 3.10-3.12. Install it with:
  brew install python@3.12
then run ./install.sh again."
  else
    fail "need Python 3.10-3.12. Run:
  sudo apt install python3 python3-venv
then run ./install.sh again."
  fi
fi
say "Using $("$PY" --version) ($PY)"

if [[ ! -x "$REPO/.venv/bin/python" ]]; then
  say "Creating virtualenv"
  "$PY" -m venv "$REPO/.venv" || fail "venv failed. On Ubuntu run: sudo apt install python3-venv"
fi
say "Installing packages (first time takes a few minutes)"
"$REPO/.venv/bin/pip" install -q --upgrade pip
"$REPO/.venv/bin/pip" install -q -r "$REPO/requirements.txt"

say "Downloading pose model"
(cd "$REPO" && "$REPO/.venv/bin/python" -c 'import plumbline; plumbline.ensure_model("lite")')

if [[ $OS == Darwin ]]; then
  say "Building ~/Applications/Plumbline.app"
  if [[ $LOGIN == 1 ]]; then
    "$REPO/scripts/install_mac_app.sh"
  else
    "$REPO/scripts/install_mac_app.sh" --no-login
  fi
  echo
  echo "Done. Open Plumbline from ~/Applications or Spotlight."
  echo "First start: macOS asks for camera access. Click Allow."
  echo "  If you missed it: System Settings > Privacy & Security > Camera."
else
  say "Adding app launcher"
  mkdir -p "$(dirname "$DESKTOP")" "$(dirname "$ICON")"
  TMP_ICONS="$(mktemp -d)"
  "$REPO/.venv/bin/python" "$REPO/scripts/make_icon.py" "$TMP_ICONS"
  cp "$TMP_ICONS/icon_256x256.png" "$ICON"
  rm -rf "$TMP_ICONS"
  cat > "$DESKTOP" <<DESK
[Desktop Entry]
Type=Application
Name=Plumbline
Comment=Sitting posture monitor
Exec=sh -c 'cd "$REPO" && exec "$REPO/.venv/bin/python" -m plumbline'
Icon=plumbline
Terminal=false
Categories=Utility;Health;
DESK
  if [[ $LOGIN == 1 ]]; then
    mkdir -p "$(dirname "$AUTOSTART")"
    cp "$DESKTOP" "$AUTOSTART"
    say "Plumbline will start at login"
  else
    rm -f "$AUTOSTART"
  fi
  if ! id -nG | grep -qw video; then
    echo "Note: your user is not in the 'video' group. If the camera fails, run:"
    echo "  sudo usermod -aG video \$USER   (then log out and in)"
  fi
  echo
  echo "Done. Open Plumbline from the app menu, or run:"
  echo "  cd $REPO && .venv/bin/python -m plumbline"
fi
