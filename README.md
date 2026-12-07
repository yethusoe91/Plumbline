# Plumbline

A sitting-posture monitor for your desk. It watches you through a webcam, compares you with your own upright posture, and chimes when you slouch.

Everything runs on your computer. No video leaves it.

![Dashboard](docs/dashboard.png)

![Slouch alert](docs/slouch.png)

## Features

- Spots head forward or down, leaning in, uneven shoulders, head tilt and looking down at a phone.
- Tells you the fix ("Chin back, lift your head"), not only the problem.
- Gentle chime after you slouch for a while, never on a quick glance.
- Stand-up, eye-break (20-20-20) and "shift position" reminders.
- Today and 7-day history, top issue of the day, good-posture streak.
- Figure view: the camera tile shows a simple figure, not your face or room. Safe for screen sharing.
- Quiet hours. On macOS also quiet during calls, and pauses when the screen locks.
- Works with any webcam: built-in or external. Made for a small second screen (about 1024×600), but works on any screen.
- macOS menu-bar icon in your posture colour.

## Install

### Mac app

1. Download `Plumbline-<version>-mac-arm64.dmg` from [Releases](../../releases), open it and drag **Plumbline** to **Applications**.
2. The first start is blocked because the app is not notarized. Open **System Settings → Privacy & Security** and click **Open Anyway**. Only once.
3. Click **Allow** for the camera.

### Ubuntu 22.04 / 24.04

Download `plumbline_<version>_amd64.deb` from [Releases](../../releases), then:

```bash
sudo apt install ./plumbline_*.deb
```

Open Plumbline from the app menu.

### From source (macOS or Ubuntu)

```bash
git clone https://github.com/yethusoe91/Plumbline.git
cd Plumbline
./install.sh            # add --login to start at login
```

Needs Python 3.10–3.12. On Ubuntu the script prints any missing `apt` packages. Remove with `./install.sh --uninstall`.

## Use

1. Sit upright and press **C** (or click Calibrate). Hold still for 3 s.
2. Work. Plumbline chimes when you slouch and shows how to fix it.

| Key | Action |
|-----|--------|
| `C` | Calibrate |
| `P` | Pause / resume |
| `M` | Mute / unmute |
| `H` `,` `I` `Tab` | History, Settings, Info, next tab |
| `N` | Next camera |
| `F` | Fullscreen |
| `?` | All keys |

Change timings, sounds, sensitivity and camera in the **Settings** tab.

## Your data

Settings and history stay on your computer:

- Mac app: `~/Library/Application Support/Plumbline`
- Ubuntu package: `~/.local/share/plumbline`
- From source: the repo folder (`config.json`, `history.json`)

## Troubleshooting

- **No camera:** allow camera access (macOS: System Settings → Privacy & Security → Camera). Close other apps using the camera. On Ubuntu, add yourself to the `video` group: `sudo usermod -aG video $USER`, then log out and in.
- **Wrong camera:** press `N`, or pick one in Settings.
- **Camera glitches on macOS:** Plumbline uses native macOS capture. To go back to OpenCV, set `"backend": "opencv"` under `"camera"` in `config.json` and restart.
- **Always Check or Slouch:** recalibrate with `C` while sitting upright, especially after moving the camera.

## Build

- Mac `.dmg`: `./packaging/build_mac.sh`
- Ubuntu `.deb` (on Ubuntu): `./packaging/build_deb.sh`
- Pushing a `v*` tag builds both on GitHub Actions and attaches them to a release.

## License

MIT
