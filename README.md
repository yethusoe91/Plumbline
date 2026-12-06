# Plumbline

Local, real-time sitting-posture monitor for a small secondary screen (5"–7", ~1024×600).
It uses a GoPro HERO9 Black as a USB webcam, MediaPipe Pose (lite model, CPU) for landmarks and OpenCV for the HUD.
Everything runs on your machine. The only network call is a one-time download of the ~6 MB pose model on first run.

```
┌──────────────────────────────── status-colored border ─────────────────────────────────┐
│ ┌───────────────────────────────────────────┐ ┌──────────────────────────────────────┐ │
│ │                                           │ │ GOOD / CHECK / SLOUCH                │ │
│ │    live video                             │ │ reason (e.g. "Head forward / down")  │ │
│ │    ears · shoulders · alignment lines     │ │ SLOUCHING FOR          0:14          │ │
│ │                                           │ │ GOOD POSTURE (SESSION) 87%           │ │
│ │                                           │ │ SITTING / BREAK AT 45  23:10  ▓▓▓░░  │ │
│ │  [ STAND UP & STRETCH ] (after 45 min)    │ │ Neck · Lean-in · Shoulders · Tilt    │ │
│ └───────────────────────────────────────────┘ └──────────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

## Install the Mac app (no Python needed)

1. Open `Plumbline-<version>-mac-arm64.dmg` and drag **Plumbline** to **Applications**. Apple silicon Macs only.
2. Open Plumbline. The app is not notarized, so macOS blocks the first start. Go to **System Settings → Privacy & Security**, scroll down and click **Open Anyway** next to Plumbline. Only needed once.
3. Click **Allow** for the camera.

Settings and history live in `~/Library/Application Support/Plumbline`.

Build the `.dmg` yourself: `./install.sh && ./packaging/build_mac.sh` (output in `dist/`).

## Quick install from source (macOS and Ubuntu)

```bash
git clone <repo-url> plumbline
cd plumbline
./install.sh            # add --login to start at login
```

- **macOS:** needs Python 3.10–3.12 (`brew install python@3.12` if missing). Builds `~/Applications/Plumbline.app`; open it from Spotlight. On first start click **Allow** for the camera.
- **Ubuntu 22.04 / 24.04:** the script lists any missing `apt` packages and stops; install them and run it again. Then open Plumbline from the app menu.
- Any webcam works. A small second screen is optional; without one the window opens on the main screen.
- Remove: `./install.sh --uninstall` (keeps your settings and history).

## Features

- **Waits for an external camera.** Plumbline stays idle, with no window and no camera use, until an external camera such as the GoPro is plugged in.
  - The built-in FaceTime camera, Desk View and iPhone Continuity Camera are ignored.
  - When the GoPro is unplugged, the window closes and Plumbline waits again.
  - `--any-camera` allows the built-in camera too; `--camera N` pins one camera; `--auto-camera` goes back to auto-select.
- Posture metrics, smoothed and compared against your own calibrated baseline:
  - **Neck / forward-head**: vertical ear-to-shoulder distance divided by shoulder width. When your head drops or juts forward, this ratio shrinks.
  - **Lean-in / screen proximity**: shoulder width relative to the baseline. Larger means closer to the screen.
  - **Shoulder tilt**: angle of the shoulder line, in degrees, compared with the baseline.
  - **Head tilt**: angle of the ear line, in degrees.
  - **Side view mode** (`--view side`): true ear-over-shoulder angle from vertical, the most accurate forward-head measure.
- Status border: **green** good, **yellow** check, **red** slouch. The border pulses once the slouch alert fires.
- Debounced alerts:
  - A status change must hold for 1.2 s before it shows.
  - The chime plays only after 20 s of continuous slouching (10 s when looking at a phone); flickers back to good under 2 s don't reset the timer.
  - The chime repeats at most every 60 s.
- Stand-up reminder after 45 min of continuous sitting: flashing banner, chime and desktop notification. The sitting timer resets after you leave the frame for 90 s.
- **Coaching tips** name the fix, not only the problem: "Chin back, lift your head", "Sit back - too close to screen", "Level shoulders - left is low", "Straighten head - tilting right".
- **Good streak**: the panel shows how long you've held good posture, with a toast every 20 min of streak.
- **20-20-20 eye break**: every 20 min of screen time, a soft chime and a 20 s banner remind you to look about 6 m / 20 ft away.
- **Daily history** in `history.json`, kept locally:
  - Good / check / slouch time, slouch alerts, breaks, eye breaks and best streak per day.
  - The panel shows today's good-posture %; press `H` for a 7-day bar chart.
- **Pause**:
  - `P` pauses manually.
  - Plumbline pauses automatically while the Mac is locked. The camera is released while paused.
  - A pause or sleep longer than 90 s counts as a break and resets the sitting timer.
- **GoPro front screen as an alert.** Plumbline turns the HERO9's front screen off while your posture is fine. It switches it on, showing your live view, when you slouch or a stand-up break is due.
  - Control goes over the USB link through the Open GoPro HTTP API at `172.2x.1yy.51:8080`, found automatically. The webcam stream keeps running.
  - The screen stays on for at least 4 s so it doesn't flicker.
  - On quit, the original front-screen setting is restored.
  - On connect, Plumbline sets the rear-screen saver to 1 min (the rear screen goes dark to save power and heat) and the front-screen saver to "Never", so alerts can always light the front screen. Change these under `gopro_screen.apply_on_connect`: setting `159` is the rear saver (1 = 1 min, 0 = never) and `158` is the front saver (0 = never, 1 = match rear). `86` = 0 keeps GoPro voice control (the always-listening microphone) off, and `87` = 0 mutes camera beeps.
  - Press `G` to turn the feature on or off.
- **Menu-bar item (macOS).** A plumb-bob icon in the menu bar shows your status in color. While you slouch, the bob fills up with red like a gauge; it is full when the chime plays. No text by default.
  - The menu keeps daily actions only: show / hide the mini screen, calibrate, history, pause for 30 min or until tomorrow (or resume), mute, **How to sit…** (plays the coach on the dashboard), **Settings…** (opens the Settings tab) and quit.
  - Closing the mini-screen window keeps Plumbline running in the menu bar. Choose **Show mini screen** to bring it back.
- **Mini app tabs.** The mini screen has three tabs: **Dashboard** (status and tip, a small camera view with the posture lines, Today / Good streak / Sitting, last 7 days, most common issue, last 24 h, an **Up next** card with stand-up / eye-break / chime state, and the coach card when posture is wrong), **History** (7-day chart), **Settings** and **Info** (how it works and privacy). Click a tab, or press `Tab`, `H`, `,` or `I`.
- **Settings tab.** Change chime delay, repeat, stand-up and eye-break times, sound, mute during calls, quiet hours, sensitivity (Low / Normal / High), camera (Auto / HERO9 / FaceTime), GoPro alerts, start at login, % in the menu bar and the weekly summary. Changes apply at once and are saved to `config.json`. No browser, no web server.
- **Alert sound.** Pick **Bubbles** (soft boops, default), **Music box** or **Classic** in Settings; picking one plays a preview.
- **Moved? Recalibrate.** If your shoulders shift sideways or up/down, or you sit much farther back, for 15 s, or you stay Check/Slouch for 3 min, the dashboard asks "Looks like you moved. Recalibrate?" and the Calibrate button turns blue. It never recalibrates by itself. The status card shows when you last calibrated.
- **Video calls.** macOS usually shares the camera, so monitoring continues during a call with chimes muted. If the call app takes the camera, the dashboard shows **On a call** and resumes by itself afterwards.
- **Looking down at a phone.** When your nose drops well below your ears (head pitched down), the tip becomes "Lift your phone to eye level" and the chime comes after half the delay, because your eyes are not on the screen. Needs a calibration made with this version.
- **iPhone as camera (Continuity Camera).** No GoPro? Mount an iPhone (iOS 16+, same Apple ID, Wi-Fi and Bluetooth on) near the monitor, landscape, at eye height, on a charger. It works with the MacBook lid closed on an external display. **Auto** picks the GoPro first, then the iPhone; the iPhone's "Desk View" camera is never used. Android works through a virtual-webcam app such as DroidCam or Camo.
- **Figure view (no photo).** The camera tile draws only a simple figure (head, neck, shoulder bar) from the pose points, over a dashed blue "ghost" of your calibrated posture, plus a bubble level for the shoulders. No face or room on screen, safe for screen sharing. Press `V` to see the real camera for 8 s, or set **Camera tile: Photo** in Settings.
- **Menu-bar icon.** A plain plumb-bob outline like other Mac menu-bar icons (white on a dark bar, black on a light bar) with a small status dot: green Good, orange Check, red Slouch, blue Recalibrate, grey waiting, no dot when paused.
- **Camera menu.** Click the camera name in the top bar to switch camera (Auto, HERO9, iPhone, FaceTime). Esc or a click outside closes it.
- **New camera → recalibrate.** Calibration remembers its camera. On a different camera, or when you sit in a clearly different place, the dashboard shows only a blue **Recalibrate** card: no posture verdict, no chime and nothing counted until you recalibrate, because the old baseline would give wrong answers.
- **Can't see you.** If your shoulders are outside the image (e.g. the MacBook camera sees only your face), it says so instead of guessing.
- **GoPro front-screen alerts** run only while the GoPro is the active camera.
- **Quiet chimes.**
  - Chimes are muted automatically while any app uses the microphone (Zoom, Meet, FaceTime calls).
  - Optional quiet hours, for example 22:00 to 09:00.
  - The footer shows why sound is off: Muted, Quiet hours or On a call.
- **Last 24 h strip** under the video: one block per 30 min, colored by the posture you had most in that half hour; grey means away.
- **Most common issue**: the dashboard and the History tab (`H`) shows which problem happened most today (head forward, leaning in, uneven shoulders, head tilt) and the hour it happens most.
- **Weekly summary**: a desktop notification on Sunday at 20:00 with your 7-day average, best day, breaks and most common issue.
- Press `?` on the mini screen to show all keys.
- Only one copy runs at a time.
- Calibration and settings persist in `config.json`.
- Low CPU:
  - Lite pose model at 640 px inference width, capped at 15 fps.
  - A background thread always hands over the newest frame, so no stale-buffer lag.

## Keys

| Key | Action |
|-----|--------|
| `C` | Calibrate: sit upright, press C, hold still 3 s. The baseline is saved to `config.json` |
| `M` | Mute / unmute chimes (saved) |
| `P` | Pause / resume. The camera is released while paused |
| `H` | History tab (press again for the dashboard) |
| `,` | Settings tab |
| `I` | Info tab (how it works, privacy) |
| `Tab` | Next tab |
| `R` | Reset session timers (sitting, slouch, streak). History is kept |
| `F` | Toggle fullscreen on the display the window is on (saved) |
| `N` | Switch to the next camera; pins it and turns auto-select off (saved) |
| `G` | Turn GoPro front-screen alerts on / off (saved) |
| `V` | Show the real camera photo for 8 s (figure view) |
| `?` | Show / hide the keys help |
| `Q` / `Esc` | Quit |

## 1. Setup and run

Requires Python 3.10–3.12. MediaPipe wheels lag the newest Python, and 3.11 is the safe choice.

```bash
cd ~/dev/plumbline
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python plumbline.py --list-cameras
python plumbline.py
```

The first run downloads `models/pose_landmarker_lite.task`. After that the app works offline.

**macOS camera permission:** the first time, macOS asks whether your terminal (Terminal, iTerm, VS Code…) may use the camera. If you denied it, or `--list-cameras` prints `not authorized to capture video`, enable the terminal under **System Settings → Privacy & Security → Camera**, then restart the terminal.

Useful flags:

```bash
python plumbline.py --camera 1
python plumbline.py --view side
python plumbline.py --window-pos 1512 0 --fullscreen
python plumbline.py --size 800x480
python plumbline.py --fps 10 --model lite
python plumbline.py --alert-seconds 15 --break-minutes 50
python plumbline.py --mute --no-mirror
```

`--camera`, `--view`, `--window-pos` and `--size` are written to `config.json`, so next time a plain `python plumbline.py` is enough.

## 2. GoPro HERO9 Black as a webcam

1. **Update the camera firmware.** Webcam mode needs HERO9 firmware v1.50 or newer. Update via the GoPro Quik phone app, or manually from GoPro's support site.
2. **Install the GoPro Webcam desktop app** (macOS / Windows) from GoPro's support site; search "GoPro Webcam". The HERO9 is not a native UVC webcam, so this app creates the video device OpenCV sees.
3. **Set USB mode on the camera:** *Swipe down → Preferences → Connections → USB Connection → GoPro Connect*.
4. **Connect with USB-C.** Use a data-capable cable directly to the computer, or a powered hub. The GoPro Webcam menu-bar or tray icon shows a blue dot when the camera is ready.
5. **Set the lens to Linear.** Open the GoPro Webcam icon → *Preferences* → *Field of View* → **Linear**. Linear removes fisheye distortion, which keeps the shoulder line straight and the measurements accurate.
6. **Set the resolution to 720p** in the same Preferences menu. This lowers USB bandwidth, CPU load and camera heat; 1080p is not needed for pose.
7. **Start the stream.** Choose *Show Preview* or *Start Webcam* once. If `--list-cameras` reports `(black frame)`, the webcam app isn't streaming yet.

### Run without the battery (long desk sessions)

The HERO9 runs from USB-C power with the battery removed. This is GoPro's own recommendation for long webcam use, because the battery is the main heat source and it gets stressed by constant charging.

1. Power off the camera and unplug USB.
2. Open the side door and remove the battery. The door detaches completely, so leave it off for airflow and cable access.
3. Plug USB-C straight into the computer, or into a powered hub, and power the camera on.
4. Lower the heat further:
   - Turn the front screen off.
   - Set the rear-screen brightness low and enable screen saver: *Preferences → Displays*.
   - Keep the camera out of direct sunlight.
   - Add a small clip-on fan if the camera still runs warm.

If the camera won't boot or keeps rebooting without the battery, the port can't supply enough current. Use a USB-C port directly on the computer or a powered hub.

### Camera placement

- **Front view (default):**
  - Center the camera on top of the main or mini monitor, around chest-to-eye height, 60–100 cm away.
  - Frame your head and both shoulders plus some chest.
  - Keep the camera straight and level, because a tilted camera reads as shoulder tilt. Calibration absorbs small offsets.
- **Side view (`--view side`):**
  - Place the camera 90° to your side at shoulder height, with the ear and shoulder on the near side visible.
  - This is the best setup for forward-head posture.
  - Calibrate separately; front and side baselines are stored independently.

After placing the camera, sit upright and press **C**. Recalibrate whenever you move the camera or chair.

## 3. Put the window on the mini display

### Automatic (default)

On launch, Plumbline looks for a secondary display.
- If it finds one, it opens on that display and goes fullscreen. When several are connected, it picks the smallest.
- With only one display, it opens as a normal 1024×600 window.
- `python plumbline.py --list-displays` shows what it detects and which display it will use.
- Turn this off with `--no-auto-place`, or set `"auto_place": false` in `config.json`.
- Passing `--window-pos X Y` overrides auto-placement.

### Mac app + start at login (recommended)

```bash
./scripts/install_mac_app.sh
./scripts/install_mac_app.sh --no-login
./scripts/install_mac_app.sh --uninstall
```

The installer builds `~/Applications/Plumbline.app`, which you can open from Spotlight or Launchpad. It also adds a login agent, so Plumbline starts at login and waits quietly until the GoPro is plugged in.
- On the first start, macOS asks whether **Plumbline** may use the camera. Click **Allow**.
- While the window is open, the Dock shows the Plumbline icon (the window is drawn by Python).
- The menu-bar item starts with the app. It needs `rumps`, which `requirements.txt` installs on macOS.
- Output goes to `~/Library/Logs/Plumbline.log`.
- Re-run the installer after moving the project folder.

### Double-click launcher (macOS)

`Plumbline.command` opens Terminal and starts the app. If `.venv` is missing, it creates it and installs the requirements first. Drag the file to the Dock, or add it under **System Settings → General → Login Items** to start Plumbline at login. On the first launch, macOS asks Terminal for camera access; click **Allow**.

### Manual position (macOS)

1. Connect the mini display, then go to **System Settings → Displays**.
   - Set it to **Use as: Extended display**.
   - Choose its native resolution, e.g. 1024×600. If it isn't listed, click **Advanced… → Show resolutions as list**.
   - Under **Arrange…**, drag the mini display to match where it physically sits (below or beside the main monitor).
2. Work out its top-left coordinate, in points, relative to the main display's top-left (0, 0):
   - Mini display to the **right** of a main display that is 1512 pt wide: `--window-pos 1512 0`.
   - Mini display **below** a main display that is 982 pt tall: `--window-pos 0 982`. Add a horizontal offset if it's not left-aligned.
   - To the **left of** or **above** the main display: use negative values, e.g. `--window-pos -1024 0`.
   - Main display size: **Apple menu → About This Mac → More Info → Displays**, or use the "looks like" resolution in Displays settings.
3. Run `python plumbline.py --window-pos <x> <y>`. The window opens on the mini display at 1024×600; you can also drag it there by hand.
4. Press **F** for fullscreen on that display. This is saved, so the app starts fullscreen next time.
   - Keep **System Settings → Desktop & Dock → Mission Control → "Displays have separate Spaces"** turned **on**. Otherwise a fullscreen window on the mini display blanks the main display's Space.

### Windows

*Settings → System → Display*: arrange the displays and select **Extend these displays**. Coordinates are relative to the main display. A mini screen to the left gets a negative x, for example `--window-pos -1024 0`. Then press **F**.

### Linux (X11)

`xrandr` lists each output's geometry, e.g. `HDMI-1 connected 1024x600+1920+0`. Use the `+X+Y` part as the position: `--window-pos 1920 0`.

### Other screen sizes

The HUD scales to any size; text and layout scale with height. For an 800×480 panel use `--size 800x480`. To show the whole camera frame instead of cropping it to fill, set `"video_fit": "fit"` in `config.json`.

## Configuration (`config.json`)

The file is created on first run. Delete it to return to the defaults. Main keys:

| Key | Default | Meaning |
|-----|---------|---------|
| `camera.index` | auto | Pinned camera index (used when `auto_select` is false) |
| `camera.auto_select` | true | Pick the camera by name: GoPro/HERO first, then any external camera |
| `camera.require_external` | true | Prefer an external camera. Auto still falls back to the built-in one when nothing else is connected, and switches to the GoPro or iPhone as soon as one appears |
| `camera.ignore_words` | facetime, built-in | Camera names treated as built-in ("Desk View" is always skipped) |
| `camera.poll_s` | 5 | How often to check for the camera while waiting |
| `camera.width/height` | null (camera default) | Requested capture size |
| `camera.mirror` | true | Mirror the preview (metrics are unaffected) |
| `display.width/height` | 1024×600 | HUD canvas size |
| `display.x/y` | null | Window position |
| `display.fullscreen` | false | Start fullscreen |
| `display.video_fit` | `fill` | `fill` crops to fill, `fit` letterboxes |
| `display.camera_view` | `figure` | `figure` draws you as a figure over your calibrated ghost; `photo` shows the camera image |
| `display.auto_place` | true | Move to the secondary display when no x/y is set |
| `display.auto_fullscreen` | true | Go fullscreen when auto-placed on a secondary display |
| `processing.fps` | 15 | Processing cap; 10 is plenty and lowers CPU |
| `processing.inference_width` | 640 | Frame width sent to the model; 480 means less CPU |
| `processing.model` | `lite` | `lite` or `full` |
| `processing.smoothing` | 0.35 | EMA factor; lower is smoother but slower to react |
| `posture.view` | `front` | `front` or `side` |
| `posture.status_hold_s` | 1.2 | Time a status must hold before it shows |
| `posture.neck_drop_warn/bad` | 0.10 / 0.20 | Neck ratio drop vs baseline (10% / 20%) |
| `posture.lean_in_warn/bad` | 0.10 / 0.20 | Shoulder width growth vs baseline |
| `posture.shoulder_tilt_warn/bad` | 4 / 8 | Degrees |
| `posture.head_roll_warn/bad` | 9 / 16 | Degrees |
| `posture.side_angle_warn/bad` | 8 / 15 | Degrees beyond the baseline (side view) |
| `alerts.slouch_alert_s` | 20 | Continuous slouch time before the chime |
| `alerts.slouch_grace_s` | 2 | Brief non-slouch time that doesn't reset the slouch timer |
| `alerts.repeat_s` | 60 | Minimum gap between slouch chimes |
| `alerts.muted` | false | Mute chimes |
| `alerts.border_pulse` | true | Pulse the border while the slouch alert is active |
| `alerts.notify_on_slouch` | false | Desktop notification on slouch (off by default to be gentle) |
| `alerts.notify_on_break` | true | Desktop notification for the stand-up reminder |
| `alerts.break_after_min` | 45 | Sitting minutes before the reminder |
| `alerts.break_repeat_min` | 5 | Repeat interval for the reminder |
| `alerts.away_reset_s` | 90 | Time out of frame, paused or asleep that counts as a break |
| `alerts.auto_pause_on_lock` | true | Pause while the Mac is locked |
| `alerts.eye_break_min` | 20 | Minutes of screen time between eye breaks (0 = off) |
| `alerts.eye_break_s` | 20 | Eye break banner length |
| `alerts.streak_toast_min` | 20 | Celebrate each N minutes of good-posture streak (0 = off) |
| `alerts.mute_during_calls` | true | No chimes while the microphone is in use |
| `alerts.quiet_hours` | off, 22:00-09:00 | `enabled`, `start`, `end`: no chimes in this window |
| `alerts.weekly_summary` | true | Weekly summary notification |
| `alerts.weekly_day` / `weekly_hour` | 6 / 20 | Day (0 = Monday, 6 = Sunday) and hour for the summary |
| `gopro_screen.enabled` | true | Drive the GoPro front screen from posture |
| `gopro_screen.host` | auto | Camera address; auto = `<USB subnet>.51` |
| `gopro_screen.show_on` | `slouch` | `slouch` = as soon as SLOUCH, `alert` = only after the slouch chime delay, `check` = CHECK or SLOUCH |
| `gopro_screen.on_mode` / `off_mode` | 3 / 0 | Front LCD mode: 0 off, 1 status only, 2 actual view, 3 full screen |
| `gopro_screen.min_on_s` | 4 | Minimum time the front screen stays on |
| `gopro_screen.restore_on_exit` | true | Put the original front-screen mode back on quit |
| `calibration.seconds` | 3 | Calibration sampling time |
| `calibration.baselines` | {} | Saved baselines per view |

How the app makes sound and notifications on each platform:

| Platform | Chime | Desktop notification |
|----------|-------|----------------------|
| macOS | `afplay` | `osascript` (shown as from Script Editor; allow it in Notification settings) |
| Linux | `paplay` / `aplay` | `notify-send` |
| Windows | `winsound` | — |

The alert sounds are generated locally into `sounds/` the first time each one is needed. No extra packages are needed for sound or notifications.

## Troubleshooting

- **Tuning alerts.** Run `.venv/bin/python plumbline.py --log-metrics logs/metrics.csv` to write one row per second with the level, the issue and the posture numbers (no images). Useful to see why it said Check or Slouch.

- **`No working cameras found`**:
  - Make sure the GoPro Webcam app shows the camera as connected.
  - Grant camera permission to your terminal (macOS).
  - Close other apps that use the camera, such as Zoom or the GoPro preview window.
- **Wrong camera** (built-in FaceTime camera instead of the GoPro): press `N` until the GoPro feed shows, or run with `--camera N`.
- **Status is always CHECK/SLOUCH**: recalibrate (`C`) while sitting upright. Front-view metrics are relative to your baseline, so a stale baseline after moving the camera gives false alarms.
- **Too sensitive / not sensitive enough**: raise or lower the `*_warn`/`*_bad` thresholds, or `slouch_alert_s`.
- **High CPU**: `--fps 10`, `"inference_width": 480`, GoPro at 720p.
