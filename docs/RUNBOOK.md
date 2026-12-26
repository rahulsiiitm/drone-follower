# Runbook: following starts AFTER takeoff

The software is idle until you ask. You fly; it follows only when every check passes.

## Setting up the Jetson (JetPack 7.2)
The Jetson needs JetPack 7.2 (Ubuntu 24.04, `R39` in `/etc/nv_tegra_release`), internet for the setup and about 15 GB of
free disk.
1. On the PC: `.\.venv\Scripts\python.exe -m tools.make_jetson_package`. It packs the code as it is and the trained model
   into `dist/drone-follower-jetson.tar.gz`. Copy it over: `scp dist/drone-follower-jetson.tar.gz <user>@<jetson>:`
2. On the Jetson: `tar xzf drone-follower-jetson.tar.gz && cd drone-follower && bash deploy/jetson_setup.sh`.
   It installs everything, makes the two TensorRT engines (lock and search; an engine takes one picture size only),
   compares them with the model on `models/check.jpg`, shows how many looks per second they manage and runs the tests.
   The lock was tested with 10 looks per second; with fewer it loses the drone more often, above all after a drawn box.
   Too slow: look at the power mode, `sudo nvpmodel -q`. 15W or 7W slows the GPU down; choose a higher mode in the menu
   at the top of the desktop, if the power supply can deliver it.
   Do not `pip install ultralytics` or any OpenCV yourself: pip's OpenCV cannot open the CSI camera. After any other
   pip install run `.venv/bin/python -m tools.check_jetson`; running the setup again repairs it.
3. Camera, once: switch off, plug in the IMX477, switch on. `sudo /opt/nvidia/jetson-io/jetson-io.py`, "Configure Jetson
   24pin CSI Connector", "Configure for compatible hardware", the IMX477 entry, "Save pin changes", "Save and reboot".
   Then `.venv/bin/python -m tools.check_jetson --camera`: 1280 x 720 with 30 pictures per second.
4. The eye alone, without a Pixhawk: `.venv/bin/python -m app.main --config configs/jetson-eye.yaml`, then open
   `http://<jetson>:8000`. Show it a drone: it is marked, and locked on after about a second.
   The HUD is at `http://<jetson>:8000/hud` (click for full screen). It only shows, it cannot command anything, and up to 3
   can watch. GAP is how far the drone is compared with the moment of the lock, from its size in the picture; a drone that
   turns looks narrower too. The picture gets smaller by itself on a slow connection.
5. A new version: pack and copy again, then `tar xzf drone-follower-jetson.tar.gz --exclude=drone-follower/configs`, so
   that calibration and settings on the Jetson stay, and run the setup again. A new model gets new engines by itself.
6. Pixhawk on the serial port: `sudo usermod -aG dialout $USER`, then log in again. On the Pixhawk
   (ArduCopter 4.0 or newer): TELEM2 to MAVLink 2 at 57600 (`SERIAL2_PROTOCOL 2`, `SERIAL2_BAUD 57`) and the power module
   set up (`BATT_MONITOR`, `BATT_CAPACITY`). The app asks for altitude, GPS and battery by itself.

## Bench test, propellers OFF
`.venv/bin/python -m app.main --config configs/jetson-bench.yaml`, then open `http://<jetson>:8000`.
It uses every setting of `configs/jetson.yaml` but never sends a movement command, whatever the flags say.
- `pixhawk` on the page: armed, mode, altitude, battery and GPS must be right and change when you change them.
  `follow_in_flight` says what would stop Follow in flight. `battery_unknown`: set up the power module.
  `altitude_unknown` with a mode shown: the firmware does not send data on request; update it or set `SR2_POSITION`,
  `SR2_EXT_STAT` and `SR2_EXTRA1` to 5.
- Follow is accepted here without these checks. Carry the leader around: `cmd` must turn towards it (`yaw_rate` above 0
  when it is on the right) and stop when it is hidden.
- `video` on the page: `frames` counts up, `stopped` stays empty.

## Recordings
Bench and flight runs leave `recordings/run-<date>.mjpeg` (every picture, without the box) and `run-<date>.jsonl` (what
the app saw and did; the `video` lines give frame id and time of each picture). To watch one or try the lock on it:
`python -m app.main --config configs/bench.yaml --source recordings/run-<date>.mjpeg`.
- Up to about 700 MB a minute. Recording ends by itself when less than 2 GB are free, so delete old runs.
- Unplugging the battery costs the last 2 seconds or so.
- A recording also serves as the clip for `calibrate_camera.py` and `range_check.py`, because it has exactly the
  resolution that is flown (for `range_check.py` put the distance in its name: `leader_3.0m.mjpeg`).

## Flow
1. Power on. Service starts (or `.venv/bin/python -m app.main --config configs/jetson.yaml`). Both need
   `flight_reviewed: true`, so enable the service only after the review; before, it would restart over and over. Open `http://<jetson>:8000`.
2. Pilot takes off manually (Stabilize/Loiter) and climbs above `engage_min_alt_m` (3 m).
3. Leader in view. If the search finds exactly one drone, the app locks on it by itself (button Auto lock). Otherwise tap
   a mark, or draw a box: Select target freezes the picture, drag a box closely around the leader within 20 s, Confirm
   box. The app takes the lock in the frozen picture and brings it to the present; on the PC that took about half as long
   as the drawing. Check that the lock is on the right drone, then wait for READY.
   - "No drone recognized in that box": the model must know the drone within a second after the frozen picture. Freeze
     a picture with the drone in front of something plain, not in front of a bare tree.
   - "The drone was lost between your picture and now", "Locking on took too long": select again, and draw faster.
   - Confirming another target while following stops the drone at once. Follow must be pressed again.
4. Pilot flips the RC mode switch to GUIDED. Press Follow. Refused unless: telemetry fresh, armed, GUIDED, alt >= 3 m, GPS fix, battery >= 25%.
   A value the Pixhawk does not send counts as not good enough. The refusal reason is shown.
5. Stop is always accepted. Target loss means Hold; Follow must be pressed again.
6. Any RC mode change away from GUIDED, disarm, stale telemetry or client loss ends control (Manual/Hold). Pilot RC always wins.

## Before any flight with movement
- [ ] Camera size decided, before the calibration: 1280x720 (`width` and `height` twice in `configs/jetson.yaml`: in
      `source` and below it). Keep it only if the picture shows the full field of view and `frame_id` on the page rises by
      30 a second; otherwise 640x360, with which the search sees distant drones worse
- [ ] `tools/calibrate_camera.py` done at that size, fx/fy/cx/cy pasted in config
- [ ] `tools/range_check.py` run with tape-measured clips; bias and p90 error known; separation margin set from it
- [ ] Detector trained, exported on the Jetson, `detector.weights` set, tracking checked on a recording
- [ ] SITL: velocity command (BODY_OFFSET_NED, vel + yaw rate) verified on YOUR firmware; then `mavlink_encoding_verified: true`
- [ ] Bench with props OFF passed with `configs/jetson-bench.yaml` (see above), recording looked at afterwards
- [ ] Then, in order: `flight_reviewed: true`, `movement_enabled: true`, `allow_translation: true` (low `fwd_max`, open field, RC in hand, geofence + RTL failsafe set on the FC)

## Limits you must know
Range is monocular and approximate. Stand-off floor is `min_standoff_m`; the software never goes closer. No contact logic exists here. Not validated in flight yet.
