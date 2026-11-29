# drone-follower

Onboard follower for an unmodified leader drone: a human picks the leader in a browser, presses Follow,
and the follower yaws toward it and holds an approximate separation. **No contact or terminal logic is
included, by design.** The minimum stand-off (`min_standoff_m`) is a hard floor in the controller.

Status: simulation and unit tests only. Nothing here has flown. Values in `configs/` are starting
experiments, not flight-approved parameters.

## Honest scope
- **Monocular prototype.** Range comes from the leader's known width (`Z = fx*L/w_px`). It is
  **approximate**, not metric, and the UI/status says so. The 2-4 m band is NOT guaranteed. Metric
  following needs validated, target-associated range (stereo or another sensor) and a passed range check.
- CSRT has no confidence score. Validity = geometry gates + an appearance (NCC) check. A learned
  detector to verify identity is the next step and is not included.
- MAVLink velocity/yaw-rate encoding is **unverified** on your Pixhawk firmware. Flight mode refuses to move
  until `mavlink_encoding_verified: true`, which you set only after SITL verification.

## Setup (isolated venv inside this folder)
Windows: `powershell -ExecutionPolicy Bypass -File setup.ps1`   Jetson/Linux: `bash setup.sh`

## Run
- Simulation (all scenarios): `python -m sim.closed_loop --all`   one: `--scenario straight`
  scenarios: straight, circle, stop_go, camera_dropout, vanish, scale_error (25% wrong leader width), no_select
- Tests: `python -m pytest tests -q` (add `-m "not slow"` to skip closed-loop sims)
- Replay a recording through the UI (no flight link): `python -m app.main --config configs/bench.yaml --source clip.mp4`
- Live bench: `python -m app.main --config configs/bench.yaml --source 0` then open `http://<jetson-ip>:8000`

## Architecture (app/)
capture (single owner, frame ids + capture timestamps, bounded history) -> tracking (CSRT + gates) ->
estimation (timestamped KF; predictions never refresh last-observation time) -> supervisor (authority,
state machine) -> controller (yaw + bounded fwd/back, slew limited, vz=0) -> mavlink_link (dry-run or
GUIDED velocity). web.py: FastAPI, MJPEG preview, freeze-frame selection tied to the exact frame id,
one active client, acknowledgements. runtime.py wires it; sim and live share the same code.

States: preview, tracking, ready, following, hold, manual, fault. Loss or stale data -> hold; resuming
always needs an explicit Follow. Stop is never rejected. RC takeover -> manual (software never fights the pilot).
Movement is forced off in `bench` and `replay` modes. Browser-loss policy is explicit (`client_loss_policy`).

## Before any flight (your document's gates)
A recorded-video perception, B camera timing/latency (measure capture-to-process; calibrate K), C range vs
independent distances, D frame/time conventions, E sim (done in part here), F bench with props removed,
G staged flight (hover+track, yaw only, then low-speed translation). Also pending: Pixhawk firmware family
and version check, Jetson 19 V boost/buck-boost supply (a step-down UBEC from 4S is not suitable),
payload/hover margin, DGCA rules, RC kill switch.

## Simulation results (synthetic render, 640x480, 30 fps, 0.05 s image + 0.10 s command latency)
Leader 0.6 m wide, desired separation 3.0 m, minimum stand-off 2.0 m. True (ground-truth) center distance after settling:

| scenario | outcome |
|---|---|
| straight (0.8 m/s) | settles ~3.5 m, 100% of time in 2-4 m band after settling, range estimate within ~3% of truth |
| circle | 3.3-4.0 m, 100% in band |
| stop_go | 2.09-4.1 m, 95.7% in band (small excursion on re-acceleration), floor never violated |
| scale_error (leader width assumed 25% too large) | true gap shrinks to 2.6-4.0 m: **approximate range is only as good as the assumed width** |
| camera_dropout (3 s) | Hold within 0.4 s of dropout, reacquired later, **did not resume without a new Follow** |
| vanish (leader disappears) | Hold via appearance check |
| no_select | zero motion |

Findings worth knowing:
1. **OpenCV CSRT does not update box size as the leader gets closer.** Size-based range froze at ~6 m while the true gap closed to 0.9 m
   (the follower overran the stand-off). Fixed here with a multi-scale template refinement (`_refine` in tracking.py) plus a braking
   envelope in the controller. A learned detector box would be the stronger source; verify on real footage (check A and C).
2. The simulation proves the logic and sign conventions, not real-world perception. Rendered drones are easy: real backgrounds,
   motion blur, vibration and attitude changes will degrade tracking and range.
3. With a P controller and a moving leader there is a steady-state offset (leader speed / kp). It stayed inside the band here.
