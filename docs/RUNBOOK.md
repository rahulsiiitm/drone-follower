# Runbook: following starts AFTER takeoff

The software is idle until you ask. You fly; it follows only when every check passes.

## Flow
1. Power on. Service starts (or `python -m app.main --config configs/jetson.yaml`). Open `http://<jetson>:8000`.
2. Pilot takes off manually (Stabilize/Loiter) and climbs above `engage_min_alt_m` (3 m).
3. Leader in view. In the UI, drag a box on the frozen frame around the leader, wait for READY.
4. Pilot flips the RC mode switch to GUIDED. Press Follow. Refused unless: telemetry fresh, armed, GUIDED, alt >= 3 m, GPS fix, battery >= 25%. The refusal reason is shown.
5. Stop is always accepted. Target loss means Hold; Follow must be pressed again.
6. Any RC mode change away from GUIDED, disarm, stale telemetry or client loss ends control (Manual/Hold). Pilot RC always wins.

## Before any flight with movement
- [ ] `tools/calibrate_camera.py` done, fx/fy/cx/cy pasted in config
- [ ] `tools/range_check.py` run with tape-measured clips; bias and p90 error known; separation margin set from it
- [ ] Detector trained, exported on the Jetson, `detector.weights` set, tracking checked on a recording
- [ ] SITL: velocity command (BODY_OFFSET_NED, vel + yaw rate) verified on YOUR firmware; then `mavlink_encoding_verified: true`
- [ ] Bench with props OFF: Follow commands logged, movement still disabled
- [ ] Then, in order: `flight_reviewed: true`, `movement_enabled: true`, `allow_translation: true` (low `fwd_max`, open field, RC in hand, geofence + RTL failsafe set on the FC)

## Limits you must know
Range is monocular and approximate. Stand-off floor is `min_standoff_m`; the software never goes closer. No contact logic exists here. Not validated in flight yet.
