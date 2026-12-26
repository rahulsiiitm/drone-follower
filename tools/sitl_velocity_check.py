"""SITL check of the follower's velocity command (BODY_OFFSET_NED, vx/vy/vz + yaw rate, type mask 1479).

ArduPilot SITL ONLY. Refuses to run unless the vehicle reports SIM_* params and the link is tcp/udp.
Sends commands through app.mavlink_link.MavlinkLink.send (the exact code path used in flight), with an
in-memory config; configs/jetson.yaml is never read or changed.

Run SITL on the same ArduCopter release as the Pixhawk (WSL Ubuntu):
    cd ardupilot && git checkout Copter-4.x.y && git submodule update --init --recursive
    Tools/autotest/sim_vehicle.py -v ArduCopter --no-mavproxy      # listens on tcp:5760
Then on Windows:
    .\\.venv\\Scripts\\python.exe -m tools.sitl_velocity_check --connect tcp:<wsl-ip>:5760 --out sitl_report.json

Exit code 0 only if every phase passes. Pass -> you may set mavlink_encoding_verified yourself."""
import argparse
import json
import math
import sys
import time

from app.mavlink_link import TYPE_MASK_VEL_YAWRATE, MavlinkLink
from app.types import MotionRequest

RATE_HZ = 10.0

# name, (vx, vy, vz, yaw_rate), seconds, expectations on the last half of the window
PHASES = [
    ("forward", (1.0, 0.0, 0.0, 0.0), 8.0, {"fwd": (1.0, 0.25), "right": (0.0, 0.25), "vd": (0.0, 0.2)}),
    ("right", (0.0, 1.0, 0.0, 0.0), 8.0, {"fwd": (0.0, 0.25), "right": (1.0, 0.25), "vd": (0.0, 0.2)}),
    ("climb", (0.0, 0.0, -0.5, 0.0), 6.0, {"vd": (-0.5, 0.2), "hspeed_max": 0.3}),
    ("yaw_cw", (0.0, 0.0, 0.0, 0.3), 8.0, {"yaw_rate": (0.3, 0.08), "hspeed_max": 0.3}),
    ("fwd_plus_yaw", (1.0, 0.0, 0.0, 0.3), 10.0, {"fwd": (1.0, 0.3), "right": (0.0, 0.3), "yaw_rate": (0.3, 0.1)}),
]
STOP_SPEED = 0.2
STOP_DEADLINE_S = 6.0


# ---------- pure helpers (unit tested without SITL) ----------
def body_vel(vn, ve, yaw):
    """NED horizontal velocity -> (forward, right) in the heading frame."""
    c, s = math.cos(yaw), math.sin(yaw)
    return vn * c + ve * s, -vn * s + ve * c


def mean_yaw_rate(samples):
    """samples: [(t, yaw)], yaw wrapped to +-pi. Returns rad/s from unwrapped endpoints."""
    if len(samples) < 2:
        return float("nan")
    total, prev = 0.0, samples[0][1]
    for _, y in samples[1:]:
        d = (y - prev + math.pi) % (2 * math.pi) - math.pi
        total, prev = total + d, y
    dt = samples[-1][0] - samples[0][0]
    return total / dt if dt > 0 else float("nan")


def evaluate(samples, expect):
    """samples: [(t, telemetry)] over the settled window. Returns (ok, measured, failures)."""
    if len(samples) < 5:
        return False, {}, ["too few telemetry samples"]
    n = len(samples)
    bv = [body_vel(s.vn, s.ve, s.yaw) for _, s in samples]
    meas = {
        "fwd": sum(b[0] for b in bv) / n,
        "right": sum(b[1] for b in bv) / n,
        "vd": sum(s.vd for _, s in samples) / n,
        "hspeed": sum(math.hypot(s.vn, s.ve) for _, s in samples) / n,
        "yaw_rate": mean_yaw_rate([(t, s.yaw) for t, s in samples]),
    }
    fails = []
    for k, v in expect.items():
        if k == "hspeed_max":
            if meas["hspeed"] > v:
                fails.append(f"hspeed {meas['hspeed']:.2f} > {v}")
        else:
            target, tol = v
            if not abs(meas[k] - target) <= tol:
                fails.append(f"{k} {meas[k]:.2f} not within {target}+-{tol}")
    return not fails, {k: round(x, 3) for k, x in meas.items()}, fails


def is_safe_endpoint(conn_str):
    return conn_str.startswith(("tcp:", "udp:", "udpin:", "udpout:"))


# ---------- SITL interaction ----------
def probe(conn_str, timeout=30.0):
    """Separate short connection: confirm SITL, read firmware version and GUID_TIMEOUT."""
    from pymavlink import mavutil
    m = mavutil.mavlink_connection(conn_str)
    hb = m.wait_heartbeat(timeout=timeout)
    if hb is None:
        raise SystemExit("no heartbeat")
    info = {"sysid": m.target_system, "compid": m.target_component, "autopilot": hb.autopilot}
    found = {}
    for name in ("SIM_SPEEDUP", "GUID_TIMEOUT"):
        m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
        t0 = time.time()
        while time.time() - t0 < 3:
            p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
            if p is not None and p.param_id.rstrip("\x00") == name:
                found[name] = p.param_value
                break
    m.mav.command_long_send(m.target_system, m.target_component,
                            mavutil.mavlink.MAV_CMD_REQUEST_MESSAGE, 0,
                            mavutil.mavlink.MAVLINK_MSG_ID_AUTOPILOT_VERSION, 0, 0, 0, 0, 0, 0)
    av = m.recv_match(type="AUTOPILOT_VERSION", blocking=True, timeout=3)
    if av is not None:
        v = av.flight_sw_version
        info["firmware"] = f"{(v >> 24) & 0xFF}.{(v >> 16) & 0xFF}.{(v >> 8) & 0xFF}"
        info["git"] = bytes(av.flight_custom_version).hex()[:8]
    info.update(found)
    m.close()
    if "SIM_SPEEDUP" not in found:
        raise SystemExit("SIM_SPEEDUP param absent: this is not SITL. Refusing.")
    return info


def wait_for(pred, timeout, step=0.2):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(step)
    return False


def stream(link, cmd, seconds):
    """Send cmd at RATE_HZ; collect telemetry from the second half (settled)."""
    vx, vy, vz, yr = cmd
    t0, samples = time.monotonic(), []
    while (now := time.monotonic()) - t0 < seconds:
        link.send(MotionRequest(t_issue=now, expiry_s=0.5, vx=vx, vy=vy, vz=vz, yaw_rate=yr))
        if now - t0 >= seconds / 2:  # ATTITUDE/LOCAL_POSITION_NED requested at 20 Hz, so each tick is fresh
            samples.append((now, link.telemetry()))
        time.sleep(1.0 / RATE_HZ)
    return samples


def run(conn_str, alt, out_path):
    if not is_safe_endpoint(conn_str):
        raise SystemExit("SITL only: use a tcp:/udp: connection string, never a serial device.")
    info = probe(conn_str)
    print("SITL:", info)
    cfg = {"movement_enabled": True, "mavlink_encoding_verified": True,  # in-memory, SITL only
           "mavlink": {"device": conn_str, "baud": 57600,
                       "target_system": info["sysid"], "target_component": info["compid"]}}
    link = MavlinkLink(cfg)
    ml = link.mavutil.mavlink
    report = {"sitl": info, "type_mask": TYPE_MASK_VEL_YAWRATE, "phases": [], "passed": False}
    try:
        for mid in (ml.MAVLINK_MSG_ID_ATTITUDE, ml.MAVLINK_MSG_ID_LOCAL_POSITION_NED,
                    ml.MAVLINK_MSG_ID_GLOBAL_POSITION_INT):
            link.request_message_interval(mid, 20)
        if not wait_for(lambda: link.telemetry().t_rx > 0, 15):
            raise SystemExit("no telemetry through MavlinkLink")

        # GUIDED, arm (retry until SITL EKF/GPS ready), take off
        def guided():
            link.conn.set_mode("GUIDED")
            return link.telemetry().mode == "GUIDED"
        if not wait_for(guided, 60, step=2):
            raise SystemExit("could not enter GUIDED")

        def armed():
            link.conn.arducopter_arm()
            return link.telemetry().armed
        if not wait_for(armed, 120, step=3):
            raise SystemExit("could not arm (prearm checks; wait for GPS/EKF in SITL)")
        link.conn.mav.command_long_send(link.sysid, link.compid, ml.MAV_CMD_NAV_TAKEOFF,
                                        0, 0, 0, 0, 0, 0, 0, alt)
        if not wait_for(lambda: (link.telemetry().rel_alt_m or 0.0) >= alt * 0.9, 60):
            raise SystemExit("takeoff did not reach altitude")
        time.sleep(3)

        for name, cmd, secs, expect in PHASES:
            samples = stream(link, cmd, secs)
            ok, meas, fails = evaluate(samples, expect)
            report["phases"].append({"name": name, "cmd": cmd, "ok": ok, "measured": meas, "fail": fails})
            print(f"{'PASS' if ok else 'FAIL'} {name:13s} {meas} {fails or ''}")

        # Command timeout: stream forward, then go silent, time how long until the copter stops.
        stream(link, (1.0, 0.0, 0.0, 0.0), 5.0)
        t_silent = time.monotonic()
        stopped = wait_for(lambda: math.hypot(link.telemetry().vn, link.telemetry().ve) < STOP_SPEED,
                           STOP_DEADLINE_S + 4, step=0.1)
        dt = round(time.monotonic() - t_silent, 2)
        ok = stopped and dt <= STOP_DEADLINE_S
        report["phases"].append({"name": "silence_stop", "ok": ok, "stop_s": dt,
                                 "fail": [] if ok else [f"stopped={stopped} after {dt}s"]})
        print(f"{'PASS' if ok else 'FAIL'} silence_stop  stopped after {dt}s (GUID_TIMEOUT={info.get('GUID_TIMEOUT')})")

        # Expired request must not be transmitted (copter stays stopped).
        old = time.monotonic() - 5.0
        for _ in range(20):
            link.send(MotionRequest(t_issue=old, expiry_s=0.5, vx=1.0))
            time.sleep(0.1)
        hs = math.hypot(link.telemetry().vn, link.telemetry().ve)
        ok = hs < STOP_SPEED
        report["phases"].append({"name": "expired_not_sent", "ok": ok, "hspeed": round(hs, 3),
                                 "fail": [] if ok else [f"moved {hs:.2f} m/s on expired requests"]})
        print(f"{'PASS' if ok else 'FAIL'} expired_not_sent hspeed {hs:.2f}")

        report["passed"] = all(p["ok"] for p in report["phases"])
    finally:
        link.conn.set_mode("LAND")
        time.sleep(1)
        link.close()
    if out_path:
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
    print("RESULT:", "PASS" if report["passed"] else "FAIL")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--connect", default="tcp:127.0.0.1:5760")
    ap.add_argument("--alt", type=float, default=10.0)
    ap.add_argument("--out", default="sitl_report.json")
    a = ap.parse_args(argv)
    rep = run(a.connect, a.alt, a.out)
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
