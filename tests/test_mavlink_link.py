"""The link to the Pixhawk, over a real connection to a stand-in that answers like ArduPilot (sim/fake_pixhawk.py)."""
import os
import socket
import time

import pytest
from pymavlink import mavutil

from app import mavlink_link
from app.config import load_config
from app.mavlink_link import TYPE_MASK_VEL_YAWRATE, MavlinkLink
from app.recorder import Recorder
from app.runtime import Runtime
from app.supervisor import Supervisor
from app.types import MotionRequest
from sim.fake_pixhawk import FakePixhawk

ml = mavutil.mavlink
CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
ALL_FLAGS = {"flight_reviewed": True, "movement_enabled": True, "mavlink_encoding_verified": True}


class Clock:
    def __init__(self): self.t = 100.0
    def __call__(self): return self.t


def wait(pred, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def connect(monkeypatch):
    monkeypatch.setattr(mavlink_link, "ASK_EVERY_S", 0.3)
    made = []

    def make(config="jetson-bench.yaml", clock=time.monotonic, over=None, pixhawk=True, **fake):
        port, fc = free_port(), None
        if pixhawk:
            fc = FakePixhawk(port, **fake)
            made.append(fc)
        device = "%s:127.0.0.1:%d" % ("tcp" if pixhawk else "udp", port)
        cfg = load_config(os.path.join(CONFIGS, config), {**(over or {}), "mavlink": {"device": device}})
        link = MavlinkLink(cfg, clock)
        made.append(link)
        return cfg, link, fc
    yield make
    for x in reversed(made):
        x.close()


def beat(armed=True, mode=4):
    return ml.MAVLink_heartbeat_message(ml.MAV_TYPE_QUADROTOR, ml.MAV_AUTOPILOT_ARDUPILOTMEGA,
                                        ml.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (128 if armed else 0), mode, 0, 3)


def battery(pct):
    return ml.MAVLink_sys_status_message(0, 0, 0, 0, 11800, -1, pct, 0, 0, 0, 0, 0, 0)


def altitude(m):
    return ml.MAVLink_global_position_int_message(0, 0, 0, 0, int(m * 1000), 0, 0, 0, 0)


def gps(fix):
    return ml.MAVLink_gps_raw_int_message(0, fix, 0, 0, 0, 0, 0, 0, 0, 12)


def test_the_app_asks_for_what_follow_needs(connect):
    cfg, link, fc = connect()
    check = lambda: Supervisor(cfg, Recorder(None), time.monotonic).flight_check(link.telemetry())
    assert wait(lambda: check() is None), check()
    t = link.telemetry()
    assert (t.rel_alt_m, t.battery_pct, t.nav_ok, t.mode, t.armed) == (8.0, 80.0, True, "GUIDED", True)
    assert fc.asked_by == (1, ml.MAV_COMP_ID_ONBOARD_COMPUTER)      # not as the ground station
    fc.rates.clear()                                                # the Pixhawk restarted and forgot
    assert wait(lambda: len(fc.rates) == 4)


def test_one_heartbeat_a_second_is_not_a_lost_link(connect):
    cfg, link, fc = connect()
    assert wait(lambda: len(fc.rates) == 4)
    ages, end = [], time.monotonic() + 2.5
    while time.monotonic() < end:
        ages.append(time.monotonic() - link.telemetry().t_rx)
        time.sleep(0.01)
    assert max(ages) < 0.6 * cfg["supervisor"]["telemetry_stale_s"]


def test_without_heartbeats_the_link_counts_as_lost(connect):
    clk = Clock()
    cfg, link, _ = connect(clock=clk, pixhawk=False)
    link._take(beat(), clk.t)
    for _ in range(40):                                             # the other data goes on
        clk.t += 0.1
        link._take(altitude(8), clk.t)
    assert clk.t - link.telemetry().t_rx > cfg["supervisor"]["telemetry_stale_s"]


def test_what_stopped_coming_or_is_not_measured_is_unknown(connect):
    clk = Clock()
    cfg, link, _ = connect(clock=clk, pixhawk=False)
    sup = Supervisor(cfg, Recorder(None), clk)
    check = lambda: sup.flight_check(link.telemetry())
    link._take(beat(), clk.t)
    assert check() == "altitude_unknown"
    link._take(altitude(8), clk.t)
    assert check() == "no_gps_fix"
    link._take(gps(3), clk.t)
    assert check() == "battery_unknown"
    link._take(battery(-1), clk.t)                                  # no power module set up
    assert check() == "battery_unknown"
    link._take(battery(80), clk.t)
    assert check() is None
    clk.t += 6
    link._take(beat(), clk.t)
    t = link.telemetry()
    assert (t.rel_alt_m, t.battery_pct, t.nav_ok) == (None, None, False)


def test_other_devices_do_not_change_mode_or_armed(connect):
    cfg, link, fc = connect(gimbal=True)
    assert wait(lambda: link.telemetry().mode == "GUIDED")
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        t = link.telemetry()
        assert t.armed and t.mode == "GUIDED"
        time.sleep(0.01)


def test_bench_never_moves_and_flight_does_with_every_flag_set(connect):
    def fly(config):
        cfg, link, fc = connect(config, over=ALL_FLAGS)
        assert wait(lambda: len(fc.rates) == 4)
        for _ in range(10):
            link.send(MotionRequest(time.monotonic(), 0.3, vx=0.5, yaw_rate=-0.2))
        wait(lambda: len(fc.velocity) == 10, 1.0)
        return fc.velocity
    assert fly("jetson-bench.yaml") == []
    sent = fly("jetson.yaml")
    assert len(sent) == 10
    assert (sent[0].type_mask, sent[0].coordinate_frame) == (TYPE_MASK_VEL_YAWRATE, ml.MAV_FRAME_BODY_OFFSET_NED)
    assert (sent[0].vx, sent[0].vy, sent[0].yaw_rate) == pytest.approx((0.5, 0.0, -0.2))


def test_the_page_shows_the_pixhawk_and_what_would_stop_follow(connect):
    cfg, link, fc = connect(over={"detector": {"enabled": False}}, armed=False)
    rt = Runtime(cfg, link, Recorder(None))
    assert wait(lambda: rt.status()["pixhawk"]["battery_pct"] == 80.0)
    p = rt.status()["pixhawk"]
    assert p["follow_in_flight"] == "refused: not_armed" and p["altitude_m"] == 8.0 and p["age_s"] < 1
    fc.armed = True
    assert wait(lambda: rt.status()["pixhawk"]["follow_in_flight"] == "allowed")
