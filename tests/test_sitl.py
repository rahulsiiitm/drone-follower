"""Pure-helper tests for tools.sitl_velocity_check, plus the real SITL run (skipped unless SITL_CONNECT is set)."""
import math
import os

import pytest

from app.mavlink_link import TYPE_MASK_VEL_YAWRATE
from app.types import Telemetry
from tools import sitl_velocity_check as s


def test_type_mask_bits():
    assert TYPE_MASK_VEL_YAWRATE == 1479
    ignored = {b for b in range(12) if TYPE_MASK_VEL_YAWRATE >> b & 1}
    assert ignored == {0, 1, 2, 6, 7, 8, 10}  # pos, accel, yaw ignored; vel + yaw_rate used


def test_body_vel_rotates_with_heading():
    f, r = s.body_vel(0.0, 1.0, math.pi / 2)  # heading east, moving east
    assert f == pytest.approx(1.0) and r == pytest.approx(0.0, abs=1e-9)
    f, r = s.body_vel(-1.0, 0.0, math.pi / 2)  # heading east, moving south = right
    assert f == pytest.approx(0.0, abs=1e-9) and r == pytest.approx(1.0)


def test_yaw_rate_unwraps():
    samples = [(i * 0.1, ((3.0 + 0.03 * i) + math.pi) % (2 * math.pi) - math.pi) for i in range(40)]
    assert s.mean_yaw_rate(samples) == pytest.approx(0.3, rel=1e-6)


def test_evaluate_pass_and_fail():
    tel = [(i * 0.1, Telemetry(yaw=math.pi / 2, vn=0.0, ve=1.0)) for i in range(20)]
    ok, meas, _ = s.evaluate(tel, {"fwd": (1.0, 0.25), "right": (0.0, 0.25)})
    assert ok and meas["fwd"] == pytest.approx(1.0)
    ok, _, fails = s.evaluate(tel, {"right": (1.0, 0.25)})
    assert not ok and fails


def test_refuses_serial():
    assert not s.is_safe_endpoint("/dev/ttyTHS1")
    assert not s.is_safe_endpoint("COM5")
    assert s.is_safe_endpoint("tcp:127.0.0.1:5760")


@pytest.mark.sitl
@pytest.mark.skipif(not os.environ.get("SITL_CONNECT"), reason="set SITL_CONNECT=tcp:<host>:5760")
def test_sitl_velocity_yawrate(tmp_path):
    rep = s.run(os.environ["SITL_CONNECT"], 10.0, str(tmp_path / "sitl_report.json"))
    assert rep["passed"], rep["phases"]
