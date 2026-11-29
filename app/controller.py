"""Outer-loop follower: yaw alignment plus slow forward/back correction on apparent size.
No direct flight-controller side effects. Altitude is not commanded (vz = 0). The separation target
is APPROXIMATE (known-size range). A hard minimum stand-off prevents closing inside min_standoff_m."""
import math

from .types import MotionRequest


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


def _slew(prev, target, rate, dt):
    step = rate * dt
    return prev + _clip(target - prev, -step, step)


class ImageFollower:
    def __init__(self, cfg, intr, range_provider):
        self.c = cfg["controller"]
        self.expiry = cfg["supervisor"]["command_expiry_s"]
        self.intr, self.rp = intr, range_provider
        self.prev_vx, self.prev_yaw, self.prev_t = 0.0, 0.0, None
        self.last_reason = ""

    def reset(self):
        self.prev_vx, self.prev_yaw, self.prev_t = 0.0, 0.0, None

    def compute(self, est, t_now, session_id):
        c = self.c
        dt = 0.05 if self.prev_t is None else _clip(t_now - self.prev_t, 0.001, 0.2)
        self.prev_t = t_now
        ang = math.atan(est.x_n)  # bearing, + = target to the right
        yaw_t = 0.0 if abs(ang) < c["yaw_deadband_rad"] else _clip(c["yaw_kp"] * ang, -c["yaw_max"], c["yaw_max"])
        vx_t, reason = 0.0, "yaw_only"
        if c["allow_translation"]:
            z = est.range.z_m  # APPROXIMATE optical-axis depth from known leader width
            if z is None:
                reason = "no_range_scale"
            elif abs(ang) > c["align_gate_rad"]:
                reason = "not_aligned"
            else:
                e = z - c["desired_separation_m"]  # + => farther than desired => move forward
                if abs(e) > c["deadband_m"]:
                    vx_t = _clip(c["fwd_kp"] * e, -c["back_max"], c["fwd_max"])
                reason = "follow"
                # Braking envelope: never approach faster than we could stop before the stand-off floor.
                room = max(0.0, z - c["min_standoff_m"] - c["standoff_margin_m"])
                vx_t = min(vx_t, math.sqrt(2.0 * c["brake_decel"] * room))
                if z <= c["min_standoff_m"]:
                    vx_t = min(vx_t, 0.0)  # never close further inside the minimum stand-off
                    reason = "min_standoff"
        vx = _slew(self.prev_vx, vx_t, c["accel"], dt)
        yaw = _slew(self.prev_yaw, yaw_t, c["yaw_accel"], dt)
        self.prev_vx, self.prev_yaw = vx, yaw
        self.last_reason = reason
        return MotionRequest(t_now, self.expiry, vx=vx, yaw_rate=yaw, session_id=session_id, reason=reason)
