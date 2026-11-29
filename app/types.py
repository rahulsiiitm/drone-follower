"""Data contracts. Units and frames are stated per field."""
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass
class Frame:
    frame_id: int
    t_capture: float  # monotonic seconds, capture time (not receipt time)
    img: np.ndarray  # BGR, native capture resolution


@dataclass
class RangeResult:
    """kind: unavailable | approximate | metric. Never treat 'approximate' as metric."""
    kind: str = "unavailable"
    z_m: Optional[float] = None  # optical-axis depth, metres
    sigma_m: Optional[float] = None
    source: str = ""


@dataclass
class Observation:
    frame_id: int
    t_capture: float
    target_id: str
    box: Optional[Tuple[float, float, float, float]]  # x, y, w, h in native pixels
    valid: bool
    reason: str = ""
    range: RangeResult = field(default_factory=RangeResult)


@dataclass
class StateEstimate:
    """Image-space state. x_n,y_n are normalized coords (u-cx)/fx, (v-cy)/fy (tan of bearing)."""
    t_ref: float
    t_last_obs: float  # time of last REAL observation; predictions never refresh it
    x_n: float
    y_n: float
    x_n_dot: float
    y_n_dot: float
    log_w: float  # ln(box width in px)
    log_w_dot: float
    valid: bool
    rejects: int = 0  # consecutive rejected measurements
    range: RangeResult = field(default_factory=RangeResult)


@dataclass
class Telemetry:
    t_rx: float = 0.0  # monotonic receipt time on the companion computer
    armed: bool = False
    mode: str = ""
    nav_ok: bool = False
    battery_pct: float = 100.0
    rel_alt_m: float = 0.0  # altitude above home/takeoff point
    rc_override: bool = False  # pilot has taken over (mode left GUIDED or sticks active)
    yaw: float = 0.0
    vn: float = 0.0
    ve: float = 0.0
    vd: float = 0.0


@dataclass
class MotionRequest:
    """Body-frame request. x forward, y right, z down (m/s); yaw_rate rad/s, + = clockwise."""
    t_issue: float
    expiry_s: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw_rate: float = 0.0
    session_id: str = ""
    reason: str = ""
