import math
import os

import pytest

from app.config import intrinsics, load_config
from app.controller import ImageFollower
from app.estimation import ImageStateFilter
from app.ranging import KnownSizeRange
from app.recorder import Recorder
from app.supervisor import State, Supervisor
from app.types import Observation, RangeResult, StateEstimate, Telemetry


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def mk_cfg(**over):
    base = {"mode": "sim", "range": {"known_leader_width_m": 0.6}, "controller": {"allow_translation": True}}
    base.update(over)
    return load_config(None, base)


def est(x_n=0.0, log_w=None, z=None, t_last=0.0, valid=True, cfg=None):
    cfg = cfg or mk_cfg()
    rp = KnownSizeRange(500.0, 0.6)
    lw = log_w if log_w is not None else math.log(100.0)
    return StateEstimate(0.0, t_last, x_n, 0.0, 0.0, 0.0, lw, 0.0, valid, 0, rp.from_width(math.exp(lw)))


# ---------- ranging ----------
def test_known_size_range_and_unavailable():
    assert KnownSizeRange(500, 0.6).from_width(100).z_m == pytest.approx(3.0)
    assert KnownSizeRange(500, 0.6).from_width(100).kind == "approximate"
    assert KnownSizeRange(500, None).from_width(100).kind == "unavailable"


# ---------- config gates ----------
def test_flight_requires_review_and_verified_encoding():
    with pytest.raises(ValueError):
        load_config(None, {"mode": "flight"})
    with pytest.raises(ValueError):
        load_config(None, {"mode": "flight", "flight_reviewed": True, "movement_enabled": True})
    assert load_config(None, {"mode": "flight", "flight_reviewed": True})["movement_enabled"] is False


def test_bench_forces_movement_off():
    assert load_config(None, {"mode": "bench", "movement_enabled": True})["movement_enabled"] is False


def test_bench_config_is_the_flight_config_without_movement():
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
    with pytest.raises(ValueError):                                # the flight config still needs the review
        load_config(os.path.join(folder, "jetson.yaml"))
    flight = load_config(os.path.join(folder, "jetson.yaml"), {"flight_reviewed": True})
    assert not (flight["movement_enabled"] or flight["mavlink_encoding_verified"] or flight["controller"]["allow_translation"])
    bench = load_config(os.path.join(folder, "jetson-bench.yaml"), {"movement_enabled": True, "mavlink_encoding_verified": True})
    assert bench["mode"] == "bench" and bench["mavlink"]["connect"] and bench["movement_enabled"] is False
    for part in ("camera", "range", "controller", "detector", "video"):
        assert bench[part] == flight[part]


def test_separation_below_min_standoff_rejected():
    with pytest.raises(ValueError):
        load_config(None, {"controller": {"desired_separation_m": 1.0, "min_standoff_m": 2.0}})


# ---------- controller ----------
def ctrl(**c):
    cfg = mk_cfg(controller={"allow_translation": True, **c})
    return ImageFollower(cfg, intrinsics(cfg), KnownSizeRange(500.0, 0.6)), cfg


def run_ctrl(c, e, n=40, dt=0.05):
    t, r = 0.0, None
    for _ in range(n):
        t += dt
        r = c.compute(e, t, "s")
    return r


def test_yaw_sign_target_right_is_clockwise():
    c, _ = ctrl()
    assert run_ctrl(c, est(x_n=0.2)).yaw_rate > 0
    c, _ = ctrl()
    assert run_ctrl(c, est(x_n=-0.2)).yaw_rate < 0


def test_forward_when_target_smaller_than_desired_and_back_when_larger():
    c, _ = ctrl()
    assert run_ctrl(c, est(log_w=math.log(50.0))).vx > 0      # far -> forward
    c, _ = ctrl()
    assert run_ctrl(c, est(log_w=math.log(200.0))).vx < 0     # near -> back off


def test_no_forward_when_misaligned():
    c, _ = ctrl()
    assert run_ctrl(c, est(x_n=0.6, log_w=math.log(50.0))).vx == 0.0


def test_never_closes_inside_min_standoff():
    c, _ = ctrl(desired_separation_m=3.0, min_standoff_m=2.0)
    e = est(log_w=math.log(500 * 0.6 / 1.5))   # target at ~1.5 m
    assert run_ctrl(c, e).vx <= 0.0


def test_no_translation_without_scale():
    cfg = mk_cfg(range={"known_leader_width_m": None})
    c = ImageFollower(cfg, intrinsics(cfg), KnownSizeRange(500.0, None))
    e = est(log_w=math.log(50.0))
    e.range = RangeResult("unavailable")      # estimator without a known leader width yields no range
    r = run_ctrl(c, e)
    assert r.vx == 0.0 and r.reason == "no_range_scale"


def test_translation_disabled_means_yaw_only():
    cfg = mk_cfg(controller={"allow_translation": False})
    c = ImageFollower(cfg, intrinsics(cfg), KnownSizeRange(500.0, 0.6))
    assert run_ctrl(c, est(x_n=0.2, log_w=math.log(50.0))).vx == 0.0


def test_slew_limit():
    c, cfg = ctrl(accel=1.0)
    r = c.compute(est(log_w=math.log(30.0)), 0.05, "s")
    assert abs(r.vx) <= 1.0 * 0.05 + 1e-9


def test_speed_cap():
    c, _ = ctrl(fwd_max=0.5)
    assert run_ctrl(c, est(log_w=math.log(10.0)), n=200).vx <= 0.5 + 1e-9


# ---------- estimator ----------
def test_estimator_stale_does_not_refresh_and_out_of_order_rejected():
    cfg = mk_cfg()
    f = ImageStateFilter(cfg, intrinsics(cfg), KnownSizeRange(500.0, 0.6))
    o = lambda t, x: Observation(1, t, "T", (x, 200.0, 100.0, 40.0), True)
    assert f.update(o(0.0, 270.0)) and f.update(o(0.1, 272.0))
    assert not f.update(o(0.05, 272.0))
    assert f.out_of_order == 1
    e1 = f.estimate(0.5)
    e2 = f.estimate(2.0)
    assert e1.t_last_obs == 0.1 and e2.t_last_obs == 0.1   # predictions never refresh last real observation


def test_estimator_rejects_implausible_jump_then_invalid():
    cfg = mk_cfg()
    f = ImageStateFilter(cfg, intrinsics(cfg), KnownSizeRange(500.0, 0.6))
    f.update(Observation(1, 0.0, "T", (270.0, 200.0, 100.0, 40.0), True))
    t, rejected = 0.05, 0
    for _ in range(6):
        if not f.update(Observation(1, t, "T", (20.0, 200.0, 100.0, 40.0), True)):
            rejected += 1
        t += 0.05
    assert rejected >= 4 and not f.estimate(t).valid


# ---------- supervisor ----------
def mk_sup(**sup):
    cfg = mk_cfg(supervisor=sup)
    clk = Clock()
    return Supervisor(cfg, Recorder(None, clk), clk), clk


def go_ready(s, clk):
    s.on_target_selected("S", "T")
    for _ in range(s.s["ready_frames"] + 1):
        clk.t += 0.05
        s.update(est(t_last=clk.t), False, None)
    assert s.state == State.READY


def test_follow_requires_ready_and_matching_session():
    s, clk = mk_sup()
    assert not s.request_follow("r1", "S", "T")["ok"]            # preview: rejected
    s.on_target_selected("S", "T")
    assert not s.request_follow("r2", "S", "T")["ok"]            # tracking, not ready: rejected
    go_ready(s, clk)
    assert not s.request_follow("r3", "OLD", "T")["ok"]          # stale session
    assert s.request_follow("r4", "S", "T")["ok"] and s.state == State.FOLLOWING


def test_follow_is_idempotent_by_request_id():
    s, clk = mk_sup()
    go_ready(s, clk)
    a = s.request_follow("r1", "S", "T"); b = s.request_follow("r1", "S", "T")
    assert a == b


def test_stale_observation_goes_to_hold_and_needs_new_follow():
    s, clk = mk_sup()
    go_ready(s, clk)
    s.request_follow("r1", "S", "T")
    clk.t += 1.0                                                  # observation now stale
    st, action = s.update(est(t_last=clk.t - 1.0), False, None)
    assert st == State.HOLD and action == "hold"
    for _ in range(s.s["ready_frames"] + 1):                      # reacquired
        clk.t += 0.05
        st, action = s.update(est(t_last=clk.t), False, None)
    assert st in (State.TRACKING, State.READY) and action != "follow"   # never resumes by itself


def test_stop_always_accepted_even_with_no_session():
    s, clk = mk_sup()
    go_ready(s, clk); s.request_follow("r1", "S", "T")
    assert s.request_stop("x1")["ok"] and s.state == State.HOLD
    s2, _ = mk_sup()
    assert s2.request_stop("x2")["ok"]


def test_client_loss_policy_hold_vs_continue():
    s, clk = mk_sup(client_loss_policy="hold", client_timeout_s=2.0)
    go_ready(s, clk); s.request_follow("r1", "S", "T")
    clk.t += 3.0
    st, _ = s.update(est(t_last=clk.t), False, None)
    assert st == State.HOLD and s.reason == "client_lost"
    s, clk = mk_sup(client_loss_policy="continue", client_timeout_s=2.0)
    go_ready(s, clk); s.request_follow("r1", "S", "T")
    clk.t += 3.0
    st, action = s.update(est(t_last=clk.t), False, None)
    assert st == State.FOLLOWING and action == "follow"


def flight_sup():
    cfg = load_config(None, {"mode": "flight", "flight_reviewed": True, "range": {"known_leader_width_m": 0.6}})
    clk = Clock(); s = Supervisor(cfg, Recorder(None, clk), clk)
    go_ready(s, clk)
    return s, clk


def tel(clk, **kw):
    base = dict(t_rx=clk.t, armed=True, mode="GUIDED", nav_ok=True, rel_alt_m=8.0, battery_pct=80.0)
    base.update(kw)
    return Telemetry(**base)


def test_flight_preflight_gates_follow():
    s, clk = flight_sup()
    r = lambda i, t: s.request_follow(i, "S", "T", t)
    assert r("a1", None)["error"] == "preflight:no_telemetry"
    assert r("a2", tel(clk, armed=False))["error"] == "preflight:not_armed"
    assert r("a3", tel(clk, mode="LOITER"))["error"] == "preflight:switch_to_GUIDED_after_takeoff"
    assert r("a4", tel(clk, rel_alt_m=1.0))["error"] == "preflight:below_min_altitude"
    assert r("a5", tel(clk, nav_ok=False))["error"] == "preflight:no_gps_fix"
    assert r("a6", tel(clk, battery_pct=10.0))["error"] == "preflight:battery_low"
    assert r("a8", tel(clk, battery_pct=None))["error"] == "preflight:battery_unknown"
    assert r("a9", tel(clk, rel_alt_m=None))["error"] == "preflight:altitude_unknown"
    assert r("a7", tel(clk))["ok"] and s.state == State.FOLLOWING


def test_pilot_takeover_and_stale_telemetry_while_following():
    s, clk = flight_sup()
    assert s.request_follow("a7", "S", "T", tel(clk))["ok"]
    st, action = s.update(est(t_last=clk.t), False, tel(clk, mode="LOITER"))
    assert st == State.MANUAL and action == "none"                # never fights the pilot
    s, clk = flight_sup()
    s.request_follow("a8", "S", "T", tel(clk))
    clk.t += 5.0
    st, action = s.update(est(t_last=clk.t), False, tel(clk, t_rx=clk.t - 5.0))
    assert st == State.FAULT and action == "hold"


def test_unknown_battery_while_following_holds():
    s, clk = flight_sup()
    assert s.request_follow("a7", "S", "T", tel(clk))["ok"]
    st, action = s.update(est(t_last=clk.t), False, tel(clk, battery_pct=None))
    assert st == State.HOLD and action == "hold"


@pytest.mark.parametrize("change", ["stop", "clear", "select"])
def test_leaving_follow_tells_the_drone_to_stop(change):
    """Also while the target is still in view: then Hold is over at once, and that must not swallow the stop command."""
    s, clk = flight_sup()
    assert s.request_follow("a7", "S", "T", tel(clk))["ok"]
    assert s.update(est(t_last=clk.t), False, tel(clk))[1] == "follow"
    {"stop": lambda: s.request_stop("x9"), "clear": s.on_target_cleared,
     "select": lambda: s.on_target_selected("S2", "T2")}[change]()
    told = []
    for _ in range(40):
        clk.t += 0.05
        told.append(s.update(est(t_last=clk.t) if change == "stop" else None, False, tel(clk))[1])
    assert told[:19] == ["hold"] * 19 and told[-15:] == ["none"] * 15       # a second of "stop", then idle again
    assert s.state == {"stop": State.READY, "clear": State.PREVIEW, "select": State.TRACKING}[change]


def test_the_pilot_taking_over_gets_no_stop_command():
    s, clk = flight_sup()
    assert s.request_follow("a7", "S", "T", tel(clk))["ok"]
    s.update(est(t_last=clk.t), False, tel(clk))
    assert s.update(est(t_last=clk.t), False, tel(clk, mode="LOITER")) == (State.MANUAL, "none")
    s.return_to_interface()
    clk.t += 0.05
    assert s.update(None, False, tel(clk, mode="LOITER")) == (State.PREVIEW, "none")


def test_manual_flying_before_follow_is_not_disturbed():
    s, clk = flight_sup()
    st, action = s.update(est(t_last=clk.t), False, tel(clk, mode="LOITER"))
    assert st == State.READY and action == "none"                 # pilot flying in LOITER: software idle
