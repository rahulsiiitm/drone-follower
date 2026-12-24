"""Config loading with safe defaults. Movement is OFF unless explicitly enabled in a permitted mode."""
import copy

import yaml

MODES = ("replay", "sim", "bench", "flight")

DEFAULTS = {
    "mode": "bench",              # replay | sim | bench | flight
    "movement_enabled": False,    # commands are computed and logged but never sent unless True
    "flight_reviewed": False,     # flight mode refuses to start unless a human set this True
    "mavlink_encoding_verified": False,  # set True only after SITL verification of the velocity command
    "camera": {"source": 0, "width": 640, "height": 480, "fps": 30,
               "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0},
    "history_s": 2.0,
    "selection_max_age_s": 1.5,
    "control_hz": 20,
    "tracker": {"kind": "csrt", "min_box_px": 5, "min_box_short_px": 3,
                "context_min_px": 14, "refine_min_px": 8, "max_area_ratio": 2.0,
                "max_jump_frac": 1.5, "min_visible_frac": 0.6, "min_ncc": 0.35, "scale_refine": True,
                "invalid_frames_to_lose": 8,
                # lighter than OpenCV's defaults: about a third faster, same tracking on the air-to-air clips
                "csrt": {"number_of_scales": 5, "template_size": 100, "use_segmentation": False}},
    "range": {"known_leader_width_m": None, "sigma_frac": 0.3},
    "estimator": {"q_x": 1.0, "q_logw": 0.5, "r_x": 1e-4, "r_logw": 2.5e-3,
                  "gate_sigma": 6.0, "max_rejects": 4},
    "controller": {"allow_translation": False,
                   "yaw_kp": 1.5, "yaw_max": 0.6, "yaw_deadband_rad": 0.02,
                   "yaw_accel": 2.0,
                   "desired_separation_m": 3.0, "min_standoff_m": 2.0,
                   "fwd_kp": 1.5, "fwd_max": 1.0, "back_max": 0.5,
                   "deadband_m": 0.15, "brake_decel": 0.8, "standoff_margin_m": 0.3, "align_gate_rad": 0.25, "accel": 1.0},
    "supervisor": {"ready_frames": 10, "stale_s": 0.4, "command_expiry_s": 0.3,
                   "client_loss_policy": "hold",   # hold | continue
                   "client_timeout_s": 2.0, "min_battery_pct": 25.0, "engage_min_alt_m": 3.0,
                   "telemetry_stale_s": 1.0, "request_cache": 64},
    "detector": {"enabled": False, "weights": None, "imgsz": 640, "conf": 0.25, "device": None,
                 "sync": False,            # True = run inline (sim/tests). False = background worker thread
                 "min_iou": 0.3, "support_timeout_s": 2.0, "reacquire_radius_frac": 1.5,
                 "reacquire_min_ncc": 0.5,
                 "recover_s": 0.5, "recover_radius_frac": 2.0, "recover_radius_min_px": 30,
                 "recover_min_ncc": 0.15},
    "mavlink": {"device": "udp:127.0.0.1:14550", "baud": 57600,
                "target_system": 1, "target_component": 1},
    "web": {"host": "0.0.0.0", "port": 8000, "preview_fps": 10, "jpeg_quality": 70},
    "log_dir": "recordings",
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def validate(cfg):
    if cfg["mode"] not in MODES:
        raise ValueError("mode must be one of %s" % (MODES,))
    c = cfg["controller"]
    if c["desired_separation_m"] < c["min_standoff_m"]:
        raise ValueError("desired_separation_m must be >= min_standoff_m")
    if cfg["mode"] == "flight":
        if not cfg["flight_reviewed"]:
            raise ValueError("flight mode requires flight_reviewed: true (human review gate)")
        if cfg["movement_enabled"] and not cfg["mavlink_encoding_verified"]:
            raise ValueError("movement in flight requires mavlink_encoding_verified: true (verify in SITL first)")
    # Movement can never be enabled in replay/bench regardless of the flag.
    if cfg["mode"] in ("replay", "bench"):
        cfg["movement_enabled"] = False
    return cfg


def load_config(path=None, overrides=None):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "r", encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    cfg = _merge(cfg, overrides or {})
    return validate(cfg)


def intrinsics(cfg):
    from .types import Intrinsics
    c = cfg["camera"]
    return Intrinsics(c["fx"], c["fy"], c["cx"], c["cy"], c["width"], c["height"])
