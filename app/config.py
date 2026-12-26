"""Config loading with safe defaults. Movement is OFF unless explicitly enabled in a permitted mode."""
import copy
import os

import yaml

MODES = ("replay", "sim", "bench", "flight")

DEFAULTS = {
    "mode": "bench",              # replay | sim | bench | flight
    "movement_enabled": False,    # commands are computed and logged but never sent unless True
    "flight_reviewed": False,     # flight mode refuses to start unless a human set this True
    "mavlink_encoding_verified": False,  # set True only after SITL verification of the velocity command
    "camera": {"source": 0, "width": 640, "height": 480, "fps": 30,
               "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0,
               "track_width": 640,       # the lock works on a copy of this width (time per frame, and it is tuned for it); the
                                         # detector sees the full picture. fx, fy, cx, cy belong to width x height
               "calibrated": False},      # True once fx, fy, cx, cy come from tools/calibrate_camera.py: directions are wrong before
    "history_s": 2.0,
    "selection_max_age_s": 20.0,  # so long the operator may take to draw the box; the pictures since then are kept
    "control_hz": 20,
    "tracker": {"kind": "csrt", "min_box_px": 5, "min_box_short_px": 3,
                "context_min_px": 14, "refine_min_px": 8, "max_area_ratio": 2.0,
                "max_jump_frac": 1.5, "min_visible_frac": 0.6, "min_ncc": 0.35, "scale_refine": True,
                "invalid_frames_to_lose": 8,
                "min_likeness": 0.3, "max_speed": 1.2,          # between two looks of the detector; picture widths per s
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
    "detector": {"enabled": False, "weights": None, "imgsz": 640, "conf": 0.35, "device": None,
                 "sync": False,            # True = run inline (sim/tests). False = background worker thread
                 "zoom": 0.375, "zoom_sides": 3.0,           # look at this part around the target, enlarged (picture
                                                             # widths, target lengths; the larger counts). zoom 0: never
                 "min_iou": 0.3, "support_timeout_s": 0.6,   # a lock the detector does not confirm is not trusted
                 "blend": 0.3,                               # how far one look moves a lock that is right already
                 "doubt_growth": 1.0, "doubt_max": 1.4,      # a much larger box around the lock (a tree behind the drone?) lets it
                 "doubt_s": 2.0,                             # grow so fast (1/s) and so far, and confirms it for so long
                 "looks_to_move": 2,                         # looks in a row that must show it elsewhere to move a good lock
                 "company_s": 2.0,                           # after two drones in view, do not move a good lock
                 "reacquire_sides": 6.0, "reacquire_radius": 0.3,        # target lengths, picture widths: the larger counts
                 "reacquire_min_ncc": 0.5,
                 "give_up_s": 1.5,                           # a lock nobody confirmed for so long only follows the background
                 "refind_s": 5.0,                            # so long after the last sighting, two looks that agree are enough
                 "recover_s": 0.5, "recover_radius_frac": 2.0, "recover_radius_min_px": 30},
    "search": {},                 # finding drones without a drawn box: settings and their meaning in app/search.py
    "mavlink": {"device": "udp:127.0.0.1:14550", "baud": 57600,
                "target_system": 1, "target_component": 1,
                "connect": False},         # True: read the Pixhawk's data outside flight mode too (bench test)
    "web": {"host": "0.0.0.0", "port": 8000, "preview_fps": 10, "jpeg_quality": 70,
            "hud_fps": 15, "hud_width": 1280, "hud_viewers": 3},      # the HUD page: each viewer costs some computing time
    "log_dir": "recordings",
    "video": {"record": False, "jpeg_quality": 90, "min_free_gb": 2.0},     # raw pictures, next to the log of the run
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


def _read(path):
    with open(path, "r", encoding="utf-8") as f:
        own = yaml.safe_load(f) or {}
    base = own.pop("extends", None)        # another file next to this one, whose settings hold where this one has none
    return _merge(_read(os.path.join(os.path.dirname(path), base)), own) if base else own


def load_config(path=None, overrides=None):
    cfg = _merge(DEFAULTS, _read(path) if path else {})
    cfg = _merge(cfg, overrides or {})
    return validate(cfg)


def intrinsics(cfg):
    """Of the picture the lock works on: the camera's, scaled down to track_width."""
    from .types import Intrinsics
    c = cfg["camera"]
    s = min(1.0, c["track_width"] / c["width"])
    return Intrinsics(c["fx"] * s, c["fy"] * s, c["cx"] * s, c["cy"] * s, round(c["width"] * s), round(c["height"] * s))
