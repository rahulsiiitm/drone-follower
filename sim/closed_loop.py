"""Closed-loop synthetic simulation. Runs the REAL runtime (tracker, estimator, supervisor, controller)
on rendered camera frames with image latency, command latency, and first-order follower dynamics.
Ground truth is used ONLY for scoring, for placing the initial selection box (as a human would) and, with
--detector, for the simulated detector.

Run:  python -m sim.closed_loop --scenario straight --detector
"""
import argparse
import collections
import json
import math
import sys

import cv2
import numpy as np

from app.config import load_config
from app.mavlink_link import LinkBase
from app.recorder import Recorder
from app.runtime import Runtime
from app.supervisor import State

W, H = 640, 480
FX = FY = 500.0
CX, CY = 320.0, 240.0
LEADER_W = 0.6   # true leader span in metres (rotor tip to rotor tip)
DT = 0.01


class SimClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class SimLink(LinkBase):
    """Records sent requests; the simulated vehicle reads them with latency and honours expiry."""

    def __init__(self, clock):
        self.clock, self.log = clock, collections.deque(maxlen=400)

    def send(self, req):
        self.log.append((self.clock(), req))

    def command_at(self, t):
        for ts, req in reversed(self.log):
            if ts <= t:
                if t - ts > req.expiry_s:
                    return 0.0, 0.0   # expired request: vehicle holds
                return req.vx, req.yaw_rate
        return 0.0, 0.0


# ---------------- leader motion ----------------
def leader_pos(name, t):
    if name in ("straight", "camera_dropout", "vanish", "scale_error"):
        x, y = 5.5 + 0.8 * t, 0.0
    elif name == "circle":
        a = -math.pi / 2 + (0.8 / 6.0) * t
        x, y = 5.5 + 6.0 * math.cos(a), 6.0 + 6.0 * math.sin(a)
    elif name == "stop_go":
        def dist(tt):
            return 1.0 * min(tt, 10) + 1.0 * max(0.0, min(tt, 26) - 16)
        x, y = 5.5 + dist(t), 0.0
    else:  # no_select
        x, y = 5.5, 0.0
    return np.array([x, y]), 0.3 * math.sin(0.3 * t)  # (xy, altitude offset, + = below follower)


# ---------------- camera ----------------
class Renderer:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        P = 3 * W
        base = np.tile(np.linspace(185, 140, H)[:, None], (1, P)).astype(np.float32)
        for _ in range(400):
            x, y = rng.integers(0, P), rng.integers(0, H)
            r = int(rng.integers(5, 40))
            cv2.circle(base, (int(x), int(y)), r, float(rng.integers(110, 215)), -1)
        base = cv2.GaussianBlur(base, (0, 0), 3)
        self.pano = cv2.cvtColor(base.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        self.rng = rng

    def render(self, psi, uvw, draw_leader=True):
        shift = int(FX * psi) % self.pano.shape[1]
        img = np.roll(self.pano, -shift, axis=1)[:, :W].copy()
        if draw_leader and uvw is not None:
            u, v, w = uvw
            body, rot = (25, 25, 25), (55, 55, 55)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    p = (int(u + sx * 0.40 * w), int(v + sy * 0.09 * w))
                    cv2.line(img, (int(u), int(v)), p, body, max(1, int(0.03 * w)))
                    cv2.circle(img, p, max(2, int(0.10 * w)), rot, -1)
            cv2.ellipse(img, (int(u), int(v)), (max(2, int(0.14 * w)), max(2, int(0.07 * w))), 0, 0, 360, body, -1)
        noise = self.rng.normal(0, 3, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def project(pf, psi, pl, alt):
    r = pl - pf
    fwd = np.array([math.cos(psi), math.sin(psi)])
    right = np.array([-math.sin(psi), math.cos(psi)])
    Z, X, Y = float(r @ fwd), float(r @ right), alt
    if Z < 0.4:
        return None
    return CX + FX * X / Z, CY + FY * Y / Z, FX * LEADER_W / Z


class SimDetector:
    """Stands in for the trained model and its thread: one look at a time, the answer comes `late` seconds after the
    picture, a share `miss` of the looks does not show the leader, and the boxes jitter by the fraction `jitter`.
    It takes the true box, so it tests the lock and the control, not the model."""

    def __init__(self, truth, clock, late=0.1, miss=0.2, jitter=0.05, seed=0):
        self.truth, self.clock, self.late, self.miss, self.jitter = truth, clock, late, miss, jitter
        self.rng, self.job, self.ready, self.error = np.random.default_rng(seed), None, True, None

    def submit(self, frame, window=None, search=False):
        if self.job is None:
            self.job = self.clock() + self.late, frame.frame_id, self._look(frame.frame_id, window), window, search

    def _look(self, frame_id, window):
        box = self.truth.get(frame_id)
        if box is None or self.rng.random() < self.miss:
            return []
        x, y, w, h = box
        cx, cy = x + w / 2 + self.rng.normal(0, self.jitter * w / 2), y + h / 2 + self.rng.normal(0, self.jitter * h / 2)
        if window is not None and not (0 <= cx - window[0] <= window[2] and 0 <= cy - window[1] <= window[2]):
            return []
        w, h = w * math.exp(self.rng.normal(0, self.jitter)), h * math.exp(self.rng.normal(0, self.jitter))
        return [(cx - w / 2, cy - h / 2, w, h, 0.9)]

    def poll(self):
        if self.job is None or self.clock() < self.job[0] - 1e-9:
            return None
        (_, *result), self.job = self.job, None
        return result

    def close(self):
        pass


# ---------------- run ----------------
def run(scenario="straight", duration=40.0, seed=0, width_err=0.0, select_at=1.0, follow_delay=0.5,
        config_path=None, quiet=True, trace=None, detector=None):
    """detector: settings of the SimDetector, or None to fly with the tracker alone."""
    over = {"range": {"known_leader_width_m": LEADER_W * (1.0 + width_err)}}
    cfg = load_config(config_path, {"mode": "sim", "movement_enabled": True,
                                    "controller": {"allow_translation": True, "fwd_max": 1.5},
                                    "detector": {"enabled": detector is not None}, **over})
    clock, rec, link = SimClock(), Recorder(None, SimClock()), None
    rec.clock = clock
    link = SimLink(clock)
    rt = Runtime(cfg, link, rec, clock)
    rend = Renderer(seed)
    rng = np.random.default_rng(seed + 1)

    pf, psi, vx, yr = np.array([0.0, 0.0]), 0.0, 0.0, 0.0
    pending, poses, truth = collections.deque(), {}, {}
    if detector is not None:
        rt.det_worker = SimDetector(truth, clock, seed=seed + 2, **detector)
        rt.set_detector(rt.det_worker)
    next_frame, fid = 0.0, 0
    selected = followed = False
    sess = tgt = None
    t_follow = None
    dist_log = []
    max_speed = 0.0
    hold_start_pos = None
    t = 0.0
    while t < duration:
        pl, alt = leader_pos(scenario, t)
        if t >= next_frame - 1e-9:
            uvw = project(pf, psi, pl, alt)
            draw = not (scenario == "vanish" and t >= 20.0)
            img = rend.render(psi, uvw, draw)
            from app.types import Frame
            poses[fid] = (pf.copy(), psi, pl.copy(), alt)
            if uvw is not None and draw:
                truth[fid] = (uvw[0] - uvw[2] / 2, uvw[1] - 0.2 * uvw[2], uvw[2], 0.4 * uvw[2])
            dropout = scenario == "camera_dropout" and 20.0 <= t < 23.0
            if not dropout:
                pending.append((t + 0.05, Frame(fid, t, img)))
            fid += 1
            next_frame += 1.0 / 30.0
        while pending and pending[0][0] <= t:
            rt.on_frame(pending.popleft()[1])
        if scenario != "no_select" and not selected and t >= select_at and rt.history.latest() is not None:
            f = rt.history.latest()
            pf0, psi0, pl0, alt0 = poses[f.frame_id]
            uvw = project(pf0, psi0, pl0, alt0)
            u, v, w = uvw
            bw, bh = w, 0.4 * w
            jit = rng.normal(0, 2.0, 4)
            box = (u - bw / 2 + jit[0], v - bh / 2 + jit[1], bw + jit[2], bh + jit[3])
            ack = rt.select_target(f.frame_id, (box[0] / W, box[1] / H, box[2] / W, box[3] / H), "sel-1")
            if ack["ok"]:
                selected, sess, tgt = True, ack["session_id"], ack["target_id"]
            else:
                select_at = t + 0.2
        if selected and not followed and rt.sup.state == State.READY and t >= select_at + follow_delay:
            ack = rt.follow("fol-1", sess, tgt)
            followed, t_follow = bool(ack["ok"]), t
        if t >= getattr(run, "_next_ctrl", 0.0) - 1e-9 or t == 0.0:
            run._next_ctrl = t + 1.0 / cfg["control_hz"]
            rt.sup.client_heartbeat()
            rt.tick()
        # vehicle dynamics (command latency 0.10 s, first-order velocity, accel limit)
        cvx, cyr = link.command_at(t - 0.10)
        dv = np.clip((cvx - vx) / 0.4, -3.0, 3.0)
        vx += dv * DT
        yr += (cyr - yr) / 0.25 * DT
        psi += yr * DT
        pf = pf + vx * np.array([math.cos(psi), math.sin(psi)]) * DT
        max_speed = max(max_speed, abs(vx))
        if trace is not None and int(round(t / DT)) % 25 == 0:
            e_ = rt.est.estimate(t) if rt.tracker.active else None
            zt = float(np.dot(pl - pf, [math.cos(psi), math.sin(psi)]))
            trace.append((round(t, 2), round(zt, 2), round(e_.range.z_m, 2) if e_ and e_.range.z_m else None,
                          round(vx, 2), rt.sup.state.value))
        rel = pl - pf
        dist_log.append((t, float(math.sqrt(rel @ rel + alt ** 2))))
        if rt.sup.state == State.HOLD and hold_start_pos is None:
            hold_start_pos = (t, pf.copy())
        t += DT
        clock.t = t
    run._next_ctrl = 0.0

    d = np.array(dist_log)
    out = {"scenario": scenario, "duration_s": duration, "final_state": rt.sup.state.value,
           "final_reason": rt.sup.reason, "selected": selected, "followed": followed,
           "min_dist_m": float(d[:, 1].min()), "frames_processed": rt.frames_processed,
           "max_follower_speed_mps": float(max_speed),
           "transitions": [(round(e["t"], 2), e["to"], e["reason"]) for e in rec.events if e["kind"] == "transition"],
           "range_note": "scale from known leader width x%.2f; separation is approximate" % (1.0 + width_err)}
    if t_follow is not None:
        after = d[d[:, 0] >= t_follow]
        inband = (after[:, 1] >= 2.0) & (after[:, 1] <= 4.0)
        first = np.argmax(inband) if inband.any() else None
        out["t_follow_s"] = round(t_follow, 2)
        if first is not None:
            settled = after[first:]
            ib = (settled[:, 1] >= 2.0) & (settled[:, 1] <= 4.0)
            out["settle_s"] = round(float(settled[0, 0] - t_follow), 2)
            out["band_fraction_after_settle"] = round(float(ib.mean()), 3)
            out["dist_min_after_settle_m"] = round(float(settled[:, 1].min()), 2)
            out["dist_max_after_settle_m"] = round(float(settled[:, 1].max()), 2)
        else:
            out["band_fraction_after_settle"] = 0.0
    if hold_start_pos is not None:
        out["hold_entered_s"] = round(hold_start_pos[0], 2)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="straight",
                    choices=["straight", "circle", "stop_go", "camera_dropout", "vanish", "scale_error", "no_select"])
    ap.add_argument("--duration", type=float, default=40.0)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--detector", action="store_true", help="with a simulated detector that is late and misses looks")
    a = ap.parse_args()
    names = ["straight", "circle", "stop_go", "camera_dropout", "vanish", "scale_error", "no_select"] if a.all else [a.scenario]
    res = []
    for n in names:
        r = run(n, a.duration, width_err=0.25 if n == "scale_error" else 0.0, detector={} if a.detector else None)
        res.append(r)
        print(json.dumps(r))
    sys.exit(0)
