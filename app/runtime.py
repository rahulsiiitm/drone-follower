"""Wires capture -> tracker -> estimator -> supervisor -> controller -> link.
step methods (on_frame / tick) are deterministic and clock-injected, so live threads, replay and the
simulator all drive the exact same code."""
import threading
import time
import uuid

from .capture import FrameHistory
from .config import intrinsics
from .controller import ImageFollower
from .estimation import ImageStateFilter
from .ranging import KnownSizeRange
from .supervisor import State, Supervisor
from .tracking import TargetTracker
from .types import MotionRequest


class Runtime:
    def __init__(self, cfg, link, recorder, clock=time.monotonic):
        self.cfg, self.link, self.rec, self.clock = cfg, link, recorder, clock
        self.intr = intrinsics(cfg)
        r = cfg["range"]
        self.rp = KnownSizeRange(self.intr.fx, r["known_leader_width_m"], r["sigma_frac"])
        self.history = FrameHistory(cfg["history_s"])
        self.tracker = TargetTracker(cfg)
        self.est = ImageStateFilter(cfg, self.intr, self.rp)
        self.ctrl = ImageFollower(cfg, self.intr, self.rp)
        self.sup = Supervisor(cfg, recorder, clock)
        self.lock = threading.RLock()
        self.last_obs = None
        self.last_cmd = None
        self.frames_processed = 0
        self._selections = {}
        self._stop = threading.Event()

    # ---------- perception ----------
    def _process(self, frame):
        obs = self.tracker.update(frame)
        accepted = self.est.update(obs) if obs.valid else False
        self.last_obs = obs
        self.frames_processed += 1
        self.rec.log("obs", frame_id=obs.frame_id, t_capture=obs.t_capture, box=obs.box, valid=obs.valid,
                     accepted=accepted, reason=obs.reason)

    def on_frame(self, frame):
        with self.lock:
            self.history.add(frame)
            if self.tracker.active:
                self._process(frame)

    # ---------- selection ----------
    def select_target(self, frame_id, rect_norm, request_id):
        """rect_norm = (x, y, w, h) normalized to the NATIVE size of the frame the human saw."""
        with self.lock:
            if request_id in self._selections:
                return self._selections[request_id]
            ack = self._select(frame_id, rect_norm)
            self._selections[request_id] = ack
            self.rec.log("command_ack", request_id=request_id, kind_="select", **ack)
            return ack

    def _select(self, frame_id, rect):
        f = self.history.get(frame_id)
        if f is None:
            return {"ok": False, "error": "frame_not_in_history_reselect"}
        if self.clock() - f.t_capture > self.cfg["selection_max_age_s"]:
            return {"ok": False, "error": "stale_selection_reselect"}
        h, w = f.img.shape[:2]
        x, y, bw, bh = rect
        if not (0 <= x < 1 and 0 <= y < 1 and bw > 0 and bh > 0 and x + bw <= 1.0001 and y + bh <= 1.0001):
            return {"ok": False, "error": "bad_rect"}
        box = (x * w, y * h, bw * w, bh * h)
        target_id, session_id = uuid.uuid4().hex[:8], uuid.uuid4().hex[:8]
        self.est.reset(); self.ctrl.reset()
        if not self.tracker.start(f.img, box, target_id):
            self.tracker.stop()
            return {"ok": False, "error": "tracker_init_failed_box_too_small_or_outside"}
        # Advance through frames captured since the selected one so the track is current.
        self.est.update(self._first_obs(f, box, target_id))
        for fr in self.history.since(frame_id):
            self._process(fr)
        self.sup.on_target_selected(session_id, target_id)
        return {"ok": True, "target_id": target_id, "session_id": session_id}

    def _first_obs(self, f, box, target_id):
        from .types import Observation
        return Observation(f.frame_id, f.t_capture, target_id, box, True, "selected")

    def clear_target(self):
        with self.lock:
            self.tracker.stop(); self.est.reset(); self.ctrl.reset(); self.sup.on_target_cleared()

    # ---------- control ----------
    def tick(self):
        with self.lock:
            now = self.clock()
            est = self.est.estimate(now) if self.tracker.active else None
            state, action = self.sup.update(est, self.tracker.lost, self.link.telemetry())
            cmd = None
            if action == "follow":
                cmd = self.ctrl.compute(est, now, self.sup.session_id)
            elif action == "hold":
                self.ctrl.reset()
                cmd = MotionRequest(now, self.cfg["supervisor"]["command_expiry_s"], session_id=self.sup.session_id or "", reason="hold:" + self.sup.reason)
            move_ok = bool(self.cfg["movement_enabled"])
            if cmd is not None:
                if not move_ok:  # computed and logged, never transmitted
                    self.rec.log("cmd", sent=False, **cmd.__dict__)
                else:
                    self.link.send(cmd)
                    self.rec.log("cmd", sent=True, **cmd.__dict__)
            self.last_cmd = cmd
            return state, cmd

    def run_control_loop(self):
        period = 1.0 / self.cfg["control_hz"]
        while not self._stop.is_set():
            t0 = time.monotonic()
            self.tick()
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def start_control_thread(self):
        threading.Thread(target=self.run_control_loop, daemon=True).start()

    def shutdown(self):
        self._stop.set()
        self.link.close()
        self.rec.close()

    # ---------- api helpers ----------
    def follow(self, request_id, session_id, target_id):
        with self.lock:
            return self.sup.request_follow(request_id, session_id, target_id)

    def stop(self, request_id):
        with self.lock:
            ack = self.sup.request_stop(request_id)
            self.ctrl.reset()
            return ack

    def status(self):
        with self.lock:
            now = self.clock()
            est = self.est.estimate(now) if self.tracker.active else None
            lf = self.history.latest()
            cmd = self.last_cmd
            return {
                "state": self.sup.state.value, "reason": self.sup.reason,
                "session_id": self.sup.session_id, "target_id": self.sup.target_id,
                "mode": self.cfg["mode"], "movement_enabled": bool(self.cfg["movement_enabled"]),
                "frame_id": lf.frame_id if lf else None,
                "tracking": bool(self.tracker.active and not self.tracker.lost),
                "obs_valid": bool(self.last_obs and self.last_obs.valid),
                "obs_reason": self.last_obs.reason if self.last_obs else None,
                "obs_age_s": (now - est.t_last_obs) if est else None,
                "range": est.range.__dict__ if est else None,
                "scale_note": "approximate (known-size); not metric" if est and est.range.kind == "approximate" else None,
                "cmd": cmd.__dict__ if cmd else None,
            }
