"""Wires capture -> tracker -> estimator -> supervisor -> controller -> link.
step methods (on_frame / tick) are deterministic and clock-injected, so live threads, replay and the
simulator all drive the exact same code."""
import collections
import math
import threading
import time
import uuid

from .capture import FrameHistory
from .config import intrinsics
from .controller import ImageFollower
from .detection import DetectorWorker, NullDetector, YoloDetector, best_match
from .estimation import ImageStateFilter
from .ranging import KnownSizeRange
from .supervisor import State, Supervisor
from .tracking import TargetTracker
from .types import MotionRequest, Observation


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
        d = cfg["detector"]
        self.det_cfg = d
        self.detector, self.det_worker = None, None
        if d["enabled"]:
            self.detector = YoloDetector(d["weights"], d["imgsz"], d["conf"], d["device"]) if d["weights"] else NullDetector()
        self.box_hist = collections.OrderedDict()   # frame_id -> tracker box, to compare with delayed detections
        self._det_t = None                           # last time a detection supported the track
        self.det_corrections = 0

    # ---------- perception ----------
    def set_detector(self, detector):
        """Inject a detector (tests, simulation). sync=True in config runs it inline."""
        self.detector = detector

    def _fuse(self, frame_id, dets, cur):
        """Compensate for detector delay: compare with the box we had at frame_id, then apply the same
        correction (shift and scale) to the CURRENT box and re-seed the tracker."""
        now = self.clock()
        if self.tracker.active and not self.tracker.lost:
            if self.tracker.invalid_run > 0:       # last_box is older than this frame: no base for a correction
                self._recover(frame_id, dets, cur)
                return
            bk = self.box_hist.get(frame_id)
            if bk is None or self.tracker.last_box is None:
                return
            d = best_match(dets, bk, self.det_cfg["min_iou"])
            if d is None:
                return
            cb = self.tracker.last_box
            sw, sh = d[2] / max(bk[2], 1e-6), d[3] / max(bk[3], 1e-6)
            ncx = cb[0] + cb[2] / 2 + ((d[0] + d[2] / 2) - (bk[0] + bk[2] / 2))
            ncy = cb[1] + cb[3] / 2 + ((d[1] + d[3] / 2) - (bk[1] + bk[3] / 2))
            nw, nh = cb[2] * sw, cb[3] * sh
            H, W = cur.img.shape[:2]
            nb = (max(0.0, ncx - nw / 2), max(0.0, ncy - nh / 2), nw, nh)
            nb = (nb[0], nb[1], min(nb[2], W - nb[0]), min(nb[3], H - nb[1]))
            if self.tracker.reinit(cur.img, nb, refresh_ref=(self.det_corrections == 0)):
                self._det_t = now
                self.det_corrections += 1
        elif self.tracker.active and self.tracker.lost and self.sup.state.value in ("hold", "tracking", "ready"):
            if not self._recover(frame_id, dets, cur):
                self._try_reacquire(dets, cur)

    def _recover(self, frame_id, dets, cur):
        """The tracker slipped a moment ago but the detector sees exactly one drone of about the right size where the
        target should be: re-seed there. After recover_s only the stricter _try_reacquire applies. The supervisor is
        not told anything: if it already went to Hold, following still needs a new command."""
        c, seen, lb = self.det_cfg, self.history.get(frame_id), self.tracker.last_box
        if seen is None or lb is None or self.est.t_last_obs is None or cur.t_capture - self.est.t_last_obs > c["recover_s"]:
            return False
        then, now = self.est.estimate(seen.t_capture), self.est.estimate(cur.t_capture)
        px, py = then.x_n * self.intr.fx + self.intr.cx, then.y_n * self.intr.fy + self.intr.cy
        rad = max(c["recover_radius_frac"] * max(lb[2], lb[3]), c["recover_radius_min_px"])
        near = [d for d in dets if math.hypot(d[0] + d[2] / 2 - px, d[1] + d[3] / 2 - py) <= rad]
        if len(near) != 1 or not 0.5 <= near[0][2] / max(lb[2], 1e-6) <= 2.0:
            return False
        x, y, w, h = near[0][:4]                                   # moved on by the predicted motion since that frame
        x, y = x + (now.x_n - then.x_n) * self.intr.fx, y + (now.y_n - then.y_n) * self.intr.fy
        H, W = cur.img.shape[:2]
        x, y = max(0.0, x), max(0.0, y)
        box = (x, y, min(w, W - x), min(h, H - y))
        if not self.tracker.reacquire(cur.img, box, c["recover_min_ncc"]):
            return False
        self.est.reset()
        obs = Observation(cur.frame_id, cur.t_capture, self.tracker.target_id, box, True, "recovered")
        self.est.update(obs)
        self.last_obs, self.box_hist[cur.frame_id], self._det_t = obs, box, self.clock()
        self.rec.log("recovered", box=box)
        return True

    def _try_reacquire(self, dets, cur):
        est = self.est.estimate(self.clock())
        lb = self.tracker.last_box
        if est is None or lb is None or len(dets) != 1:   # several drones in view: the operator must pick again
            return
        px, py = est.x_n * self.intr.fx + self.intr.cx, est.y_n * self.intr.fy + self.intr.cy
        rad = self.det_cfg["reacquire_radius_frac"] * max(lb[2], lb[3]) * 4
        cands = [d for d in dets if math.hypot(d[0] + d[2] / 2 - px, d[1] + d[3] / 2 - py) <= rad
                 and 0.5 <= d[2] / max(lb[2], 1e-6) <= 2.0]
        if len(cands) != 1:        # ambiguous or none: do NOT guess identity
            return
        d = cands[0]
        if self.tracker.reacquire(cur.img, d[:4], self.det_cfg["reacquire_min_ncc"]):
            self.est.reset()
            self._det_t = self.clock()
            self.rec.log("reacquired", box=d[:4])

    def _run_detector(self, frame):
        if self.detector is None:
            return
        if self.det_cfg["sync"]:
            self._fuse(frame.frame_id, self.detector.detect(frame), frame)
            return
        if self.det_worker is None:
            self.det_worker = DetectorWorker(self.detector)
        self.det_worker.submit(frame)
        res = self.det_worker.poll()
        if res:
            self._fuse(res[0], res[1], frame)

    def _process(self, frame):
        obs = self.tracker.update(frame)
        if obs.valid and obs.box is not None:      # a rejected box must never scale a correction
            self.box_hist[frame.frame_id] = obs.box
            while len(self.box_hist) > 150:
                self.box_hist.popitem(last=False)
        # No detection supporting the track for too long: stop trusting it (CSRT happily follows background).
        if (self.detector is not None and obs.valid and self._det_t is not None
                and self.clock() - self._det_t > self.det_cfg["support_timeout_s"]):
            obs.valid, obs.reason = False, "no_detector_support"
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
                self._run_detector(frame)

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
        self._det_t = self.clock()
        self.box_hist.clear()
        self.sup.on_target_selected(session_id, target_id)
        return {"ok": True, "target_id": target_id, "session_id": session_id}

    def _first_obs(self, f, box, target_id):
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
        if self.det_worker:
            self.det_worker.close()
        self.link.close()
        self.rec.close()

    # ---------- api helpers ----------
    def follow(self, request_id, session_id, target_id):
        with self.lock:
            return self.sup.request_follow(request_id, session_id, target_id, self.link.telemetry())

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
