"""Wires capture -> tracker -> estimator -> supervisor -> controller -> link.
step methods (on_frame / tick) are deterministic and clock-injected, so live threads, replay and the
simulator all drive the exact same code."""
import collections
import math
import threading
import time
import uuid

import cv2

from .capture import FrameHistory
from .catchup import MAX_S, WAIT_S, CatchUp
from .config import intrinsics
from .controller import ImageFollower
from .detection import DetectorWorker, NullDetector, YoloDetector, best_match
from .estimation import ImageStateFilter
from .hud import Gap
from .ranging import KnownSizeRange
from .search import DroneSearch, settings as search_settings
from .supervisor import State, Supervisor
from .tracking import TargetTracker
from .types import Frame, MotionRequest, Observation


def _centre(b):
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def _apart(a, b):
    return math.dist(_centre(a), _centre(b))


def _similar(d, ref, k=2.0):
    """Width and height within a factor k, with 4 px of slack in height for flat, distant drones. Height counts because the
    model sometimes takes a drone and the bare tree behind it for one drone: hardly wider, but four times as high."""
    return 1 / k <= d[2] / max(ref[2], 1e-6) <= k and 1 / k <= (d[3] + 4) / (ref[3] + 4) <= k


def _covers(d, b):
    """Nearly all of box b lies in d."""
    ix = min(d[0] + d[2], b[0] + b[2]) - max(d[0], b[0])
    iy = min(d[1] + d[3], b[1] + b[3]) - max(d[1], b[1])
    return min(ix, iy) > 0 and ix * iy >= 0.8 * b[2] * b[3]


class Runtime:
    # what makes up a lock, besides _det_t: CatchUp takes one in an old picture and brings it here
    LOCK = ("tracker", "est", "last_obs", "box_hist", "sight", "sight_conf", "_missed", "_elsewhere", "_company_t", "_rival", "_maybe",
            "det_corrections", "_fit", "_sizes", "_slip")

    def __init__(self, cfg, link, recorder, clock=time.monotonic):
        self.cfg, self.link, self.rec, self.clock = cfg, link, recorder, clock
        self.intr = intrinsics(cfg)
        r = cfg["range"]
        self.rp = KnownSizeRange(self.intr.fx, r["known_leader_width_m"], r["sigma_frac"])
        self.history = FrameHistory(cfg["history_s"], hold_s=cfg["selection_max_age_s"])
        self.tracker = TargetTracker(cfg)
        self.est = ImageStateFilter(cfg, self.intr, self.rp)
        self.ctrl = ImageFollower(cfg, self.intr, self.rp)
        self.sup = Supervisor(cfg, recorder, clock)
        self.lock = threading.RLock()
        self.last_obs = None
        self.last_cmd = None
        self.frames_processed = 0
        self._selections = {}                        # request id -> answer; None: not decided yet
        self._wanted = None                          # request id of the operator's latest choice
        self._one_select = threading.Lock()
        self.catching_up = False                     # a lock is on its way from an older picture to the present
        self.video = None                            # a VideoRecorder, if the run is recorded
        self.gap, self._view = Gap(), None           # for the HUD only: (picture in full size, frame, box of the lock in it)
        self._stop = threading.Event()
        d = cfg["detector"]
        self.det_cfg = d
        self.detector, self.det_worker = None, None
        if d["enabled"]:
            self.detector = YoloDetector(d["weights"], d["imgsz"], d["conf"], d["device"]) if d["weights"] else NullDetector()
        s = search_settings(cfg)
        self.search, self.search_detector = DroneSearch(cfg), None      # no search detector: no search
        if d["enabled"] and d["weights"] and s["enabled"]:
            self.search_detector = self._make_search_detector(d, s)
        self.auto_lock = s["auto_lock"]
        self._searched = False                       # was the last look one of the search
        self.box_hist = collections.OrderedDict()   # frame_id -> tracker box, to compare with delayed detections
        self._det_t = None                           # last time a detection supported the track
        self.sight = None                            # (time, box) of the last look that showed the target
        self.sight_conf = None                       # how sure the model was in it
        self._missed = 0                             # looks in a row that did not show the target
        self._elsewhere = 0                          # looks in a row that showed it next to the lock instead
        self._company_t = -math.inf                  # last time a look showed more than one drone
        self._maybe = None                           # (time, box) of a drone that may be the lost target
        self._rival = 0                              # looks in a row that clearly showed a second drone; stays from 3 on
        self._fit = (-math.inf, 1.0)                 # (time of the last look whose size fits, growth allowed since: _around_lock)
        self._sizes = []                             # (time, width, height) of the target in the looks of the last seconds
        self._slip = None                            # (time, box) of a drone that the lock may have slipped off
        self.det_corrections = 0

    # ---------- perception ----------
    def _make_search_detector(self, d, s):
        fixed = not str(d["weights"]).endswith(".pt")          # an exported network takes one picture size only
        if s["weights"]:
            return YoloDetector(s["weights"], s["imgsz"], s["conf"], d["device"])
        if fixed:
            print("WARNING: no search.weights: searching with detector.weights at %s px, which finds fewer drones than %s px"
                  % (d["imgsz"], s["imgsz"]))
        return YoloDetector(d["weights"], d["imgsz"] if fixed else s["imgsz"], s["conf"], d["device"], share=self.detector)

    def set_detector(self, detector, search=None):
        """Inject a detector (tests, simulation). sync=True in config runs it inline. search: the one for the search."""
        self.detector, self.search_detector = detector, search

    def _window(self, frame):
        """The square part of the picture the detector should look at, enlarged: (x, y, side), or None for the whole
        picture. If one look does not show the target, the next one is closer; after that every second look takes in
        everything, in case it left the window. A target that fills much of the picture needs no window."""
        c, b = self.det_cfg, self.tracker.last_box
        if self._maybe and frame.t_capture - self._maybe[0] > c["recover_s"]:
            self._maybe = None
        if not c["zoom"] or b is None or (self._missed >= 2 and self._missed % 2 == 0 and not self._maybe):
            return None
        H, W = frame.img.shape[:2]
        close = self._missed > 0
        if self.tracker.lost and self._maybe:          # is this the lost target? Look at it closely
            b, close = self._maybe[1], False
        (x, y), size, apart, zoom = _centre(b), max(b[2:]), 0.0, c["zoom"] * W
        if close:                                      # the lock may have slipped: keep the last sighting in view too
            sx, sy = _centre(self.sight[1])
            x, y, apart = (x + sx) / 2, (y + sy) / 2, max(abs(x - sx), abs(y - sy))
            zoom *= 2 / 3
        side = int(max(zoom, (2 if close else c["zoom_sides"]) * size, apart + 2 * size))
        if side >= min(H, W):
            return None
        return int(min(max(x - side / 2, 0), W - side)), int(min(max(y - side / 2, 0), H - side)), side

    def _fuse(self, frame_id, dets, cur, window=None):
        """A detector result for a picture that is a few frames old. Where the detector sees the target, the lock goes;
        between two looks the tracker follows the piece of picture the detector pointed at."""
        f, trk = self.history.get(frame_id), self.tracker
        if f is None or not trk.active or self.sight is None:
            return
        if trk.lost and self.sup.state.value not in ("hold", "tracking", "ready"):
            return                                     # while following, a lost target must lead to Hold first
        was = self.box_hist.get(frame_id)              # where the lock was in that picture
        dets = self._one_each(dets, was, f.t_capture)
        if len(dets) > 1:
            self._company_t = f.t_capture
        if self._rival < 3:                            # weak or single ones are more often background than a drone
            self._rival = self._rival + 1 if sum(q[4] >= self.search.c["clear"] for q in dets) > 1 else 0
        if self.det_corrections == 0:
            dets = [q for q in dets if self._can_be_meant(q, was or trk.last_box)]
        d, place, fit, sure = self._at_lock(dets, was) or self._at_lock(dets, self._ungrown(was)), None, (f.t_capture, 1.0), True
        if d is not None:                              # it was right: only its place and size get more exact
            d = self._steady(d, was)
        else:
            d, fit = self._around_lock(dets, was, f.t_capture)
            sure = False
        if d is not None:
            (x, y), (dx, dy), (wx, wy) = _centre(trk.last_box), _centre(d), _centre(was)
            place = x + dx - wx, y + dy - wy
            self._elsewhere = 0
        else:
            d, fit, sure = self._near_lock(dets, was, f.t_capture), (f.t_capture, 1.0), True
        if d is not None and self._lead(f, d, cur, place, sure):
            self._fit = fit
            return
        self._missed += 1
        if trk.lost or self._unsupported():
            self._try_reacquire(f, dets, cur, window)

    def _one_each(self, dets, was, t):
        """Of two boxes where one covers the other, only one: they are not two drones. The model draws a second one around the
        drone and the tree behind it, or on a part of the drone. It is the inner one if the lock slipped off it, otherwise
        the one that fits the lock, otherwise the surer one."""
        def loses(d, q):
            if not (_covers(q, d) or _covers(d, q)):
                return False
            inner, outer = (d, q) if _covers(q, d) else (q, d)
            if self._off(inner, was, t):
                return d is outer
            fits = [was is not None and _similar(b, was, 1.4) and _covers(b, was) for b in (d, q)]
            return fits[1] if fits[0] != fits[1] else q[4] > d[4]
        return [d for d in dets if not any(loses(d, q) for q in dets if q is not d)]

    def _at_lock(self, dets, was):
        """The detection that shows the lock was right: it covers the lock's box, or the centres are close together
        (boxes of a few px hardly overlap when they are 2 px apart)."""
        if was is None:
            return None
        if self.det_corrections == 0:                  # the operator's box may be much larger than the drone
            inside = [q for q in dets if abs(_centre(q)[0] - _centre(was)[0]) < was[2] / 2 and abs(_centre(q)[1] - _centre(was)[1]) < was[3] / 2]
            if len(inside) == 1:
                return inside[0]
        dets = [q for q in dets if self._fits(q, was)] if self.det_corrections else dets
        d = best_match(dets, was, self.det_cfg["min_iou"])
        if d is None:
            close = [q for q in dets if _similar(q, was) and _apart(q, was) <= max(0.5 * max(was[2:]), 8)]
            d = min(close, key=lambda q: _apart(q, was)) if close else None
        return d

    def _can_be_meant(self, d, box):
        """Can the operator have drawn this box around d? People draw it too large, or a little too tight, but the drone never
        is much higher than the box. What is, is mostly the drone and the bare tree behind it, seen as one drone: with
        that, the lock would stay on the tree. (All clips, 850 first looks: every drone passes, 26 of 29 of those do not.)"""
        return d[2] < 2 * box[2] + 4 and d[3] < 1.4 * box[3] + 4

    def _fits(self, d, was):
        """The tracker measures the size of the target in the picture itself. A detection that says something quite different
        must be a clear one: a weak box around the drone and a tree behind it would take the lock to the tree. A clear one
        may not be much taller without being wider as well: a drone that comes closer grows both ways, the tree does not."""
        if _similar(d, was, 1.4):
            return True
        taller, wider = (d[3] + 4) / (was[3] + 4), d[2] / max(was[2], 1e-6)
        return d[4] >= self.search.c["clear"] and _similar(d, was) and taller <= 1.4 * max(wider, 1.0)

    def _around_lock(self, dets, was, t):
        """No detection fits the lock, but one much larger box covers it, like one around the drone and the tree behind it.
        Then the drone is still there, but the box does not tell its size, and the range comes from that. The lock stays
        where it is and grows slowly and by a limited part on top of what the tracker measures in the picture: with no
        growth at all a drone that comes closer would seem far away. After a while such looks do not count any more,
        or a lock that slipped would stay on the tree. Returns (box or None, the new _fit)."""
        c, (t_fit, grown) = self.det_cfg, self._fit
        over = [d for d in dets if was is not None and _covers(d, was)]
        if self.det_corrections == 0 or len(over) != 1 or t - t_fit > c["doubt_s"]:
            return None, self._fit
        d = over[0]
        g = min(math.exp(c["doubt_growth"] * max(t - self.sight[0], 0.0)), c["doubt_max"] / grown)
        w, h = min(d[2], was[2] * g), min(d[3], was[3] * g)
        x, y = (min(max(was[i] + (was[i + 2] - s) / 2, d[i]), d[i] + d[i + 2] - s) for i, s in ((0, w), (1, h)))
        return (x, y, w, h, *d[4:]), (t_fit, grown * g)

    def _ungrown(self, was):
        """The lock's box without the growth that _around_lock allowed: a detection of that size is right as well."""
        g = self._fit[1]
        return None if was is None or g <= 1 else (was[0] + was[2] * (1 - 1 / g) / 2, was[1] + was[3] * (1 - 1 / g) / 2, was[2] / g, was[3] / g)

    def _steady(self, d, was):
        """The detector's boxes jitter by a few percent of the drone from look to look. While they agree with the lock,
        go only part of the way; the lookup in the picture already follows the movement. A drone that is
        larger than the lock says by more than the jitter is closer than thought: that counts more, fully from 15%."""
        if self.det_corrections == 0 or _apart(d, was) > 0.25 * max(was[2:]) or not 0.7 <= d[2] / was[2] <= 1.4:
            return d
        g, (cx, cy), (wx, wy) = self.det_cfg["blend"], _centre(d), _centre(was)
        s = max(g, min((math.log(d[2] / was[2]) - 0.05) / 0.1, 1.0))
        w, h, x, y = was[2] + s * (d[2] - was[2]), was[3] + s * (d[3] - was[3]), wx + g * (cx - wx), wy + g * (cy - wy)
        return (x - w / 2, y - h / 2, w, h, *d[4:])

    def _near_lock(self, dets, was, t):
        """The lock was not on a drone, or there was none. Take the one drone of about the same size next to it, or next
        to the last place where the detector saw the target: a lock that slipped moves away with the background."""
        c, ref = self.det_cfg, was or self.tracker.last_box
        radius = max(c["recover_radius_frac"] * max(ref[2:]), c["recover_radius_min_px"])
        near = [d for d in dets if self._fits(d, ref) and min(_apart(d, ref), _apart(d, self.sight[1])) <= radius]
        if not near:
            return self._slipped_off(dets, ref, t)
        if len(near) != 1 or t - self.sight[0] > c["recover_s"]:
            self._elsewhere = 0
            return None                                # none, or it could be another one
        self._elsewhere += 1
        if was is not None and not self._unsupported():        # the tracker still thinks it is right
            if t - self._company_t < c["company_s"] or self._elsewhere < c["looks_to_move"]:
                return None
        return near[0]

    def _slipped_off(self, dets, was, t):
        """Nothing in this look fits the lock. Did it slip onto something of another size, like the tree behind the drone? Then
        the drone is seen next to it, alone and as large as it was seconds ago: twice, with no look between that confirms
        the lock. Looks at the whole picture may miss it between the two. Not while following: that has to end in Hold first."""
        c, self._elsewhere = self.det_cfg, 0
        if (len(dets) != 1 or not self._off(dets[0], was, t) or t - self._company_t < c["company_s"]
                or self.sup.state == State.FOLLOWING):
            return None
        d, last, self._slip = dets[0], self._slip, (t, dets[0])
        agree = last is not None and t - last[0] <= c["recover_s"] and _similar(d, last[1], 1.5) and _apart(d, last[1]) <= self._reach(d)
        return d if agree else None

    def _reach(self, d):
        return max(self.det_cfg["recover_radius_frac"] * max(d[2:4]), self.det_cfg["recover_radius_min_px"])

    def _off(self, d, was, t):
        """Is d next to the lock's box, not in it, and as large as the target was lately? In it, it could be a part of a drone
        that came closer since then."""
        if was is None:
            return False
        x, y = _centre(d)
        gap = math.hypot(max(was[0] - x, x - was[0] - was[2], 0), max(was[1] - y, y - was[1] - was[3], 0))
        return 0 < gap <= self._reach(d) and self._known(d, t)

    def _known(self, d, t):
        """Did the target have about this size within the last seconds? If the lock slipped onto something else, the size
        that it has now says nothing about the target."""
        return any(t - s[0] <= self.det_cfg["refind_s"] and _similar(d, (0, 0, *s[1:]), 1.5) for s in self._sizes)

    def _lead(self, f, d, cur, place=None, sure=True):
        """Put the lock on detection d of frame f. place: where the lock expects it now, if the lock was right in f.
        sure: d tells the size of the target.
        The supervisor is not told anything: if it already went to Hold, following still needs a new command."""
        trk, before = self.tracker, None if self.tracker.lost or self.tracker.invalid_run else self.tracker.last_box
        if not trk.lead(f, d, cur, place, first=self.det_corrections == 0):
            return False
        box = trk.last_box
        if sure:
            self._sizes = [s for s in self._sizes if f.t_capture - s[0] <= self.det_cfg["refind_s"]] + [(f.t_capture, d[2], d[3])]
        self.det_corrections += 1
        self._fit = (f.t_capture, 1.0)
        self.sight, self._det_t, self._missed, self._maybe, self._slip = (f.t_capture, tuple(d[:4])), self.clock(), 0, None, None
        self.sight_conf = d[4] if len(d) > 4 else None
        self.box_hist[cur.frame_id] = box
        if before is None or _apart(before, box) > max(0.5 * max(box[2:]), 8):      # it was somewhere else
            self.est.reset()
            self.last_obs = Observation(cur.frame_id, cur.t_capture, trk.target_id, box, True, "recovered")
            self.est.update(self.last_obs)
            self._elsewhere = 0
            self.rec.log("recovered", box=box)
        return True

    def _try_reacquire(self, f, dets, cur, window):
        """After a longer loss: only the one drone in view, not too far away, and looking the same or seen twice."""
        trk, c = self.tracker, self.det_cfg
        if len(dets) != 1 or (window is not None and f.t_capture - self._company_t < c["company_s"]):
            return                                     # several drones about: the operator must pick again
        d, lb = dets[0], trk.last_box
        radius = max(c["reacquire_sides"] * max(lb[2:]), c["reacquire_radius"] * f.img.shape[1])
        if not (_similar(d, lb) or trk.lost and self._known(d, f.t_capture)) or _apart(d, lb) > radius:
            return
        if ((trk.appearance_ncc(f.img, d[:4]) >= c["reacquire_min_ncc"] or self._seen_twice(f, d, window))
                and self._lead(f, d, cur)):
            self.rec.log("reacquired", box=d[:4])

    def _seen_twice(self, f, d, window):
        """Seconds later the target looks different from another side or in front of something else, so its appearance
        rarely decides. A look at the whole picture that shows a single drone and a second look that shows it there
        again do, if the loss is recent and no other drone was seen since the operator's choice."""
        c = self.det_cfg
        if f.t_capture - self.sight[0] > c["refind_s"] or self._company_t > -math.inf or not self.tracker.lost:
            return False
        if self._maybe and self._maybe[0] < f.t_capture <= self._maybe[0] + c["recover_s"]:
            b = self._maybe[1]
            if _similar(d, b) and _apart(d, b) <= max(c["recover_radius_frac"] * max(b[2:]), c["recover_radius_min_px"]):
                return True
        self._maybe = (f.t_capture, tuple(d[:4])) if window is None else None      # a look that disagrees starts anew
        return False

    def _run_detector(self, frame):
        """One detector, two jobs: hold the lock, or search the whole picture. While the target is lost they take turns."""
        if self.detector is None:
            return
        locked = self.tracker.active and not self.tracker.lost
        if locked and self.search.candidates:
            self.search.reset()
        search = (self.search_detector is not None and not locked and not self.catching_up       # that needs the model now
                  and (not self.tracker.active or not self._searched))
        if not search and not self.tracker.active:
            return
        window = None if search else self._window(frame)
        if self.det_cfg["sync"]:
            self._take(frame.frame_id, (self.search_detector if search else self.detector).detect(frame, window), window, search, frame)
            return
        if self.det_worker is None:
            self.det_worker = DetectorWorker(self.detector, self.search_detector)
        self.det_worker.submit(frame, window, search)
        res = self.det_worker.poll()
        if res:
            self._take(*res, frame)

    def _take(self, frame_id, dets, window, search, cur):
        self._searched = search
        if not search:
            self._fuse(frame_id, dets, cur, window)
        elif not self.tracker.active or self.tracker.lost:     # otherwise it was locked while the search was looking
            f = self.history.get(frame_id)
            if f is not None:
                self.search.look(f.img, dets, f.t_capture, f.frame_id)
                self._lock_by_itself(f, cur)

    def _lock_by_itself(self, f, cur):
        """With exactly one drone confirmed: lock on it if nobody has chosen yet, or take it as the target lost a moment ago
        if it is not far from there and no second drone was about. After a longer loss the operator must choose, it could
        be another one. A lock only leads to Ready; Follow stays a command of its own."""
        ok, trk, c = self.search.confirmed, self.tracker, self.det_cfg
        if len(ok) != 1 or ok[0].t_seen != self.search.t:
            return
        k = ok[0]
        if not trk.active:
            if self.auto_lock and self.sup.state == State.PREVIEW and not (self.history.holding or self.catching_up):
                self.rec.log("auto_lock", candidate=k.as_dict(), **self._lock_on(k))
        elif self.sup.state in (State.TRACKING, State.READY, State.HOLD) and self.sight and self._rival < 3:
            b = self.sight[1]
            near = max(c["reacquire_sides"] * max(b[2:]), c["reacquire_radius"] * f.img.shape[1])
            if (f.t_capture - self.sight[0] <= c["refind_s"] and _apart(k.box, b) <= near
                    and (_similar(k.box, b, 3.0) or self._known(k.box, f.t_capture)) and self._lead(f, (*k.box, k.conf), cur)):
                self.rec.log("found_again", candidate=k.as_dict())
                self.search.reset()

    def _unsupported(self):
        return (self.detector is not None and self._det_t is not None
                and self.clock() - self._det_t > self.det_cfg["support_timeout_s"])

    def _process(self, frame):
        obs = self.tracker.update(frame)
        if obs.valid and obs.box is not None:      # a rejected box must never scale a correction
            self.box_hist[frame.frame_id] = obs.box
            while len(self.box_hist) > 150:
                self.box_hist.popitem(last=False)
        # No detection supporting the track for too long: stop trusting it (CSRT happily follows background).
        if self._unsupported():
            if obs.valid:
                obs.valid, obs.reason = False, "no_detector_support"
            if self.sight and not self.tracker.lost and self.clock() - self._det_t > self.det_cfg["give_up_s"]:
                self.tracker.give_up(self.sight[1])    # it would drift away and take the detector's window with it
        accepted = self.est.update(obs) if obs.valid else False
        self.last_obs = obs
        self.frames_processed += 1
        self.rec.log("obs", frame_id=obs.frame_id, t_capture=obs.t_capture, box=obs.box, valid=obs.valid,
                     accepted=accepted, reason=obs.reason)

    def shown_box(self):
        """The lock for the operator's screen. It bridges a few frames without a sure measurement, or the box would blink."""
        trk = self.tracker
        if not trk.active or trk.lost or trk.invalid_run > 5 or self._unsupported():
            return None
        return trk.last_box

    def on_frame(self, frame):
        if self.video:
            self.video.add(frame)
        look, W = frame, self.cfg["camera"]["track_width"]
        if frame.img.shape[1] > W:                   # only the detector gets the full picture; it is not kept in the history
            small = cv2.resize(frame.img, (W, round(frame.img.shape[0] * W / frame.img.shape[1])), interpolation=cv2.INTER_AREA)
            look, frame = Frame(frame.frame_id, frame.t_capture, small, frame.img), Frame(frame.frame_id, frame.t_capture, small)
        with self.lock:
            self.history.add(frame, look.full)
            if self.tracker.active:
                self._process(frame)
            self._run_detector(look)
            box = self.shown_box()
            self.gap.see(frame.t_capture, self.tracker.target_id if self.tracker.active else None, box)
            self._view = (frame.img if look.full is None else look.full, frame, box)

    # ---------- selection ----------
    def freeze(self):
        """The newest picture, for the operator to draw on. All pictures since then are kept until the box is confirmed."""
        f = self.history.latest()
        if f is not None:
            self.history.hold(f.frame_id)
        return f

    def unfreeze(self):
        self.history.release()

    def select_target(self, frame_id, rect_norm, request_id):
        """rect_norm = (x, y, w, h) normalized to the NATIVE size of the frame the human saw. The answer comes when the
        lock has arrived in the present; until then everything else goes on. A newer choice ends an older one."""
        with self.lock:
            if request_id not in self._selections:
                self._selections[request_id], self._wanted = None, request_id
        with self._one_select:
            with self.lock:
                if self._selections[request_id]:
                    return self._selections[request_id]
                ack = job = self._select(frame_id, rect_norm)
                self.catching_up = isinstance(job, CatchUp)
                if self.catching_up:
                    self.search.reset()                        # it pauses now: its marks on the page would stand still
            if self.catching_up:
                try:
                    ack = job.run(lambda: self._wanted == request_id)
                except Exception as e:                         # the operator must not wait for an answer that never comes
                    ack = {"ok": False, "error": "locking_on_failed", "detail": "%s: %s" % (type(e).__name__, e)}
            with self.lock:
                self.catching_up = False
                if self._wanted in (request_id, None):         # otherwise a newer choice is waiting for the same pictures
                    self.history.release(frame_id)
                self._selections[request_id] = ack
                self.rec.log("command_ack", request_id=request_id, kind_="select", **ack, **getattr(job, "info", {}))
                return ack

    def pick_target(self, candidate_id, t_shown, request_id):
        """Lock on a drone the search has found. t_shown: its t_seen when the human saw it. It is refused if it is gone, or
        if since then it could have been mixed up with something else: a late click must not land on another object."""
        with self.lock:
            if request_id in self._selections:
                return self._selections[request_id]
            self._wanted = None
            k = self.search.get(candidate_id)
            if k is None or self.clock() - k.t_seen > 0.5:
                ack = {"ok": False, "error": "drone_not_in_view_pick_again"}
            elif k.t_sure > t_shown:
                ack = {"ok": False, "error": "drone_may_have_changed_pick_again"}
            else:
                ack = self._lock_on(k)
            self._selections[request_id] = ack
            self.rec.log("command_ack", request_id=request_id, kind_="pick", candidate_id=candidate_id, **ack)
            return ack

    def _lock_on(self, k):
        f = self.history.get(k.frame_id)
        if f is None:
            return {"ok": False, "error": "drone_not_in_view_pick_again"}
        ack = self._start(f, k.box)
        if ack["ok"]:
            self.search.reset()
        return ack

    def set_auto_lock(self, on):
        with self.lock:
            self.auto_lock = bool(on)
            self.rec.log("auto_lock_set", on=self.auto_lock)
            return {"ok": True, "auto_lock": self.auto_lock}

    def _select(self, frame_id, rect):
        if self.det_worker is not None and not self.det_worker.ready:
            return {"ok": False, "error": "detector_starting_try_again"}      # the lock would go without support at once
        f = self.history.get(frame_id)
        if f is None:
            return {"ok": False, "error": "frame_not_in_history_reselect"}
        h, w = f.img.shape[:2]
        x, y, bw, bh = rect
        if not (0 <= x < 1 and 0 <= y < 1 and bw > 0 and bh > 0 and x + bw <= 1.0001 and y + bh <= 1.0001):
            return {"ok": False, "error": "bad_rect"}
        self.sup.on_new_selection()
        self.history.hold_on(MAX_S + WAIT_S + 1.0)
        return CatchUp(self, f, (x * w, y * h, bw * w, bh * h))

    def _start(self, f, box):
        """Lock on the target in this box of picture f."""
        target_id, session_id = uuid.uuid4().hex[:8], uuid.uuid4().hex[:8]
        self.est.reset(); self.ctrl.reset()
        if not self.tracker.start(f.img, box, target_id):
            self.tracker.stop()
            return {"ok": False, "error": "tracker_init_failed_box_too_small_or_outside"}
        # Advance through frames captured since the selected one so the track is current.
        self.est.update(self._first_obs(f, box, target_id))
        self._det_t, self.sight, self._maybe = self.clock(), None, None         # not those of the target before
        self.sight_conf = None
        for fr in self.history.since(f.frame_id):
            self._process(fr)
        self._missed, self._elsewhere, self._company_t, self._rival = 0, 0, -math.inf, 0
        self._fit, self._sizes, self._slip = (-math.inf, 1.0), [], None
        self.sight, self.det_corrections = (self.history.latest().t_capture, self.tracker.last_box), 0
        self.box_hist.clear()
        self.sup.on_target_selected(session_id, target_id)
        return {"ok": True, "target_id": target_id, "session_id": session_id}

    def _first_obs(self, f, box, target_id):
        return Observation(f.frame_id, f.t_capture, target_id, box, True, "selected")

    def clear_target(self):
        with self.lock:
            self._wanted = None
            self.history.release()
            self.tracker.stop(); self.est.reset(); self.ctrl.reset(); self.sup.on_target_cleared()
            self.sight = None
            self.auto_lock = False                             # or it would lock on the same one again at once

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
        if self.video:
            self.video.close()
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

    def eye(self, est):
        """What the eye knows, for the screen and for a later step that merges it with other sensors. Directions are from
        the camera axis: azimuth to the right, elevation up. t_capture: when the picture was taken (monotonic clock)."""
        lf, w = self.history.latest(), self.det_worker
        look = lambda x, y: (round(math.degrees(math.atan(x)), 2), round(math.degrees(-math.atan2(y, math.hypot(1, x))), 2))
        if self.tracker.active:
            state = "lost" if self.tracker.lost else "locked" if est and est.valid and not self._unsupported() else "unsure"
        else:
            state = "off" if self.search_detector is None else "starting" if w is not None and not w.ready else "searching"
        found = []
        for k in self.search.candidates:
            x, y = k.centre
            az, el = look((x - self.intr.cx) / self.intr.fx, (y - self.intr.cy) / self.intr.fy)
            found.append({**k.as_dict(), "azimuth_deg": az, "elevation_deg": el})
        target = None
        if est:
            az, el = look(est.x_n, est.y_n)
            target = {"azimuth_deg": az, "elevation_deg": el, "sigma_deg": round(math.degrees(est.sigma_n), 3),
                      "azimuth_rate_dps": round(math.degrees(est.x_n_dot / (1 + est.x_n ** 2)), 2),
                      "elevation_rate_dps": round(math.degrees(-est.y_n_dot / (1 + est.y_n ** 2)), 2),
                      "width_px": round(math.exp(est.log_w), 1), "t_estimate": est.t_ref, "t_capture": est.t_last_obs}
        return {"state": state, "auto_lock": self.auto_lock, "calibrated": bool(self.cfg["camera"]["calibrated"]),
                "picture": list(lf.img.shape[1::-1]) if lf else None, "target": target, "candidates": found,
                "detector_error": w.error if w else None}

    def hud(self):
        """The newest picture and what belongs on it (app/hud.py). Boxes are parts of the picture's width and height."""
        with self.lock:
            if self._view is None:
                return None
            (img, f, box), now, fc = self._view, self.clock(), self.link.telemetry()
            est = self.est.estimate(now) if self.tracker.active else None
            eye, (h, w) = self.eye(est), f.img.shape[:2]
            part = lambda b: [round(float(v) / s, 4) for v, s in zip(b, (w, h, w, h))]
            # Not seen for half the time after which the lock is not trusted any more: the page says HOLD instead of a confidence.
            seen = self.sight is not None and now - self.sight[0] <= 0.5 * self.det_cfg["support_timeout_s"]
            return {"img": img, "t": f.t_capture, "frame_id": f.frame_id, "age_s": round(now - f.t_capture, 2),
                    "state": eye["state"], "error": eye["detector_error"], "calibrated": eye["calibrated"],
                    "box": part(box) if box is not None else None, "conf": self.sight_conf if seen else None,
                    "target": eye["target"], "lock": self.gap.as_dict(now),
                    "candidates": [{"box": part(k["box"]), "confirmed": k["confirmed"]} for k in eye["candidates"]],
                    "range_m": est.range.z_m if est and est.range.kind != "unavailable" else None,
                    "altitude_m": fc.rel_alt_m if fc else None,
                    "recording": bool(self.video and not self.video.stopped)}

    def status(self):
        with self.lock:
            now = self.clock()
            est = self.est.estimate(now) if self.tracker.active else None
            lf = self.history.latest()
            cmd = self.last_cmd
            fc = self.link.telemetry()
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
                "eye": self.eye(est),
                "video": self.video.status() if self.video else None,
                "pixhawk": None if fc is None else {
                    "age_s": round(now - fc.t_rx, 2) if fc.t_rx else None, "armed": fc.armed, "mode": fc.mode,
                    "altitude_m": fc.rel_alt_m, "battery_pct": fc.battery_pct, "gps_ok": fc.nav_ok,
                    "follow_in_flight": "refused: " + why if (why := self.sup.flight_check(fc)) else "allowed"},
            }
