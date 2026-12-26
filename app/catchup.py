"""A box drawn by hand, on a picture that is seconds old by the time the operator confirms it.

The lock is taken in that very picture and brought to the present through the pictures since then, faster than they came,
by the same code that holds a lock in flight: a second Runtime, whose clock is the time of the picture it works on. The
real one goes on meanwhile, so camera, control loop and an older lock are not held up. The new lock is taken over only if
it is still a sure one at the end; if the target got lost on the way, the operator is told and an older lock stays."""
import math
import time

from .capture import FrameHistory
from .mavlink_link import DryRunLink

STEP_S = FrameHistory.STEP_S        # work on pictures this far apart
SPEED = 3.0         # the detector looks at each of them while this is so many times faster than real time, otherwise at
                    # fewer: the more looks the surer the lock, but the operator waits for them
LOOK_AT_LEAST = 4   # ... but at every fourth one, or the lock gets lost
FIRST_S = 1.0       # so soon after the picture the model must recognize a drone in the box
MAX_S = 12.0        # give up if the present is not reached by then
WAIT_S = 1.5        # a lock that is not sure when it arrives may become so again, as it does in flight


class _Quiet:
    def log(self, *a, **k):
        pass

    close = log


class CatchUp:
    def __init__(self, rt, first, box):
        """first: the picture the operator drew on; box: in its pixels."""
        self.rt, self.first, self.box = rt, first, box
        self.now = self.looked = first.t_capture
        self.t0, self.arrived, self.pictures, self.looks = time.monotonic(), None, 0, 0
        self.in_box = None                                            # was the first drone recognized in the box? None: none yet
        cfg = {**rt.cfg, "detector": {**rt.cfg["detector"], "enabled": False}}       # no second model is loaded
        self.side = side = type(rt)(cfg, DryRunLink(), _Quiet(), clock=lambda: self.now)
        side.history = FrameHistory(0.2)
        side.detector, side.det_cfg = rt.detector, {**rt.det_cfg, "sync": True}

    @property
    def info(self):
        """For the log: how old the picture was, and what it cost to bring the lock to the present."""
        return {"video_s": round(self.now - self.first.t_capture, 2), "pictures": self.pictures, "looks": self.looks,
                "took_s": round(time.monotonic() - self.t0, 2)}

    def _step(self, frame, look=True):
        self.now, self.last = frame.t_capture, frame.frame_id
        self.pictures += 1
        self.side.history.add(frame)
        self.side._process(frame)
        late = 0.0 if self.arrived else SPEED * (time.monotonic() - self.t0) / (self.now - self.first.t_capture + 0.5) - 1
        every = min(1 + math.ceil(3 * max(late, 0.0)), LOOK_AT_LEAST)
        if look and self.now - self.looked >= every * STEP_S - 1e-3:
            self._look(frame)

    def _look(self, frame):
        side, (x, y, w, h) = self.side, self.side.tracker.last_box
        side._run_detector(frame)
        self.looks += 1
        self.looked = self.now
        if self.in_box is None and side.det_corrections:
            u, v, p, q = side.sight[1]
            self.in_box = abs(u + p / 2 - x - w / 2) < w / 2 + 4 and abs(v + q / 2 - y - h / 2) < h / 2 + 4      # its centre

    def _wrong_box(self):
        """There is no drone in the operator's box, or the model does not know it. In flight a lock that slipped may go to
        the only drone nearby; here that would be one the operator did not choose."""
        if self.side.detector is None or self.in_box:
            return False
        return self.in_box is False or self.now - self.first.t_capture > FIRST_S

    def run(self, wanted=lambda: True):
        """wanted: false as soon as the operator has cleared the target or drawn another box."""
        rt, side, self.last = self.rt, self.side, self.first.frame_id
        side.history.add(self.first)
        ack = side._start(self.first, self.box)
        if not ack["ok"]:
            return ack
        while True:
            here = True
            for frame in rt.history.kept(self.last, self.now, STEP_S):
                if here and not self.looks:
                    self._look(self.first)                            # the box is only a rough one
                here = False
                self._step(frame)
                if self._wrong_box():
                    return {"ok": False, "error": "no_drone_recognized_in_the_box"}
                if side.tracker.lost and self.now - side.sight[0] > side.det_cfg["refind_s"]:
                    return self._lost()
                if time.monotonic() - self.t0 > MAX_S:
                    return {"ok": False, "error": "locking_on_takes_too_long_select_again"}
                if not wanted():
                    break
            with rt.lock:
                if not wanted():
                    return {"ok": False, "error": "selection_replaced"}
                if here and self._sure():                             # only the pictures of the last moment are left
                    for frame in rt.history.kept(self.last, self.now, STEP_S / 4):
                        self._step(frame, look=False)
                    if self._sure():
                        return self._take_over(ack)
            if here:
                self.arrived = self.arrived or time.monotonic()
                if time.monotonic() - self.arrived > WAIT_S:
                    return self._lost()
                time.sleep(0.01)

    def _sure(self):
        """The lock is good, and the last look of the detector showed the target, too."""
        return self.side.shown_box() is not None and self.side._missed == 0

    def _lost(self):
        seen = self.side.det_corrections or self.side.detector is None
        return {"ok": False, "error": "target_lost_since_that_picture_select_again" if seen else "no_drone_recognized_in_the_box"}

    def _take_over(self, ack):
        rt, side = self.rt, self.side
        for name in rt.LOCK:
            setattr(rt, name, getattr(side, name))
        rt._det_t = rt.clock() - (self.now - side._det_t)             # there the time of a picture, here of the clock
        rt.ctrl.reset()
        rt.search.reset()
        rt.sup.on_target_selected(ack["session_id"], ack["target_id"])
        return ack
