"""What the HUD page (web/hud.html) shows: the newest picture and everything drawn on it, in one message, so that the marks sit
on the drone also when the connection is slow. For looking only: nothing in here goes back into the lock or the flight."""
import collections
import json
import math
import statistics
import struct

import cv2
import numpy as np

from .search import BackgroundMotion


class Gap:
    """How the distance to the drone changed since the lock, from its width in the picture alone: 1.5 = half as far away
    again. Needs no calibration and no real size, but a drone that turns looks narrower too."""
    FIRST_S, SMOOTH_S, STEP_S, KEEP_S = 0.5, 0.4, 0.2, 30.0

    def __init__(self):
        self.target, self.t0 = None, None
        self._new(None, None)

    def _new(self, target, t):
        self.target, self.t0, self.t, self.first, self.width, self.rate = target, t, t, [], None, 0.0
        self.past = collections.deque(maxlen=round(self.KEEP_S / self.STEP_S))

    def see(self, t, target, box):
        """box: of the lock in the picture of time t. None: not sure at the moment."""
        if target != self.target:
            self._new(target, t)
        if target is None or box is None or box[2] <= 0:
            return
        if t - self.t0 <= self.FIRST_S or not self.first:
            self.first.append(box[2])
        w, dt = math.log(box[2]), max(t - self.t, 1e-3)
        a = 1 - math.exp(-dt / self.SMOOTH_S)
        if self.width is None or dt > 1.0:                 # after a longer loss the old width says nothing about the speed
            self.width, self.rate = w, 0.0
        else:
            step = a * (w - self.width)
            self.width += step
            self.rate += a * (-step / dt - self.rate)
        self.t = t
        if not self.past or t - self.past[-1][0] >= self.STEP_S:
            self.past.append((t, self.value))

    @property
    def value(self):
        return statistics.median(self.first) / math.exp(self.width) if self.first else None

    def as_dict(self, now):
        if self.target is None:
            return None
        return {"target": self.target, "locked_s": round(now - self.t0, 1), "gap": self.value and round(self.value, 3), "rate": round(self.rate, 3),
                "past": [[round(now - t, 1), round(v, 3)] for t, v in self.past], "keep_s": self.KEEP_S}


class Pace:
    """How many pictures may be on the way to one viewer, and how large. The page answers each one. A long way (a far or weak
    connection) needs several at once; when they start to queue up they would arrive late, so then they get smaller."""
    LEVELS = (1, 0), (0.75, 0), (0.6, -5), (0.5, -10), (0.4, -20), (0.3, -25)       # part of the width, change of the JPEG quality
    LATE_S, LOOK_S = 0.2, 1.0

    def __init__(self, period, now, level=2):
        self.period, self.level = period, level
        self.away = collections.deque()                    # when the pictures left that are not answered yet
        self.trip, self.best, self.late, self.full = None, math.inf, 0.0, 0.0
        self.t_look, self.t_up, self.wait = now, now, 2.0

    def may_send(self, now):
        """Asked whenever a picture is due."""
        way = self.best if self.best < math.inf else 0.0
        ok = len(self.away) < 2 + min(way, 1.0) / self.period
        if not ok:
            self.full = max(self.full, now - self.away[-1] - self.period)
        self._look(now)
        return ok

    def sent(self, now):
        self.away.append(now)

    def answered(self, now):
        if self.away:
            self.trip = now - self.away.popleft()
            self.best = min(self.best, self.trip)
            self.late += 0.2 * (self.trip - self.best - self.late)

    def _look(self, now):
        """Smaller at once if they queue up, larger after a while without that. If larger was too much: longer until the next try."""
        slow = self.late > self.LATE_S or self.full > 2 * self.period
        if now - self.t_look < self.LOOK_S:
            return
        if slow and self.level < len(self.LEVELS) - 1:
            if now - self.t_up < 6:
                self.wait = min(2 * self.wait, 60.0)
            self.level, self.t_look = self.level + 1, now
        elif slow:
            self.t_look = now
        elif self.level > 0 and now - self.t_look >= self.wait:
            self.level, self.t_look, self.t_up = self.level - 1, now, now
        else:
            return                                         # goes on counting the time without a queue
        self.late, self.full = 0.0, 0.0


class HudView:
    """The messages for one viewer: 4 bytes with the length of the JSON, the JSON, the JPEG. Boxes are parts of the picture."""
    TRAIL_S = 2.5

    def __init__(self, rt, width=1280, quality=70):
        self.rt, self.width, self.quality, self.last = rt, width, quality, None
        self.motion, self.trail = BackgroundMotion(320), []           # trail: (time, x, y), carried along with the landscape

    def next(self, level=0, trip=None):
        """None if there is no new picture. level: how small (Pace.LEVELS). trip: seconds to the viewer and back."""
        d = self.rt.hud()
        if d is None or d["frame_id"] == self.last:
            return None
        img, t, box = d.pop("img"), d.pop("t"), d["box"]
        self.last, (h, w), (part, less) = d["frame_id"], img.shape[:2], Pace.LEVELS[level]
        self._trail(img, t, box, w, h)
        width = round(self.width * part)
        if w > width:
            img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        d["trip_s"] = trip and round(trip, 2)
        d["trail"] = [[round(x / w, 4), round(y / h, 4), round(t - s, 2)] for s, x, y in self.trail]
        head = json.dumps(d, separators=(",", ":")).encode()
        jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality + less])[1].tobytes()
        return struct.pack(">I", len(head)) + head + jpg

    def _trail(self, img, t, box, w, h):
        H = self.motion.step(img)
        old = [p for p in self.trail if t - p[0] <= self.TRAIL_S] if H is not None else []     # movement unknown: start anew
        if old:
            q = cv2.perspectiveTransform(np.float64([[p[1:]] for p in old]), H)[:, 0]
            old = [(p[0], float(x), float(y)) for p, (x, y) in zip(old, q)]
        self.trail = old + ([(t, (box[0] + box[2] / 2) * w, (box[1] + box[3] / 2) * h)] if box else [])
