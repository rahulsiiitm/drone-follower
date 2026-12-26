"""Finds drones in the whole picture, without a box drawn by the operator.

One look cannot be trusted. Some background (a patch of dirt road, a bare tree) looks like a drone to the model look
after look, with nearly the confidence of a real one. So a detection starts as "possible" and becomes "confirmed" only by
evidence collected over a second or two: it is seen clearly again and again, or it is seen and moves against the background.
Movement only ever counts in favour: a hovering drone shows none, and must not be thrown out for that.

This module only reports what it sees. It does not lock, and it never causes movement."""
import collections
import itertools
import math

import cv2
import numpy as np

DEFAULTS = {
    "enabled": True,         # look for drones while no target is locked (needs detector.enabled)
    "weights": None,         # a TensorRT .engine has one fixed input size, so the search needs its own; None: detector.weights
    "auto_lock": True,       # lock by itself when exactly one drone is confirmed. A lock never starts following
    "imgsz": 1280,           # network size for the whole picture. 640 misses half of what 1280 finds on the forest clip
    "conf": 0.15,            # low: weak detections are evidence too, and never enough by themselves
    "memory_s": 1.0,         # evidence older than this is forgotten
    "min_looks": 4, "min_s": 0.3,       # never confirm on fewer sightings, or sooner
    "clear": 0.55,           # mean confidence over the memory (a look without it counts 0) that is enough alone
    "steady": 0.5, "steady_s": 2.0,     # or this one, over so long: a hovering drone in front of a forest is not that clear
    "weak": 0.25,            # the same as clear, for a target that also moves against the background
    "keep": 0.12,            # a confirmed target is possible again below this
    "move_s": 0.5,           # movement against the background is measured over this time
    "move_widths": 0.3,      # in target widths; nearer background (parallax) stays below this
    "move_frac": 0.006,      # and at least this part of the picture width: boxes of tiny targets jitter by a pixel or two
    "radius_widths": 1.0, "radius_frac": 0.04,      # the same target in the next look: within the larger of the two
    "drop_s": 1.0,           # not seen for so long: gone
}


def settings(cfg=None):
    own = dict((cfg or {}).get("search") or {})
    unknown = set(own) - set(DEFAULTS)
    if unknown:
        raise ValueError("unknown search settings: %s" % ", ".join(sorted(unknown)))
    return {**DEFAULTS, **own}


class BackgroundMotion:
    """How the background moved from one look to the next, as a homography in native pixels. None: not known (first
    look, plain sky, too much change)."""

    def __init__(self, width=640):
        self.width, self.scale = width, 1.0
        self.reset()

    def reset(self):
        self.prev = self.before = self.H = None

    def _small(self, img):
        small = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA) if self.scale < 1 else img
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def step(self, img):
        self.scale = min(1.0, self.width / img.shape[1])
        self.before, self.prev = self.prev, self._small(img)
        self.H = self._whole(self.before, self.prev)
        if self.H is None:
            return None
        S = np.diag([self.scale, self.scale, 1.0])
        return np.linalg.inv(S) @ self.H @ S

    def near(self, box):
        """What the background right around this box (in the previous look) did in addition to H. One homography cannot fit
        a far horizon and the near ground: there a resting object would seem to move. (0, 0) if nothing can be measured,
        as in plain sky."""
        x, y, w, h = (v * self.scale for v in box)
        cx, cy, r, g = x + w / 2, y + h / 2, max(3 * max(w, h), 30), self.before
        x0, y0, x1, y1 = int(max(cx - r, 0)), int(max(cy - r, 0)), int(min(cx + r, g.shape[1])), int(min(cy + r, g.shape[0]))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return 0.0, 0.0
        mask = np.full((y1 - y0, x1 - x0), 255, np.uint8)
        mx, my = 0.25 * w + 4, 0.25 * h + 4                    # not the target itself
        mask[max(int(y - my) - y0, 0):max(int(y + h + my) - y0, 0), max(int(x - mx) - x0, 0):max(int(x + w + mx) - x0, 0)] = 0
        p = cv2.goodFeaturesToTrack(g[y0:y1, x0:x1], 40, 0.05, 4, mask=mask)
        if p is None or len(p) < 8:
            return 0.0, 0.0
        p = (p + np.float32([x0, y0])).astype(np.float32)
        guess = cv2.perspectiveTransform(p, self.H).astype(np.float32)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(g, self.prev, p, guess.copy(), winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, q, p.copy(), winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(back - p).max(axis=(1, 2)) < 0.7)      # and back again
        if good.sum() < 8:
            return 0.0, 0.0
        d = (q - guess)[good, 0]
        m = np.median(d, axis=0)
        if np.median(np.abs(d - m).max(axis=1)) > 1.5:         # the points do not agree
            return 0.0, 0.0
        return float(m[0] / self.scale), float(m[1] / self.scale)

    @staticmethod
    def _whole(prev, g):
        if prev is None or prev.shape != g.shape:
            return None
        p = cv2.goodFeaturesToTrack(prev, 400, 0.01, 8)
        if p is None or len(p) < 20:
            return None
        q, ok, _ = cv2.calcOpticalFlowPyrLK(prev, g, p, None, winSize=(21, 21), maxLevel=4)
        ok = ok.ravel() == 1
        if ok.sum() < 20:
            return None
        H, inl = cv2.findHomography(p[ok], q[ok], cv2.RANSAC, 2.0)
        if H is None or inl.sum() < max(15, 0.4 * ok.sum()):       # most of the picture must agree that it is background
            return None
        return H


def _carry(H, x, y):
    v = H @ (x, y, 1.0)
    return (v[0] / v[2], v[1] / v[2]) if abs(v[2]) > 1e-9 else (x, y)


class Candidate:
    def __init__(self, cid, t, det, frame_id=None):
        self.id, self.box, self.conf, self.frame_id = cid, tuple(det[:4]), float(det[4]), frame_id
        self.t_first = self.t_seen = t
        self.t_sure = t                                       # since then it was certainly one and the same object
        self.confirmed, self.why = False, ""
        self.looks = collections.deque([(t, self.conf)])      # (time, confidence; 0 when not seen)
        self.long = collections.deque()                       # the same, over steady_s
        self.trail = collections.deque([(t, *self.centre)])   # where it was, carried along with the background
        self.moves = collections.deque()                      # (time, did it move against the background)
        self.vel = (0.0, 0.0)

    @property
    def centre(self):
        x, y, w, h = self.box
        return x + w / 2, y + h / 2

    @property
    def seen(self):
        return sum(c > 0 for _, c in self.looks)

    @property
    def score(self):
        return sum(c for _, c in self.looks) / len(self.looks)

    @property
    def moving(self):
        """Most measurements of the last second say so; one jump of the box is not movement."""
        return len(self.moves) >= 3 and sum(m for _, m in self.moves) > 0.6 * len(self.moves)

    def as_dict(self):
        return {"id": self.id, "box": [round(float(v), 1) for v in self.box], "conf": round(self.conf, 2),
                "score": round(self.score, 2), "confirmed": self.confirmed, "why": self.why,
                "moving": self.moving, "t_seen": self.t_seen}


def _near(a, b, k=1.0):
    """Centres closer than k times the larger width."""
    return math.dist((a[0] + a[2] / 2, a[1] + a[3] / 2), (b[0] + b[2] / 2, b[1] + b[3] / 2)) < k * max(a[2], b[2])


class DroneSearch:
    """Feed it every look (picture and detections of that same picture, in time order); read `candidates`."""

    def __init__(self, cfg=None):
        self.c = settings(cfg)
        self.motion = BackgroundMotion()
        self._ids = itertools.count(1)
        self.reset()

    def reset(self):
        self.motion.reset()
        self.candidates, self.t, self.frame_id = [], None, None          # ids go on: an old id never means a new object

    @property
    def confirmed(self):
        return [k for k in self.candidates if k.confirmed]

    def get(self, cid):
        return next((k for k in self.candidates if k.id == cid), None)

    def look(self, img, dets, t, frame_id=None):
        """dets: [(x, y, w, h, conf), ...] in pixels of img. t: capture time of img. Returns the candidates."""
        if self.t is not None and t <= self.t:
            return self.candidates                             # late or repeated: it cannot add evidence
        gap, self.t, self.frame_id = (0.0 if self.t is None else t - self.t), t, frame_id
        H = self.motion.step(img)
        W, c = img.shape[1], self.c
        for k in self.candidates:
            if H is None:
                k.trail.clear()                                # positions before and after cannot be compared
            elif k.trail:
                (_, x, y), (w, h) = k.trail[-1], k.box[2:]
                dx, dy = self.motion.near((x - w / 2, y - h / 2, w, h))
                k.trail = collections.deque((s, u + dx, v + dy) for s, u, v in ((s, *_carry(H, x, y)) for s, x, y in k.trail))
        for k, d in self._pair(dets, H, gap, W):
            self._sighting(k, d, t, W)
        for k in self.candidates:
            if k.t_seen != t:
                k.looks.append((t, 0.0))
            for q in (k.looks, k.moves, k.trail):
                while q and t - q[0][0] > c["memory_s"]:
                    q.popleft()
            k.long.append(k.looks[-1])
            while t - k.long[0][0] > c["steady_s"]:
                k.long.popleft()
            self._judge(k)
        self.candidates = [k for k in self.candidates if t - k.t_seen <= c["drop_s"]]
        for a, b in itertools.combinations(self.candidates, 2):
            if _near(a.box, b.box, 1.5):                       # so close together they may be mixed up in the next look
                a.t_sure = b.t_sure = t
        return self.candidates

    def _pair(self, dets, H, gap, W):
        """Match detections to known candidates, nearest first; the others become new candidates."""
        c, pairs, dets = self.c, [], self._one_each(dets)
        for i, k in enumerate(self.candidates):
            x, y = k.centre
            spots = [(x + k.vel[0] * gap, y + k.vel[1] * gap)] + ([_carry(H, x, y)] if H is not None else [(x, y)])
            reach = max(c["radius_widths"] * k.box[2], c["radius_frac"] * W)
            for j, d in enumerate(dets):
                far = min(math.dist(s, (d[0] + d[2] / 2, d[1] + d[3] / 2)) for s in spots)
                if far <= reach and 0.4 <= d[2] / max(k.box[2], 1e-6) <= 2.5 and 0.4 <= (d[3] + 0.006 * W) / (k.box[3] + 0.006 * W) <= 2.5:
                    pairs.append((far / reach - (0.5 if k.confirmed else 0.0), i, j, far > 0.6 * reach))
        used_k, used_d, out = set(), set(), []
        for _, i, j, jump in sorted(pairs):
            if i not in used_k and j not in used_d:
                used_k.add(i); used_d.add(j)
                out.append((self.candidates[i], dets[j]))
                if jump:
                    self.candidates[i].t_sure = self.t
        for j, d in enumerate(dets):
            if j not in used_d:
                self.candidates.append(Candidate(next(self._ids), self.t, d, self.frame_id))
        return out

    @staticmethod
    def _one_each(dets):
        """The model sometimes draws two boxes on one drone: keep the surer one."""
        out = []
        for d in sorted(dets, key=lambda q: -q[4]):
            x, y = d[0] + d[2] / 2, d[1] + d[3] / 2
            if not any(q[0] <= x <= q[0] + q[2] and q[1] <= y <= q[1] + q[3] for q in out):
                out.append(d)
        return out

    def _sighting(self, k, d, t, W):
        c, (ox, oy) = self.c, k.centre
        dt = t - k.t_seen
        k.box, k.conf, k.t_seen, k.frame_id = tuple(d[:4]), float(d[4]), t, self.frame_id
        k.looks.append((t, k.conf))
        x, y = k.centre
        if 0 < dt <= 0.5:
            k.vel = tuple(0.5 * v + 0.5 * n for v, n in zip(k.vel, ((x - ox) / dt, (y - oy) / dt)))
        old = [p for p in k.trail if t - p[0] >= 0.8 * c["move_s"]]
        if old:
            far = math.dist(old[-1][1:], (x, y))
            k.moves.append((t, far >= max(c["move_widths"] * k.box[2], c["move_frac"] * W)))
        k.trail.append((t, x, y))

    def _judge(self, k):
        c = self.c
        if k.confirmed:
            if k.score < c["keep"]:
                k.confirmed, k.why = False, ""
        elif k.seen >= c["min_looks"] and self.t - k.t_first >= c["min_s"] - 1e-6:
            if k.score >= c["clear"]:
                k.confirmed, k.why = True, "clear"
            elif k.score >= c["weak"] and k.moving:
                k.confirmed, k.why = True, "moves"
            elif self.t - k.t_first >= c["steady_s"] - 1e-6 and sum(v for _, v in k.long) / len(k.long) >= c["steady"]:
                k.confirmed, k.why = True, "steady"
