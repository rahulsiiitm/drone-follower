"""Single-target ROI tracker with validity gating. CSRT gives no confidence score, so validity is
derived from geometric plausibility. Identity is NOT re-established automatically after loss."""
import math

import cv2
import numpy as np

from .types import Observation


def _patch(img, box):
    x, y, w, h = [int(round(v)) for v in box]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA)


def _make(kind, csrt=None):
    names = {"csrt": "TrackerCSRT_create", "kcf": "TrackerKCF_create", "mil": "TrackerMIL_create"}
    n = names[kind]
    f = getattr(cv2, n, None) or getattr(getattr(cv2, "legacy", None), n, None)
    if f is None:
        raise RuntimeError("OpenCV build lacks %s (install opencv-contrib-python)" % n)
    if kind == "csrt" and csrt:
        p = cv2.TrackerCSRT_Params()
        for k, v in csrt.items():
            if not hasattr(p, k):
                raise ValueError("unknown tracker.csrt setting: " + k)
            setattr(p, k, v)
        return f(p)
    return f()


def iou(a, b):
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _gray_crop(img, box):
    x, y, w, h = [int(round(v)) for v in box]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)


class Patch:
    """The piece of a picture that shows the target, to be looked up in later pictures. For the fraction of a second
    between two looks of the detector this is more exact than CSRT, which sticks to a passing background, and takes
    a few percent of the time."""
    INNER, MARGIN = 0.3, 3          # part of the box, and px around it. The middle only: between the thin arms of a quad
                                    # there is background, and a larger patch follows that instead
    EDGE = 0.15                     # likeness a place loses at the edge of the area searched: near places count more
    LARGE = 64                      # compare at most this many px each way: more adds time, not accuracy
    SIZE_MIN, SHARP = 24, 96        # px: measure the size of targets at least so long, scaled down to at most so long
    STEP, SIZE_LIKE = 1.02, 0.6     # sizes tried, and how alike the best one must be

    def __init__(self, img, box):
        x, y, w, h = box[:4]
        H, W = img.shape[:2]
        cx, cy, rx, ry = x + w / 2, y + h / 2, self.INNER * w / 2 + self.MARGIN, self.INNER * h / 2 + self.MARGIN
        x0, y0, x1, y1 = int(max(cx - rx, 0)), int(max(cy - ry, 0)), int(min(cx + rx + 1, W)), int(min(cy + ry + 1, H))
        self.scale = min(1.0, self.LARGE / max(x1 - x0, y1 - y0, 1))
        self.w, self.h, self.ox, self.oy, self.pw, self.ph = w, h, cx - x0, cy - y0, x1 - x0, y1 - y0
        self.tpl = self._small(img[y0:y1, x0:x1])
        self.zoom = 1.0                             # size of the target now / size in this picture
        self.k = min(1.0, self.SHARP / max(w, h, 1.0))
        self.shape = max(int(round(w * self.k)), 4), max(int(round(h * self.k)), 4)
        whole = self._cutout(img, cx, cy, [1.0], 0) if max(w, h) >= self.SIZE_MIN else None
        self.whole = whole[0] if whole else None

    def _cutout(self, img, cx, cy, zooms, margin):
        """The box around (cx, cy) in gray, as it looks if the target is `zoom` times as large as in the look, each
        brought to the same size, with some margin."""
        H, W = img.shape[:2]
        tw, th = self.shape[0] + 2 * margin, self.shape[1] + 2 * margin
        rx, ry = tw / self.k * max(zooms) / 2 + 2, th / self.k * max(zooms) / 2 + 2
        x0, y0, x1, y1 = int(max(cx - rx, 0)), int(max(cy - ry, 0)), int(min(cx + rx + 1, W)), int(min(cy + ry + 1, H))
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if self.k < 1.0:
            g = cv2.resize(g, (max(int(round((x1 - x0) * self.k)), 1), max(int(round((y1 - y0) * self.k)), 1)), interpolation=cv2.INTER_AREA)
        u, v = (cx - x0) * g.shape[1] / (x1 - x0), (cy - y0) * g.shape[0] / (y1 - y0)
        return [cv2.warpAffine(g, np.array([[1 / z, 0, tw / 2 - u / z], [0, 1 / z, th / 2 - v / z]]), (tw, th),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for z in zooms]

    def measure(self, img, cx, cy, steps=4):
        """How large is the target at (cx, cy) now? Updates zoom; False if this picture does not tell."""
        if self.whole is None:
            return False
        zooms = [self.zoom * self.STEP ** i for i in range(-steps, steps + 1)]
        views = self._cutout(img, cx, cy, zooms, 3)
        if views is None:
            return False
        s = [float(np.nan_to_num(cv2.matchTemplate(v, self.whole, cv2.TM_CCOEFF_NORMED), nan=-1.0).max()) for v in views]
        i = int(np.argmax(s))
        if s[i] < self.SIZE_LIKE or not 0 < i < len(s) - 1:      # the best at the edge is not a peak: background
            return False
        bend = s[i - 1] - 2 * s[i] + s[i + 1]
        d = float(np.clip(0.5 * (s[i - 1] - s[i + 1]) / bend, -0.5, 0.5)) if bend < -1e-6 else 0.0
        self.zoom = zooms[i] * self.STEP ** d
        return True

    def _small(self, img):
        if self.scale == 1.0 or not img.size:
            return img.copy()
        return cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def find(self, img, cx, cy, radius):
        """(x, y, likeness) of the most similar place within radius px of (cx, cy); near places count more.
        Part of the target may be outside the picture. None if there is nothing to compare."""
        H, W = img.shape[:2]
        x0, y0 = int(cx - self.ox - radius), int(cy - self.oy - radius)
        x1, y1 = x0 + int(2 * radius) + self.pw + 1, y0 + int(2 * radius) + self.ph + 1
        ex, ey = int(0.4 * self.pw), int(0.4 * self.ph)
        x0, y0, x1, y1 = max(x0, -ex), max(y0, -ey), min(x1, W + ex), min(y1, H + ey)
        area = img[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
        if x1 - x0 < self.pw or y1 - y0 < self.ph or not area.size:
            return None
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            area = cv2.copyMakeBorder(area, max(-y0, 0), max(y1 - H, 0), max(-x0, 0), max(x1 - W, 0), cv2.BORDER_REPLICATE)
        area = self._small(area)
        if min(self.tpl.shape[:2]) < 2 or area.shape[0] < self.tpl.shape[0] or area.shape[1] < self.tpl.shape[1]:
            return None
        m = np.nan_to_num(cv2.matchTemplate(area, self.tpl, cv2.TM_CCOEFF_NORMED), nan=-1.0, posinf=-1.0, neginf=-1.0)
        ys, xs = np.ogrid[:m.shape[0], :m.shape[1]]
        px, py = x0 + xs / self.scale + self.ox, y0 + ys / self.scale + self.oy
        i, j = np.unravel_index(np.argmax(m - self.EDGE / radius * np.hypot(px - cx, py - cy)), m.shape)
        return float(px[0, j]), float(py[i, 0]), float(m[i, j])


SCALE_STEP = 1.03
SCALES = [SCALE_STEP ** k for k in range(-5, 6)]   # fine geometric grid; sub-step via parabola fit


class TargetTracker:
    def __init__(self, cfg):
        t = cfg["tracker"]
        self.kind, self.csrt = t["kind"], t.get("csrt")
        self.min_box = t["min_box_px"]              # longest side
        self.min_short = t["min_box_short_px"]
        self.context_min = t["context_min_px"]          # never look at less than this many px each way
        self.refine_min = t["refine_min_px"]
        self.max_area_ratio = t["max_area_ratio"]
        self.max_jump = t["max_jump_frac"]
        self.min_visible = t["min_visible_frac"]
        self.lose_after = t["invalid_frames_to_lose"]
        self.min_ncc = t.get("min_ncc", 0.35)
        self._ref = None
        self._ref_full = None   # full-res gray template for scale refinement
        self._ref_aspect = 1.0
        self._csrt_w = None
        self.scale_refine = t.get("scale_refine", True)
        self.active = False
        self.lost = False
        self.target_id = None
        self.last_box = None
        self.invalid_run = 0
        self._tr = None
        self._patch = None                          # set as soon as a detector shows where the target is
        self._t_last = None                         # time of last_box
        self._new_size = False                      # the detector gave a size that no observation has reported yet
        self.min_like = t["min_likeness"]
        self.speed = t["max_speed"]

    def start(self, img, box, target_id):
        h, w = img.shape[:2]
        x, y, bw, bh = box
        if self._too_small(bw, bh) or x < 0 or y < 0 or x + bw > w or y + bh > h:
            return False
        if not self._seed(img, box):
            return False
        self.active, self.lost, self.target_id = True, False, target_id
        self.last_box, self.invalid_run, self._patch, self._t_last = tuple(float(v) for v in box), 0, None, None
        self._ref = self._look(img, box)
        self._ref_full = _gray_crop(img, box)
        self._ref_w = float(box[2]); self._csrt_w = float(box[2])
        return True

    def _too_small(self, w, h):
        return max(w, h) < self.min_box or min(w, h) < self.min_short

    def _seed(self, img, box):
        """(Re)start CSRT on box, a tiny one with some surroundings. They are taken off again in _tracked_box."""
        x, y, w, h = box
        px, py, pw, ph = self._with_context(img, box)
        self._pad = ((x - px) / pw, (y - py) / ph, w / pw, h / ph)
        self._tr = _make(self.kind, self.csrt)
        return self._tr.init(img, tuple(int(round(v)) for v in (px, py, pw, ph))) is not False

    def _with_context(self, img, box):
        """A tight box around a distant drone is only a few pixels: too little to track or to compare on its own."""
        H, W = img.shape[:2]
        x, y, w, h = box
        pw, ph = max(w, self.context_min), max(h, self.context_min)
        return min(max(x + w / 2 - pw / 2, 0), W - pw), min(max(y + h / 2 - ph / 2, 0), H - ph), pw, ph

    def _look(self, img, box):
        return _patch(img, self._with_context(img, box))

    def _tracked_box(self, b):
        fx, fy, fw, fh = self._pad
        return [b[0] + fx * b[2], b[1] + fy * b[3], fw * b[2], fh * b[3]]

    def stop(self):
        self.active, self.lost, self._tr, self.last_box, self.target_id, self._ref, self._ref_full = False, False, None, None, None, None, None
        self._patch = None

    def give_up(self, box):
        """Nobody confirmed the lock for too long. box: where the target was seen last, to search from there."""
        self.lost, self.last_box, self._patch = True, tuple(float(v) for v in box[:4]), None

    def lead(self, seen, box, now, expected=None, first=False):
        """The detector saw the target in `box` of the earlier frame `seen`. Look this piece of picture up in the frame
        `now` and follow it from there; CSRT is not used any more. expected: the centre according to the lock, if the
        lock was right in `seen`. first: the operator's box was only a rough one, so the reference look starts anew.
        False, and nothing changes, if there is nothing like it in the current picture."""
        x, y, w, h = [float(v) for v in box[:4]]
        if not self.active or self._too_small(w, h):
            return False
        patch = Patch(seen.img, box)
        at = self._find(patch, now.img, expected, 0.0) if expected is not None else None
        if at is None or at[2] < 0.7 or not at[3]:
            # Also from the place where the detector saw it. This does not depend on the path of the lock since then,
            # so that an error of the lock does not live on in the next one.
            own = self._find(patch, now.img, (x + w / 2, y + h / 2), now.t_capture - seen.t_capture)
            if at is None or (own is not None and (own[2] > at[2] - 0.1 or not at[3])):
                at = own
        if at is None:
            return False
        look = self._look(seen.img, box[:4])
        if look is not None:
            self._ref = look if first or self._ref is None else cv2.addWeighted(self._ref, 0.8, look, 0.2, 0)
        patch.measure(now.img, at[0], at[1], 8)      # the look is a few frames old: the target may be larger by now
        w, h = w * patch.zoom, h * patch.zoom
        self._patch, self.last_box, self._t_last = patch, (at[0] - w / 2, at[1] - h / 2, w, h), now.t_capture
        self._new_size = True
        self.invalid_run, self.lost = 0, False
        return True

    def _find(self, patch, img, centre, dt):
        """(x, y, likeness, sure): where the patch is in img, dt seconds after the target was at centre. Not sure: the
        best place is neither very alike nor near. Then the target is more often still at the centre, which is the
        answer. None: nothing there looks like it."""
        reach = lambda s: self.speed * img.shape[1] * min(max(s, 1 / 30), 1 / 8)          # px the target can move in s seconds
        at = patch.find(img, *centre, reach(dt))
        if at is None or at[2] < 0.7:                # not very alike: did the camera jerk?
            far = patch.find(img, *centre, reach(1))
            if far is not None and far[2] > (at[2] if at else 0.0) + 0.2:
                at = far
        if at is None or at[2] < self.min_like:
            return None
        if at[2] < 0.6 and math.dist(at[:2], centre) > max(0.25 * max(patch.w, patch.h), 0.02 * img.shape[1]):
            return centre[0], centre[1], at[2], False
        return at[0], at[1], at[2], True

    def appearance_ncc(self, img, box):
        cur, ref = self._look(img, box), self._ref
        if cur is None or ref is None:
            return -1.0
        return float(cv2.matchTemplate(cur, ref, cv2.TM_CCOEFF_NORMED)[0, 0])

    def _refine(self, img, box):
        """CSRT keeps a (nearly) fixed box size, which freezes size-based range. Re-estimate size by
        multi-scale template matching around the CSRT centre, then re-init CSRT if size drifted."""
        if self._ref_full is None:
            return box
        x, y, w, h = box
        H, W = img.shape[:2]
        cx, cy = x + w / 2, y + h / 2
        rh, rw = self._ref_full.shape[:2]
        scores, locs = [], []
        for sc in SCALES:
            tw, th = int(round(w * sc)), int(round(w * sc * rh / rw))
            ok = 8 <= tw <= W and 4 <= th <= H
            if ok:
                tpl = cv2.resize(self._ref_full, (tw, th), interpolation=cv2.INTER_AREA)
                pad = int(0.25 * tw) + 2
                x0, y0 = int(max(0, cx - tw / 2 - pad)), int(max(0, cy - th / 2 - pad))
                x1, y1 = int(min(W, cx + tw / 2 + pad)), int(min(H, cy + th / 2 + pad))
                reg = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                ok = reg.shape[0] >= th and reg.shape[1] >= tw
            if not ok:
                scores.append(-2.0); locs.append((cx, cy)); continue
            res = cv2.matchTemplate(reg, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            scores.append(float(mv)); locs.append((x0 + ml[0] + tw / 2, y0 + ml[1] + th / 2))
        i = int(np.argmax(scores))
        score, (bx, by) = scores[i], locs[i]
        if score < 0.45:
            return box  # no reliable scale evidence; keep CSRT box
        d = 0.0
        if 0 < i < len(SCALES) - 1 and scores[i - 1] > -1 and scores[i + 1] > -1:
            den = scores[i - 1] - 2 * scores[i] + scores[i + 1]
            if den < -1e-6:
                d = float(np.clip(0.5 * (scores[i - 1] - scores[i + 1]) / den, -0.5, 0.5))
        sc = SCALES[i] * SCALE_STEP ** d
        nw = w * sc
        nh = nw * rh / rw
        nx, ny = 0.5 * (cx + bx), 0.5 * (cy + by)
        new = (nx - nw / 2, ny - nh / 2, nw, nh)
        if abs(math.log(nw / self._csrt_w)) > 0.12:   # CSRT template size drifted: re-init to the refined box
            if new[0] >= 0 and new[1] >= 0 and new[0] + nw <= W and new[1] + nh <= H and self._seed(img, new):
                self._csrt_w = nw
        if score > 0.8:   # slowly adapt the full-res reference to attitude/lighting changes
            cur = _gray_crop(img, new)
            if cur is not None:
                cur = cv2.resize(cur, (rw, rh), interpolation=cv2.INTER_AREA)
                self._ref_full = cv2.addWeighted(self._ref_full, 0.95, cur, 0.05, 0)
        return new

    def update(self, frame):
        h, w = frame.img.shape[:2]
        def bad(reason, box=None):
            self.invalid_run += 1
            if self.invalid_run >= self.lose_after:
                self.lost = True
            return Observation(frame.frame_id, frame.t_capture, self.target_id, box, False, reason)
        if not self.active or self.lost:
            return Observation(frame.frame_id, frame.t_capture, self.target_id, None, False, "inactive")
        if self._patch is not None:
            px, py, pw, ph = self.last_box
            at = self._find(self._patch, frame.img, (px + pw / 2, py + ph / 2), frame.t_capture - self._t_last)
            if at is None or not at[3]:
                return bad("appearance_changed")
            sized = self._patch.measure(frame.img, at[0], at[1])
            if sized:
                pw, ph = self._patch.w * self._patch.zoom, self._patch.h * self._patch.zoom
            sized, self._new_size = sized or self._new_size, False
            box = at[0] - pw / 2, at[1] - ph / 2, pw, ph
        else:
            ok, box = self._tr.update(frame.img)
            if not ok:
                return bad("tracker_failed")
            box = self._tracked_box([float(v) for v in box])
            if self.scale_refine and box[2] >= self.refine_min:      # below that only the detector can tell the size
                box = self._refine(frame.img, box)
        x, y, bw, bh = [float(v) for v in box]
        ix0, iy0, ix1, iy1 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
        vis = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0) / max(bw * bh, 1e-6)
        if self._too_small(bw, bh):
            return bad("too_small", (x, y, bw, bh))
        if vis < self.min_visible:
            return bad("mostly_outside", (x, y, bw, bh))
        if self._patch is not None:
            self.invalid_run, self.last_box, self._t_last = 0, (x, y, bw, bh), frame.t_capture
            return Observation(frame.frame_id, frame.t_capture, self.target_id, (x, y, bw, bh), True, sized=sized)
        px, py, pw, ph = self.last_box
        ratio = (bw * bh) / max(pw * ph, 1e-6)
        if ratio > self.max_area_ratio or ratio < 1.0 / self.max_area_ratio:
            return bad("size_jump", (x, y, bw, bh))
        jump = math.hypot((x + bw / 2) - (px + pw / 2), (y + bh / 2) - (py + ph / 2))
        if jump > self.max_jump * max(pw, ph, self.context_min):
            return bad("position_jump", (x, y, bw, bh))
        # Appearance check: CSRT happily follows background after the target vanishes. Compare the
        # box content against a slowly updated reference. Lenient on purpose (attitude changes appearance).
        cur = self._look(frame.img, (x, y, bw, bh))
        if cur is not None and self._ref is not None:
            ncc = float(cv2.matchTemplate(cur, self._ref, cv2.TM_CCOEFF_NORMED)[0, 0])
            if ncc < self.min_ncc:
                return bad("appearance_changed", (x, y, bw, bh))
            if ncc > 0.7:
                self._ref = cv2.addWeighted(self._ref, 0.95, cur, 0.05, 0)
        self.invalid_run = 0
        self.last_box = (x, y, bw, bh)
        return Observation(frame.frame_id, frame.t_capture, self.target_id, (x, y, bw, bh), True)
