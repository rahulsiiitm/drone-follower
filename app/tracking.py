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

    def start(self, img, box, target_id):
        h, w = img.shape[:2]
        x, y, bw, bh = box
        if self._too_small(bw, bh) or x < 0 or y < 0 or x + bw > w or y + bh > h:
            return False
        if not self._seed(img, box):
            return False
        self.active, self.lost, self.target_id = True, False, target_id
        self.last_box, self.invalid_run = tuple(float(v) for v in box), 0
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

    def reinit(self, img, box, refresh_ref=False):
        """Re-seed CSRT on a corrected box (e.g. from the detector). refresh_ref replaces the identity
        reference with this (tight) box; done once, because the human's first box is usually loose."""
        H, W = img.shape[:2]
        x, y, w, h = [float(v) for v in box]
        if self._too_small(w, h) or x < 0 or y < 0 or x + w > W or y + h > H:
            return False
        self._seed(img, (x, y, w, h))
        self._csrt_w = w
        self.last_box = (x, y, w, h)
        self.invalid_run = 0
        if refresh_ref:
            self._ref = self._look(img, (x, y, w, h))
            self._ref_full = _gray_crop(img, (x, y, w, h))
        else:       # the detector confirms the target, so let the reference follow a change of attitude
            cur = self._look(img, (x, y, w, h))
            if cur is not None and self._ref is not None:
                self._ref = cv2.addWeighted(self._ref, 0.8, cur, 0.2, 0)
        return True

    def appearance_ncc(self, img, box):
        cur, ref = self._look(img, box), self._ref
        if cur is None or ref is None:
            return -1.0
        return float(cv2.matchTemplate(cur, ref, cv2.TM_CCOEFF_NORMED)[0, 0])

    def reacquire(self, img, box, min_ncc):
        """Resume the SAME target after loss, only if its appearance matches the stored reference."""
        if not self.active or self.target_id is None or self.appearance_ncc(img, box) < min_ncc:
            return False
        if not self.reinit(img, box):
            return False
        self.lost = False
        return True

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
