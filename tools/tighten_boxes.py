"""Shrink a loose or shifted label onto the small aircraft it is meant to mark, for the Purdue videos.

    python -m tools.tighten_boxes --root datasets        # extracted/purdue_[0-9]* -> extracted/purdue_tight

The originals are left alone. Zoom crops are copied with corrected labels. From each full frame a 640x480 window
at native resolution is written, because a whole 1920 px frame shrunk to 640 leaves the aircraft about 4 px wide.

The aircraft is found by its contrast against the local background, without using the detector, so the detector
is never trained on its own guesses. Returns None when no single clear object is found: drop that image."""
import argparse
import functools
import glob
import hashlib
import os
import random
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from tools.prepare_purdue_yolo import yolo_line

SIDE = 48           # the label's longest side is scaled to this many pixels before looking for the object
MIN_PEAK = 12       # colour difference (Lab units) the object must reach


def tighten(img, box):
    """img: BGR image. box: (x0, y0, x1, y1) in pixels. Returns the tight box in pixels, or None."""
    H, W = img.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    big = max(bw, bh)
    if big < 2:
        return None
    m = 0.7 * big + 3
    X0, Y0 = max(0, int(box[0] - m)), max(0, int(box[1] - m))
    X1, Y1 = min(W, int(np.ceil(box[2] + m))), min(H, int(np.ceil(box[3] + m)))
    win = img[Y0:Y1, X0:X1]
    f = SIDE / big
    win = cv2.resize(win, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    h, w = win.shape[:2]
    if min(h, w) < 12:
        return None
    lab = cv2.cvtColor(win, cv2.COLOR_BGR2LAB)
    diff = np.abs(lab.astype(np.float32) - cv2.medianBlur(lab, 61).astype(np.float32))
    d = cv2.GaussianBlur((diff * (1.0, 1.5, 1.5)).max(2).astype(np.float32), (0, 0), 1.0)
    mid = float(np.median(d))
    thr = max(8.0, mid + 5 * 1.4826 * float(np.median(np.abs(d - mid))))
    ix0, iy0 = int((box[0] - X0) * f), int((box[1] - Y0) * f)
    inside = d[iy0:iy0 + max(1, int(bh * f)), ix0:ix0 + max(1, int(bw * f))]
    top = float(inside.max()) if inside.size else 0.0
    edges = (X0 > 0, Y0 > 0, X1 < W, Y1 < H)
    # a road or field edge can join up with the aircraft at the low threshold; a clear aircraft still stands out higher up
    for t in (thr, 0.4 * top, 0.6 * top):
        if t < thr:
            continue
        b = _single_object(d, t, ((box[0] + box[2]) / 2 - X0) * f, ((box[1] + box[3]) / 2 - Y0) * f, edges)
        if b is None:
            continue
        out = (X0 + b[0] / f, Y0 + b[1] / f, X0 + b[2] / f, Y0 + b[3] / f)
        long_side = max(out[2] - out[0], out[3] - out[1])
        mx, my = (out[0] + out[2]) / 2, (out[1] + out[3]) / 2
        if not (box[0] <= mx <= box[2] and box[1] <= my <= box[3]) and b[4] < 25:
            continue                                             # outside the old label: only accept something obvious
        if max(2.5, 0.12 * big) <= long_side <= 1.3 * big:
            return tuple(float(v) for v in out)
    return None


def _single_object(d, thr, cx, cy, edges):
    """(x0, y0, x1, y1, peak difference) of the one object that stands out in difference map d near (cx, cy), or None if none or unclear.
    edges: for left, top, right, bottom, whether the picture goes on beyond the search window."""
    h, w = d.shape
    mask = cv2.morphologyEx((d > thr).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, ids, _, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    found = sorted(((float(d[ids == i].sum()) * float(np.exp(-(np.hypot(cen[i][0] - cx, cen[i][1] - cy) / SIDE / 0.6) ** 2)), i)
                    for i in range(1, n)), reverse=True)
    if not found or (len(found) > 1 and found[1][0] > 0.3 * found[0][0]):
        return None                                              # nothing, or two candidates (or two halves)
    own = ids == found[0][1]
    peak = float(d[own].max())
    around = d[cv2.dilate(own.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0]
    if peak < MIN_PEAK or (around.size and peak < 2.5 * float(np.percentile(around, 90))):
        return None                                              # no clearer than the clouds or ground around it
    ys, xs = np.nonzero(own & (d > max(thr, 0.35 * peak)))
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    strength = d[ys, xs]
    for v, lo, side in ((xs, x0, x1 - x0), (ys, y0, y1 - y0)):
        middle = float(np.average(v, weights=strength)) + 0.5
        spread = float(np.sqrt(np.average((v + 0.5 - middle) ** 2, weights=strength)))
        if side > 8 and (abs(middle - lo - side / 2) > 0.2 * side or side > 6 * spread):
            return None                                          # a small object in one corner, plus stray background
    cut = (x0 <= 1, y0 <= 1, x1 >= w - 1, y1 >= h - 1)
    if any(c and e for c, e in zip(cut, edges)) or (any(cut) and peak < 30):
        return None                                              # runs out of the window: background structure
    return x0, y0, x1, y1, peak


def native_window(boxes, W, H, rng, w=640, h=480):
    """Top-left of a w x h window around one box, in which every box is fully inside or fully outside, or None."""
    for _ in range(20):
        b = rng.choice(boxes)
        x = int(min(max(rng.uniform(b[2] - w + 8, b[0] - 8), 0), W - w))
        y = int(min(max(rng.uniform(b[3] - h + 8, b[1] - 8), 0), H - h))
        state = [(x <= c[0] and c[2] <= x + w and y <= c[1] and c[3] <= y + h,
                  c[2] <= x or c[0] >= x + w or c[3] <= y or c[1] >= y + h) for c in boxes]
        if any(i for i, _ in state) and all(i or o for i, o in state):
            return x, y
    return None


def fix_image(out, path):
    """Writes the corrected image and label. Returns what happened."""
    cv2.setNumThreads(1)
    stem = os.path.basename(path)[:-4]
    img = cv2.imread(path)
    H, W = img.shape[:2]
    with open(path.replace("\\", "/").replace("/images/", "/labels/")[:-4] + ".txt") as f:
        rows = [[float(v) for v in l.split()[1:]] for l in f if l.strip()]
    boxes = [tighten(img, ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)) for x, y, w, h in rows]
    if not boxes or None in boxes:
        return "dropped"                                         # an unlabelled aircraft would be left in the image
    if not stem.endswith("_zoom") and W > 640 and H > 480:
        at = native_window(boxes, W, H, random.Random(hashlib.md5(stem.encode()).hexdigest()))
        if at is None:
            return "dropped"
        img = img[at[1]:at[1] + 480, at[0]:at[0] + 640]
        boxes = [(b[0] - at[0], b[1] - at[1], b[2] - at[0], b[3] - at[1]) for b in boxes]
        boxes = [b for b in boxes if b[0] >= 0 and b[1] >= 0 and b[2] <= 640 and b[3] <= 480]
        W, H = 640, 480
    lines = [yolo_line((b[0], b[1], b[2] - b[0], b[3] - b[1]), W, H) for b in boxes]
    if None in lines:
        return "too small"
    cv2.imwrite(os.path.join(out, "images", "all", stem + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with open(os.path.join(out, "labels", "all", stem + ".txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return "fixed"


def main():
    import collections
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = os.path.join(a.root, "extracted", "purdue_tight")
    if os.path.exists(out):
        raise SystemExit("%s already exists" % out)
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(out, sub, "all"))
    paths = sorted(glob.glob(os.path.join(a.root, "extracted/purdue_[0-9]*/images/*/*.jpg")))
    with ProcessPoolExecutor(a.workers) as ex:
        print(len(paths), "images:", dict(collections.Counter(ex.map(functools.partial(fix_image, out), paths, chunksize=20))), "->", out)


if __name__ == "__main__":
    main()
