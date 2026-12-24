"""Add training images of drones and birds seen from the air: real cut-outs on real aerial backgrounds.

    python -m tools.paste_targets --data datasets/drone5c --count 1800

The follower looks at a quadcopter from another aircraft, against fields, hills and horizon. The source datasets
hardly show that: quads are filmed from the ground, and the air-to-air videos only show small fixed-wing aircraft.
Cut-outs come only from training images with a plain background; backgrounds are target-free windows of the
training videos. Only the training split is touched, so val and test stay real."""
import argparse
import collections
import csv
import functools
import hashlib
import os
import random
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from tools.build_detector_dataset import empty_window, purdue_frames, purdue_split

SIZES = {0: (12, 120), 1: (10, 200)}     # longest side in px in a 640x480 frame: drone (about 2.5 to 25 m), bird


def cut_out(img, box):
    """BGRA cut-out of the object in box (x0, y0, x1, y1), or None if the background is not plain enough."""
    H, W = img.shape[:2]
    m = 0.15 * max(box[2] - box[0], box[3] - box[1]) + 4
    x0, y0, x1, y1 = int(box[0] - m), int(box[1] - m), int(box[2] + m), int(box[3] + m)
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return None
    c = img[y0:y1, x0:x1]
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(2, int(m * 0.6))
    rim = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    # plain background with at most a smooth gradient: fit a plane per channel
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    A = np.stack([np.ones(h * w, np.float32), xx.ravel() / w, yy.ravel() / h], 1)
    on_rim = np.zeros((h, w), bool)
    on_rim[:b], on_rim[-b:], on_rim[:, :b], on_rim[:, -b:] = True, True, True, True
    fit, *_ = np.linalg.lstsq(A[on_rim.ravel()], lab[on_rim], rcond=None)
    d = np.linalg.norm(lab - (A @ fit).reshape(h, w, 3), axis=2)
    if float(np.percentile(d[on_rim], 95)) > 9 or rim.shape[0] < 20:
        return None
    alpha = np.clip((d - 10) / 14, 0, 1)
    n, ids, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((alpha > 0.4).astype(np.uint8), np.ones((5, 5), np.uint8)), connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    alpha[ids != k] = 0
    ys, xs = np.nonzero(alpha > 0.4)
    if xs.min() < 2 or ys.min() < 2 or xs.max() > w - 3 or ys.max() > h - 3:
        return None
    tw, th = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    fill = len(xs) / (tw * th)
    # the cut-out must agree with the label, otherwise parts are missing (pale bodies, rotors) or extra
    if not (0.1 < fill < 0.85) or tw < 0.85 * (box[2] - box[0]) or th < 0.8 * (box[3] - box[1]):
        return None
    return np.dstack([c, (alpha * 255).astype(np.uint8)])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def paste(bg, cut, side, at, rng):
    """Blend cut into bg (changed in place) with its longest side = side px, top-left at `at`. Returns the box."""
    s = side / max(cut.shape[:2])
    w, h = max(2, round(cut.shape[1] * s)), max(2, round(cut.shape[0] * s))
    a = cut[..., 3:].astype(np.float32) / 255
    small = cv2.resize(np.dstack([cut[..., :3] * a, a]), (w, h), interpolation=cv2.INTER_AREA)        # premultiplied
    soft = rng.uniform(0.3, 0.9)
    small = cv2.GaussianBlur(cv2.copyMakeBorder(small, 2, 2, 2, 2, cv2.BORDER_CONSTANT), (0, 0), soft)
    x, y = at[0] - 2, at[1] - 2
    H, W = bg.shape[:2]
    if x < 0 or y < 0 or x + w + 4 > W or y + h + 4 > H:
        return None
    roi = bg[y:y + h + 4, x:x + w + 4].astype(np.float32)
    light = rng.uniform(0.75, 1.15)
    haze = rng.uniform(0, 0.2)                                       # distance fades a target into its surroundings
    al = small[..., 3:] * (1 - haze)
    bg[y:y + h + 4, x:x + w + 4] = np.clip(roi * (1 - al) + small[..., :3] * light * (1 - haze), 0, 255).astype(np.uint8)
    return x + 2, y + 2, x + 2 + w, y + 2 + h


def _cut_job(data, row):
    cv2.setNumThreads(1)
    img = cv2.imread(os.path.join(data, "images/train", row["name"] + ".jpg"))
    with open(os.path.join(data, "labels/train", row["name"] + ".txt")) as f:
        L = [[float(v) for v in l.split()] for l in f]
    if len(L) != 1:
        return None
    H, W = img.shape[:2]
    c, x, y, w, h = L[0]
    if max(w * W, h * H) < 60 or (w * h) ** 0.5 > 0.7:
        return None
    if img[..., :].mean() < 60:
        return None                                                  # night shots: lights, not a shape
    cut = cut_out(img, ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
    return None if cut is None else (int(c), row["group"], cut)


def _make(data, frames, cuts, k):
    cv2.setNumThreads(1)
    rng = random.Random(1000 + k)
    r = rng.choice(frames)
    img = cv2.imread(r.key)
    win = empty_window(r.boxes, img.shape[1], img.shape[0], rng)
    if win is None:
        return None
    bg = img[win[1]:win[1] + 480, win[0]:win[0] + 640].copy()
    if rng.random() < 0.5:
        bg = bg[:, ::-1].copy()
    plan = [0] * rng.choice((1, 1, 1, 2)) + [1] * rng.choice((0, 0, 1, 1, 2))
    boxes = []
    for c in plan:
        cut = rng.choice(cuts[c])
        if rng.random() < 0.5:
            cut = cut[:, ::-1]
        lo, hi = SIZES[c]
        side = lo * (hi / lo) ** rng.random()
        for _ in range(10):
            at = rng.randint(4, 630), rng.randint(4, 470)
            s = side / max(cut.shape[:2])
            new = (at[0] - 6, at[1] - 6, at[0] + cut.shape[1] * s + 6, at[1] + cut.shape[0] * s + 6)
            if all(new[2] < b[1] or new[0] > b[3] or new[3] < b[2] or new[1] > b[4] for b in boxes):
                b = paste(bg, cut, side, at, rng)
                if b:
                    boxes.append((c, *b))
                    break
    if not boxes:
        return None
    name = "paste_" + hashlib.md5(str(k).encode()).hexdigest()[:12]
    cv2.imwrite(os.path.join(data, "images/train", name + ".jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(80, 95)])
    with open(os.path.join(data, "labels/train", name + ".txt"), "w") as f:
        f.writelines("%d %.6f %.6f %.6f %.6f\n" % (c, (x0 + x1) / 1280, (y0 + y1) / 960, (x1 - x0) / 640, (y1 - y0) / 480) for c, x0, y0, x1, y1 in boxes)
    return ["train", name, "paste", "drone" if any(b[0] == 0 for b in boxes) else "bird", "paste", r.key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--data", default="datasets/drone5c")
    ap.add_argument("--count", type=int, default=1800)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    man = os.path.join(a.data, "manifest.csv")
    with open(man, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if any(r["source"] == "paste" for r in rows):
        raise SystemExit("already done for " + a.data)
    src = [r for r in rows if r["split"] == "train" and r["category"] in ("drone", "bird") and r["source"] in ("seraphim", "mbaod", "aod4")]
    frames = [r for r in purdue_frames(a.root) if purdue_split(r.group) == "train"]
    with ProcessPoolExecutor(a.workers) as ex:
        cuts, per = collections.defaultdict(list), collections.Counter()
        for c in ex.map(functools.partial(_cut_job, a.data), src, chunksize=50):
            if c and per[c[1]] < 4:                                  # a few per video, for variety
                per[c[1]] += 1
                cuts[c[0]].append(c[2])
        cuts = {c: random.Random(0).sample(v, min(len(v), 400)) for c, v in cuts.items()}
        print("cut-outs:", {c: len(v) for c, v in cuts.items()}, "| background frames:", len(frames), flush=True)
        new = [r for r in ex.map(functools.partial(_make, a.data, frames, cuts), range(a.count), chunksize=100) if r]
    with open(man, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(new)
    print("added", len(new), "training images")


if __name__ == "__main__":
    main()
