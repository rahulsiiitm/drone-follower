"""Convert the Purdue UAV-to-UAV videos + MOT labels into a YOLO detection dataset (one class: drone).

Targets in this dataset are tiny (often 20-60 px in 1080p) whereas your follower sees the leader at roughly
60-150 px in a 640x480 frame. So the script writes TWO kinds of training images:
  * full frames (far field), and
  * --zoom crops: a 640x480 window around one drone, scaled so it appears 60-140 px wide (near field,
    real backgrounds, slightly upsampled/blurry because the source pixels are few).
Train/val are split BY CLIP (clip number % 5 == 0 -> val) so near-identical neighbouring frames never leak.

    python -m tools.prepare_purdue_yolo --videos recordings/purdue/Videos \
        --labels recordings/purdue/Video_Annotation-v2/refined_gt --out datasets/purdue_yolo --every 15 --zoom
"""
import argparse
import glob
import os
import random
import re

import cv2


def yolo_line(box, W, H):
    """box = (x, y, w, h) pixels, top-left origin. Returns a YOLO line or None if degenerate/outside."""
    x, y, w, h = box
    x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(W), x + w), min(float(H), y + h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    return "0 %.6f %.6f %.6f %.6f" % ((x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H)


def zoom_window(box, W, H, rng, out_w=640, out_h=480, target=(60, 140)):
    """Window (x, y, w, h) in source pixels that shows `box` about `tw` px wide in an out_w x out_h image."""
    tw = rng.uniform(*target)
    cw = out_w * box[2] / tw
    ch = cw * out_h / out_w
    if cw > W or ch > H or cw < 40:
        return None
    cx = box[0] + box[2] / 2 + rng.uniform(-0.3, 0.3) * cw
    cy = box[1] + box[3] / 2 + rng.uniform(-0.3, 0.3) * ch
    return (min(max(cx - cw / 2, 0), W - cw), min(max(cy - ch / 2, 0), H - ch), cw, ch)


def read_mot(path):
    frames = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) >= 6:
                frames.setdefault(int(float(p[0])) - 1, []).append(tuple(float(v) for v in p[2:6]))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--zoom", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clips", default=None, help="comma list of clip numbers (default: all)")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    want = set(int(c) for c in a.clips.split(",")) if a.clips else None
    counts = {"train": 0, "val": 0}
    for vp in sorted(glob.glob(os.path.join(a.videos, "Clip_*.mov"))):
        n = int(re.search(r"Clip_(\d+)", vp).group(1))
        lp = os.path.join(a.labels, "Clip_%d_refined.txt" % n)
        if (want and n not in want) or not os.path.exists(lp):
            continue
        split = "val" if n % 5 == 0 else "train"
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(a.out, sub, split), exist_ok=True)
        labels, cap, i = read_mot(lp), cv2.VideoCapture(vp), 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % a.every == 0 and labels.get(i):
                H, W = img.shape[:2]
                stem = "clip%02d_f%05d" % (n, i)
                lines = [l for l in (yolo_line(b, W, H) for b in labels[i]) if l]
                if lines:
                    cv2.imwrite(os.path.join(a.out, "images", split, stem + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    open(os.path.join(a.out, "labels", split, stem + ".txt"), "w").write("\n".join(lines) + "\n")
                    counts[split] += 1
                if a.zoom:
                    b = rng.choice(labels[i])
                    win = zoom_window(b, W, H, rng)
                    if win:
                        x, y, w, h = win
                        crop = cv2.resize(img[int(y):int(y + h), int(x):int(x + w)], (640, 480), interpolation=cv2.INTER_CUBIC)
                        sx, sy = 640 / w, 480 / h
                        zl = [yolo_line(((bx - x) * sx, (by - y) * sy, bw * sx, bh * sy), 640, 480) for bx, by, bw, bh in labels[i]]
                        zl = [l for l in zl if l]
                        if zl:
                            cv2.imwrite(os.path.join(a.out, "images", split, stem + "_zoom.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                            open(os.path.join(a.out, "labels", split, stem + "_zoom.txt"), "w").write("\n".join(zl) + "\n")
                            counts[split] += 1
            i += 1
        cap.release()
        print("clip %d -> %s  (running totals %s)" % (n, split, counts), flush=True)
    root = os.path.abspath(a.out).replace("\\", "/")
    with open(os.path.join(a.out, "drone.yaml"), "w") as f:
        f.write("# no path: key, so ultralytics resolves images relative to this file\ntrain: images/train\nval: images/val\nnames:\n  0: drone\n")
    print("done", counts, "->", os.path.join(a.out, "drone.yaml"))


if __name__ == "__main__":
    main()
