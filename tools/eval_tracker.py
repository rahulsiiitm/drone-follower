"""Evaluate the tracker on labelled footage (image folder or video) against ground-truth boxes.

Labels: CSV/text lines `frame_index,x,y,w,h` in pixels (top-left origin) or, with --center, `frame_index,cx,cy,w,h`.
Frames without a label are tracked but not scored (many public datasets label every Nth frame).

    python -m tools.eval_tracker --video clip.mp4 --labels clip.csv
    python -m tools.eval_tracker --frames path/to/frames --labels labels.csv --center --no-scale-refine

Reports IoU statistics, success rate at IoU>=0.5, how often the tracker declared the target invalid or lost,
and (if --known-width-m is given) nothing about range: public footage has no distance ground truth.
"""
import argparse
import glob
import json
import os

import cv2

from app.config import load_config
from app.tracking import TargetTracker
from app.types import Frame


def iou(a, b):
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def read_labels(path, center=False):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.replace(",", " ").split()
            if len(p) < 5 or not p[0].lstrip("-").isdigit():
                continue
            i, a, b, w, h = int(p[0]), *[float(v) for v in p[1:5]]
            out[i] = (a - w / 2, b - h / 2, w, h) if center else (a, b, w, h)
    return out


def read_labels_mot(path, track_id=None):
    """MOT format: frame(1-based),id,left,top,w,h,conf,... Picks `track_id`, or the longest track.
    Returns {0-based frame: (x, y, w, h)} plus the chosen id."""
    tracks = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 6:
                continue
            fr, tid = int(float(p[0])) - 1, int(float(p[1]))
            tracks.setdefault(tid, {})[fr] = tuple(float(v) for v in p[2:6])
    tid = track_id if track_id is not None else max(tracks, key=lambda k: len(tracks[k]))
    return tracks[tid], tid


def iter_frames(frames_dir=None, video=None, max_frames=None):
    if video:
        cap = cv2.VideoCapture(video)
        i = 0
        while max_frames is None or i < max_frames:
            ok, img = cap.read()
            if not ok:
                break
            yield i, img
            i += 1
    else:
        files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")) + glob.glob(os.path.join(frames_dir, "*.png")))
        for i, p in enumerate(files):
            yield i, cv2.imread(p)


def init_frame(labels, window=30):
    """Protocol: start on the first labelled frame whose box area is within 30% of the median area of the
    first `window` labelled frames. A human would draw a tight box; some datasets' first labels are loose."""
    keys = sorted(labels)[:window]
    areas = sorted(labels[k][2] * labels[k][3] for k in keys)
    med = areas[len(areas) // 2]
    for k in keys:
        if abs(labels[k][2] * labels[k][3] - med) <= 0.3 * med:
            return k
    return keys[0]


def evaluate(frames, labels, fps=30.0, scale_refine=True):
    """frames: iterable of (index, BGR image). Initialises on the FIRST labelled frame."""
    cfg = load_config(None, {"tracker": {"scale_refine": scale_refine}})
    tr = TargetTracker(cfg)
    first = init_frame(labels)
    ious, invalid, scored, started, n_after = [], 0, 0, False, 0
    for i, img in frames:
        if i < first:
            continue
        if not started:
            h, w = img.shape[:2]
            x, y, bw, bh = labels[i]
            if not tr.start(img, (max(x, 0), max(y, 0), min(bw, w - max(x, 0)), min(bh, h - max(y, 0))), "T"):
                raise RuntimeError("tracker failed to start on the first labelled frame (box too small/outside?)")
            started = True
            continue
        obs = tr.update(Frame(i, i / fps, img))
        n_after += 1
        invalid += 0 if obs.valid else 1
        if i in labels:
            scored += 1
            ious.append(iou(obs.box, labels[i]) if obs.box is not None and obs.valid else 0.0)
    ious_sorted = sorted(ious)
    return {
        "scored_frames": scored,
        "mean_iou": round(sum(ious) / len(ious), 3) if ious else None,
        "median_iou": round(ious_sorted[len(ious) // 2], 3) if ious else None,
        "success_iou_0.5": round(sum(v >= 0.5 for v in ious) / len(ious), 3) if ious else None,
        "invalid_frame_fraction": round(invalid / max(n_after, 1), 3),
        "declared_lost": bool(tr.lost),
        "scale_refine": scale_refine,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames"); ap.add_argument("--video"); ap.add_argument("--labels", required=True)
    ap.add_argument("--center", action="store_true", help="labels are cx,cy,w,h instead of x,y,w,h")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--no-scale-refine", action="store_true")
    ap.add_argument("--mot", action="store_true", help="labels are MOT format (frame,id,left,top,w,h,...)")
    ap.add_argument("--track-id", type=int, default=None, help="MOT track to follow (default: longest)")
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()
    if not (a.frames or a.video):
        ap.error("give --frames DIR or --video FILE")
    if a.mot:
        labels, tid = read_labels_mot(a.labels, a.track_id)
    else:
        labels, tid = read_labels(a.labels, a.center), None
    limit = None
    if a.max_frames:
        limit = min(labels) + a.max_frames   # budget counted from the first labelled frame
        labels = {k: v for k, v in labels.items() if k < limit}
    res = evaluate(iter_frames(a.frames, a.video, limit), labels, a.fps, not a.no_scale_refine)
    res.update({"clip": os.path.basename(a.video or a.frames), "track_id": tid})
    print(json.dumps(res))
