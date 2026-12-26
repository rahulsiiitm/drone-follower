"""Measure the automatic search on labelled video: how soon it confirms a drone, how steadily, and what it confirms wrongly.

    python -m tools.eval_search --weights runs/detect/drone_v2/weights/best.pt --video clip.mov --labels clip_refined.txt

Labels are MOT text (Purdue refined_gt). Only labelled frames are scored: in the others it is not known what is in view.
--width shrinks the video first, as a camera set to that width would deliver it. --every 3 is 10 looks per second at 30 fps.
"""
import argparse
import json
import math

import cv2

from app.detection import YoloDetector
from app.search import DroneSearch, settings
from app.types import Frame

from .prepare_purdue_yolo import read_mot


def on_target(box, gt):
    """The box is on this drone. The Purdue labels are loose and sometimes lag behind by more than their own height, so
    near counts: within 1.2 label lengths, not much larger than the label and not a tiny part of it."""
    far = math.dist((box[0] + box[2] / 2, box[1] + box[3] / 2), (gt[0] + gt[2] / 2, gt[1] + gt[3] / 2))
    return far <= 1.2 * max(gt[2:4]) and 1 / 6 <= box[2] / max(gt[2], 1e-6) <= 3


def looks(video, width=None, every=1):
    """Yield (frame index, seconds, picture, scale against the labels)."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("cannot open " + video)
    fps, i = cap.get(cv2.CAP_PROP_FPS) or 30.0, -1
    while cap.grab():
        i += 1
        if i % every:
            continue
        ok, img = cap.retrieve()
        if not ok:
            break
        s = width / img.shape[1] if width else 1.0
        yield i, i / fps, (cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else img), s
    cap.release()


def run(source, detect, truth, search=None):
    """source: looks(...). detect(index, picture) -> detections. truth: {index: [(x, y, w, h), ...]} in label pixels."""
    search = search or DroneSearch()
    r = {"looks": 0, "raw": 0, "raw_false": 0, "held": 0, "false": 0, "false_ids": {}, "first": None, "start": None, "gap": 0.0}
    last = None
    for i, t, img, s in source:
        dets = detect(i, img)
        search.look(img, dets, t)
        if not truth.get(i):
            continue
        gts = [tuple(v * s for v in g) for g in truth[i]]
        hit = lambda b: any(on_target(b, g) for g in gts)
        shown = [k for k in search.confirmed if k.t_seen == t]
        r["start"] = t if r["start"] is None else r["start"]
        last = t if last is None else last
        r["looks"] += 1
        r["raw"] += any(hit(d) for d in dets)
        r["raw_false"] += any(not hit(d) for d in dets)
        good = any(hit(k.box) for k in shown)
        r["held"] += good
        if good:
            r["first"] = t - r["start"] if r["first"] is None else r["first"]
            last = t
        r["gap"] = max(r["gap"], t - last)
        bad = [k for k in shown if not hit(k.box)]
        r["false"] += bool(bad)
        for k in bad:
            r["false_ids"][k.id] = r["false_ids"].get(k.id, 0) + 1
    return r


def line(name, r):
    n = max(r["looks"], 1)
    return "%-14s looks %4d | one look: found %4.0f%% false %4.0f%% | confirmed: first after %s, held %4.0f%%, longest gap %4.1f s | false: %d targets, %4.1f%% of looks" % (
        name, r["looks"], 100 * r["raw"] / n, 100 * r["raw_false"] / n,
        "never " if r["first"] is None else "%4.1f s" % r["first"], 100 * r["held"] / n, r["gap"],
        sum(v >= 3 for v in r["false_ids"].values()), 100 * r["false"] / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--width", type=int, default=None); ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=None); ap.add_argument("--device", default=None)
    ap.add_argument("--json", default=None, help="write the numbers here")
    a = ap.parse_args()
    c = settings()
    det = YoloDetector(a.weights, a.imgsz or c["imgsz"], c["conf"], a.device)
    r = run(looks(a.video, a.width, a.every), lambda i, img: det.detect(Frame(i, 0.0, img)), read_mot(a.labels))
    print(line("result", r))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f)


if __name__ == "__main__":
    main()
