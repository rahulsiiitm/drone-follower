"""Measure a trained detector the way the follower uses it: only "drone" boxes count.

    python -m tools.eval_detector --weights runs/detect/drone/weights/best.pt --split test

Reports, per confidence threshold: drones found, birds / other flyers reported as drones, false drones in
images without any drone. At the chosen threshold: drones found by size, by source and under simulated bad
conditions, and the box width error (range is computed from width). Choose --conf on val, then report test.
The bad conditions are simulated (tools/conditions.py), the same kind used in training: not proof of real weather.
"""
import argparse
import collections
import csv
import json
import os
import random

import numpy as np

SIZES = ((0, 16), (16, 32), (32, 96), (96, 10_000))      # longest side, pixels in a 640 px frame
THRESHOLDS = (0.15, 0.25, 0.35, 0.5, 0.65)


def iou_matrix(a, b):
    """IoU of two (n, 4) arrays of x0, y0, x1, y1."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def match(gt, pred, scale):
    """Greedy, best confidence first. Returns the prediction index per ground-truth box, or -1.
    IoU 0.5, or 0.3 for targets under 16 px, where one pixel changes IoU a lot."""
    out = [-1] * len(gt)
    if len(gt) and len(pred):
        m = iou_matrix(gt, [p[:4] for p in pred])
        need = [0.3 if max(g[2] - g[0], g[3] - g[1]) * scale < 16 else 0.5 for g in gt]
        for j in sorted(range(len(pred)), key=lambda j: -pred[j][4]):
            free = [i for i in range(len(gt)) if out[i] < 0 and m[i, j] >= need[i]]
            if free:
                out[max(free, key=lambda i: m[i, j])] = j
    return out


def score(records, conf):
    """records: dicts with drones / birds / others (boxes), pred (x0, y0, x1, y1, conf), scale, source."""
    c, by_size, by_src, ratio = collections.Counter(), collections.defaultdict(list), collections.defaultdict(list), []
    for r in records:
        pred = [p for p in r["pred"] if p[4] >= conf]
        m = match(r["drones"], pred, r["scale"])
        for g, j in zip(r["drones"], m):
            side = max(g[2] - g[0], g[3] - g[1]) * r["scale"]
            by_size[next(s for s in SIZES if s[0] <= side < s[1])].append(j >= 0)
            by_src[r["source"]].append(j >= 0)
            if j >= 0:
                ratio.append((pred[j][2] - pred[j][0]) / max(g[2] - g[0], 1e-9))
        extra = [p for j, p in enumerate(pred) if j not in m]
        c["drones"] += len(m)
        c["found"] += sum(j >= 0 for j in m)
        c["false"] += len(extra)
        for kind in ("birds", "others"):
            c[kind] += len(r[kind])
            if len(r[kind]) and extra:
                c[kind + "_as_drone"] += int((iou_matrix(r[kind], [p[:4] for p in extra]).max(1) >= 0.3).sum())
        if not r["drones"]:
            c["no_drone_images"] += 1
            c["no_drone_images_false"] += bool(pred)
    div = lambda a, b: a / b if b else None
    return {"conf": conf, "drones": c["drones"], "found": div(c["found"], c["drones"]),
            "precision": div(c["found"], c["found"] + c["false"]),
            "birds": c["birds"], "birds_as_drone": div(c["birds_as_drone"], c["birds"]),
            "others": c["others"], "others_as_drone": div(c["others_as_drone"], c["others"]),
            "no_drone_images": c["no_drone_images"], "false_alarm_images": div(c["no_drone_images_false"], c["no_drone_images"]),
            "found_by_size": {"%d-%d px" % s if s[1] < 9999 else ">%d px" % s[0]: (float(np.mean(v)), len(v)) for s, v in sorted(by_size.items())},
            "found_by_source": {s: (float(np.mean(v)), len(v)) for s, v in sorted(by_src.items())},
            "width_ratio_p10_50_90": [float(v) for v in np.percentile(ratio, [10, 50, 90])] if ratio else None}


def load_truth(root, split, name, w, h):
    out = {"drones": [], "birds": [], "others": []}
    with open(os.path.join(root, "labels", split, name + ".txt")) as f:
        for line in f:
            c, x, y, bw, bh = (float(v) for v in line.split())
            out["drones" if c == 0 else "birds" if c == 1 else "others"].append(
                ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
    return out


def run(model, root, rows, imgsz, device, condition=None, batch=16):
    import cv2
    from tools.conditions import CONDITIONS
    recs = []
    for s in range(0, len(rows), batch):
        part = rows[s:s + batch]
        imgs = [cv2.imread(os.path.join(root, "images", r["split"], r["name"] + ".jpg")) for r in part]
        if condition:            # shrink first, so the effect has the strength the network would see in flight
            imgs = [cv2.resize(i, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if (k := 640 / max(i.shape[:2])) < 1 else i for i in imgs]
            imgs = [CONDITIONS[condition](i, random.Random(r["name"])) for i, r in zip(imgs, part)]
        res = model.predict(imgs, imgsz=imgsz, conf=min(THRESHOLDS), classes=[0], device=device, verbose=False)
        for r, i, p in zip(part, imgs, res):
            h, w = i.shape[:2]
            pred = [(*b, c) for b, c in zip(p.boxes.xyxy.tolist(), p.boxes.conf.tolist())]
            recs.append({**load_truth(root, r["split"], r["name"], w, h), "pred": pred, "scale": 640 / max(h, w), "source": r["source"]})
    return recs


def pct(v):
    return "  n/a" if v is None else "%5.1f%%" % (100 * v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="datasets/drone5c", help="folder made by tools.build_detector_dataset")
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--conf", type=float, default=0.35, help="threshold for the detailed tables (app default 0.35)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0, help="random subset of images (quick check)")
    ap.add_argument("--condition-images", type=int, default=600, help="images per simulated condition, 0 = skip")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    from ultralytics import YOLO
    with open(os.path.join(a.data, "manifest.csv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == a.split]
    rng = random.Random(0)
    rng.shuffle(rows)
    rows = rows[:a.limit] if a.limit else rows
    model = YOLO(a.weights)
    recs = run(model, a.data, rows, a.imgsz, a.device)
    out = {"weights": a.weights, "split": a.split, "images": len(rows), "thresholds": [score(recs, t) for t in THRESHOLDS]}
    print("%s, %d images\n conf  drones found  precision  birds as drone  others as drone  false alarm images" % (a.split, len(rows)))
    for s in out["thresholds"]:
        print(" %.2f  %12s  %9s  %14s  %15s  %18s" % (s["conf"], pct(s["found"]), pct(s["precision"]), pct(s["birds_as_drone"]), pct(s["others_as_drone"]), pct(s["false_alarm_images"])))
    d = out["detail"] = score(recs, a.conf)
    print("\nat conf %.2f (drones %d, birds %d, others %d)" % (a.conf, d["drones"], d["birds"], d["others"]))
    for title in ("found_by_size", "found_by_source"):
        print(title.replace("_", " ") + ":", "  ".join("%s %s (%d)" % (k, pct(v[0]).strip(), v[1]) for k, v in d[title].items()))
    if d["width_ratio_p10_50_90"]:
        print("box width / true width, p10 p50 p90: %.2f %.2f %.2f" % tuple(d["width_ratio_p10_50_90"]))
    if a.condition_images:
        from tools.conditions import CONDITIONS
        sub = rows[:a.condition_images]
        out["conditions"] = {"none": score(recs[:len(sub)], a.conf)}
        for c in CONDITIONS:
            out["conditions"][c] = score(run(model, a.data, sub, a.imgsz, a.device, c), a.conf)
        print("\nsimulated conditions, %d images\n %-12s drones found  birds as drone  false alarm images" % (len(sub), ""))
        for c, s in out["conditions"].items():
            print(" %-12s %12s  %14s  %18s" % (c, pct(s["found"]), pct(s["birds_as_drone"]), pct(s["false_alarm_images"])))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
