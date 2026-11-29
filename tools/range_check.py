"""Check size-based range against tape-measured distances (gate C). Works with ANY object of known width:
an A4 sheet (0.297 m long edge) on a stick is fine. Name clips with the true distance: a4_2.0m.mp4, a4_3.5m.mp4

    python -m tools.range_check --clips "recordings/range/*.mp4" --width-m 0.297 --fx 530
A window opens on each clip's first frame: drag a tight box around the object, press ENTER.
The object's long edge must face the camera and be the box width. Reports bias and error per distance.
"""
import argparse
import glob
import re

import cv2
import numpy as np

from app.config import load_config
from app.ranging import KnownSizeRange
from app.tracking import TargetTracker
from app.types import Frame


def range_stats(est_z, true_z):
    e = (np.asarray(est_z) - true_z) / true_z * 100.0
    return {"n": len(e), "median_est_m": round(float(np.median(est_z)), 3), "true_m": true_z,
            "bias_pct": round(float(np.median(e)), 1), "p90_abs_err_pct": round(float(np.percentile(np.abs(e), 90)), 1)}


def run_clip(path, true_z, fx, width_m, roi=None, max_s=8.0):
    cap = cv2.VideoCapture(path)
    ok, img = cap.read()
    if not ok:
        raise RuntimeError("cannot read " + path)
    if roi is None:
        roi = cv2.selectROI("drag a tight box, ENTER to accept", img, False)
        cv2.destroyAllWindows()
    tr = TargetTracker(load_config(None))
    if not tr.start(img, roi, "T"):
        raise RuntimeError("tracker failed to start (box too small or outside the frame)")
    rp, zs, i, fps = KnownSizeRange(fx, width_m), [], 1, cap.get(cv2.CAP_PROP_FPS) or 30.0
    while i < max_s * fps:
        ok, img = cap.read()
        if not ok:
            break
        o = tr.update(Frame(i, i / fps, img))
        if o.valid:
            zs.append(rp.from_width(o.box[2]).z_m)
        i += 1
    return zs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True); ap.add_argument("--width-m", type=float, required=True)
    ap.add_argument("--fx", type=float, required=True)
    a = ap.parse_args()
    allz = []
    for p in sorted(glob.glob(a.clips)):
        m = re.search(r"([\d.]+)m", p.replace("\\", "/").split("/")[-1])
        if not m:
            print("skip (no distance like 3.0m in name):", p); continue
        d = float(m.group(1).rstrip("."))
        zs = run_clip(p, d, a.fx, a.width_m)
        print(p, range_stats(zs, d) if zs else "no valid frames")
        allz += [(z - d) / d * 100 for z in zs]
    if allz:
        print("OVERALL bias %.1f%%  p90 |err| %.1f%%  -> use this to decide the separation margin" % (
            np.median(allz), np.percentile(np.abs(allz), 90)))
