"""Camera intrinsics from a checkerboard video/images. Replace the placeholder fx/fy/cx/cy in your config
with the output: size-based range depends directly on fx.

    python -m tools.calibrate_camera --video checker.mp4 --cols 9 --rows 6 --square-mm 25
(cols/rows = INNER corners of the printed board; measure the printed square size with a ruler.)
Record with the SAME camera, resolution and focus you will fly with. 20+ varied angles/distances.
"""
import argparse

import cv2
import numpy as np


def calibrate(frames, cols, rows, square_mm):
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    obj, img, size = [], [], None
    for g in frames:
        size = g.shape[::-1]
        ok, c = cv2.findChessboardCorners(g, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            obj.append(objp); img.append(c)
    if len(obj) < 8:
        raise RuntimeError("only %d usable views; need 8+ (move the board more, keep it fully visible)" % len(obj))
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    return {"views": len(obj), "rms_px": float(rms), "fx": float(K[0, 0]), "fy": float(K[1, 1]),
            "cx": float(K[0, 2]), "cy": float(K[1, 2]), "width": size[0], "height": size[1],
            "dist": dist.ravel().tolist()}


def sample_frames(video, every=10, limit=120):
    cap, i, out = cv2.VideoCapture(video), 0, []
    while len(out) < limit:
        ok, im = cap.read()
        if not ok:
            break
        if i % every == 0:
            out.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        i += 1
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--cols", type=int, required=True)
    ap.add_argument("--rows", type=int, required=True); ap.add_argument("--square-mm", type=float, required=True)
    a = ap.parse_args()
    r = calibrate(sample_frames(a.video), a.cols, a.rows, a.square_mm)
    print("views used: %d   reprojection RMS: %.2f px (under ~1.0 is good)" % (r["views"], r["rms_px"]))
    print("distortion (k1,k2,p1,p2,k3), NOT applied by this software: %s" % [round(v, 4) for v in r["dist"]])
    print("\nPaste into your config:\ncamera: {width: %d, height: %d, fx: %.1f, fy: %.1f, cx: %.1f, cy: %.1f}" % (
        r["width"], r["height"], r["fx"], r["fy"], r["cx"], r["cy"]))
