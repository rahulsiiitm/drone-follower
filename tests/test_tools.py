import cv2
import numpy as np

from tools.calibrate_camera import calibrate
from tools.range_check import range_stats


def test_range_stats_bias_and_spread():
    s = range_stats([3.3, 3.3, 3.3, 3.6], 3.0)
    assert s["bias_pct"] == 10.0 and s["p90_abs_err_pct"] >= 10.0


def test_calibration_recovers_known_intrinsics():
    cols, rows, sq = 9, 6, 25.0
    K = np.array([[520.0, 0, 320.0], [0, 520.0, 240.0], [0, 0, 1.0]])
    rng, frames = np.random.default_rng(0), []
    pts = np.array([[x * sq, y * sq, 0.0] for y in range(rows) for x in range(cols)], np.float32)
    board = np.full((480, 640), 255, np.uint8)
    for k in range(14):
        rvec = rng.uniform(-0.5, 0.5, 3)
        tvec = np.array([-100 + rng.uniform(-30, 30), -60 + rng.uniform(-20, 20), 500 + rng.uniform(0, 150)])
        # render a checkerboard by projecting its corner grid and filling squares via homography warp
        src = np.float32([[-sq, -sq], [(cols) * sq, -sq], [(cols) * sq, (rows) * sq], [-sq, (rows) * sq]])
        obj = np.hstack([src, np.zeros((4, 1), np.float32)])
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        tex = np.full((int((rows + 1) * 20), int((cols + 1) * 20)), 255, np.uint8)
        for r in range(rows + 1):
            for c in range(cols + 1):
                if (r + c) % 2 == 0:
                    tex[r * 20:(r + 1) * 20, c * 20:(c + 1) * 20] = 0
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [tex.shape[1], 0], [tex.shape[1], tex.shape[0]], [0, tex.shape[0]]]),
                                        proj.reshape(4, 2).astype(np.float32))
        frames.append(cv2.warpPerspective(tex, H, (640, 480), borderValue=255))
    r = calibrate(frames, cols, rows, sq)
    assert abs(r["fx"] - 520.0) / 520.0 < 0.05 and r["rms_px"] < 1.5
