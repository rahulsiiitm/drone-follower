"""Is everything in place to run on the Jetson? deploy/jetson_setup.sh ends with this check. Run it again after any other
pip install: a package that brings its own OpenCV takes the camera away. --camera also takes pictures for a few seconds.

    .venv/bin/python -m tools.check_jetson [--camera]
"""
import importlib
import os
import sys
import time

import cv2
import numpy

from app.capture import CaptureService, opencv_problems
from app.config import load_config
from app.detection import YoloDetector
from app.search import settings as search_settings
from app.types import Frame

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "configs", "jetson-bench.yaml")
ENOUGH = 10         # looks per second the lock was tested with


def looks_per_second(det, looks=30):
    frame = Frame(0, 0.0, numpy.zeros((480, 640, 3), numpy.uint8))
    for _ in range(3):
        det.detect(frame)                      # the first look takes seconds
    t = time.perf_counter()
    for _ in range(looks):
        det.detect(frame)
    return looks / (time.perf_counter() - t)


def slow_models(cfg):
    """Prints how often per second the networks of this configuration can look at a picture. Returns what is too slow."""
    d, s, bad = cfg["detector"], search_settings(cfg), []
    for job, weights, imgsz, conf in (("lock", d["weights"], d["imgsz"], d["conf"]), ("search", s["weights"], s["imgsz"], s["conf"])):
        if not weights or not os.path.exists(os.path.join(ROOT, weights)):
            print("%s: no engine yet (%s): run tools.export_engines" % (job, weights or "search.weights is not set"))
            continue
        n = looks_per_second(YoloDetector(weights, imgsz, conf, d["device"]))
        print("%s: %s manages %.0f looks per second" % (job, weights, n))
        if job == "lock" and n < ENOUGH:
            bad.append("%s manages only %.1f looks per second, the lock was tested with %d" % (weights, n, ENOUGH))
    return bad


def camera_problems(cfg, seconds=3.0, wait_s=15.0):
    """Does the camera deliver what the configuration says? Asked through the app's own capture."""
    c, came = cfg["camera"], []
    cam = CaptureService(c["source"], lambda f: came.append((f.t_capture, f.img.shape[1::-1])), c["width"], c["height"], c["fps"])
    cam.start()
    try:
        end = time.monotonic() + wait_s
        while not came and time.monotonic() < end:
            time.sleep(0.05)
        if not came:
            return ["no picture from the camera within %.0f s: is the IMX477 plugged in and chosen in "
                    "sudo /opt/nvidia/jetson-io/jetson-io.py (docs/RUNBOOK.md)?" % wait_s]
        time.sleep(seconds)
    finally:
        cam.stop()
    came, bad = came[len(came) // 3:], []              # the first ones come irregularly
    rate = (len(came) - 1) / max(came[-1][0] - came[0][0], 1e-6)
    print("camera: %d x %d, %.0f pictures per second" % (*came[-1][1], rate))
    if came[-1][1] != (c["width"], c["height"]):
        bad.append("the camera delivers %d x %d, the configuration says %d x %d" % (*came[-1][1], c["width"], c["height"]))
    if rate < 0.8 * c["fps"]:
        bad.append("the camera delivers %.0f pictures per second instead of %d" % (rate, c["fps"]))
    return bad


def problems(camera=False):
    print("OpenCV %s in %s, numpy %s" % (cv2.__version__, os.path.dirname(cv2.__file__), numpy.__version__))
    bad = opencv_problems(load_config(BENCH)["camera"]["source"])
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    for name, why in (("torch", "the detector"), ("tensorrt", "the exported detector; it is part of JetPack"),
                      ("ultralytics", "the detector")):
        try:
            print(name, importlib.import_module(name).__version__)
        except Exception as e:
            bad.append("%s does not load (needed for %s): %s" % (name, why, e))
    if "torch" in sys.modules and not sys.modules["torch"].cuda.is_available():
        bad.append("torch does not see the GPU: is it the version in requirements-jetson.txt?")
    if camera and not bad:
        bad = camera_problems(load_config(BENCH))
    return bad or slow_models(load_config(BENCH))


if __name__ == "__main__":
    found = problems("--camera" in sys.argv[1:])
    for p in found:
        print("PROBLEM:", p)
    print("%d problem(s)" % len(found) if found else "all in place")
    sys.exit(1 if found else 0)
