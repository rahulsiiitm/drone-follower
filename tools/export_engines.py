"""Makes the TensorRT engines from models/drone.pt. Runs ON the Jetson: an engine only works on the kind of GPU and with
the TensorRT version it was made with. There is one for the lock and one for the search, because an engine takes one
picture size only. Each has to see the same drones in models/check.jpg as the .pt does, otherwise it is thrown away.
Engines that still fit the model, the picture size and TensorRT are left alone.

    .venv/bin/python -m tools.export_engines
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from multiprocessing import get_context

import cv2

from app.config import load_config
from app.detection import YoloDetector
from app.search import settings as search_settings
from app.tracking import iou
from app.types import Frame

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "configs", "jetson-bench.yaml")
MODEL = os.path.join(ROOT, "models", "drone.pt")
PICTURE = os.path.join(ROOT, "models", "check.jpg")
SURE = 0.5              # drones the one network is so sure about, the other must see too


def wanted(cfg):
    """[(engine, picture size), ...] that this configuration uses."""
    d, s = cfg["detector"], search_settings(cfg)
    sizes = {d["weights"]: d["imgsz"]}
    if s["enabled"] and s["weights"]:
        sizes[s["weights"]] = s["imgsz"]
    return [(os.path.join(ROOT, w), n) for w, n in sizes.items() if w and w.endswith(".engine")]


def made_from(imgsz):
    """What an engine depends on. It is written next to it."""
    import tensorrt
    with open(MODEL, "rb") as f:
        return {"model_sha256": hashlib.sha256(f.read()).hexdigest(), "imgsz": imgsz, "tensorrt": tensorrt.__version__}


def up_to_date(engine, origin):
    try:
        with open(engine + ".json", encoding="utf-8") as f:
            return os.path.exists(engine) and json.load(f) == origin
    except (OSError, ValueError):
        return False


def differences(engine, imgsz, device):
    """What the engine sees differently in the check picture. Half precision may move a box by a pixel, not more."""
    img = cv2.imread(PICTURE)
    if img is None:
        return ["cannot read " + PICTURE]
    a, b = (YoloDetector(w, imgsz, 0.25, device).detect(Frame(0, 0.0, img)) for w in (MODEL, engine))
    if not any(d[4] >= SURE for d in a):
        return ["the model itself sees no drone in " + PICTURE]
    out = []
    for name, these, others in (("misses", a, b), ("adds", b, a)):
        for d in these:
            if d[4] >= SURE and not any(iou(d[:4], q[:4]) >= 0.8 and abs(d[4] - q[4]) <= 0.15 for q in others):
                out.append("the engine %s a drone at x=%.0f y=%.0f, %.0f px wide, confidence %.2f" % (name, d[0], d[1], d[2], d[4]))
    return out


def alone(work, *args):
    """Runs work in a process of its own: only that gives back all the memory, which is scarce on the Jetson."""
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(work, *args).result()


def export(model, imgsz, device):
    from ultralytics import YOLO
    try:                                    # TensorRT 11: ModelOpt makes the half precision
        from modelopt.onnx import autocast
        # It tries the network on a picture, by default with all of its layers in memory at once: over 5 GB for 1280 x 1280.
        autocast.convert_to_mixed_precision = partial(autocast.convert_to_mixed_precision, calibrate_per_node=True)
    except ImportError:                     # TensorRT 10 does it itself
        pass
    return YOLO(model).export(format="engine", quantize=16, imgsz=imgsz, device=device)


def make(engine, imgsz, device):
    with tempfile.TemporaryDirectory(dir=os.path.dirname(engine)) as tmp:       # a broken export must not replace a good engine
        try:
            made = alone(export, shutil.copy(MODEL, tmp), imgsz, device)
            bad = alone(differences, made, imgsz, device)
        except BrokenProcessPool:
            return ["it was killed, most likely because the memory ran out: close other programs and run this again"]
        if not bad:
            os.replace(made, engine)
        return bad


def main():
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    if not os.path.exists(MODEL):
        sys.exit("%s is missing: copy the trained best.pt there" % MODEL)
    cfg, failed = load_config(CONFIG), False
    for engine, imgsz in wanted(cfg):
        name, origin = os.path.relpath(engine, ROOT), made_from(imgsz)
        if up_to_date(engine, origin):
            print("%s is up to date" % name)
            continue
        print("making %s for pictures of %s px, this takes some minutes" % (name, imgsz), flush=True)
        bad = make(engine, imgsz, cfg["detector"]["device"])
        for b in bad:
            print("PROBLEM: %s: %s" % (name, b))
        if bad:
            failed = True
            continue
        with open(engine + ".json", "w", encoding="utf-8") as f:
            json.dump(origin, f)
        print("%s sees what %s sees" % (name, os.path.relpath(MODEL, ROOT)))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
