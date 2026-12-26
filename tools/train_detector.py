"""Train the drone detector. Run this on a machine with a GPU (your RTX 3050 laptop), NOT on the Jetson.
Setup: requirements-train.txt. Dataset: tools/build_detector_dataset.py.

    python -m tools.train_detector --data datasets/drone5c/drone.yaml
    python -m tools.train_detector --resume runs/detect/drone/weights/last.pt     # after an interruption
Then measure it:  python -m tools.eval_detector --weights runs/detect/drone/weights/best.pt
and bring it to the Jetson:  python -m tools.make_jetson_package --weights runs/detect/drone/weights/best.pt
(docs/RUNBOOK.md; the TensorRT engines are made there, they only fit that device).
"""
import argparse
import functools
import os
import sys

from tools.conditions import ConditionAugment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _disable_pin_memory():
    """Windows + CUDA 13: pinned-memory thread in the val loader crashes with cudaErrorAlreadyMapped."""
    import ultralytics.data.build as b
    from ultralytics.models.yolo.detect import train as dt, val as dv
    orig = b.build_dataloader

    @functools.wraps(orig)
    def no_pin(*args, **kw):
        kw["pin_memory"] = False
        return orig(*args, **kw)
    for mod in (b, dt, dv):
        mod.build_dataloader = no_pin


def _use_condition_augment():
    import ultralytics.data.augment as aug
    aug.Albumentations = ConditionAugment


def train_args(a):
    """Settings for a 640x480 camera, a target from a few pixels to full frame, and a 4 GB GPU."""
    return dict(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=a.workers,
                patience=15, fraction=a.fraction, seed=0,
                # an absolute project path: a relative one is nested as runs/detect/runs/detect
                project=os.path.join(ROOT, "runs", "detect"), name=a.name, exist_ok=False,
                hsv_h=0.015, hsv_s=0.6, hsv_v=0.5,       # light and colour
                degrees=0.0,                             # rotation loosens boxes, and range comes from box width
                scale=0.5, translate=0.1, fliplr=0.5, mosaic=1.0, close_mosaic=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/drone5c/drone.yaml")
    ap.add_argument("--model", default="yolo26s.pt", help="small: about 7 ms per frame on a Jetson Orin Nano Super")
    ap.add_argument("--resume", default=None, help="last.pt of an interrupted run; other options are ignored")
    ap.add_argument("--name", default="drone")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of the training set (trial runs)")
    ap.add_argument("--pin", dest="no_pin", action="store_false",
                    help="keep pinned dataloader memory (default off on Windows: CUDA 'resource already mapped')")
    ap.set_defaults(no_pin=sys.platform == "win32")
    a = ap.parse_args()
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")     # never let it install packages (it would break CSRT)
    from ultralytics import YOLO
    if a.no_pin:
        _disable_pin_memory()
    _use_condition_augment()
    if a.resume:
        model = YOLO(a.resume)
        model.train(resume=True)
    else:
        model = YOLO(a.model)
        model.train(**train_args(a))
    best = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")
    print("weights:", best)
    print("next: python -m tools.eval_detector --weights", best)


if __name__ == "__main__":
    main()
