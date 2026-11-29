"""Train a small YOLOv8 drone detector. Run this on a machine with a GPU (your RTX 3050 laptop), NOT on the
Jetson. Needs:  pip install ultralytics   (plus a CUDA build of torch, see https://pytorch.org)

    python -m tools.train_detector --data datasets/purdue_yolo/drone.yaml --epochs 60
Then copy runs/detect/drone/weights/best.pt to the Jetson and export TensorRT there:
    yolo export model=best.pt format=engine half=True imgsz=640
(TensorRT engines are device specific: export on the Jetson itself.)
"""
import argparse
import functools
import sys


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8n.pt")   # nano: small enough for real-time on a Jetson Orin Nano
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pin", dest="no_pin", action="store_false",
                    help="keep pinned dataloader memory (default off on Windows: CUDA 'resource already mapped')")
    ap.set_defaults(no_pin=sys.platform == "win32")
    a = ap.parse_args()
    from ultralytics import YOLO
    if a.no_pin:
        _disable_pin_memory()
    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                workers=a.workers, patience=15, project="runs/detect", name="drone", exist_ok=True)
    m = model.val()
    print("val mAP50: %.3f  mAP50-95: %.3f" % (m.box.map50, m.box.map))
    print("weights: runs/detect/drone/weights/best.pt")


if __name__ == "__main__":
    main()
