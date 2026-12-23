"""Optional learned drone detector. Used for (1) correcting the tracker's box (size matters: range comes
from box width), (2) refusing to trust a track no detection supports, (3) re-finding the SAME leader after loss.
Detector confidence is not a calibrated flight confidence; decisions use geometry and appearance gates."""
import threading

from .tracking import iou


DRONE_CLASS = 0   # the model also knows birds, aircraft etc.; those must never reach the tracker


class Detector:
    def detect(self, frame):
        """Return [(x, y, w, h, conf), ...] in native pixels."""
        return []


class NullDetector(Detector):
    pass


class YoloDetector(Detector):
    """Ultralytics YOLO (a .pt, or a TensorRT .engine exported on the Jetson). Imported lazily."""

    def __init__(self, weights, imgsz=640, conf=0.25, device=None):
        from ultralytics import YOLO  # heavy dependency, only needed on the drone / training machine
        self.model, self.imgsz, self.conf, self.device = YOLO(weights), imgsz, conf, device

    def detect(self, frame):
        r = self.model.predict(frame.img, imgsz=self.imgsz, conf=self.conf, device=self.device,
                               classes=[DRONE_CLASS], verbose=False)[0]
        out = []
        for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            out.append((x0, y0, x1 - x0, y1 - y0, c))
        return out


class DetectorWorker:
    """Runs the detector on the newest frame only (never builds a backlog); results carry the frame id so
    the runtime can compare against where the tracker WAS on that frame, then compensate for the delay."""

    def __init__(self, detector):
        self.det, self._frame, self._res = detector, None, None
        self._cv, self._lock, self._stop = threading.Condition(), threading.Lock(), False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, frame):
        with self._cv:
            self._frame = frame
            self._cv.notify()

    def poll(self):
        with self._lock:
            r, self._res = self._res, None
            return r

    def _run(self):
        while not self._stop:
            with self._cv:
                while self._frame is None and not self._stop:
                    self._cv.wait(0.5)
                f, self._frame = self._frame, None
            if f is None:
                continue
            dets = self.det.detect(f)
            with self._lock:
                self._res = (f.frame_id, dets)

    def close(self):
        self._stop = True


def best_match(dets, box, min_iou):
    best, bi = None, min_iou
    for d in dets:
        v = iou(d[:4], box)
        if v >= bi:
            best, bi = d, v
    return best
