"""Optional learned drone detector. Used for (1) correcting the tracker's box (size matters: range comes
from box width), (2) putting the lock back on the target when the tracker slips off it, (3) refusing to trust a track
no detection supports, (4) re-finding the SAME leader after loss.
Detector confidence is not a calibrated flight confidence; decisions use geometry and appearance gates."""
import os
import threading
import time

import numpy as np

from .tracking import iou
from .types import Frame


DRONE_CLASS = 0   # the model also knows birds, aircraft etc.; those must never reach the tracker


class Detector:
    def detect(self, frame, window=None):
        """Return [(x, y, w, h, conf), ...] in pixels of frame.img.
        window = (x, y, side), also in pixels of frame.img: look at this square part only, enlarged to the size the
        network takes. frame.full, if there is one, shows the same with more detail."""
        return []


class NullDetector(Detector):
    pass


class YoloDetector(Detector):
    """Ultralytics YOLO (a .pt, or a TensorRT .engine exported on the Jetson). Imported lazily."""
    _busy = threading.Lock()                   # one per loaded network: it cannot serve two threads at a time

    def __init__(self, weights, imgsz=640, conf=0.35, device=None, share=None):
        """share: another YoloDetector with the same weights, to load them only once."""
        self.weights = weights
        if share is not None:
            self.model, self.imgsz, self.conf, self.device, self._busy = share.model, imgsz, conf, device, share._busy
            return
        self._busy = threading.Lock()
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")     # it would replace OpenCV, and there is no network in flight
        from ultralytics import YOLO  # heavy dependency, only needed on the drone / training machine
        self.model, self.imgsz, self.conf, self.device = YOLO(weights), imgsz, conf, device

    def warm(self):
        """The first look takes seconds (loading, GPU start). Do it before anybody depends on it."""
        self.detect(Frame(-1, 0.0, np.zeros((480, 640, 3), np.uint8)))

    def detect(self, frame, window=None):
        img, left, top = frame.img if frame.full is None else frame.full, 0, 0
        s = img.shape[1] / frame.img.shape[1]
        if window is not None:
            left, top, side = (int(round(v * s)) for v in window)
            img = np.ascontiguousarray(img[top:top + side, left:left + side])     # the network's resize enlarges it
        with self._busy:
            r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                   classes=[DRONE_CLASS], verbose=False)[0]
        out = []
        for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            out.append(((x0 + left) / s, (y0 + top) / s, (x1 - x0) / s, (y1 - y0) / s, c))
        return out


class DetectorWorker:
    """Runs the detector on the newest frame only (never builds a backlog); results carry the frame id so
    the runtime can compare against where the tracker WAS on that frame, then compensate for the delay.
    It warms the detectors up first (`ready`). A look that fails is reported in `error` and the next one is tried: the
    lock then goes without support and is given up, which is safe; a thread that died in silence would not be."""

    def __init__(self, detector, search=None):
        self.det, self.search, self._job, self._res = detector, search, None, None
        self.ready, self.error, self.looks = False, None, 0
        self._cv, self._lock, self._stop = threading.Condition(), threading.Lock(), False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, frame, window=None, search=False):
        """search: a look of the search detector at the whole picture."""
        with self._cv:
            self._job = frame, window, search
            self._cv.notify()

    def poll(self):
        """(frame id, detections, window looked at, was it a search look) or None"""
        with self._lock:
            r, self._res = self._res, None
            return r

    def _run(self):
        for d in (self.det, self.search):
            try:
                getattr(d, "warm", lambda: None)()
            except Exception as e:
                self.error = "%s: %s" % (type(e).__name__, e)
        self.ready = True
        while not self._stop:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait(0.5)
                job, self._job = self._job, None
            if job is None:
                continue
            f, window, search = job
            try:
                dets = (self.search if search else self.det).detect(f, window)
            except Exception as e:
                self.error = "%s: %s" % (type(e).__name__, e)
                time.sleep(0.1)
                continue
            self.error, self.looks = None, self.looks + 1
            with self._lock:
                self._res = (f.frame_id, dets, window, search)

    def close(self):
        self._stop = True


def best_match(dets, box, min_iou):
    best, bi = None, min_iou
    for d in dets:
        v = iou(d[:4], box)
        if v >= bi:
            best, bi = d, v
    return best
