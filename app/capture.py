"""Single capture owner. Frames carry an id and a capture timestamp; a bounded history lets
the browser selection be applied to the exact frame the human saw."""
import collections
import threading
import time

import cv2

from .types import Frame


class FrameHistory:
    def __init__(self, seconds=2.0, max_frames=240):
        self.seconds = seconds
        self._d = collections.deque(maxlen=max_frames)
        self._lock = threading.Lock()

    def add(self, frame):
        with self._lock:
            self._d.append(frame)
            while self._d and frame.t_capture - self._d[0].t_capture > self.seconds:
                self._d.popleft()

    def get(self, frame_id):
        with self._lock:
            for f in self._d:
                if f.frame_id == frame_id:
                    return f
        return None

    def since(self, frame_id):
        with self._lock:
            return [f for f in self._d if f.frame_id > frame_id]

    def latest(self):
        with self._lock:
            return self._d[-1] if self._d else None


class CaptureService:
    """Reads a camera index, device path, video file (replay, paced to file fps) or GStreamer string."""

    def __init__(self, source, on_frame, width=None, height=None, fps=None,
                 realtime_replay=True, clock=time.monotonic):
        self.source, self.on_frame, self.clock = source, on_frame, clock
        self.width, self.height, self.fps = width, height, fps
        self.realtime_replay = realtime_replay
        self._stop = threading.Event()
        self._t = None
        self.next_id = 0
        self.dropped = 0

    def _open(self):
        src = self.source
        if isinstance(src, str) and "!" in src:
            cap = cv2.VideoCapture(src, cv2.CAP_GSTREAMER)
        else:
            cap = cv2.VideoCapture(src)
        if self.width: cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps: cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep camera buffering (latency) small
        return cap

    def start(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join(timeout=2)

    def _run(self):
        cap = self._open()
        is_file = isinstance(self.source, str) and "!" not in self.source
        period = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0) if is_file else 0.0
        while not self._stop.is_set():
            t0 = self.clock()
            ok, img = cap.read()
            if not ok:
                if is_file:
                    break  # replay finished
                time.sleep(0.01)
                continue
            # NOTE: t_capture is stamped at read-return. True exposure time is earlier by the camera
            # pipeline latency, which must be measured (see README, check B) and subtracted via config.
            fr = Frame(self.next_id, self.clock(), img)
            self.next_id += 1
            self.on_frame(fr)
            if is_file and self.realtime_replay:
                dt = period - (self.clock() - t0)
                if dt > 0:
                    time.sleep(dt)
        cap.release()
