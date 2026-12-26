"""Single capture owner. Frames carry an id and a capture timestamp; a bounded history lets
the browser selection be applied to the exact frame the human saw."""
import collections
import re
import threading
import time

import cv2

from .types import Frame


def opencv_problems(source):
    """What the app needs and this OpenCV cannot do. A package that brings its own OpenCV (ultralytics does) can take the
    place of the right one without a word; the camera would then just deliver no pictures."""
    out, repair = [], " It is %s. On the Jetson, deploy/jetson_setup.sh puts the right one back." % cv2.__file__
    if isinstance(source, str) and "!" in source and not re.search(r"GStreamer:\s+YES", cv2.getBuildInformation()):
        out.append("This OpenCV has no GStreamer, so it cannot open the CSI camera." + repair)
    if not any(hasattr(m, "TrackerCSRT_create") for m in (cv2, getattr(cv2, "legacy", None))):
        out.append("This OpenCV has no CSRT tracker (it is in opencv-contrib)." + repair)
    return out


class FrameHistory:
    """The pictures of the last seconds. While the operator draws a box on a frozen picture (hold), that one and some of
    those that follow are kept longer, as JPEG and in the size of the camera."""
    STEP_S = 0.1                               # so far apart: enough to bring a lock from the frozen picture to the present

    def __init__(self, seconds=2.0, max_frames=240, hold_s=20.0):
        self.seconds, self.hold_s = seconds, hold_s
        self._d = collections.deque(maxlen=max_frames)
        self._held = None                      # [(frame id, capture time, JPEG, width of Frame.img, larger than that?)]
        self._until = 0.0                      # capture time up to which they are held
        self._lock = threading.Lock()

    @staticmethod
    def _pack(f, full=None):
        jpeg = cv2.imencode(".jpg", f.img if full is None else full, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
        return f.frame_id, f.t_capture, jpeg, f.img.shape[1], full is not None

    @staticmethod
    def _unpack(h):
        img = cv2.imdecode(h[2], cv2.IMREAD_COLOR)
        if not h[4]:
            return Frame(h[0], h[1], img)
        small = cv2.resize(img, (h[3], round(img.shape[0] * h[3] / img.shape[1])), interpolation=cv2.INTER_AREA)
        return Frame(h[0], h[1], small, img)

    def add(self, frame, full=None):
        """full: the same picture in the size of the camera, if frame is a smaller copy."""
        with self._lock:
            self._d.append(frame)
            while self._d and frame.t_capture - self._d[0].t_capture > self.seconds:
                self._d.popleft()
            if self._held is not None:
                if frame.t_capture > self._until:
                    self._held = None          # nobody confirmed a box
                else:
                    self._keep(frame, full)

    def _keep(self, frame, full=None):
        if not self._held or frame.t_capture - self._held[-1][1] >= self.STEP_S - 1e-3:
            self._held.append(self._pack(frame, full))

    def hold(self, frame_id):
        """Keep this picture, one of the last seconds, and those that follow: until release(), or for hold_s."""
        with self._lock:
            these = [f for f in self._d if f.frame_id >= frame_id]
            self._held = [] if these else None
            for f in these:
                self._keep(f)
            self._until = these[0].t_capture + self.hold_s if these else 0.0

    def hold_on(self, seconds):
        """The held pictures are in use now: keep them for so long from the present."""
        with self._lock:
            if self._d:
                self._until = self._d[-1].t_capture + seconds

    def release(self, frame_id=None):
        """frame_id: only if it is this picture that is held, not a newer one."""
        with self._lock:
            if frame_id is None or (self._held and self._held[0][0] == frame_id):
                self._held = None

    @property
    def holding(self):
        return self._held is not None

    def get(self, frame_id):
        with self._lock:
            for f in self._d:
                if f.frame_id == frame_id:
                    return f
            h = next((h for h in self._held or () if h[0] == frame_id), None)
        return self._unpack(h) if h else None

    def since(self, frame_id):
        with self._lock:
            return [f for f in self._d if f.frame_id > frame_id]

    def kept(self, frame_id, t, step_s=0.0):
        """The pictures after picture frame_id, which was taken at t: held ones and those of the last seconds, oldest first,
        step_s apart. They are unpacked one at a time."""
        with self._lock:
            held = [h for h in self._held or () if h[0] > frame_id]
            detail = {h[0] for h in held if h[4]}                      # only the held copy shows these in full size
            raw = [f for f in self._d if f.frame_id > frame_id and f.frame_id not in detail]
        ids = {f.frame_id for f in raw}
        todo = [(h[0], h[1], h) for h in held if h[0] not in ids] + [(f.frame_id, f.t_capture, f) for f in raw]
        for _, now, q in sorted(todo, key=lambda e: e[0]):
            if now - t >= step_s - 1e-3:
                t = now
                yield q if isinstance(q, Frame) else self._unpack(q)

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
            # The pipeline says it all. Setting anything makes OpenCV stop and start it again, the camera with it.
            return cv2.VideoCapture(src, cv2.CAP_GSTREAMER)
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
