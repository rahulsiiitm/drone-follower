"""JSONL event/telemetry recorder and the video of a run. Named recorder.py to avoid shadowing the stdlib logging module."""
import dataclasses
import json
import os
import queue
import shutil
import threading
import time

import cv2
import numpy as np


def _clean(o):
    if dataclasses.is_dataclass(o):
        return {k: _clean(v) for k, v in dataclasses.asdict(o).items()}
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


class Recorder:
    def __init__(self, path=None, clock=time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._f = None
        self.events = []  # kept in memory only when no file path (tests / sim)
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self._f = open(path, "a", encoding="utf-8")

    def log(self, kind, **data):
        rec = {"t": self.clock(), "kind": kind, **_clean(data)}
        with self._lock:
            if self._f:
                self._f.write(json.dumps(rec) + "\n")
                if kind in ("transition", "fault", "command_ack"):
                    self._f.flush()
            else:
                self.events.append(rec)

    def to_disk(self):
        """Make what was logged survive a power cut. Waiting for the disk must not block log(): the control loop uses it."""
        with self._lock:
            if not self._f:
                return
            self._f.flush()
            fd = os.dup(self._f.fileno())
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def close(self):
        with self._lock:
            if self._f:
                self._f.close()
                self._f = None


class VideoRecorder:
    """Every picture the app got, without the box, to look at a flight afterwards and to train on. The file is one JPEG
    after another (.mjpeg): many flights end with the battery unplugged, which ruins a normal video file but costs this
    one only the last seconds. The log has a line with number, frame id and time for each picture."""
    SYNC_S = 2.0

    def __init__(self, path, log, quality=90, min_free_gb=2.0):
        self.path, self.log, self.quality, self.min_free = path, log, quality, min_free_gb * 1e9
        self.frames, self.dropped, self.stopped = 0, 0, None        # stopped: why there is no recording any more
        self._q = queue.Queue(maxsize=15)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def add(self, frame):
        """Never waits: with a slow disk the recording misses pictures, the tracker does not."""
        if self.stopped:
            return
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def _run(self):
        try:
            self._check_space()
            with open(self.path, "ab") as f:
                synced = time.monotonic()
                while True:
                    try:
                        frame = self._q.get(timeout=self.SYNC_S)
                        if frame is None:
                            break
                        f.write(cv2.imencode(".jpg", frame.img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1].tobytes())
                        self.frames += 1
                        self.log.log("video", n=self.frames, frame_id=frame.frame_id, t_capture=frame.t_capture)
                    except queue.Empty:
                        pass
                    if time.monotonic() - synced >= self.SYNC_S:
                        self._to_disk(f)
                        self._check_space()
                        synced = time.monotonic()
                self._to_disk(f)
        except Exception as e:                      # whatever it is, the app goes on without a recording
            self.stopped = str(e) or type(e).__name__
            print("video recording stopped:", self.stopped)
            self.log.log("fault", reason="video_recording_stopped", detail=self.stopped)

    def _to_disk(self, f):
        f.flush()
        os.fsync(f.fileno())
        self.log.to_disk()

    def _check_space(self):
        if shutil.disk_usage(os.path.dirname(self.path) or ".").free < self.min_free:
            raise OSError("disk nearly full")       # a full one would stop the log as well

    def status(self):
        return {"file": os.path.basename(self.path), "frames": self.frames, "dropped": self.dropped, "stopped": self.stopped}

    def close(self):
        if self._t.is_alive():
            try:
                self._q.put(None, timeout=2)
            except queue.Full:
                pass
            self._t.join(timeout=5)
