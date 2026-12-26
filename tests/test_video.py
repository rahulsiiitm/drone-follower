"""The recording of a run: complete, still readable after a power cut, and never in the way of the tracker."""
import collections
import os
import time

import cv2
import numpy as np

from app import recorder
from app.config import load_config
from app.mavlink_link import DryRunLink
from app.recorder import Recorder, VideoRecorder
from app.runtime import Runtime
from app.types import Frame

Usage = collections.namedtuple("Usage", "total used free")


def frame(i):
    img = np.full((480, 640, 3), 40, np.uint8)
    img[100:300, 100:300] = 60 + 8 * i            # its brightness tells which one it is
    return Frame(100 + i, 5.0 + i / 30, img)


def read(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, img = cap.read()
        if not ok:
            return out
        out.append(round((float(img[200, 200].mean()) - 60) / 8))


def feed(video, n):
    for i in range(n):
        video.add(frame(i))
        while video._q.qsize() > 5:               # a camera is slower than this loop
            time.sleep(0.002)


def test_every_picture_is_recorded_with_its_time(tmp_path):
    log = Recorder(None)
    v = VideoRecorder(str(tmp_path / "run.mjpeg"), log, min_free_gb=0)
    feed(v, 20)
    v.close()
    assert read(v.path) == list(range(20))
    rows = [(e["n"], e["frame_id"], round(e["t_capture"], 3)) for e in log.events if e["kind"] == "video"]
    assert rows == [(i + 1, 100 + i, round(5.0 + i / 30, 3)) for i in range(20)]
    assert v.status() == {"file": "run.mjpeg", "frames": 20, "dropped": 0, "stopped": None}


def test_a_power_cut_costs_only_the_end(tmp_path, monkeypatch):
    monkeypatch.setattr(VideoRecorder, "SYNC_S", 0.1)
    log = Recorder(str(tmp_path / "run.jsonl"))
    v = VideoRecorder(str(tmp_path / "run.mjpeg"), log, min_free_gb=0)
    feed(v, 20)
    time.sleep(0.4)
    on_disk = open(v.path, "rb").read()           # nothing was closed
    assert open(tmp_path / "run.jsonl").read().count('"video"') == 20
    cut = tmp_path / "cut.mjpeg"
    cut.write_bytes(on_disk[:int(len(on_disk) * 0.62)])                       # in the middle of a picture
    got = read(cut)
    assert got[:12] == list(range(12))
    assert read(v.path) == list(range(20))
    v.close(); log.close()


def test_a_slow_disk_does_not_hold_up_the_camera(tmp_path, monkeypatch):
    real = cv2.imencode
    monkeypatch.setattr(recorder.cv2, "imencode", lambda *a: (time.sleep(0.1), real(*a))[1])
    v = VideoRecorder(str(tmp_path / "run.mjpeg"), Recorder(None), min_free_gb=0)
    t0 = time.monotonic()
    for i in range(60):
        v.add(frame(i % 20))
    assert time.monotonic() - t0 < 0.5
    v.close()
    assert v.dropped >= 40 and v.frames + v.dropped == 60


def test_a_full_disk_ends_the_recording_and_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(VideoRecorder, "SYNC_S", 0.05)
    free = [50e9]
    monkeypatch.setattr(recorder.shutil, "disk_usage", lambda p: Usage(1e11, 0, free[0]))
    log = Recorder(None)
    rt = Runtime(load_config(None), DryRunLink(), log)
    rt.video = VideoRecorder(str(tmp_path / "run.mjpeg"), log, min_free_gb=2)
    rt.on_frame(frame(0))
    time.sleep(0.2)
    assert rt.status()["video"]["stopped"] is None and rt.status()["video"]["frames"] == 1
    free[0] = 1e9
    time.sleep(0.3)
    rt.on_frame(frame(1))
    assert rt.status()["video"]["stopped"] == "disk nearly full" and rt.status()["frame_id"] == 101
    assert any(e["kind"] == "fault" for e in log.events)
    rt.shutdown()
