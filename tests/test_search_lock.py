"""The search connected to the lock: automatic lock, picking a found drone, start-up, detector faults, the page."""
import os
import re
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import load_config
from app.detection import Detector, DetectorWorker
from app.mavlink_link import DryRunLink
from app.recorder import Recorder
from app.runtime import Runtime
from app.types import Frame
from app.web import create_app

W, H, FPS = 640, 480, 30.0
INDEX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "index.html")
GROUND = cv2.GaussianBlur(cv2.resize(np.random.default_rng(5).integers(0, 255, (120, 300, 3), np.uint8), (1800, 720), interpolation=cv2.INTER_CUBIC), (5, 5), 0)


class See(Detector):
    """Answers with what `at(frame_id)` says is visible."""
    def __init__(self, at): self.at, self.calls = at, 0
    def detect(self, frame, window=None):
        self.calls += 1
        out = [d for d in self.at(frame.frame_id)]
        if window is not None:
            x, y, s = window
            out = [d for d in out if x <= d[0] + d[2] / 2 <= x + s and y <= d[1] + d[3] / 2 <= y + s]
        return out


def drone(i, x=200.0, step=2.0, conf=0.8):
    return (x + step * i, 200.0, 70.0, 34.0, conf)


class Rig:
    def __init__(self, at, **search):
        self.t, self.at, self.n = [0.0], at, 0
        cfg = load_config(None, {"mode": "sim", "detector": {"enabled": True, "sync": True}, "search": search})
        self.rt = Runtime(cfg, DryRunLink(), Recorder(None, lambda: self.t[0]), lambda: self.t[0])
        self.lock_det, self.search_det = See(at), See(at)
        self.rt.set_detector(self.lock_det, self.search_det)

    def run(self, frames):
        for _ in range(frames):
            i, self.t[0] = self.n, self.n / FPS
            img = GROUND[100:100 + H, 4 * i:4 * i + W].copy()
            for x, y, w, h, c in self.at(i):
                x, y, w, h = int(x), int(y), int(w), int(h)
                img[y:y + h, x:x + w] = (25, 25, 25)
                img[y + h // 3:y + 2 * h // 3, x + w // 3:x + 2 * w // 3] = (90, 90, 210)
            self.rt.on_frame(Frame(i, self.t[0], img)); self.rt.tick()
            self.n += 1
        return self.rt.status()


def test_one_drone_is_found_and_locked_without_a_box_but_never_followed():
    r = Rig(lambda i: [drone(i)])
    s = r.run(60)
    assert s["state"] == "ready" and s["eye"]["state"] == "locked"
    x, y, w, h = r.rt.tracker.last_box
    tx, ty, tw, th, _ = drone(59)
    assert abs(x + w / 2 - tx - tw / 2) < 8 and abs(y + h / 2 - ty - th / 2) < 8
    assert s["cmd"] is None                                   # no movement of any kind without the Follow command


def test_locked_drone_uses_no_time_for_searching():
    r = Rig(lambda i: [drone(i)])
    r.run(30)
    n = r.search_det.calls
    r.run(20)
    assert r.search_det.calls == n and r.lock_det.calls >= 20


def test_two_drones_are_left_to_the_operator():
    r = Rig(lambda i: [drone(i), drone(i, x=500, step=-1)])
    s = r.run(40)
    assert s["state"] == "preview" and sum(k["confirmed"] for k in s["eye"]["candidates"]) == 2
    right = max(s["eye"]["candidates"], key=lambda k: k["box"][0])
    assert r.rt.pick_target(right["id"], right["t_seen"], "req-1")["ok"]
    r.run(15)
    assert abs(r.rt.tracker.last_box[0] - drone(54, x=500, step=-1)[0]) < 10


def test_ground_patch_is_shown_as_possible_and_not_locked():
    r = Rig(lambda i: [(900 - 4 * i, 150.0, 60.0, 30.0, 0.45)] if 900 - 4 * i < 560 else [])
    s = r.run(200)
    assert s["state"] == "preview" and s["eye"]["candidates"] and not s["eye"]["candidates"][0]["confirmed"]


def test_late_pick_is_refused_if_the_drone_is_gone_or_may_be_another_one():
    r = Rig(lambda i: [drone(i)] if i < 40 else [], auto_lock=False)
    shown = r.run(30)["eye"]["candidates"][0]
    k = r.rt.search.get(shown["id"])
    k.t_sure = shown["t_seen"] + 0.01                         # it was mixed up with something after the human saw it
    assert r.rt.pick_target(shown["id"], shown["t_seen"], "a")["error"] == "drone_may_have_changed_pick_again"
    r.run(30)
    assert r.rt.pick_target(shown["id"], shown["t_seen"], "b")["error"] == "drone_not_in_view_pick_again"
    assert r.rt.pick_target(999, 0.0, "c")["error"] == "drone_not_in_view_pick_again"
    assert r.rt.status()["state"] == "preview"


def test_pick_is_answered_once_per_request():
    r = Rig(lambda i: [drone(i)], auto_lock=False)
    k = r.run(30)["eye"]["candidates"][0]
    assert r.rt.pick_target(k["id"], k["t_seen"], "same") == r.rt.pick_target(k["id"], k["t_seen"], "same")


def test_clear_does_not_lock_on_the_same_drone_again_until_asked():
    r = Rig(lambda i: [drone(i)])
    r.run(30); r.rt.clear_target()
    s = r.run(30)
    assert s["state"] == "preview" and s["eye"]["candidates"][0]["confirmed"] and not s["eye"]["auto_lock"]
    r.rt.set_auto_lock(True)
    assert r.run(10)["eye"]["state"] == "locked"


def test_lost_target_is_not_replaced_by_itself():
    """A drone far from the lost one, more than detector.refind_s later, is shown, and only the operator can choose it."""
    r = Rig(lambda i: [drone(i, x=480)] if i < 40 else [(30.0, 400.0, 130.0, 60.0, 0.9)] if i > 220 else [])
    first = r.run(40)["target_id"]
    s = r.run(240)
    assert s["target_id"] == first and s["eye"]["state"] == "lost"
    k = [k for k in s["eye"]["candidates"] if k["confirmed"]]
    assert len(k) == 1 and r.rt.pick_target(k[0]["id"], k[0]["t_seen"], "again")["ok"]


def test_eye_reports_direction_time_and_uncertainty():
    r = Rig(lambda i: [drone(i, x=400.0, step=1.0)])
    s = r.run(60)["eye"]
    t, cam = s["target"], r.rt.intr
    x, y, w, h, _ = drone(59, x=400.0, step=1.0)
    assert t["azimuth_deg"] == pytest.approx(np.degrees(np.arctan((x + w / 2 - cam.cx) / cam.fx)), abs=1.0)
    assert t["elevation_deg"] > 0                             # above the middle of the picture
    assert t["t_capture"] == pytest.approx(59 / FPS) and 0 < t["sigma_deg"] < 2 and t["azimuth_rate_dps"] > 0
    assert s["calibrated"] is False


def test_search_can_be_switched_off():
    cfg = load_config(None, {"mode": "sim", "detector": {"enabled": True, "sync": True}})
    rt = Runtime(cfg, DryRunLink(), Recorder(None), time.monotonic)
    rt.set_detector(See(lambda i: [drone(i)]))
    rt.on_frame(Frame(0, 0.0, np.zeros((H, W, 3), np.uint8)))
    assert rt.status()["eye"]["state"] == "off" and rt.detector.calls == 0


class Slow(See):
    def __init__(self, at): super().__init__(at); self.go, self.fail = False, False
    def warm(self):
        while not self.go: time.sleep(0.005)
    def detect(self, frame, window=None):
        if self.fail: raise RuntimeError("out of memory")
        return super().detect(frame, window)


def wait(what, s=3.0):
    end = time.monotonic() + s
    while not what() and time.monotonic() < end:
        time.sleep(0.005)
    assert what()


def test_nothing_can_be_picked_until_the_detector_is_warm():
    rt = Runtime(load_config(None, {"mode": "sim", "detector": {"enabled": True}}), DryRunLink(), Recorder(None))
    det = Slow(lambda i: [drone(0)])
    rt.set_detector(det, See(lambda i: []))
    img = GROUND[:H, :W].copy()
    rt.on_frame(Frame(0, rt.clock(), img))
    assert rt.status()["eye"]["state"] == "starting"
    assert rt.select_target(0, (0.3, 0.4, 0.1, 0.1), "one")["error"] == "detector_starting_try_again"
    det.go = True
    wait(lambda: rt.det_worker.ready)
    rt.on_frame(Frame(1, rt.clock(), img))
    assert rt.status()["eye"]["state"] == "searching" and rt.select_target(1, (0.3, 0.4, 0.1, 0.1), "two")["ok"]
    rt.shutdown()


def test_detector_that_fails_once_is_reported_and_goes_on():
    det = Slow(lambda i: [drone(0)]); det.go = det.fail = True
    w = DetectorWorker(det)
    f = Frame(3, 0.0, np.zeros((H, W, 3), np.uint8))
    w.submit(f)
    wait(lambda: w.error is not None)
    assert "out of memory" in w.error and w.poll() is None
    det.fail = False
    w.submit(f)
    wait(lambda: w.looks == 1)
    assert w.error is None and w.poll()[0] == 3
    w.close()


def test_web_pick_and_auto_need_the_active_client():
    r = Rig(lambda i: [drone(i)], auto_lock=False)
    k = r.run(30)["eye"]["candidates"][0]
    c = TestClient(create_app(r.rt, INDEX))
    body = {"request_id": "req-0001", "candidate_id": k["id"], "t_shown": k["t_seen"]}
    assert c.post("/pick", json=body).status_code == 403 and c.post("/auto", json={"on": True}).status_code == 403
    h = {"X-Client-Id": c.post("/hello").json()["client_id"]}
    assert c.post("/auto", json={"on": True}, headers=h).json()["auto_lock"] is True
    assert c.post("/pick", json=body, headers=h).json()["ok"]
    assert c.get("/status").json()["eye"]["target"] is not None      # everything in it can be sent as JSON


def test_page_uses_nothing_that_browsers_offer_on_https_only():
    """The page is opened as http://<drone>:8000 from a laptop. crypto.randomUUID is missing there, and STOP did nothing."""
    page = re.sub(r"//[^\n]*", "", open(INDEX, encoding="utf-8").read())
    assert not re.findall(r"randomUUID|crypto\.subtle|navigator\.(?:clipboard|serviceWorker|mediaDevices|geolocation)", page)


def test_detector_sees_the_full_picture_and_the_lock_a_smaller_copy():
    cfg = load_config(None, {"mode": "sim", "camera": {"width": 1280, "height": 960, "fx": 1000.0, "fy": 1000.0, "cx": 640.0, "cy": 480.0},
                             "detector": {"enabled": True, "sync": True}})
    rt = Runtime(cfg, DryRunLink(), Recorder(None), lambda: 0.0)
    seen = []
    class Look(Detector):
        def detect(self, frame, window=None):
            seen.append((frame.img.shape[1], frame.full.shape[1])); return []
    rt.set_detector(Look(), Look())
    rt.on_frame(Frame(0, 0.0, np.zeros((960, 1280, 3), np.uint8)))
    assert seen == [(640, 1280)]
    kept = rt.history.latest()
    assert kept.img.shape == (480, 640, 3) and kept.full is None
    assert (rt.intr.fx, rt.intr.cx, rt.intr.cy, rt.intr.width, rt.intr.height) == (500.0, 320.0, 240.0, 640, 480)


def lose_and_return(second):
    """Locked with something else in view, then lost for 3 s; it comes back 150 px further and half as large."""
    ground = (370.0, 270.0, 60.0, 30.0)
    at = lambda i: [drone(i), *([(*ground, second)] if second and 30 < i < 60 else [])] if i < 60 else \
        [(470.0, 210.0, 34.0, 17.0, 0.8)] if i > 150 else []
    r = Rig(at)
    first = r.run(60)["target_id"]
    return first, r.run(130)


@pytest.mark.parametrize("second", [None, 0.45])
def test_lone_drone_soon_after_a_loss_is_the_target_again(second):
    """A weak second detection on the ground must not count as another drone: it kept a lost lock lost."""
    first, s = lose_and_return(second)
    assert s["eye"]["state"] == "locked" and s["target_id"] == first and s["state"] != "following"


def test_after_a_real_second_drone_the_operator_chooses():
    first, s = lose_and_return(0.85)
    assert s["eye"]["state"] == "lost" and any(k["confirmed"] for k in s["eye"]["candidates"])


def test_lock_does_not_grow_onto_a_tree_behind_the_drone():
    """The model drew one box around the drone and a bare tree: 1.8 times as wide, 4 times as high."""
    tree = lambda i: (drone(i)[0] - 20, 200.0, 126.0, 130.0, 0.5)
    r = Rig(lambda i: [drone(i)] if i < 40 or i > 60 else [tree(i)])
    r.run(40)
    for _ in range(35):
        s = r.run(1)
        if r.rt.shown_box():
            assert r.rt.shown_box()[3] < 60
    assert s["eye"]["state"] == "locked"
