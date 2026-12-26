"""A box confirmed seconds after the picture it was drawn on: the lock must arrive on the drone where it is now."""
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import catchup
from app.capture import FrameHistory
from app.config import load_config
from app.mavlink_link import DryRunLink
from app.recorder import Recorder
from app.runtime import Runtime
from app.supervisor import State
from app.types import Frame
from app.web import create_app

FPS, W, H = 30, 640, 480
GROUND = cv2.resize(np.random.default_rng(1).integers(60, 200, (40, 60, 3), np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
DRONE = cv2.resize(np.random.default_rng(2).integers(0, 255, (6, 12), np.uint8), (48, 24), interpolation=cv2.INTER_CUBIC)[..., None].repeat(3, 2)


def drone(i):
    """Flies to and fro across the picture, 60 px per second."""
    x = abs((2 * i + 200) % 1000 - 500) + 40
    return float(x), 200.0 + 40 * np.sin(i / 40), 48.0, 24.0


def picture(i, visible=True):
    img = GROUND.copy()
    if visible:
        x, y, w, h = (int(round(v)) for v in drone(i))
        img[y:y + h, x:x + w] = DRONE
    return img


class Eye:
    """Stands in for the model: sees the drone if it is in the picture and in the window."""
    busy = None

    def detect(self, frame, window=None):
        if self.busy:
            self.busy()
        x, y, w, h = drone(frame.frame_id)
        i, j = int(round(y)), int(round(x))
        if np.abs(frame.img[i:i + 24, j:j + 48].astype(int) - DRONE).mean() > 25:
            return []
        if window and not (window[0] <= x and x + w <= window[0] + window[2] and window[1] <= y and y + h <= window[1] + window[2]):
            return []
        return [(x, y, w, h, 0.9)]


@pytest.fixture(autouse=True)
def short_wait(monkeypatch):
    monkeypatch.setattr(catchup, "WAIT_S", 0.3)


class Rig:
    def __init__(self, gone=lambda i: False, **over):
        self.t, self.i, self.gone, self.log = 0.0, -1, gone, []
        rec = Recorder(None)
        rec.log = lambda kind, **k: self.log.append((kind, k))
        self.rt = Runtime(load_config(None, {"detector": {"enabled": True, "sync": True}, **over}), DryRunLink(), rec, clock=lambda: self.t)
        self.rt.detector = Eye()

    def film(self, seconds):
        for _ in range(round(seconds * FPS)):
            self.i += 1
            self.t = self.i / FPS
            self.rt.on_frame(Frame(self.i, self.t, picture(self.i, not self.gone(self.i))))
            self.rt.tick()

    def confirm(self, frame_id, rid="box-1", box=None):
        x, y, w, h = box or drone(frame_id)
        return self.rt.select_target(frame_id, ((x - 5) / W, (y - 4) / H, (w + 12) / W, (h + 9) / H), rid)      # drawn by hand: loose

    def off(self):
        """px between lock and drone now"""
        (x, y, w, h), (u, v, p, q) = self.rt.shown_box(), drone(self.i)
        return float(np.hypot(x + w / 2 - u - p / 2, y + h / 2 - v - q / 2))


@pytest.mark.parametrize("delay", [0.0, 0.3, 1.0, 3.0, 8.0, 15.0])
def test_box_confirmed_late_locks_on_the_drone_where_it_is_now(delay):
    r = Rig()
    r.film(1)
    f = r.rt.freeze()
    r.film(delay)
    ack = r.confirm(f.frame_id)
    assert ack["ok"] and r.off() < 4 and r.rt.sup.state == State.TRACKING
    assert not r.rt.history.holding                                    # the memory is free again
    r.film(1)
    assert r.off() < 4 and r.rt.sup.state == State.READY and r.rt.sup.session_id == ack["session_id"]


def test_the_control_loop_and_the_camera_go_on_while_the_lock_catches_up():
    r = Rig()
    r.film(1)
    f = r.rt.freeze()
    r.film(4)
    inside, go_on = threading.Event(), threading.Event()
    r.rt.detector.busy = lambda: (inside.set(), go_on.wait(10))
    answer = []
    t = threading.Thread(target=lambda: answer.append(r.confirm(f.frame_id)))
    t.start()
    assert inside.wait(5)
    t0 = time.monotonic()
    r.film(0.5)                                                        # with a lock held up by the model this would hang
    assert time.monotonic() - t0 < 5 and not answer and r.rt.sup.state == State.PREVIEW
    assert r.rt.stop("stop-1")["ok"]
    r.rt.detector.busy = None
    go_on.set()
    t.join(20)
    assert answer[0]["ok"] and r.off() < 4                             # those of the last half second are included


def test_drone_gone_since_the_picture_is_refused_and_the_old_lock_stays():
    r = Rig(gone=lambda i: 90 < i)
    r.film(1)
    first = r.confirm(r.i, "old")
    assert first["ok"]
    f = r.rt.freeze()
    r.film(5)
    lock = r.rt.tracker
    ack = r.confirm(f.frame_id, "new")
    assert ack == {"ok": False, "error": "target_lost_since_that_picture_select_again"}
    assert r.rt.tracker is lock and r.rt.sup.target_id == first["target_id"] and not r.rt.catching_up and not r.rt.history.holding


def test_box_on_the_background_is_refused():
    r = Rig()
    r.film(1)
    f = r.rt.freeze()
    r.film(3)
    assert r.confirm(f.frame_id, box=(500.0, 400.0, 48.0, 24.0))["error"] == "no_drone_recognized_in_the_box"
    assert r.rt.sup.state == State.PREVIEW


def test_lock_does_not_jump_to_a_drone_next_to_the_box():
    """In flight a lock that slipped goes back to the only drone nearby. This box never had a drone in it."""
    r = Rig()
    r.film(1)
    f = r.rt.freeze()
    x, y, w, h = drone(f.frame_id)
    r.film(4)
    ack = r.confirm(f.frame_id, box=(x + 10, y + 60, w, h))
    assert ack == {"ok": False, "error": "no_drone_recognized_in_the_box"} and r.rt.sup.state == State.PREVIEW


@pytest.mark.parametrize("blind_s, ok", [(0.6, True), (2.0, False)])
def test_the_model_must_recognize_the_drone_in_the_box_soon(blind_s, ok):
    r = Rig()
    r.film(1)
    f = r.rt.freeze()
    r.film(5)
    see = r.rt.detector.detect
    r.rt.detector.detect = lambda frame, window=None: [] if frame.t_capture < f.t_capture + blind_s else see(frame, window)
    ack = r.confirm(f.frame_id)
    assert ack["ok"] == ok and (r.off() < 4 if ok else ack["error"] == "no_drone_recognized_in_the_box")
    looks = [k["looks"] for kind, k in r.log if kind == "command_ack"][-1]
    assert ok or looks < 15                                            # and the operator is told at once


@pytest.mark.parametrize("tree_s, ok", [(0.5, True), (3.0, False)])
def test_drone_and_tree_seen_as_one_do_not_start_a_lock(tree_s, ok):
    """The operator draws the box while the drone is in front of a bare tree, and the model takes both for one drone."""
    r = Rig()
    r.film(1)
    f = r.rt.freeze()
    r.film(3)
    see = r.rt.detector.detect

    def both(frame, window=None):
        if frame.t_capture > f.t_capture + tree_s:
            return see(frame, window)
        x, y, w, h = drone(frame.frame_id)
        return [(x - 5, y - 10, w + 10, 3 * h, 0.9)]

    r.rt.detector.detect = both
    ack = r.confirm(f.frame_id)
    assert ack["ok"] == ok
    if ok:
        assert r.off() < 4 and r.rt.shown_box()[3] < 1.3 * 24
    else:
        assert ack["error"] == "no_drone_recognized_in_the_box"


def test_lock_that_is_unsure_on_arrival_gets_a_moment(monkeypatch):
    """The drone is behind a tree when the lock reaches the present, and comes out a little later."""
    monkeypatch.setattr(catchup, "WAIT_S", 5.0)
    r = Rig(gone=lambda i: 135 < i < 160)
    r.film(1)
    f = r.rt.freeze()
    r.film(3.9)                                                        # up to picture 146
    answer = []
    t = threading.Thread(target=lambda: answer.append(r.confirm(f.frame_id)))
    t.start()
    while t.is_alive():
        r.film(1 / FPS)
        time.sleep(1 / FPS)
    assert answer[0]["ok"] and r.i >= 160 and r.off() < 4


def test_picture_that_is_too_old_is_refused():
    r = Rig(selection_max_age_s=3.0)
    r.film(1)
    f = r.rt.freeze()
    r.film(4)
    assert r.confirm(f.frame_id)["error"] == "frame_not_in_history_reselect" and not r.rt.history.holding


@pytest.mark.parametrize("how", ["clear", "newer"])
def test_a_newer_decision_of_the_operator_ends_the_older_one(how):
    r = Rig()
    r.film(1)
    f = r.rt.freeze()
    r.film(4)
    inside, go_on = threading.Event(), threading.Event()
    r.rt.detector.busy = lambda: (inside.set(), go_on.wait(10))
    answers = {}
    a = threading.Thread(target=lambda: answers.update(a=r.confirm(f.frame_id, "a")))
    a.start()
    assert inside.wait(5)
    if how == "clear":
        r.rt.clear_target()
    else:
        b = threading.Thread(target=lambda: answers.update(b=r.confirm(f.frame_id, "b")))
        b.start()
        while r.rt._wanted != "b":
            time.sleep(0.01)
    r.rt.detector.busy = None
    go_on.set()
    a.join(20)
    assert answers["a"] == {"ok": False, "error": "selection_replaced"}
    if how == "clear":
        assert r.rt.sup.state == State.PREVIEW and not r.rt.tracker.active
    else:
        b.join(20)
        assert answers["b"]["ok"] and r.off() < 4 and r.rt.sup.target_id == answers["b"]["target_id"]


def test_the_same_request_twice_gives_one_lock():
    r = Rig()
    r.film(1)
    f = r.rt.freeze()
    r.film(2)
    answers = []
    two = [threading.Thread(target=lambda: answers.append(r.confirm(f.frame_id, "same"))) for _ in range(2)]
    [t.start() for t in two]
    [t.join(20) for t in two]
    assert answers[0]["ok"] and answers[0] == answers[1] and r.rt.sup.session_id == answers[0]["session_id"]
    assert sum(kind == "command_ack" and k["request_id"] == "same" for kind, k in r.log) == 1


def test_choosing_another_target_while_following_stops_following_at_once():
    r = Rig(supervisor={"client_loss_policy": "continue"})
    r.film(1)
    first = r.confirm(r.i, "old")
    r.film(1)
    assert r.rt.follow("go", first["session_id"], first["target_id"])["ok"]
    r.film(0.2)
    assert r.rt.sup.state == State.FOLLOWING
    f = r.rt.freeze()
    r.film(1)
    seen = []
    r.rt.detector.busy = lambda: seen.append((r.rt.sup.state, r.rt.sup.reason))
    assert r.confirm(f.frame_id, "new")["ok"]
    assert seen[0] == (State.HOLD, "new_target_chosen") and r.rt.sup.state == State.TRACKING


def test_a_fault_in_the_model_gives_an_answer():
    r = Rig()
    r.film(1)

    def broken():
        raise RuntimeError("CUDA error")
    f = r.rt.freeze()
    r.film(1)
    r.rt.detector.busy = broken
    ack = r.confirm(f.frame_id)
    assert ack["error"] == "locking_on_failed" and "CUDA error" in ack["detail"] and not r.rt.catching_up


def test_fewer_looks_if_the_model_is_slow():
    """0.12 s for each look: with one look per 0.1 s of film the lock would never arrive."""
    r = Rig()
    r.film(1)
    f = r.rt.freeze()
    r.film(6)
    r.rt.detector.busy = lambda: time.sleep(0.12)
    assert r.confirm(f.frame_id)["ok"] and r.off() < 4
    info = [k for kind, k in r.log if kind == "command_ack"][-1]
    assert info["took_s"] < 4.0 and 6 / 0.4 <= info["looks"] < 30


def test_too_slow_a_computer_gives_up(monkeypatch):
    monkeypatch.setattr(catchup, "MAX_S", 0.2)
    r = Rig()
    r.film(1)
    f = r.rt.freeze()
    r.film(4)
    r.rt.detector.busy = lambda: time.sleep(0.05)
    assert r.confirm(f.frame_id)["error"] == "locking_on_takes_too_long_select_again"


def test_everything_that_makes_up_a_lock_is_taken_over():
    """If this fails after a new attribute of Runtime: does it belong to one lock (then add it to Runtime.LOCK) or not?"""
    other = {"cfg", "link", "rec", "clock", "intr", "rp", "history", "ctrl", "sup", "lock", "last_cmd", "frames_processed",
             "_selections", "_wanted", "_one_select", "catching_up", "video", "_stop", "det_cfg", "detector", "det_worker",
             "search", "search_detector", "auto_lock", "_searched", "_det_t", "gap", "_view"}
    assert set(vars(Rig().rt)) - other == set(Runtime.LOCK)


def frames(n, w=64):
    return [Frame(i, i / 10, np.full((48, w, 3), i, np.uint8)) for i in range(n)]


def test_history_keeps_a_held_picture_and_all_after_it():
    h = FrameHistory(seconds=1.0, hold_s=5.0)
    fs = frames(100)
    for f in fs[:20]:
        h.add(f)
    h.hold(15)
    for f in fs[20:50]:
        h.add(f)
    assert abs(int(h.get(15).img[0, 0, 0]) - 15) <= 2 and h.get(14) is None and h.get(49) is fs[49]
    assert [f.frame_id for f in h.kept(15, 1.5)] == list(range(16, 50))
    assert [f.frame_id for f in h.kept(15, 1.5, 0.5)] == [20, 25, 30, 35, 40, 45]
    for f in fs[50:70]:
        h.add(f)
    assert not h.holding and h.get(15) is None                         # nobody confirmed: the memory is free again
    h.hold(69)
    h.release()
    assert not h.holding


def test_pictures_in_use_are_kept_longer():
    h = FrameHistory(seconds=1.0, hold_s=5.0)
    fs = frames(100)
    h.add(fs[0])
    h.hold(0)
    for f in fs[1:50]:
        h.add(f)
    h.hold_on(3.0)
    for f in fs[50:75]:
        h.add(f)
    assert h.get(1) is not None                                        # the lock may still be on its way through them
    for f in fs[75:85]:
        h.add(f)
    assert not h.holding


def test_only_as_many_pictures_are_held_as_the_lock_needs():
    h = FrameHistory(seconds=1.0)
    img = np.zeros((48, 64, 3), np.uint8)
    for i in range(300):
        h.add(Frame(i, i / 30, img))
        if i == 30:
            h.hold(30)
    assert [q[0] for q in h._held] == list(range(30, 300, 3))
    assert [f.frame_id for f in h.kept(30, 1.0, 0.1)] == list(range(33, 300, 3))
    assert [f.frame_id for f in h.kept(290, 290 / 30)] == list(range(291, 300))


def test_held_pictures_keep_the_detail_of_the_camera():
    h = FrameHistory(seconds=0.5)
    small, full = np.zeros((48, 64, 3), np.uint8), np.zeros((96, 128, 3), np.uint8)
    h.add(Frame(0, 0.0, small))
    h.hold(0)
    for i in range(1, 20):
        h.add(Frame(i, i / 10, small), full)
    got = list(h.kept(0, 0.0))
    assert [f.frame_id for f in got] == list(range(1, 20))
    assert all(f.img.shape == (48, 64, 3) and f.full.shape == (96, 128, 3) for f in got)


def test_page_only_the_client_in_control_keeps_pictures():
    r = Rig()
    r.film(0.5)
    c = TestClient(create_app(r.rt, "web/index.html"))
    assert c.get("/snapshot").headers["x-frame-id"] == str(r.i) and not r.rt.history.holding
    h = {"X-Client-Id": c.post("/hello").json()["client_id"]}
    fid = int(c.get("/snapshot", headers=h).headers["x-frame-id"])
    assert r.rt.history.holding
    r.film(5)
    x, y, w, hh = drone(fid)
    ack = c.post("/target", json={"request_id": "slow-1", "frame_id": fid, "rect": [x / W, y / H, w / W, hh / H]}, headers=h).json()
    assert ack["ok"] and r.off() < 4
    c.get("/snapshot", headers=h)
    assert c.post("/unfreeze", headers=h).json()["ok"] and not r.rt.history.holding
    assert c.post("/unfreeze").status_code == 403
