"""Lock behaviour with a detector: small flat targets, quick recovery, no runaway boxes, no guessing."""
import cv2
import numpy as np
import pytest

from app.config import load_config
from app.detection import Detector
from app.mavlink_link import DryRunLink
from app.recorder import Recorder
from app.runtime import Runtime
from app.types import Frame, Observation


def scene(boxes, seed=3):
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.integers(90, 150, (30, 40, 3), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
    for x, y, w, h in boxes:
        x, y, w, h = [int(round(v)) for v in (x, y, w, h)]
        cv2.rectangle(img, (x, y + h // 3), (x + w - 1, y + 2 * h // 3), (20, 20, 20), -1)
        cv2.rectangle(img, (x, y), (x + w // 4, y + h - 1), (20, 20, 20), -1)
        cv2.rectangle(img, (x + 3 * w // 4, y), (x + w - 1, y + h - 1), (20, 20, 20), -1)
    return img


class Script(Detector):
    def __init__(self): self.dets = []
    def detect(self, frame): return self.dets


@pytest.fixture
def rig():
    now = [0.0]
    cfg = load_config(None, {"mode": "sim", "detector": {"enabled": True, "sync": True}})
    rt = Runtime(cfg, DryRunLink(), Recorder(None, lambda: now[0]), lambda: now[0])
    det = Script()
    rt.set_detector(det)

    def step(n, boxes, dets):
        now[0], det.dets = n / 30, [(*map(float, d), 0.9) for d in dets]
        rt.on_frame(Frame(n, now[0], scene(boxes)))
        rt.tick()
        return rt.last_obs
    def select(n, b):
        return rt.select_target(n, (b[0] / 640, b[1] / 480, b[2] / 640, b[3] / 480), "r%d" % n)
    return rt, step, select


def test_quad_seen_from_behind_can_be_selected_and_followed(rig):
    rt, step, select = rig
    box = lambda n: (200 + 2 * n, 200, 30, 8)                 # wide and only 8 px tall
    step(0, [box(0)], [box(0)])
    assert select(0, box(0))["ok"]
    good = 0
    for n in range(1, 40):
        o = step(n, [box(n)], [box(n)])
        good += o.valid and abs(o.box[0] - box(n)[0]) < 6 and 0.6 < o.box[2] / 30 < 1.6
    assert good >= 36


def test_distant_drone_with_a_tight_box_is_followed(rig):
    """The detector draws tight boxes: a far aircraft is about 9 x 4 px."""
    rt, step, select = rig
    box = lambda n: (200 + 2 * n, 200 + n, 9, 4)
    step(0, [box(0)], [box(0)])
    assert select(0, box(0))["ok"]
    good = 0
    for n in range(1, 40):
        o = step(n, [box(n)], [box(n)])
        good += o.valid and abs(o.box[0] - box(n)[0]) < 5 and o.box[2] < 16
    assert good >= 36


@pytest.mark.parametrize("size", [(4, 4), (30, 2)])
def test_specks_are_still_refused(rig, size):
    rt, step, select = rig
    b = (200, 200, *size)
    step(0, [b], [])
    assert not select(0, b)["ok"]


def locked(rig):
    rt, step, select = rig
    b = (200, 200, 36, 20)
    step(0, [b], [b])
    assert select(0, b)["ok"]
    for n in range(1, 10):
        assert step(n, [b], [b]).valid
    return rt, step, b


def test_recovers_at_once_when_the_detector_still_sees_the_target(rig):
    rt, step, b = locked(rig)
    moved = (b[0] + 60, b[1], 36, 20)                         # a jerk too large for the tracker
    rt.tracker.invalid_run, rt.tracker.lost = rt.tracker.lose_after, True
    step(10, [moved], [moved])
    o = rt.last_obs
    assert o.valid and o.reason == "recovered" and abs(o.box[0] - moved[0]) < 4 and not rt.tracker.lost


def test_does_not_guess_between_two_drones(rig):
    rt, step, b = locked(rig)
    two = [(b[0] + 40, b[1], 36, 20), (b[0] - 40, b[1], 36, 20)]
    rt.tracker.invalid_run, rt.tracker.lost = rt.tracker.lose_after, True
    assert not step(10, two, two).valid and rt.tracker.lost


def test_no_quick_recovery_far_away_or_after_a_long_loss(rig):
    rt, step, b = locked(rig)
    rt.tracker.invalid_run, rt.tracker.lost = rt.tracker.lose_after, True
    far = (b[0] + 300, b[1] + 150, 36, 20)
    assert not step(10, [far], [far]).valid
    near = (b[0] + 70, b[1], 36, 20)
    seen = rt.est.t_last_obs
    assert not rt._recover(9, [(*near, 0.9)], Frame(99, seen + rt.det_cfg["recover_s"] + 0.1, scene([near])))


def test_recovery_after_hold_does_not_resume_following(rig):
    rt, step, b = locked(rig)
    rt.tracker.invalid_run, rt.tracker.lost = rt.tracker.lose_after, True
    rt.sup._go(type(rt.sup.state).HOLD, "target_lost")
    step(10, [b], [b])
    step(11, [b], [b])
    assert not rt.tracker.lost and rt.sup.state.value != "following"


def test_rejected_box_never_scales_the_correction(rig, monkeypatch):
    """A rejected thin box used to multiply the height on every frame until it filled the image."""
    rt, step, b = locked(rig)
    bad = Observation(10, 10 / 30, rt.tracker.target_id, (200.0, 208.0, 36.0, 4.0), False, "too_small")
    def update(frame):
        rt.tracker.invalid_run += 1
        return Observation(frame.frame_id, frame.t_capture, bad.target_id, bad.box, False, bad.reason)
    monkeypatch.setattr(rt.tracker, "update", update)
    for n in range(10, 16):
        step(n, [b], [b])
        assert 0.5 < rt.tracker.last_box[3] / b[3] < 2


def test_after_a_longer_loss_a_second_drone_in_view_blocks_reacquire(rig):
    rt, step, b = locked(rig)
    rt.tracker.invalid_run, rt.tracker.lost = rt.tracker.lose_after, True
    rt.det_cfg["recover_s"] = 0.0                             # only the slower re-acquire is left
    other = (b[0] + 300, b[1] + 150, 36, 20)
    assert not step(10, [b, other], [b, other]).valid and rt.tracker.lost
    step(11, [b], [b])
    assert not rt.tracker.lost                                # alone in view: found again


def test_wrong_tracker_setting_is_reported():
    from app.tracking import _make
    with pytest.raises(ValueError):
        _make("csrt", {"no_such_setting": 1})
