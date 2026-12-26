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
    def detect(self, frame, window=None): return self.dets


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
    rt.sight = (rt.sight[0] - rt.det_cfg["recover_s"], rt.sight[1])
    assert not step(11, [near, far], [near, far]).valid and rt.tracker.lost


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
    for n in range(11, 15):                                   # every second look takes in the whole picture
        step(n, [b], [b])
    assert not rt.tracker.lost                                # alone in view: found again


def test_wrong_tracker_setting_is_reported():
    from app.tracking import _make
    with pytest.raises(ValueError):
        _make("csrt", {"no_such_setting": 1})


def stuck(rig, monkeypatch):
    """The tracker keeps reporting the old place, as CSRT does on background after the drone flew off."""
    rt, step, b = locked(rig)
    def update(frame):
        return Observation(frame.frame_id, frame.t_capture, rt.tracker.target_id, tuple(map(float, b)), True)
    monkeypatch.setattr(rt.tracker, "update", update)
    return rt, step, b


def test_lock_on_empty_background_is_dropped_quickly(rig, monkeypatch):
    rt, step, b = stuck(rig, monkeypatch)
    ok = [step(n, [], []).valid for n in range(10, 40)]
    assert ok[0] and not any(ok[int(30 * rt.det_cfg["support_timeout_s"]) + 1:])


def test_unconfirmed_lock_moves_to_the_drone_next_to_it(rig, monkeypatch):
    rt, step, b = stuck(rig, monkeypatch)
    near = (b[0] + 50, b[1], 36, 20)                          # no overlap with the old box
    for n in range(10, 40):
        step(n, [near], [near])
        if rt.last_obs.reason == "recovered":
            break
    assert rt.last_obs.valid and abs(rt.last_obs.box[0] - near[0]) < 4


def test_unconfirmed_lock_does_not_jump_to_a_far_drone(rig, monkeypatch):
    rt, step, b = stuck(rig, monkeypatch)
    far = (b[0] + 330, b[1] + 200, 36, 20)
    for n in range(10, 60):
        o = step(n, [far], [far])
        assert not (o.valid and abs(o.box[0] - far[0]) < 40)


# ---------- detections that arrive late, and a camera that turns ----------
LATE = 3                                                      # frames from the picture to its detections


def trees(seed=5):
    """A wide picture with strong contrast, like tree tops in the sun."""
    rng = np.random.default_rng(seed)
    big = cv2.resize(rng.integers(0, 255, (60, 200, 3), np.uint8), (2400, 720), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(big, (5, 5), 0)


def quad(img, x, y, w, h, body=(200, 200, 205)):
    """Thin arms with the background in between, a body in the middle."""
    c = lambda fx, fy: (int(round(x + fx * w)), int(round(y + fy * h)))
    cv2.line(img, c(0, 0.2), c(1, 0.8), (40, 40, 45), 2)
    cv2.line(img, c(0, 0.8), c(1, 0.2), (40, 40, 45), 2)
    cv2.ellipse(img, c(0.5, 0.5), (max(int(w * 0.16), 2), max(int(h * 0.28), 1)), 0, 0, 360, body, -1)


class LateRig:
    """The app with detections that come LATE frames after their picture, one look at a time, as from the real thread."""
    def __init__(self, draw, see, **detector):
        self.now, self.draw, self.see, self.windows, self.job = [0.0], draw, see, [], None
        self.ready, self.error, self.conf = True, None, lambda n: 0.9
        cfg = load_config(None, {"mode": "sim", "detector": {"enabled": True, **detector}})
        self.rt = Runtime(cfg, DryRunLink(), Recorder(None, lambda: self.now[0]), lambda: self.now[0])
        self.rt.set_detector(self)
        self.rt.det_worker = self

    def detect(self, frame, window=None):
        dets = [(*map(float, d), self.conf(frame.frame_id)) for d in self.see(frame.frame_id)]
        if window is not None:                                # what lies outside the window cannot be seen
            x, y, side = window
            dets = [d for d in dets if x <= d[0] + d[2] / 2 <= x + side and y <= d[1] + d[3] / 2 <= y + side]
        return dets

    def submit(self, frame, window=None, search=False):
        if self.job is None:
            self.windows.append((frame.frame_id, window))
            self.job = frame.frame_id, self.detect(frame, window), window, search
        self.newest = frame.frame_id

    def poll(self):
        if self.job is None or self.newest - self.job[0] < LATE:
            return None
        job, self.job = self.job, None
        return job

    def close(self):
        pass

    def step(self, n):
        self.now[0] = n / 30
        self.rt.on_frame(Frame(n, self.now[0], self.draw(n)))
        self.rt.tick()
        o = self.rt.last_obs
        return o.box if self.rt.tracker.active and not self.rt.tracker.lost and o and o.valid else None

    def start(self, box):
        self.step(0)
        x, y, w, h = box
        assert self.rt.select_target(0, (x / 640, y / 480, w / 640, h / 480), "pick")["ok"]


def off(box, true):
    return max(abs(box[0] + box[2] / 2 - true[0] - true[2] / 2), abs(box[1] + box[3] / 2 - true[1] - true[3] / 2))


@pytest.mark.parametrize("size", [(76, 38), (30, 14), (12, 7)])
def test_lock_stays_on_the_drone_while_the_camera_sweeps_over_trees(size):
    """The tracker used to stick to the trees: they move 10 px a frame here, the drone hardly moves in the picture."""
    wide = trees()
    at = lambda n: (300 + 25 * np.sin(n / 9), 200 + 10 * np.sin(n / 7), *size)

    def draw(n):
        img = wide[100:580, 10 * n:10 * n + 640].copy()
        quad(img, *at(n))
        return img
    rig = LateRig(draw, lambda n: [at(n)])
    rig.start(at(0))
    held = [b is not None and off(b, at(n)) <= max(0.35 * size[0], 4) for n, b in ((n, rig.step(n)) for n in range(1, 150))]
    assert np.mean(held) > 0.93


def test_one_wrong_look_does_not_move_a_good_lock():
    b = (300, 200, 40, 20)
    wrong = (b[0] + 55, b[1] + 5, 40, 20)
    plain = scene([b])
    rig = LateRig(lambda n: plain, lambda n: [wrong] if 30 <= n < 33 else [b])
    rig.start(b)
    for n in range(1, 60):
        box = rig.step(n)
        assert box is not None and off(box, b) < 5


def test_second_drone_next_to_the_leader_is_not_taken_when_the_leader_is_missed():
    """Both were in view; then the detector misses the leader for a while and sees only the other one."""
    b, other = (300, 200, 40, 20), (360, 205, 40, 20)
    plain = scene([b, other])
    rig = LateRig(lambda n: plain, lambda n: [b, other] if n < 30 or n > 45 else [other])
    rig.start(b)
    for n in range(1, 80):
        box = rig.step(n)
        assert box is None or off(box, b) < 5
    assert box is not None


def test_leader_behind_a_tree_ends_in_hold_and_never_resumes_by_itself():
    wide = trees()
    b = (300, 200, 40, 20)

    def draw(n):
        img = wide[100:580, 300:940].copy()
        if not 40 <= n < 120:
            quad(img, *b)
        return img
    rig = LateRig(draw, lambda n: [] if 40 <= n < 120 else [b])
    rig.start(b)
    for n in range(1, 40):
        assert rig.step(n) is not None
    rig.rt.sup._go(type(rig.rt.sup.state).FOLLOWING, "test")
    states = []
    for n in range(40, 220):
        rig.step(n)
        states.append(rig.rt.sup.state.value)
    gone = (LATE + 30 * (rig.rt.det_cfg["support_timeout_s"] + rig.rt.cfg["supervisor"]["stale_s"])) + 6
    assert "following" not in states[int(gone):]


def test_detector_looks_closely_at_the_target_and_everywhere_after_two_misses():
    b = (590, 10, 40, 20)                                     # in a corner: the window must stay inside the picture
    plain = scene([b])
    rig = LateRig(lambda n: plain, lambda n: [b] if n < 30 else [])
    rig.start(b)
    for n in range(1, 48):
        rig.step(n)
    side = int(rig.rt.det_cfg["zoom"] * 640)
    close = [w for n, w in rig.windows if 0 < n < 30]
    assert close and all(w == (640 - side, 0, side) for w in close)
    later = [w for n, w in rig.windows if n >= 30]
    assert later[0][2] == side and later[1][2] < side and later[2] is None and later[3][2] < side


def test_window_can_be_switched_off_and_is_not_used_for_a_large_target():
    b = (100, 100, 40, 20)
    plain = scene([b])
    rig = LateRig(lambda n: plain, lambda n: [b], zoom=0)
    rig.start(b)
    for n in range(1, 20):
        rig.step(n)
    assert all(w is None for _, w in rig.windows)
    big = (100, 100, 200, 100)
    plain2 = scene([big])
    rig = LateRig(lambda n: plain2, lambda n: [big])
    rig.start(big)
    for n in range(1, 20):
        rig.step(n)
    assert all(w is None for _, w in rig.windows)


def test_a_loose_box_from_the_operator_is_enough():
    b = (300, 200, 30, 15)
    plain = scene([b])
    rig = LateRig(lambda n: plain, lambda n: [b])
    rig.start((270, 170, 90, 75))                             # a finger on a phone is not exact
    for n in range(1, 30):
        box = rig.step(n)
    assert box is not None and off(box, b) < 4 and 0.8 < box[2] / b[2] < 1.25


def test_box_on_the_screen_does_not_blink_but_ends_with_the_lock(rig):
    rt, step, b = locked(rig)
    assert rt.shown_box() is not None
    rt.tracker.invalid_run = 2                                # a moment without a sure measurement
    assert rt.shown_box() == rt.tracker.last_box
    rt.tracker.invalid_run = 6
    assert rt.shown_box() is None
    rt.tracker.invalid_run, rt.tracker.lost = 0, True
    assert rt.shown_box() is None
    rt.tracker.lost = False
    rt.clear_target()
    assert rt.shown_box() is None


# ---------- a lock that nobody confirms, and finding the target again ----------
def turned(b, seed=9):
    """The same place, but nothing looks as it did when the operator picked the drone."""
    img = 255 - scene([], seed)
    x, y, w, h = [int(v) for v in b]
    cv2.ellipse(img, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, (250, 250, 250), -1)
    return img


def lost_and_seen_again(see, before=lambda n: None, back=60, last=90):
    """Locked for 20 frames, out of sight until frame `back`; then see(n) is what the detector reports."""
    b = (300, 200, 36, 20)
    plain, empty, other = scene([b]), scene([]), turned(b)
    rig = LateRig(lambda n: plain if n < 20 else empty if n < back else other,
                  lambda n: (before(n) or [b]) if n < 20 else [] if n < back else see(n, b))
    rig.start(b)
    for n in range(1, last):
        rig.step(n)
    return rig, b


def test_unconfirmed_lock_is_given_up_and_searched_from_the_last_sighting(rig, monkeypatch):
    """The tracker used to wander off with the clouds and to take the detector's window with it."""
    rt, step, b = locked(rig)
    drift = lambda n: (b[0] - 8.0 * (n - 9), float(b[1]), 36.0, 20.0)

    def update(frame):
        if rt.tracker.lost:
            return Observation(frame.frame_id, frame.t_capture, rt.tracker.target_id, None, False, "inactive")
        rt.tracker.last_box = drift(frame.frame_id)
        return Observation(frame.frame_id, frame.t_capture, rt.tracker.target_id, rt.tracker.last_box, True)
    monkeypatch.setattr(rt.tracker, "update", update)
    n = 9
    while not rt.tracker.lost and n < 90:
        n += 1
        step(n, [], [])
    assert rt.tracker.lost and (n - 9) / 30 < rt.det_cfg["give_up_s"] + 0.1
    assert abs(rt.tracker.last_box[0] - b[0]) < 3 and rt.shown_box() is None


def test_target_that_looks_different_is_found_again_when_two_looks_agree():
    rig, b = lost_and_seen_again(lambda n, b: [b])
    assert not rig.rt.tracker.lost
    assert off(rig.rt.tracker.last_box, b) < 4 and rig.rt.sup.state.value != "following"


def test_one_look_is_not_enough_to_find_a_target_that_looks_different():
    seen = []

    def once(n, b):
        if not seen or n == seen[0]:
            seen[:1] = [n]
            return [b]
        return []
    rig, _ = lost_and_seen_again(once)
    assert seen and rig.rt.tracker.lost


def test_two_looks_that_disagree_do_not_find_the_target():
    looks = []

    def jumping(n, b):                                        # called once for each look
        looks.append(n)
        return [(b[0] + (55 if len(looks) % 2 else -55), b[1], b[2], b[3])]
    rig, _ = lost_and_seen_again(jumping)
    assert len(looks) > 4 and rig.rt.tracker.lost


def test_after_a_second_drone_was_seen_the_operator_must_pick_again():
    second = lambda n: [(300, 200, 36, 20), (380, 230, 36, 20)] if n == 10 or 3 < n < 8 else None
    rig, _ = lost_and_seen_again(lambda n, b: [b], before=second, back=120, last=150)
    assert rig.rt._company_t > 0 and rig.rt.tracker.lost


def test_target_is_not_found_again_by_place_alone_after_a_long_time():
    long = int(30 * 5.5) + 20
    rig, _ = lost_and_seen_again(lambda n, b: [b], back=long, last=long + 30)
    assert rig.rt.tracker.lost


def test_a_new_choice_does_not_inherit_the_loss_of_the_one_before():
    rig, b = lost_and_seen_again(lambda n, b: [], last=80)
    assert rig.rt.tracker.lost
    rig.see = lambda n: [b]
    x, y, w, h = b
    assert rig.rt.select_target(75, (x / 640, y / 480, w / 640, h / 480), "again")["ok"]
    assert not rig.rt.tracker.lost and rig.step(80) is not None


# ---------- the size of the box is the distance ----------
def test_distance_follows_a_leader_that_brakes_although_most_looks_miss():
    """The width of the last look used to be repeated until the next one, so that a leader who brakes seemed far away."""
    wide = trees()
    grow = lambda n: 1.0 if n < 20 else 1.02 ** (n - 20)      # 2% a frame: 1.2 m/s at 2 m
    at = lambda n: (320 - 30 * grow(n), 220 - 15 * grow(n), 60 * grow(n), 30 * grow(n))

    def draw(n):
        img = wide[100:580, 300 + n:940 + n].copy()
        quad(img, *at(n))
        return img
    rig = LateRig(draw, lambda n: [at(n)] if n < 20 or n % 3 == 0 else [])         # and most looks miss
    rig.start(at(0))
    late = []
    for n in range(1, 60):
        rig.step(n)
        if n >= 20:                                           # what the controller gets
            late.append(np.exp(rig.rt.est.estimate(rig.now[0]).log_w) / at(n)[2])
    assert min(late) > 0.75 and np.mean(late) > 0.88 and max(late) < 1.12


def test_a_width_that_was_only_carried_over_does_not_slow_the_range_down(rig):
    from app.estimation import ImageStateFilter
    rt, _, _ = rig

    def width_after(sized):
        est = ImageStateFilter(rt.cfg, rt.intr, rt.rp)
        for n in range(30):                                   # measured every 5th frame, 40% wider each second
            w = 60 * 1.4 ** ((n if sized == "all" else n - n % 5) / 30)
            est.update(Observation(n, n / 30, "x", (300, 200, w, 30), True, sized=sized != "some" or n % 5 == 0))
        return est.fw_.x[1]
    true = np.log(1.4)
    assert abs(width_after("all") - true) < 0.02 and abs(width_after("some") - true) < 0.02
    assert width_after("carried") < true - 0.04               # what it would be if they counted


def test_size_measurement_survives_boxes_at_and_over_the_edge_of_the_picture():
    from app.tracking import Patch
    img = trees()[:480, :640]
    for w, h in ((24, 3), (40, 20), (300, 200), (5, 4)):
        for x in (-w, -w / 2, 0, 1, 640 - w, 640 - w / 2, 639):
            for y in (-h, -h / 2, 0, 480 - h, 480 - h / 2, 479):
                p = Patch(img, (x, y, w, h))
                for at in ((x + w / 2, y + h / 2), (0, 0), (639, 479), (-50, 500)):
                    p.measure(img, *at, 8)
                    assert 0.5 < p.zoom < 2
                    p.zoom = 1.0


# ---------- a tree behind the drone ----------
def by_the_tree(see, grow=lambda n: 1.0, frames=60, **detector):
    """A drone that the detector sees right for 20 frames, then as see(n, box). Returns [(true box, lock or None), ...]."""
    wide = trees()

    def at(n):
        g = grow(n)
        return 320 - 35 * g, 220 - 15 * g, 70 * g, 30 * g

    def draw(n):
        img = wide[100:580, 300 + n:940 + n].copy()
        quad(img, *at(n))
        return img
    rig = LateRig(draw, lambda n: [at(n)] if n < 20 else see(n, at(n)), **detector)
    rig.conf = lambda n: 0.9 if n < 20 else 0.45
    rig.start(at(0))
    return [(at(n), rig.step(n)) for n in range(1, frames)]


def with_tree(n, b):
    """One box around the drone and the tree behind it, as in the forest clip: 1.7 times as wide, 2.8 times as high."""
    return [(b[0] - 0.2 * b[2], b[1] - 0.2 * b[3], 1.7 * b[2], 2.8 * b[3])]


def test_a_box_around_drone_and_tree_neither_ends_the_lock_nor_blows_it_up():
    run = by_the_tree(with_tree, frames=65)[20:]                 # 1.5 s, much longer than a lock lives without any support
    assert all(lock is not None for _, lock in run)
    assert max(lock[2] / b[2] for b, lock in run) < 1.5 and min(lock[2] / b[2] for b, lock in run) > 0.9
    assert max(lock[3] / b[3] for b, lock in run) < 1.5 and all(off(lock, b) < 0.2 * b[2] for b, lock in run)


def test_such_boxes_do_not_keep_a_lock_for_ever():
    """If the lock slipped onto the tree, the box around the tree would confirm it again and again."""
    run = by_the_tree(with_tree, frames=130)
    assert run[70][1] is not None and all(lock is None for _, lock in run[115:])


def test_after_the_tree_the_lock_has_the_size_of_the_drone_again():
    run = by_the_tree(lambda n, b: with_tree(n, b) if n < 50 else [b], frames=90)
    assert all(lock is not None and 0.9 < lock[2] / b[2] < 1.1 for b, lock in run[75:])


def test_a_drone_that_comes_closer_in_front_of_a_tree_does_not_seem_far_away():
    run = by_the_tree(with_tree, grow=lambda n: 1.0 if n < 20 else 1.02 ** (n - 20), frames=55)[20:]
    assert all(lock is not None and 0.8 < lock[2] / b[2] < 1.5 for b, lock in run)


def test_two_large_boxes_over_the_lock_say_nothing(rig):
    rt, step, b = locked(rig)
    was = rt.box_hist[9]
    big = (was[0] - 10, was[1] - 10, 3 * was[2], 3 * was[3], 0.45)
    assert rt._around_lock([big], was, 10 / 30)[0] is not None
    assert rt._around_lock([big, (big[0] - 5, *big[1:])], was, 10 / 30)[0] is None


def test_a_new_choice_does_not_inherit_the_doubt_about_the_size_before(rig):
    rt, step, b = locked(rig)
    rt._fit = (0.0, 1.4)
    assert rt.select_target(9, (b[0] / 640, b[1] / 480, b[2] / 640, b[3] / 480), "again")["ok"]
    assert rt._fit[1] == 1.0


def test_a_clear_box_that_is_only_taller_does_not_count_as_the_drone_either(rig):
    """Seen in the forest clip: 1.2 times as wide, 1.8 times as high, confidence 0.58. All later looks fitted that box."""
    rt, step, b = locked(rig)
    was = (300, 200, 90, 40)
    assert not rt._fits((290, 195, 110, 76, 0.58), was)
    assert rt._fits((280, 190, 150, 66, 0.58), was)           # the same drone, closer
    assert rt._fits((300, 206, 86, 26, 0.58), was)            # the same drone, level again


def on_the_tree(rig, monkeypatch):
    """The lock slipped off the drone onto the tree behind it and has the size of the tree now, as in the forest clip."""
    rt, step, b = locked(rig)
    tree = (b[0] - 20.0, b[1] + 5.0, 100.0, 110.0)
    monkeypatch.setattr(rt.tracker, "update", lambda f: Observation(f.frame_id, f.t_capture, rt.tracker.target_id, tree, True))
    rt.tracker.last_box, rt.sight = tree, (rt.clock(), tree)
    flown = (b[0] - 10.0, b[1] - 40.0, 36.0, 20.0)

    def back_after(see, last=70):
        """see(n, drone, tree): what the detector reports. Frames until the lock is on the drone again, or None."""
        for n in range(10, last):
            step(n, [flown], see(n, flown, tree))
            if rt.last_obs.reason == "recovered":
                assert abs(rt.last_obs.box[0] - flown[0]) < 4 and abs(rt.last_obs.box[2] - 36) < 4
                return n - 10
    return rt, back_after


def test_a_lock_that_slipped_onto_the_tree_returns_to_the_drone(rig, monkeypatch):
    """Every way back used to compare with the size of the tree, so the drone was refused although it was seen in every look."""
    rt, back_after = on_the_tree(rig, monkeypatch)
    assert back_after(lambda n, drone, tree: [drone] if n % 2 else []) <= 5 and rt.sup.state.value != "following"


def test_while_following_a_lock_that_slipped_ends_in_hold_instead(rig, monkeypatch):
    rt, back_after = on_the_tree(rig, monkeypatch)
    rt.sup._go(type(rt.sup.state).FOLLOWING, "test")
    seen = []
    back_after(lambda n, drone, tree: (seen.append(rt.sup.state.value), [drone])[1], last=30)
    assert rt.tracker.last_box[2] == 100.0 or rt.sup.state.value != "following"
    assert "following" in seen and rt._slip is None


def test_it_does_not_return_to_something_of_another_size(rig, monkeypatch):
    rt, back_after = on_the_tree(rig, monkeypatch)
    assert back_after(lambda n, drone, tree: [(*drone[:2], 12.0, 7.0)]) is None


def test_it_does_not_return_while_the_lock_is_confirmed_in_between(rig, monkeypatch):
    rt, back_after = on_the_tree(rig, monkeypatch)
    assert back_after(lambda n, drone, tree: [drone] if n % 2 else [tree]) is None


def test_a_box_around_another_one_is_not_a_second_drone(rig, monkeypatch):
    """The drone alone and, in the same look, one box around drone and tree: that used to block every move for two seconds."""
    rt, back_after = on_the_tree(rig, monkeypatch)
    around = lambda drone: (drone[0] - 5, drone[1] - 5, 120.0, 170.0)
    assert back_after(lambda n, drone, tree: [drone, around(drone)]) <= 5 and rt._company_t == -np.inf


def test_which_one_of_two_nested_boxes_is_the_drone(rig):
    rt, step, b = locked(rig)                                 # 36 x 20 px in the last looks
    t, drone, big = rt.clock(), (300.0, 200.0, 36.0, 20.0, 0.4), (290.0, 190.0, 100.0, 120.0, 0.6)
    assert rt._one_each([drone, big], (301.0, 201.0, 34.0, 19.0), t) == [drone]      # the lock is on it
    assert rt._one_each([drone, big], (292.0, 225.0, 96.0, 90.0), t) == [drone]      # the lock slipped off it
    assert rt._one_each([drone, big], (290.0, 190.0, 98.0, 118.0), t) == [big]       # a part of a drone that came closer
    assert rt._one_each([drone, big], None, t) == [big]                              # nothing known: the surer one
    assert len(rt._one_each([drone, (500.0, 200.0, 36.0, 20.0, 0.4)], None, t)) == 2


def test_a_part_of_a_drone_that_came_closer_does_not_take_the_lock(rig, monkeypatch):
    """It was as small as this part seconds ago. The lock must not shrink to it: the leader would seem far away."""
    rt, back_after = on_the_tree(rig, monkeypatch)
    assert back_after(lambda n, drone, tree: [(tree[0] + 30, tree[1] + 40, 36.0, 20.0)], last=25) is None
