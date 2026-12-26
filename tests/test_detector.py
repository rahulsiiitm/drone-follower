import numpy as np

from app.config import load_config
from app.detection import Detector
from app.mavlink_link import DryRunLink
from app.recorder import Recorder
from app.runtime import Runtime
from app.tracking import iou
from app.types import Frame

W, H, FPS = 640, 480, 30.0


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def gt_box(i):
    w, h = 90 + 0.5 * i, 36 + 0.2 * i
    return (150.0 + 2.5 * i, 200.0, w, h)


def render(bg, i, present=True):
    img = np.dstack([bg] * 3).copy()
    if present:
        x, y, w, h = [int(v) for v in gt_box(i)]
        img[y:y + h, x:x + w] = (25, 25, 25)
        img[y + h // 3:y + 2 * h // 3, x + w // 3:x + 2 * w // 3] = (90, 90, 200)
        img[y:y + h // 4, x:x + w // 5] = (200, 80, 40)
    return img


class FakeDet(Detector):
    def __init__(self): self.on, self.calls = True, 0
    def detect(self, frame, window=None):
        self.calls += 1
        return [(*gt_box(frame.frame_id), 0.9)] if self.on else []


def make(det=None):
    cfg = load_config(None, {"mode": "sim", "detector": {"enabled": True, "sync": True},
                             "range": {"known_leader_width_m": 0.6}})
    clk = Clock()
    rt = Runtime(cfg, DryRunLink(), Recorder(None, clk), clk)
    rt.set_detector(det or FakeDet())
    bg = (np.random.default_rng(0).random((H, W)) * 60 + 120).astype(np.uint8)
    return rt, clk, bg


def step(rt, clk, bg, i, present=True):
    clk.t = i / FPS
    rt.on_frame(Frame(i, clk.t, render(bg, i, present)))


def select_loose(rt, i):
    x, y, w, h = gt_box(i)
    loose = (x - 0.15 * w, y - 0.3 * h, 1.4 * w, 1.6 * h)       # sloppy human box
    return rt.select_target(i, (loose[0] / W, loose[1] / H, loose[2] / W, loose[3] / H), "sel-0001")


def test_detector_corrects_a_loose_box():
    rt, clk, bg = make()
    for i in range(6):
        step(rt, clk, bg, i)
    assert select_loose(rt, 5)["ok"]
    for i in range(6, 70):
        step(rt, clk, bg, i)
    assert rt.det_corrections > 0
    assert iou(rt.tracker.last_box, gt_box(69)) > 0.7              # size is right, so range would be too


def test_track_without_detector_support_is_not_trusted():
    det = FakeDet()
    rt, clk, bg = make(det)
    for i in range(6):
        step(rt, clk, bg, i)
    select_loose(rt, 5)
    det.on = False                                                 # detector stops confirming the target
    seen = []
    for i in range(6, 110):                                        # > support_timeout_s, then > give_up_s
        step(rt, clk, bg, i)
        seen.append((rt.last_obs.valid, rt.last_obs.reason))
    assert (False, "no_detector_support") in seen                  # first it is not trusted, then given up
    assert rt.tracker.lost and not rt.last_obs.valid


def test_reacquires_same_target_after_loss_and_needs_new_follow():
    rt, clk, bg = make()
    for i in range(6):
        step(rt, clk, bg, i)
    select_loose(rt, 5)
    for i in range(6, 40):
        step(rt, clk, bg, i)
    rt.detector.on = False                                         # nothing there for the detector either
    for i in range(40, 56):                                        # target vanishes -> tracker declares lost
        step(rt, clk, bg, i, present=False)
    assert rt.tracker.lost
    rt.detector.on = True
    for i in range(56, 70):                                        # target reappears nearby
        step(rt, clk, bg, i)
    assert not rt.tracker.lost                                     # same target re-found by appearance
    assert rt.sup.state.value != "following"                       # and nothing resumed on its own


def test_yolo_detector_only_asks_for_drones():
    from types import SimpleNamespace as NS
    from app.detection import YoloDetector
    seen = {}

    def predict(img, **kw):
        seen.update(kw)
        found = [((10.0, 10.0, 30.0, 20.0), 0.9, 0), ((50.0, 50.0, 90.0, 80.0), 0.95, 1)]     # a drone and a bird
        found = [f for f in found if f[2] in kw.get("classes", (0, 1))]
        return [NS(boxes=NS(xyxy=np.array([f[0] for f in found]), conf=np.array([f[1] for f in found])))]
    d = YoloDetector.__new__(YoloDetector)
    d.model, d.imgsz, d.conf, d.device = NS(predict=predict), 640, 0.25, None
    assert d.detect(Frame(0, 0.0, np.zeros((480, 640, 3), np.uint8))) == [(10.0, 10.0, 20.0, 10.0, 0.9)]
    assert seen["classes"] == [0]


def test_yolo_detector_enlarges_a_window_and_answers_in_whole_picture_px():
    from types import SimpleNamespace as NS
    from app.detection import YoloDetector
    img = np.zeros((480, 640, 3), np.uint8)
    img[300:310, 500:520] = 255
    seen = []

    def predict(part, **kw):                                       # finds the white block, like a network would
        seen.append(part.shape)
        ys, xs = np.nonzero(part[..., 0])
        box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        return [NS(boxes=NS(xyxy=np.array([box]), conf=np.array([0.8])))]
    d = YoloDetector.__new__(YoloDetector)
    d.model, d.imgsz, d.conf, d.device = NS(predict=predict), 640, 0.25, None
    whole = (500.0, 300.0, 20.0, 10.0, 0.8)
    assert d.detect(Frame(0, 0.0, img)) == [whole]
    assert d.detect(Frame(0, 0.0, img), (400, 200, 240)) == [whole]
    full = np.repeat(np.repeat(img, 2, 0), 2, 1)                   # a camera with twice the size: more detail, same answer
    assert d.detect(Frame(0, 0.0, img, full)) == [whole]
    assert d.detect(Frame(0, 0.0, img, full), (400, 200, 240)) == [whole]
    assert seen[-2:] == [(960, 1280, 3), (480, 480, 3)]
    assert seen[:2] == [(480, 640, 3), (240, 240, 3)]


def test_patch_is_found_again_also_at_the_edge_and_never_on_a_flat_picture():
    from app.tracking import Patch
    rng = np.random.default_rng(1)
    img = np.full((200, 300, 3), 120, np.uint8)
    img[80:100, 100:140] = rng.integers(0, 255, (20, 40, 3), np.uint8)
    box = (100, 80, 40, 20)
    p = Patch(img, box)
    moved = np.roll(img, (7, -15), (0, 1))
    x, y, like = p.find(moved, 120, 90, 25)
    assert abs(x - 105) <= 1 and abs(y - 97) <= 1 and like > 0.95
    edge = np.full_like(img, 120)
    edge[80:100, :28] = img[80:100, 112:140]                       # nearly a third has left the picture on the left
    x, y, like = p.find(edge, 20, 90, 25)
    assert abs(x - 8) <= 1.5 and abs(y - 90) <= 1.5
    flat = p.find(np.full_like(img, 120), 120, 90, 25)
    assert flat is None or flat[2] < 0.3
