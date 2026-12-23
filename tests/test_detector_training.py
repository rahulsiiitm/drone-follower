import random
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tools.build_detector_dataset import MIN_CONTRAST, far_ok, visibility
from tools.conditions import CONDITIONS, ConditionAugment
from tools.eval_detector import match, score
from tools.train_detector import train_args


@pytest.mark.parametrize("name", sorted(CONDITIONS))
def test_conditions_change_the_image_and_keep_its_shape(name):
    img = np.random.default_rng(0).integers(40, 200, (120, 160, 3), dtype=np.uint8)
    out = CONDITIONS[name](img.copy(), random.Random(1))
    assert out.shape == img.shape and out.dtype == np.uint8 and not np.array_equal(out, img)
    assert np.array_equal(out, CONDITIONS[name](img.copy(), random.Random(1)))      # repeatable


@pytest.mark.parametrize("name", sorted(CONDITIONS))
def test_a_small_dark_target_survives_every_condition(name):
    lost = 0
    for s in range(20):
        img = np.full((240, 320, 3), 190, np.uint8)
        img[100:110, 150:165] = 30
        g = CONDITIONS[name](img, random.Random(s)).mean(2)
        lost += abs(g[102:108, 153:162].mean() - g[80:95, 140:175].mean()) < 5
    assert lost <= 1


def test_augment_leaves_boxes_alone_and_respects_p():
    img = np.full((64, 64, 3), 120, np.uint8)
    d = {"img": img.copy(), "instances": "untouched"}
    assert ConditionAugment(p=1.0, transforms=None, flip_idx=None).p == 0.35
    assert np.array_equal(ConditionAugment(p=0.0)(dict(d))["img"], img)
    assert ConditionAugment(p=0.99)(dict(d))["instances"] == "untouched"


def test_visibility_flags_a_drone_lost_in_haze():
    box = [(0, .5, .5, .1, .1)]
    sky = np.full((200, 200), 180, np.uint8)
    assert visibility(sky, box) < MIN_CONTRAST
    sky[95:105, 92:108] = 90
    assert visibility(sky, box) > MIN_CONTRAST
    assert visibility(sky, [(1, .1, .1, .1, .1)]) == 255


def test_far_cells_become_small_but_stay_visible():
    assert far_ok([(1, .5, .5, 40 / 640, 30 / 640)])
    assert not far_ok([(1, .5, .5, 40 / 640, 9 / 640)])
    assert not far_ok([(1, .5, .5, 400 / 640, 300 / 640)])
    assert not far_ok([])


def test_match_is_one_to_one_and_lenient_for_tiny_targets():
    big = (0, 0, 100, 100)
    assert match([big], [(0, 0, 100, 100, .5), (1, 1, 100, 100, .9)], 1.0) == [1]
    assert match([(0, 0, 10, 10)], [(0, 0, 10, 4, .9)], 1.0) == [0]
    assert match([big], [(0, 0, 100, 40, .9)], 1.0) == [-1]


def test_score_counts_misses_birds_and_false_alarms():
    rec = lambda **k: {"drones": [], "birds": [], "others": [], "pred": [], "scale": 1.0, "source": "x", **k}
    b = (0, 0, 50, 50)
    s = score([rec(drones=[b], pred=[(0, 0, 55, 50, .9)]), rec(drones=[b], pred=[(0, 0, 50, 50, .1)]),
               rec(birds=[b], pred=[(2, 2, 50, 50, .8)]), rec(birds=[b]), rec(), rec(others=[b])], 0.25)
    assert s["found"] == 0.5 and s["precision"] == 0.5
    assert s["birds_as_drone"] == 0.5 and s["others_as_drone"] == 0.0
    assert s["false_alarm_images"] == 0.25
    assert s["width_ratio_p10_50_90"][1] == pytest.approx(1.1)


def test_training_never_overwrites_a_run_and_uses_an_absolute_folder():
    import os
    k = train_args(NS(data="d", epochs=1, imgsz=640, batch=8, device="0", workers=0, fraction=1.0, name="n"))
    assert os.path.isabs(k["project"]) and k["exist_ok"] is False
