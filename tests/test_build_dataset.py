import random

import numpy as np
import pytest

from tools.build_detector_dataset import (AOD4, bucket, empty_window, group_name, parse_label, pick, purdue_split,
                                          similar_pairs, split_of, usable)


def test_labels_are_remapped_clipped_and_polygons_become_boxes():
    assert parse_label("2 0.5 0.5 0.2 0.1\n", AOD4) == [(0, 0.5, 0.5, pytest.approx(0.2), pytest.approx(0.1))]
    c, x, y, w, h = parse_label("1 0.95 0.5 0.2 0.1", AOD4)[0]
    assert c == 1 and x + w / 2 <= 1.0 and w == pytest.approx(0.15)
    c, x, y, w, h = parse_label("0 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6", AOD4)[0]
    assert (c, x, y, w, h) == (2, pytest.approx(0.3), pytest.approx(0.4), pytest.approx(0.4), pytest.approx(0.4))


def test_drone_wins_the_bucket_and_empty_is_clutter():
    d, b = (0, .5, .5, .1, .1), (1, .2, .2, .1, .1)
    assert bucket("mbaod", [b, d]) == "mbaod/drone"
    assert bucket("mbaod", [b]) == "bird"
    assert bucket("aod4", []) == "clutter"


def test_unusable_images():
    assert not usable([(0, .5, .5, .002, .1)], "mbaod")
    assert not usable([(0, .5, .5, .9, .9)], "seraphim")
    assert usable([(1, .5, .5, .9, .9)], "aod4")


def test_related_images_share_a_group():
    assert group_name("aod4", "yt-WqLL-12_jpg.rf.aa") == group_name("aod4", "yt-WqLL-990_jpg.rf.bb")
    assert group_name("aod4", "123_jpg.rf.aa") == group_name("aod4", "123_jpg.rf.bb") != group_name("aod4", "124_jpg.rf.aa")
    assert group_name("purdue", "clip07_f00030") == group_name("purdue", "clip07_f00900_zoom")
    assert purdue_split("purdue:clip10") == "test" and purdue_split("purdue:clip05") == "val" and purdue_split("purdue:clip07") == "train"
    assert split_of("x", 1) == split_of("x", 1) and split_of("x", 10_000) == "train"


def test_pick_is_balanced_over_groups():
    groups = ["long"] * 100 + ["a", "b", "c"]
    got = pick(range(103), groups, 6, random.Random(0))
    assert len(got) == 6 and {100, 101, 102} <= set(got)


def test_clutter_window_avoids_targets():
    boxes = [(0, .5, .5, .05, .05)]
    for s in range(20):
        w = empty_window(boxes, 1920, 1080, random.Random(s))
        assert w is None or not (w[0] < 960 < w[0] + 640 and w[1] < 540 < w[1] + 480)
    assert empty_window([(0, .5, .5, 1, 1)], 1920, 1080, random.Random(0)) is None


def test_similar_pairs_needs_matching_object_on_flat_sky():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    tex, a, b, no = rng.random(256) > 0.5, rng.random(256) > 0.5, rng.random(256) > 0.5, np.zeros(256, bool)
    H = np.array([no, no, no, no, tex, tex, ~tex])
    O = np.array([a, a, b, a, a, b, a])
    here, there = [.2, .2, .1, .1], [.8, .8, .1, .1]
    L = np.array([[0, *here], [0, *here], [0, *here], [1, *here], [0, *here], [0, *there], [0, *here]], np.float32)
    got = {(i, j): (bool(d), bool(c)) for r in similar_pairs(H, O, L, "cpu", chunk=2) for i, j, d, c in zip(*r)}
    assert got[(0, 1)] == (True, False)      # same sky, same object
    assert got[(0, 3)] == (False, True)      # same object, different class
    assert got[(4, 5)] == (False, False)     # same scene, object moved: related, not a duplicate
    assert got[(0, 2)] == (False, False)     # same sky, class and place, other object: kept apart, not a duplicate
    assert not any(6 in k for k in got)
