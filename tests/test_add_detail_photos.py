import cv2
import numpy as np
import yaml

from tools.add_detail_photos import (DETAIL, DOTS, GREEN, NEAR, SAME, dot_share, edges_around, features, grade, green_share,
                                     lined_up, new_place, unlike, write_yaml)


def scene(seed, h=320, w=320):
    """Many overlapping boxes: a picture full of detail."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 120, np.uint8)
    for _ in range(120):
        x, y, a, b, v = (int(t) for t in rng.integers((0, 0, 5, 5, 0), (w, h, 45, 45, 255)))
        cv2.rectangle(img, (x, y), (x + a, y + b), v, -1)
    return img


def test_background_is_judged_without_the_drone_itself():
    sky = np.full((320, 320), 180, np.uint8)
    sky[100:120, 150:180] = 10
    assert edges_around(sky, 150, 100, 180, 120) < 1 < DETAIL < edges_around(scene(0), 150, 100, 180, 120)


def test_added_dots_are_noise_but_rough_ground_is_not():
    rng = np.random.default_rng(0)
    sky = np.repeat(np.linspace(100, 200, 320).astype(np.uint8)[:, None], 320, 1)
    ground, dotted, dots = sky.copy(), sky.copy(), rng.random(sky.shape) < 0.02
    ground[160:] = rng.integers(40, 220, (160, 320))
    dotted[dots] = rng.choice([0, 255], int(dots.sum()))
    assert dot_share(ground) <= DOTS < dot_share(dotted)


def test_the_same_place_is_recognised_when_tilted_or_cropped():
    a = scene(1)
    tilted = cv2.warpAffine(a, cv2.getRotationMatrix2D((160, 160), 12, 0.9), (320, 320))
    cropped = cv2.resize(a[40:280, 60:300], (320, 320))
    assert min(lined_up(features(v), features(a)) for v in (tilted, cropped)) >= SAME
    assert lined_up(features(scene(2)), features(a)) < SAME
    assert lined_up(features(a[:, ::-1].copy()), features(a)) < SAME          # so the tool compares a mirrored copy too
    assert features(np.full((320, 320), 90, np.uint8)) is None and lined_up(None, features(a)) == 0


def test_grades():
    assert grade(0.9, 0.9, 0.0) == "known"
    assert grade(0.5, 0.0, 0.0) == grade(0.0, 0.3, 0.0) == "hard"
    assert grade(0.1, 0.1, 0.0) == "unclear"
    assert grade(0.9, 0.9, 0.5) == "unclear"                                  # perhaps a second drone without a label


def test_photos_that_look_alike_are_used_once():
    X = np.eye(4, dtype=np.float32)[[0, 0, 1, 2, 1]]
    assert unlike([1, 0, 2, 3, 4], X) == [1, 2, 3]
    assert unlike([0, 2, 3], X, n=2) == [0, 2]
    assert unlike([0, 2, 3], X, n=0) == []
    assert unlike([0, 2, 3, 4], X, taken=[1]) == [i for i in unlike([1, 0, 2, 3, 4], X) if i != 1]      # taken ones count, but are not returned


def test_yaml_trains_on_both_folders_and_keeps_val_and_test(tmp_path):
    (tmp_path / "new").mkdir()
    write_yaml(str(tmp_path / "new"), str(tmp_path / "old"))
    d = yaml.safe_load((tmp_path / "new" / "drone.yaml").read_text())
    assert d["train"] == ["images/train", "../old/images/train"]
    assert (d["val"], d["test"]) == ("../old/images/val", "../old/images/test")
    assert d["names"][0] == "drone" and len(d["names"]) == 5


def test_a_photo_from_a_test_video_is_not_a_new_place():
    assert new_place(SAME - 1, NEAR - 0.1)
    assert not new_place(SAME, 0.1)             # details line up: the same place
    assert not new_place(0, NEAR + 0.1)         # nothing lines up, but far too similar


def test_green_share_looks_around_the_drone_not_at_it():
    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = (40, 110, 60)                      # trees, BGR
    img[90:110, 80:120] = (200, 200, 200)       # a grey drone
    assert green_share(img, 80, 90, 120, 110) > 0.95 > GREEN
    img[:] = (230, 180, 140)                    # sky
    img[90:110, 80:120] = (40, 110, 60)         # a green drone
    assert green_share(img, 80, 90, 120, 110) < 0.05
