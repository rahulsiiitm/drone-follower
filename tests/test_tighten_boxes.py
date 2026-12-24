import random

import cv2
import numpy as np
import pytest

from tools.tighten_boxes import fix_image, native_window, tighten


def scene(bg=(170, 160, 150), at=(300, 200), size=(20, 8), colour=(40, 40, 40), hw=(480, 640)):
    img = np.full((*hw, 3), bg, np.uint8)
    img = np.clip(img + np.random.default_rng(0).normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    x, y = at
    img[y:y + size[1], x:x + size[0]] = colour
    return cv2.GaussianBlur(img, (3, 3), 0)


@pytest.mark.parametrize("loose", [(290, 185, 330, 223), (280, 180, 325, 215), (305, 196, 345, 230)])
def test_loose_or_shifted_box_moves_onto_the_aircraft(loose):
    got = tighten(scene(), loose)
    assert got == pytest.approx((300, 200, 320, 208), abs=2.5)


def test_a_box_that_already_fits_stays():
    assert tighten(scene(), (300, 200, 320, 208)) == pytest.approx((300, 200, 320, 208), abs=2.5)


def test_nothing_to_see_is_dropped():
    assert tighten(scene(colour=(170, 160, 150)), (290, 185, 330, 223)) is None


def test_two_equal_candidates_are_dropped():
    img = scene()
    img[224:232, 300:320] = 40                                   # 16 px apart; parts closer than ~5 px count as one
    assert tighten(img, (290, 196, 330, 236)) is None


def test_a_road_through_the_window_is_not_an_aircraft():
    img = scene(colour=(170, 160, 150))
    img[:, 305:311] = 240
    assert tighten(img, (290, 185, 330, 223)) is None


def test_native_window_never_cuts_an_aircraft():
    boxes = [(900.0, 500.0, 915.0, 506.0), (1100.0, 700.0, 1120.0, 708.0)]
    for s in range(50):
        x, y = native_window(boxes, 1920, 1080, random.Random(s))
        assert 0 <= x <= 1280 and 0 <= y <= 600
        inside = [x <= b[0] and b[2] <= x + 640 and y <= b[1] and b[3] <= y + 480 for b in boxes]
        apart = [b[2] <= x or b[0] >= x + 640 or b[3] <= y or b[1] >= y + 480 for b in boxes]
        assert any(inside) and all(i or o for i, o in zip(inside, apart))


def test_fixed_frame_is_written_with_a_label_on_the_aircraft(tmp_path):
    for sub in ("in/images/train", "in/labels/train", "out/images/all", "out/labels/all"):
        (tmp_path / sub).mkdir(parents=True)
    p = tmp_path / "in/images/train/clip01_f00000.png"
    cv2.imwrite(str(p), scene(at=(1000, 600), hw=(1080, 1920)))
    (tmp_path / "in/labels/train/clip01_f00000.txt").write_text("0 %f %f %f %f\n" % (1012 / 1920, 606 / 1080, 40 / 1920, 34 / 1080))
    assert fix_image(str(tmp_path / "out"), str(p)) == "fixed"
    img = cv2.imread(str(tmp_path / "out/images/all/clip01_f00000.jpg"))
    c, x, y, w, h = map(float, (tmp_path / "out/labels/all/clip01_f00000.txt").read_text().split())
    assert img.shape == (480, 640, 3) and w * 640 == pytest.approx(20, abs=4)
    assert img[int(y * 480), int(x * 640)].mean() < 80
