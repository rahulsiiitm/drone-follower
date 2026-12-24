import random

import cv2
import numpy as np

from tools.paste_targets import cut_out, paste


def plane(noise=0):
    img = np.full((200, 240, 3), (210, 190, 170), np.uint8)
    if noise:
        img = np.random.default_rng(0).integers(0, 255, img.shape, np.uint8)
    cv2.rectangle(img, (80, 95), (160, 105), (20, 20, 20), -1)
    cv2.rectangle(img, (110, 80), (130, 120), (20, 20, 20), -1)
    return img


BOX = (80, 80, 161, 121)


def test_cut_out_keeps_the_whole_object():
    c = cut_out(plane(), BOX)
    assert c is not None and abs(c.shape[1] - 81) <= 3 and abs(c.shape[0] - 41) <= 3
    assert c[c.shape[0] // 2, 3, 3] > 200 and c[2, 2, 3] < 30        # wing solid, corner transparent


def test_busy_background_is_refused():
    assert cut_out(plane(noise=1), BOX) is None


def test_label_matches_the_pasted_pixels():
    c, bg = cut_out(plane(), BOX), np.full((480, 640, 3), 140, np.uint8)
    x0, y0, x1, y1 = paste(bg, c, 40, (300, 200), random.Random(1))
    ys, xs = np.nonzero(np.abs(bg.astype(int) - 140).max(2) > 25)
    assert abs(xs.min() - x0) <= 2 and abs(xs.max() + 1 - x1) <= 2 and abs(ys.min() - y0) <= 2 and abs(ys.max() + 1 - y1) <= 2
    assert max(x1 - x0, y1 - y0) == 40


def test_outside_the_image_is_refused():
    c, bg = cut_out(plane(), BOX), np.full((480, 640, 3), 140, np.uint8)
    assert paste(bg, c, 60, (620, 200), random.Random(1)) is None and (bg == 140).all()
