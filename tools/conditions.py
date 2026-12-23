"""Bad-weather and camera effects, OpenCV only. Used to vary training images and to test a trained detector.
Strengths are kept low enough that a target a few pixels wide usually survives; boxes never move."""
import math
import random

import cv2
import numpy as np


def low_light(img, r):
    g = r.uniform(0.15, 0.5)
    x = (img.astype(np.float32) / 255) ** r.uniform(1.0, 1.5) * g * 255
    return _noise(x, r, r.uniform(2, 7))


def noise(img, r):
    return _noise(img.astype(np.float32), r, r.uniform(4, 14))


def _noise(x, r, sigma):
    gen = np.random.default_rng(r.getrandbits(32))
    return np.clip(x + gen.standard_normal(x.shape, dtype=np.float32) * sigma, 0, 255).astype(np.uint8)


def fog(img, r):
    h = img.shape[0]
    a, b = r.uniform(0.25, 0.65), r.uniform(0.15, 0.55)          # density at the top and bottom of the frame
    t = np.linspace(a, b, h, dtype=np.float32)[:, None, None]
    return np.clip(img * (1 - t) + r.uniform(150, 230) * t, 0, 255).astype(np.uint8)


def rain(img, r):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.uint8)
    slant, length = r.uniform(-0.35, 0.35), r.uniform(0.02, 0.05) * h
    for _ in range(int(r.uniform(0.0006, 0.002) * h * w)):
        x, y = r.randrange(w), r.randrange(h)
        cv2.line(layer, (x, y), (int(x + slant * length), int(y + length)), r.randint(90, 200), 1)
    layer = cv2.GaussianBlur(layer, (3, 3), 0).astype(np.float32)[..., None]
    return np.clip(img * r.uniform(0.7, 0.95) + layer * 0.55, 0, 255).astype(np.uint8)


def motion_blur(img, r):
    k = r.choice((3, 5, 7))
    a, c = r.uniform(0, math.pi), k // 2
    ker = np.zeros((k, k), np.float32)
    dx, dy = math.cos(a) * c, math.sin(a) * c
    cv2.line(ker, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0, 1)
    return cv2.filter2D(img, -1, ker / ker.sum())


def defocus(img, r):
    return cv2.GaussianBlur(img, (0, 0), r.uniform(0.6, 1.5))


def glare(img, r):
    h, w = img.shape[:2]
    y, x = np.ogrid[:h, :w]
    d2 = ((x - r.uniform(0, w)) ** 2 + (y - r.uniform(0, h * 0.6)) ** 2) / (r.uniform(0.12, 0.35) * max(h, w)) ** 2
    s = np.exp(-d2.astype(np.float32))[..., None] * r.uniform(100, 200)
    return np.clip(img + s, 0, 255).astype(np.uint8)


def compress(img, r):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, r.randint(25, 60)])[1], cv2.IMREAD_COLOR)


CONDITIONS = {"low_light": low_light, "noise": noise, "fog": fog, "rain": rain, "motion_blur": motion_blur,
              "defocus": defocus, "glare": glare, "compress": compress}


class ConditionAugment:
    """Takes the place of ultralytics' Albumentations step (that package is not installed, so the step did
    nothing). Module-level class, so Windows dataloader workers can unpickle it."""

    def __init__(self, p=0.35, **_):
        self.p = 0.35 if p == 1.0 else p        # ultralytics passes p=1.0 for its own class

    def __call__(self, labels):
        if random.random() < self.p:
            for name in random.sample(sorted(CONDITIONS), 2 if random.random() < 0.25 else 1):
                labels["img"] = CONDITIONS[name](labels["img"], random)
            labels["img"] = np.ascontiguousarray(labels["img"])
        return labels
