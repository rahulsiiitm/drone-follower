import numpy as np

from tools.eval_tracker import evaluate, iou, read_labels


def synth(n=90):
    """A dark rectangle drifting right and growing, on a textured background. Returns frames + labels."""
    rng = np.random.default_rng(0)
    bg = (rng.random((480, 640)) * 60 + 120).astype(np.uint8)
    frames, labels = [], {}
    for i in range(n):
        img = np.dstack([bg] * 3).copy()
        w, h = int(80 + 0.8 * i), int(32 + 0.32 * i)
        x, y = 150 + 3 * i, 200
        img[y:y + h, x:x + w] = (25, 25, 25)
        img[y + h // 3:y + 2 * h // 3, x + w // 3:x + 2 * w // 3] = (90, 90, 200)
        frames.append((i, img))
        if i % 5 == 0:
            labels[i] = (float(x), float(y), float(w), float(h))
    return frames, labels


def test_iou_basics():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0


def test_labels_parser(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("frame,x,y,w,h\n0,10,20,30,40\n15,12,22,30,40\n")
    assert read_labels(str(p))[15] == (12.0, 22.0, 30.0, 40.0)
    assert read_labels(str(p), center=True)[0] == (-5.0, 0.0, 30.0, 40.0)


def test_evaluate_on_synthetic_clip():
    frames, labels = synth()
    r = evaluate(frames, labels, scale_refine=True)
    assert r["scored_frames"] > 10 and r["success_iou_0.5"] >= 0.8 and not r["declared_lost"]
