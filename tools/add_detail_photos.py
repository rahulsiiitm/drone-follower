"""Add unused photos of drones in front of trees, buildings and ground to the training set.

    python -m tools.add_detail_photos --base datasets/drone5c --out datasets/drone5d

The detector misses about 2% of drones against plain sky but 16% in front of detail. --out holds only the new
training photos; its drone.yaml trains on both folders and keeps the val and test photos of --base, so scores stay
comparable. A photo with a drone is used when
  * there are clear edges around the drone (a detailed background) and the drone is 6 to 200 px long
  * it has no added black and white dots (part of Seraphim is degraded on purpose)
  * it does not show the same picture or place as a val/test photo, even mirrored, tilted or cropped, and is not
    so similar to one that it probably comes from the same video
  * the current detector finds every labelled drone, in the whole photo or zoomed in, and no other clear drone.
    Photos that fail only this last test go to unclear.txt; those listed in --reviewed (checked by eye) are used
Photos without a drone but with a detailed background are added too, so that trees do not come to mean "drone".
Then continue training from the current weights:
    python -m tools.train_detector --data datasets/drone5d/drone.yaml --model runs/detect/drone_v2/weights/best.pt --name drone_v3 --epochs 15
"""
import argparse
import collections
import csv
import hashlib
import os
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np

from tools.build_detector_dataset import CLASSES, chunks, index, read_bytes, usable, write_chunk

DETAIL = 12          # mean edge strength around a target from which its background counts as detailed
SIDE = (6, 200)      # longest side of a drone, px in a 640 px wide frame
DOTS = 0.001         # share of isolated dots in the smooth parts of a photo; more means added noise
SAME = 8             # details that line up between two photos of the same place
NEAR = 0.65          # similarity to a val/test photo above which most pairs come from the same video
ALIKE = 0.85         # similarity above which two new photos are too much alike to use both
VARIED = 0.65        # same, for photos that only add variety: the detector handles them and there is no green around
GREEN = 0.5          # share of green around a drone from which it counts as in front of trees or grass

flat = lambda parts: [x for p in parts for x in p]
photo_id = lambda r: r.src + "/" + os.path.basename(r.key)


def decode(where, key, colour=False):
    return cv2.imdecode(np.frombuffer(read_bytes(where, key), np.uint8), cv2.IMREAD_COLOR if colour else cv2.IMREAD_GRAYSCALE)


def fit(img, side, grow=True):
    s = side / max(img.shape[:2])
    if s >= 1 and not grow:
        return img
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def corners(b, W, H):
    return (b[1] - b[3] / 2) * W, (b[2] - b[4] / 2) * H, (b[1] + b[3] / 2) * W, (b[2] + b[4] / 2) * H


# ---- which photos have a detailed background ----

def edge_map(g):
    g = cv2.medianBlur(g, 3).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def edges_around(g, x0, y0, x1, y1):
    """Mean edge strength around a box, the box itself left out."""
    H, W = g.shape
    e = max(x1 - x0, y1 - y0) * 0.8 + 8
    X0, Y0, X1, Y1 = int(max(0, x0 - e)), int(max(0, y0 - e)), int(min(W, x1 + e)), int(min(H, y1 + e))
    G = edge_map(g[Y0:Y1, X0:X1])
    out = np.ones(G.shape, bool)
    out[max(0, int(y0 - Y0 - 3)):int(y1 - Y0 + 4), max(0, int(x0 - X0 - 3)):int(x1 - X0 + 4)] = False
    return float(G[out].mean()) if out.any() else 0.0


def dot_share(g, b=32):
    """Share of isolated dots in the smoothest quarter of a photo. Real grass or gravel has none there, added noise does."""
    H, W = (v // b * b for v in g.shape)
    mean = lambda a: a[:H, :W].reshape(H // b, b, W // b, b).mean((1, 3))
    G, dots = mean(edge_map(g)), mean((cv2.absdiff(g, cv2.medianBlur(g, 3)) > 35).astype(np.float32))
    real = (G > 0.15) | (dots > 0)                                   # leave out black or grey borders
    return float(dots[real & (G <= np.percentile(G[real], 25))].mean()) if real.any() else 0.0


def green_share(img, x0, y0, x1, y1):
    """Share of green (trees, grass) around a box, the box itself left out."""
    H, W = img.shape[:2]
    e = max(x1 - x0, y1 - y0) * 0.8 + 8
    X0, Y0, X1, Y1 = int(max(0, x0 - e)), int(max(0, y0 - e)), int(min(W, x1 + e)), int(min(H, y1 + e))
    b, g, r = np.moveaxis(img[Y0:Y1, X0:X1].astype(np.int16), 2, 0)
    green = (2 * g - b - r > 12) & (g >= r - 4)
    out = np.ones(green.shape, bool)
    out[max(0, int(y0 - Y0 - 3)):int(y1 - Y0 + 4), max(0, int(x0 - X0 - 3)):int(x1 - X0 + 4)] = False
    return float(green[out].mean()) if out.any() else 0.0


def background(where, key, boxes):
    """None if the background is plain or the photo is full of added dots, else how green it is (0 to 1)."""
    img = decode(where, key, colour=True)
    if img is None:
        return None
    im = fit(img, 640, grow=False)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    px = [corners(b, W, H) for b in boxes]
    drones = [p for b, p in zip(boxes, px) if b[0] == 0]
    if drones:
        px = [p for p in drones if SIDE[0] <= max(p[2] - p[0], p[3] - p[1]) <= SIDE[1]]
    elif not px:
        px = [(0, 0, 0, 0)] if edge_map(g).mean() >= DETAIL else []
    if not any(p == (0, 0, 0, 0) or edges_around(g, *p) >= DETAIL for p in px) or dot_share(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) > DOTS:
        return None
    return max(green_share(im, *p) for p in px)


def _background_chunk(items):
    cv2.setNumThreads(1)
    return [background(*i) for i in items]


# ---- which photos look like a val/test photo ----

def _small_chunk(items):
    cv2.setNumThreads(1)
    out = np.full((len(items), 320, 320, 3), 114, np.uint8)
    for o, i in zip(out, items):
        im = cv2.medianBlur(fit(decode(*i, colour=True), 320), 3)[:320, :320]
        y, x = (320 - im.shape[0]) // 2, (320 - im.shape[1]) // 2
        o[y:y + im.shape[0], x:x + im.shape[1]] = im[..., ::-1]
    return out


def describe(ex, items, mirror=False):
    """One vector per photo from the first layers of the stock network, to find similar photos. mirror: also mirrored."""
    import torch
    from ultralytics import YOLO
    net, out = YOLO("yolo26s.pt").model.model[:11].cuda().half().eval(), ([], [])
    with torch.no_grad():
        for part in ex.map(_small_chunk, chunks(items, 64)):
            x = torch.from_numpy(part).cuda().permute(0, 3, 1, 2).half() / 255
            for o, f in zip(out, (x, x.flip(3)) if mirror else (x,)):
                for layer in net:
                    f = layer(f)
                o.append(torch.cat([f.float().mean((2, 3)), f.float().std((2, 3))], 1))
    return torch.cat(out[0] + out[1])


def features(g):
    """Positions and descriptions of up to 300 details."""
    k, d = cv2.SIFT_create(nfeatures=300, contrastThreshold=0.02).detectAndCompute(g, None)
    return (np.float32([p.pt for p in k]), d.astype(np.uint8)) if d is not None and len(k) >= 8 else None


def lined_up(a, b):
    """How many details of two photos agree on one shift, rotation and scale."""
    if a is None or b is None:
        return 0
    m = cv2.BFMatcher().knnMatch(a[1].astype(np.float32), b[1].astype(np.float32), k=2)
    m = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(m) < 6:
        return 0
    A, ok = cv2.estimateAffinePartial2D(a[0][[x.queryIdx for x in m]], b[0][[x.trainIdx for x in m]], method=cv2.RANSAC, ransacReprojThreshold=4)
    return int(ok.sum()) if A is not None and 0.3 < np.hypot(A[0, 0], A[1, 0]) < 3.3 else 0


def _feature_chunk(items):
    cv2.setNumThreads(1)
    return [features(cv2.medianBlur(fit(decode(*i), 320), 3)) for i in items]


def _match_chunk(jobs):
    cv2.setNumThreads(1)
    out = []
    for item, near in jobs:
        g = cv2.medianBlur(fit(decode(*item), 320), 3)
        own = [features(v) for v in (g, g[:, ::-1].copy())]
        n = [lined_up(own[mirrored], f) for f, mirrored in near]
        out.append((max(n), int(np.argmax(n))))
    return out


def same_place(ex, items, held, near=6):
    """Per item: (details that line up with the best matching held photo, index of that photo, similarity of the most
    similar held photo), plus the item vectors."""
    import torch
    X, Y = describe(ex, items), describe(ex, held, mirror=True)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X, Y = (torch.nn.functional.normalize((t - mu) / sd, dim=1) for t in (X, Y))
    top = [(x @ Y.T).topk(near, 1) for x in X.split(2048)]
    like, idx = (torch.cat([t[k] for t in top]).cpu().numpy() for k in (0, 1))
    n = len(held)
    need = sorted({j % n for j in idx.ravel().tolist()})
    feats = dict(zip(need, flat(ex.map(_feature_chunk, chunks([held[j] for j in need], 50)))))
    jobs = ((i, [(feats[j % n], int(j >= n)) for j in row]) for i, row in zip(items, idx.tolist()))
    best = flat(ex.map(_match_chunk, chunks(list(jobs), 40)))
    return [(b, int(row[k]) % n, float(l[0])) for (b, k), row, l in zip(best, idx, like)], X.cpu().numpy()


def new_place(details, similarity):
    """Lined-up details catch the same picture and place; similarity catches other frames of the same video, and
    copies of smooth pictures (a few birds in the sky), which have too few details to line up."""
    return details < SAME and similarity <= NEAR


# ---- are the labels right ----

def _overlap(b, Q):
    i = np.clip(np.minimum(Q[:, 2], b[2]) - np.maximum(Q[:, 0], b[0]), 0, None) * np.clip(np.minimum(Q[:, 3], b[3]) - np.maximum(Q[:, 1], b[1]), 0, None)
    return i / ((Q[:, 2] - Q[:, 0]) * (Q[:, 3] - Q[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def _views(r):
    """The photo at 640 px, its drone boxes, and per drone a zoomed view with the box in it."""
    im = decode(r.where, r.key, colour=True)
    H, W = im.shape[:2]
    small, boxes, zooms = fit(im, 640, grow=False), [], []
    s = small.shape[1] / W
    for b in (np.array(corners(b, W, H)) for b in r.boxes if b[0] == 0):
        half, cx, cy = max(2 * max(b[2] - b[0], b[3] - b[1]), 28 / s), (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x, y = int(max(0, cx - half)), int(max(0, cy - half))
        c = im[y:int(min(H, cy + half)) + 1, x:int(min(W, cx + half)) + 1]
        boxes.append(b * s)
        zooms.append((fit(c, 320), (b - (x, y, x, y)) * 320 / max(c.shape[:2])))
    return small, boxes, zooms


def look_again(recs, weights, batch=16):
    """Per photo: (confidence of the least sure labelled drone in the whole photo, same when zoomed in,
    confidence of the clearest "drone" without a label, its box in the 640 px photo or None)."""
    from ultralytics import YOLO
    model, out = YOLO(weights), []
    see = lambda ims, size: [(p.boxes.xyxy.cpu().numpy(), p.boxes.conf.cpu().numpy()) for p in
                             model.predict(ims, imgsz=size, conf=0.05, classes=[0], quantize=16, verbose=False, device=0)]
    sure = lambda b, Q, c: float(max(c[_overlap(b, Q) >= 0.5], default=0.0)) if len(Q) else 0.0
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(8) as ex:
        for part in _ahead(ex, recs, batch):
            whole = see([v[0] for v in part], 640)
            zooms = [z for v in part for z in v[2]]
            zoomed = iter(flat(see([z[0] for z in q], 320) for q in chunks(zooms, 32)))
            for (_, boxes, zs), (Q, c) in zip(part, whole):
                free = [k for k in range(len(Q)) if not any(_overlap(b, Q[k:k + 1])[0] >= 0.3 for b in boxes)]
                k = max(free, key=lambda k: c[k], default=None)
                out.append((min((sure(b, Q, c) for b in boxes), default=1.0), min((sure(z[1], *next(zoomed)) for z in zs), default=1.0),
                            0.0 if k is None else float(c[k]), None if k is None else Q[k].tolist()))
    return out


def _ahead(ex, recs, batch, depth=10):
    """Load batches in the background, only a few ahead of the GPU."""
    todo, waiting = iter(chunks(recs, batch)), collections.deque()
    for q in todo:
        waiting.append(ex.submit(lambda q: [_views(r) for r in q], q))
        if len(waiting) >= depth:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


# ---- choose and write ----

def unlike(ids, X, limit=ALIKE, n=None, taken=()):
    """ids in the given order without photos that are too much alike a taken one or an earlier one; at most n."""
    K, k, out = np.concatenate([X[list(taken)], np.zeros_like(X[ids])]), len(taken), []
    for i in ids:
        if len(out) == n:
            break
        if k and float((K[:k] @ X[i]).max()) > limit:
            continue
        K[k] = X[i]
        k += 1
        out.append(i)
    return out


def grade(whole, zoomed, extra):
    """unclear: a label nobody confirms, or a clear drone without a label. hard: right, but the detector is not sure."""
    if max(whole / 0.35, zoomed / 0.25) < 1 or extra >= 0.4:
        return "unclear"
    return "hard" if whole < 0.6 else "known"


def write_yaml(out, base):
    b = os.path.relpath(base, out).replace("\\", "/")
    with open(os.path.join(out, "drone.yaml"), "w") as f:
        f.write("# no path: key, so ultralytics resolves images relative to this file\n"
                "train:\n  - images/train\n  - %s/images/train\nval: %s/images/val\ntest: %s/images/test\nnames:\n" % (b, b, b))
        f.writelines("  %d: %s\n" % t for t in enumerate(CLASSES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--base", default="datasets/drone5c")
    ap.add_argument("--out", default="datasets/drone5d")
    ap.add_argument("--weights", default="runs/detect/drone_v2/weights/best.pt")
    ap.add_argument("--reviewed", default="tools/detail_photos_reviewed.txt", help="unclear photos that were checked by eye")
    ap.add_argument("--known", type=int, default=2200, help="photos the detector already handles, for variety")
    ap.add_argument("--empty", type=int, default=1500, help="photos without a drone")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("%s already exists; choose another --out" % a.out)
    rng, count = random.Random(0), collections.Counter
    with open(os.path.join(a.base, "manifest.csv"), encoding="utf-8") as f:
        man = list(csv.DictReader(f))
    used, videos = {(r["source"], r["original"]) for r in man}, {r["group"] for r in man if r["split"] != "train"}
    held = [("", "%s/images/%s/%s.jpg" % (a.base, r["split"], r["name"])) for r in man if r["split"] != "train" and r["source"] != "far"]
    recs = [r for r in index(a.root) if r.src != "purdue" and (r.src, r.key) not in used and r.group not in videos and usable(r.boxes, r.src)]
    has_drone = lambda r: any(b[0] == 0 for b in r.boxes)
    empty = [r for r in recs if not has_drone(r)]
    recs = [r for r in recs if has_drone(r)] + rng.sample(empty, min(len(empty), 6 * a.empty))
    print("unused photos", dict(count(r.src for r in recs)), flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        recs.sort(key=lambda r: (r.where, r.key))
        green = flat(ex.map(_background_chunk, chunks([(r.where, r.key, r.boxes) for r in recs], 200)))
        recs, green = [r for r, g in zip(recs, green) if g is not None], [g for g in green if g is not None]
        print("detailed background, clean", dict(count((r.src, "drone" if has_drone(r) else "empty") for r in recs)), flush=True)
        best, X = same_place(ex, [(r.where, r.key) for r in recs], held)
    keep = [i for i, (n, _, like) in enumerate(best) if new_place(n, like)]
    print("dropped, same place as a val/test photo:", sum(b[0] >= SAME for b in best), "| only very similar to one:",
          sum(b[0] < SAME for b in best) - len(keep), flush=True)
    recs, green, X = [recs[i] for i in keep], [green[i] for i in keep], X[keep]
    seen = look_again(recs, a.weights)
    pools = collections.defaultdict(list)
    for i, (r, s) in enumerate(zip(recs, seen)):
        pools[grade(*s[:3]) if has_drone(r) else "empty"].append(i)
    print({k: len(v) for k, v in pools.items()}, flush=True)
    reviewed = set()
    if os.path.exists(a.reviewed):
        with open(a.reviewed) as f:
            reviewed = {l.strip() for l in f}
    for v in pools.values():
        rng.shuffle(v)
    pools["empty"].sort(key=lambda i: (seen[i][2] < 0.1, green[i] < GREEN))      # first where the detector claims a drone
    good = [i for i in pools["unclear"] if photo_id(recs[i]) in reviewed]
    drones, leafy = unlike(good + pools["hard"], X), lambda i: green[i] >= GREEN
    more = unlike([i for i in pools["known"] if leafy(i)], X, n=a.known, taken=drones)       # what a leader is seen against
    more += unlike([i for i in pools["known"] if not leafy(i)], X, VARIED, a.known - len(more), drones + more)
    kinds = [("checked by eye", good), ("hard", pools["hard"]), ("known", more), ("in front of green", [i for i in drones + more if leafy(i)])]
    drones += more
    chosen = drones + unlike(pools["empty"], X, n=a.empty)
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(a.out, sub, "train"))
    items = [("train", "%s_%s" % (recs[i].src, hashlib.md5((recs[i].where + recs[i].key).encode()).hexdigest()[:12]), recs[i], False) for i in chosen]
    items.sort(key=lambda t: (t[2].where, t[2].key))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = flat(ex.map(write_chunk, [(a.out, c) for c in chunks(items, 100)]))
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["split", "name", "source", "category", "group", "original"], *rows])
    with open(os.path.join(a.out, "unclear.txt"), "w") as f:
        f.writelines(sorted("%s whole %.2f zoomed %.2f extra %.2f\n" % (photo_id(recs[i]), *seen[i][:3]) for i in pools["unclear"] if i not in set(good)))
    write_yaml(a.out, a.base)
    print("new training photos", len(rows), dict(count("%s/%s" % (r[2], r[3]) for r in rows)), "->", a.out)
    print("photos with drones", len(drones), {k: len(set(v) & set(drones)) for k, v in kinds})


if __name__ == "__main__":
    main()
