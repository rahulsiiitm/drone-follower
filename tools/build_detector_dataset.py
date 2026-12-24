"""Build the balanced drone / bird / airplane / helicopter / other dataset from Seraphim, MBAOD, AOD-4 and Purdue.

    python -m tools.build_detector_dataset --root datasets --out datasets/drone5c

Inputs under --root: raw/seraphim (zips), "raw/aod4/AOD 4.zip", extracted/mbaod (clean images + YOLOv8 labels),
extracted/purdue_[0-9]* (tools.prepare_purdue_yolo output) and extracted/purdue_tight (tools.tighten_boxes output). Zips are read in place, nothing else is extracted.
  * labels are remapped to CLASSES; images without a target are kept as "clutter" (empty label file)
  * near-duplicates are dropped; images whose near-identical twin has a different class are dropped too
  * images from one video, original or clip stay in one split, and any training image that still looks like a
    val/test image is removed (val is cleaned against test the same way)
  * images whose labelled drone cannot be seen (lost in cloud or haze) are dropped, they only teach false alarms
  * "far" sheets, 3x3 grids of shrunken images, add tiny birds and aircraft so that tiny does not mean drone
  * each bucket is filled round-robin over videos, so one long video cannot dominate
"""
import argparse
import collections
import csv
import functools
import glob
import hashlib
import os
import random
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np

CLASSES = ["drone", "bird", "airplane", "helicopter", "other"]   # other = kite, parachute
AOD4 = {0: 2, 1: 1, 2: 0, 3: 3}                                  # checked against its COCO file
MBAOD = {0: 2, 1: 1, 2: 3, 3: 4, 4: 4, 5: 0}
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}
QUOTA = {"seraphim/drone": 8500, "mbaod/drone": 4500, "aod4/drone": 1500, "purdue/drone": 3500,
         "bird": 7500, "airplane": 2000, "helicopter": 2000, "other": 2000, "clutter": 1500}
PURDUE_CLUTTER = 1200
FAR_SHEETS = 600
FAR_CELLS = ["bird"] * 5 + ["airplane", "helicopter", "other", "drone"]
MIN_CONTRAST = 10       # grey levels between a drone and its surroundings; below this it cannot be seen

Rec = collections.namedtuple("Rec", "src where key boxes group")  # where = zip path or "", key = member or file path


def parse_label(text, cmap):
    """YOLO text -> [(cls, x, y, w, h)] clipped to the image. Polygon rows become their bounding box."""
    out = []
    for line in text.splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        v = [float(t) for t in p[1:]]
        if len(v) == 4:
            x0, y0, x1, y1 = v[0] - v[2] / 2, v[1] - v[3] / 2, v[0] + v[2] / 2, v[1] + v[3] / 2
        else:
            x0, y0, x1, y1 = min(v[0::2]), min(v[1::2]), max(v[0::2]), max(v[1::2])
        x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1)
        if x1 > x0 and y1 > y0:
            out.append((cmap[int(float(p[0]))], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
    return out


def usable(boxes, src, min_px=3):
    """Reject images with a box too small to see at 640 px, and catalogue shots where the drone fills the frame."""
    if any(min(b[3], b[4]) * 640 < min_px for b in boxes):
        return False
    return not (src == "seraphim" and any((b[3] * b[4]) ** 0.5 > 0.65 for b in boxes))


def category(boxes):
    c = {b[0] for b in boxes}
    return CLASSES[min(c)] if c else "clutter"


def bucket(src, boxes):
    c = category(boxes)
    return src + "/drone" if c == "drone" else c


def group_name(src, stem):
    """Images sharing this name come from the same video / original and must stay in one split."""
    if src == "purdue":
        return "purdue:" + stem[:6]
    base = re.split(r"_(?:jpg|jpeg|png)\.rf\.", stem)[0]
    if src == "mbaod":                                   # numbered in source order: keep neighbours together
        m = re.match(r"([A-Za-z]+)_(\d+)", base)
        return "mbaod:%s:%d" % (m.group(1), int(m.group(2)) // 40) if m else "mbaod:" + base
    if src == "aod4":
        video = re.sub(r"[-_ ]*\d+$", "", base)
        return "aod4:" + (video if len(video) > 3 else base)
    return src + ":" + stem


def _mbaod_rec(base, sp, f):
    with open("%s/Annotations/YOLOv8/%s/labels/%s.txt" % (base, sp, f[:-4])) as h:
        return Rec("mbaod", "", "%s/Images/%s/%s" % (base, sp, f), parse_label(h.read(), MBAOD), group_name("mbaod", f[:-4]))


def index(root):
    recs = []
    lz = zipfile.ZipFile(os.path.join(root, "raw/seraphim/train/labels/batch_001.zip"))
    lab = {n[:-4]: n for n in lz.namelist() if n.endswith(".txt")}
    for zp in sorted(glob.glob(os.path.join(root, "raw/seraphim/train/images/*.zip"))):
        for n in zipfile.ZipFile(zp).namelist():
            if n.endswith(".jpg") and n[:-4] in lab:
                recs.append(Rec("seraphim", zp, n, parse_label(lz.read(lab[n[:-4]]).decode(), {0: 0}), group_name("seraphim", n[:-4])))
    zp = os.path.join(root, "raw/aod4/AOD 4.zip")
    z = zipfile.ZipFile(zp)
    names = set(z.namelist())
    for n in sorted(names):
        m = re.match(r"AOD 4/Images/(\w+)/(.+)\.jpg$", n)
        ln = m and "AOD 4/Annotations/YOLOv8 format/%s/labels/%s.txt" % m.groups()
        if ln in names:
            recs.append(Rec("aod4", zp, n, parse_label(z.read(ln).decode(), AOD4), group_name("aod4", m.group(2))))
    base = os.path.join(root, "extracted/mbaod/MBAOD")
    for sp in sorted(os.listdir(base + "/Images")):
        with ThreadPoolExecutor(16) as ex:                # 35k small files: slow one by one on Windows
            recs += ex.map(functools.partial(_mbaod_rec, base, sp), sorted(os.listdir("%s/Images/%s" % (base, sp))))
    return recs + purdue_recs(root, "purdue_tight")


def purdue_recs(root, folder):
    recs = []
    for p in sorted(glob.glob(os.path.join(root, "extracted", folder, "images/*/*.jpg"))):
        p = p.replace("\\", "/")
        with open(p.replace("/images/", "/labels/")[:-4] + ".txt") as h:
            recs.append(Rec("purdue", "", p, parse_label(h.read(), {0: 0}), group_name("purdue", os.path.basename(p)[:-4])))
    return recs


def purdue_frames(root):
    """Full frames to cut aircraft-free windows from. Only frames whose labels were confirmed by tools.tighten_boxes:
    if a label misses its aircraft, the "empty" window could contain it."""
    good = {os.path.basename(r.key) for r in purdue_recs(root, "purdue_tight")}
    return [r for r in purdue_recs(root, "purdue_[0-9]*") if not r.key.endswith("_zoom.jpg") and os.path.basename(r.key) in good]


_zips = {}


def read_bytes(where, key):
    if not where:
        with open(key, "rb") as f:
            return f.read()
    if where not in _zips:
        _zips[where] = zipfile.ZipFile(where)
    return _zips[where].read(key)


def _dhash(g, margin):
    g = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (g[:, 1:] > g[:, :-1] + margin).ravel()


def hash_chunk(items):
    """(frame hash, main object hash, file digest, drone visibility) per image, or None if it cannot be decoded."""
    cv2.setNumThreads(1)
    out = []
    for where, key, boxes in items:
        raw = read_bytes(where, key)
        g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            out.append(None)
            continue
        seen = visibility(g, boxes)
        g = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        obj = np.zeros(256, bool)
        if boxes:
            H, W = g.shape
            _, x, y, w, h = label_vec(boxes)
            r = max(w * W, h * H, 12) * 0.65
            obj = _dhash(g[max(0, int(y * H - r)):int(y * H + r) + 1, max(0, int(x * W - r)):int(x * W + r) + 1], 0)
        out.append((_dhash(g, 1), obj, hashlib.md5(raw).digest(), seen))
    return out


def visibility(g, boxes):
    """Lowest contrast (grey levels) of any drone box against its surroundings; 255 without drones."""
    H, W = g.shape
    g, low = cv2.GaussianBlur(g, (3, 3), 0), 255.0
    for c, x, y, w, h in boxes:
        if c == 0:
            cut = lambda k: g[max(0, int((y - h * k) * H)):int((y + h * k) * H) + 1, max(0, int((x - w * k) * W)):int((x + w * k) * W) + 1].astype(np.int16)
            low = min(low, float(np.percentile(np.abs(cut(0.5) - np.median(cut(1.5))), 95)))
    return low


def label_vec(boxes):
    if not boxes:
        return (-1, 0, 0, 0, 0)
    return max(boxes, key=lambda b: b[3] * b[4])


def similar_pairs(H, O, L, device, chunk=512):
    """Yield (i, j, duplicate, conflict) arrays, i < j, for same-looking images. Plain skies all hash alike, so
    for low-texture frames the main object must also match in place, plus class or appearance (O = object hashes)."""
    import torch
    X, Y = (torch.tensor(h, device=device, dtype=torch.float32) * 2 - 1 for h in (H, O))
    L = torch.tensor(L, device=device, dtype=torch.float32)
    bits = torch.tensor(H.sum(1), device=device)
    tex = (bits > 40) & (bits < 216)
    for s in range(0, len(H), chunk):
        e = min(len(H), s + chunk)
        ham, obj = (256 - X[s:e] @ X.T) / 2, (256 - Y[s:e] @ Y.T) / 2
        d = torch.cdist(L[s:e, 1:], L[:, 1:], p=float("inf"))
        both = tex[s:e, None] & tex[None]
        same_box = (ham <= 12) & (d < 0.03)
        same_cls = L[s:e, None, 0] == L[None, :, 0]          # boxes for one photo differ a little between datasets
        i, j = (((ham <= 24) & both) | (same_box & (obj <= 60)) | ((ham <= 12) & (d < 0.06) & same_cls)).nonzero(as_tuple=True)
        keep = i + s < j
        i, j = i[keep], j[keep]
        differ = L[i + s, 0] != L[j, 0]
        dup = same_box[i, j] & (both[i, j] | (obj[i, j] <= 35)) & ~differ
        conflict = differ & (ham[i, j] <= 6) & (d[i, j] < 0.02) & (obj[i, j] <= 25)
        yield tuple(t.cpu().numpy() for t in (i + s, j, dup, conflict))


def split_of(name, size, big=400):
    """Stable random split per video / original; very large groups go to train."""
    if size > big:
        return "train"
    u = int(hashlib.md5(name.encode()).hexdigest()[:8], 16) / 2 ** 32
    return "test" if u < SPLITS["test"] else "val" if u < SPLITS["test"] + SPLITS["val"] else "train"


def purdue_split(group):
    n = int(re.search(r"(\d+)$", group).group(1))
    return "train" if n % 5 else ("test" if n % 10 == 0 else "val")


def pick(ids, groups, n, rng):
    """Up to n ids, round-robin over groups."""
    by = collections.defaultdict(list)
    for i in ids:
        by[groups[i]].append(i)
    order = []
    for g in sorted(by):
        rng.shuffle(by[g])
        order += [(rank, rng.random(), i) for rank, i in enumerate(by[g])]
    return [i for _, _, i in sorted(order)[:n]]


def empty_window(boxes, W, H, rng, w=640, h=480, pad=40, tries=30):
    """Top-left of a w x h window containing no labelled target, or None."""
    if W < w or H < h:
        return None
    px = [((b[1] - b[3] / 2) * W - pad, (b[2] - b[4] / 2) * H - pad, (b[1] + b[3] / 2) * W + pad, (b[2] + b[4] / 2) * H + pad) for b in boxes]
    for _ in range(tries):
        x, y = rng.randint(0, W - w), rng.randint(0, H - h)
        if all(x + w <= a or x >= c or y + h <= b or y >= d for a, b, c, d in px):
            return x, y
    return None


def write_chunk(job):
    out, items = job
    cv2.setNumThreads(1)
    rows = []
    for split, name, r, clutter in items:
        raw = read_bytes(r.where, r.key)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        boxes = r.boxes
        if clutter:
            win = empty_window(r.boxes, img.shape[1], img.shape[0], random.Random(name))
            if win is None:
                continue
            img, boxes, raw = img[win[1]:win[1] + 480, win[0]:win[0] + 640], [], None
        s = 1280 / max(img.shape[:2])
        if s < 1:
            img, raw = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), None
        if raw is None:
            raw = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        with open(os.path.join(out, "images", split, name + ".jpg"), "wb") as f:
            f.write(raw)
        with open(os.path.join(out, "labels", split, name + ".txt"), "w") as f:
            f.writelines("%d %.6f %.6f %.6f %.6f\n" % b for b in boxes)
        rows.append((split, name, r.src, "clutter" if clutter else category(boxes), r.group, r.key))
    return rows


def far_sheet(job):
    """One 960x960 sheet of nine shrunken images: targets end up a third of their size in a 640 px frame."""
    out, split, name, recs = job
    cv2.setNumThreads(1)
    sheet, lines = np.full((960, 960, 3), 114, np.uint8), []
    for k, r in enumerate(recs):
        img = cv2.imdecode(np.frombuffer(read_bytes(r.where, r.key), np.uint8), cv2.IMREAD_COLOR)
        s = 320 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)[:320, :320]
        h, w = img.shape[:2]
        x0, y0 = k % 3 * 320 + (320 - w) // 2, k // 3 * 320 + (320 - h) // 2
        sheet[y0:y0 + h, x0:x0 + w] = img
        lines += ["%d %.6f %.6f %.6f %.6f\n" % (c, (x0 + x * w) / 960, (y0 + y * h) / 960, bw * w / 960, bh * h / 960) for c, x, y, bw, bh in r.boxes]
    cv2.imwrite(os.path.join(out, "images", split, name + ".jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(out, "labels", split, name + ".txt"), "w") as f:
        f.writelines(lines)
    return split, name, "far", "far", name, "sheet"


def far_ok(boxes):
    """Targets must stay visible (4 px) after shrinking to a third, and at least one must become small."""
    side = [max(b[3], b[4]) * 640 for b in boxes]
    return bool(side) and min(min(b[3], b[4]) * 640 for b in boxes) >= 12 and min(side) <= 72


def chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--out", default="datasets/drone5c")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seraphim-pool", type=int, default=25000, help="random Seraphim images considered")
    ap.add_argument("--scale", type=float, default=1.0, help="shrink every quota (trial builds)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("%s already exists; choose another --out" % a.out)
    rng = random.Random(a.seed)
    recs = index(a.root)
    print("indexed", dict(collections.Counter(r.src for r in recs)), flush=True)
    recs = [r for r in recs if usable(r.boxes, r.src)]
    print("usable ", dict(collections.Counter(r.src for r in recs)), flush=True)
    ser = [r for r in recs if r.src == "seraphim"]
    recs = [r for r in recs if r.src != "seraphim"] + rng.sample(ser, min(len(ser), a.seraphim_pool))
    with ProcessPoolExecutor(a.workers) as ex:
        hs = [h for part in ex.map(hash_chunk, chunks([(r.where, r.key, r.boxes) for r in recs], 200)) for h in part]
        ok = [i for i, h in enumerate(hs) if h is not None]
        print("hashed", len(ok), "undecodable", len(hs) - len(ok), flush=True)
        recs, H, O = [recs[i] for i in ok], np.array([hs[i][0] for i in ok]), np.array([hs[i][1] for i in ok])
        L = np.array([label_vec(r.boxes) for r in recs], dtype=np.float32)
        import torch
        size = collections.Counter(r.group for r in recs)
        split = [purdue_split(r.group) if r.src == "purdue" else split_of(r.group, size[r.group]) for r in recs]
        rank = np.array([{"train": 0, "val": 1, "test": 2}[s] for s in split])
        dup, conflict, leak = (np.zeros(len(recs), bool) for _ in range(3))
        kept = {}
        for i in sorted(range(len(recs)), key=lambda i: -rank[i]):       # byte-identical files: keep test, then val
            dup[i] = kept.setdefault(hs[ok[i]][2], i) != i
        for i, j, is_dup, is_conf in similar_pairs(H, O, L, "cuda" if torch.cuda.is_available() else "cpu"):
            conflict[i[is_conf]] = conflict[j[is_conf]] = True
            leak[i[rank[i] < rank[j]]] = True                 # the copy in the lower split goes, test is untouched
            leak[j[rank[j] < rank[i]]] = True
            same = is_dup & (rank[i] == rank[j])
            for a_, b_ in zip(i[same].tolist(), j[same].tolist()):
                if not dup[a_]:
                    dup[b_] = True
        unseen = np.array([hs[i][3] < MIN_CONTRAST for i in ok])
        gone = dup | conflict | leak | unseen
        print("dropped: duplicates", int(dup.sum()), "| label conflicts", int(conflict.sum()),
              "| too similar to val/test", int((leak & ~dup & ~conflict).sum()),
              "| drone not visible", dict(collections.Counter(recs[i].src for i in np.flatnonzero(unseen))), flush=True)
        pools = collections.defaultdict(list)
        for i, r in enumerate(recs):
            if not gone[i]:
                pools[bucket(r.src, r.boxes), split[i]].append(i)
        groups, items = [r.group for r in recs], []
        for b, q in QUOTA.items():
            for sp, frac in SPLITS.items():
                for i in pick(pools[b, sp], groups, int(q * frac * a.scale), rng):
                    r = recs[i]
                    items.append((sp, "%s_%s" % (r.src, hashlib.md5((r.where + r.key).encode()).hexdigest()[:12]), r, False))
        full = purdue_frames(a.root)
        for sp, frac in SPLITS.items():
            for i in pick([i for i, r in enumerate(full) if purdue_split(r.group) == sp], [r.group for r in full], int(PURDUE_CLUTTER * frac * a.scale), rng):
                items.append((sp, "clutter_" + hashlib.md5(full[i].key.encode()).hexdigest()[:12], full[i], True))
        far = []
        for sp, frac in SPLITS.items():
            cells = {c: [r for s_, _, r, cl in items if s_ == sp and not cl and category(r.boxes) == c and far_ok(r.boxes)] for c in set(FAR_CELLS)}
            for k in range(int(FAR_SHEETS * frac * a.scale)):
                pickd = [rng.choice(cells[c]) for c in FAR_CELLS if cells[c]]
                rng.shuffle(pickd)
                far.append((a.out, sp, "far_%s_%04d" % (sp, k), pickd))
        for sub in ("images", "labels"):
            for sp in SPLITS:
                os.makedirs(os.path.join(a.out, sub, sp))
        items.sort(key=lambda t: (t[2].where, t[2].key))
        rows = [r for part in ex.map(write_chunk, [(a.out, c) for c in chunks(items, 100)]) for r in part]
        rows += ex.map(far_sheet, far, chunksize=8)
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "name", "source", "category", "group", "original"])
        w.writerows(rows)
    with open(os.path.join(a.out, "drone.yaml"), "w") as f:
        f.write("# no path: key, so ultralytics resolves images relative to this file\n"
                "train: images/train\nval: images/val\ntest: images/test\nnames:\n")
        f.writelines("  %d: %s\n" % t for t in enumerate(CLASSES))
    for sp in SPLITS:
        print(sp, len([1 for r in rows if r[0] == sp]), dict(collections.Counter("%s/%s" % (r[2], r[3]) for r in rows if r[0] == sp)))
    print("done", len(rows), "->", a.out)


if __name__ == "__main__":
    main()
