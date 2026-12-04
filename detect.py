"""Tile-and-vote door detection on page images.

  python detect.py --weights weights/doors_v3s.pt --out DIR [--conf 0.25] [--min-long 1536] [--gamma 4] image [image ...]
  python detect.py --weights weights/doors_v3s.pt --out DIR --list file_with_image_paths.txt

Writes DIR/<image stem>.json: {"width", "height", "zoom", "names", "boxes": [{x0,y0,x1,y1,cls,name,score,votes}]}
in the pixels of the input image. Boxes below --conf are dropped; later steps pick their own threshold above it.

How a page is read: darkest colour channel, 1,024 px tiles at stride 896, tiles under 0.5% ink skipped, each tile
read in 4 rotations, a box kept when 2 rotations agree on it (same class, centres within 10 px). Repeats from
overlapping tiles are merged by box overlap (IoU 0.5 or centre within 10 px).

--min-long N   upscale an image whose long side is under N px (the frozen settings use 1536 for images and scans)
--gamma G      darken faint ink before reading (the "darkened second read" uses 4)
--auto-zoom    a first pass finds the median door size, the image is rescaled so that a door is about TARGET px
               wide, and the page is read again. Tried and NOT part of any frozen setting: it was worse on every
               image tier of the dev sheets.

Does not check: whether the page is a floor plan.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

TILE, STRIDE, MIN_INK, INK = 1024, 896, 0.005, 128
VOTES, RADIUS, TARGET = 2, 10, 90


def back(box, k, S):
    def pt(x, y):
        for _ in range(k):
            x, y = S - 1 - y, x
        return x, y
    (ax, ay), (bx, by) = pt(box[0], box[1]), pt(box[2], box[3])
    return [min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)]


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def pick_device():
    """Apple GPU when there is one, else the CPU. Pass --device 0 yourself for a CUDA card."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def read(model, g, conf, dev, progress=None):
    """g: grey page (uint8). Returns [(x0, y0, x1, y1, cls, score, votes)] in g's pixels.

    `progress`, when given, is called as progress(tiles done, tiles in all) after each tile position.
    """
    import numpy as np

    H, W = g.shape
    xs = list(range(0, max(1, W - TILE) + 1, STRIDE)) or [0]
    ys = list(range(0, max(1, H - TILE) + 1, STRIDE)) or [0]
    if xs[-1] + TILE < W:
        xs.append(W - TILE)
    if ys[-1] + TILE < H:
        ys.append(H - TILE)
    found = []
    n_done, n_all = 0, len(xs) * len(ys)
    for ty in ys:
        for tx in xs:
            n_done += 1
            if progress:
                progress(n_done, n_all)
            tile = np.full((TILE, TILE), 255, np.uint8)
            crop = g[ty:ty + TILE, tx:tx + TILE]
            tile[:crop.shape[0], :crop.shape[1]] = crop
            if (tile < INK).mean() < MIN_INK:
                continue
            batch = [np.stack([np.ascontiguousarray(np.rot90(tile, k))] * 3, axis=2) for k in range(4)]
            res = model.predict(batch, imgsz=TILE, conf=min(conf, 0.1), iou=0.5, device=dev, verbose=False)
            cand = []
            for k, r in enumerate(res):
                for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    if s >= conf:
                        cand.append((back(b, k, TILE), int(c), s, k))
            cand.sort(key=lambda t: -t[2])
            used = set()
            for i, (b, c, s, vi) in enumerate(cand):
                if i in used:
                    continue
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                grp, vs = [i], {vi}
                for j, (b2, c2, _, vj) in enumerate(cand):
                    if j in used or j == i or vj in vs or c2 != c:
                        continue
                    if ((b2[0] + b2[2]) / 2 - cx) ** 2 + ((b2[1] + b2[3]) / 2 - cy) ** 2 <= RADIUS ** 2:
                        grp.append(j)
                        vs.add(vj)
                used.update(grp)
                if len(vs) >= VOTES:
                    found.append((b[0] + tx, b[1] + ty, b[2] + tx, b[3] + ty, c, s, len(vs)))
    kept = []
    for b in sorted(found, key=lambda t: -t[5]):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        dup = False
        for k in kept:
            if k[4] != b[4]:
                continue
            if iou(k, b) >= 0.5 or ((k[0] + k[2]) / 2 - cx) ** 2 + ((k[1] + k[3]) / 2 - cy) ** 2 <= RADIUS ** 2:
                dup = True
                break
        if not dup:
            kept.append(b)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--zoom", type=float, default=1.0, help="rescale every image by this factor before reading")
    ap.add_argument("--auto-zoom", action="store_true", help="tried, not part of any frozen setting (see above)")
    ap.add_argument("--min-long", type=int, default=0, help="upscale an image whose long side is under this, in px")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="darken faint ink before reading: pixel = 255 * (pixel / 255) ** gamma; white stays white")
    ap.add_argument("--device", help="torch device; default: mps when available, else cpu")
    ap.add_argument("--list", help="a text file with one image path per line")
    ap.add_argument("images", nargs="*")
    a = ap.parse_args()
    import numpy as np
    from PIL import Image
    from ultralytics import YOLO

    Image.MAX_IMAGE_PIXELS = None
    imgs = list(a.images) + ([x for x in Path(a.list).read_text().splitlines() if x.strip()] if a.list else [])
    if not imgs:
        sys.exit("no image given: that is a failure, not a result")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = a.device or pick_device()
    model = YOLO(a.weights)
    names = model.names
    door_ids = [i for i, n in names.items() if n == "door"]
    print(f"{len(imgs)} images, classes {names}, device {dev}", flush=True)
    for n, p in enumerate(imgs):
        dst = out / (Path(p).stem + ".json")
        if dst.exists():
            continue
        g0 = np.asarray(Image.open(p).convert("RGB")).min(axis=2)
        if a.gamma != 1.0:
            g0 = (255.0 * (g0 / 255.0) ** a.gamma).astype(np.uint8)
        H0, W0 = g0.shape
        zoom = a.zoom
        if a.min_long:
            zoom = max(zoom, a.min_long / max(H0, W0))

        def at(z):
            if abs(z - 1) < 1e-3:
                return g0
            return np.asarray(Image.fromarray(g0).resize((round(W0 * z), round(H0 * z)),
                                                         Image.BICUBIC if z > 1 else Image.LANCZOS))

        boxes = read(model, at(zoom), a.conf, dev)
        if a.auto_zoom:
            sides = [max(b[2] - b[0], b[3] - b[1]) for b in boxes
                     if b[4] in door_ids and b[5] >= 0.4 and max(b[2] - b[0], b[3] - b[1]) < 2.2 * min(b[2] - b[0], b[3] - b[1])]
            if len(sides) >= 3:
                z2 = zoom * TARGET / statistics.median(sides)
                z2 = max(0.3, min(4.0, z2))
                if abs(z2 / zoom - 1) > 0.2 and max(H0, W0) * z2 <= 14000:
                    zoom = z2
                    boxes = read(model, at(zoom), a.conf, dev)
        dst.write_text(json.dumps({
            "image": str(p), "width": W0, "height": H0, "zoom": zoom, "names": names,
            "boxes": [{"x0": b[0] / zoom, "y0": b[1] / zoom, "x1": b[2] / zoom, "y1": b[3] / zoom, "cls": b[4],
                       "name": names[b[4]], "score": round(b[5], 4), "votes": b[6]} for b in boxes]}))
        print(f"{n + 1}/{len(imgs)} {Path(p).name}: {len(boxes)} boxes, zoom {zoom:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
