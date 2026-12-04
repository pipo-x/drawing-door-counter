"""Image versions of the vector test sheets, with the truth carried over:
  clean_image : the page rendered to PNG at 150 dpi (no vector data, nothing else changed)
  scan_ok     : 150 dpi, 0.7 degree skew, faded, grain, soft, JPEG quality 50          (the "fair scan")
  scan_bad    : 75 dpi, 1.3 degree skew, faded, grain, speckles, soft, JPEG quality 30 (the "bad scan")

usage: build_image_tiers.py <root>      a root made by prep_sheets.py, with truth/<id>.json added
Writes <root>/png/<id>__img.png, <id>__scanok.jpg, <id>__scanbad.jpg and matching truth files.
These are made-up scans, not real ones. The truth is the vector sheet's truth moved to the new pixels, so a
correct box that only the image read finds would count as wrong.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

try:
    import pymupdf as fitz
except ImportError:
    import fitz

if len(sys.argv) != 2:
    sys.exit(__doc__)
ROOT = Path(sys.argv[1])


def rot_fwd(x, y, w0, h0, W1, H1, ang):
    a = math.radians(ang)
    x, y = x - w0 / 2, y - h0 / 2
    return x * math.cos(a) + y * math.sin(a) + W1 / 2, -x * math.sin(a) + y * math.cos(a) + H1 / 2


def scan(pdf, dpi, ang, noise, speckle, blur, q, seed, out):
    with fitz.open(pdf) as d:
        pix = d[0].get_pixmap(dpi=dpi, alpha=False, colorspace=fitz.csGRAY)
        im = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    w0, h0 = im.size
    im = im.rotate(ang, resample=Image.BICUBIC, expand=True, fillcolor=255)
    a = np.asarray(im).astype(np.float32) * 0.75 + 40
    rng = np.random.default_rng(seed)
    a += rng.normal(0, noise, a.shape)
    if speckle:
        a[rng.random(a.shape) < speckle] = 30
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur)).save(out, quality=q)
    return w0, h0, im.size[0], im.size[1]


def main():
    n = 0
    for tp in sorted((ROOT / "truth").glob("*.json")):
        t = json.loads(tp.read_text())
        if t["tier"] not in ("cad", "exploded", "dev") or "of" in t:
            continue
        sid, dpi = t["id"], t["dpi"]
        pdf = ROOT / "pdf" / f"{sid}.pdf"
        k = 150 / dpi
        with fitz.open(pdf) as d:
            d[0].get_pixmap(dpi=150, alpha=False).save(ROOT / "png" / f"{sid}__img.png")
        doors = [{**x, "box": [v * k for v in x["box"]]} for x in t["doors"]]
        (ROOT / "truth" / f"{sid}__img.json").write_text(json.dumps(
            {**t, "id": f"{sid}__img", "tier": "clean_image", "of": t["tier"], "doors": doors}))
        for name, sdpi, ang, noise, speckle, blur, q in (("scanok", 150, 0.7, 9, 0.0, 0.5, 50),
                                                         ("scanbad", 75, 1.3, 14, 0.002, 0.6, 30)):
            w0, h0, W1, H1 = scan(pdf, sdpi, ang, noise, speckle, blur, q, 7, ROOT / "png" / f"{sid}__{name}.jpg")
            ks = sdpi / dpi
            out = []
            for x in t["doors"]:
                b = [v * ks for v in x["box"]]
                pts = [rot_fwd(px, py, w0, h0, W1, H1, ang) for px, py in
                       ((b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3]))]
                out.append({**x, "box": [min(p[0] for p in pts), min(p[1] for p in pts),
                                         max(p[0] for p in pts), max(p[1] for p in pts)]})
            (ROOT / "truth" / f"{sid}__{name}.json").write_text(json.dumps(
                {**t, "id": f"{sid}__{name}", "tier": "scan_ok" if name == "scanok" else "scan_bad", "of": t["tier"],
                 "doors": out}))
        n += 1
        print(sid, flush=True)
    print(n, "sheets x 3 image versions")


if __name__ == "__main__":
    main()
