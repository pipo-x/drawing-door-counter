"""Count the hinged doors on one floor-plan sheet: a PDF page or an image in, boxes + count + a marked picture out.

  python count_doors.py examples/usace_sac_small.pdf --out out/
  python count_doors.py plan.png --out out/ [--preset v3.2|v3|v3.1] [--page 1] [--scale 96] [--device cpu]

Writes <out>/<name>.json and <out>/<name>_marked.png, and prints one summary line.

What happens to the sheet
  PDF page with linework (a "vector" PDF): rendered at up to 300 dpi (long side capped at 9,000 px), read by the
      model, and its door swings are read from the linework (swingfit.py) at the scale written on the sheet.
  PDF page that is only a picture (a scan, a flattened print): rendered the same way, read by the model alone.
  PNG / JPEG: upscaled when its long side is under 1,536 px, read by the model alone.

Presets (pipeline.py; README "Results" has what each one scored)
  v3    one read; class "door" at score >= 0.55; one box per opening; on vector PDFs a swing with a leaf, 0.56 m or
        wider, that no box covers is added.
  v3.2  (default) vector PDFs: as v3, plus boxes far smaller than the sheet's doors are not counted (a key plan) and
        two rules only FLAG a box as doubtful. Images: a second read with the ink darkened; a box counts at
        score >= 0.55 plain or >= 0.70 darkened. Chosen after its confirm sheets were read: not confirmed.
  v3.1  two reads on everything and rules that switch boxes off. It FAILED its confirm read on vector PDFs
        (it lost real doors). Here for the record only.

One door per opening: a pair of leaves is one door. Sliding, roller and lift doors (class "door_other") are listed
under "no_swing_doors" and never counted.
Does not check: whether the sheet is a floor plan, or whether the scale it read holds for every view on the sheet.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # so the three modules below load however Python was started
import detect  # noqa: E402
import pipeline  # noqa: E402
import swingfit  # noqa: E402

try:
    import pymupdf as fitz
except ImportError:
    import fitz

WEIGHTS = HERE / "weights" / "doors_v3s.pt"
PRESETS = {"v3": "v3", "v3.1": "v31", "v3.2": "v32"}
MIN_LONG = 1536  # images under this long side are upscaled before reading
LINEWORK_MIN = 200  # a PDF page with this many drawing paths or fewer is treated as a picture
Image.MAX_IMAGE_PIXELS = 400_000_000


def load_pdf_page(src, page, scale=None):
    """Render one PDF page and read its linework. Returns (rgb array, geom or None, dpi, notes).

    src: a path, or the PDF's bytes. page counts from 1.
    """
    notes, geom = [], None
    with (fitz.open(stream=src, filetype="pdf") if isinstance(src, bytes) else fitz.open(src)) as d:
        if not 1 <= page <= d.page_count:
            raise ValueError(f"the PDF has {d.page_count} page(s)")
        pg = d[page - 1]
        dpi = min(300, int(9000 / (max(pg.rect.width, pg.rect.height) / 72)))
        pm = pg.get_pixmap(dpi=dpi, alpha=False)
        rgb = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3).copy()
        if len(pg.get_drawings()) > LINEWORK_MIN:
            n, written, sw = swingfit.pick_scale(pg, scale)
            arcs = swingfit.find(pg, n, need_leaf=False, r_min_m=0.2, dashed=True)
            geom = {"scale": n, "scale_written": written, "swings": swingfit.to_pixels(pg, sw, pm.width),
                    "arcs": swingfit.to_pixels(pg, arcs, pm.width)}
            notes.append(f"Vector PDF: {sum(1 for s in sw if s.leaf)} door swings read from the linework at 1:{n}"
                         + ("." if written else " (no scale is written on the sheet: this one is a guess)."))
        else:
            notes.append("This PDF page is an image (a scan or a flattened print): read by the model alone.")
    return rgb, geom, dpi, notes


def count(rgb, geom, model, preset="v3.2", device="cpu", zoom=1.0, progress=None):
    """Read a page image and apply the preset's rules. Returns (candidates, no-swing door boxes, notes).

    rgb: the page (H x W x 3, uint8). geom: the linework of a vector PDF page (load_pdf_page), or None.
    zoom: upscale factor applied before reading; boxes come back in rgb's own pixels.
    progress: called as progress(read name, share of all the reading done), read name "plain" or "dark".
    """
    cfg, want = pipeline.settings(geom, PRESETS[preset])
    g = rgb.min(axis=2)
    # the same darkening as detect.py --gamma, applied before any resize as there, through a 256-entry table
    lut = (255.0 * (np.arange(256) / 255.0) ** pipeline.DARK_GAMMA).astype(np.uint8)
    names = model.names
    reads, other = {}, []
    for i, name in enumerate(want):
        img = g if name == "plain" else lut[g]
        if zoom > 1:
            img = np.asarray(Image.fromarray(img).resize((round(g.shape[1] * zoom), round(g.shape[0] * zoom)),
                                                         Image.BICUBIC))
        tick = None
        if progress:
            def tick(done, total, i=i, name=name):
                progress(name, (i + done / max(1, total)) / len(want))
        boxes = detect.read(model, img, 0.1, device, progress=tick)
        reads[name] = [([b[0] / zoom, b[1] / zoom, b[2] / zoom, b[3] / zoom], float(b[5])) for b in boxes
                       if names[b[4]] == "door"]
        if name == "plain":
            other = [{"box": [b[0] / zoom, b[1] / zoom, b[2] / zoom, b[3] / zoom], "score": round(float(b[5]), 4)}
                     for b in boxes if names[b[4]] == "door_other" and b[5] >= 0.55]
    cands, notes = pipeline.candidates(reads, geom, cfg)
    cands = [c for c in cands if not c.get("hidden")]
    sides = [max(c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]) for c in cands if c["state"] == "on"]
    if sides and statistics.median(sides) < 45 and not geom:
        notes.append("Doors here are small in pixels (under about 45 px): expect missed doors. A higher-resolution "
                     "image or the original PDF reads better.")
    return cands, other, notes


def read_sheet(path, page=1, preset="v3.2", scale=None, model=None, device=None, progress=None):
    """One sheet, start to finish. Returns (result dict, rgb array of the page the boxes refer to)."""
    path = Path(path)
    if model is None:
        from ultralytics import YOLO

        model = YOLO(str(WEIGHTS))
    device = device or detect.pick_device()
    with path.open("rb") as fh:
        is_pdf = fh.read(5) == b"%PDF-"
    if is_pdf:
        rgb, geom, dpi, notes = load_pdf_page(path, page, scale)
        kind, zoom = ("vector pdf" if geom else "image pdf"), 1.0
    else:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        geom, dpi, kind = None, None, "image"
        zoom = max(1.0, MIN_LONG / max(rgb.shape[:2]))
        notes = ["Image: read by the model alone (no linework to check against)."]
    cands, other, more = count(rgb, geom, model, preset, device, zoom, progress)
    on = sorted((c for c in cands if c["state"] == "on"), key=lambda c: (c["box"][1], c["box"][0]))
    off = [c for c in cands if c["state"] != "on"]

    def box(c):
        return [round(v, 1) for v in c["box"]]

    res = {
        "file": path.name, "page": page if is_pdf else None, "preset": preset, "input": kind,
        "width": int(rgb.shape[1]), "height": int(rgb.shape[0]), "dpi": dpi,
        "scale": geom["scale"] if geom else None, "scale_written": geom["scale_written"] if geom else None,
        "count": len(on),
        "from_model": sum(c["from"] == "model" for c in on),
        "from_linework": sum(c["from"] != "model" for c in on),
        "flagged": sum(1 for c in on if c.get("flag")),
        "doors": [{"n": i + 1, "box": box(c), "score": c["score"], "from": c["from"], "flag": c.get("flag", "")}
                  for i, c in enumerate(on)],
        "not_counted": [{"box": box(c), "score": c["score"], "from": c["from"], "why": c["why"]} for c in off],
        "no_swing_doors": [{"box": [round(v, 1) for v in o["box"]], "score": o["score"]} for o in other],
        "notes": notes + more,
    }
    return res, rgb


def draw(rgb, res):
    """The page with every counted door boxed and numbered. Pink = counted, amber = counted but flagged as doubtful,
    orange outline = a door with no swing (shown, never counted). Boxes that are not counted are not drawn."""
    im = Image.fromarray(rgb).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(over)
    lw = max(2, round(max(im.size) / 1700))
    size = max(11, round(max(im.size) / 260))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow before 10.1
        font = ImageFont.load_default()
    for o in res["no_swing_doors"]:
        dr.rectangle(o["box"], outline=(255, 140, 0, 255), width=lw)
    for d in res["doors"]:
        col = (217, 119, 6) if d["flag"] else (230, 0, 126)
        dr.rectangle(d["box"], outline=col + (255,), fill=col + (60,), width=lw)
    for d in res["doors"]:
        col = (217, 119, 6) if d["flag"] else (230, 0, 126)
        label = str(d["n"])
        x, y = d["box"][0], d["box"][1]
        w, h = dr.textbbox((0, 0), label, font=font)[2:]
        dr.rectangle([x, y - h - 4, x + w + 6, y], fill=col + (255,))
        dr.text((x + 3, y - h - 4), label, fill=(255, 255, 255, 255), font=font)
    return Image.alpha_composite(im, over).convert("RGB")


def main():
    ap = argparse.ArgumentParser(description="Count the hinged doors on one floor-plan sheet.")
    ap.add_argument("sheet", help="a PDF, PNG or JPEG")
    ap.add_argument("--page", type=int, default=1, help="PDF page, from 1")
    ap.add_argument("--preset", choices=tuple(PRESETS), default="v3.2")
    ap.add_argument("--scale", type=int, help="drawing scale denominator N of 1:N, for a vector PDF; "
                                              "default: read from the sheet")
    ap.add_argument("--out", default="out", help="folder for the JSON and the marked picture")
    ap.add_argument("--device", help="torch device; default: mps when available, else cpu")
    ap.add_argument("--no-picture", action="store_true")
    a = ap.parse_args()
    if not Path(a.sheet).is_file():
        sys.exit(f"no such file: {a.sheet}")
    if not WEIGHTS.is_file():
        sys.exit(f"the model is missing: {WEIGHTS}")
    t0 = time.time()
    try:
        res, rgb = read_sheet(a.sheet, a.page, a.preset, a.scale, device=a.device)
    except ValueError as e:
        sys.exit(str(e))
    res["seconds"] = round(time.time() - t0, 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.sheet).stem + (f"_p{a.page}" if res["page"] and a.page != 1 else "")
    (out / f"{stem}.json").write_text(json.dumps(res))
    if not a.no_picture:
        draw(rgb, res).save(out / f"{stem}_marked.png")
    print(json.dumps({k: res[k] for k in ("file", "page", "preset", "input", "scale", "count", "from_model",
                                          "from_linework", "flagged", "seconds")}))
    for n in res["notes"]:
        print("note:", n)
    print(f"-> {out / (stem + '.json')}" + ("" if a.no_picture else f", {out / (stem + '_marked.png')}"))


if __name__ == "__main__":
    main()
