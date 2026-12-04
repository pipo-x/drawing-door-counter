"""Rebuild the three pictures in docs/ from files in this repo.

  python scripts/make_figures.py --read     # step 1, needs the model: reads the example sheet, writes docs/figure_data/
  python scripts/make_figures.py            # step 2, no model: draws the pictures from docs/figure_data/

Step 1 runs the counter (preset v3, the tested one) on examples/usace_sac_small.pdf twice: once as the vector PDF,
once as a "bad scan" made from it by eval/build_image_tiers.py (75 dpi, skew, speckles, JPEG 30; seeded, so the same
picture every time). It keeps what the pipeline sees on the way: the tile grid, every raw detector box of class
"door" with its score, the door swings read from the linework, and the final boxes. About 10 s on an Apple GPU,
under a minute on a laptop CPU. The files it writes are committed, so step 2 alone rebuilds the pictures.

Step 2 writes:
  docs/how_it_works.png         the sheet -> tiles and detector boxes -> swings from the linework -> the count
  docs/results_by_input.png     found / real by kind of input, from docs/figure_data/results.csv (numbers copied from
                                the README tables; the script stops if a "found% / real%" pair is not in README.md)
  docs/where_it_goes_wrong.png  the three wrong marks on kitchen equipment; doors missed on the bad scan

Scoring in step 2 uses the README's matching rule (pipeline.covers) against docs/figure_data/usace_sac_small_truth.json,
the corrected answer key of this one sheet (43 doors). It does not re-score any test set.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import count_doors  # noqa: E402
import detect  # noqa: E402
import pipeline  # noqa: E402

try:
    import pymupdf as fitz
except ImportError:
    import fitz

DOCS = HERE / "docs"
DATA = DOCS / "figure_data"
SHEET = HERE / "examples" / "usace_sac_small.pdf"
TRUTH = DATA / "usace_sac_small_truth.json"
READ_VEC = DATA / "usace_sac_small_v3_vector.json"
READ_SCAN = DATA / "usace_sac_small_v3_badscan.json"

# colours: the reference palette of the charts in all of the owner's repos (blue = this counter, grey = comparison)
BLUE, ORANGE, GREEN, GREY, RED = "#257de0", "#f47230", "#008a17", "#9c9c9c", "#ec4647"
PINK = "#e6007e"  # the colour of count_doors.py's own marked pictures
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# where the "how it works" crop sits on the 300 dpi page (x0, y0, x1, y1): the toilets and offices on the left
CROP = (120, 1700, 1360, 2580)
KITCHEN = (410, 2440, 900, 2930)


# ---------------------------------------------------------------------------------------------- step 1: read

def bad_scan(tmp, truth):
    """Make the bad-scan version of the example sheet with eval/build_image_tiers.py. Returns (jpg, moved truth)."""
    root = Path(tmp)
    for sub in ("pdf", "png", "truth"):
        (root / sub).mkdir()
    shutil.copy(SHEET, root / "pdf" / "usace_sac_small.pdf")
    (root / "truth" / "usace_sac_small.json").write_text(json.dumps(truth))
    subprocess.run([sys.executable, str(HERE / "eval" / "build_image_tiers.py"), str(root)], check=True,
                   stdout=subprocess.DEVNULL)
    jpg = root / "png" / "usace_sac_small__scanbad.jpg"
    moved = json.loads((root / "truth" / "usace_sac_small__scanbad.json").read_text())
    if not jpg.is_file() or len(moved["doors"]) != len(truth["doors"]):
        sys.exit("the bad scan was not made: that is a failure, not a result")
    return jpg, moved


def do_read(device):
    from ultralytics import YOLO

    model = YOLO(str(count_doors.WEIGHTS))
    device = device or detect.pick_device()
    truth = json.loads(TRUTH.read_text())

    rgb, geom, dpi, notes = count_doors.load_pdf_page(SHEET, 1)
    raw = detect.read(model, rgb.min(axis=2), 0.1, device)
    names = model.names
    reads = {"plain": [(list(b[:4]), float(b[5])) for b in raw if names[b[4]] == "door"]}
    cfg, _ = pipeline.settings(geom, "v3")
    cands, more = pipeline.candidates(reads, geom, cfg)
    cands = [c for c in cands if not c.get("hidden")]
    on = sorted((c for c in cands if c["state"] == "on"), key=lambda c: (c["box"][1], c["box"][0]))
    keep = ("box", "mid", "hinge", "ends", "leaf", "pair", "r_pt", "sweep", "dashed")
    vec = {
        "sheet": "examples/usace_sac_small.pdf", "page": 1, "preset": "v3", "device": str(device),
        "width": int(rgb.shape[1]), "height": int(rgb.shape[0]), "dpi": dpi, "scale": geom["scale"],
        "tile": detect.TILE, "stride": detect.STRIDE,
        "raw_boxes": [{"box": [round(v, 1) for v in b[:4]], "class": names[b[4]], "score": round(float(b[5]), 4),
                       "votes": int(b[6])} for b in raw],
        "swings": [{k: w[k] for k in keep} for w in geom["swings"]],
        "counted": [{"n": i + 1, "box": [round(v, 1) for v in c["box"]], "score": c["score"], "from": c["from"]}
                    for i, c in enumerate(on)],
        "not_counted": [{"box": [round(v, 1) for v in c["box"]], "score": c["score"], "why": c["why"]}
                        for c in cands if c["state"] != "on"],
        "notes": notes + more,
    }
    READ_VEC.write_text(json.dumps(vec))
    print(f"vector PDF: {len(vec['raw_boxes'])} raw boxes, {len(vec['swings'])} swings, count {len(on)}")

    with tempfile.TemporaryDirectory() as tmp:
        jpg, moved = bad_scan(tmp, truth)
        res, img = count_doors.read_sheet(jpg, preset="v3", model=model, device=device)
    scan = {"image": "bad scan of examples/usace_sac_small.pdf made by eval/build_image_tiers.py",
            "preset": "v3", "device": str(device), "width": res["width"], "height": res["height"],
            "counted": [{"n": d["n"], "box": d["box"], "score": d["score"]} for d in res["doors"]],
            "truth": moved["doors"]}
    READ_SCAN.write_text(json.dumps(scan))
    print(f"bad scan: {res['width']} x {res['height']} px, count {res['count']}")


# ---------------------------------------------------------------------------------------------- step 2: draw

def score(counted, truth):
    """Per answer-key entry: matched or not; per counted box: the entry it matched (or None)."""
    doors = [t for t in truth if t["kind"] == "swing"]
    used, hits = set(), []
    for c in sorted(counted, key=lambda c: -c["score"]):
        j = next((i for i, t in enumerate(doors) if i not in used and pipeline.covers(c["box"], t["box"])), None)
        if j is not None:
            used.add(j)
        hits.append((c, j))
    return doors, used, hits


def render(dpi):
    with fitz.open(SHEET) as d:
        pm = d[0].get_pixmap(dpi=dpi, alpha=False)
        return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3).copy()


def crop_ax(ax, img, box, k=1.0):
    x0, y0, x1, y1 = (round(v * k) for v in box)
    ax.imshow(img[y0:y1, x0:x1], extent=(box[0], box[2], box[3], box[1]), interpolation="lanczos")
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[3], box[1])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(AXIS)
        s.set_linewidth(0.8)


def inside(b, box):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def rect(ax, b, color, lw=1.6, ls="-", fill=None):
    import matplotlib.patches as mp

    ax.add_patch(mp.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=fill is not None,
                              facecolor=fill or "none", edgecolor=color, linewidth=lw, linestyle=ls))


def caption(ax, text):
    ax.set_title(text, loc="left", fontsize=9.5, color=INK, pad=6)


def fig_how(plt):
    vec = json.loads(READ_VEC.read_text())
    page = render(vec["dpi"])
    W, H, T, S = vec["width"], vec["height"], vec["tile"], vec["stride"]
    xs = list(range(0, max(1, W - T) + 1, S)) or [0]
    ys = list(range(0, max(1, H - T) + 1, S)) or [0]
    if xs[-1] + T < W:
        xs.append(W - T)
    if ys[-1] + T < H:
        ys.append(H - T)
    door_raw = [b for b in vec["raw_boxes"] if b["class"] == "door"]
    windows = [b for b in vec["raw_boxes"] if b["class"] == "window"]

    fig = plt.figure(figsize=(8, 7.4), dpi=200)
    gs = fig.add_gridspec(2, 2, hspace=0.2, wspace=0.04, left=0.015, right=0.985, top=0.855, bottom=0.085)
    fig.text(0.015, 0.962, "How one sheet is counted", fontsize=13, color=INK, weight="bold")
    fig.text(0.015, 0.932, "U.S. Army standard design, School Age Center (small), sheet A-102. Preset v3. Panels 2 to 4 "
             "show the orange box of panel 1.", fontsize=8.5, color=SOFT)

    ax = fig.add_subplot(gs[0, 0])
    small = page[::4, ::4]
    ax.imshow(small, extent=(0, W, H, 0), interpolation="lanczos")
    for x in xs:
        ax.plot([x, x], [0, H], color=BLUE, lw=0.5, alpha=0.6)
        ax.plot([x + T, x + T], [0, H], color=BLUE, lw=0.5, alpha=0.6)
    for y in ys:
        ax.plot([0, W], [y, y], color=BLUE, lw=0.5, alpha=0.6)
        ax.plot([0, W], [y + T, y + T], color=BLUE, lw=0.5, alpha=0.6)
    rect(ax, CROP, ORANGE, lw=2)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(AXIS)
    caption(ax, f"1. The page, {W:,} x {H:,} px at {vec['dpi']} dpi,\n"
                f"cut into {len(xs) * len(ys)} overlapping tiles of {T:,} px")

    ax = fig.add_subplot(gs[0, 1])
    crop_ax(ax, page, CROP)
    n_hi = n_lo = n_win = 0
    for b in door_raw + windows:
        if not inside(b["box"], CROP):
            continue
        is_door = b["class"] == "door"
        hi = is_door and b["score"] >= 0.55
        n_hi += hi
        n_lo += is_door and not hi
        n_win += not is_door
        rect(ax, b["box"], BLUE if hi else GREY, lw=1.6 if hi else 1.2, ls="-" if hi else (0, (3, 2)))
        ax.text(b["box"][0], b["box"][1] - 6, f"{b['score']:.2f}" if is_door else "window", fontsize=6.5,
                color=INK if hi else SOFT, va="bottom", ha="left",
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    low = f", {n_lo} door boxes below 0.55" if n_lo else ""
    caption(ax, "2. The model reads every tile in 4 rotations; a box is kept when\n"
                f"2 agree. Here: {n_hi} door boxes with their score{low}, {n_win} windows (grey)")

    ax = fig.add_subplot(gs[1, 0])
    crop_ax(ax, page, CROP)
    n_sw = 0
    for w in vec["swings"]:
        if not inside(w["box"], CROP):
            continue
        n_sw += 1
        hx, hy = w["hinge"]
        r = float(np.hypot(w["ends"][0][0] - hx, w["ends"][0][1] - hy))
        a0 = np.arctan2(w["ends"][0][1] - hy, w["ends"][0][0] - hx)
        a1 = np.arctan2(w["ends"][1][1] - hy, w["ends"][1][0] - hx)
        d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi  # the short way round: door swings are 40 to 125 degrees
        t = np.linspace(a0, a0 + d, 40)
        ax.plot(hx + r * np.cos(t), hy + r * np.sin(t), color=GREEN, lw=2.2, solid_capstyle="round")
        for e in w["ends"]:
            ax.plot([hx, e[0]], [hy, e[1]], color=GREEN, lw=1.0, alpha=0.8)
        ax.plot([hx], [hy], "o", ms=3.5, color=GREEN, mec="white", mew=0.8)
    caption(ax, f"3. Door swings read from the PDF's own lines\n(no model): {n_sw} arcs here, "
                f"{len(vec['swings'])} on the sheet at 1:{vec['scale']}")

    ax = fig.add_subplot(gs[1, 1])
    crop_ax(ax, page, CROP)
    n_here = 0
    for c in vec["counted"]:
        if not inside(c["box"], CROP):
            continue
        n_here += 1
        rect(ax, c["box"], PINK, lw=1.8, fill=PINK + "22")
        ax.text(c["box"][0], c["box"][1] - 4, str(c["n"]), fontsize=7, color="white", va="bottom", ha="left",
                weight="bold", bbox=dict(boxstyle="square,pad=0.15", fc=PINK, ec="none"))
    from_lw = sum(1 for c in vec["counted"] if c["from"] != "model")
    caption(ax, f"4. One box per opening, numbered: {n_here} here.\n"
                f"Whole sheet: {len(vec['counted'])} marks, {from_lw} of them added from the linework")

    fig.text(0.015, 0.03, "A swing with a leaf that no box covers would be added to the count in step 4. On this sheet "
             "every swing already had a box,\nso the linework added nothing; on the 32 test sheets it added 174 doors.",
             fontsize=8, color=SOFT)
    out = DOCS / "how_it_works.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out, {"tiles": len(xs) * len(ys), "crop_hi": n_hi, "crop_lo": n_lo, "crop_swings": n_sw,
                 "crop_counted": n_here, "counted": len(vec["counted"]), "from_linework": from_lw,
                 "swings": len(vec["swings"])}


def fig_results(plt):
    rows = list(csv.DictReader((DATA / "results.csv").open()))
    readme = (HERE / "README.md").read_text()
    for r in rows:   # the pair as the README tables write it ("99.2% / 95.0%"), so a changed number cannot pass
        pair = f"{r['found']}% / {r['real']}%"
        if pair not in readme:
            sys.exit(f"{r['test']} / {r['input']} / {r['model']}: {pair} is not in README.md; fix results.csv")
    if not rows:
        sys.exit("results.csv is empty: that is a failure, not a result")
    inputs = ["Vector PDF", "Clean image", "Fair scan", "Bad scan"]
    tests = [("test1", "Test 1: 32 sheets never trained on (1,547 doors), as vector PDFs and as images made from them",
              [("Earlier model", GREY), ("This counter, v3", BLUE)]),
             ("test2", "Test 2: confirm half of the fresh sheets (13 sheets, 457 doors). v3.2 was chosen after this read",
              [("This counter, v3 (one read)", BLUE), ("v3.2 (two reads on images)", ORANGE)])]
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.9), dpi=200, sharey=True)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.765, bottom=0.075, hspace=0.66, wspace=0.12)
    fig.text(0.015, 0.958, "Vector PDFs are nearly solved; bad scans are the weak spot", fontsize=13, color=INK,
             weight="bold")
    fig.text(0.015, 0.92, "Found = share of the true doors that got a box. Real = share of the boxes that are true "
             "doors.\nImages and scans are made from the vector sheets by code (README, Results).", fontsize=8.5,
             color=SOFT, va="top")
    bar_h = 0.36
    for row, (test, title, series) in enumerate(tests):
        for col, key in enumerate(("found", "real")):
            ax = axes[row, col]
            for si, (name, colour) in enumerate(series):
                for ii, inp in enumerate(inputs):
                    r = next((r for r in rows if r["test"] == test and r["input"] == inp and r["model"] == name), None)
                    if r is None:
                        continue
                    v = float(r[key])
                    y = ii + (si - 0.5) * (bar_h + 0.04)
                    ax.barh(y, v, height=bar_h, color=colour, edgecolor="white", linewidth=0)
                    ax.text(v + 1.2, y, f"{r[key]}%", va="center", ha="left", fontsize=7.5,
                            color=INK if colour != GREY else SOFT)
            ax.set_xlim(0, 112)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8, color=SOFT)
            ax.set_yticks(range(len(inputs)))
            ax.set_yticklabels(inputs, fontsize=8.5, color=INK)
            ax.set_ylim(len(inputs) - 0.5, -0.5)  # first input on top
            ax.tick_params(length=0)
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color(AXIS)
            ax.set_xlabel("Doors found (%)" if key == "found" else "Boxes that are real doors (%)", fontsize=8.5,
                          color=SOFT)
        axes[row, 0].set_title(title, loc="left", fontsize=9.5, color=INK, pad=22, x=-0.17)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in series]
        axes[row, 0].legend(handles, [n for n, _ in series], ncol=2, frameon=False, fontsize=8,
                            loc="lower left", bbox_to_anchor=(-0.2, 1.0), borderaxespad=0.2, handlelength=1.2)
    out = DOCS / "results_by_input.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def fig_wrong(plt):
    vec = json.loads(READ_VEC.read_text())
    scan = json.loads(READ_SCAN.read_text())
    truth = json.loads(TRUTH.read_text())
    page = render(vec["dpi"])
    doors, used, hits = score(vec["counted"], truth["doors"])
    wrong = [c for c, j in hits if j is None]
    appliances = [t for t in truth["doors"] if t["kind"] == "appliance"]

    sdoors, sused, shits = score(scan["counted"], scan["truth"])
    s_wrong = [c for c, j in shits if j is None]
    with tempfile.TemporaryDirectory() as tmp:
        jpg, _ = bad_scan(tmp, truth)
        from PIL import Image

        simg = np.asarray(Image.open(jpg).convert("RGB")).copy()
    if simg.shape[1] != scan["width"]:
        sys.exit("the rebuilt bad scan is not the one that was read: run --read again")

    fig = plt.figure(figsize=(8, 5.3), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.06, left=0.015, right=0.985, top=0.80,
                          bottom=0.13)
    fig.text(0.015, 0.955, "Where it goes wrong on this sheet", fontsize=13, color=INK, weight="bold")
    fig.text(0.015, 0.915, "Same sheet as above. Left: the PDF, preset v3. Right: a bad scan made from it, "
             "preset v3, scored against the corrected answer key.", fontsize=8.5, color=SOFT)

    ax = fig.add_subplot(gs[0, 0])
    crop_ax(ax, page, KITCHEN)
    for c in vec["counted"]:
        if inside(c["box"], KITCHEN):
            is_wrong = c in wrong
            rect(ax, c["box"], RED if is_wrong else PINK, lw=2, fill=(RED if is_wrong else PINK) + "22")
    note = dict(fontsize=7.5, color=INK, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.7),
                bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.9))
    fridge = [t["box"] for t in appliances if "refrig" in t["what"]]
    ovens = [t["box"] for t in appliances if "oven" in t["what"]]
    for b in fridge:
        ax.annotate("refrigerator (two doors)", xy=((b[0] + b[2]) / 2, b[1]), xytext=((b[0] + b[2]) / 2, b[1] - 50),
                    **note)
    if ovens:
        tx = sum((b[0] + b[2]) / 2 for b in ovens) / len(ovens)
        ty = max(b[3] for b in ovens) + 50
        for i, b in enumerate(ovens):
            ax.annotate("two oven doors" if i == 0 else "", xy=((b[0] + b[2]) / 2, b[3]), xytext=(tx, ty), **note)
    caption(ax, f"Vector PDF: all {len(used)} of {len(doors)} doors found, {len(wrong)} wrong marks\n"
                "(red), on kitchen equipment drawn like small doors")

    # the crop of the bad scan: every miss and every wrong mark of the sheet, with a margin
    missed = [t for i, t in enumerate(sdoors) if i not in sused]
    errs = [t["box"] for t in missed] + [c["box"] for c in s_wrong]
    if not errs:
        sys.exit("no error on the bad scan: the right panel would be empty")
    x0, y0 = min(e[0] for e in errs) - 45, min(e[1] for e in errs) - 45
    x1, y1 = max(e[2] for e in errs) + 45, max(e[3] for e in errs) + 45
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sc = (max(0, cx - side / 2), max(0, cy - side / 2), cx + side / 2, cy + side / 2)
    ax = fig.add_subplot(gs[0, 1])
    crop_ax(ax, simg, sc)
    found_here = 0
    for c, j in shits:
        if inside(c["box"], sc):
            rect(ax, c["box"], PINK if j is not None else RED, lw=1.8)
            found_here += j is not None
    for t in missed:
        rect(ax, t["box"], ORANGE, lw=1.6, ls=(0, (2.5, 1.5)))
    door_px = sorted(max(t["box"][2] - t["box"][0], t["box"][3] - t["box"][1]) for t in sdoors)
    med = door_px[len(door_px) // 2]
    on_kitchen = sum(1 for c in s_wrong if any(pipeline.covers(c["box"], t["box"]) for t in scan["truth"]
                                               if t["kind"] == "appliance"))
    where = "on the kitchen" if on_kitchen == len(s_wrong) else f"({on_kitchen} on the kitchen)"
    caption(ax, f"Bad scan (75 dpi): {len(sused)} of {len(sdoors)} found (pink), {len(missed)} stall doors\n"
                f"missed (dashed orange), {len(s_wrong)} wrong {where} (red)")
    fig.text(0.015, 0.035, f"On this bad scan a door box is about {med:.0f} px on its long side (median). The sheet is "
             "drawn at 1:100; on sheets drawn at 1:200 a door is half as wide\nin pixels (README, Known false alarms and "
             "misses). The README's tables count the three kitchen marks on the PDF as doors (caution 4).",
             fontsize=8, color=SOFT)
    out = DOCS / "where_it_goes_wrong.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out, {"vector_found": len(used), "doors": len(doors), "vector_wrong": len(wrong),
                 "scan_found": len(sused), "scan_wrong": len(s_wrong), "scan_count": len(scan["counted"]),
                 "crop_found": found_here, "missed": len(missed), "median_door_px": med,
                 "scan_wrong_on_kitchen": on_kitchen}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--read", action="store_true", help="run the model on the example sheet first (step 1)")
    ap.add_argument("--device", help="torch device for --read; default: mps when available, else cpu")
    a = ap.parse_args()
    if a.read:
        do_read(a.device)
    for p in (READ_VEC, READ_SCAN, TRUTH, DATA / "results.csv"):
        if not p.is_file():
            sys.exit(f"missing {p.relative_to(HERE)}: run with --read first")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "savefig.dpi": 200})
    out, facts = fig_how(plt)
    print(out.relative_to(HERE), facts)
    print(fig_results(plt).relative_to(HERE))
    out, facts = fig_wrong(plt)
    print(out.relative_to(HERE), facts)


if __name__ == "__main__":
    main()
