"""Prepare sheets for detection and scoring: for each (file, page, scale, id) write a one-page PDF, a PNG render
(300 dpi, long side capped at 9,000 px) and the fitted swings in the PNG's pixels.

usage: prep_sheets.py <picks.json> <outdir>
Each pick: {"id", "file", "page", "scale"}; "page" counts from 0, "scale" is the N of 1:N.
Output: <outdir>/{pdf,png,swings}/<id>.{pdf,png,json}. Resumable.
Then: detect.py on <outdir>/png into <outdir>/det_plain, run_pipeline.py, score_set.py.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:
    import fitz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import swingfit  # noqa: E402

ARC_MIN_M = 0.2

def one(job):
    r, out = job
    out = Path(out)
    sid = r["id"]
    sj = out / "swings" / f"{sid}.json"
    if sj.exists():
        return sid, "have"
    with fitz.open(r["file"]) as d:
        o = fitz.open()
        o.insert_pdf(d, from_page=r["page"], to_page=r["page"])
        o.save(out / "pdf" / f"{sid}.pdf", garbage=3, deflate=True)
        o.close()
    with fitz.open(out / "pdf" / f"{sid}.pdf") as d:
        pg = d[0]
        dpi = min(300, int(9000 / (max(pg.rect.width, pg.rect.height) / 72)))
        pm = pg.get_pixmap(dpi=dpi, alpha=False)
        pm.save(out / "png" / f"{sid}.png")
        sw = swingfit.find(pg, r["scale"], need_leaf=False)
        px = swingfit.to_pixels(pg, sw, pm.width)
        # "arcs": every arc down to 0.2 m (cupboards, lockers) and swings drawn as dashes; its pair indexes are
        # its own. "swings" stays what it always was, so older steps read the same thing.
        arcs = swingfit.to_pixels(pg, swingfit.find(pg, r["scale"], need_leaf=False, r_min_m=ARC_MIN_M, dashed=True),
                                  pm.width)
        sj.write_text(json.dumps({"id": sid, "file": r["file"], "page": r["page"], "scale": r["scale"], "dpi": dpi,
                                  "scale_written": r.get("scale_written", True), "kind": r.get("kind", ""),
                                  "source": r.get("source", ""), "width": pm.width, "height": pm.height,
                                  "swings": px, "arcs": arcs}))
    return sid, (f"{sum(1 for s in px if s['leaf'])} swings with leaf, {len(px)} arcs, {dpi} dpi; all radii: "
                 f"{len(arcs)} arcs, {sum(1 for s in arcs if s['dashed'])} dashed")


def main():
    picks = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    for s in ("pdf", "png", "swings"):
        (out / s).mkdir(parents=True, exist_ok=True)
    print(len(picks), "sheets")
    with ProcessPoolExecutor(5) as ex:
        for sid, msg in ex.map(one, [(r, str(out)) for r in picks]):
            print(sid, msg, flush=True)


if __name__ == "__main__":
    main()
