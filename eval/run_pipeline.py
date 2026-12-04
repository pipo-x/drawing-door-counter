"""Run pipeline.candidates over prepared sheets from stored model reads (how the test sets were counted).

usage: run_pipeline.py <root> <out_dir> --preset v3|v31|v32 [--plain det_plain] [--dark det_g4] [--ids file]
                       [--cfg JSON] [--suffix S]
  <root>/<plain>/<id>.json   detect.py output of the plain read (needed)
  <root>/<dark>/<id>.json    detect.py output of the darkened read (--gamma 4; needed by v31, and by v32 on images)
  <root>/swings/<id>.json    geometry from prep_sheets.py; a sheet without it (an image) is read by the model alone
Writes <out_dir>/<id><suffix>.json: {"doors": counted boxes, "cands": every candidate with its state, "count"}.
--cfg overrides pipeline.CFG, e.g. '{"small_swing": false, "dashed": false}' is the frozen v3 pipeline.
Score the output with score_set.py --rule doors.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pipeline  # noqa: E402


def boxes(path):
    d = json.loads(path.read_text())
    return [([b["x0"], b["y0"], b["x1"], b["y1"]], b["score"]) for b in d["boxes"] if b["name"] == "door"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--plain", default="det_plain")
    ap.add_argument("--dark")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--preset", choices=("v32", "v31", "v3"),
                    help="v32 / v31: those settings per sheet (need --dark for the sheets read twice); "
                         "v3: the first report's pipeline")
    ap.add_argument("--ids")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(a.cfg)
    unknown = set(cfg) - set(pipeline.CFG)
    if unknown:
        sys.exit(f"unknown settings: {sorted(unknown)}")
    if a.preset in ("v31", "v32") and not a.dark:
        sys.exit(f"--preset {a.preset} reads some pages twice: give --dark")
    if a.preset == "v3" and a.dark:
        sys.exit("--preset v3 is one read: leave --dark out")
    ids = set(Path(a.ids).read_text().split()) if a.ids else None
    n = 0
    for dj in sorted((root / a.plain).glob("*.json")):
        sid = dj.stem
        if ids is not None and sid not in ids:
            continue
        sj = root / "swings" / f"{sid}.json"
        geom = json.loads(sj.read_text()) if sj.exists() else None
        if a.preset in ("v31", "v32"):
            use, want = pipeline.settings(geom, a.preset)
        else:
            use, want = (pipeline.V3_FROZEN if a.preset == "v3" else {}), (("plain", "dark") if a.dark else ("plain",))
        reads = {"plain": boxes(dj)}
        if "dark" in want:
            dk = root / a.dark / f"{sid}.json"
            if not dk.exists():
                sys.exit(f"no darkened read for {sid} in {a.dark}")
            reads["dark"] = boxes(dk)
        cands, notes = pipeline.candidates(reads, geom, {**use, **cfg})
        doors = [{"box": c["box"], "score": c["score"], "from": c["from"]} for c in cands if c["state"] == "on"]
        (out / f"{sid}{a.suffix}.json").write_text(json.dumps(
            {"id": sid, "doors": doors, "cands": cands, "count": len(doors), "notes": notes}))
        n += 1
    if n == 0:
        sys.exit("no sheet was run: that is a failure, not a result")
    print(n, "sheets ->", out)


if __name__ == "__main__":
    main()
