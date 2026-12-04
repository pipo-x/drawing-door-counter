"""Score door predictions against truth, one door per opening.

usage: score_set.py <truth_dir> <pred_dir> [--rule doors|v3|y2] [--view legacy|user] [--conf 0.4] [--ids file]
                    [--suffix S] [--out result.json]
  --rule doors : pipeline output {"doors": [{"box", "score"}]} (run_pipeline.py, or count_doors.py's JSON)
  --rule v3    : raw detect.py output of the three-class model; class "door" at or above --conf counts
  --rule y2    : raw detect.py output of the previous model (one class, "door or window"; not in this repo),
                 with the shape rule that named its doors. Kept because it scored the baseline in the README.

Truth, one file per sheet, <truth_dir>/<id>.json:
  {"id": "...", "tier": "cad", "source": "...", "doors": [{"box": [x0, y0, x1, y1], "kind": "swing"}, ...]}
boxes in the pixels of the image that was read. kind: "swing" (a hinged door), "noswing" (sliding, roller, lift),
"unsure", "cupboard" (cupboards and lockers), "keyplan" (a door of a miniature key plan). Results are grouped by
"tier" (any label; build_image_tiers.py expects "cad" or "exploded" and also a "dpi" field, the render's dpi).

Matching is one-to-one, highest score first: a prediction matches a truth door when its centre is inside the truth
box grown by 15%, or the truth centre is inside the prediction, or their IoU is at least 0.3. A second prediction
on a matched door is a duplicate and counts as a false alarm. Predictions on a no-swing door (sliding, roller) or on
a door the truth marks "unsure" are set aside: neither right nor wrong. No-swing doors are scored separately.

Reports per tier: found = matched swing doors / swing doors; real = matched / (matched + false alarms);
exact = share of sheets whose count is exactly right; err = mean |count - truth|.
Does not check: box tightness, or door type.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def hit(p, t):
    pc = ((p[0] + p[2]) / 2, (p[1] + p[3]) / 2)
    tc = ((t[0] + t[2]) / 2, (t[1] + t[3]) / 2)
    gw, gh = 0.15 * (t[2] - t[0]), 0.15 * (t[3] - t[1])
    if t[0] - gw <= pc[0] <= t[2] + gw and t[1] - gh <= pc[1] <= t[3] + gh:
        return True
    if p[0] <= tc[0] <= p[2] and p[1] <= tc[1] <= p[3]:
        return True
    return iou(p, t) >= 0.3


def y2_doors(boxes, conf):
    kept = [b for b in boxes if b["score"] >= conf]
    sq = [min(b["x1"] - b["x0"], b["y1"] - b["y0"]) for b in kept
          if max(b["x1"] - b["x0"], b["y1"] - b["y0"]) / max(1.0, min(b["x1"] - b["x0"], b["y1"] - b["y0"])) < 1.5]
    ref = statistics.median(sq) if sq else None
    out = []
    for b in kept:
        w, h = b["x1"] - b["x0"], b["y1"] - b["y0"]
        short, asp = max(1.0, min(w, h)), max(w, h) / max(1.0, min(w, h))
        door = asp < 1.8 or (asp <= 3.0 and ref is not None and short >= 0.6 * ref)
        if door:
            out.append(([b["x0"], b["y0"], b["x1"], b["y1"]], b["score"]))
    return out


def preds_of(path, rule, conf):
    d = json.loads(path.read_text())
    if rule == "doors":
        return [(x["box"], x.get("score", 1.0)) for x in d["doors"]]
    if rule == "y2":
        return y2_doors(d["boxes"], conf)
    return [([b["x0"], b["y0"], b["x1"], b["y1"]], b["score"]) for b in d["boxes"]
            if b["name"] == "door" and b["score"] >= conf]


def score_sheet(truth, preds, view="legacy"):
    """view "legacy": boxes on cupboards, lockers, key-plan doors, no-swing doors and can't-tell items are set
    aside (how the first report scored). view "user": a box on a cupboard, a locker or a door of the miniature key
    plan is wrong, as a person looking at the result sees it; only no-swing doors and can't-tell items are set
    aside, and the count is every box shown."""
    swing = [t["box"] for t in truth["doors"] if t.get("kind", "swing") == "swing"]
    aside_kinds = ("noswing", "unsure") if view == "user" else ("noswing", "unsure", "cupboard", "keyplan")
    aside = [t["box"] for t in truth["doors"] if t.get("kind") in aside_kinds]
    cup = [t["box"] for t in truth["doors"] if t.get("kind") == "cupboard"] if view == "user" else []
    key = [t["box"] for t in truth["doors"] if t.get("kind") == "keyplan"] if view == "user" else []
    used, tp, fp, dup, asd, on_cup, on_key = set(), 0, 0, 0, 0, 0, 0
    aside_hit = set()
    for p, _ in sorted(preds, key=lambda x: -x[1]):
        m = [i for i, t in enumerate(swing) if hit(p, t)]
        free = [i for i in m if i not in used]
        if free:
            used.add(max(free, key=lambda i: iou(p, swing[i])))
            tp += 1
        elif m:
            dup += 1
        else:
            a = [i for i, t in enumerate(aside) if hit(p, t)]
            if a:
                asd += 1
                aside_hit.update(a)
            else:
                fp += 1
                on_cup += any(hit(p, t) for t in cup)
                on_key += any(hit(p, t) for t in key)
    ns = [t for t in truth["doors"] if t.get("kind") == "noswing"]
    return {"truth": len(swing), "tp": tp, "fp": fp, "dup": dup, "fn": len(swing) - tp, "aside": asd,
            "on_cupboard": on_cup, "on_keyplan": on_key,
            "count": len(preds) if view == "user" else tp + fp + dup, "noswing": len(ns),
            "noswing_found": sum(1 for i, t in enumerate(aside) if i in aside_hit and
                                 any(t is x["box"] or t == x["box"] for x in ns))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("truth")
    ap.add_argument("pred")
    ap.add_argument("--rule", default="v3")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--ids")
    ap.add_argument("--out")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--view", default="legacy", choices=("legacy", "user"))
    a = ap.parse_args()
    ids = set(Path(a.ids).read_text().split()) if a.ids else None
    rows = []
    for tp in sorted(Path(a.truth).glob("*.json")):
        t = json.loads(tp.read_text())
        if ids is not None and t["id"] not in ids:
            continue
        pp = Path(a.pred) / f"{t['id']}{a.suffix}.json"
        if not pp.exists():
            print("no prediction:", t["id"])
            continue
        r = score_sheet(t, preds_of(pp, a.rule, a.conf), a.view)
        r.update(id=t["id"], tier=t.get("tier", "?"), source=t.get("source", "?"))
        rows.append(r)
    if not rows:
        raise SystemExit("no sheet was scored: that is a failure, not a result")
    tiers = defaultdict(list)
    for r in rows:
        tiers[r["tier"]].append(r)
    summary = {}
    print(f"view: {a.view}")
    print(f"{'tier':14s} sheets doors  found   real     F1  exact  err/sheet  dup   no-swing found")
    for tier, rs in sorted(tiers.items()):
        T = sum(r["truth"] for r in rs)
        tp = sum(r["tp"] for r in rs)
        bad = sum(r["fp"] + r["dup"] for r in rs)
        rec = tp / T if T else float("nan")
        prec = tp / (tp + bad) if tp + bad else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        exact = sum(r["count"] == r["truth"] for r in rs) / len(rs)
        err = sum(abs(r["count"] - r["truth"]) for r in rs) / len(rs)
        ns, nsf = sum(r["noswing"] for r in rs), sum(r["noswing_found"] for r in rs)
        summary[tier] = {"sheets": len(rs), "doors": T, "found": rec, "real": prec, "f1": f1, "exact": exact,
                         "err": err, "dup": sum(r["dup"] for r in rs), "noswing": ns, "noswing_found": nsf,
                         "wrong": bad, "on_cupboard": sum(r["on_cupboard"] for r in rs),
                         "on_keyplan": sum(r["on_keyplan"] for r in rs), "aside": sum(r["aside"] for r in rs)}
        print(f"{tier:14s} {len(rs):6d} {T:5d}  {rec:5.3f}  {prec:5.3f}  {f1:5.3f}  {exact:5.2f}  {err:9.2f}  "
              f"{sum(r['dup'] for r in rs):3d}   {nsf}/{ns}")
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "sheets": rows}, indent=1))


if __name__ == "__main__":
    main()
