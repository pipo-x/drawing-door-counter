"""After the model and the linework reader: door candidates, the default rules, and the count.

Pure functions on plain data, shared by count_doors.py, the offline runs (eval/run_pipeline.py) and the review app.
A candidate is never deleted: it carries a state ("on" = counted, "off" = shown as not counted) and the reason, so
a person can flip it.

  reads : {"plain": [(box, score)], "dark": [(box, score)]}   class "door" boxes of each model read
  geom  : {"scale": N, "scale_written": bool, "swings": [...], "arcs": [...]} from swingfit.to_pixels, or None
          ("swings" = arcs from 0.5 m as always; "arcs" = every arc from 0.2 m, dashed ones included)

Rules, in order (each can be switched off in cfg):
  1. one box per opening over all reads; a box is on when its plain score reaches cfg["conf"] or its darkened-read
     score reaches cfg["conf_dark"]
  1a. tiny: a box under cfg["tiny"] times the median side of the sheet's confident boxes is off (the doors of a
      miniature key plan). Works on images too.
  1b. dashed_on: a low-score box (from cfg["dashed_on"]) with a door-size dashed swing under it is turned on
  1c. no_arc_below: a box with no arc of any kind under it and a score under cfg["no_arc_below"] is off; only on
      sheets where the reader finds an arc under cfg["arc_trust"] of the confident boxes
  2. small swing: a box whose arcs are all under cfg["r_door"] metres is off (cupboards, lockers)
  3. a fitted swing with a leaf, cfg["r_door"] or wider, with no counted box on it: a box is added from the
     linework (a low-score model box on the same swing is then marked "hidden": the linework box stands in for it)
  4. a door-size dashed swing with no box on it is added, off (a suggestion)
Does not decide: whether the sheet is a floor plan.
"""

PT_M = 0.0254 / 72
CFG = {"floor": 0.1, "conf": 0.55, "conf_dark": 0.55, "r_door": 0.56, "small_swing": True, "small_leaf_only": False,
       "add_geometry": True, "dashed": True, "dashed_on": 0.0, "no_arc_below": 0.0, "arc_trust": 0.7, "tiny": 0.0,
       "soft": ()}  # "soft": reasons that only flag a box as doubtful ("flag") and leave it counted

# The three presets (README, "Results"). v3 was frozen on 2026-11-11 before its test score. v3.1 was frozen on
# 2026-11-12 on the tuning half of the fresh sheets (fresh/A): two model reads, plain and darkened (gamma 4).
V31_VECTOR = {"conf": 0.55, "conf_dark": 0.55, "small_swing": True, "tiny": 0.45, "no_arc_below": 0.8,
              "dashed_on": 0.1, "dashed": True}
V31_IMAGE = {"conf": 0.55, "conf_dark": 0.70, "tiny": 0.45, "small_swing": False, "dashed": False}
V3_FROZEN = {"small_swing": False, "dashed": False}  # the first report's pipeline: one read, no rules
DARK_GAMMA = 4.0
# v3.1 FAILED its confirm read on vector PDFs (fresh/B: found 95.4% -> 90.8%, real unchanged): the "no swing under
# it" and "small swing" rules switch real doors off on sheets that draw doors without a readable arc.
# v3.2, chosen AFTER that read and so not confirmed: on vector PDFs one read, as v3; only the tiny rule switches
# boxes off; the other two rules flag a box as doubtful and leave it counted, for a person to switch off as a
# group. Images keep the v3.1 image settings (two reads), which did hold on fresh/B.
NO_ARC, SMALL, TINY = "no swing in the linework under it", "small swing", "much smaller than this sheet's doors"
V32_VECTOR = {"conf": 0.55, "small_swing": True, "tiny": 0.45, "no_arc_below": 0.8, "dashed": True,
              "soft": (NO_ARC, SMALL)}
V32_IMAGE = V31_IMAGE


def settings(geom, version="v32"):
    """Settings for a sheet with linework (a vector PDF) or without (an image). Returns (cfg, reads needed).

    version: "v3" (one read, swings added, no other rule), "v31" (failed its confirm read on vector PDFs; kept for
    the record) or "v32" (the default; chosen after the confirm read, so not confirmed).
    """
    if version == "v3":
        return V3_FROZEN, ("plain",)
    if version == "v31":
        return (V31_VECTOR if geom else V31_IMAGE), ("plain", "dark")
    return (V32_VECTOR, ("plain",)) if geom else (V32_IMAGE, ("plain", "dark"))


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def share(a, b):
    """Share of a's area inside b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return 0.0 if w <= 0 or h <= 0 else w * h / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def covers(p, t):
    """The scorer's matching rule: p's centre in t grown 15%, or t's centre in p, or IoU of 0.3."""
    pc = ((p[0] + p[2]) / 2, (p[1] + p[3]) / 2)
    tc = ((t[0] + t[2]) / 2, (t[1] + t[3]) / 2)
    gw, gh = 0.15 * (t[2] - t[0]), 0.15 * (t[3] - t[1])
    return (t[0] - gw <= pc[0] <= t[2] + gw and t[1] - gh <= pc[1] <= t[3] + gh) or \
        (p[0] <= tc[0] <= p[2] and p[1] <= tc[1] <= p[3]) or iou(p, t) >= 0.3


def same_opening(a, b):
    return iou(a, b) >= 0.3 or share(a, b) >= 0.6 or share(b, a) >= 0.6


def merge_reads(reads, floor):
    """One candidate per opening over all reads, best score first, with its best score in each read."""
    flat = sorted(((b, s, name) for name, bs in reads.items() for b, s in bs if s >= floor), key=lambda x: -x[1])
    out = []
    for b, s, name in flat:
        for c in out:
            if same_opening(b, c["box"]):
                c["scores"][name] = max(c["scores"].get(name, 0.0), s)
                break
        else:
            out.append({"box": [float(v) for v in b], "scores": {name: s}})
    return out


def radius_m(w, scale):
    return w["r_pt"] * PT_M * scale


def candidates(reads, geom=None, cfg=None):
    """All candidates of a sheet with their default state. Returns (candidates, notes)."""
    cfg = {**CFG, **(cfg or {})}
    notes, cands = [], []

    def doubt(c, why):
        """A rule says this counted box is doubtful: switch it off, or only flag it when the rule is soft."""
        if why in cfg["soft"]:
            c.setdefault("flag", why)
        else:
            c["state"], c["why"] = "off", why

    for c in merge_reads(reads, cfg["floor"]):
        sp, sd = c["scores"].get("plain", 0.0), c["scores"].get("dark", 0.0)
        on = sp >= cfg["conf"] or sd >= cfg["conf_dark"]
        cands.append({"box": c["box"], "score": round(max(sp, sd), 4), "score_plain": round(sp, 4),
                      "score_dark": round(sd, 4), "from": "model", "state": "on" if on else "off",
                      "why": "" if on else "low score", "arcs": []})
    if cfg["tiny"]:
        sides = [max(c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]) for c in cands if c["score"] >= 0.7]
        if len(sides) >= 5:
            med = sorted(sides)[len(sides) // 2]
            for c in cands:
                if c["state"] == "on" and max(c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]) < cfg["tiny"] * med:
                    doubt(c, TINY)
    if geom:
        scale, arcs = geom["scale"], geom.get("arcs") or geom["swings"]
        for c in cands:
            c["arcs"] = [i for i, w in enumerate(arcs) if covers(c["box"], w["box"])]
        if cfg["dashed_on"]:
            for c in cands:
                if c["why"] == "low score" and c["score"] >= cfg["dashed_on"] and any(
                        arcs[i].get("dashed") and radius_m(arcs[i], scale) >= cfg["r_door"] for i in c["arcs"]):
                    c["state"], c["why"] = "on", "dashed swing under a low-score box"
        if cfg["no_arc_below"]:
            sure = [c for c in cands if c["score"] >= 0.8]
            backed = sum(1 for c in sure if c["arcs"]) / len(sure) if sure else 0.0
            if len(sure) < 5 or backed < cfg["arc_trust"]:
                notes.append(f"The linework reader found a swing under only {backed:.0%} of the confident boxes, so "
                             "the rule that needs a swing under a box is off for this sheet.")
            else:
                for c in cands:
                    if c["state"] == "on" and not c["arcs"] and c["score"] < cfg["no_arc_below"]:
                        doubt(c, NO_ARC)
        if cfg["small_swing"]:
            if not geom.get("scale_written", True):
                notes.append("No scale is written on this sheet, so the small-swing rule (cupboards, lockers) is off.")
            else:
                for c in cands:
                    under = [arcs[i] for i in c["arcs"] if arcs[i]["leaf"] or not cfg["small_leaf_only"]]
                    if c["state"] == "on" and under and all(radius_m(w, scale) < cfg["r_door"] for w in under):
                        doubt(c, SMALL)
        if cfg["add_geometry"]:
            sw, done = geom["swings"], set()
            for i, w in enumerate(sw):
                if i in done or not w["leaf"] or radius_m(w, scale) < cfg["r_door"]:
                    continue
                box = list(w["box"])
                j = w["pair"]
                if 0 <= j < len(sw) and j != i and sw[j]["leaf"] and j not in done:
                    o = sw[j]["box"]
                    box = [min(box[0], o[0]), min(box[1], o[1]), max(box[2], o[2]), max(box[3], o[3])]
                    done.add(j)
                done.add(i)
                hits = [c for c in cands if covers(c["box"], box) or covers(c["box"], w["box"])]
                if any(c["state"] == "on" for c in hits):
                    continue
                cands.append({"box": box, "score": 0.5, "score_plain": 0.0, "score_dark": 0.0, "from": "geometry",
                              "state": "on", "why": "swing in the linework", "arcs": []})
                for c in hits:  # a low-score model box on the same swing: the linework box stands in for it
                    if c["why"] == "low score":
                        c["hidden"] = True
        if cfg["dashed"]:
            for i, w in enumerate(arcs):
                if w.get("dashed") and radius_m(w, scale) >= cfg["r_door"] \
                        and not any(covers(c["box"], w["box"]) for c in cands):
                    cands.append({"box": list(w["box"]), "score": 0.0, "score_plain": 0.0, "score_dark": 0.0,
                                  "from": "dashed", "state": "off", "why": "dashed swing", "arcs": [i]})
        for c in cands:
            if c["from"] != "model" and not c["arcs"]:
                c["arcs"] = [i for i, w in enumerate(arcs) if covers(c["box"], w["box"])]
    return cands, notes


def count(cands):
    return sum(1 for c in cands if c["state"] == "on")
