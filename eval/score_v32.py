"""v3 against v3.2 on vector sheets, in the user view, with and without the group switches of the review layer.

usage: score_v32.py <root> [<root> ...]        roots with truth/, det_plain/, swings/
Per root: v3; v3.2 as it comes out (no click); v3.2 after a careful person has used the group switches of the
review app: on each sheet, a whole group (boxes flagged for one reason, or boxes not counted for one reason) is
switched when that removes at least 2 errors. Says how many such clicks it took. That last line is a ceiling: the
simulated person knows the truth.
v3.2 was chosen after its confirm sheets had been read: nothing here is a confirmation.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pipeline  # noqa: E402
from run_pipeline import boxes  # noqa: E402
from score_set import score_sheet  # noqa: E402


def score(t, cands, on):
    return score_sheet(t, [(c["box"], c["score"]) for c, s in zip(cands, on) if s], "user")


def main():
    roots = [Path(r) for r in sys.argv[1:]]
    if not roots:
        sys.exit("give at least one root")
    for root in roots:
        tot = {k: defaultdict(int) for k in ("v3", "v32", "v32+groups")}
        clicks = n = 0
        used = defaultdict(int)
        for tp in sorted((root / "truth").glob("*.json")):
            t = json.loads(tp.read_text())
            if "of" in t:
                continue
            sid = t["id"]
            reads = {"plain": boxes(root / "det_plain" / f"{sid}.json")}
            geom = json.loads((root / "swings" / f"{sid}.json").read_text())
            c3, _ = pipeline.candidates(reads, geom, pipeline.V3_FROZEN)
            cfg, _ = pipeline.settings(geom, "v32")
            c32, _ = pipeline.candidates(reads, geom, cfg)
            c32 = [c for c in c32 if not c.get("hidden")]
            on = [c["state"] == "on" for c in c32]
            r3, r = score(t, c3, [c["state"] == "on" for c in c3]), score(t, c32, on)
            for k, x in (("v3", r3), ("v32", r)):
                for f in ("truth", "tp", "fp", "dup", "fn"):
                    tot[k][f] += x[f]
            groups = defaultdict(list)
            for i, c in enumerate(c32):
                key = c.get("flag") or (c["why"] if c["state"] == "off" else None)
                if key:
                    groups[key].append(i)
            cur = r
            while True:
                best = None
                for key, idx in groups.items():
                    for state in (True, False):
                        new = list(on)
                        for i in idx:
                            new[i] = state
                        if new == on:
                            continue
                        rn = score(t, c32, new)
                        gain = (cur["fp"] + cur["dup"] + cur["fn"]) - (rn["fp"] + rn["dup"] + rn["fn"])
                        if best is None or gain > best[0]:
                            best = (gain, new, rn, key)
                if not best or best[0] < 2:
                    break
                on, cur = best[1], best[2]
                clicks += 1
                used[best[3]] += 1
            for f in ("truth", "tp", "fp", "dup", "fn"):
                tot["v32+groups"][f] += cur[f]
            n += 1
        if n == 0:
            sys.exit(f"no vector sheets under {root}")
        print(f"\n{root}: {n} vector sheets, {tot['v3']['truth']} doors")
        for k, label in (("v3", "v3"), ("v32", "v3.2, no click"),
                         ("v32+groups", f"v3.2 + {clicks} group clicks in all")):
            x = tot[k]
            w = x["fp"] + x["dup"]
            print(f"   {label:34s} found {x['tp'] / x['truth']:.3f}  real {x['tp'] / max(1, x['tp'] + w):.3f}  "
                  f"wrong {w:4d}  missed {x['fn']:4d}")
        if used:
            print("   group clicks by reason:", dict(used))


if __name__ == "__main__":
    main()
