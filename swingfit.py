"""Door swings read from a PDF page's linework.

A swing is an arc of about a quarter circle whose radius is a door leaf's width, with the leaf drawn as a straight
line from the hinge (the arc's centre) to one end of the arc. Arcs may be one Bezier, several Beziers, or a chain of
short straight segments (an "exploded" arc).

Does not check: that the arc sits in a wall opening, or that the sheet is a floor plan. A civil sheet's kerb returns
can pass the arc test; the leaf test removes most of them. Planting, stair handrails and rounded wall corners drawn
with an arc and a straight line can pass both tests.

Use it alone, without the door model:

  python swingfit.py sheet.pdf [--page 1] [--scale 96] [--all] [--out swings.json] [--draw swings.png]

or from Python:

  import pymupdf, swingfit
  page = pymupdf.open("sheet.pdf")[0]
  scale, written, swings = swingfit.pick_scale(page)      # or swingfit.find(page, 96) when you know the scale
  print(swingfit.openings([s for s in swings if s.leaf]), "doors, one per opening")
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

try:
    import pymupdf as fitz  # PyMuPDF 1.24.3 and later
except ImportError:  # older PyMuPDF
    import fitz

PT_M = 0.0254 / 72  # metres per PDF point at 1:1
R_MIN_M, R_MAX_M = 0.50, 1.35  # door leaf width
SWEEP_MIN, SWEEP_MAX = 40.0, 125.0  # degrees
FIT_TOL = 0.03  # rms residual / radius


@dataclass
class Swing:
    cx: float
    cy: float
    r: float
    a0: float  # start angle, degrees
    sweep: float  # degrees, positive
    ends: tuple  # ((x, y), (x, y)) arc end points
    kind: str  # "bezier" | "polyline"
    leaf: bool = False
    leaf_end: int = -1  # which arc end the leaf touches
    pair: int = -1  # index of the other leaf of a double door
    pts: list = field(default_factory=list, repr=False)
    pen: tuple = ()  # (stroke width in points, (r, g, b)) of the arc
    seq: int = -1  # draw order (PDF path number) of the arc
    leaf_pen: tuple = ()  # pen of the leaf line, when there is one
    dashed: bool = False  # the arc is a row of separate dashes

    @property
    def box(self):
        xs = [p[0] for p in self.pts] + [self.cx]
        ys = [p[1] for p in self.pts] + [self.cy]
        return (min(xs), min(ys), max(xs), max(ys))

    @property
    def mid(self):
        a = math.radians(self.a0 + self.sweep / 2)
        return (self.cx + self.r * math.cos(a), self.cy + self.r * math.sin(a))


def _bez(p0, c1, c2, p3, n=8):
    out = []
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        out.append((u * u * u * p0[0] + 3 * u * u * t * c1[0] + 3 * u * t * t * c2[0] + t * t * t * p3[0],
                    u * u * u * p0[1] + 3 * u * u * t * c1[1] + 3 * u * t * t * c2[1] + t * t * t * p3[1]))
    return out


def _fit(pts):
    """Least-squares circle (Kasa). Returns cx, cy, r, rms/r or None."""
    n = len(pts)
    if n < 3:
        return None
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    suu = suv = svv = suuu = svvv = suvv = svuu = 0.0
    for x, y in pts:
        u, v = x - mx, y - my
        suu += u * u
        suv += u * v
        svv += v * v
        suuu += u * u * u
        svvv += v * v * v
        suvv += u * v * v
        svuu += v * u * u
    det = suu * svv - suv * suv
    if abs(det) < 1e-9:
        return None
    a = 0.5 * (suuu + suvv)
    b = 0.5 * (svvv + svuu)
    uc = (a * svv - b * suv) / det
    vc = (b * suu - a * suv) / det
    r = math.sqrt(uc * uc + vc * vc + (suu + svv) / n)
    cx, cy = mx + uc, my + vc
    rms = math.sqrt(sum((math.dist((x, y), (cx, cy)) - r) ** 2 for x, y in pts) / n)
    return cx, cy, r, rms / r if r else 1.0


def _sweep(pts, cx, cy):
    """Start angle and signed total sweep along the point order, degrees."""
    angs = [math.atan2(y - cy, x - cx) for x, y in pts]
    tot = 0.0
    for a, b in zip(angs, angs[1:]):
        d = b - a
        while d > math.pi:
            d -= 2 * math.pi
        while d < -math.pi:
            d += 2 * math.pi
        tot += d
    return math.degrees(angs[0]), math.degrees(tot)


def _pt(p):
    return (p.x, p.y)


def _pen(dr):
    """A path's pen: (stroke width in points, colour). In CAD exports the pen usually follows the layer."""
    return (round(dr.get("width") or 0.0, 2), tuple(round(v, 2) for v in (dr.get("color") or ())))


def _primitives(page, meta=None, strokes=None):
    """Curves (as point lists) and straight segments of a page, in unrotated page coordinates.

    Optional book-keeping, which does not change what is returned: `meta` (a dict) receives "curve" and "seg", the
    (pen, draw order) of every curve and segment; `strokes` (a list) receives every connected run of lines or
    curves as (points, pen, draw order), in draw order.
    """
    curves, segs = [], []  # curves: (kind, pts)
    cmeta, smeta = [], []
    for dr in page.get_drawings():
        run_c, run_l = [], []
        tag = (_pen(dr), dr.get("seqno", -1))

        def flush_c():
            if run_c:
                curves.append(("bezier", list(run_c)))
                if strokes is not None:
                    strokes.append((list(run_c), tag[0], tag[1]))
                run_c.clear()

        def flush_l():
            if len(run_l) >= 2:
                _poly_arcs(run_l, curves)
                if strokes is not None:
                    strokes.append((list(run_l), tag[0], tag[1]))
            run_l.clear()

        for it in dr["items"]:
            op = it[0]
            if op == "c":
                flush_l()
                b = _bez(_pt(it[1]), _pt(it[2]), _pt(it[3]), _pt(it[4]))
                if run_c and math.dist(run_c[-1], b[0]) < 0.05:
                    run_c.extend(b[1:])
                else:
                    flush_c()
                    run_c.extend(b)
            elif op == "l":
                flush_c()
                a, b = _pt(it[1]), _pt(it[2])
                segs.append((a, b))
                smeta.append(tag)
                if run_l and math.dist(run_l[-1], a) < 0.05:
                    run_l.append(b)
                else:
                    flush_l()
                    run_l.extend([a, b])
            elif op in ("re", "qu"):
                flush_c()
                flush_l()
                q = it[1].quad if op == "re" else it[1]
                c = [_pt(q.ul), _pt(q.ur), _pt(q.lr), _pt(q.ll)]
                for i in range(4):
                    segs.append((c[i], c[(i + 1) % 4]))
                    smeta.append(tag)
        flush_c()
        flush_l()
        cmeta.extend([tag] * (len(curves) - len(cmeta)))
    _chain(segs, curves, smeta=smeta, cmeta=cmeta)
    if meta is not None:
        meta["curve"], meta["seg"] = cmeta, smeta
    return curves, segs


def _chain(segs, curves, q=0.05, smeta=None, cmeta=None):
    """Join straight segments that sit in separate paths end to end, then look for exploded arcs in the chains."""
    def key(p):
        return (round(p[0] / q), round(p[1] / q))

    def note(i):
        """Curves just added came from the chain starting at short segment i: give them that segment's tag."""
        if cmeta is not None:
            cmeta.extend([smeta[orig[i]]] * (len(curves) - len(cmeta)))

    adj = defaultdict(list)
    short, orig = [], []
    for n, (a, b) in enumerate(segs):
        L = math.dist(a, b)
        if 0.2 <= L <= 40:
            ka, kb = key(a), key(b)
            if ka != kb:
                i = len(short)
                short.append((ka, kb, a, b))
                orig.append(n)
                adj[ka].append(i)
                adj[kb].append(i)
    used = [False] * len(short)

    def walk(i, frm):
        """Follow segment i starting at node `frm` through degree-2 nodes."""
        pts = []
        while True:
            used[i] = True
            ka, kb, a, b = short[i]
            nxt, p = (kb, b) if ka == frm else (ka, a)
            pts.append(p)
            cand = [j for j in adj[nxt] if j != i]
            if len(adj[nxt]) != 2 or used[cand[0]]:
                return pts
            i, frm = cand[0], nxt

    for i, (ka, kb, a, b) in enumerate(short):
        if used[i]:
            continue
        if len(adj[ka]) != 2:
            pts = [a] + walk(i, ka)
        elif len(adj[kb]) != 2:
            pts = [b] + walk(i, kb)
        else:
            continue
        if len(pts) >= 5:
            _poly_arcs(pts, curves)
            note(i)
    for i, (ka, kb, a, b) in enumerate(short):  # closed loops left over
        if not used[i]:
            pts = [a] + walk(i, ka)
            if len(pts) >= 5:
                _poly_arcs(pts, curves)
                note(i)


def _poly_arcs(pts, curves):
    """Find stretches of a connected polyline that turn steadily one way: exploded arcs."""
    n = len(pts)
    if n < 5:
        return
    seg = [(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(n - 1)]
    ln = [math.hypot(*s) for s in seg]
    turn = []
    for i in range(len(seg) - 1):
        if ln[i] < 1e-6 or ln[i + 1] < 1e-6:
            turn.append(None)
            continue
        cr = seg[i][0] * seg[i + 1][1] - seg[i][1] * seg[i + 1][0]
        dt = seg[i][0] * seg[i + 1][0] + seg[i][1] * seg[i + 1][1]
        t = math.degrees(math.atan2(cr, dt))
        ratio = ln[i + 1] / ln[i]
        turn.append(t if 1.5 <= abs(t) <= 35 and 0.4 <= ratio <= 2.5 else None)
    i = 0
    while i < len(turn):
        if turn[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < len(turn) and turn[j + 1] is not None and turn[j + 1] * turn[i] > 0:
            j += 1
        if j - i + 1 >= 3:  # at least 4 segments
            curves.append(("polyline", pts[i:j + 3]))
        i = j + 1


def _dashed(strokes, lo, hi):
    """Arcs drawn as a row of separate dashes.

    A dashed swing leaves the CAD program as short strokes one after another in draw order, in one pen, with gaps
    between them, all on one circle. `strokes` is _primitives' list. Returns [(points, pen, draw order)].
    Does not find: an arc with fewer than three dashes (small scales), or dashes drawn out of order.
    """
    def length(p):
        return sum(math.dist(a, b) for a, b in zip(p, p[1:]))

    short = [(p, pen, seq, length(p)) for p, pen, seq in strokes]
    short = [s if 0.4 <= s[3] <= 0.5 * hi else None for s in short]
    out, i, n = [], 0, len(short)
    while i < n:
        if short[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < n and short[j + 1] is not None and short[j + 1][1] == short[i][1] \
                and short[j + 1][2] - short[j][2] <= 3:
            a, b = short[j], short[j + 1]
            gap = min(math.dist(p, q) for p in (a[0][0], a[0][-1]) for q in (b[0][0], b[0][-1]))
            if not 0.05 < gap <= min(4 * max(a[3], b[3]), 0.5 * hi):
                break
            j += 1
        if j - i >= 2:
            out += _dash_arcs(short[i:j + 1], lo, hi)
        i = j + 1
    return out


def _dash_arcs(chain, lo, hi):
    """Stretches of a chain of dashes that lie on one door-size circle."""
    def run_from(a):
        """Longest stretch starting at dash a that fits one circle: (last dash, fit) or None."""
        best = None
        for b in range(a + 2, min(len(chain), a + 80)):
            f = _fit([p for s in chain[a:b + 1] for p in s[0]])
            if not f or f[3] > FIT_TOL or f[2] > 1.05 * hi:
                break
            best = (b, f)
        return best

    out, a = [], 0
    while a + 2 < len(chain):
        # a straight dash just before the arc can pass with its first two dashes: take the longest of three starts
        runs = [(s, run_from(s)) for s in (a, a + 1, a + 2) if s + 2 < len(chain)]
        runs = [(s, r) for s, r in runs if r]
        if not runs:
            a += 1
            continue
        s, (b, (cx, cy, r, _)) = max(runs, key=lambda x: x[1][0] - x[0])
        part = chain[s:b + 1]
        pts = [p for d in part for p in d[0]]
        cover = _coverage(pts, cx, cy)
        ink = sum(d[3] for d in part)
        gaps = sum(min(math.dist(p, q) for p in (u[0][0], u[0][-1]) for q in (v[0][0], v[0][-1]))
                   for u, v in zip(part, part[1:]))
        tangent = 0
        for d in part:  # a dash of an arc runs across the radius, not along it
            (x0, y0), (x1, y1) = d[0][0], d[0][-1]
            mx, my = (x0 + x1) / 2 - cx, (y0 + y1) / 2 - cy
            L, R = math.hypot(x1 - x0, y1 - y0), math.hypot(mx, my)
            if L > 1e-6 and R > 1e-6 and abs((x1 - x0) * mx + (y1 - y0) * my) / (L * R) <= 0.42:
                tangent += 1
        if (r >= lo and cover is not None and SWEEP_MIN <= cover[1] <= SWEEP_MAX
                and 0.12 <= gaps / max(1e-6, ink + gaps) <= 0.75 and tangent >= 0.8 * len(part)
                and _steady(part, r)):
            out.append((pts, part[0][1], part[0][2]))
        a = b + 1
    return out


def _steady(part, r):
    """True when the dashes turn steadily, each by about its spacing / radius, as on an arc.

    Two straight dashed lines meeting at a corner also fit a circle over a few dashes; there the turn is zero,
    then large, then zero.
    """
    mids = [((d[0][0][0] + d[0][-1][0]) / 2, (d[0][0][1] + d[0][-1][1]) / 2) for d in part]
    dirs = []
    for k, d in enumerate(part):
        vx, vy = d[0][-1][0] - d[0][0][0], d[0][-1][1] - d[0][0][1]
        nx, ny = (mids[k + 1][0] - mids[k][0], mids[k + 1][1] - mids[k][1]) if k + 1 < len(part) else \
            (mids[k][0] - mids[k - 1][0], mids[k][1] - mids[k - 1][1])
        if vx * nx + vy * ny < 0:  # a dash may be drawn backwards: point it along the chain
            vx, vy = -vx, -vy
        dirs.append(math.atan2(vy, vx))
    good, sign = 0, 0
    for k in range(len(part) - 1):
        t = dirs[k + 1] - dirs[k]
        while t > math.pi:
            t -= 2 * math.pi
        while t < -math.pi:
            t += 2 * math.pi
        want = math.dist(mids[k], mids[k + 1]) / r
        if sign == 0 and abs(t) > 1e-3:
            sign = 1 if t > 0 else -1
        if t * sign > 0 and 0.4 * want <= abs(t) <= 2.5 * want:
            good += 1
    n = len(part) - 1
    return good >= (n if n < 4 else n - 1)


def find(page, scale, need_leaf=True, r_min_m=None, dashed=False):
    """Door swings on a page. `scale` is the drawing scale denominator N of 1:N (96 for 1/8" = 1').

    `r_min_m` lowers the smallest radius read (cupboards and lockers draw swings under 0.5 m). `dashed` also reads
    swings drawn as a row of separate dashes (door-size only). Both are off by default, and the default result is
    what it was before these options existed.
    """
    meta, strokes = {}, ([] if dashed else None)
    curves, segs = _primitives(page, meta, strokes)
    lo, hi = (r_min_m or R_MIN_M) / (PT_M * scale), R_MAX_M / (PT_M * scale)
    arcs = []
    for (kind, pts), (pen, seq) in zip(curves, meta["curve"]):
        f = _fit(pts)
        if not f:
            continue
        cx, cy, r, res = f
        if not lo <= r <= hi or res > FIT_TOL:
            continue
        a0, sw = _sweep(pts, cx, cy)
        arcs.append([cx, cy, r, a0, sw, kind, pts, pen, seq])
    if dashed:
        for pts, pen, seq in _dashed(strokes, R_MIN_M / (PT_M * scale), hi):
            cx, cy, r, _ = _fit(pts)
            a0, sw = _sweep(pts, cx, cy)
            arcs.append([cx, cy, r, a0, sw, "dashed", pts, pen, seq])

    # arcs on the same circle are one arc (split swings) or a full circle (grid bubbles): merge, then test the sweep
    grid = defaultdict(list)
    for i, a in enumerate(arcs):
        grid[(round(a[0] / hi), round(a[1] / hi))].append(i)
    seen, groups = set(), []
    for i, a in enumerate(arcs):
        if i in seen:
            continue
        g = [i]
        seen.add(i)
        gx, gy = round(a[0] / hi), round(a[1] / hi)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid[(gx + dx, gy + dy)]:
                    b = arcs[j]
                    if j not in seen and math.dist(a[:2], b[:2]) < 0.06 * a[2] and abs(a[2] - b[2]) < 0.06 * a[2]:
                        g.append(j)
                        seen.add(j)
        groups.append(g)

    out = []
    for g in groups:
        pts = [p for j in g for p in arcs[j][6]]
        kind = arcs[g[0]][5]
        if len(g) > 1:
            f = _fit(pts)
            if not f or f[3] > FIT_TOL:
                continue
            cx, cy, r, _ = f
            cover = _coverage(pts, cx, cy)
            if cover is None:
                continue
            a0, sw = cover
        else:
            cx, cy, r, a0, sw = arcs[g[0]][:5]
            if sw < 0:
                a0, sw = a0 + sw, -sw
        if not SWEEP_MIN <= sw <= SWEEP_MAX:
            continue
        e0 = (cx + r * math.cos(math.radians(a0)), cy + r * math.sin(math.radians(a0)))
        e1 = (cx + r * math.cos(math.radians(a0 + sw)), cy + r * math.sin(math.radians(a0 + sw)))
        out.append(Swing(cx, cy, r, a0, sw, (e0, e1), kind, pts=pts, pen=arcs[g[0]][7],
                         seq=min(arcs[j][8] for j in g), dashed=all(arcs[j][5] == "dashed" for j in g)))

    _leaves(out, segs, hi, meta["seg"])
    if need_leaf:
        out = [s for s in out if s.leaf]
    _pairs(out)
    return out


def _coverage(pts, cx, cy):
    """Angular span covered by points on a circle: (start, sweep) if they form one arc, else None."""
    angs = sorted(math.degrees(math.atan2(y - cy, x - cx)) % 360 for x, y in pts)
    gaps = [(angs[(i + 1) % len(angs)] - angs[i]) % 360 for i in range(len(angs))]
    k = max(range(len(gaps)), key=gaps.__getitem__)
    if gaps[k] < 200:  # more than 160 degrees covered: a circle or a big arc
        return None
    return angs[(k + 1) % len(angs)], 360 - gaps[k]


def _leaves(swings, segs, hi, smeta=None):
    """Mark swings that have a leaf: a straight line about one radius long from the hinge to an arc end."""
    # The leaf lies along the radius from the hinge to one arc end. Some offices draw it full length, some inset
    # from both ends, some as a thin rectangle: accept any straight segment on that radius covering half of it.
    cell = hi
    grid = defaultdict(list)
    for n, (a, b) in enumerate(segs):
        L = math.dist(a, b)
        if L < 0.2 * cell or L > 1.3 * cell:
            continue
        grid[(int((a[0] + b[0]) / 2 // cell), int((a[1] + b[1]) / 2 // cell))].append((a, b, L, n))
    for s in swings:
        gx, gy = int(s.cx // cell), int(s.cy // cell)
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for a, b, L, n in grid[(gx + dx, gy + dy)]:
                    if not 0.5 * s.r <= L <= 1.25 * s.r:
                        continue
                    for k, e in enumerate(s.ends):
                        ux, uy = (e[0] - s.cx) / s.r, (e[1] - s.cy) / s.r
                        ta = ((a[0] - s.cx) * ux + (a[1] - s.cy) * uy) / s.r
                        tb = ((b[0] - s.cx) * ux + (b[1] - s.cy) * uy) / s.r
                        pa = abs((a[0] - s.cx) * uy - (a[1] - s.cy) * ux) / s.r
                        pb = abs((b[0] - s.cx) * uy - (b[1] - s.cy) * ux) / s.r
                        if max(pa, pb) > 0.1 or min(ta, tb) < -0.15 or max(ta, tb) > 1.2:
                            continue
                        score = pa + pb
                        if best is None or score < best[0]:
                            best = (score, k, n)
        if best:
            s.leaf, s.leaf_end = True, best[1]
            if smeta is not None:
                s.leaf_pen = smeta[best[2]][0]


def _pairs(swings):
    """Two leaves closing on each other are one door: hinges about r1 + r2 apart, closed ends meeting."""
    for i, a in enumerate(swings):
        if a.pair >= 0:
            continue
        for j in range(i + 1, len(swings)):
            b = swings[j]
            if b.pair >= 0:
                continue
            d = math.dist((a.cx, a.cy), (b.cx, b.cy))
            if abs(d - (a.r + b.r)) > 0.2 * (a.r + b.r):
                continue
            # a sill line can pass the leaf test at the closed end, so the leaf end is not trusted here
            if min(math.dist(p, q) for p in a.ends for q in b.ends) < 0.25 * max(a.r, b.r):
                a.pair, b.pair = j, i
                break


def openings(swings):
    """Number of doors counted one per opening (a pair of leaves is one door)."""
    return sum(1 for i, s in enumerate(swings) if s.pair < 0 or s.pair > i)


def to_pixels(page, swings, width):
    """Swing boxes, mid points and hinge points in the pixels of an image of the displayed page `width` px wide."""
    rot = page.rotation_matrix
    k = width / page.rect.width
    out = []
    for s in swings:
        x0, y0, x1, y1 = s.box
        c = [fitz.Point(x, y) * rot for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        m = fitz.Point(*s.mid) * rot
        h = fitz.Point(s.cx, s.cy) * rot
        e = [fitz.Point(*p) * rot for p in s.ends]
        out.append({"box": [min(p.x for p in c) * k, min(p.y for p in c) * k,
                            max(p.x for p in c) * k, max(p.y for p in c) * k],
                    "mid": [m.x * k, m.y * k], "kind": s.kind, "leaf": s.leaf, "pair": s.pair,
                    "r_pt": s.r, "sweep": s.sweep,
                    "hinge": [h.x * k, h.y * k], "ends": [[p.x * k, p.y * k] for p in e], "leaf_end": s.leaf_end,
                    "pen": s.pen, "leaf_pen": s.leaf_pen, "seq": s.seq, "dashed": s.dashed})
    return out


# ---- the drawing scale, and a command line ---------------------------------------------------------------------

IMPERIAL = {'1/16"': 192, '3/32"': 128, '1/8"': 96, '3/16"': 64, '1/4"': 48, '3/8"': 32, '1/2"': 24, '3/4"': 16,
            '1"': 12}
KNOWN = (20, 25, 48, 50, 64, 75, 96, 100, 125, 150, 192, 200, 250)
GUESSES = (100, 96, 50, 200)  # tried when no scale is written on the sheet


def written_scales(text):
    """Drawing scales written in a page's text, as denominators, in reading order: "1:100" -> 100, 1/8" = 1' -> 96."""
    out = []
    for m in re.finditer(r"\b1\s*:\s*(\d{2,4})\b", text):
        n = int(m.group(1))
        if n in KNOWN and n not in out:
            out.append(n)
    for m in re.finditer(r'(\d/\d{1,2}"|1")\s*=\s*1\'', text):
        n = IMPERIAL.get(m.group(1))
        if n and n not in out:
            out.append(n)
    return out


def pick_scale(page, scale=None):
    """The scale to read a page at, and its swings: (scale, was it written or given, swings with and without a leaf).

    With no `scale` given: each of the first three scales written on the page is tried and the one that gives the
    most swings with a leaf wins. A page with no written scale gets the best of GUESSES, which is a guess: the
    radius limits then rest on it.
    Does not check: that one scale holds for every view on the sheet.
    """
    if scale:
        return scale, True, find(page, scale, need_leaf=False)
    written = written_scales(page.get_text())
    best = None
    for n in (written[:3] or GUESSES):
        sw = find(page, n, need_leaf=False)
        k = sum(1 for s in sw if s.leaf)
        if best is None or k > best[0]:
            best = (k, n, sw)
    return best[1], bool(written), best[2]


def main():
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Door swings from the linework of one PDF page.")
    ap.add_argument("pdf")
    ap.add_argument("--page", type=int, default=1, help="page number, from 1")
    ap.add_argument("--scale", type=int, help="drawing scale denominator N of 1:N; default: read from the sheet")
    ap.add_argument("--all", action="store_true",
                    help="also read arcs down to 0.2 m (cupboards, lockers) and swings drawn as dashes")
    ap.add_argument("--out", help="write the swings here as JSON")
    ap.add_argument("--draw", help="write a picture here: green = swing with a leaf, red = arc only, blue = a pair")
    ap.add_argument("--width", type=int, default=5000, help="width in px of the picture and of the JSON's boxes")
    a = ap.parse_args()
    with fitz.open(a.pdf) as d:
        if not 1 <= a.page <= d.page_count:
            raise SystemExit(f"the PDF has {d.page_count} page(s)")
        pg = d[a.page - 1]
        scale, written, sw = pick_scale(pg, a.scale)
        if a.all:
            sw = find(pg, scale, need_leaf=False, r_min_m=0.2, dashed=True)
        k = a.width / pg.rect.width
        px = to_pixels(pg, sw, a.width)
        leaf = [s for s in sw if s.leaf]
        print(f"scale 1:{scale}" + ("" if written else " (not written on the sheet: a guess)") +
              f"; {len(sw)} arcs, {len(leaf)} with a leaf, {openings(leaf)} doors counted one per opening")
        if not sw:
            print("no arc of door size was found: is this a vector PDF of a floor plan?")
        if a.out:
            Path(a.out).write_text(json.dumps({
                "file": Path(a.pdf).name, "page": a.page, "scale": scale, "scale_written": written,
                "width": a.width, "height": round(pg.rect.height * k), "doors": openings(leaf), "swings": px}))
        if a.draw:
            pm = pg.get_pixmap(matrix=fitz.Matrix(k, k), alpha=False)
            img = fitz.open()
            p = img.new_page(width=pm.width, height=pm.height)
            p.insert_image(p.rect, pixmap=pm)
            for s in px:
                p.draw_rect(fitz.Rect(*s["box"]), color=(0, 0.7, 0) if s["leaf"] else (1, 0, 0), width=4)
            for i, s in enumerate(px):
                if s["pair"] > i:
                    p.draw_line(fitz.Point(*s["mid"]), fitz.Point(*px[s["pair"]]["mid"]), color=(0, 0, 1), width=4)
            p.get_pixmap(alpha=False).save(a.draw)
            img.close()


if __name__ == "__main__":
    main()
