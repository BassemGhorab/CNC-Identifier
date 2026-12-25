"""The round envelope of a part whose coaxial faces alone do not close a half-section, because milling has taken all of
the round surface over some length. Where a coaxial face is the outermost thing it is used exactly; elsewhere the solid is
cut across and the largest radius found there bridges the gap."""
import math

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopoDS import TopoDS

from .graph import TOL, clean, explore, same

CLEAR = 1.0         # mm: how far a bridge stays below a broken edge, for no insert cuts a sharp inside corner on it
SLIGHT = 0.5        # mm: a smaller difference in radius is not worth a cut of its own
FINE = 2e-3         # mm: how well a sampled cross-section repeats a radius


class Piece:
    """Part of the envelope between two heights, top to bottom. `seg` is the coaxial face it lies on, None for a bridge."""

    def __init__(self, top, low, r0, r1, seg=None):
        self.top, self.low, self.r0, self.r1, self.seg, self.settled = top, low, r0, r1, seg, False


def reach(shape, z):
    """Largest distance from the axis in the cross-section at a height."""
    cut = BRepAlgoAPI_Section(shape, gp_Pln(gp_Pnt(0, 0, float(z)), gp_Dir(0, 0, 1)), True)
    best = 0.0
    for e in explore(cut.Shape(), TopAbs_EDGE):
        c = BRepAdaptor_Curve(TopoDS.Edge(e))
        a, b = c.FirstParameter(), c.LastParameter()
        r = lambda t: math.hypot(c.Value(t).X(), c.Value(t).Y())
        t, step = max((a + (b - a) * i / 32 for i in range(33)), key=r), (b - a) / 32
        while step > (b - a) * 1e-6:                     # close in on the farthest point
            step /= 2
            t = max((max(a, t - step), t, min(b, t + step)), key=r)
        best = max(best, r(t))
    return best


def radius(seg, z):
    """Radius of a coaxial line or arc at a height, None outside it."""
    (r0, z0), (r1, z1) = sorted((seg.p, seg.q), key=lambda k: k[1])
    if not z0 - TOL <= z <= z1 + TOL:
        return None
    for r, k in (seg.p, seg.q):
        if same(z, k):
            return r
    if not seg.centre:
        return r0 + (r1 - r0) * min(1.0, max(0.0, (z - z0) / (z1 - z0))) if z1 - z0 > TOL else max(r0, r1)
    size = math.hypot(r0 - seg.centre[0], z0 - seg.centre[1])
    side = 1 if bulge(seg) else -1
    return seg.centre[0] + side * math.sqrt(max(0.0, size ** 2 - (z - seg.centre[1]) ** 2))


def bulge(seg):
    """True when an arc of the half-section lies on the far side of its centre from the axis."""
    if "bulge" in seg.tags:
        return seg.tags["bulge"]
    ends = seg.p[0] + seg.q[0] - 2 * seg.centre[0]
    if abs(ends) > TOL:
        return ends > 0
    p, _ = seg.faces[0].samples(5)                       # half a turn, as in a groove with a round bottom
    return float(np.hypot(p[:, 0], p[:, 1]).mean()) > seg.centre[0]


def heights(faces, segs):
    """Where anything begins or ends along the axis, from the top down."""
    z = [e.points[k][2] for f in faces for e in f.edges for k in (0, -1)] + [k(e.points[:, 2]) for f in faces for e in f.edges for k in (min, max)]
    z += [k[1] for s in segs for k in (s.p, s.q)] + [k for f in faces if not f.edges for k in f.height()]
    out = []
    for v in sorted(z, reverse=True):
        if not out or out[-1] - v > 10 * TOL:
            out.append(float(v))
    return out


def outside(faces, segs, shape):
    """[Piece] of the outside, without gaps from the top of the part to its bottom."""
    levels, out = heights(faces, segs), []
    points = np.vstack([p for f in faces for p in ([f.points, f.samples(5)[0]] if f.kind != "plane" else [f.points])])
    points = np.c_[np.hypot(points[:, 0], points[:, 1]), points[:, 2]]
    for top, low in zip(levels, levels[1:]):
        size = top - low
        zs = [top - size * k for k in ((0.01, 0.5, 0.99) if size > 0.05 else (0.5,))]
        on = [s for s in segs if radius(s, top) is not None and radius(s, low) is not None]
        best = max(on, key=lambda s: radius(s, zs[len(zs) // 2]), default=None)
        near = points[(points[:, 1] < top + TOL) & (points[:, 1] > low - TOL)]
        if best and all(r < radius(best, min(top, max(low, z))) + FINE for r, z in near):    # nothing stands out: no need to cut
            out.append(Piece(top, low, radius(best, top), radius(best, low), best))
            continue
        real = [reach(shape, z) for z in zs]
        if best and all(radius(best, z) > r - FINE for z, r in zip(zs, real)):
            piece = Piece(top, low, radius(best, top), radius(best, low), best)
        else:
            straight = len(real) == 3 and abs(real[1] - (real[0] + real[2]) / 2) < FINE
            if straight and abs(real[0] - real[2]) > 2 * FINE:
                lean = (real[2] - real[0]) / 0.98
                piece = Piece(top, low, real[0] - 0.01 * lean, real[2] + 0.01 * lean)
            else:
                big = max(real if straight or len(real) == 1 else real + [reach(shape, top - size * k) for k in (0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9)])
                piece = Piece(top, low, big, big)
        out.append(piece)
    return _fill(_join(out))


def _join(pieces):
    out = []
    for p in pieces:
        q = out[-1] if out else None
        flat = q and same(q.r0, q.r1, FINE) and same(p.r0, p.r1, FINE)
        if q and q.seg is p.seg and (p.seg or flat and same(q.r1, p.r0, FINE)):
            q.low, q.r1 = p.low, p.r1 if p.seg else max(q.r1, p.r1)
            q.r0 = q.r0 if p.seg else q.r1
            q.settled = q.settled and p.settled
        else:
            out.append(p)
    return out


def bridge_at(rim, real, broken):
    """Radius of a bridge that ends at a rim. Beside a chamfer or rounding it runs a little lower, so that the finished
    edge has no inside corner on it, but never through the solid, which reaches `real` there."""
    low = max(real, rim - CLEAR)
    return low if broken and low < rim - 0.2 else rim


def _fill(pieces):
    """A bridge that lies deeper than what is on both sides of it is not turned: the round stays there until it is milled.
    Nor is one that is hardly smaller than what is beside it."""
    while True:
        for a, p, b in zip([None, *pieces], pieces, [*pieces[1:], None]):
            r, beside = max(p.r0, p.r1), ([a.r1] if a else []) + ([b.r0] if b else [])
            rim = min(beside) if len(beside) == 2 and r < min(beside) - TOL else \
                next((k for k in beside if r + TOL < k < r + SLIGHT and same(p.r0, p.r1, FINE)), None)
            if p.seg is None and rim is not None and not p.settled:
                broken = [k.seg is not None and k.seg.kind != "cylinder" and same(e, rim) for k, e in ((a, a.r1 if a else 0), (b, b.r0 if b else 0)) if k]
                rim, p.settled = bridge_at(rim, r, any(broken)), True
                p.r0 = p.r1 = rim
                pieces = _join(pieces)
                break
        else:
            return pieces


def bore(faces, segs, is_air):
    """[([Piece], open at the top, open at the bottom)]: runs of coaxial walls round an open axis. A stretch where milling has taken the wall is bridged at the
    smaller radius of its two sides; solid material on the axis ends a run. A wall counts only if all is open between it and
    the axis, over its whole height: the outer wall of a ring round a hub does not, even where a centre hole opens the hub.
    A run is open where the part goes no further into it: at an end face, or in one that lies deeper than the end of the part."""
    levels, runs = heights(faces, segs), [[]]
    open_to = lambda r, z: all(is_air(np.array([k * r * math.cos(a), k * r * math.sin(a), z])) for k in np.linspace(0.05, 0.95, 10) for a in (0.3, 2.4, 4.5))
    ends = lambda s: sorted((s.p[1], s.q[1]), reverse=True)
    inside = lambda s: [ends(s)[0] - k * (ends(s)[0] - ends(s)[1]) for k in (0.02, 0.5, 0.98)]
    segs = [s for s in segs if all(open_to(radius(s, z), z) for z in inside(s))]
    for top, low in zip(levels, levels[1:]):
        mid = (top + low) / 2
        on = [s for s in segs if radius(s, top) is not None and radius(s, low) is not None]
        if not is_air(np.array([0, 0, mid])):
            runs.append([])
        elif on:
            s = min(on, key=lambda s: radius(s, mid))
            runs[-1].append(Piece(top, low, radius(s, top), radius(s, low), s))
        elif runs[-1]:
            runs[-1].append(Piece(top, low, 0.0, 0.0))
    out = []
    for run in runs:
        while run and run[-1].seg is None:
            run.pop()
        run = _join(run)
        for i, p in enumerate(run):
            if p.seg is None:
                p.r0 = p.r1 = min(run[i - 1].r1, run[i + 1].r0)
        if run:
            out.append((run, open_to(run[0].r0, run[0].top + 0.05), open_to(run[-1].r1, run[-1].low - 0.05)))
    return out


def chain(pieces, start, end, flats, new):
    """Segments along the pieces, with the flat steps between them. `flats(z, r0, r1)` gives the faces of such a step;
    `new(faces, kind, p, q, centre)` makes a segment. start, end: points where the chain begins and ends."""
    go = lambda to: (clean(to[0]), clean(to[1]))
    out, here = [], start and go(start)
    for p in pieces:
        a, b = go((p.r0, p.top)), go((p.r1, p.low))
        if here and abs(here[0] - a[0]) > TOL:
            out.append(new(flats(a[1], here[0], a[0]), "plane", here, a, None))
        elif here:
            a = here
        kind = p.seg.kind if p.seg else "cylinder" if same(a[0], b[0]) else "cone"
        out.append(new(list(p.seg.faces) if p.seg else [], kind, a, b, p.seg.centre if p.seg else None))
        here = b
    if end and abs(here[0] - end[0]) > TOL:
        out.append(new(flats(end[1], here[0], end[0]), "plane", here, go(end), None))
    return out
