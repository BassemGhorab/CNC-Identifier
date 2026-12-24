"""Exact geometry of line/arc contours in the XY plane. Points are complex numbers; every contour has its free region on
the LEFT, so a tool that follows it keeps the material on its right (climb milling with a clockwise spindle)."""
import cmath
import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Polygon

TINY = 1e-7
KEEP = 2e-4     # how much too close to a wall a piece of an offset may seem to be, from rounding in the .stp
JOIN = 6e-4     # largest gap closed between two pieces


@dataclass(frozen=True)
class Seg:
    a: complex
    b: complex
    c: complex = None       # centre of an arc; None for a line
    ccw: bool = True

    @property
    def radius(self):
        return abs(self.a - self.c)

    @property
    def sweep(self):
        """Signed angle of an arc. Ends that coincide mean a full circle."""
        sign = 1 if self.ccw else -1
        turn = sign * cmath.phase((self.b - self.c) / (self.a - self.c)) % (2 * math.pi)
        return sign * (turn if turn * self.radius > 1e-5 else 2 * math.pi)

    @property
    def length(self):
        return abs(self.b - self.a) if self.c is None else self.radius * abs(self.sweep)

    def at(self, t):
        if self.c is None:
            return self.a + (self.b - self.a) * t
        return self.c + (self.a - self.c) * np.exp(1j * self.sweep * t)

    def tangent(self, t):
        v = self.b - self.a if self.c is None else (self.at(t) - self.c) * (1j if self.ccw else -1j)
        return complex(v / abs(v))

    def part(self, t0, t1):
        a = self.a if t0 == 0 else complex(self.at(t0))
        b = self.b if t1 == 1 else complex(self.at(t1))
        return Seg(a, b, self.c, self.ccw)

    def reversed(self):
        return Seg(self.b, self.a, self.c, not self.ccw)

    def locate(self, p):
        """Parameter of the point of the curve nearest to p."""
        if self.c is None:
            d = self.b - self.a
            return min(1.0, max(0.0, ((p - self.a) * d.conjugate()).real / abs(d) ** 2))
        if abs(p - self.c) < TINY:
            return 0.0
        sweep = self.sweep
        t = cmath.phase((p - self.c) / (self.a - self.c)) / sweep % (2 * math.pi / abs(sweep))
        return t if t <= 1 else min((0.0, 1.0), key=lambda e: abs(p - self.at(e)))

    def dist(self, pts):
        """Distances from an array of points."""
        if self.c is None:
            d = self.b - self.a
            t = np.clip(((pts - self.a) * d.conjugate()).real / abs(d) ** 2, 0, 1)
            return np.abs(pts - self.a - d * t)
        rel, sweep = pts - self.c, self.sweep
        turn = np.angle(rel / (self.a - self.c)) * np.sign(sweep) % (2 * math.pi)
        ends = np.minimum(np.abs(pts - self.a), np.abs(pts - self.b))
        return np.where(turn <= abs(sweep), np.abs(np.abs(rel) - self.radius), ends)

    def offset(self, d):
        """The curve moved to its left; None when an arc shrinks away."""
        if self.c is None:
            shift = 1j * d * self.tangent(0)
            return Seg(self.a + shift, self.b + shift)
        r = self.radius
        k = (r - d if self.ccw else r + d) / r
        return Seg(self.c + (self.a - self.c) * k, self.c + (self.b - self.c) * k, self.c, self.ccw) if k * self.length > 1e-4 else None

    def points(self, tol=0.002):
        """Points along the curve without the last one, within tol of it."""
        if self.c is None:
            return [self.a]
        step = 2 * math.acos(max(0.5, 1 - tol / self.radius))
        n = max(1, math.ceil(abs(self.sweep) / step))
        return list(self.at(np.arange(n) / n))

    def box(self):
        """((xmin, ymin), (xmax, ymax)); for an arc that of the whole circle if it turns far."""
        if self.c is None or abs(self.sweep) < 0.1:
            m = self.at(0.5)
            pts, grow = (self.a, self.b, m), 0 if self.c is None else 0.01 * self.radius
            return ((min(p.real for p in pts) - grow, min(p.imag for p in pts) - grow),
                    (max(p.real for p in pts) + grow, max(p.imag for p in pts) + grow))
        c, r = self.c, self.radius
        return (c.real - r, c.imag - r), (c.real + r, c.imag + r)

    def samples(self, step=0.25):
        return self.at(np.linspace(0, 1, max(2, math.ceil(self.length / step) + 1)))


def crossings(p, q):
    """Points that two curves may have in common; the caller checks that they are on both."""
    if p.c is None and q.c is None:
        u, v = p.b - p.a, q.b - q.a
        det = (u.conjugate() * v).imag
        return [] if abs(det) < 1e-9 * abs(u) * abs(v) else [p.a + u * ((q.a - p.a).conjugate() * v).imag / det]
    if p.c is None or q.c is None:
        line, arc = (p, q) if p.c is None else (q, p)
        u = line.tangent(0)
        foot = line.a + u * ((arc.c - line.a) * u.conjugate()).real
        h2 = arc.radius ** 2 - abs(foot - arc.c) ** 2
        h = math.sqrt(max(0.0, h2))
        return [] if h2 < -2e-3 * arc.radius else [foot + u * h, foot - u * h]
    gap = q.c - p.c
    d, r1, r2 = abs(gap), p.radius, q.radius
    if d < TINY or d > r1 + r2 + 1e-3 or d < abs(r1 - r2) - 1e-3:
        return []
    along = (d * d + r1 * r1 - r2 * r2) / (2 * d)
    h = math.sqrt(max(0.0, r1 * r1 - along * along))
    return [p.c + gap / d * complex(along, h), p.c + gap / d * complex(along, -h)]


def rotate(loop, i, t):
    """The same closed loop, started at parameter t of its segment i."""
    s = loop[i]
    if t * s.length < 1e-3:
        return loop[i:] + loop[:i]
    if (1 - t) * s.length < 1e-3:
        return loop[i + 1:] + loop[:i + 1]
    return [s.part(t, 1), *loop[i + 1:], *loop[:i], s.part(0, t)]


def nearest(loop, p):
    """(segment index, parameter) of the point of the loop nearest to p."""
    i = min(range(len(loop)), key=lambda k: loop[k].dist(np.array([p]))[0])
    return i, loop[i].locate(p)


def length(loop):
    return sum(s.length for s in loop)


def polygon(loop, tol=0.002):
    pts = [(p.real, p.imag) for s in loop for p in s.points(tol)]
    return Polygon(pts) if len(pts) > 2 else Polygon()          # there and back on one line has no area


def line_string(loop):
    return LineString([(p.real, p.imag) for p in [p for s in loop for p in s.points(0.02)] + [loop[-1].b]])


def oriented(loop, ccw):
    return loop if polygon(loop).exterior.is_ccw == ccw else [s.reversed() for s in reversed(loop)]


class Boundary:
    """Closed loops with the free region on their left."""

    def __init__(self, loops):
        self.loops = loops
        self.segs = [s for loop in loops for s in loop]

    def clearance(self, pts):
        """Distance of each point from the nearest wall."""
        pts = np.atleast_1d(np.asarray(pts, complex))
        return np.min([s.dist(pts) for s in self.segs], axis=0)

    def free(self, curve, d):
        """True when no point of the curve is nearer to a wall than d."""
        return bool(np.all(self.clearance(curve.samples()) >= d - KEEP))

    def offset(self, d):
        """All closed loops at exactly the distance d from the walls. A line stays a line, an arc an arc."""
        raw = []
        for loop in self.loops:
            for s, n in zip(loop, loop[1:] + loop[:1]):
                raw.append(s.offset(d))
                t1, t2 = s.tangent(1), n.tangent(0)
                turn = t1.conjugate() * t2
                if turn.imag * d < -1e-4 or turn.real < -0.999999:                  # go round an outer corner
                    raw.append(Seg(s.b + 1j * d * t1, s.b + 1j * d * t2, s.b, False))
        raw = [s for s in raw if s is not None and s.length > 1e-5]
        if not raw:
            return []
        cuts = [[1.0] for _ in raw]
        ends = np.array([e for s in raw for e in (s.a, s.b)])
        for s, cut in zip(raw, cuts):                               # ends that lie on another curve
            cut += [s.locate(complex(x)) for x in ends[s.dist(ends) < 1e-3]]
        lo, hi = np.array([s.box() for s in raw]).transpose(1, 0, 2)
        for i, p in enumerate(raw):
            for j in np.flatnonzero(((lo[i + 1:] <= hi[i] + JOIN) & (hi[i + 1:] >= lo[i] - JOIN)).all(1)) + i + 1:
                q = raw[j]
                for x in crossings(p, q):
                    tp, tq = p.locate(x), q.locate(x)
                    if abs(p.at(tp) - x) < 1e-3 and abs(q.at(tq) - x) < 1e-3:
                        cuts[i].append(tp)
                        cuts[j].append(tq)
        pieces = []
        for s, ts in zip(raw, cuts):
            t0 = 0.0
            for t1 in sorted(ts):
                if (t1 - t0) * s.length > KEEP:
                    pieces.append(s.part(t0, t1))
                    t0 = t1
        if not pieces:
            return []
        margin = self.clearance([p.at(0.5) for p in pieces])
        return _chain([(p, m) for p, m in zip(pieces, margin) if m >= d - KEEP])


def _chain(pieces):
    """Join pieces end to start into closed loops; dead ends are dropped."""
    while pieces:
        a, b = np.array([p.a for p, _ in pieces]), np.array([p.b for p, _ in pieces])
        near = np.abs(b[:, None] - a[None, :]) < JOIN
        good = near.any(axis=1) & near.any(axis=0)
        if good.all():
            break
        pieces = [p for p, g in zip(pieces, good) if g]
    left, loops = set(range(len(pieces))), []
    while left:
        i = start = min(left)
        path = [i]
        left.discard(i)
        while not (near[i, start] and length([pieces[k][0] for k in path]) > 4 * JOIN):
            onward = [j for j in left if near[i, j]]
            if not onward:
                path = []
                break
            back = pieces[i][0].tangent(1).conjugate()
            i = max(onward, key=lambda j: (round(pieces[j][1], 3), (back * pieces[j][0].tangent(0)).real))
            left.discard(i)
            path.append(i)
        loop = merge([pieces[k][0] for k in path])
        if length(loop) > 0.02:
            loops.append(loop)
    return loops


def merge(loop):
    """Undo needless splits. Where walls overlap by a hair the pieces may go a hair forth and back: that goes away altogether,
    because nothing is left of a line then, and an arc would be read as nearly a full circle."""
    out = []
    for s in loop:
        p = out[-1] if out else None
        if (p and (p.c is None) == (s.c is None) and abs(p.tangent(1) - s.tangent(0)) < 1e-6
                and (p.c is None or p.c == s.c and p.ccw == s.ccw and abs(p.sweep + s.sweep) < math.pi)):
            out[-1] = Seg(p.a, s.b, p.c, p.ccw)
            if out[-1].length < 1e-5 if p.c is None else abs(out[-1].sweep) > math.pi:
                out.pop()
        else:
            out.append(s)
    return out or loop[:1]
