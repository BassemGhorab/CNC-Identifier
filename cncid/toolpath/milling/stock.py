"""The material that is there when an operation starts: the raw stock or turned part, less what earlier milling took.

It is never smaller than the truth. Each milling operation leaves a list of (height, polygon) in its own plane: the
material inside the polygon is gone down to that height. A section across the current plane needs only 2D geometry."""
import bisect
import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, MultiPoint, Polygon, box

from ...contracts import frames
from .solid import thick, union

BIG = 2000.0
STEP = 1.0          # spacing of the sections where the outline changes gradually
EPS = 1e-4


def turned_outline(job, before):
    """[(z0, r0, z1, r1)] of a round bar after the turning operations in `before`, front to back."""
    s = job["plan"]["stock"]
    lo, hi = sorted(s["z"])
    done = [o for o in before if o["mode"] == "turn" and "z_range" in o]
    for o in done:
        if o["type"] == "face_turn":
            a, b = o["z_range"]
            lo, hi = (lo, min(hi, b)) if a > b else (max(lo, b), hi)
    segs = _profile(job["features"])
    outside = [(*o["z_range"], o.get("leave", {}).get("x", 0)) for o in done if o["type"] in ("od_rough", "od_finish")]
    stops = sorted({lo, hi, *(z for o in outside for z in o[:2] if lo < z < hi), *(z for g in segs for z in (g[0], g[2]) if lo < z < hi)})

    def radius(z):
        r = s["dia"] / 2
        for start, end, leave in outside:
            if min(start, end) < z < max(start, end):               # the tool comes from `start`: nothing is cut behind a larger diameter
                near = [g for g in segs if max(g[0], g[2]) >= min(start, z) and min(g[0], g[2]) <= max(start, z)]
                ends = [min(max(v, min(start, z)), max(start, z)) for g in near for v in (g[0], g[2])]
                at = [g[1] + (g[3] - g[1]) * (v - g[0]) / (g[2] - g[0]) for g, v in zip([g for g in near for _ in (0, 1)], ends)]
                r = min([r, max(at) + leave] if at else [r])
        return r
    return [(a, radius(a + 1e-6), b, radius(b - 1e-6)) for a, b in zip(stops, stops[1:]) if b - a > 1e-5]


def _profile(features):
    """The outer half-section as straight pieces (z0, r0, z1, r1); grooves count as still full."""
    kinds = {f["id"]: f["type"] for f in features["features"]}
    out, gap = [], None
    for g in features.get("turned_profile", {}).get("outer", []):
        a, b = np.array(g["from"], float), np.array(g["to"], float)
        if kinds.get(g.get("feature")) == "od_groove":
            gap = a if gap is None else gap
            end = b
            continue
        if gap is not None:
            r = max(gap[0], end[0])
            out.append((gap[1], r, end[1], r))
            gap = None
        pts = [a, b]
        if g["kind"] == "arc":
            c = np.array(g["centre"], float)
            u, v = a - c, b - c
            t0, turn = math.atan2(u[1], u[0]), math.atan2(u[0] * v[1] - u[1] * v[0], u @ v)
            pts = [c + math.hypot(*u) * np.array([math.cos(t0 + turn * k / 16), math.sin(t0 + turn * k / 16)]) for k in range(17)]
        out += [(p[1], p[0], q[1], q[0]) for p, q in zip(pts, pts[1:]) if abs(p[1] - q[1]) > 1e-6]
    return out


class Levels(list):
    """[(height, polygon)] that one operation has cleared, in its own plane."""

    def __init__(self, levels=()):
        super().__init__(levels)
        self.log, self.known = list(self), {}

    def add(self, z, polygon):
        if self and self[-1][0] > z and self[-1][1].symmetric_difference(polygon).area < 1e-3:
            self.pop()                                              # the same place, only deeper
        self.append((z, polygon))
        self.log.append((z, polygon))

    def below(self, z):
        """Everything that is gone at height z. What was found before is only brought up to date."""
        key = max((h for h, _ in self.log if h < z), default=None)
        gone, seen = self.known.get(key, (Polygon(), 0))
        new = [p for h, p in self.log[seen:] if h < z]
        if new:
            gone = union([gone, *new])
        self.known[key] = gone, len(self.log)
        return gone


class Material:
    def __init__(self, m, stock, outline, removed):
        """`removed`: [(plane_from_part, [(height, polygon)])] of the earlier operations; `outline` of a turned bar."""
        self.m, self.own, self.cache = np.asarray(m, float), Levels(), {}
        self.state, self.now = 0, {}                                    # sections as they are until the operation cuts again
        self.known, self.seen = {}, 0                                   # height -> outline of all above it, and the cuts it knows of
        if "min" in stock:
            lo, hi = stock["min"], stock["max"]
            pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
            pairs = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
            self.bodies = [(pts, np.array(pairs))]
        else:
            n = 360
            t = np.arange(n) * 2 * math.pi / n
            ring = np.stack([np.cos(t), np.sin(t)], 1) / math.cos(math.pi / n)
            k = np.arange(n)
            pairs = np.vstack([np.stack([k, (k + 1) % n], 1), np.stack([k, (k + 1) % n], 1) + n, np.stack([k, k + n], 1)])
            self.bodies = [(np.vstack([np.column_stack([ring * r0, np.full(n, z0)]), np.column_stack([ring * r1, np.full(n, z1)])]), pairs)
                           for z0, r0, z1, r1 in outline]
        self.bodies = [(p @ self.m[:, :3].T + self.m[:, 3], e) for p, e in self.bodies]
        back = frames.invert(self.m)
        self.cuts = [(frames.compose(m_i, back), levels if isinstance(levels, Levels) else Levels(levels)) for m_i, levels in removed if levels]
        self.top = max(p[:, 2].max() for p, _ in self.bodies)
        self.low = min(p[:, 2].min() for p, _ in self.bodies)
        stops = {round(float(z), 6) for p, _ in self.bodies for z in p[:, 2]} if "min" in stock else \
            {round(float(z), 6) for p, _ in self.bodies for z in (p[:, 2].min(), p[:, 2].max())}
        square = np.abs(self.m[:, :3]).max(axis=1).min() > 1 - 1e-9     # else sections of the raw material change gradually
        axial = abs(self.m[2, 2]) > 1 - 1e-9
        graded = [] if "min" in stock and square else [(self.low, self.top)]
        if "min" not in stock and axial:                                # along a turned part only its tapers do
            graded = [(p[:, 2].min(), p[:, 2].max()) for (p, _), (_, r0, _, r1) in zip(self.bodies, outline) if abs(r0 - r1) > 1e-6]
        for a, levels in self.cuts:
            if abs(a[2, 2]) > 1 - 1e-9:
                stops |= {round(float((z - a[2, 3]) * a[2, 2]), 6) for z, _ in levels}
            else:
                graded = [(self.low, self.top)]
        self.stops = sorted((z for z in stops if self.low <= z <= self.top), reverse=True)
        self.rising, self.graded = self.stops[::-1], graded

    def heights(self, low, high):
        """Heights between low and high at which to look, falling."""
        low, high = max(low, self.low), min(high, self.top)
        out = {high - EPS, low + EPS} if high > low else set()
        for z in [*self.stops, *(h for h, _ in self.own)]:
            out |= {h for h in (z + EPS, z - EPS) if low < h < high}
        for a, b in self.graded:
            a, b = max(a, low), min(b, high)
            out |= {z for z in STEP * np.arange(math.ceil(a / STEP), math.floor(b / STEP) + 1) if low < z < high}
        return sorted(out, reverse=True)

    def section(self, z):
        g = self._before(z)
        if not self.own:
            return g
        if self.state != len(self.own.log):
            self.state, self.now = len(self.own.log), {}
        gone = self.own.below(z)
        key = id(g), id(gone)                                           # both live as long as this state
        if key not in self.now:
            self.now[key] = g.difference(gone)
        return self.now[key]

    def _before(self, z):
        """The section when the operation starts. Between two stops it does not change, unless the shape is graded there."""
        graded = any(a <= z <= b for a, b in self.graded)
        key = round(z, 6) if graded else -bisect.bisect_left(self.rising, z) - 1e6
        if key not in self.cache:
            parts = []
            for p, e in self.bodies:
                a, b = p[e[:, 0]], p[e[:, 1]]
                hit = (a[:, 2] > z) != (b[:, 2] > z)
                if hit.any():
                    a, b = a[hit], b[hit]
                    q = a[:, :2] + (b - a)[:, :2] * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
                    parts.append(MultiPoint(q).convex_hull)
            g = union([p for p in parts if p.geom_type == "Polygon"])
            for a, levels in self.cuts:
                if g.is_empty:
                    break
                g = g.difference(_across(a, levels, z, g))
            shapely.prepare(g)
            self.cache[key] = g
        return self.cache[key]

    def above(self, z):
        """Outline of all material above z. What an operation takes away at one height is gone at all heights above, too: so an
        outline that is known already is only cut down by it, and only the heights below it are looked at."""
        for h, gone in self.own.log[self.seen:]:
            self.known = {k: g.difference(gone) for k, g in self.known.items() if k >= h}
        self.seen = len(self.own.log)
        start = min((k for k in self.known if k >= z), default=None)
        # of heights with the same section before the operation the lowest is enough: higher up it has taken at least as much
        lowest = {id(self._before(h)): h for h in self.heights(z, self.top if start is None else start)}
        parts = [self.section(h) for h in lowest.values()] + ([] if start is None else [self.known[start]])
        g = shapely.union_all(parts) if parts else Polygon()
        self.known[z] = g
        if len(self.known) > 20:                                        # a level asks for up to ten heights: two levels are enough
            del self.known[next(iter(self.known))]
        return thick(g)

    def height(self, shape, floor=-math.inf):
        """Top of the material under a shape seen from the tool, or `floor` if there is none above it."""
        heights = self.heights(max(floor, self.low), self.top)
        before = [self._before(z) for z in heights]
        for i in np.flatnonzero(shapely.intersects(before, shape)) if heights else []:      # most slices are nowhere near
            z, part = heights[i], before[i].intersection(shape)
            if (part.difference(self.own.below(z)) if self.own else part).area > 1e-3:
                return float(heights[i - 1] if i and self.graded else z) + EPS
        return float(floor if floor > -math.inf else self.low)


def _across(a, levels, z, g):
    """What the levels of an earlier operation have removed from the section at height z. `a` maps this plane to that one."""
    lin, shift = a[:2, :2], a[:2, 2] * z + a[:2, 3]
    slope, base = a[2, :2], a[2, 2] * z + a[2, 3]
    steep = math.hypot(*slope)
    det = np.linalg.det(lin)
    out = []
    if abs(det) > 0.02:
        inv = np.linalg.inv(lin)
        move = -inv @ shift
        if steep < 1e-7:
            return affinity.affine_transform(levels.below(base + 1e-9), [*inv[0], *inv[1], *move])
        for h, p in levels:
            q = affinity.affine_transform(p, [*inv[0], *inv[1], *move])
            out.append(q.intersection(_half_plane(slope, base - h)))
    elif abs(det) < 1e-6:                                           # the other tool stood square to this one
        u, _, v = np.linalg.svd(lin)
        along, across = v[0], np.array([-v[0][1], v[0][0]])
        d, x0, y0, x1, y1 = lin @ along, *g.bounds
        line = LineString([shift - d * BIG, shift + d * BIG])
        for h, p in levels:
            hit = line.intersection(p)
            for piece in getattr(hit, "geoms", [hit]):
                if piece.is_empty or piece.geom_type != "LineString":
                    continue
                t = sorted(float((np.array(c) - shift) @ d) for c in (piece.coords[0], piece.coords[-1]))
                band = Polygon([along * t[0] - across * BIG, along * t[1] - across * BIG, along * t[1] + across * BIG, along * t[0] + across * BIG])
                out.append(band.intersection(_half_plane(slope, base - h)))
    return shapely.union_all([q for q in out if not q.is_empty]) if out else Polygon()


def _half_plane(n, c):
    """Where n.p + c >= 0."""
    size = math.hypot(*n)
    u = np.asarray(n) / size
    p, w = -u * c / size, np.array([-u[1], u[0]])
    return Polygon([p - w * 2 * BIG, p + w * 2 * BIG, p + (w + u) * 2 * BIG, p + (u - w) * 2 * BIG])


def everywhere():
    return box(-BIG, -BIG, BIG, BIG)
