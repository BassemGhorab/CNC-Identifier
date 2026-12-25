"""What rotating tools have cleared all the way round the spindle axis, for the turning section.

Milling removes a bore just as turning does, but the section (radius, z) only knows what holds at every angle. So, for one
thin layer of the part after the other: draw the ground every cutter has covered through the whole height of the layer, and
take the largest circle about the axis that lies in it completely. Every rounding goes to the safe side, less opened."""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon

from . import milling

SAG = 0.001                 # mm: chords stay this close to an arc; twice as much is taken off the cutter's radius
THIN = 0.02                 # mm: thinnest layer; what lies between two marks counts only when it is clear all the way
STEP = 0.25                 # mm: layers through the rounded or conical foot of a cutter


def _reach(cut, h):
    """Radius that the cutter has at height h, or less."""
    lo, hi = np.zeros(len(h)), np.full(len(h), cut.radius)
    whole = milling.body_distance(cut, hi, h) <= 1e-9
    for _ in range(30):
        mid = (lo + hi) / 2
        ok = milling.body_distance(cut, mid, h) <= 0
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    return np.where(whole, cut.radius, np.where(milling.body_distance(cut, np.zeros(len(h)), h) <= 0, lo, 0.0))


class _Path:
    """Moves of one cutter in part coordinates: lines of points (x, y), with the height of the tip at each point.

    Level moves at one height share a _Path; a plunge or a sloping move has its own."""

    def __init__(self, s, back, side):
        n = 1
        if s.centre is not None:
            r = math.dist(s.a[:2], s.centre[:2])
            n = max(math.ceil(abs(s.turn) / (2 * math.acos(1 - min(1, SAG / max(r, SAG))))), math.ceil(abs(s.turn) / 0.35))
        elif abs(s.a[2] - s.b[2]) > 1e-9:
            n = max(1, min(40, math.ceil(math.dist(s.a, s.b))))
        self.plunge = math.dist(s.a[:2], s.b[:2]) < 1e-9 and s.centre is None
        n = 1 if self.plunge else n
        pose = np.stack([np.broadcast_to(k, n + 1) for k in s.pose(np.linspace(0, 1, n + 1))], 1) @ back[:, :3].T + back[:, 3]
        self.lines, self.tip, self.cut, self.side = [pose[:, :2]], pose[:, 2] * side, s.cut, side
        self.level, self.low, self.high = np.ptp(self.tip) < 1e-9, float(self.tip.min()), float(self.tip.max())
        self.key = (id(s.cut), side, round(float(self.tip[0]), 6)) if self.level and not self.plunge else None


def _foot(cut):
    """Heights above the tip between which the radius grows, the radius (or less) at each, and the end of the straight part."""
    rise = max([h for rho, h in cut.profile[:-2] if rho > 0] + [0.0]) if not cut.round else cut.round
    h = np.linspace(0, rise, min(40, max(10, math.ceil(rise / STEP))) + 1) if rise > 1e-9 else np.zeros(1)
    return h, _reach(cut, h) - 2 * SAG, cut.top - cut.round


def opened(sweeps, frames, stock, section):
    """The part of the section (a polygon in radius, z) that milling and drilling have cleared at every angle."""
    moves, levels = [], {}
    for s in sweeps:
        m = frames[s.frame]
        if abs(abs(m[2, 2]) - 1) > 1e-7 or np.hypot(*m[:2, 3]) > 1e-6 or s.cut.lean:
            continue                                                # not along the axis, or narrower upwards: never counted
        back = np.hstack([m[:, :3].T, -m[:, :3].T @ m[:, 3:]])
        path = _Path(s, back, 1 if m[2, 2] > 0 else -1)
        if path.key in levels:
            levels[path.key].lines += path.lines
        else:
            moves.append(path)
            if path.key:
                levels[path.key] = path
    if not moves:
        return Polygon()
    z0, z1 = stock.lo[2], stock.hi[2]
    feet = {id(k.cut): _foot(k.cut) for k in moves}
    floors, marks = {z0, z1}, {z for _, z in shapely.get_coordinates(section)}
    for k in moves:
        rise, _, end = feet[id(k.cut)]
        flat = k.level or k.plunge
        for tip in np.unique(k.tip.round(6)) if flat else k.tip[::max(1, len(k.tip) // 4)].round(6):
            (floors if flat else marks).add(k.side * tip)
            marks.update((k.side * (tip + (rise if flat else rise[-1:]))).tolist())
            marks.add(k.side * (tip + end))
    layers, thin = sorted(v for v in floors if z0 <= v <= z1), max(THIN, (z1 - z0) / 1000)
    layers = [v for v, before in zip(layers, [-math.inf, *layers]) if v - before > 1e-4]
    marks = np.array(sorted(v for v in marks if z0 < v < z1))
    at = np.searchsorted(layers, marks)                             # a floor is never moved for the sake of a finer foot
    last, extra = -math.inf, []
    for v, n in zip(marks, at):
        if v - max(last, layers[n - 1]) > thin and layers[min(n, len(layers) - 1)] - v > thin:
            extra.append(float(v))
            last = v
    layers = sorted([*layers, *extra])
    near = [min(LineString(q).distance(Point(0, 0)) if len(q) > 1 else math.hypot(*q[0]) for q in k.lines) for k in moves]
    print_of, out = {}, []

    def ground(n, k, foot, whole):
        """The ground a move covers with its cutter at one height of its foot; `whole`: which of its chords count."""
        key = (n, foot, whole.tobytes())
        if key not in print_of:
            r = float(feet[id(k.cut)][1][foot])
            parts = []
            if r > 0 and k.plunge:
                parts = [Point(k.lines[0][0]).buffer(r, quad_segs=24)]
            elif r > 0 and k.level:
                parts = [MultiLineString(k.lines).buffer(r, quad_segs=24)]
            elif r > 0:
                edges = np.flatnonzero(np.diff(np.concatenate([[False], whole, [False]]).astype(int)))
                parts = [LineString(k.lines[0][a:b + 1]).buffer(r, quad_segs=24) for a, b in zip(edges[::2], edges[1::2])]
            print_of[key] = shapely.union_all(parts) if parts else Polygon()
        return print_of[key]
    last, yes = None, np.ones(1, bool)
    for lo, hi in zip(layers, layers[1:]):
        use = []
        for n, k in enumerate(moves):
            low, high = (lo, hi) if k.side > 0 else (-hi, -lo)      # heights along the tool, up
            rise, _, end = feet[id(k.cut)]
            if low < k.low - 1e-9 or high > k.high + end + 1e-9:
                continue
            if k.plunge or k.level:
                low, whole = low - k.low, yes
            else:
                under, over = np.maximum(k.tip[:-1], k.tip[1:]), np.minimum(k.tip[:-1], k.tip[1:])
                whole = (low - under >= -1e-9) & (high - over <= end + 1e-9)
                low = float((low - under[whole]).min()) if whole.any() else 0.0
            if whole is yes or whole.any():
                foot = max(0, int(np.searchsorted(rise, low + 1e-7, side="right")) - 1)       # wider only from the next height on
                use.append((n, k, foot, whole))
        if not use:
            continue
        # what turning has taken out of this layer already, as rings
        rest = section.intersection(Polygon([(0, lo), (stock.r + 1, lo), (stock.r + 1, hi), (0, hi)]).buffer(-1e-6))
        spans = sorted((g.bounds[0], g.bounds[2]) for g in getattr(rest, "geoms", [rest]) if not g.is_empty)
        if not spans:
            continue
        free, at = [], 0.0
        for a, b in spans:
            if a > at + 1e-3:
                free.append((at, a - 1e-3))
            at = max(at, b)
        rings, radius, touch = None, spans[0][0], set()
        while True:                                                 # let the circle grow; only moves that reach it can help
            now = {(n, foot, whole.tobytes()): (n, k, foot, whole) for n, k, foot, whole in use
                   if near[n] - feet[id(k.cut)][1][foot] <= radius + 1e-6}
            if now.keys() == touch:
                break
            touch = set(now)
            key = frozenset(touch)
            if key != last:
                last, covered = key, shapely.union_all([ground(*v) for v in now.values()])
            if rings is None:
                rings = []
                for a, b in [*free, (at + 1e-3, stock.r + 1)]:
                    ring = Point(0, 0).buffer(b, quad_segs=180)
                    rings.append(ring.difference(Point(0, 0).buffer(a / math.cos(math.pi / 360), quad_segs=180)) if a else ring)
                rings = shapely.union_all(rings)
            left = Point(0, 0).buffer(stock.r + 0.5, quad_segs=90).difference(shapely.union(covered, rings))
            grown = stock.r + 0.5 if left.is_empty else left.distance(Point(0, 0))
            if grown <= radius + 1e-6:
                break
            radius = grown
        if radius > max(0.05, spans[0][0]):
            out.append(Polygon([(0, lo), (radius, lo), (radius, hi), (0, hi)]))
    return shapely.union_all(out)
