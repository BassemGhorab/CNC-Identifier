"""Walls seen along the tool axis: lines and arcs in the tool's x and y, chained into contours."""
import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from ..contracts import frames
from .graph import clean, parallel, square

JOIN = 1e-3         # mm; footprints of neighbouring walls meet within this
TURN = 2 * math.pi
THIN = 0.01         # mm: a neck of a contour twice as wide as this is no material


@dataclass(eq=False)
class Foot:
    """A line, or an arc when `sweep` (radians, counter-clockwise positive) is not zero."""
    a: np.ndarray
    b: np.ndarray
    centre: np.ndarray | None = None
    sweep: float = 0.0
    wall: object = None

    def reverse(self):
        return Foot(self.b, self.a, self.centre, -self.sweep, self.wall)

    @property
    def radius(self):
        return float(np.linalg.norm(self.a - self.centre)) if self.sweep else 0.0

    def points(self, tilt=0.0):
        """Ends, some points between, and the extreme points of an arc along axes turned by `tilt`."""
        if not self.sweep:
            return np.array([self.a, self.b])
        t0 = math.atan2(*(self.a - self.centre)[::-1])
        if self.sweep < 0:
            lo, size = t0 + self.sweep, -self.sweep
        else:
            lo, size = t0, self.sweep
        inside = [lo + size * i / 8 for i in range(1, 8)]
        inside += [lo + s for s in ((tilt + k * math.pi / 2 - lo) % TURN for k in range(4)) if 1e-6 < s < size - 1e-6]
        inside.sort(reverse=self.sweep < 0)
        arc = [self.centre + self.radius * np.array([math.cos(t), math.sin(t)]) for t in inside]
        return np.array([self.a, *arc, self.b])


def axes(d):
    """The frame of a tool that cuts along d: rows = its x, y, z in PART coordinates."""
    return frames.plane_from_setup(frames.plane_for(d))[:, :3]


def footprint(wall, m):
    """[Foot] of a wall parallel to the tool axis m[2]; [] for any other face."""
    if wall.kind == "plane" and square(wall.normal, m[2]):
        n = m[:2] @ wall.normal
        t = np.array([-n[1], n[0]])
        lo, hi = wall.span(t @ m[:2])
        base = wall.level() * n
        return [Foot(base + lo * t, base + hi * t, wall=wall)]
    if wall.kind == "cylinder" and parallel(wall.axis, m[2]):
        c, mid = m[:2] @ wall.origin, m[:2] @ wall.middle * (1 if wall.outward else -1)
        start, parts = (-math.pi / 2, 2) if wall.full else (math.atan2(mid[1], mid[0]) - wall.sweep / 2, 1)     # a circle starts at its lowest point
        t = [start + wall.sweep * i / parts for i in range(parts + 1)]
        p = [c + wall.radius * np.array([math.cos(x), math.sin(x)]) for x in t]
        return [Foot(p[i], p[i + 1], c, wall.sweep / parts, wall) for i in range(parts)]
    return []


def edge_foot(e, m, wall=None):
    """[Foot] of a straight or round edge, seen along m[2]; [] for any other."""
    p = e.points @ m.T[:, :2]
    if not e.circle:
        return [Foot(p[0], p[-1], wall=wall)] if len(p) == 2 else []
    if not parallel(e.circle[1], m[2]):
        return []
    c, mid = m[:2] @ e.circle[0], len(p) // 2
    u, v = p[0] - c, p[1] - c
    turn = math.copysign(1, u[0] * v[1] - u[1] * v[0])
    if e.sweep > TURN - 1e-3:
        low = c - [0, e.circle[2]]
        return [Foot(low, 2 * c - low, c, math.pi, wall), Foot(2 * c - low, low, c, math.pi, wall)]
    return [Foot(p[0], p[-1], c, turn * e.sweep, wall)]


def chain(feet):
    """Join footprints end to end: [(closed, [Foot, ...])]. A wall that a bore has parted in two has one footprint twice."""
    near = lambda a, b: np.linalg.norm(a - b) < JOIN
    twice = lambda f, g: f.sweep * g.sweep == f.sweep ** 2 == g.sweep ** 2 and near(f.a, g.a) and near(f.b, g.b)
    left, out = [], []
    for f in feet:
        if not any(twice(f, g) for g in left):
            left.append(f)
    while left:
        run = [left.pop(0)]
        for front in (False, True):
            while len(run) < 2 or not near(run[0].a, run[-1].b):
                here = run[0].a if front else run[-1].b
                s = next((s for s in left if near(s.a, here) or near(s.b, here)), None)
                if s is None:
                    break
                left.remove(s)
                run.insert(0 if front else len(run), s if near(s.b if front else s.a, here) else s.reverse())
        out.append((len(run) > 1 and near(run[0].a, run[-1].b), run))
    return out


def merged(loop):
    """A closed loop with pieces of one line or arc joined, and arcs of more than half a turn cut in two again."""
    def join(f, g):
        if f.wall is not g.wall or bool(f.sweep) != bool(g.sweep):
            return None
        if f.sweep:
            same_arc = np.linalg.norm(f.centre - g.centre) < JOIN and abs(f.radius - g.radius) < JOIN and f.sweep * g.sweep > 0
            return Foot(f.a, g.b, f.centre, f.sweep + g.sweep, f.wall) if same_arc else None
        u, v = f.b - f.a, g.b - g.a
        return Foot(f.a, g.b, wall=f.wall) if abs(u[0] * v[1] - u[1] * v[0]) < 1e-6 * np.linalg.norm(u) * np.linalg.norm(v) and u @ v > 0 else None

    out = []
    for f in loop:
        both = join(out[-1], f) if out else None
        out[-1:] = [both] if both else [*out[-1:], f]
    if len(out) > 1 and join(out[-1], out[0]):
        out[0] = join(out.pop(), out[0])
    halves = []
    for f in out:
        if abs(f.sweep) > math.pi + 1e-6:
            t = math.atan2(*(f.a - f.centre)[::-1]) + f.sweep / 2
            mid = f.centre + f.radius * np.array([math.cos(t), math.sin(t)])
            halves += [Foot(f.a, mid, f.centre, f.sweep / 2, f.wall), Foot(mid, f.b, f.centre, f.sweep / 2, f.wall)]
        else:
            halves.append(f)
    return halves


def from_records(segments, m):
    """Contour segments in PART coordinates back as [Foot] in the tool's x and y."""
    out = []
    for s in segments:
        a, b = (m[:2] @ np.array(s[k], float) for k in ("from", "to"))
        if s["kind"] == "line":
            out.append(Foot(a, b))
            continue
        c = m[:2] @ np.array(s["centre"], float)
        turn = (math.atan2(*(b - c)[::-1]) - math.atan2(*(a - c)[::-1])) % TURN
        out.append(Foot(a, b, c, turn if s["ccw"] else turn - TURN))
    return out


def fault(loop):
    """What is wrong with a closed contour: it crosses or touches itself, or part of it encloses nothing. None if sound."""
    ring = Polygon(np.vstack([f.points()[:-1] for f in loop]))
    if not ring.is_valid:
        return "crosses itself"
    core = ring.buffer(-THIN)
    if core.is_empty or core.geom_type != "Polygon" or ring.difference(core.buffer(2 * THIN)).area > THIN:
        return "has parts without width"
    return None


def area(loop):
    p = np.vstack([f.points() for f in loop])
    x, y = p[:, 0], p[:, 1]
    return float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum() / 2)


def ordered(loop):
    """Counter-clockwise, from the lowest and then leftmost corner, so that one shape always gives one list."""
    if area(loop) < 0:
        loop = [f.reverse() for f in loop[::-1]]
    first = min(range(len(loop)), key=lambda i: tuple(np.round(loop[i].a[::-1], 4)))
    return loop[first:] + loop[:first]


def extent(loop, turn=None):
    """(centre, size, turn) of the bounding box, square to a straight side and turned by at most 45 degrees, or as given."""
    sides = [(math.atan2(*(f.b - f.a)[::-1]) + math.pi / 4) % (math.pi / 2) - math.pi / 4 for f in loop if not f.sweep]
    if turn is None:
        turn = min(sides, key=lambda x: (round(abs(x), 6), x), default=0.0)
    u = np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
    p = np.vstack([f.points(turn) for f in loop]) @ u.T
    return (p.min(0) + p.max(0)) / 2 @ u, p.max(0) - p.min(0), turn


def corner_r(loop, closed=True):
    """The smallest corner radius; 0 when two sides meet in a sharp corner. Works on a run with the area on its left, so
    a side that bulges into the area, or a corner that points into it, is no corner."""
    def heading(f, at):
        if not f.sweep:
            return f.b - f.a
        r = at - f.centre
        return np.array([-r[1], r[0]]) * math.copysign(1, f.sweep)

    for f, g in zip(loop, loop[1:] + (loop[:1] if closed else [])):
        u, v = heading(f, f.b), heading(g, g.a)
        if u[0] * v[1] - u[1] * v[0] > 1e-3 * np.linalg.norm(u) * np.linalg.norm(v):
            return 0.0
    return min((f.radius for f in loop if f.sweep > 0), default=0.0)


def length(loop):
    return sum(abs(f.sweep) * f.radius if f.sweep else float(np.linalg.norm(f.b - f.a)) for f in loop)


def air_left(f, m):
    """True when the open side of a wall is on the left of its footprint's direction."""
    w = f.wall
    if w.kind == "cylinder":
        return (f.sweep > 0) != w.outward                # turning left round an inside corner
    n, t = m[:2] @ w.normal, f.b - f.a
    return t[0] * n[1] - t[1] * n[0] > 0


def records(loop, m, height):
    """Contour segments in PART coordinates, at a height along the tool axis."""
    lift = lambda p: clean(m.T @ np.array([*p, height]))
    out = []
    for f in loop:
        r = {"kind": "arc" if f.sweep else "line", "from": lift(f.a), "to": lift(f.b)}
        if f.sweep:
            r.update(centre=lift(f.centre), ccw=bool(f.sweep > 0))
        out.append(r)
    for r, s in zip(out, out[1:]):
        s["from"] = r["to"]                              # shared corners are equal to the last digit
    return out
