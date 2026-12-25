"""Dovetails: flat walls that lean over a flat floor and run straight out at an end. Only a dovetail cutter gets under them.

What makes it one is the angle, which a cutter must have, and what lies at the upper edge: a groove has a second wall
opposite; a slide or a single wall ends in a face that is parallel to the floor. Without that, a V-groove would be one."""
import math
from dataclasses import dataclass

import numpy as np

from .graph import TOL, clean, parallel, square

ANGLES = (45, 55, 60)       # degrees between floor and wall for which there are cutters
EXACT = 0.1                 # degrees: a cutter of another angle leaves a step or cuts into the wall
RELIEF = 2.0                # mm: how wide a flat or rounding at the foot or the upper edge may be


@dataclass(eq=False)
class Wall:
    """All that lies in one leaning plane over floors of one level."""
    faces: list
    floors: list
    small: list             # flats and roundings at its foot and its upper edge, and the round end of a blind groove
    into: np.ndarray        # along the floor, from the foot into the material
    angle: float
    x: float                # the sharp edge between floor and wall: its place along `into`, and the level of the floor
    level: float
    lo: float               # ends of the foot along `u`
    hi: float
    high: float             # height of the leaning plane, and of the face above it, over the floor
    top: float
    flat_top: bool
    u: np.ndarray = None

    def foot(self, t):
        return self.x * self.into + self.level * self.n + t * self.u

    @property
    def n(self):
        return self.floors[0].normal

    @property
    def under(self):
        """How far it leans over the floor."""
        return self.high / math.tan(math.radians(self.angle))


def _leaning(floor, g):
    """Angle between a floor and a plane that leans over it, if there is a cutter for it."""
    angle = math.degrees(math.acos(min(1.0, max(-1.0, -float(g.normal @ floor.normal))))) if g.kind == "plane" else 0.0
    return angle if any(abs(angle - a) < EXACT for a in ANGLES) else None


def _small(g, u):
    """A narrow flat or rounding along u."""
    if not (g.kind == "plane" and square(g.normal, u) or g.kind == "cylinder" and parallel(g.axis, u)):
        return False
    p = g.points - np.outer(g.points @ u, u)
    return np.linalg.norm(np.ptp(p, axis=0)) < RELIEF


def _wall(floor, g, small):
    """The wall that a plane makes over this floor, or None."""
    angle, n = _leaning(floor, g), floor.normal
    if angle is None:
        return None
    into = -g.normal + (g.normal @ n) * n
    into /= np.linalg.norm(into)
    u, (low, high), level = np.cross(n, into), g.span(n), floor.level()
    above, edge = [], []
    for e, h in g.meets("convex", "tangent"):
        if e.line is None or not parallel(e.line, u) or e.span(n)[0] < high - TOL:
            continue
        if _small(h, u) and not (h.kind == "plane" and parallel(h.normal, n)):
            edge.append(h)
            above += [k for e2, k in h.meets("convex", "tangent") if k is not g and e2.line is not None and parallel(e2.line, u)]
        else:
            above.append(h)
    if not above:                                        # it ends under a roof, or nowhere that an edge could be named
        return None
    flat = [h.level() for h in above if h.kind == "plane" and h.normal @ n > 1 - 1e-6]
    turns = [h for _, h in g.meets("tangent") if h.kind == "cone" and not h.outward and parallel(h.axis, n)]     # the cutter's own shape at a blind end
    t = g.points[g.points @ n < low + 1e-3] @ u
    x = -(g.level() + level * math.cos(math.radians(angle))) / math.sin(math.radians(angle))
    return Wall([g], [floor], small + edge + turns, into, angle, float(x), level, float(t.min()), float(t.max()), high - level, max(flat, default=high) - level, bool(flat), u)


def _walls(floor):
    """The walls that lean over one floor, directly or beyond a relief at their foot."""
    out = []
    for e, g in floor.meets("concave", "tangent"):
        found = [_wall(floor, g, [])] if e.bend == "concave" else []
        if not any(found) and e.line is not None and _small(g, e.line) and not (g.kind == "cylinder" and g.outward):
            found = [_wall(floor, h, [g]) for e2, h in g.meets("concave", "tangent") if h is not floor and e2.line is not None and parallel(e2.line, e.line)]
        out += [w for w in found if w]
    return out


def _joined(walls, is_air):
    """Pieces in one plane, over one level, are one wall where a cutter can go on through the air between them."""
    out = []
    for w in sorted(walls, key=lambda w: w.lo):
        for v in out:
            if v.into @ w.into > 1 - 1e-9 and v.n @ w.n > 1 - 1e-9 and abs(v.x - w.x) < 1e-3 and abs(v.level - w.level) < 1e-3 and abs(v.angle - w.angle) < 1e-3:
                gap = np.linspace(v.hi, w.lo, 9)[1:-1] if w.lo > v.hi + TOL else []
                if all(is_air(v.foot(t) - 0.2 * v.into + 0.1 * v.n) for t in gap):
                    v.hi, v.high, v.top, v.flat_top = max(v.hi, w.hi), max(v.high, w.high), max(v.top, w.top), v.flat_top and w.flat_top
                    v.faces, v.floors, v.small = ([*dict.fromkeys(a + b)] for a, b in ((v.faces, w.faces), (v.floors, w.floors), (v.small, w.small)))
                    break
        else:
            out.append(w)
    return out


def _open(w, clear):
    """(at its low end, at its high end): does the foot run out into the open there?"""
    return [clear(w.foot(t) + 0.05 * s * w.u - 0.2 * w.into + 0.1 * w.n, -s * w.u) for t, s in ((w.lo, -1), (w.hi, 1))]


def _pairs(walls, fits):
    """Two walls that face each other or stand back to back, the nearest first; each wall belongs to one feature."""
    ways = []
    for i, a in enumerate(walls):
        for b in walls[i + 1:]:
            along = sorted((t * (b.u @ a.u) for t in (b.lo, b.hi)))
            over = min(a.hi, along[1]) - max(a.lo, along[0])
            if a.into @ b.into < -1 + 1e-9 and a.n @ b.n > 1 - 1e-9 and abs(a.level - b.level) < 1e-3 and abs(a.angle - b.angle) < EXACT and over > TOL:
                middle = (max(a.lo, along[0]) + min(a.hi, along[1])) / 2
                if fits(a, b, a.x + b.x, middle):
                    ways.append((abs(a.x + b.x), a, b))
    out = []
    for _, a, b in sorted(ways, key=lambda k: k[0]):
        if a in walls and b in walls:
            walls.remove(a)
            walls.remove(b)
            out.append((a, b))
    return out


def find(faces, is_air, clear):
    """[(kind, faces of the feature, fields)], kind: groove, slide or wall."""
    walls = [w for f in faces if f.kind == "plane" for w in _walls(f) if w.faces[0] in faces]
    walls = [w for w in _joined(walls, is_air) if any(_open(w, clear))
             and clear(w.foot((w.lo + w.hi) / 2) - (w.under + 0.1) * w.into + 0.05 * w.n, -w.n)]     # and a straight tool comes down beside it

    def groove(a, b, wide, t):
        middle = a.foot(t) - wide / 2 * a.into
        return wide - a.under - b.under > TOL and any(f in b.floors for f in a.floors) and is_air(middle + a.high / 2 * a.n) and clear(middle + 0.05 * a.n, -a.n)

    def slide(a, b, wide, t):
        return wide < -TOL and a.flat_top and b.flat_top and not is_air(a.foot(t) - wide / 2 * a.into + a.high / 2 * a.n)

    made = [("groove", *p) for p in _pairs(walls, groove)]
    made += [("slide", *p) for p in _pairs(walls, slide)] + [("wall", w) for w in walls if w.flat_top]
    out = []
    for kind, a, *others in made:
        both = [a, *others]
        ends = [t * (w.u @ a.u) for w in both for t in (w.lo, w.hi)]
        shift = -sum(w.x for w in both) / 2 if others else 0.0
        info = {"walls": [{"foot": [clean(p) for p in sorted((w.foot(w.lo), w.foot(w.hi)), key=lambda p: p @ a.u)], "into": clean(w.into)} for w in both]}
        size = {}
        if kind == "groove":
            size["width"], size["floor_width"] = clean(2 * -shift - sum(w.under for w in both)), clean(2 * -shift)
        rounds = [g.radius for w in both for g in w.small if g.kind == "cylinder" and not g.outward]
        if rounds:
            size["floor_r"] = clean(min(rounds))
        f = {"type": "dovetail", "open": True, "through": bool(all(all(_open(w, clear)) for w in both)), "angle": clean(a.angle), **size,
             "depth": clean(max(w.top for w in both)), "length": clean(max(ends) - min(ends)), "at": [clean(a.foot((min(ends) + max(ends)) / 2) + shift * a.into)],
             "count": 1, "dir": clean(-a.n), "info": info}
        own = [g for w in both for g in w.faces + w.small]
        out.append((kind, own + ([g for w in both for g in w.floors] if kind == "groove" else []), f))
    return out
