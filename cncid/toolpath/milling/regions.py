"""Clearing and finishing of regions bounded by line/arc contours: pockets with islands, and all stock around a contour.

Ring k lies exactly at the distance d0 + k * step from the walls. Any point whose own distance is between two rings is
within `step` of the ring next to it, on the way to its nearest wall. With step below the flat radius of the cutter
nothing can therefore remain between rings, in corners or in the middle.
"""
import math

import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.ops import polylabel

from . import curves
from .curves import Seg
from .holes import helix
from .scene import AIR

RAMP = math.tan(math.radians(3))
LIFT = 0.5      # start of a ramp above the material


class Region:
    """One contour to machine, with what is known about the material in it."""

    def __init__(self, s, fid, walls, outside):
        self.s, self.walls, self.outside = s, walls, outside
        self.ways = {}                                      # way in and out of each outside loop, the same at every level
        leave = s.op.get("leave", {})
        self.bottom = s.bottom + leave.get("floor", 0)
        flat = s.r - s.tool.get("corner_r", 0)
        if flat <= 0:
            raise NotImplementedError(f"operation {s.op['id']}: clearing with a ball mill is not supported yet")
        self.step = min(s.a.get("stepover", 0.8 * flat), 0.95 * flat)
        self.d0 = s.r + leave.get("wall", 0)
        body = curves.polygon(walls.loops[0])
        if outside:
            s.check_nothing_stands_above(self.bottom, body.bounds)
            self.stock = s.section(self.bottom)
            if self.stock is None:
                raise ValueError(f"operation {s.op['id']}: there is no stock above {self.bottom}")
            self.area = self.stock.union(body).convex_hull.buffer(6 * s.r + 50).difference(body)
        else:
            self.area = body.difference(shapely.union_all([curves.polygon(i) for i in walls.loops[1:]]))
        self.rings = self._rings(body)
        if not self.rings:
            raise ValueError(f"operation {s.op['id']}: a {s.tool['dia']} mm cutter does not fit into {fid}")
        self._roughed(fid)
        self.swept = self.area.buffer(-self.d0, 32).buffer(flat - 0.005, 32)

    def _rings(self, body):
        rings = []
        while True:
            d = self.d0 + len(rings) * self.step
            if self.outside and rings and self.stock.difference(body.buffer(d - self.s.r, 32)).area < 1e-6:
                return rings                                # the last ring already takes the edge of the stock
            loops = self.walls.offset(d)
            if not loops:
                return rings
            rings.append(loops)

    def _roughed(self, fid):
        """Where, and down to what height, the roughing operation of this feature has cleared the region."""
        s = self.s
        self.cleared, self.floor, self.rest = Polygon(), None, True
        if not s.op["type"].endswith("_finish"):
            return
        o, tool = s.earlier((s.op["type"].replace("finish", "rough"), s.op["type"]), fid)
        if o is None:
            return
        r, leave = tool["dia"] / 2, o.get("leave", {})
        self.cleared = self.area.buffer(-(r + leave.get("wall", 0) + 0.002), 32).buffer(r, 32)
        self.floor = o["bottom"] + leave.get("floor", 0)
        beyond = self.area.buffer(-(self.d0 + 0.9 * s.r), 32).difference(self.cleared.buffer(0.02))
        self.rest = beyond.area > 1e-3                      # more is left than one pass along the wall can take

    def above(self, shape, last):
        """Height of the material under the cutter when its centre is anywhere on `shape`; `last` is the level before."""
        if self.floor is not None and self.floor < last and shape.buffer(self.s.r - 0.01).within(self.cleared):
            return self.floor
        return last


def pocket(s, path):
    for fid, walls in s.contours(outside=False):
        _machine(s, path, Region(s, fid, walls, False), _clear_inside, _wall_inside)


def contour(s, path):
    for fid, walls in s.contours(outside=True):
        _machine(s, path, Region(s, fid, walls, True), _clear_outside, _wall_outside)


def _machine(s, path, region, clear, wall):
    """Roughing clears every level. Finishing goes along the wall, and clears where roughing has left more than that."""
    rough, last = s.op["type"].endswith("_rough"), s.top
    for z in s.levels(region.bottom):
        full = region.rest or region.floor > z + 1e-6
        if full:
            clear(path, region, region.rings if rough else region.rings[1:], z, last)
        if not rough:
            for loop in region.rings[0]:
                wall(path, region, loop, z, last, linked=full)
        s.removed(z, region.swept)
        last = z


def _start_height(region, shape, last):
    """(start of a ramp, height down to which the way is certainly free)"""
    h = region.above(shape, last)
    return h + LIFT, (max(h, region.s.solid_top) if h == region.s.top else h) + LIFT


# ---- pockets

def _clear_inside(path, region, rings, z, last):
    """From the middle outwards; every ring follows the one inside it, a new branch starts with a new entry."""
    todo = [(k, loop, curves.line_string(loop)) for k, loops in enumerate(rings) for loop in loops]
    d0 = region.d0 + (len(region.rings) - len(rings)) * region.step
    here = False
    while todo:
        free = [t for t in todo if not any(u[0] == t[0] + 1 and u[2].distance(t[2]) < 1.05 * region.step for u in todo)]
        best = None
        for t in free if here else []:
            i, u = curves.nearest(t[1], path.p)
            link = Seg(path.p, complex(t[1][i].at(u)))
            if link.length < 1e-3 or link.length < 3 * region.step and region.walls.free(link, d0 + t[0] * region.step):
                if best is None or link.length < best[0]:
                    best = link.length, t, curves.rotate(t[1], i, u)
        if best:
            _, t, loop = best
            path.line(loop[0].a)
        else:
            t = max(free, key=lambda t: t[0])
            loop = enter(path, region, t[1], d0 + t[0] * region.step, z, last, rings[t[0]])
        todo = [u for u in todo if u is not t]
        path.loop(loop)
        here = True


def enter(path, region, loop, d, z, last, siblings=()):
    """Down to z on a helix if there is room for one, else on a ramp along the loop. Returns the loop from there on."""
    s = region.s
    outer = [p for p in map(curves.polygon, siblings) if not p.is_empty]
    inside = [p for p in outer if p.exterior.is_ccw and p.buffer(0.01).covers(curves.line_string(loop))]
    if inside:
        room = min(inside, key=lambda p: p.area).buffer(0)
        room = room.difference(shapely.union_all([p for p in outer if not p.exterior.is_ccw]))
        room = max(getattr(room, "geoms", [room]), key=lambda g: g.area)
        c = polylabel(room, 0.05) if room.area > 0.1 else None
        c = complex(c.x, c.y) if c else loop[0].a
        r = min(0.45 * s.tool["dia"], region.walls.clearance(c)[0] - d)
        i, u = curves.nearest(loop, c)
        first = complex(loop[i].at(u))
        way = first - c if abs(first - c) > 1e-6 else 1
        if r >= 0.1 * s.tool["dia"] and region.walls.free(Seg(c, first), d):
            start, clear = _start_height(region, Point(c.real, c.imag).buffer(r), last)
            a = c + r * way / abs(way)
            path.down(a, max(start, z), clear)
            end = helix(path, c, a, z, min(s.a.get("depth_of_cut", s.r), 2 * math.pi * r * RAMP))
            if abs(end - a) > 1e-6:
                path.seg(Seg(end, a, c))
            loop = curves.rotate(loop, i, u)
            path.line(loop[0].a)
            return loop
    return ramp(path, region, loop, z, last)


def ramp(path, region, loop, z, last):
    start, clear = _start_height(region, curves.line_string(loop), last)
    path.down(loop[0].a, max(start, z), clear)
    slope = max(RAMP, (start - z) / (15 * curves.length(loop)))
    while path.z > z + 1e-6:
        s = loop[0]
        fall = s.length * slope
        if fall > path.z - z:
            loop = curves.rotate(loop, 0, (path.z - z) / fall)
            path.seg(Seg(path.p, loop[0].a, s.c, s.ccw), z, path.plunge)
        else:
            path.seg(s, path.z - fall, path.plunge)
            loop = loop[1:] + loop[:1]
    return loop


def leads(region, loop, d):
    """Possible starts on a wall loop: (loop from there, lead-in, overlap past the start, lead-out), the best first."""
    order = sorted(range(len(loop)), key=lambda i: (loop[i].c is not None, -loop[i].length))[:12]
    r = region.s.r
    for size in (r, r / 2, r / 4, r / 8):
        for i in order:
            for t in (0.5, 0.25, 0.75):
                s = loop[i]
                if s.length < 0.5:
                    continue
                t2 = t + min(0.5, s.length / 8) / s.length
                q, q2, v, v2 = complex(s.at(t)), complex(s.at(t2)), s.tangent(t), s.tangent(t2)
                c, c2 = q + 1j * v * size, q2 + 1j * v2 * size
                into, out = Seg(c - v * size, q, c), Seg(q2, c2 + v2 * size, c2)
                if region.walls.free(into, d) and region.walls.free(out, d):
                    yield curves.rotate(loop, i, t), into, s.part(t, t2), out


def _wall_inside(path, region, loop, z, last, linked):
    """Once round the wall, on and off along a quarter circle."""
    for start, into, over, out in leads(region, loop, region.d0):
        link = Seg(path.p, into.a) if linked and path.p is not None and path.z == z else None
        if link and (link.length < 1e-3 or link.length < 2 * region.s.tool["dia"] and region.walls.free(link, region.d0)):
            path.line(into.a)
        elif region.above(Point(into.a.real, into.a.imag), last) <= z + 1e-6:
            path.down(into.a, z, z + LIFT)
        else:
            continue
        for s in (into, *curves.merge([*start, over]), out):
            path.seg(s)
        return
    path.loop(ramp(path, region, loop, z, last))


# ---- outside contours

def _clear_outside(path, region, rings, z, last):
    """From the edge of the stock inwards. Rings that leave the stock are cut there and start and end in air."""
    d0 = region.d0 + (len(region.rings) - len(rings)) * region.step
    for k in reversed(range(len(rings))):
        for loop in rings[k]:
            runs = _in_stock(region, loop)
            if runs is None:
                _wall_outside(path, region, loop, z, last, d=d0 + k * region.step)
                continue
            for run in runs:
                path.down(run[0].a, z, z)
                path.loop(run)


def _gap(region, pts):
    """Distance of the edge of the cutter from the stock."""
    pts = np.atleast_1d(pts)
    return shapely.distance(region.stock, shapely.points(pts.real, pts.imag)) - region.s.r


def _in_stock(region, loop):
    """The stretches of a loop that touch the stock, each from air to air; None when no part of the loop is in air."""
    cells = []
    for s in loop:
        n = max(1, math.ceil(s.length))
        cut = _gap(region, s.at(np.arange(n + 1) / n)) < AIR
        cells += [(s.part(i / n, (i + 1) / n), cut[i] or cut[i + 1]) for i in range(n)]
    if all(c for _, c in cells):
        return None
    first = next(i for i, (_, c) in enumerate(cells) if not c)
    runs = [[]]
    for s, c in cells[first:] + cells[:first]:
        if c:
            runs[-1].append(s)
        elif runs[-1]:
            runs.append([])
    return [curves.merge(r) for r in runs if r]


def _wall_outside(path, region, loop, z, last, linked=False, d=None):
    """Once round the contour. The way in and out is a straight line through what is already cleared."""
    d = d or region.d0
    key = id(loop)
    if key not in region.ways:
        best = None
        for start, into, over, out in leads(region, loop, d):
            a = _to_air(region, into.a, (into.c - into.b) / abs(into.c - into.b), d)
            b = _to_air(region, out.b, (out.c - out.a) / abs(out.c - out.a), d)
            if a is not None and b is not None:
                size = abs(a - into.a) + abs(b - out.b)
                if best is None or size < best[0] - 1e-6:
                    best = size, a, [into, *curves.merge([*start, over]), out], b
        region.ways[key] = best
    if region.ways[key]:
        _, a, segs, b = region.ways[key]
        path.down(a, z, z)
        path.line(segs[0].a)
        path.loop(segs)
        path.line(b)
    else:
        path.loop(ramp(path, region, loop, z, last))


def _to_air(region, p, way, d):
    """First point beside the stock on the straight line from p, or None when a wall is in the way."""
    x0, y0, x1, y1 = region.area.bounds
    t = np.arange(0, math.hypot(x1 - x0, y1 - y0), 0.5)
    free = np.flatnonzero(_gap(region, p + way * t) >= AIR)
    if not len(free):
        return None
    out = p + way * t[free[0]]
    return out if free[0] == 0 or region.walls.free(Seg(p, out), d) else None
