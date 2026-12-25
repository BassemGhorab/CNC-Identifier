"""Area milling: clear everything that is not under the finished part, level by level.

At a height z the cutter must keep clear of three things: the shadow of the finished part above z, the material outside the
limit of the operation, and the holding zone. Together they are the walls. What is left of the stock outside them is cut
with rings at growing distances from the walls, from far to near, so that open places are entered from outside."""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from ...contracts import frames
from . import curves
from .curves import Seg
from .regions import enter, leads, ramp
from .scene import AIR
from .solid import FIT, SKIN, outlines, polygons, profile, thick, union, wall

STAIR = 1.2         # height of the stairs, square to the surface, that roughing leaves on a free-form surface
PAST_END = 0.5      # how far a tilted tool cuts into the stock that holds the part, when the plan sets no limit


class Level:
    """Everything needed to clear one height."""

    def __init__(self, s, z, d0, step, flat):
        self.s, self.z, self.d0, self.step, self.ways = s, z, d0, step, {}
        there = s.stock.above(z + 2 * SKIN)
        self.rings, self.left, self.tight = [], Polygon(), []
        if there.is_empty:
            return
        x0, y0, x1, y1 = there.bounds
        room = box(x0, y0, x1, y1).buffer(3 * d0 + 10, join_style="mitre")
        shadow = s.view.shadow(z + SKIN / 4)
        limit = room if s.limit is None else box(*s.limit) if isinstance(s.limit, (list, tuple)) else s.limit
        beside = thick(there.difference(limit).difference(shadow.buffer(0.01)))
        self.blocked = union([wall(s, z), beside, _holding(s, z, room)])
        self.blocked = shapely.union_all([p for p in polygons(self.blocked) if p.area > 1e-3] or [Polygon()])
        centres = room.difference(self.blocked.buffer(d0 - 1e-3, 32))
        # round holes have their own operations, and in some places there is no room for a helix
        closed = [p for p in polygons(centres) if p.buffer(s.r).within(there.union(shadow).buffer(0.05))]
        holes = [p for p in closed if _is_hole(s, p, d0, z)]
        tight = [p for p in closed if _size(p) < 0.2 * s.tool["dia"] and p not in holes]
        small = holes + tight
        centres = centres.difference(shapely.union_all(small).buffer(1e-4)) if small else centres
        self.reached = centres.buffer(flat, 32)
        wanted = there.intersection(limit).difference(shadow)
        self.tight = [q for q in (thick(wanted.intersection(p.buffer(flat, 32))) for p in tight) if q.area > 1]
        floor = self.left = thick(wanted.intersection(self.reached))
        self.cleared, corner = [(z, self.reached)], s.tool.get("corner_r", 0)
        if corner:                                                  # above its rounded corner the cutter is wider
            beyond = centres.buffer(s.r, 32)
            self.cleared.append((z + corner, beyond))
            for h, inset in profile(s.tool)[1:]:                    # also what lies only against the rounded corner
                side = s.stock.above(z + h + 2 * SKIN).intersection(limit).difference(s.view.shadow(z + h + SKIN))
                self.left = self.left.union(thick(side.intersection(centres.buffer(s.r - inset, 32))))
        if self.left.is_empty:
            return
        self.walls = curves.Boundary(outlines(self.blocked, 0.015 if d0 > s.r + 0.05 else FIT)) if not self.blocked.is_empty else None
        self.small = small
        for exact in (True, False):
            self.rings, self.swept = [], []
            self._make_rings(flat, room, exact)
            cut = shapely.union_all([curves.line_string(p).buffer(flat) for loops in self.rings for p in loops])
            missed = thick(floor.difference(cut), 0.05)
            if missed.area < 0.05:
                return                                              # later operations may rely on this material being gone
        # a gap in which the centre has only a hair of room is no way for a path: what is reached from there alone stays, and is named
        ways = thick(centres, 0.02)
        if missed.area < 0.1 * floor.area + 1 and thick(missed.intersection(ways.buffer(flat, 32)), 0.05).area < 0.05:
            self.reached = ways.buffer(flat, 32)
            self.left = self.left.difference(missed)
            self.cleared = [(z, self.reached), *([(z + corner, ways.buffer(s.r, 32))] if corner else [])]
            self.tight += [missed] if missed.area > 1 else []
            return
        x, y = missed.representative_point().coords[0]
        raise ValueError(f"operation {s.op['id']}: no complete path was found at height {z:.3f}, near X{x:.1f} Y{y:.1f} of its plane")

    def _make_rings(self, flat, room, exact):
        """rings[k] at d0 + k * step; swept[k] is what ring k and all rings further out have cleared. The exact offset can
        lose a loop where the outline has tiny flaws; then rings of short chords, put back together to arcs, take over."""
        if self.walls is None:                                      # nothing to keep clear of: inwards from the outline
            self.walls, inner = _far_away(), self.left.convex_hull.buffer(self.s.r - self.step, join_style="mitre")
            while not inner.is_empty:
                self.rings.insert(0, outlines(inner))
                inner = inner.buffer(-self.step, join_style="mitre")
            gone = Polygon()
            for loops in reversed(self.rings):
                gone = shapely.union_all([gone, *(curves.line_string(p).buffer(flat - 0.01) for p in loops)])
                self.swept.insert(0, gone)
            return
        while True:
            d = self.d0 + len(self.rings) * self.step
            far = self.left.difference(self.blocked.buffer(d - self.s.r, 32))
            if self.rings and thick(far, 0.005).is_empty:
                break
            loops = self.walls.offset(d) if exact else outlines(self.blocked.buffer(d, 128))
            loops = [p for p in loops if not self._in_small(p)]
            if not loops:
                break
            self.rings.append(loops)
            self.swept.append(room.difference(self.blocked.buffer(d, 32)).buffer(flat - 0.01, 32))

    def _in_small(self, loop):
        p = Point(loop[0].a.real, loop[0].a.imag)
        return any(q.distance(p) < 0.01 for q in self.small)

    def material(self, k):
        """What is still there when ring k begins."""
        return self.left.difference(self.swept[k + 1]) if k + 1 < len(self.swept) else self.left

    def above(self, shape, last):
        """Top of the material under the cutter when its centre is anywhere on `shape`."""
        return self.s.stock.height(shape.buffer(self.s.r), self.z)


def _far_away():
    a, b, c = 1e5 + 0j, 1e5 + 1j, 1e5 + 1 + 0j
    return curves.Boundary([[Seg(a, b), Seg(b, c), Seg(c, a)]])


def _is_hole(s, p, d0, z):
    """Is this just the room of the cutter's centre inside a hole along the tool that another operation makes, as deep as z?"""
    x0, y0, x1, y1 = p.bounds
    if abs((x1 - x0) - (y1 - y0)) > 0.1 or p.interiors:
        return False
    for f in s.features.values():
        if f["type"] not in ("hole", "bore") or f["id"] in s.op["features"] or not any(
                f["id"] in o["features"] for o in s.plan["operations"] if o["id"] != s.op["id"]):
            continue
        way = frames.vector(s.m, f.get("dir", [0, 0, 1]))[2]
        if abs(way) < 0.9999:
            continue
        for size, deep in ((f.get("dia"), f.get("depth")), (f.get("cbore_dia"), f.get("cbore_depth"))):
            # a cutter with rounded corners gets a little closer to a wall that ends just above its tip
            if size is None or not -0.1 < x1 - x0 - size + 2 * d0 < 0.1 + 2 * s.tool.get("corner_r", 0):
                continue
            for at in f.get("at", [[0, 0, 0]]):
                x, y, mouth = frames.point(s.m, at)
                if "z" in f:                                        # a bore: from the front to the back
                    low = min(frames.point(s.m, [0, 0, v])[2] for v in f["z"])
                else:
                    low = -math.inf if f.get("through") else min(mouth, mouth + way * (deep or 0))
                if low < z + 0.01 and math.hypot((x0 + x1) / 2 - x, (y0 + y1) / 2 - y) < 0.05:
                    return True
    return False


def _size(p):
    x0, y0, x1, y1 = p.bounds
    return max(x1 - x0, y1 - y0)


def _holding(s, z, room):
    """Walls that a tilted tool meets below the part: the gripped zone and, unless the plan gives a
    limit, the stock between it and the end of the part."""
    row, top, hang = s.grip
    lean = math.hypot(row[0], row[1])
    if lean < 1e-6:
        return Polygon()
    level, u = top + hang - s.r * lean, np.array(row[:2]) / lean
    if "limit" not in s.op.get("info", {}):                         # else the plan says how far to go into that stock
        end = s.view.all.reshape(-1, 3) @ row[:3] + row[3]
        level = max(level, float(end.min()) - PAST_END)
    p = -u * (row[2] * z + row[3] - level) / lean                   # nearest point of the line at that level
    w = np.array([-u[1], u[0]]) * 9e3
    return Polygon([p - w, p + w, p + w - u * 9e3, p - w - u * 9e3]).intersection(room.buffer(50))


def clear_area(s, path):
    """area_rough, area_finish, and every other shape that has no closed contour of its own."""
    if s.view is None:
        raise ValueError(f"operation {s.op['id']}: area milling needs the solid of the part")
    leave, flat = s.op.get("leave", {}), s.r - s.tool.get("corner_r", 0)
    if flat <= 0:
        raise NotImplementedError(f"operation {s.op['id']}: clearing with a ball mill is not supported")
    step = min(s.a.get("stepover", 0.8 * flat), 0.95 * flat)
    finish = not s.op["type"].endswith("rough")
    done, tight = False, []
    slope = 0 if finish else _slope(s)
    _start_above_the_stock(s, _heights(s, leave.get("floor", 0), slope)[0])
    for z in _heights(s, leave.get("floor", 0), slope):
        level = Level(s, z, s.r + leave.get("wall", 0), step, flat)
        tight += [(q, z) for q in level.tight]
        if level.left.is_empty or not level.rings:
            continue
        _clear(path, level, finish)
        for height, gone in reversed(level.cleared):
            s.cut(height, gone.buffer(-0.005))
        done = True
    named = [q for q, _ in tight]
    while tight:                                                    # what stays there is never left in silence
        q, z = tight.pop()
        tight = [t for t in tight if not t[0].intersects(q)]
        x, y = q.representative_point().coords[0]
        s.warn(f"{q.area:.0f} mm2 near X{x:.1f} Y{y:.1f} of its plane stay uncut above height {z:.2f}: too little room there for a "
               f"{s.tool['dia']:g} mm cutter to go down")
    rest = _too_narrow(s, s.bottom + leave.get("floor", 0) + 0.05, named)
    if rest.area > 1:
        x, y = rest.representative_point().coords[0]
        text = (f"a {s.tool['dia']:g} mm cutter does not fit where the material is, {rest.area:.0f} mm2 near X{x:.1f} Y{y:.1f} of its plane; "
                f"most of it takes a cutter of at most {_widest(s, rest, level.blocked):.1f} mm")
        if not done:
            raise ValueError(f"operation {s.op['id']}: {text}")
        s.warn(text)
    if not done:
        raise ValueError(f"operation {s.op['id']}: a {s.tool['dia']} mm cutter finds nothing it can remove")


def _too_narrow(s, z, named):
    """What this operation leaves above its floor because the cutter is too large: not the corners that every cutter leaves,
    and not what belongs to a hole or to a later or earlier operation on another feature."""
    there = s.stock.above(z).difference(s.view.shadow(s.bottom + 0.01))
    if s.limit is not None:
        there = there.intersection(box(*s.limit) if isinstance(s.limit, (list, tuple)) else s.limit)
    others = [_holding(s, z, there.envelope), *(q.buffer(0.5) for q in named)] if not there.is_empty else []
    later = [o for o in s.plan["operations"] if o["id"] != s.op["id"]]
    if any(set(o["features"]) & set(s.op["features"]) and o["setup"] == s.op["setup"] and o["plane"] == s.op["plane"]
           and o not in s.before and o["type"] != "drill" for o in later):
        return Polygon()                                            # a further cut there is planned anyway
    for f in s.features.values():
        way = frames.vector(s.m, f.get("dir", [0, 0, 1]))[2]
        if abs(way) < 0.9999:
            continue                                                # it is not cut from this side
        if f["type"] in ("hole", "bore"):
            size = max(f.get(k, 0) for k in ("dia", "cbore_dia", "csink_dia")) / 2 + 0.1
            others += [Point(*frames.point(s.m, at)[:2]).buffer(size) for at in f.get("at", [[0, 0, 0]])]
        elif f["id"] not in s.op["features"] and f.get("contour", {}).get("closed") and any(f["id"] in o["features"] for o in later):
            loop = curves.polygon(s.loop(f["contour"]["segments"], way > 0)).buffer(0.1)
            if loop.is_valid and f["type"] != "outer_profile":
                others.append(loop)
    return thick(there.difference(shapely.union_all(others)), s.r / 4) if not there.is_empty else there


def _widest(s, rest, blocked):
    """Diameter of the largest cutter that would reach more than half of what is left, rounded down."""
    free, low, high = rest.envelope.buffer(s.tool["dia"], join_style="mitre").difference(blocked), 0.0, s.r
    while high - low > 0.02:
        r = (low + high) / 2
        reached = free.buffer(-r, 32).buffer(r, 32).intersection(rest).area > rest.area / 2
        low, high = (r, high) if reached else (low, r)
    return math.floor(20 * low + 0.2) / 10


def _start_above_the_stock(s, first):
    """When more material stands in the way than the flutes reach on the first level, begin at its top, whatever the plan says."""
    if s.edge == math.inf:
        return
    there = s.stock.above(first + s.edge)
    if s.limit is not None:
        there = there.intersection(box(*s.limit) if isinstance(s.limit, (list, tuple)) else s.limit)
    there = thick(there.difference(s.view.shadow(first).buffer(s.r)), 0.1)
    if not there.is_empty:
        s.top = max(s.top, s.stock.height(there))


def _slope(s):
    """Largest step on a free-form surface that leaves no more than STAIR of material for the ball mill; 0 if there is none."""
    ids = [int(f[1:]) for i in s.op["features"] if s.features[i]["type"] == "freeform_surface" for f in s.features[i]["faces"]]
    own = np.isin(s.view.face, ids)
    return STAIR / max(0.2, s.view.normal[own, 2].max()) if own.any() else 0


def _heights(s, floor, fine):
    """Every flat floor exactly, the upper edge of every rounding or slope, so that the wall above it is cut on its own line,
    and steps of at most depth_of_cut between. After each step the stairs that it has left on a
    free-form surface are cut into smaller ones, from below."""
    limit = getattr(s.limit, "bounds", s.limit)
    stops = [z + floor for z in s.view.floors(limit) if s.bottom + 1e-4 < z] + [s.bottom + floor]
    stops += [z for z in s.view.slope_tops(limit, s.bottom + floor + 1e-4, s.top) if all(abs(z - v) > 0.05 for v in stops)]
    if s.top > s.op["top"] + 1e-4:                                  # begun higher than planned
        stops.append(s.op["top"])
    stops = sorted((z for z in stops if z < s.top - 1e-4 or z == s.bottom + floor), reverse=True)
    out, last = [], s.top
    for z in stops:
        if last - z > 1e-4:
            for level in s.levels(z, last, _deepest(s) if z > s.op["top"] - 1e-4 else None):
                out.append(level)
                out += s.levels(level, last, fine)[-2::-1] if fine else []
                last = level
    return out


def _deepest(s):
    """Depth of cut above the planned top. That of the operation itself may be small only because it was planned to be shallow:
    so what the same tool may do in the other operations of its kind, or a fifth of its diameter, less if it is long."""
    kinds = {o["id"]: o["type"].endswith("rough") for o in s.plan["operations"]}
    own = [a.get("depth_of_cut", 0) for a in s.job["tools"]["assignments"]
           if a["t"] == s.a["t"] and kinds.get(a["op"]) == kinds[s.op["id"]]]
    dia = s.tool["dia"]
    safe = dia / 5 * min(1, (4 * dia / s.tool.get("stickout", dia)) ** 2)
    return min(max([*own, s.a.get("depth_of_cut", 0), safe]), s.edge)


def _clear(path, level, finish):
    """Rings from far to near. A ring that has no part in air follows the one before it, or starts with its own way in."""
    todo = []
    for k, loops in enumerate(level.rings):
        rest = level.material(k)
        for loop in loops:
            runs = stretches(level, loop, rest)
            if runs != []:
                todo.append((k, loop, runs, curves.line_string(loop), rest))
    chained = False
    while todo:
        free = [t for t in todo if not any(u[0] == t[0] + 1 and u[3].distance(t[3]) < 1.05 * level.step for u in todo)]
        wall = lambda t: finish and t[0] == 0
        best = None
        for t in free if chained else []:
            if t[2] is None and not wall(t):
                i, u = curves.nearest(t[1], path.p)
                link = Seg(path.p, complex(t[1][i].at(u)))
                if link.length < 3 * level.step and (link.length < 1e-3 or level.walls.free(link, level.d0)):
                    if best is None or link.length < best[0]:
                        best = link.length, t, curves.rotate(t[1], i, u)
        if best:
            _, t, loop = best
            path.line(loop[0].a)
            path.loop(loop)
        else:
            t = max(free, key=lambda t: (t[0], -t[3].distance(Point(path.p.real, path.p.imag)) if path.p is not None else 0))
            k, loop, runs, _, rest = t
            later = [u[3].buffer(level.s.r) for u in todo if u[0] > k]          # rings further out that are still to come
            if later:
                rest = shapely.union_all([rest, *later]).intersection(level.left)
                runs = stretches(level, loop, rest)
            if runs is None:
                _closed(path, level, loop, k, rest, wall(t))
            else:
                here = path.p or 0
                while runs:
                    run = min(runs, key=lambda r: abs(r[0].a - here))
                    runs = [r for r in runs if r is not run]
                    _open(path, level, run, rest, wall(t))
                    here = path.p
        chained = t[2] is None
        todo = [u for u in todo if u is not t]


def gap(level, pts, rest):
    """Distance of the edge of the cutter from the material in `rest`."""
    pts = np.atleast_1d(pts)
    return shapely.distance(rest, shapely.points(pts.real, pts.imag)) - level.s.r


def stretches(level, loop, rest):
    """The parts of a loop that cut, each from air to air; None when no part of the loop is in air."""
    cells, near = [], rest.buffer(level.s.r + AIR)
    for s in loop:
        n = max(1, math.ceil(s.length))
        if near.is_empty or (n > 1 and s.c is None and not near.intersects(LineString([(s.a.real, s.a.imag), (s.b.real, s.b.imag)]))):
            cells.append((s, False, False))
            continue
        g = gap(level, s.at(np.arange(n + 1) / n), rest)
        cells += [(s.part(i / n, (i + 1) / n), min(g[i], g[i + 1]) < AIR, min(g[i], g[i + 1]) < -0.01) for i in range(n)]
    if not any(c for _, _, c in cells):
        return []
    if all(c for _, c, _ in cells):
        return None
    first = next(i for i, (_, c, _) in enumerate(cells) if not c)
    runs = [[]]
    for s, close, cut in cells[first:] + cells[:first]:
        if close:
            runs[-1].append((s, cut))
        elif runs[-1]:
            runs.append([])
    return [curves.merge([s for s, _ in r]) for r in runs if any(c for _, c in r)]


def _rapid_to(level):
    """How far down at rapid beside the material. Where that slopes to the tool (tilted planes, round bars from the side) it may
    rise above the level in a ridge so flat that it does not count as material there: the last bit goes at feed."""
    return level.z + (0.5 if level.s.stock.graded else 0)


def _open(path, level, run, rest, wall):
    """From air to air. Along a finished wall the cutter comes and goes on a small arc instead of straight down beside it."""
    z, into, out = level.z, None, None
    if wall:
        for size in (level.s.r / 2, level.s.r / 4, 1.0):
            a, b, v, w = run[0].a, run[-1].b, run[0].tangent(0), run[-1].tangent(1)
            c, d = a + 1j * v * size, b + 1j * w * size
            i, o = Seg(c - v * size, a, c), Seg(b, d + w * size, d)
            if into is None and level.walls.free(i, level.d0) and gap(level, i.a, rest)[0] > AIR / 2:
                into = i
            if out is None and level.walls.free(o, level.d0):
                out = o
    segs = [*([into] if into else []), *run, *([out] if out else [])]
    link = Seg(path.p, segs[0].a) if path.p is not None and path.z == z else None
    if link and (link.length < 1e-3 or link.length < 3 * level.s.tool["dia"] and level.walls.free(link, level.d0)):
        path.line(segs[0].a)
    else:
        path.down(segs[0].a, z, _rapid_to(level))
    path.loop(segs)


def _closed(path, level, loop, k, rest, wall):
    """A ring that cuts all the way round: from a place beside it that is already clear, else on a helix or a ramp."""
    d, z = level.d0 + k * level.step, level.z
    way = _way(level, loop, d, rest)
    if way:
        a, segs, b = way
        link = Seg(path.p, a) if path.p is not None and path.z == z else None
        if link and link.length < 3 * level.s.tool["dia"] and (link.length < 1e-3 or level.walls.free(link, level.d0)):
            path.line(a)
        else:
            path.down(a, z, _rapid_to(level))
        path.line(segs[0].a)
        path.loop(segs)
        path.line(b)
        return
    last = level.s.top
    if curves.polygon(loop).exterior.is_ccw:
        loop = enter(path, level, loop, d, z, last, level.rings[k])
    else:
        loop = ramp(path, level, loop, z, last)
    path.loop(loop)


def _way(level, loop, d, rest):
    """(point in air, moves from there round the loop, point in air), the shortest found."""
    best = None
    for start, into, over, out in leads(level, loop, d):
        a = _to_air(level, into.a, (into.c - into.b) / abs(into.c - into.b), rest)
        b = _to_air(level, out.b, (out.c - out.a) / abs(out.c - out.a), rest) if a is not None else None
        if b is not None:
            size = abs(a - into.a) + abs(b - out.b)
            if best is None or size < best[0] - 1e-6:
                best = size, a, [into, *curves.merge([*start, over]), out], b
            if size < 2 * level.s.r:
                break
    return best and best[1:]


def _to_air(level, p, way, rest):
    x0, y0, x1, y1 = rest.bounds
    t = np.arange(0, math.hypot(x1 - x0, y1 - y0) + 4 * level.s.r + 3 * AIR, 0.5)
    clear = np.flatnonzero(gap(level, p + way * t, rest) >= AIR)
    if not len(clear):
        return None
    out = p + way * t[clear[0]]
    return out if clear[0] == 0 or level.walls.free(Seg(p, out), level.d0) else None

