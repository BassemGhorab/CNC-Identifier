"""Free-form surfaces: a ball mill over the surface, and an end mill in small steps around the foot of steep walls."""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, box

from . import curves
from .curves import Seg
from .edges import beside, sharp_edges
from .regions import leads
from .solid import joined, outlines

RIDGE = 0.02        # height of the ridges between two passes of a ball
ROUND = 0.008       # the same on a rounded edge
STAIR = 0.03        # and of the stairs an end mill leaves on a slope
ALONG = 0.4         # spacing of the points along a pass
STRAIGHT = 0.012    # points nearer than this to a straight line are dropped


class DropCutter:
    """Height of the tip of a ball that rests on the solid."""

    def __init__(self, tris, normal, r):
        order = np.argsort(tris[:, :, 1].min(1))
        self.t, self.n, self.r = tris[order], normal[order], r
        self.lo, self.hi, self.high = self.t[:, :, :2].min(1), self.t[:, :, :2].max(1), self.t[:, :, 2].max(1)
        self.tall = (self.hi - self.lo)[:, 1].max()

    def __call__(self, pts):
        """pts: complex positions in order along a pass, so that neighbours need the same triangles."""
        out = np.full(len(pts), -np.inf)
        for k in range(0, len(pts), 24):
            q = pts[k:k + 24]
            x, y, r = q.real, q.imag, self.r
            i, j = np.searchsorted(self.lo[:, 1], [y.min() - r - self.tall, y.max() + r])
            near = np.flatnonzero((self.lo[i:j, 0] <= x.max() + r) & (self.hi[i:j, 0] >= x.min() - r) & (self.hi[i:j, 1] >= y.min() - r)) + i
            if len(near):
                out[k:k + 24] = self._rest(x, y, near)
        return out

    def _rest(self, x, y, near):
        """First the corners, which come close to the answer; then in full the few triangles that could still be higher."""
        r, t = self.r, self.t[near]
        d2 = r * r - (x[:, None] - t[None, :, 0, 0]) ** 2 - (y[:, None] - t[None, :, 0, 1]) ** 2
        best = np.where(d2 > 0, t[:, 0, 2] + np.sqrt(np.maximum(d2, 0)) - r, -np.inf).max(1)
        lo, hi = self.lo[near], self.hi[near]
        dx = np.maximum(np.maximum(lo[:, 0] - x[:, None], x[:, None] - hi[:, 0]), 0)
        dy = np.maximum(np.maximum(lo[:, 1] - y[:, None], y[:, None] - hi[:, 1]), 0)
        room = r * r - dx * dx - dy * dy
        i, j = np.nonzero((room > 0) & (self.high[near] + np.sqrt(np.maximum(room, 0)) - r > best[:, None]))
        np.maximum.at(best, i, self._touch(x[i], y[i], t[j], self.n[near][j]))
        return best

    def _touch(self, x, y, t, n):
        """Height of the tip for pairs of a position and a triangle."""
        r = self.r
        # on the face: the ball touches at its centre minus r times the normal
        cx, cy, inside = x - r * n[:, 0], y - r * n[:, 1], np.ones(len(x), bool)
        for i in range(3):
            a, b = t[:, i], t[:, (i + 1) % 3]
            inside &= (b[:, 0] - a[:, 0]) * (cy - a[:, 1]) - (b[:, 1] - a[:, 1]) * (cx - a[:, 0]) >= -1e-9
        z = t[:, 0, 2] - (n[:, 0] * (cx - t[:, 0, 0]) + n[:, 1] * (cy - t[:, 0, 1])) / n[:, 2] + r * n[:, 2] - r
        best = np.where(inside, z, -np.inf)
        for i in range(3):                                          # on an edge, or on its first corner
            a, d = t[:, i], t[:, (i + 1) % 3] - t[:, i]
            size = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
            ux, uy, m = d[:, 0] / size, d[:, 1] / size, d[:, 2] / size
            px, py = x - a[:, 0], y - a[:, 1]
            along, away = px * ux + py * uy, px * uy - py * ux
            rho2 = r * r - away ** 2
            rho, root = np.sqrt(np.maximum(rho2, 0)), np.sqrt(1 + m * m)
            touch = along + rho * m / root
            on = (rho2 > 0) & (touch >= 0) & (touch <= size) & (size > 1e-8)
            best = np.maximum(best, np.where(on, a[:, 2] + along * m + rho * root - r, -np.inf))
            d2 = r * r - px * px - py * py
            best = np.maximum(best, np.where(d2 > 0, a[:, 2] + np.sqrt(np.maximum(d2, 0)) - r, -np.inf))
        return best


def _faces(s):
    """Triangles of the features of the operation, in the plane frame, that look at the tool."""
    ids = {int(f[1:]) for i in s.op["features"] for f in s.features[i]["faces"]}
    own = np.isin(s.view.face, list(ids))
    t, n = s.view.tris[own], s.view.normal[own]
    if not len(t):
        raise ValueError(f"operation {s.op['id']}: its surface does not look at the tool")
    return t, n


def raster(s, path):
    """Passes to and fro over the surface, closer where it is steep across them."""
    if s.view is None or s.tool["kind"] != "ball_mill":
        raise ValueError(f"operation {s.op['id']}: surface finishing needs a ball mill and the solid of the part")
    if all(s.features[i]["type"] == "fillet" for i in s.op["features"]):
        return _roundings(s, path)
    tris, normal = _faces(s)
    r, rest = s.r, DropCutter(s.view.tris, s.view.normal, s.r)
    foot = max([o["top"] for o in s.plan["operations"] if o["type"] == "waterline_finish" and o["setup"] == s.op["setup"]
                and o["plane"] == s.op["plane"] and set(o["features"]) & set(s.op["features"])], default=-math.inf)
    open_ = tris[:, :, 2].max(1) > foot                             # an end mill goes round what lies below
    lean = np.hypot(normal[:, 0], normal[:, 1])[open_].max(initial=0.5)
    zone = joined(tris, -math.inf).buffer(r * lean + 0.05)          # as far out as the ball stands when it touches the edge
    if s.limit:
        zone = zone.intersection(box(*s.limit))
    x0, y0, x1, y1 = zone.bounds
    turn = 1 if x1 - x0 >= y1 - y0 else 1j                          # passes along the longer side: work in a turned frame
    lo, hi = (y0, y1) if turn == 1 else (-x1, -x0)
    across = normal[:, 1] if turn == 1 else -normal[:, 0]
    steep = np.minimum(np.hypot(1, across / np.maximum(normal[:, 2], 1e-3)), 5)
    where = ((tris[:, :, 1] if turn == 1 else -tris[:, :, 0]) + (r * across)[:, None])     # where the ball touches a triangle
    first, last = np.clip(((np.stack([where.min(1), where.max(1)]) - lo) / 0.1).astype(int), 0, int((hi - lo) / 0.1) + 1)
    need = np.ones(int((hi - lo) / 0.1) + 3)
    for a, b, k in zip(first[open_], last[open_], steep[open_]):
        need[a:b + 1] = np.maximum(need[a:b + 1], k)
    widest = min(s.a.get("stepover", r), math.sqrt(8 * r * RIDGE))
    y, back, linked = lo + 0.01, False, False
    while y < hi:
        flat = LineString([(-9e3, y), (9e3, y)]) if turn == 1 else LineString([(-y, -9e3), (-y, 9e3)])
        for piece in sorted(getattr(g := zone.intersection(flat), "geoms", [g]), key=lambda p: p.bounds, reverse=back):
            if piece.is_empty or piece.length < 0.05:
                continue
            a, b = (complex(*c) for c in (piece.coords[0], piece.coords[-1]))
            if ((b - a) * complex(turn).conjugate()).real < 0:
                a, b = b, a
            p = np.linspace(*((b, a) if back else (a, b)), max(2, math.ceil(abs(b - a) / ALONG) + 1))
            if linked and abs(p[0] - path.p) < 4 * r:
                hop = np.linspace(path.p, p[0], max(2, math.ceil(abs(p[0] - path.p) / 0.1) + 1))
                p = np.concatenate([hop, p[1:]])
                linked = True
            else:
                linked = False
            p, z = _over(lambda q: np.maximum(rest(q), s.bottom), p)
            z = z + STRAIGHT / 2
            keep = _straight(p, z)
            if not linked:
                path.down(complex(p[0]), z[0], s.stock.height(Point(p[0].real, p[0].imag).buffer(r), z[0]) + 0.5)
            for i in keep[1:]:
                path.line(complex(p[i]), z[i])
            linked = True
        k = int((y - lo) / 0.1)
        y += widest / need[k:k + 1 + int(widest / 0.1)].max()
        back = not back


def _over(rest, p):
    """Points and heights of the ball along p, close enough together that the straight lines between them neither cut nor
    leave anything. Where it drops over a sharp edge it first goes on, then down; where it climbs, first up."""
    z = rest(p)
    rise, gap = np.diff(z), np.maximum(np.abs(np.diff(p)), 1e-9)
    slope = np.concatenate([[rise[0] / gap[0]], rise / gap, [rise[-1] / gap[-1]]])
    bend = np.abs(np.diff(slope)) * np.append(gap, gap[-1]) / (1 + np.minimum(np.abs(slope[1:]), np.abs(slope[:-1])))
    look = np.flatnonzero(np.maximum(bend[1:], bend[:-1]) > STRAIGHT / 2)       # spans whose middle has to be tried
    for _ in range(7):
        gap, rise = np.abs(p[look + 1] - p[look]), np.abs(z[look + 1] - z[look])
        look = look[(gap > 0.006) & (rise > 0.1 * gap)]
        if not len(look):
            break
        mid = (p[look] + p[look + 1]) / 2
        high = rest(mid)
        rise = np.abs(z[look + 1] - z[look])
        off = np.abs(high - (z[look] + z[look + 1]) / 2) / np.hypot(1, rise / np.abs(p[look + 1] - p[look]))
        use = (off > STRAIGHT / 6) | (rise > 1.0)
        look, mid, high = look[use], mid[use], high[use]
        p, z = np.insert(p, look + 1, mid), np.insert(z, look + 1, high)
        look = look + np.arange(len(look))                          # where these spans are now, each in two halves
        look = np.sort(np.concatenate([look, look + 1]))
    drop = np.flatnonzero((np.abs(np.diff(z)) > 0.02) & (np.abs(np.diff(p)) < 0.013))
    corner = np.where(z[drop] > z[drop + 1], p[drop + 1], p[drop])
    return np.insert(p, drop + 1, corner), np.insert(z, drop + 1, np.maximum(z[drop], z[drop + 1]))


def _roundings(s, path):
    """Rounded edges: the ball follows the edge, one pass per small step of angle around the rounding, from the top down."""
    free = DropCutter(s.view.tris, s.view.normal, s.r - 0.03)      # a hair smaller, so that touching is not cutting
    for f in (s.features[i] for i in s.op["features"]):
        if "corner_r" not in f or "contour" not in f:
            raise ValueError(f"operation {s.op['id']}: the radius or the edge of {f['id']} is not known")
        rc, r = f["corner_r"], s.r
        n = math.ceil(math.pi / 2 * rc / math.sqrt(8 * ROUND / (1 / r + 1 / rc)))
        for loop, closed in sharp_edges(s, f):
            last = None
            for k in range(n + 1):
                a = math.pi / 2 * (1 - k / n)
                z, d = s.op["top"] - rc - r + (rc + r) * math.sin(a), (rc + r) * math.cos(a) - rc
                if z < s.bottom - 1e-6:
                    break                                           # no room lower down; what is left there is reported
                for run in _beside_edge(loop, closed, d):
                    if closed and last is not None:
                        run = curves.rotate(run, *curves.nearest(run, last))
                    elif not closed and k % 2:
                        run = [g.reversed() for g in reversed(run)]
                    p = np.concatenate([g.samples(ALONG) for g in run])
                    if (free(p) > z + 0.03 + 5e-3).any():
                        raise ValueError(f"operation {s.op['id']}: the ball would cut into the part beside {f['id']}")
                    start = run[0].a
                    if last is not None and abs(start - last) < rc + r:
                        path.line(start)                            # first away from the rounding, then down
                        path.line(z=z)
                    else:
                        path.down(start, z, s.stock.height(Point(start.real, start.imag).buffer(r), z) + 0.5)
                    path.loop(run)
                    last = path.p


def _beside_edge(loop, closed, d):
    """The edge moved by d into the air, or into the part if d < 0."""
    if abs(d) < 1e-4:
        return [loop]
    if not closed:
        return [beside(loop, d)]
    if d > 0:
        return curves.Boundary([loop]).offset(d)
    back = [g.reversed() for g in reversed(loop)]
    return [[g.reversed() for g in reversed(run)] for run in curves.Boundary([back]).offset(-d)]


def _straight(p, z):
    """Indices of the points that a line through them needs (Douglas-Peucker)."""
    q = np.stack([p.real, p.imag, z], 1)
    keep, todo = {0, len(q) - 1}, [(0, len(q) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = q[b] - q[a]
        v = q[a + 1:b] - q[a]
        t = np.clip(v @ d / max(d @ d, 1e-12), 0, 1)
        off = np.linalg.norm(v - t[:, None] * d, axis=1)
        k = int(off.argmax())
        if off[k] > STRAIGHT / 2:
            keep.add(a + 1 + k)
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(keep)


class _Wall:
    def __init__(self, s, walls):
        self.s, self.walls = s, walls


def waterline(s, path):
    """Around the walls at many heights, so close that the stairs stay small; the last one is the floor itself."""
    if s.view is None:
        raise ValueError(f"operation {s.op['id']}: waterline finishing needs the solid of the part")
    tris, normal = _faces(s)
    if s.limit:
        x0, y0, x1, y1 = s.limit
        mid = tris[:, :, :2].mean(1)
        inside = (mid[:, 0] > x0) & (mid[:, 0] < x1) & (mid[:, 1] > y0) & (mid[:, 1] < y1)
        tris, normal = tris[inside], normal[inside]
        if not len(tris):
            raise ValueError(f"operation {s.op['id']}: its surface lies outside the limit")
    top, d = s.top, s.r + s.op.get("leave", {}).get("wall", 0)
    for o in s.before:                                              # not lower than where the ball stood on the floor
        if o["type"] == "surface_finish" and set(o["features"]) & set(s.op["features"]):
            t = next(a["t"] for a in s.job["tools"]["assignments"] if a["op"] == o["id"])
            ball = next(t_["dia"] for t_ in s.job["tools"]["tools"] if t_["t"] == t) / 2
            top = max(top, s.bottom + ball * (1 - normal[:, 2].min()) + 0.2)
    low, high = tris[:, :, 2].min(1), tris[:, :, 2].max(1)
    z, most, ways = top, min(s.a.get("depth_of_cut", 1.0), 1.0), []
    while z > s.bottom + 1e-6:
        step = most                                                 # a stair of height h leaves h times the normal's z
        while step > 0.02 and step * normal[(high > z - step) & (low < z), 2].max(initial=0) > STAIR:
            step *= 0.85
        z = max(s.bottom, z - step)
        walls = curves.Boundary(outlines(s.view.shadow(z + 5e-4), 0.004))
        line = _contour(tris, z + 5e-4)
        for loop in walls.offset(d) if line is not None else []:
            for run in _touching(loop, d, line):
                closed = run is loop
                if closed:
                    start, into, over, out = next(leads(_Wall(s, walls), loop, d), (loop, None, None, None))
                    run = [into, *curves.merge([*start, over]), out] if into else start
                else:
                    run = _on_and_off(walls, run, d)
                here = np.array([run[0].a, run[-1].b])
                same = [w for w in ways if w[0] == closed and w[2][-1][0] > z and np.abs(w[1] - here).max() < s.r]
                if same:                                            # below a stretch that is there already
                    way = min(same, key=lambda w: np.abs(w[1] - here).max())
                    way[1] = here
                    way[2].append((z, walls, run))
                else:
                    ways.append([closed, here, [(z, walls, run)]])
    for closed, _, levels in ways:                                  # each stretch down to its foot before the next one
        path.z, back = math.inf, False                              # so that it starts from above
        for z, walls, run in levels:
            if back:                                                # an open one to and fro
                run = [g.reversed() for g in reversed(run)]
            a = run[0].a
            link = Seg(path.p, a) if path.p is not None else None
            if link and 0 < path.z - z < 1.0 and link.length < 4 * s.r and (link.length < 1e-3 or walls.free(link, d)):
                if link.length > 0.1 or walls.clearance([path.p, a]).min() < d + 0.2:
                    path.line(a)                                    # else in one move: it is a hair, and away from the wall
                path.line(a, z, path.plunge)
            else:
                path.down(a, z, s.stock.height(Point(a.real, a.imag).buffer(s.r), z) + 0.5)
            path.loop(run)
            back = not closed and not back


def _contour(tris, z):
    """The line in which the surface itself crosses a height, or None."""
    a, b = tris, np.roll(tris, -1, axis=1)
    hit = (a[:, :, 2] >= z) != (b[:, :, 2] >= z)
    use = hit.sum(1) == 2
    if not use.any():
        return None
    a, b = a[hit & use[:, None]], b[hit & use[:, None]]
    p = a[:, :2] + (b - a)[:, :2] * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
    line = shapely.union_all(shapely.linestrings(p.reshape(-1, 2, 2)))
    shapely.prepare(line)
    return line


def _touching(loop, d, line):
    """The stretches of a loop where the cutter's side lies against the surface: [loop] itself if that is nearly all of it."""
    cells, moving = [], []
    for g in loop:
        n = max(1, math.ceil(g.length / 0.5))
        t = np.arange(n + 1) / n
        p = np.atleast_1d(g.at(t))
        q = p - 1j * d * np.array([g.tangent(v) for v in t])        # where it touches: the wall is on the right
        near = shapely.distance(line, shapely.points(q.real, q.imag)) < 0.05
        cells += [(g.part(i / n, (i + 1) / n), bool(near[i] and near[i + 1])) for i in range(n)]
        moving += [abs(q[i + 1] - q[i]) > 1e-3 for i in range(n)]   # not so while the cutter turns around a corner
    flags = [near and move for (_, near), move in zip(cells, moving)]     # one cell more where the wall goes on smoothly
    smooth = [abs(g.tangent(1) - h.tangent(0)) < 0.1 for (g, _), (h, _) in zip(cells, cells[1:] + cells[:1])]
    cells = [(g, moving[i] and (flags[i] or flags[i - 1] and smooth[i - 1] or flags[(i + 1) % len(cells)] and smooth[i]))
             for i, (g, _) in enumerate(cells)]
    size = sum(g.length for g, near in cells if near)
    if size > 0.8 * curves.length(loop):
        return [loop]
    if not size:
        return []
    first = next(i for i, (_, near) in enumerate(cells) if not near)
    runs = [[]]
    for g, near in cells[first:] + cells[:first]:
        if near:
            runs[-1].append(g)
        elif runs[-1]:
            runs.append([])
    return [curves.merge(r) for r in runs if r]


def _on_and_off(walls, run, d):
    """A quarter circle onto a stretch of wall and one off it, as large as there is room for."""
    a, b, v, w = run[0].a, run[-1].b, run[0].tangent(0), run[-1].tangent(1)
    for size in (d / 2, d / 4, d / 8):
        into, out = Seg(a + (1j - 1) * v * size, a, a + 1j * v * size), Seg(b, b + (1j + 1) * w * size, b + 1j * w * size)
        if walls.free(into, d) and walls.free(out, d):
            return [into, *run, out]
    return run
