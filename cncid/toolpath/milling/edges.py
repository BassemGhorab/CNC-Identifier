"""T-slots, chamfers and countersinks: cutters that work with their side under or on a slope."""
import math
from types import SimpleNamespace

import shapely
from shapely.geometry import Point

from ...contracts import frames
from . import curves
from .curves import Seg
from .regions import leads
from .scene import AIR

BELOW = 0.3         # how far the tip of a chamfer mill goes below the chamfer


def _xy(s, p):
    return complex(*frames.point(s.m, p)[:2])


def t_slot(s, path):
    """Through the head of an open T-slot: up the middle, then back along one side and forth along the other."""
    if s.op.get("info", {}).get("groove"):
        return _groove(s, path)
    t, r, width = s.tool, s.r, s.tool["width"]
    neck = t.get("neck_dia", t.get("shank_dia", 0)) / 2
    lo, hi = _across(s, 0), _across(s, 1)
    for f in (s.features[i] for i in s.op["features"]):
        head, side = f["head_width"] / 2, f["head_width"] / 2 - r
        tall = f.get("info", {}).get("head_height", s.top - s.bottom)
        if width > tall + 1e-3 or side < -1e-3:
            raise ValueError(f"operation {s.op['id']}: a {t['dia']} x {width} mm cutter is too big for the {2 * head:g} x {tall:g} mm head")
        if side + neck > f["neck_width"] / 2 - 0.05:
            raise ValueError(f"operation {s.op['id']}: the {2 * neck:g} mm neck of the cutter would touch the {f['neck_width']:g} mm slot")
        along = _direction(s, f)
        n = max(1, math.ceil(tall / width - 1e-6))
        heights = [s.bottom + (tall - width) * (n - 1 - k) / max(1, n - 1) for k in range(n)] if n > 1 else [s.bottom]
        for at in f["at"]:
            c = _xy(s, at)
            reach = [((complex(x, y) - c) * along.conjugate()).real for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
            a, b = c + along * (min(reach) - r - AIR), c + along * (max(reach) + r + AIR)
            for z in heights:
                path.down(a, z, z)
                path.line(b)
                if side > 1e-3:
                    path.line(b + 1j * along * side)
                    path.line(a + 1j * along * side)
                    path.line(a - 1j * along * side)
                    path.line(b - 1j * along * side)


def _groove(s, path):
    """A ring groove in the wall of a finished hole: down its middle, on a half circle to the wall, once round, and back."""
    width, tall, hole = s.tool["width"], s.top - s.bottom, s.op["info"]["hole_dia"] / 2
    out, deep = s.op["dia"] / 2 - s.r, s.op["dia"] / 2 - hole
    if width > tall + 1e-3:
        raise ValueError(f"operation {s.op['id']}: a cutter {width:g} mm wide is too wide for a groove of {tall:g} mm")
    if s.r > hole - 0.2:
        raise ValueError(f"operation {s.op['id']}: a {s.tool['dia']:g} mm cutter does not go down freely in the {2 * hole:g} mm hole")
    if deep < 0.01:
        raise ValueError(f"operation {s.op['id']}: the groove is not wider than the hole")
    n = max(1, math.ceil(tall / width - 1e-3))
    heights = [s.bottom + max(0, tall - width) * (n - 1 - k) / max(1, n - 1) for k in range(n)]
    rings = [out - deep / 2, out] if deep > width / 3 else [out]
    for c in s.holes():
        if s.stock.height(_disc(c, s.r + 0.1), s.bottom) > s.bottom + 0.01:
            raise ValueError(f"operation {s.op['id']}: the hole near X{c.real:.1f} Y{c.imag:.1f} of its plane is not free down to the groove")
        for z in heights:
            path.down(c, z, z)
            for r in rings:
                a, b = c + r, c - r
                for g in (Seg(c, a, (c + a) / 2), Seg(a, b, c), Seg(b, a, c), Seg(a, c, (c + a) / 2)):
                    path.seg(g)
        path.over(c)


def _across(s, k):
    c = s.corners[:, :2]
    return c.max(0) if k else c.min(0)


def _direction(s, f):
    """Unit vector along the slot; both ends must be open at the side of the part."""
    pts = [[_xy(s, g[k]) for k in ("from", "to")] for g in f["contour"]["segments"] if g["kind"] == "line"]
    for a, b in pts:
        u = (b - a) / abs(b - a)
        offs = [((q - a) * u.conjugate()) for g in pts for q in g]
        if abs(max(o.imag for o in offs) - min(o.imag for o in offs) - f["neck_width"]) < 0.01:
            break
    else:
        raise ValueError(f"operation {s.op['id']}: the direction of {f['id']} is not clear from its contour")
    if s.view is not None:
        part = s.view.tris[:, :, 0].ravel() + 1j * s.view.tris[:, :, 1].ravel()
        ends = ((part - a) * u.conjugate()).real
        if ends.min() < min(o.real for o in offs) - 0.05 or ends.max() > max(o.real for o in offs) + 0.05:
            raise NotImplementedError(f"operation {s.op['id']}: {f['id']} is not open at both ends")
    return u


def chamfer(s, path):
    if "dia" in s.op:
        return _countersink(s, path)
    for f in (s.features[i] for i in s.op["features"]):
        tip, grow = _cone(s)
        if "width" not in f or "depth" not in f or "contour" not in f:
            raise ValueError(f"operation {s.op['id']}: the size or the edge of {f['id']} is not known")
        if abs(f["width"] - f["depth"] * grow) > 0.02:
            raise ValueError(f"operation {s.op['id']}: {f['id']} is {f['width']:g} wide and {f['depth']:g} deep, which is not the angle of the cutter")
        if tip + (BELOW + f["depth"]) * grow > s.r + 1e-6:
            raise ValueError(f"operation {s.op['id']}: {f['id']} is wider than the edge of the cutter")
        for loop, closed in sharp_edges(s, f):
            _edge(s, path, f["id"], loop, closed)


def sharp_edges(s, f):
    """Every copy of the edge, with the air on its left."""
    view = frames.vector(s.m, f.get("dir", [0, 0, -1]))[2]
    if abs(view) < 0.99999:
        raise ValueError(f"operation {s.op['id']}: {f['id']} is not square to the tool")
    info = f.get("info", {})
    contours = info.get("contours") or [f["contour"]]
    at = [_xy(s, p) for p in f["at"]]
    moves = [0] * len(contours) if len(contours) == len(at) else [p - at[0] for p in at]
    for k, d in enumerate(moves):
        c = contours[k if len(contours) == len(at) else 0]
        loop = [Seg(g.a + d, g.b + d, None if g.c is None else g.c + d, g.ccw) for g in s.loop(c["segments"], view > 0)]
        if (info.get("material", "left") == "left") != (view > 0):          # seen from behind, left is right
            loop = [g.reversed() for g in reversed(loop)]
        yield loop, c["closed"]


def _cone(s):
    """(radius of the flat tip, growth of the radius per mm of height)"""
    return s.tool.get("tip_dia", 0) / 2, math.tan(math.radians(s.tool.get("point_angle", 90) / 2))


def _countersink(s, path):
    tip, grow = _cone(s)
    want, z = s.op["dia"] / 2, s.op["top"]
    if s.op.get("info", {}).get("hole_dia", 99) / 2 < tip - 1e-6:
        raise ValueError(f"operation {s.op['id']}: the flat tip of the cutter does not go into the hole")
    for f in (s.features[i] for i in s.op["features"]):
        if abs(f.get("csink_angle", s.tool.get("point_angle", 90)) - s.tool.get("point_angle", 90)) > 0.5:
            raise ValueError(f"operation {s.op['id']}: the countersink of {f['id']} has {f['csink_angle']:g} degrees, the cutter {s.tool.get('point_angle', 90):g}")
    width = max(want - s.op.get("info", {}).get("hole_dia", 0) / 2, 0.05) if "hole_dia" in s.op.get("info", {}) else 0.05
    top, least = min(want, 0.9 * s.r), min(want, 0.9 * s.r, tip + width * 1.05 + 0.05)
    for c in s.holes():
        # the higher up the cone the better, as far as there is room below its tip and beside it
        for use in [*(top + (least - top) * k / 8 for k in range(9)), min(want, s.r - 0.02)]:
            low, off = z - (use - tip) / grow, want - use
            if off < 0.05:
                segs = [Seg(c, c)]
            else:
                size, a = min(off / 2, s.r), c + off                # on and off along a quarter circle, inside the hole
                into, out = Seg(a - size - 1j * size, a, a - size), Seg(a, a - size + 1j * size, a - size)
                segs = [into, Seg(a, 2 * c - a, c), Seg(2 * c - a, a, c), out]
            line = Point(c.real, c.imag).buffer(1e-3) if off < 0.05 else curves.line_string(segs)
            if _fits(s, line, low) and _above_grip(s, line, low):
                break
        else:
            raise ValueError(f"operation {s.op['id']}: the {s.tool['dia']:g} mm countersink does not fit between the walls beside the hole near "
                             f"X{c.real:.1f} Y{c.imag:.1f} of its plane")
        clear = max(z, s.stock.height(line.buffer(s.r + 0.5), s.bottom)) + AIR
        if off < 0.05:
            path.down(c, clear, clear)
            path.line(z=low, f=path.plunge)
        else:
            path.down(segs[0].a, low, clear)                        # the cone is wider than the hole: down at feed
            path.loop(segs)
        path.rapid(z=clear)


def _above_grip(s, line, z):
    """The tip stays out of the gripped zone; if no height does, `check_holding` says so with the figures."""
    row, top, hang = s.grip
    xy = shapely.get_coordinates(line)
    least = s.op["top"] - z <= 0.05 + 1e-9
    return least or float((xy @ row[:2]).min()) + row[2] * z + row[3] - hang >= top - 1e-6


def _disc(c, r):
    return Point(c.real, c.imag).buffer(r)


def _edge(s, path, fid, loop, closed):
    """Along the sharp edge, with the cone on the line from the wall below the chamfer to the top face beside it."""
    tip, grow = _cone(s)
    z, d = s.bottom - BELOW, tip + BELOW * grow
    walls = curves.Boundary([loop])
    if closed:
        for path_ in walls.offset(d):
            _check_cone(s, curves.line_string(path_), z, fid)
            side = SimpleNamespace(s=s, walls=walls)
            for start, into, over, out in leads(side, path_, d):
                if _fits(s, curves.line_string([into]), z) and _fits(s, curves.line_string([out]), z):
                    _cut(s, path, [into, *curves.merge([*start, over]), out], z)
                    break
            else:
                raise ValueError(f"operation {s.op['id']}: there is no room for the chamfer mill beside {fid}")
        return
    run = beside(s, loop, d)
    _check_cone(s, curves.line_string(run), z, fid)
    first, last = run[0], run[-1]
    a, u, b, v = first.a, first.tangent(0), last.b, last.tangent(1)
    ways = [((a - u * k, a), (b, b + v * k)) for k in (s.r + AIR, 1.0)] + [((a + 1j * u * k, a), (b, b + 1j * v * k)) for k in (s.r + AIR, 2.0, 0.5)]
    into = next((Seg(*w[0]) for w in ways if _fits(s, curves.line_string([Seg(*w[0])]), z)), None)
    out = next((Seg(*w[1]) for w in ways if _fits(s, curves.line_string([Seg(*w[1])]), z)), None)
    if into is None or out is None:
        raise ValueError(f"operation {s.op['id']}: there is no room for the chamfer mill at the end of {fid}")
    _cut(s, path, [into, *run, out], z)


def _cut(s, path, segs, z):
    a = segs[0].a
    path.down(a, z, s.stock.height(_disc(a, s.r), z) + AIR)
    path.loop(segs)


def beside(s, loop, d):
    """An open run of curves moved to its left by d, or to its right if d < 0; corners are trimmed or rounded."""
    moved = [g.offset(d) for g in loop]
    if None in moved:
        raise ValueError(f"operation {s.op['id']}: an inner corner of the edge is too small for the cutter")
    out = [moved[0]]
    for p, n, q in zip(loop, loop[1:], moved[1:]):
        turn = p.tangent(1).conjugate() * n.tangent(0)
        if turn.imag * d < -1e-4:
            out.append(Seg(out[-1].b, q.a, p.b, d < 0))
        elif turn.imag * d > 1e-4:
            x = min(curves.crossings(out[-1], q), key=lambda c: abs(c - p.b), default=None)
            if x is None or abs(out[-1].at(out[-1].locate(x)) - x) > 1e-3 or abs(q.at(q.locate(x)) - x) > 1e-3:
                raise ValueError(f"operation {s.op['id']}: an inner corner of the edge is too small for the cutter")
            t0, t1 = out[-1].locate(x), q.locate(x)
            if t0 * out[-1].length < 1e-4 or (1 - t1) * q.length < 1e-4:    # one of them is trimmed away altogether
                raise ValueError(f"operation {s.op['id']}: an inner corner of the edge is too small for the cutter")
            out[-1], q = out[-1].part(0, t0), q.part(t1, 1)
        out.append(q)
    return out


def _fits(s, line, z):
    """The cutter touches nothing of the finished part beyond a hair when it goes along this line. The cone grows and the part
    changes with the height, so every height counts at which something of the part ends, and enough of them between."""
    if s.view is None:
        return True
    tip, grow = _cone(s)
    full = max((s.r - tip) / grow, 0) + 0.01                        # from here on it is a cylinder, and the part only gets less
    ends = [e - z - 0.01 for e in s.view.ends if z < e - 0.01 < z + full]
    for h in sorted({0.02, full, *(k * 0.25 for k in range(1, int(full / 0.25) + 1)), *ends}):
        r = min(s.r, tip + h * grow) - 0.03
        if r > 0 and s.view.covers(z + h, line.buffer(r)):
            return False
    return True


def _check_cone(s, line, z, fid):
    if not _fits(s, line, z):
        raise ValueError(f"operation {s.op['id']}: the chamfer mill would cut into the part beside {fid}")
