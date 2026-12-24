"""Drilling, spot drilling, reaming and tapping cycles, and helical bore milling."""
import math

from shapely.geometry import LineString, Point

from .curves import Seg
from .scene import AIR
from .solid import bites


def drill(s, path):
    kind, tool, bottom, feed, more = s.op["type"], s.tool, s.bottom, s.a["feed"], {}
    if kind == "drill":
        bottom -= s.r / math.tan(math.radians(tool.get("point_angle", 118) / 2))    # the plan gives the full diameter
    if kind == "tap":
        pitch = tool["pitch"]
        feed = pitch if s.a["feed_unit"] == "mm/rev" else round(pitch * s.a["rpm"], 4)
        more = {"pitch": pitch}
    if kind == "drill" and "peck" in s.a:
        more = {"peck": s.a["peck"]}
    if kind == "drill":
        _check_floor(s, bottom)
    for clear, holes in _groups(s, s.holes()):
        path.over(holes[0])
        path.moves.append({"rec": "cycle", "kind": {"spot_drill": "drill"}.get(kind, "peck" if "peck" in more else kind),
                           "clear": round(clear, 4), "bottom": round(bottom, 4), "f": feed,
                           "at": [[round(h.real, 4) + 0.0, round(h.imag, 4) + 0.0] for h in holes], **more})
        path.at(holes[-1], clear)
    if kind == "drill":
        for h in s.holes():
            s.removed(s.bottom, Point(h.real, h.imag).buffer(s.r - 0.01))


def _check_floor(s, tip):
    """A drill must not leave the hole that the part has: the mouth, the wall and the cone of its point are compared with it."""
    if s.view is None:
        return
    for k in range(1, 9):
        z = tip + (s.bottom - tip) * k / 8 + 0.01
        r = s.r * k / 8 - 0.06
        for h in s.holes() if r > 0 else []:
            if s.view.covered(z, Point(h.real, h.imag).buffer(r)) > 0.01:
                raise ValueError(f"operation {s.op['id']}: the point of the drill would cut into the part, at height {z:.2f} of a hole that "
                                 f"is {2 * s.r:g} mm wide down to {s.bottom:g}; a flat floor needs an end mill")


def _groups(s, holes):
    """[(clear height, holes)]: as low as the material around the holes allows, and together only if the way between is free."""
    def height(*points):
        """Clear height for the tool at a hole, or on its way: straight, or both axes at one rate and then the longer one."""
        (x, y), (u, v) = [(p.real, p.imag) for p in (points[0], points[-1])]
        d = min(abs(u - x), abs(v - y))
        bend = (x + math.copysign(d, u - x), y + math.copysign(d, v - y))
        way = LineString([(x, y), bend, (u, v), (x, y)]).convex_hull if d else LineString([(x, y), (u, v)])
        shape = (Point(x, y) if len(points) == 1 else way).buffer(s.r + 0.5)
        return round(s.stock.height(shape, s.bottom) + AIR, 4)
    out = []
    for h in holes:
        clear = height(h)
        if out and height(out[-1][1][-1], h) <= max(out[-1][0], clear) + 0.01:
            out[-1] = (max(out[-1][0], clear), [*out[-1][1], h])
        else:
            out.append((clear, [h]))
    return out


def helix(path, centre, start, z, pitch):
    """Counter-clockwise turns about `centre` from the current height down to z, then one flat turn."""
    half = math.ceil(2 * (path.z - z) / pitch)
    z0, a, b = path.z, start, 2 * centre - start
    for k in range(half):
        path.seg(Seg(a, b, centre), z0 + (z - z0) * (k + 1) / half, path.plunge)
        a, b = b, a
    path.seg(Seg(a, b, centre))
    path.seg(Seg(b, a, centre))
    return a


def bore_mill(s, path):
    leave, flat = s.op.get("leave", {}), s.r - s.tool.get("corner_r", 0)
    r = s.op["dia"] / 2 - s.r - leave.get("wall", 0)
    if r < 0.01:
        raise ValueError(f"operation {s.op['id']}: a {s.tool['dia']} mm cutter cannot mill a {s.op['dia']} mm bore")
    bottom = s.bottom + leave.get("floor", 0)
    step = min(s.a.get("stepover", flat), 0.95 * flat)
    turns = 1 + max(0, math.ceil((r - 0.95 * flat) / step - 1e-9))
    for c in s.holes():
        if s.view is not None and bites(s, Point(c.real, c.imag).buffer(r), bottom):
            raise ValueError(f"operation {s.op['id']}: the cutter would cut into the part at the foot of the bore near X{c.real:.1f} Y{c.imag:.1f} "
                             "of its plane")
        for k in range(turns):                              # from the inside out, so that no core is left
            rk = r - (turns - 1 - k) * step
            top = s.stock.height(Point(c.real, c.imag).buffer(r + s.r), bottom) + 0.5
            path.down(c, top, top)
            path.line(c + rk)
            pitch = min(s.a.get("depth_of_cut", s.r), max(0.2, 2 * math.pi * rk * math.tan(math.radians(5))))
            end = helix(path, c, c + rk, bottom, pitch)
            path.seg(Seg(end, c, (end + c) / 2))            # away from the wall on a half circle, to the centre
        s.removed(bottom, Point(c.real, c.imag).buffer(r + s.r - 0.01))
