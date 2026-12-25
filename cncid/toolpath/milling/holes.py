"""Drilling, spot drilling, reaming and tapping cycles, and helical bore milling."""
import math

from shapely.geometry import Point
from shapely.ops import unary_union

from .curves import Seg
from .scene import AIR, between, way_is_free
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
            if s.view.covers(z, Point(h.real, h.imag).buffer(r)):
                raise ValueError(f"operation {s.op['id']}: the point of the drill would cut into the part, at height {z:.2f} of a hole that "
                                 f"is {2 * s.r:g} mm wide down to {s.bottom:g}; a flat floor needs an end mill")


def _groups(s, holes):
    """[(clear height, holes)]: as low as the material around the holes allows, and together only if the way between is free,
    for the drill and for its shank and holder."""
    def height(*lines):
        return round(s.stock.height(unary_union(lines).buffer(s.r + 0.5), s.bottom) + AIR, 4)
    out = []
    for h in holes:
        clear = height(Point(h.real, h.imag))
        if out:
            low, group = out[-1]
            p, q, both = (group[-1].real, group[-1].imag), (h.real, h.imag), max(low, clear)
            if height(*between(p, q)) <= both + 0.01 and way_is_free(s, p, q, both):
                out[-1] = (both, [*group, h])
                continue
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


def _drilled(s, c, wide, bottom):
    """Down to which height a bore that the plan calls drilled is really free at its full width; None if it is not."""
    if s.op.get("info", {}).get("drilled", 0) / 2 < wide - 0.02:
        return None
    free = s.stock.height(Point(c.real, c.imag).buffer(wide - 0.05), bottom)
    return max(free, s.op["top"]) if free < s.op["top"] + 0.1 else None


def _square_the_floor(s, path):
    """An end mill of just the size of the drilled hole: straight down, through the cone, and up again. It slides along the wall
    from the mouth on, so all of that goes at feed; its flutes or a slimmer neck have to reach up to the mouth."""
    for c in s.holes():
        if s.view is not None and bites(s, Point(c.real, c.imag).buffer(1e-3), s.bottom):
            raise ValueError(f"operation {s.op['id']}: the cutter would cut into the part at the foot of the bore near X{c.real:.1f} Y{c.imag:.1f} "
                             "of its plane")
        mouth = s.stock.height(Point(c.real, c.imag).buffer(s.r + 0.05), s.bottom) + 0.5
        path.down(c, s.bottom, mouth)
        path.line(z=mouth)
        s.removed(s.bottom, Point(c.real, c.imag).buffer(s.r - 0.01))


def bore_mill(s, path):
    leave, flat = s.op.get("leave", {}), s.r - s.tool.get("corner_r", 0)
    r = s.op["dia"] / 2 - s.r - leave.get("wall", 0)
    if abs(r) < 0.01 and all(_drilled(s, c, s.r, s.bottom) is not None for c in s.holes()):
        return _square_the_floor(s, path)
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
            top = clear = s.stock.height(Point(c.real, c.imag).buffer(r + s.r), bottom) + 0.5
            hole = _drilled(s, c, r + s.r, bottom)
            if hole is not None and r > 0.1 and hole + 1.0 < top:       # only the cone of the drill is left: down the middle, the last bit at feed
                top, clear = hole + 0.3, hole + 1.0
            path.down(c, top, clear)
            path.line(c + rk)
            pitch = min(s.a.get("depth_of_cut", s.r), max(0.2, 2 * math.pi * rk * math.tan(math.radians(5))))
            end = helix(path, c, c + rk, bottom, pitch)
            path.seg(Seg(end, c, (end + c) / 2))            # away from the wall on a half circle, to the centre
        s.removed(bottom, Point(c.real, c.imag).buffer(r + s.r - 0.01))
