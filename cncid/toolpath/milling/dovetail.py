"""Dovetails: walls that lean over a floor, cut with a cutter that is widest at its bottom.

`dia` of the cutter is measured where bottom and flank would meet if the corner was sharp; `corner_r` rounds that corner. So
that point runs along the foot of the wall: floor and flank are exact, and only the corner between them stays round.

Lengths along a wall count in the direction of climb milling, which has the wall on its right."""
import math
from types import SimpleNamespace

import shapely
from shapely.geometry import LineString, Polygon

from ...contracts import frames
from .scene import AIR
from .solid import thick
from .stock import BIG

TOUCH = 0.02        # how far the cutter may seem to go into the part: the mesh is no better
AWAY = 0.5          # how far off the finished wall the cutter comes back out when only one end is open


def dovetail(s, path):
    """Along every foot in lanes, the last one at the wall; in and out through the open ends, up and down only in the air."""
    if s.view is None:
        raise ValueError(f"operation {s.op['id']}: dovetail milling needs the solid of the part")
    walls = _walls(s)
    there = s.stock.above(s.bottom + 0.01).union(s.view.shadow(s.bottom + 0.01))
    solid = there.difference(s.view.shadow(s.bottom + 0.01).union(shapely.union_all([_strip(w, BIG) for w in walls])))
    keep_off = _keep_off(s)
    for w in walls:
        n = max(1, math.ceil(w.wide / s.a.get("stepover", s.r / 4) - 1e-6))
        lanes = [_lane(s, w, w.wide * k / n, there, solid, keep_off) for k in range(n)]
        if lanes[0] is None:
            raise ValueError(f"operation {s.op['id']}: a {s.tool['dia']:g} mm dovetail cutter does not fit between the walls at the foot of {w.fid}")
        last = lanes[0]
        stands = _in_the_way(s, last.at(last.a), last.at(last.b), solid)
        if not stands.is_empty:
            x, y = stands.representative_point().coords[0]
            raise ValueError(f"operation {s.op['id']}: a straight cutter has to clear the floor of {w.fid} first, also {s.r:g} mm past an end where stock "
                             f"stands; it has left material near X{x:.1f} Y{y:.1f} of the plane")
        if not (last.open[0] or last.open[1]):
            raise ValueError(f"operation {s.op['id']}: {w.fid} is closed at both ends, and a dovetail cutter cannot go down inside")
        short = max(last.a - w.a, w.b - last.b)
        if short > 0.05:
            s.warn(f"the last {short:.2f} mm of a leaning wall of {w.fid} stay uncut: a {s.tool['dia']:g} mm cutter does not get further into its closed end")
        off = _lane(s, w, AWAY, there, solid, keep_off)
        beside = None
        for lane in reversed(lanes):                                # the opposite wall may be in the way of those far off
            if lane is not None and (lane.open[0] or lane.open[1]):
                _cut(s, path, w, lane, beside, off if lane is last else None)
                beside = lane


def _walls(s):
    """The leaning walls, those in one line together: foot at p + u * x for x from a to b, material on the side of -1j * u."""
    out, tan, high = [], math.tan(math.radians(s.tool["angle"])), s.tool["flute_len"]
    for f in (s.features[i] for i in s.op["features"]):
        if abs(f["angle"] - s.tool["angle"]) > 0.1:
            raise ValueError(f"operation {s.op['id']}: the walls of {f['id']} lean by {f['angle']:g} degrees, the flank of the cutter by {s.tool['angle']:g}")
        tall = f.get("depth", s.top - s.bottom)
        if high < tall - 1e-3:
            raise ValueError(f"operation {s.op['id']}: the cone of the cutter is {high:g} mm high, too low for the {tall:g} mm of {f['id']}")
        for wall in f["info"]["walls"]:
            p, q = (frames.point(s.m, v) for v in wall["foot"])
            into = complex(*frames.vector(s.m, wall["into"])[:2])
            p, q, z0, z1 = complex(*p[:2]), complex(*q[:2]), *sorted((p[2], q[2]))
            if z0 < s.bottom - 0.01 or z1 > s.bottom + 0.01 or abs(q - p) < 1e-3:
                raise ValueError(f"operation {s.op['id']}: a foot of {f['id']} does not lie on the floor of the operation")
            u = (q - p) / abs(q - p)
            u = -u if (u.conjugate() * into).imag > 0 else u            # `into` on the right
            if abs((u.conjugate() * into).real) > 1e-3 * abs(into):
                raise ValueError(f"operation {s.op['id']}: a wall of {f['id']} does not lean square to its foot")
            new = SimpleNamespace(fid=f["id"], p=p, u=u, wide=tall / tan)
            new.a, new.b = sorted(((v - p) * u.conjugate()).real for v in (p, q))
            for old in out:
                if abs(old.u - u) < 1e-4 and abs(((p - old.p) * u.conjugate()).imag) < 1e-2:
                    shift = ((p - old.p) * u.conjugate()).real
                    old.a, old.b = min(old.a, new.a + shift), max(old.b, new.b + shift)
                    break
            else:
                out.append(new)
    return out


def _strip(w, far):
    """What lies under the wall, and under the stock that stands beyond its ends: only a dovetail cutter gets there."""
    q = [w.p + w.u * complex(x, y) for x, y in ((-far, -far), (far, -far), (far, w.wide + 0.5), (-far, w.wide + 0.5))]
    return Polygon([(v.real, v.imag) for v in q])


def _in_the_way(s, p, q, solid):
    """What stands in the way from p to q although a straight cutter could have taken it."""
    return thick(solid.intersection(LineString([(p.real, p.imag), (q.real, q.imag)]).buffer(s.r)), s.r / 4)


def _keep_off(s):
    """[(radius, lines)]: sections of the part at all heights of the cutter's cone, and its radius there. The cutter comes from
    the air, so it is outside the part as long as it crosses none of them."""
    a, c, high = math.radians(s.tool["angle"]), s.tool.get("corner_r", 0), s.tool["flute_len"]
    steps = [high * k / 24 for k in range(1, 24)] + [c / 2, c]
    steps += [z - s.bottom + d for z in s.view.levels(s.bottom, s.bottom + high) for d in (-0.01, 0.01)]    # where a face begins or ends
    out = []
    for h in sorted({0.01, high - 0.01, *(h for h in steps if 0.01 < h < high)}):
        r = s.r - h / math.tan(a)
        if h < c * (1 + math.cos(a)):
            r = min(r, s.r - c / math.tan(a / 2) + math.sqrt(max(0, c * c - (c - h) ** 2)))
        if r > TOUCH:
            out.append((r - TOUCH, s.view.section(s.bottom + h)))
    return out


def _lane(s, w, off, there, solid, keep_off):
    """The way of the cutter's centre when its edge runs at `off` from the foot: from a to b, and which of these ends lies in the
    air. An end is closed where the part ends the way, or stock that no other cutter has cleared. None: it cuts into the part."""
    x0, y0, x1, y1 = there.bounds
    far = abs(complex(x1 - x0, y1 - y0)) + 4 * s.r
    at = w.p + 1j * w.u * (s.r + off)
    place = lambda x: at + w.u * x
    line = LineString([(place(x).real, place(x).imag) for x in (w.a - far, w.b + far)])
    bans = [shapely.union_all(shapely.buffer(near, r)) for r, lines in keep_off if len(near := lines[shapely.dwithin(lines, line, r)])]
    along = lambda g: sorted((x[0], x[1]) for g in getattr(g, "geoms", [g]) if g.length > 1e-6 and g.geom_type == "LineString" for x in [sorted(
        ((complex(*q) - at) * w.u.conjugate()).real for q in g.coords)[::len(g.coords) - 1]])
    middle = (w.a + w.b) / 2
    free = next(((a, b) for a, b in along(line.difference(shapely.union_all(bans))) if a < middle < b), None)
    if free is None:
        return None
    air = [(max(a, free[0]), min(b, free[1])) for a, b in along(line.difference(there.buffer(s.r + AIR))) if b > free[0] and a < free[1]]
    before, after = [b for a, b in air if b < w.a][-1:], [a for a, b in air if a > w.b][:1]
    before, after = ([x for x in xs if _in_the_way(s, place(end), place(x), solid).is_empty] for xs, end in ((before, w.a), (after, w.b)))
    return SimpleNamespace(at=place, open=(bool(before), bool(after)), a=before[0] if before else max(w.a, free[0]),
                           b=after[0] if after else min(w.b, free[1]))


def _cut(s, path, w, lane, beside, off):
    """One lane, climbing. With one open end the cutter goes in or out beside it: in where the lane before has cleared the way, out
    a little off the wall."""
    z = s.bottom
    if all(lane.open):
        ways = [lane.at(lane.a), lane.at(lane.b)]
    else:
        end = 1 if lane.open[1] else 0                              # climbing, it comes out there; or it goes in there
        other = beside if end else off
        if other is None or not other.open[end]:
            other = lane
        turn = max(lane.a, other.a) if end else min(lane.b, other.b)
        ways = [lane.at(lane.b), lane.at(lane.a), lane.at(turn), other.at(turn), other.at(other.b)][::-1] if end else [
            lane.at(lane.a), lane.at(lane.b), lane.at(turn), other.at(turn), other.at(other.a)]
    path.down(ways[0], z, z)
    for p in ways[1:]:
        path.line(p)
