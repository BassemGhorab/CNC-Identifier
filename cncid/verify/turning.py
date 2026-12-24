"""Turning in the half-plane (radius, z), PART frame: the insert is a polygon, the material is a polygon, both exact.

Curves become chords that stay within CHORD of the true curve.
"""
import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import MultiPoint, Polygon

CHORD = 0.0002
INSERTS = {"turn_od", "turn_id"}
GROOVERS = {"groove_od", "groove_id", "cutoff"}


@dataclass
class Insert:
    body: Polygon           # cutting insert around the programmed point (0, 0), setup frame
    front: Polygon          # the part that is meant to cut: nose and main edge (for a grooving insert all of it)
    holder: Polygon         # what certainly stands behind the insert: the same wedge carried on
    inside: bool
    min_bore: float
    bars: list              # boring bar, shank and sleeve behind an inside tool, as rectangles; [] if unknown


def circle(x, z, r):
    if r < 1e-6:
        return [(x, z)]
    n = math.ceil(math.pi / math.acos(1 - min(CHORD, r / 2) / r)) + 1
    return [(x + r * math.cos(a), z + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 4 * math.ceil(n / 4) + 1)[:-1]]


def _bars(t):
    """An inside tool reaches min_bore / 2 to one side of the middle of its bar."""
    if not {"min_bore", "shank_dia", "stickout"} <= set(t) or not t["kind"].endswith("_id"):
        return []
    r, off, stick = t["shank_dia"] / 2, t["min_bore"] / 2, t["stickout"]
    side = -(t["tip"][1] or -1)
    rect = lambda x0, x1, z0, z1: Polygon([(x0, z0 * side), (x1, z0 * side), (x1, z1 * side), (x0, z1 * side)])
    if t["kind"] == "turn_id" and r < off:
        out, reach = [rect(-off - r, r - off, 1.0, stick)], stick
    else:                                                           # a head that fits min_bore, then a thicker shank
        reach = min(stick, t.get("info", {}).get("reach", stick))
        out = [rect(-2 * off + 0.1, -t.get("max_depth", 0.1), t.get("width", 1.0), reach)]
        out += [rect(-off - r, r - off, reach, stick)] if stick > reach else []
    return out + [rect(-off - r - 8, r + 8 - off, stick, stick + 40)]


def dogleg(a, b):
    """Way points of a rapid whose axes all run at the same rate until each is done; None if that is the straight line."""
    a, d = np.array(a, float), np.array(b, float) - a
    steps = sorted({round(float(v), 6) for v in abs(d) if v > 1e-6})
    return [a, *(a + np.sign(d) * np.minimum(abs(d), k) for k in steps)] if len(steps) > 1 else None


def insert(t):
    """The Insert of a tool record; raises ValueError when it cannot be simulated."""
    kind = t["kind"]
    need = ["nose_r", "tip"] + (["insert_angle", "lead_angle", "edge_len"] if kind in INSERTS else ["width", "max_depth"])
    missing = [k for k in need if k not in t]
    if kind not in INSERTS | GROOVERS or missing:
        raise ValueError(f"tool T{t['t']} ({kind}) cannot be simulated in turning"
                         + (f": it has no {', '.join(missing)}" if missing and kind in INSERTS | GROOVERS else ""))
    r, (tx, tz) = t["nose_r"], t["tip"]
    inside = kind.endswith("_id")
    if tx != (1 if inside else -1):
        raise ValueError(f"tool T{t['t']}: tip {t['tip']} does not point at the surface a {kind} tool cuts")
    if kind in GROOVERS:
        w, deep = t["width"], t["max_depth"]
        if 2 * r > w + 1e-9 or tz == 0:
            raise ValueError(f"tool T{t['t']}: impossible nose radius or tip")
        x, z = -tx, -tz                                             # the body lies on this side of the corner
        body = MultiPoint([*circle(r * x, r * z, r), *circle(r * x, (w - r) * z, r), (deep * x, 0), (deep * x, w * z)]).convex_hull
        far, rub = (deep + 20) * x, 0.04 * z                        # the holder may not even rub on the walls of the groove
        holder = Polygon([(deep * x, -rub), (far, -rub), (far, w * z + rub), (deep * x, w * z + rub)])
        return Insert(body, body, holder, inside, t.get("min_bore", 0), _bars(t))
    k, e, size = math.radians(t["lead_angle"]), math.radians(t["insert_angle"]), t["edge_len"]
    side = tz or -1
    way = lambda a: np.array([-tx * math.sin(a), side * math.cos(a)])
    e1, e2, c = way(k), way(k + e), np.array([-r * tx, -r * tz], float)
    # the two straight edges touch the nose circle; their outward normals point away from the other edge
    n1, n2 = (n * -math.copysign(1, n @ o) for n, o in ((np.array([-e1[1], e1[0]]), e2), (np.array([-e2[1], e2[0]]), e1)))
    wedge = lambda a, b: [c + r * n1 + a * e1, c + r * n1 + b * e1, c + r * n2 + a * e2, c + r * n2 + b * e2]
    front = MultiPoint([*circle(*c, r), c + r * n1 + size * e1, c + 1e-3 * e2]).convex_hull
    body = MultiPoint([*circle(*c, r), *wedge(0, size), c + size * (e1 + e2)]).convex_hull
    return Insert(body, front, MultiPoint(wedge(size, 2.5 * size)).convex_hull, inside, t.get("min_bore", 0), _bars(t))


def path(a, b, centre=None, ccw=None):
    """Points (x, z) along a move, without the first. An arc is seen from +Y, where Z points right and X up."""
    if centre is None:
        return [b]
    (xa, za), (xb, zb), (xc, zc) = a, b, centre
    ra, rb = math.hypot(xa - xc, za - zc), math.hypot(xb - xc, zb - zc)
    a0, turn = math.atan2(xa - xc, za - zc), math.atan2(xb - xc, zb - zc) - math.atan2(xa - xc, za - zc)
    turn = turn % (2 * math.pi) if ccw else -(-turn % (2 * math.pi))
    if abs(turn) < 1e-9 or math.dist(a, b) < 1e-6:
        turn = 2 * math.pi if ccw else -2 * math.pi
    n = max(1, math.ceil(abs(turn) / (2 * math.acos(1 - min(CHORD / max(ra, 1e-9), 1)))))
    out = []
    for i in range(1, n + 1):
        r = ra + (rb - ra) * i / n
        out.append((xc + r * math.sin(a0 + turn * i / n), zc + r * math.cos(a0 + turn * i / n)))
    return out[:-1] + [b]


def swept(shape, a, b):
    """The area a convex polygon covers from a to b."""
    p = shapely.get_coordinates(shape)
    return shapely.MultiPoint(np.vstack([p + a, p + b])).convex_hull


def clean(m):
    """Without the hair-thin slivers the chords leave; corners stay sharp."""
    return m.buffer(-4e-4, join_style="mitre").buffer(4e-4, join_style="mitre")


def distance(material, pts):
    """Signed distance from (radius, z) to the edge of the material, positive inside; the axis is not an edge."""
    whole = shapely.union_all([material, affinity.scale(material, -1, 1, origin=(0, 0))], grid_size=0)
    if whole.is_empty:
        return np.full(len(pts), -np.inf)
    shapely.prepare(whole)
    q = shapely.points(pts)
    d = shapely.distance(whole.boundary, q)
    return np.where(shapely.contains(whole, q), d, -d)


def depth(area, floor=0.01):
    """Half thickness of an overlap, 0 if it is no thicker than 2 * floor."""
    if area.is_empty or area.buffer(-floor).is_empty:
        return 0.0
    lo, hi = floor, 100.0
    while hi - lo > 0.01 * hi:
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if area.buffer(-mid).is_empty else (mid, hi)
    return lo
