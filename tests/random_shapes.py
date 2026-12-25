"""Families f to i of tests/random_parts.py: shapes that people draw by hand and that a, b, c, d and e do not hold.

f  turned outlines with arcs: knobs, handles, balls, rollers, valve plugs, bullets, spools, free chains; flats, slots, cross holes
g  milled shapes: links, stars, cams and triangles, T, I, Z and horn sections, long jaws, wedges, window plates, saddles
h  mill-turn: a small round part on a milled flange, spiders, polygons, rims with scallops, windows and kidney slots, eccentrics
i  mixtures of two or three of these

The rules at the top of random_parts.py hold here too. In place of sizes that are right by construction, most drawings are
free, and the finished part is measured: `inspect` asks for every surface point whether a tool of real width with its holder
gets there, and `turnable` asks the same of a turned outline with a 35 degree insert or a grooving blade.
"""
import math

import random_parts as rp
from random_parts import (CLEARANCE, DOWELS, RADII, STD, TAN59, TAP_DRILLS, Body, Contour, Frame, Miss, Reject, Site, _ring, add, arc_points, axial_holes,
                          box, broken, clear_of, cross, cut, cutter, dot, drill, drilled, edge, explore, foot, fuse, holder_radius, holes, milled_on_turned,
                          neg, notes_of, pocket, prism, radial_frame, rounded, turned, up_prism, with_inside)
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCP.GC import GC_MakeArcOfCircle, GC_MakeSegment
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_EDGE

UP, X, Y = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
DOWN = neg(UP)
OPTIONS = {
    "f": """knob|handle|ball|ball stud|roller|valve plug|bullet|spool|free outline|dome|ogive|hollow|bulge|curved blend|sloped waist|half-round groove|
        dished end|through bore|blind drilled bore|flats on a ball|slot in a ball|cross hole in a ball|two flats|hex|cross hole|chamfer|fillet|large radius""",
    "g": """link|tapered outline|star|cam|round triangle|section T|section I|section Z|section horn|jaw|wedge|window plate|saddle|narrow slot|slot in the edge|
        holes along the length|V groove|crossed V grooves|crossed grooves|triangular window|kidney slot|spot face|hole in angled face|large outer radius|
        rounded edges|tapered pocket|raised hub|half-round seat|big step|closed pocket|through hole|counterbore""",
    "h": """hub on a flange|two-bolt flange|three-bolt flange|square flange|polygon flange|spider|cam flange|rim disc|scallops|rim slots|kidney slot|windows|
        eccentric boss|eccentric hole|hub cone|round bead|tilted hole from a cone|spot face|ear holes|through bore|radial holes into the bore|two flats|hub back""",
    "i": """hub on a plate|section with an outline|turned with milled ends|disc with everything|domed hub|waisted hub|kidney slot|narrow slot|V groove|
        triangular window|scallops|tilted hole from a cone|spot face|star|link|cam|dome|hollow|two flats|cross hole|polygon flange""",
}
OPTIONS = {k: tuple(" ".join(s.split()) for s in v.split("|")) for k, v in OPTIONS.items()}


# ------------------------------------------------------------------------------------------------------------ shapes

def polar(r, deg):
    return (r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)))


def face_of(segments, to3d):
    """A planar face from segments (start, end) or (start, middle, end) of an arc."""
    w = BRepBuilderAPI_MakeWire()
    for s in segments:
        p = [gp_Pnt(*to3d(*q)) for q in s]
        w.Add(BRepBuilderAPI_MakeEdge((GC_MakeSegment if len(p) == 2 else GC_MakeArcOfCircle)(*p).Value()).Edge())
    if not w.IsDone():
        raise Reject("an outline does not close")
    return BRepBuilderAPI_MakeFace(w.Wire()).Face()


def plate_of(segments, z0, z1):
    return BRepPrimAPI_MakePrism(face_of(segments, lambda x, y: (x, y, z0)), gp_Vec(0, 0, z1 - z0)).Shape()


def spun(contour):
    """The solid of a Contour, arcs included."""
    n, segs = len(contour.points), []
    for i, (a, b, m) in enumerate(contour.corners):
        if m:
            segs.append((a, m, b))
        elif math.dist(a, b) > 1e-7:
            segs.append((a, b))
        p, q = contour.points[i], contour.corners[(i + 1) % n][0]
        if len(p) > 2 and p[2] == "a":
            segs.append((b, p[3:5], q))
        elif math.dist(b, q) > 1e-7:
            segs.append((b, q))
    f = face_of(segs, lambda r, z: (r, 0.0, z))
    return BRepPrimAPI_MakeRevol(f, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))).Shape()


def common(a, b):
    return BRepAlgoAPI_Common(a, b).Shape()


def convex_hull(circles):
    """Outline round circles (x, y, r): arcs joined by their common tangents."""
    steps = 1440
    best = [max(range(len(circles)), key=lambda i: circles[i][0] * math.cos(t) + circles[i][1] * math.sin(t) + circles[i][2])
            for t in (2 * math.pi * k / steps for k in range(steps))]
    turns = []                                              # (angle of the common normal, from circle, to circle)
    for k in range(steps):
        i, j = best[k - 1], best[k]
        if i != j:
            a, b, t = circles[i], circles[j], 2 * math.pi * k / steps
            base = math.atan2(a[1] - b[1], a[0] - b[0])
            half = math.acos(max(-1, min(1, (b[2] - a[2]) / math.dist(a[:2], b[:2]))))
            turns.append((min((base + half, base - half), key=lambda q: abs(math.remainder(q - t, 2 * math.pi))) % (2 * math.pi), i, j))
    if len(turns) < 2:
        raise Reject("one circle swallows the others")
    at = lambda i, t: (circles[i][0] + circles[i][2] * math.cos(t), circles[i][1] + circles[i][2] * math.sin(t))
    turns.sort()
    segs = []
    for (t0, _, j), (t1, i, k) in zip(turns, turns[1:] + turns[:1]):
        t1 += 2 * math.pi if t1 < t0 else 0
        if i != j or (t1 - t0) * circles[i][2] < 1:
            raise Reject("a circle hardly touches the outline")
        segs += [(at(i, t0), at(i, (t0 + t1) / 2), at(i, t1)), (at(i, t1), at(k, t1))]
    return segs


def star_points(n, outer, inner, r_out, r_in, width=None, turn=0.0):
    """Polygon with n points; with `width` they are arms of that width, else sharp-flanked rays."""
    out = []
    for i in range(n):
        a = turn + 360 * i / n
        if width:
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            out += [(outer * c + s * width / 2, outer * s - c * width / 2, "r", r_out), (outer * c - s * width / 2, outer * s + c * width / 2, "r", r_out)]
        else:
            out.append(polar(outer, a) + ("r", r_out))
        out.append(polar(inner, a + 180 / n) + ("r", r_in))
    return out


def upright_fillets(tool, r):
    """Round every upright edge of a cutting tool."""
    m, seen = BRepFilletAPI_MakeFillet(tool), set()
    for e in explore(tool, TopAbs_EDGE):
        e = rp.as_edge(e)
        c = BRepAdaptor_Curve(e)
        a, b = c.Value(c.FirstParameter()), c.Value(c.LastParameter())
        if math.hypot(a.X() - b.X(), a.Y() - b.Y()) < 1e-6 and abs(a.Z() - b.Z()) > 1e-3 and e.TShape() not in seen:
            seen.add(e.TShape())
            m.Add(r, e)
    m.Build()
    if not m.IsDone():
        raise Miss("the corners do not take this radius")
    return m.Shape()


def round_edges(shape, z, r):
    """A radius along the outline of a prism at height z."""
    m, seen = BRepFilletAPI_MakeFillet(shape), set()
    for e in explore(shape, TopAbs_EDGE):
        e = rp.as_edge(e)
        c = BRepAdaptor_Curve(e)
        if e.TShape() not in seen and all(abs(c.Value(t).Z() - z) < 1e-6 for t in (c.FirstParameter(), (c.FirstParameter() + c.LastParameter()) / 2, c.LastParameter())):
            seen.add(e.TShape())
            m.Add(r, e)
    m.Build()
    if not m.IsDone():
        raise Reject("the outline does not take this radius")
    return m.Shape()


def sector(r0, r1, a0, a1, z0, z1):
    """A piece of a ring."""
    m = (a0 + a1) / 2
    return plate_of([(polar(r0, a0), polar(r1, a0)), (polar(r1, a0), polar(r1, m), polar(r1, a1)), (polar(r1, a1), polar(r0, a1)), (polar(r0, a1), polar(r0, m), polar(r0, a0))], z0, z1)


def kidney(r, w, a0, a1, z0, z1):
    """A curved slot of width w on the radius r, with round ends."""
    m, end = (a0 + a1) / 2, lambda a, s: tuple(p + s * w / 2 * q for p, q in zip(polar(r, a), polar(1, a + 90)))
    lo, hi = r - w / 2, r + w / 2
    return plate_of([(polar(hi, a0), polar(hi, m), polar(hi, a1)), (polar(hi, a1), end(a1, 1), polar(lo, a1)), (polar(lo, a1), polar(lo, m), polar(lo, a0)),
                     (polar(lo, a0), end(a0, -1), polar(hi, a0))], z0, z1)


# --------------------------------------------------------------------------------------------- turned outlines with arcs

class Pen:
    """Draws the outside of a turned part from the front to the back: a list of Contour points."""

    def __init__(self, r, corner=()):
        self.pts, self.r, self.z, self.notes = [(r, 0.0, *corner)], r, 0.0, []

    def to(self, r, length, corner=()):
        """A straight line; `corner` is for its far end."""
        self.r, self.z = r, self.z - length
        self.pts.append((r, self.z, *corner))

    def arc(self, r, length, bulge=None, centre=None):
        """An arc to radius r, `length` further back; `bulge` is its rise outwards over the chord (inwards when negative)."""
        p, q = (self.r, self.z), (r, self.z - length)
        if bulge is None:                                   # round a centre on or off the axis, on the outer side
            k = math.dist(p, centre)
            a, b = math.atan2(p[1] - centre[1], p[0] - centre[0]), math.atan2(q[1] - centre[1], q[0] - centre[0])
            m = (centre[0] + k * math.cos((a + b) / 2), centre[1] + k * math.sin((a + b) / 2))
        else:
            c = math.dist(p, q)
            n = (-(q[1] - p[1]) / c, (q[0] - p[0]) / c)
            m = ((p[0] + q[0]) / 2 + bulge * n[0], (p[1] + q[1]) / 2 + bulge * n[1])
        if len(self.pts[-1]) > 2:
            raise Miss("a corner beside an arc")
        self.pts[-1] = p + ("a", *m)
        self.r, self.z = r, q[1]
        self.pts.append(q)

    def note(self, *names):
        self.notes += names


def _blocked(p, d, segs, far):
    """Does the ray p + t d, 0 < t < far, cross one of the segments?"""
    for (ax, ay), (bx, by) in segs:
        ex, ey = bx - ax, by - ay
        k = d[0] * ey - d[1] * ex
        if abs(k) < 1e-12:
            continue
        wx, wy = ax - p[0], ay - p[1]
        t, u = (wx * ey - wy * ex) / k, (wx * d[1] - wy * d[0]) / k
        if 1e-6 < t < far and -1e-9 <= u <= 1 + 1e-9:
            return True
    return False


def turnable(contour, outside, flange=None):
    """Raise Miss unless a neutral 35 degree insert or a blade 2 to 4 mm wide reaches every place of the outer outline.
    `flange` = (radius, front, back) of something wider that turns with the part."""
    line = contour.line(0, outside - 1)[::2]
    segs = list(zip(line, line[1:]))
    if flange:
        R, a, b = flange
        segs += [((0.0, a), (R, a)), ((R, a), (R, b)), ((R, b), (0.0, b))]
    ray = lambda p, deg: (math.cos(math.radians(deg)), math.sin(math.radians(deg)))     # 0 = radially outwards, 90 = to the front
    for p, q in zip(line, line[1:]):
        k = math.dist(p, q)
        if k < 1e-6:
            continue
        n = (-(q[1] - p[1]) / k, (q[0] - p[0]) / k)
        m = ((p[0] + q[0]) / 2 + 0.05 * n[0], (p[1] + q[1]) / 2 + 0.05 * n[1])
        if m[0] < 0.3 or flange and m[0] < flange[0] and flange[2] - 0.1 < m[1] < flange[1] + 0.1:
            continue
        ok = False
        for tilt in (0, 30, -30, 60, -60, 75, -75):         # the insert, 16 mm long, and behind it its holder
            if not any(_blocked(m, ray(m, tilt + s), segs, 16) for s in (-17.5, 17.5)) and not _blocked(m, ray(m, tilt), segs, 500):
                ok = True
                break
        for w in (2, 3, 4) if not ok else ():
            for deg in (0, 90, -90):
                d = ray(m, deg)
                across_ = (-d[1] * w, d[0] * w)             # the place m may lie anywhere along the blade's edge
                for g in (0, 0.25, 0.5, 0.75, 1):
                    if not any(_blocked((m[0] + across_[0] * (f - g), m[1] + across_[1] * (f - g)), d, segs, 500) for f in (0, 0.5, 1)):
                        ok = True
        if not ok:
            raise Miss("a hollow that no insert reaches")


def close(rng, pen, choice):
    """Contour of a pen's outside with an inside (see with_inside), checked for reach."""
    length = -pen.z
    if choice == "solid" or pen.pts[0][0] < 1e-9:
        ends = [(0.0, pen.z)] if pen.r > 1e-9 else []
        inner = ends + ([(0.0, 0.0)] if pen.pts[0][0] > 1e-9 else [])
        if choice == "tapped":                              # a drilled hole from the back only
            cone, _ = drilled(rng, pen.r - broken(pen.pts[-1]), min(length - 4, 40), pen.notes)
            inner = [(p[0], pen.z + p[1], *p[2:]) for p in cone] + ([(0.0, 0.0)] if pen.pts[0][0] > 1e-9 else [])
        c = Contour(pen.pts + inner)
        if choice == "tapped":
            k = len(pen.pts)
            if not clear_of(c.line(0, k - 1), [p for p in c.line(k, k + len(cone) - 1) if p[1] > pen.z + 0.6], 2.5):
                raise Miss("wall under 2 mm")
    else:
        c = with_inside(rng, pen.pts, length, pen.notes, choice)
    turnable(c, len(pen.pts))
    return c


def cap(r0, r, h):
    """Middle of the arc round a centre on the axis that runs from (r0, 0) to (r, -h)."""
    zc = (r0 ** 2 - r ** 2 - h ** 2) / (2 * h)
    return (0.0, zc)


def nose(rng, pen_r, kind=None):
    """A pen that has drawn a dome, half ball, ogive or flat front of radius pen_r."""
    kind = kind or rng.choice(("dome", "half ball", "ogive", "flat", "dished"))
    if kind in ("dome", "half ball"):
        r0 = rng.choice((0.0, 0.0, 0.25, 0.4)) * pen_r
        h = pen_r if kind == "half ball" and r0 == 0 else round(rng.uniform(0.15, 0.7) * pen_r, 1)
        p = Pen(r0)
        p.arc(pen_r, h, centre=cap(r0, pen_r, h))
        p.note("dome")
    elif kind == "ogive":
        r0, h = round(rng.uniform(0.1, 0.45) * pen_r, 1), round(rng.uniform(0.9, 2.2) * pen_r, 1)
        big = (h ** 2 + (pen_r - r0) ** 2) / (2 * (pen_r - r0))
        p = Pen(r0)
        p.arc(pen_r, h, centre=(pen_r - big, -h))
        p.note("ogive")
    elif kind == "dished":
        r0, h = 0.0, 0.0
        p = Pen(round(0.75 * pen_r, 1))                     # the hollow is cut into the inside by close_dish
        p.to(pen_r, 0.0, notes_of(edge(rng, 0.1 * pen_r), p.notes))
    else:
        p = Pen(pen_r, ("r", round(rng.uniform(0.1, 0.4) * pen_r, 1)) if rng.random() < 0.4 else notes_of(edge(rng, 0.2 * pen_r), []))
    return p


def move(rng, p, kinds, low, high):
    """One more stretch of outline, of a random kind, between the radii low and high."""
    kind, r = rng.choice(kinds), p.r
    if kind == "cylinder":
        p.to(r, round(rng.uniform(0.3, 1.5) * r + 3))
    elif kind == "cone":
        r1 = round(rng.uniform(low, high), 1)
        if abs(r1 - r) < 1.5:
            raise Miss("a cone without slope")
        p.to(r1, round(abs(r1 - r) / math.tan(math.radians(rng.choice((10, 15, 20, 30, 45, 60)))), 1))
        p.note("sloped waist")
    elif kind == "hollow":                                  # an arc bent inwards
        w = round(rng.uniform(0.6, 3.0) * r + 4)
        r1 = r if rng.random() < 0.5 else round(rng.uniform(max(low, 0.7 * r), min(high, 1.3 * r)), 1)
        p.arc(r1, w, bulge=-round(rng.uniform(0.06, 0.3) * w, 2))
        lowest = min(q[0] for q in arc_points(p.pts[-2][:2], p.pts[-2][3:5], p.pts[-1][:2]))
        if lowest < low * 0.8 or r - lowest > 15:
            raise Miss("the hollow is too deep")
        p.note("hollow")
    elif kind == "bulge":
        w = round(rng.uniform(0.6, 2.5) * r + 4)
        p.arc(r, w, bulge=round(min(rng.uniform(0.04, 0.3) * w, high * 1.1 - r + 1), 2))
        if p.pts[-2][3] < r + 0.5:
            raise Miss("the bulge is too flat")
        p.note("bulge")
    elif kind == "blend":                                   # a quarter of an arc, hollow or round, to another radius
        r1 = round(rng.uniform(low, high), 1)
        d = abs(r1 - r)
        if not 2 <= d <= 20:
            raise Miss("the blend is too small or too high")
        w = round(d * rng.uniform(0.8, 2.5), 1)
        p.arc(r1, w, bulge=rng.choice((-1, 1)) * round(0.18 * math.hypot(d, w), 2))
        p.note("curved blend")
    elif kind == "step":
        r1 = round(rng.uniform(low, high), 1)
        d = abs(r1 - r)
        if not 1 <= d <= 15:
            raise Miss("the shoulder is too small or too high")
        if len(p.pts) > 1 and p.pts[-2][2:3] == ("a",):
            p.to(r1, 0.0)
            return
        big = notes_of(edge(rng, 0.3 * d, 2), p.notes)
        small = ("r", round(rng.uniform(0.2, 0.6) * d, 1)) if d > 3 and rng.random() < 0.5 else ()
        if small:
            p.note("fillet")
        q = p.pts[-1]
        room = math.dist(q[:2], p.pts[-2][:2]) if len(p.pts) > 1 else 0
        if (big if r > r1 else small) and room < 3 * (big if r > r1 else small)[1]:
            big = small = ()
        p.pts[-1] = q[:2] + (big if r > r1 else small)
        p.to(r1, 0.0, small if r > r1 else big)
        size = broken(p.pts[-1])
        p.to(r1, round(rng.uniform(0.3, 1.2) * r1 + 3 * size + 3))
    elif kind == "groove":
        w = rng.choice((4, 5, 6, 8))
        p.to(r, rng.choice((3, 4, 6)))
        p.arc(r, w, bulge=-round(rng.uniform(0.25, 0.48) * w, 2))
        p.to(r, rng.choice((3, 4, 6)))
        p.note("half-round groove")


def curvy(rng, kind=None, scale=1.0):
    """(contour, kind, options): a turned part with hardly any cylinder."""
    kind = kind or rng.choice(("knob", "handle", "ball", "ball stud", "roller", "valve plug", "bullet", "spool", "free outline", "free outline"))
    for _ in range(40):
        try:
            c, notes, ball = _curvy(rng, kind, scale)
            if -min(q[1] for q in c.points) > 10 * 2 * max(q[0] for q in c.points):
                raise Miss("too long for its diameter")
            return c, [kind, *notes], ball
        except Miss as e:
            why = str(e)
    raise Reject(f"no {kind}: {why}")


def _curvy(rng, kind, scale):
    R = rng.choice((10, 12.5, 15, 16, 18, 20, 22.5, 25, 30, 35, 40)) * scale
    ball = None
    inside = "solid"
    if kind == "knob":
        p = nose(rng, R, rng.choice(("dome", "dome", "flat")))
        if rng.random() < 0.5 and len(p.pts[-1]) == 2:
            t = round(rng.uniform(0.1, 0.25) * R + 1, 1)
            p.arc(R, t * 2, bulge=round(rng.uniform(0.3, 0.8) * t, 2))
            p.note("bulge")
        else:
            p.to(R, rng.choice((3, 4, 5, 6)) + broken(p.pts[-1]) * 1.5)
        rn = round(rng.uniform(0.4, 0.65) * R, 1)
        if rng.random() < 0.5:
            p.to(rn, round((R - rn) * math.tan(math.radians(rng.choice((15, 20, 30, 45)))), 1))
            p.note("sloped waist")
        else:
            p.arc(rn, round((R - rn) * rng.uniform(0.5, 1.2), 1), bulge=-round(0.15 * (R - rn), 2))
            p.note("curved blend")
        p.to(rn, round(rng.uniform(0.2, 0.8) * R + 2, 1))
        rb = round(rng.uniform(1.15, 1.6) * rn, 1)
        if rng.random() < 0.8:
            move_to = round((rb - rn) * rng.uniform(0.8, 1.6), 1)
            p.to(rb, move_to) if rng.random() < 0.5 else p.arc(rb, move_to, bulge=-round(0.12 * math.hypot(rb - rn, move_to), 2))
            p.to(rb, rng.choice((3, 4, 5, 8)))
        inside = "tapped"
    elif kind == "handle":
        p = nose(rng, 0.8 * R, "half ball")
        r = p.r
        for _ in range(rng.choice((1, 2, 2))):
            move(rng, p, ("hollow", "hollow", "bulge", "cone"), 0.45 * R, R)
        if rng.random() < 0.6:
            p.to(R, 0.0) if p.r < R - 1 else None
            p.to(p.r, rng.choice((4, 5, 6, 8)))
        if rng.random() < 0.5:
            rs = round(0.45 * r, 1)
            p.to(rs, 0.0)
            p.to(rs, round(rng.uniform(1.5, 3.5) * rs), notes_of(("c", 1), p.notes))
        else:
            inside = "tapped"
    elif kind == "ball":
        rb = round(rng.uniform(0.2, 0.6) * R, 0)
        through = rng.random() < 0.7
        rf = round(rng.uniform(rb + 2.6, max(rb + 2.7, 0.75 * R)), 1) if through else round(rng.uniform(0.2, 0.6) * R, 1)
        if rf > 0.85 * R:
            raise Miss("the ball is too small for its bore")
        h = math.sqrt(R * R - rf * rf)
        p = Pen(rf)
        p.arc(rf, 2 * h, bulge=R - rf)
        p.note("dome")
        ball = (R, -h)
        inside = "through" if through else rng.choice(("solid", "tapped"))
    elif kind == "ball stud":
        rf, rn = round(rng.uniform(0.1, 0.5) * R, 1), round(rng.uniform(0.45, 0.7) * R, 1)
        h, h2 = math.sqrt(R * R - rf * rf), math.sqrt(R * R - rn * rn)
        p = Pen(rf)
        p.arc(rn, h + h2, centre=(0.0, -h)) if rf != rn else None
        # the middle must lie on the ball's outer side
        a, b = math.atan2(h, rf), math.atan2(-h2, rn)
        p.pts[0] = (rf, 0.0, "a", R * math.cos((a + b) / 2), -h + R * math.sin((a + b) / 2))
        p.note("dome")
        ball = (R, -h)
        p.to(rn, round(rng.uniform(0.2, 0.8) * R + 1, 1))
        rc = round(rng.uniform(1.3, 1.9) * rn, 1)
        p.to(rc, round((rc - rn) * rng.uniform(0, 1.5), 1))
        p.to(rc, round(rng.uniform(0.4, 1.0) * R + 6), notes_of(("c", 1), p.notes))
        p.to(rn, 0.0)
        p.to(rn, round(rng.uniform(1.5, 4) * rn), notes_of(("c", 1), p.notes))
    elif kind == "roller":
        rj, L = round(rng.uniform(0.45, 0.8) * R, 1), round(rng.uniform(1.5, 5) * R)
        p = Pen(rj, notes_of(edge(rng, 0.2 * rj, 1), []))
        p.to(rj, rng.choice((6, 8, 10, 12)))
        p.to(R, 0.0)
        if rng.random() < 0.35:
            p.to(R, round(0.2 * L) + 2)
            for _ in range(rng.choice((1, 2))):
                w = rng.choice((6, 8, 10))
                p.arc(R, w, bulge=-round(rng.uniform(0.3, 0.48) * w, 2))
                p.to(R, round(0.3 * L) + 2)
            p.note("half-round groove")
        else:
            up = rng.random() < 0.6
            p.arc(R, L, bulge=round(rng.uniform(0.02, 0.1) * L, 1) if up else -round(min(rng.uniform(0.05, 0.15) * L, 0.3 * R, 14), 1))
            p.note("bulge" if up else "hollow")
        p.to(rj, 0.0)
        p.to(rj, rng.choice((6, 8, 10, 12)), notes_of(edge(rng, 0.2 * rj, 1), []))
        inside = rng.choice(("through", "stepped", "solid", "both blind"))
    elif kind == "valve plug":
        r0, r1 = round(rng.uniform(0.25, 0.45) * R, 1), round(rng.uniform(0.6, 0.8) * R, 1)
        p = Pen(r0)
        w = round(rng.uniform(1.0, 2.2) * (r1 - r0), 1)
        p.arc(r1, w, bulge=round(rng.uniform(0.08, 0.2) * math.hypot(w, r1 - r0), 2))
        p.note("curved blend")
        p.to(round(0.9 * R, 1), round((0.9 * R - r1) / math.tan(math.radians(rng.choice((30, 45, 45)))), 1))
        p.to(R, 0.0)
        p.to(R, round(rng.uniform(0.3, 0.7) * R + 2), notes_of(("c", 1), p.notes))
        rs, big = round(rng.uniform(0.3, 0.45) * R + 1, 1), round(rng.uniform(0.15, 0.4) * R, 1)
        p.to(rs, 0.0, ("r", big))
        p.to(rs, round(rng.uniform(2, 7) * rs + big), notes_of(("c", 1), p.notes))
        p.note("large radius")
        inside = rng.choice(("solid", "tapped"))
    elif kind == "bullet":
        p = nose(rng, 0.7 * R, "ogive")
        p.to(p.r, round(rng.uniform(0.5, 1.5) * R + 2))
        p.to(R, 0.0)
        p.to(R, rng.choice((5, 6, 8, 10)), notes_of(("c", 1), p.notes))
        rs = round(0.55 * R, 1)
        p.to(rs, 0.0)
        p.to(rs, round(rng.uniform(1, 3) * rs + 3), notes_of(("c", 1), p.notes))
        inside = rng.choice(("solid", "tapped"))
    elif kind == "spool":
        p = Pen(R, notes_of(edge(rng, 0.1 * R, 1), []))
        p.to(R, rng.choice((3, 4, 5, 6)) + broken(p.pts[0]))
        for _ in range(rng.choice((1, 1, 2))):
            rn = round(max(R - 14, rng.uniform(0.45, 0.75) * R), 1)
            d, t = R - rn, round((R - rn) * rng.uniform(0.35, 1.0) + 0.5, 1)
            straight = rng.random() < 0.5
            p.to(rn, t) if straight else p.arc(rn, t, bulge=rng.choice((-1, 1)) * round(0.12 * math.hypot(d, t), 2))
            p.to(rn, round(rng.uniform(0.3, 2) * d + 4))
            p.to(R, t) if straight else p.arc(R, t, bulge=rng.choice((-1, 1)) * round(0.12 * math.hypot(d, t), 2))
            p.to(R, rng.choice((3, 4, 5, 6)))
            p.note("sloped waist" if straight else "curved blend")
        inside = rng.choice(("through", "through", "stepped", "solid"))
    else:                                                   # a free chain
        p = nose(rng, round(rng.uniform(0.5, 1) * R, 1))
        if len(p.pts[-1]) > 2:
            p.to(p.r, 2 * broken(p.pts[-1]) + 3)
        for _ in range(rng.randint(2, 6)):
            move(rng, p, ("cylinder", "cone", "hollow", "hollow", "bulge", "blend", "blend", "step", "step", "groove"), 0.4 * R, R)
        if len(p.pts[-1]) == 2 and len(p.pts[-2]) == 2 and math.dist(p.pts[-1], p.pts[-2]) < 3:
            raise Miss("the last stretch is too short")
        inside = rng.choice(("solid", "solid", "tapped", "through", "stepped", "blind")) if p.pts[0][0] > 6 else rng.choice(("solid", "tapped"))
    if len(p.pts) > 40 or -p.z < 6:
        raise Miss("too small")
    c = close(rng, p, inside)
    if inside == "solid" and p.pts[0][0] >= 6 and p.pts[0][0] > 1.5 and len(p.pts[0]) == 2 and rng.random() < 0.35 and kind != "ball":
        r = round(rng.uniform(0.5, 0.8) * p.pts[0][0], 1)   # a hollow in the front face
        h = round(rng.uniform(0.15, 0.4) * r, 1)
        q = (r ** 2 + h ** 2) / (2 * h)
        m = math.asin(r / q) / 2
        c = Contour(p.pts + [(0.0, p.z), (0.0, -h, "a", q * math.sin(m), q - h - q * math.cos(m)), (r, 0.0)])
        p.note("dished end")
    return c, p.notes, ball


# --------------------------------------------------------------------------------------------- features on round parts

def on_ball(body, rng, ball, kind, r_in):
    """Flats, a slot along the axis, or a hole across a ball (radius, height of its centre). r_in = radius of its bore."""
    R, zc = ball

    def make():
        a = rng.choice((0, 0, 45, 90))
        if kind == "flats on a ball":
            f = round(rng.uniform(max(r_in + 3, 0.6 * R), 0.9 * R), 1)
            n = rng.choice((1, 2, 2))
            tools, seats = [], []
            for i in range(n):
                fr = radial_frame(f, a + 180 * i, zc)
                tools.append(fr.put(box(-3 * R, 3 * R, -2 * R, 2 * R, 0, R)))
                seats.append(([fr.at(0, 0, R - f + 1)], fr.n, 2, 14, 30))
            if R - f < 1:
                raise Miss("the flat is too shallow")
        elif kind == "slot in a ball":
            w = rng.choice([x for x in (5, 6, 8, 9, 10, 12, 16) if x < 0.7 * R] or [0])
            top = min(4 * cutter(w / 0.95, w), R - r_in - 3 if r_in else 0.8 * R)
            if not w or top < 3:
                raise Miss("no room for a slot")
            t = round(rng.uniform(3, top), 1)
            fr = radial_frame(R - t, a, zc)
            tools = [fr.put(box(-3 * R, 3 * R, -w / 2, w / 2, 0, t + 2))]
            seats = [([fr.at(0, 0, t + 1)], fr.n, w / 2 - 0.3, 14, 4 * w)]
        else:
            d = rng.choice([x for x in CLEARANCE + DOWELS if x < 0.6 * R and 8 * x >= 2 * R] or [0])
            if not d:
                raise Miss("no drill is long enough")
            fr = radial_frame(R, a, zc)
            tools = [fr.put(turned([(0, 1), (d / 2, 1), (d / 2, -2 * R - 1), (0, -2 * R - 1)]))]
            seats = [([fr.at(0, 0, 1)], fr.n, d / 2, holder_radius(d), 8 * d + 10 - 2 * R)]
        body.cut(kind, tools, seats, wall=0.0)
    return body.attempt(kind, make, 8)


def into_bore(body, frame, d, at_most):
    """How deep a hole of diameter d runs from this frame into a bore of the part: all lines of the drill must meet the same
    round wall round the axis, 1 mm clear of its ends."""
    s, deep = body.solid, []
    for q in [frame.at(0, 0, -0.01), *_ring(frame.at(0, 0, -0.01), (frame.x, frame.y), d / 2 + 1, 12)]:
        h = s.hits(q, neg(frame.n))
        if len(h) < 2 or not s.inside(q):
            raise Miss("no bore under the hole")
        p = add(q, frame.n, -h[0][0])
        deep.append((h[0][0], math.hypot(p[0], p[1]), h[1][0]))
    if max(r for _, r, _ in deep) - min(r for _, r, _ in deep) > 1e-3:
        raise Miss("the hole meets a floor, step or groove of the bore")
    far = max(t for t, _, _ in deep)
    if far > at_most or min(t for _, _, t in deep) - far < 1:
        raise Miss("too deep for its drill")
    return far


def cone_hole(body, rng, contour, count=(1, 1, 2, 3, 4, 6)):
    """A spot face square on a cone and a hole from it, blind or into the bore."""

    def make():
        cones = []
        pts = contour.points
        for p, q in zip(pts, pts[1:]):
            if len(p) > 2 and p[2] == "a" or q[1] >= p[1] - 1e-6 or p[0] < 1 or q[0] < 1:
                continue
            slope = math.degrees(math.atan2(abs(q[0] - p[0]), p[1] - q[1]))
            if 12 <= slope <= 78 and math.dist(p[:2], q[:2]) > 8:
                cones.append((p, q))
        if not cones:
            raise Miss("no cone")
        p, q = rng.choice(cones)
        k = math.dist(p[:2], q[:2])
        n2 = (-(q[1] - p[1]) / k, (q[0] - p[0]) / k)        # outwards
        d = rng.choice([x for x in TAP_DRILLS + CLEARANCE if x < k - 6] or [0])
        spot = d + rng.choice((2, 3, 4, 6))
        if not d or spot > k - 3:
            raise Miss("the cone is too short")
        u = 0.5 if rng.random() < 0.6 else rng.uniform((spot / 2 + 1.5) / k, 1 - (spot / 2 + 1.5) / k)
        mid = (p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1]))
        near = min(p[0], q[0])
        sag = near / n2[0] - math.sqrt(max(0, (near / n2[0]) ** 2 - (spot / 2) ** 2)) if near / n2[0] > spot / 2 else 99
        sink = round(sag + 0.4, 1)
        if sink > 0.4 * spot + 1:
            raise Miss("the cone is too thin for a spot face")
        n, a0 = rng.choice(count), rng.choice((0, 30, 45, 90))
        if n * (spot + 3) > 2 * math.pi * mid[0]:
            n = 1
        frames = []
        for i in range(n):
            c, s = polar(1, a0 + 360 * i / n)
            out = (n2[0] * c, n2[0] * s, n2[1])
            o = (mid[0] * c, mid[0] * s, mid[1])
            frames.append(Frame(add(o, out, -sink), out, (-s, c, 0.0)))
        keep = body.mark()
        try:
            for f in frames:
                body.cut("spot face", [f.put(turned([(0, 0), (spot / 2, 0), (spot / 2, sink + 8), (0, sink + 8)]))],
                         [([f.at(0, 0, sink + 0.5)], f.n, spot / 2, holder_radius(spot), 4 * spot)], wall=0.0)
            within = range(keep[3], len(body.removed))
            if rng.random() < 0.6:
                deep = [into_bore(body, f, d, 8 * d) for f in frames]
                seats = [([f.at(0, 0)], f.n, d / 2, holder_radius(d), 8 * d + 10 - t) for f, t in zip(frames, deep)]
                body.cut("tilted hole from a cone", [f.put(turned([(0, 0.5), (d / 2, 0.5), (d / 2, -t - 0.8), (0, -t - 0.8)])) for f, t in zip(frames, deep)],
                         seats, wall=0.0, within=within, apart=False)
            else:
                for f in frames:
                    drill(body, rng, f, [(0, 0)], spot / 2 - 1.01, ("blind",), ("tilted hole from a cone",), within)
        except Miss:
            body.undo(keep)
            raise
    return body.attempt("tilted hole from a cone", make, 12)


def rim_cuts(body, rng, R, z0, z1, r_in, kind):
    """Scallops, or slots along the axis, in a rim of radius R between the heights z0 > z1; r_in = how far in they may reach."""

    def make():
        n = rng.choice((3, 4, 5, 6, 8, 12))
        a0, tools, seats = rng.choice((0, 15, 22.5, 30, 45)), [], []
        if kind == "scallops":
            r = rng.choice([x for x in (5, 6, 8, 10, 12, 15, 20, 25, 30) if x < 0.6 * R] or [0])
            deep = round(rng.uniform(0.25, 0.9) * r, 1)
            c = R - deep + r
            half = math.degrees(math.asin(min(1, r / R)))
            if not r or R - deep < r_in + 3 or n * (2 * half + math.degrees(3 / R)) > 360 or z0 - z1 > 4 * cutter(2 * r, r):
                raise Miss("no room for scallops")
            for i in range(n):
                x, y = polar(c, a0 + 360 * i / n)
                tools.append(Frame((x, y, z0), UP, X).put(turned([(0, z1 - z0 - 1), (r, z1 - z0 - 1), (r, 1), (0, 1)])))
                seats.append(([(x, y, z0)], UP, min(r, 6), 14, 60))
        else:
            w = rng.choice((5, 6, 8, 10, 12))
            deep = round(rng.uniform(0.5, 1.2) * w, 1)
            if R - deep < r_in + 3 or n * (w + 4) > 5.5 * R or z0 - z1 > 4 * w and deep > 4 * w:
                raise Miss("no room for slots")
            for i in range(n):
                f = radial_frame(R - deep, a0 + 360 * i / n, (z0 + z1) / 2)
                h = (z0 - z1) / 2 + 1
                tools.append(f.put(box(-h, h, -w / 2, w / 2, 0, deep + 2)))
                seats.append(([f.at(0, 0, deep + 0.5)], f.n, w / 2 - 0.3, 14, 4 * w))
        body.cut(kind, tools, seats, wall=0.0)
    return body.attempt(kind, make, 10)


def ring_cuts(body, rng, z, r0, r1, kind):
    """Kidney slots, or wide windows with arms between them, in a web between the radii r0 and r1 whose face is at z."""

    def make():
        if r1 - r0 < 11:
            raise Miss("the web is too narrow")
        r, n, a0 = (r0 + r1) / 2, rng.choice((1, 2, 3, 3, 4, 6)), rng.choice((0, 30, 45, 90))
        f = Frame((0.0, 0.0, z), UP, X)
        turn = lambda i: f.moved(0, 0, 0, a0 + 360 * i / n)
        if kind == "kidney slot":
            w = rng.choice([x for x in (5, 6, 8, 9, 10, 12, 14) if x <= r1 - r0 - 5] or [0])
            r = round(rng.uniform(r0 + w / 2 + 2.5, r1 - w / 2 - 2.5), 1)
            half = min(rng.choice((10, 15, 20, 30, 45, 60)), 180 / n - math.degrees((w / 2 + 2.5) / r))
            if not w or half * math.pi / 180 * r < 0.3 * w:
                raise Miss("the web is too narrow")
            d = cutter(w / 0.95, w / 2)
            shape = lambda low: kidney(r, w, -half, half, low, 0.5)
            spots = [polar(r, a) for a in (-half, 0, half)]
        else:
            if n == 1:
                raise Miss("one window only")
            arm = rng.choice((6, 8, 10, 12, 15, 20))
            lo, hi, cr = r0 + 3, r1 - 3, rng.choice((3, 4, 5, 6, 8))
            a_lo, a_hi = (180 / n - math.degrees(math.asin(min(1, arm / 2 / q))) for q in (lo, hi))
            if a_lo < 12 or hi - lo < 2 * cr + 2 or 2 * lo * math.sin(math.radians(a_lo)) < 2 * cr + 2:
                raise Miss("the web is too narrow")
            d = cutter(hi - lo, cr)

            def shape(low):
                p = [polar(lo, -a_lo), polar(hi, -a_hi), polar(hi, a_hi), polar(lo, a_lo)]
                return upright_fillets(plate_of([(p[0], p[1]), (p[1], polar(hi, 0), p[2]), (p[2], p[3]), (p[3], polar(lo, 0), p[0])], low, 0.5), cr)
            spots = [polar(r, 0)]
        hit = [body.solid.hits(turn(i).at(*p, -0.01), DOWN) for i in range(n) for p in spots]
        if not all(hit) or max(h[0][0] for h in hit) - min(h[0][0] for h in hit) > 1e-3:
            raise Miss("the web is not even")
        t = hit[0][0][0] + 0.01
        if t > 4 * d:
            raise Miss("the web is too thick")
        through = kind == "windows" or rng.random() < 0.7 or t < 6
        low = -t - 1 if through else -round(rng.uniform(2, t - 2.5), 1)
        tool = shape(low)
        body.cut(kind, [turn(i).put(tool) for i in range(n)], [([turn(i).at(*p) for i in range(n) for p in spots], UP, d / 2 - 0.3, holder_radius(d), 4 * d + 8 + low)])
    return body.attempt(kind, make, 10)


# ------------------------------------------------------------------------------------------------- features on flat faces

def across(body, rng, site, kind, along_u=None, over=False):
    """A slot 5 to 8 wide or a V groove, open at both ends, right across a site; `over` = it crosses another one."""

    def make():
        turn = 0 if along_u is None and rng.random() < 0.5 or along_u else 90
        half, wide = (site.a, site.b) if turn == 0 else (site.b, site.a)
        f = site.frame.moved(0, 0, 0, turn)
        v = round(rng.uniform(-0.6, 0.6) * wide) if rng.random() < 0.6 else 0
        if kind == "V groove":
            angle = rng.choice((90, 90, 90, 100, 120))
            t = round(rng.uniform(2.5, 10) * 2) / 2
            w = 2 * t * math.tan(math.radians(angle / 2))
            section = [(-w / 2 * (1 + 1 / t), 1), (0, -t), (w / 2 * (1 + 1 / t), 1)]
        else:
            w = rng.choice((5, 5, 6, 6, 8))
            t = round(rng.uniform(3, 4 * w))
            section = [(-w / 2, 1), (-w / 2, -t), (w / 2, -t), (w / 2, 1)]
        if abs(v) + w / 2 + 3 > wide:
            raise Miss("the face is too narrow")
        run = [t_ for t_, _ in body.solid.hits(f.at(-half - 5, v, -0.05), f.x)]     # where the line enters and leaves the part
        if len(run) != 2 and not (over and len(run) == 4) or run[-1] - run[0] < 10:
            raise Miss("no even run for the groove")
        lo, hi = run[0] - half - 5, run[-1] - half - 5
        line = [f.at(lo + u * (hi - lo), v, -0.01) for u in (0.05, 0.2, 0.3, 0.45, 0.55, 0.7, 0.8, 0.95)]
        t_ = [h[0][0] for h in (body.solid.hits(q, neg(f.n)) for q in line if body.solid.inside(q)) if h]
        if len(t_) < (5 if over else 8) or min(t_) < t + 2.5:
            raise Miss("no floor under the groove")
        out = 3 + w                                         # it also has to run out where the end of the face is round or slanted
        if any(body.solid.inside(f.at(u, v + side, -q)) for u in (lo - out, lo - out / 2, hi + out / 2, hi + out) for side in (-w / 2, 0, w / 2) for q in (0.05, 0.6 * t)):
            raise Miss("the groove is not open at its ends")
        tool = prism(orient(section), f.at(lo - out, v), f.y, f.x, hi - lo + 2 * out)       # drawn in (v, height)
        spots = [f.at(lo + u * (hi - lo), v, 0) for u in (0.05, 0.5, 0.95)]
        body.cut(kind, [tool], [(spots, f.n, w / 2 - 0.3, 14, 4 * w + 8 - t if kind != "V groove" else 20)], wall=0.0 if over else 2.0 if kind != "V groove" else 1.5, within=site.within)
    return body.attempt(kind, make, 10)


def crossed(body, rng, site, kind):
    """Two grooves that cross, cut as one feature."""
    first = len(body.removed)
    if not across(body, rng, site, kind, True):
        return None
    site.within = (*site.within, *range(first, len(body.removed)))
    done = across(body, rng, site, kind, False, True)
    if done:
        body.note("crossed V grooves" if kind == "V groove" else "crossed grooves")
    return done


def triangle(body, rng, site):
    """A triangular pocket or window with rounded corners."""

    def make():
        w, h = round(rng.uniform(20, max(20.5, min(2 * site.a - 8, 100)))), round(rng.uniform(16, max(16.5, min(2 * site.b - 8, 70))))
        if w > 2 * site.a - 7 or h > 2 * site.b - 7:
            raise Miss("the face is too small")
        r, turn = rng.choice((3, 4, 5, 6)), rng.choice((0, 180))
        u, v = round(rng.uniform(-1, 1) * (site.a - w / 2 - 3.5)), round(rng.uniform(-1, 1) * (site.b - h / 2 - 3.5))
        f, tip = site.frame.moved(u, v, 0, turn), rng.choice((0, 0, -w / 2, w / 4))
        d = cutter(2 * r, r)
        hit = [body.solid.hits(f.at(x, y, -0.01), neg(f.n)) for x, y in ((0, 0), (-w / 4, -h / 3), (w / 4, -h / 3), (tip / 2, h / 6))]
        if not all(hit) or max(q[0][0] for q in hit) - min(q[0][0] for q in hit) > 1e-3:
            raise Miss("the floor below is not even")
        t = hit[0][0][0] + 0.01
        through = t <= 4 * d and rng.random() < 0.7
        low = -t - 1 if through else -round(rng.uniform(2, min(4 * d, t - 2.5)), 1)
        if not through and min(4 * d, t - 2.5) < 2:
            raise Miss("too thin for a pocket")
        tool = up_prism([(-w / 2, -h / 2, "r", r), (w / 2, -h / 2, "r", r), (tip, h / 2, "r", r)], low, 0.5)
        body.cut("triangular window" if through else "triangular pocket", [f.put(tool)], [([f.at(0, -h / 6)], f.n, d / 2 - 0.3, holder_radius(d), 4 * d + 8 + low)], within=site.within)
    return body.attempt("triangular window", make, 10)


def curved_slot(body, rng, site):
    """A kidney slot anywhere on a flat face."""

    def make():
        w, r, half = rng.choice((5, 6, 8, 10, 12)), rng.choice((12, 15, 20, 25, 30, 40, 50)), rng.choice((15, 20, 30, 45, 60, 90))
        turn = rng.choice((0, 90, 180, 270))
        if r < 1.2 * w:
            raise Miss("the slot is too tight")
        reach = r + w / 2 - (r - w / 2) * math.cos(math.radians(half))
        u0 = r * math.cos(math.radians(half / 2))
        if max(reach, 2 * r * math.sin(math.radians(min(90, half))) + w) + 6 > 2 * max(site.a, site.b):
            raise Miss("the face is too small")
        u, v = round(rng.uniform(-0.5, 0.5) * site.a), round(rng.uniform(-0.5, 0.5) * site.b)
        f = site.frame.moved(u, v, 0, turn).moved(-u0, 0)
        spots = [polar(r, a) for a in (-half, -half / 2, 0, half / 2, half)]
        hit = [body.solid.hits(f.at(*p, -0.01), neg(f.n)) if body.solid.inside(f.at(*p, -0.01)) else None for p in spots]
        if not all(hit) or max(h[0][0] for h in hit) - min(h[0][0] for h in hit) > 1e-3:
            raise Miss("the floor below is not even")
        t, d = hit[0][0][0] + 0.01, cutter(w / 0.95, w / 2)
        through = t <= 4 * d and rng.random() < 0.7
        if not through and min(4 * d, t - 2.5) < 2:
            raise Miss("too thin for a slot")
        low = -t - 1 if through else -round(rng.uniform(2, min(4 * d, t - 2.5)), 1)
        body.cut("kidney slot", [f.put(kidney(r, w, -half, half, low, 0.5))], [([f.at(*p) for p in spots], f.n, d / 2 - 0.3, holder_radius(d), 4 * d + 8 + low)], within=site.within)
    return body.attempt("kidney slot", make, 14)


def end_holes(body, rng, frames, room):
    """Deep holes along the length, one from each end, on one line."""

    def make():
        d = rng.choice([x for x in (5, 6, 6.8, 8, 8.5, 10, 12.5, 14) if x / 2 + 3 <= room] or [0])
        if not d:
            raise Miss("the end is too small")
        t = body.solid.hits(frames[0].at(0, 0, -0.01), neg(frames[0].n))
        if not t:
            raise Miss("no material in the way of the drill")
        deep = min(7.5 * d, t[0][0] / len(frames) - 6)
        if deep < 1.5 * d:
            raise Miss("too short")
        deep = round(rng.uniform(1.5 * d, deep))
        pts = [(0, 0.5), (d / 2, 0.5), (d / 2, -deep), (0, -deep - d / 2 / TAN59)]
        body.cut("holes along the length", [f.put(turned(pts)) for f in frames], [([f.at(0, 0)], f.n, d / 2, holder_radius(d), 8 * d + 10 - deep) for f in frames])
    return body.attempt("holes along the length", make, 8)


def spot_holes(body, rng, site, tag):
    """A spot face with a hole in it, on a slanting face."""

    def make():
        d = rng.choice(TAP_DRILLS[1:7])
        spot, sink = d + rng.choice((3, 4, 6)), rng.choice((0.5, 1, 1, 2))
        if spot / 2 + 2.5 > min(site.a, site.b):
            raise Miss("the face is too small")
        u, v = round(rng.uniform(-1, 1) * (site.a - spot / 2 - 2.5)), round(rng.uniform(-1, 1) * (site.b - spot / 2 - 2.5), 1)
        f = site.frame.moved(u, v, -sink)
        for q in _ring(site.frame.at(u, v), (f.x, f.y), spot / 2 + 1, 12):
            if not body.solid.inside(add(q, f.n, -0.05)) or body.solid.inside(add(q, f.n, 0.05)):
                raise Miss("the mouth is not on a flat face")
        keep = body.mark()
        try:
            body.cut("spot face", [f.put(turned([(0, 0), (spot / 2, 0), (spot / 2, sink + 0.5), (0, sink + 0.5)]))],
                     [([f.at(0, 0, sink)], f.n, spot / 2, holder_radius(spot), 4 * spot)], within=site.within)
            drill(body, rng, f, [(0, 0)], spot / 2 - 1.01, ("blind",), tag, (*site.within, *range(keep[3], len(body.removed))))
        except Miss:
            body.undo(keep)
            raise
    return body.attempt("spot face", make, 10)


# ------------------------------------------------------------------------------------------------------------ family f

def bore_radius(contour):
    """Radius of the bore at the front, 0 without one."""
    return min((q["ra"] for q in contour.flats if q["side"] == 1 and abs(q["z"]) < 1e-9), default=0.0)


def family_f(rng):
    c, notes, ball = curvy(rng)
    body = Body(spun(c), notes)
    if ball:
        wide = max((q[0] for i, q in enumerate(c.points) if i > 1 and notes[0] == "ball"), default=0) if notes[0] != "ball" else 0
        inner = [q[0] for q in c.points[2:]] if notes[0] == "ball" else [0]
        r_in = max(inner, default=0) if "through bore" in notes else ball[0] * 0.3
        for kind in rng.sample(("flats on a ball", "slot in a ball", "cross hole in a ball"), rng.choice((0, 1, 1, 2))):
            if kind != "cross hole in a ball" or "through bore" not in notes:
                on_ball(body, rng, ball, kind, r_in + wide)
    if rng.random() < 0.55:
        kinds = rng.sample(("two flats", "hex", "cross hole", "keyway", "radial blind holes", "one flat", "square"), 3)
        for kind in kinds[:rng.choice((1, 2, 3))]:
            milled_on_turned(body, rng, c, 0, kind)
    if rng.random() < 0.3:
        cone_hole(body, rng, c)
    return body, c


# ------------------------------------------------------------------------------------------------------------ family g

def flat_outline(rng, kind):
    """(segments or None, points or None, circles, half sizes of the box inside) of a plan view."""
    if kind == "link":
        R, r = rng.choice((14, 16, 18, 20, 25, 30, 35)), rng.choice((8, 10, 12, 14, 16, 20, 25))
        r = min(r, R)
        L = round(rng.uniform(1.2, 4) * (R + r) + 5)
        cs = [(0.0, 0.0, R), (float(L), 0.0, r)]
        return convex_hull(cs) if R != r else convex_hull([(0.0, 0.0, R), (float(L), 0.0, R - 1e-3 * 0 - 0.5)]), cs
    if kind == "round triangle":
        n, a0 = 3, rng.choice((0, 90))
        q = rng.uniform(25, 60)
        cs = [(*polar(q * rng.uniform(0.75, 1.2), a0 + 360 * i / n), rng.choice((8, 10, 12, 15, 20))) for i in range(n)]
        return convex_hull(cs), cs
    R = rng.choice((18, 20, 25, 30))                        # a cam: a big circle and one or two small ones
    cs = [(0.0, 0.0, R)]
    for a in rng.sample((0, 60, 90, 130, 180, 230, 270), rng.choice((1, 2))):
        r = rng.choice((6, 8, 10, 12))
        cs.append((*polar(rng.uniform(R - r + 6, 2.2 * R), a), r))
    return convex_hull(cs), cs


def section(rng, kind):
    """(points of the cross-section in (x, z), top flats [(x0, x1, z)], side heights) with z = 0 on top."""
    r = rng.choice((3, 4, 5, 6))
    t, h = rng.choice((6, 8, 10, 12)), rng.choice((25, 30, 35, 40, 45, 50))
    w, b = rng.choice((30, 40, 50, 60, 70)), rng.choice((8, 10, 12, 16, 20))
    if kind == "section T":
        pts = [(-w / 2, -t), (-b / 2, -t, "r", r), (-b / 2, -h), (b / 2, -h), (b / 2, -t, "r", r), (w / 2, -t), (w / 2, 0), (-w / 2, 0)]
        tops = [(-w / 2, w / 2, 0.0)]
    elif kind == "section I":
        h = max(h, 2 * t + 2 * r + 6)
        w2, t2 = rng.choice((w, w, w + 10, w - 10)), rng.choice((t, t, t + 2))
        pts = [(-w / 2, -t), (-b / 2, -t, "r", r), (-b / 2, -h + t2, "r", r), (-w2 / 2, -h + t2), (-w2 / 2, -h), (w2 / 2, -h), (w2 / 2, -h + t2), (b / 2, -h + t2, "r", r),
               (b / 2, -t, "r", r), (w / 2, -t), (w / 2, 0), (-w / 2, 0)]
        tops = [(-w / 2, w / 2, 0.0)]
    elif kind == "section Z":
        k = w / 2
        pts = [(-k, 0), (-k, -t), (-b / 2, -t, "r", r), (-b / 2, -h), (k, -h), (k, -h + t), (b / 2, -h + t, "r", r), (b / 2, 0)]
        tops = [(-k, b / 2, 0.0), (b / 2, k, -h + t)]
    else:                                                   # horns that reach out over a foot
        k, f, tip = w / 2 + 25, w / 2 + rng.choice((0, 5, 10)), rng.choice((6, 8))
        slope = rng.choice((0, 3, 6))
        rise = min(3, tip / 2 - 1)
        pts = [(-k, -rise, "r", 2), (-k, -tip, "r", 2), (-b, -tip - slope, "r", r), (-b, -h + t, "r", r), (-f, -h + t), (-f, -h), (f, -h), (f, -h + t), (b, -h + t, "r", r),
               (b, -tip - slope, "r", r), (k, -tip, "r", 2), (k, -rise, "r", 2), (k - 20, 0), (-k + 20, 0)]
        tops = [(-k + 20, k - 20, 0.0)]
    return pts, tops, h, (w / 2, b)


def orient(pts):
    """The points of a polygon counterclockwise."""
    area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))
    return pts if area > 0 else pts[::-1]


def along_y(pts, half):
    """A prism along Y from a section in (x, z)."""
    return prism(orient(pts), (0, half, 0), (1, 0, 0), (0, -1, 0), 2 * half)


def decorate(body, rng, sites, count, kinds=None):
    """A few features on random sites."""
    for _ in range(count):
        s = rng.choice(sites)
        kind = rng.choice(kinds or ("holes", "holes", "slot", "closed pocket", "narrow slot", "triangle", "kidney", "V groove"))
        if kind == "holes":
            holes(body, rng, s)
        elif kind in ("narrow slot", "V groove"):
            across(body, rng, s, kind)
        elif kind == "triangle":
            triangle(body, rng, s)
        elif kind == "kidney":
            curved_slot(body, rng, s)
        elif kind.startswith("crossed"):
            crossed(body, rng, s, kind[8:])
        else:
            pocket(body, rng, s, kind)


def plan_part(rng, kind, notes):
    """A plate with a special outline: (body, sites, circles, thickness)."""
    T = rng.choice((10, 12, 15, 16, 20, 25, 30))
    if kind == "star":
        n, arms = rng.choice((3, 4, 5, 6)), rng.random() < 0.5
        outer = rng.choice((30, 35, 40, 50, 60, 70))
        inner = round(outer * rng.uniform(0.45, 0.7), 1)
        r_in = rng.choice([q for q in RADII if 8 * q >= T] or [10])
        width = rng.choice((12, 16, 20)) if arms else None
        pts = star_points(n, outer, inner, round(0.45 * width, 1) if width else rng.choice((3, 4, 5, 6)), r_in, width, rng.choice((0, 30, 45, 90)))
        base = up_prism(pts, -T, 0)
        cs = [(0.0, 0.0, 0.7 * inner)] + [(*polar(outer - (width or 14) / 2, 360 * i / n), 0) for i in range(n)]
        site = Site(Frame((0.0, 0.0, 0.0), UP, X), 0.65 * inner, 0.65 * inner)
        notes.append("star")
    else:
        segs, cs = flat_outline(rng, kind)
        base = plate_of(segs, -T, 0)
        xs, ys = zip(*(p for s in segs for p in s))
        site = Site(Frame(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, 0.0), UP, X), (max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2)
        notes += [kind, "tapered outline"]
        if max(c[2] for c in cs) >= 20:
            notes.append("large outer radius")
    if rng.random() < 0.3:
        base = round_edges(base, 0.0, rng.choice((1.5, 2, 3, 4)))
        notes.append("rounded edges")
    elif rng.random() < 0.3:
        base = rp.break_edges(base, 0.0, rng.choice((0.5, 1, 1.5)))
    return Body(base, notes), site, cs, T


def eye_holes(body, rng, circles, T):
    """A hole, often with a raised hub or a counterbore, in the middle of every circle of the outline."""
    for x, y, r in circles:
        if r < 7:
            continue

        def make():
            ds = [d for d in (6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40) if d / 2 + 4 <= r and T <= 8 * d]
            if not ds:
                raise Miss("no hole fits")
            d, f = rng.choice(ds), Frame((x, y, 0.0), UP, X)
            pts, name = [(0, 0.5), (d / 2, 0.5), (d / 2, -T - 1), (0, -T - 1)], "through hole"
            big = d + rng.choice((4, 6, 8, 10))
            if big / 2 + 2.5 <= r and T >= 10 and rng.random() < 0.5:
                t = round(rng.uniform(2, T - 4))
                pts, name = [(0, 0.5), (big / 2, 0.5), (big / 2, -t), (d / 2, -t), (d / 2, -T - 1), (0, -T - 1)], "counterbore"
            body.cut(name, [f.put(turned(pts))], [([f.at(0, 0)], UP, pts[1][0], 25, 8 * d + 10 - T)])
        body.attempt("eye", make, 6)


def family_g(rng):
    what = rng.choice(("plan", "plan", "plan", "section", "section", "section", "jaw", "jaw", "wedge", "windows", "saddle"))
    if what == "plan":
        kind, notes = rng.choice(("link", "link", "star", "cam", "round triangle")), []
        body, site, cs, T = plan_part(rng, kind, notes)
        if kind != "star" and rng.random() < 0.4:
            x, y, r = cs[0]
            h, q = rng.choice((3, 4, 5, 6, 8, 10)), round(rng.uniform(0.55, 0.9) * r, 1)
            body.add("raised hub", Frame((x, y, 0.0), UP, X).put(turned([(0, -1), (q, -1), (q, h) + (("c", 1) if rng.random() < 0.5 else ()), (0, h)])))
            f = Frame((x, y, float(h)), UP, X)
            body.attempt("eye", lambda: drill(body, rng, f, [(0, 0)], q - 3, ("through", "blind")), 5)
            cs = cs[1:]
        eye_holes(body, rng, cs, T)
        if kind == "link" and len(cs) == 2 and rng.random() < 0.6:
            (x0, _, R), (x1, _, r) = cs
            lean = math.asin((R - r) / (x1 - x0)) if x1 - x0 > R - r else 0

            def tapered():
                a, b = x0 + R + 3, x1 - r - 3
                if b - a < 14:
                    raise Miss("the link is too short")
                wall, cr = rng.choice((4, 5, 6)), rng.choice((3, 4, 5, 6))
                half = lambda x: (R - wall - (x - x0) * math.sin(lean)) / math.cos(lean)
                if half(b) < cr + 1.5:
                    raise Miss("the link is too narrow")
                d = cutter(2 * half(b), cr)
                t = round(rng.uniform(2, min(4 * d, T - 3)), 1)
                through = T <= 4 * d and rng.random() < 0.4
                tool = up_prism([(a, -half(a), "r", cr), (b, -half(b), "r", cr), (b, half(b), "r", cr), (a, half(a), "r", cr)], -T - 1 if through else -t, 0.5)
                body.cut("tapered pocket", [tool], [([((a + b) / 2, 0.0, 0.0)], UP, d / 2 - 0.3, holder_radius(d), 4 * d + 8 - (T if through else t))])
            body.attempt("tapered pocket", tapered, 6)
        decorate(body, rng, [site], rng.choice((0, 1, 2)), ("holes", "slot", "triangle", "kidney", "narrow slot", "V groove"))
        if rng.random() < 0.3 and kind == "link":           # a side hole square to the slanting flank
            R, r, L = cs[0][2] if len(cs) == 2 else 0, cs[-1][2], cs[-1][0]
            if R:
                b = math.asin((R - r) / L)
                n = (math.sin(b), math.cos(b), 0.0)
                o = add((L / 2 * 1.0, (R + r) / 2 / math.cos(b) * 1.0, -T / 2), n, 0.0)
                k = (R - (o[0] * n[0] + o[1] * n[1]))
                holes(body, rng, Site(Frame(add(o, n, k), n, cross(UP, n)), L / 4, T / 2), ("hole in angled face",), ("single", "row"), ("blind",))
    elif what == "section":
        kind, half = rng.choice(("section T", "section I", "section Z", "section horn")), rng.choice((9, 10, 12, 15, 20, 25, 30, 40))
        pts, tops, h, (k, b) = section(rng, kind)
        body = Body(along_y(pts, half), [kind])
        sites = [Site(Frame(((a + c) / 2, 0.0, z), UP, X), (c - a) / 2, half) for a, c, z in tops]
        under = Site(Frame((0.0, 0.0, -float(h)), DOWN, X), b / 2 if kind == "section T" else k, half)
        sites.append(under)
        if kind == "section I":
            for s in (-1, 1):                               # the lower flange, seen from above only outside the upper one; else from the side
                sites.append(Site(Frame((s * b / 2, 0.0, -h / 2), (float(s), 0.0, 0.0), Y), half, h / 4))
        decorate(body, rng, sites, rng.choice((1, 2, 2, 3)), ("holes", "holes", "narrow slot", "slot", "triangle", "V groove", "closed pocket"))
        if rng.random() < 0.5:
            f = Frame((0.0, -float(half), -h / 2), (0.0, -1.0, 0.0), X)
            pocket(body, rng, Site(f, b / 2 if kind != "section horn" else b, h / 2 - 8), "through pocket")
        if rng.random() < 0.4:
            holes(body, rng, Site(Frame((0.0, -float(half), -float(rng.choice((h // 2, h // 3)))), (0.0, -1.0, 0.0), X), b / 2, 6), ("holes along the length",), ("single",))
    elif what == "jaw":
        L, w, h = rng.choice((80, 100, 120, 150, 180, 200)), rng.choice((20, 25, 30, 32, 40, 50)), rng.choice((20, 25, 30, 40, 45))
        a = rng.choice((0, 0, 4, 6, 8))                     # flanks that slope towards the top
        k = a * rng.choice((1, math.sqrt(3), 1 / math.sqrt(3)))
        if k > h - 8 or 2 * a > w - 10:
            raise Reject("the jaw is too slender")
        pts = [(-w / 2, -h), (w / 2, -h), (w / 2, -k), (w / 2 - a, 0), (-w / 2 + a, 0), (-w / 2, -k)] if a else [(-w / 2, -h), (w / 2, -h), (w / 2, 0), (-w / 2, 0)]
        body = Body(along_y(pts, L / 2), ["jaw"])
        top = Site(Frame((0.0, 0.0, 0.0), UP, Y), L / 2, w / 2 - a)
        if rng.random() < 0.4:
            t = round(rng.uniform(0.2, 0.5) * h)
            size = rng.choice((8, 10, 15, 20))
            for s in (-1, 1):
                body.carve("big step", box(-w, w, *sorted((s * (L / 2 - size), s * (L / 2 + 5))), -t, 5))
            top.a = L / 2 - size
        if rng.random() < 0.65:
            across(body, rng, top, rng.choice(("narrow slot", "narrow slot", "V groove")), rng.random() < 0.75)
        if rng.random() < 0.35 and "narrow slot" not in body.options and "V groove" not in body.options:
            crossed(body, rng, top, rng.choice(("V groove", "narrow slot")))
        ends = [Frame((0.0, s * L / 2, -0.62 * h), (0.0, float(s), 0.0), X) for s in (-1, 1)]
        if rng.random() < 0.75:
            end_holes(body, rng, ends[:rng.choice((1, 2, 2))], min(w / 2, 0.38 * h))
        if rng.random() < 0.5:                              # a slot along the edge, from the side
            s = rng.choice((-1.0, 1.0))
            low = k + 1
            site = Site(Frame((s * w / 2, 0.0, -(h + low) / 2), (s, 0.0, 0.0), Y), L / 2, (h - low) / 2)
            if across(body, rng, site, "narrow slot", True):
                body.note("slot in the edge")
        for s in (Site(Frame((0.0, 0.0, -float(h)), DOWN, Y), L / 2, w / 2), Site(Frame((w / 2, 0.0, -(h + k) / 2), X, Y), L / 2, (h - k) / 2), top):
            if rng.random() < 0.6:
                holes(body, rng, s, patterns=("single", "row"))
    elif what == "wedge":
        L, w, h = rng.choice((60, 80, 100, 120)), rng.choice((40, 50, 60, 70)), rng.choice((35, 40, 50, 60))
        b = rng.choice((10, 15, 20, 30, 45))
        t, S, C = math.tan(math.radians(b)), math.sin(math.radians(b)), math.cos(math.radians(b))
        flat = rng.choice((0, 10, 15, 20))
        run = min(L - flat - 5, (h - 12) / t)
        x0 = -L / 2 + flat
        pts = [(-L / 2, -h), (L / 2, -h), (L / 2, -run * t if x0 + run >= L / 2 - 1e-9 else -run * t)] + ([(x0 + run, -run * t)] if x0 + run < L / 2 - 1e-9 else []) + [(x0, 0)] + \
            ([(-L / 2, 0)] if flat else [])
        body = Body(along_y(pts, w / 2), ["wedge", "angled face"])
        n = (S, 0.0, C)
        slope = Site(Frame((x0 + run / 2, 0.0, -run * t / 2), n, Y), w / 2, run / C / 2)
        for _ in range(rng.choice((1, 2))):
            kind = rng.choice(("closed pocket", "round pocket", "spot", "holes", "slot", "kidney"))
            if kind == "spot":
                spot_holes(body, rng, slope, ("hole in angled face",))
            elif kind == "holes":
                holes(body, rng, slope, ("hole in angled face",), kinds=("blind",))
            elif kind == "kidney":
                curved_slot(body, rng, slope)
            else:
                pocket(body, rng, slope, kind)
        others = [Site(Frame((0.0, 0.0, -float(h)), DOWN, X), L / 2, w / 2), Site(Frame((0.0, -w / 2, -h + 8.0), (0.0, -1.0, 0.0), X), L / 2, 8)]
        if x0 + run < L / 2 - 12:
            others.append(Site(Frame(((x0 + run + L / 2) / 2, 0.0, -run * t), UP, X), (L / 2 - x0 - run) / 2, w / 2))
        decorate(body, rng, others, rng.choice((1, 2)), ("holes", "holes", "closed pocket", "slot", "narrow slot"))
    elif what == "windows":
        W, D, T = rng.choice((80, 100, 120, 150, 180)), rng.choice((60, 70, 80, 100)), rng.choice((8, 10, 12, 15, 18))
        r = rng.choice((0, 5, 8, 12, 25, 30))
        base = up_prism(rounded(W, D, r), -T, 0)
        notes = ["window plate"] + (["large outer radius"] if r >= 20 else [])
        if rng.random() < 0.35 and r > 0:
            base = round_edges(base, 0.0, rng.choice((1.5, 2, 3)))
            notes.append("rounded edges")
        body = Body(base, notes)
        top = Site(Frame((0.0, 0.0, 0.0), UP, X), W / 2, D / 2)
        if rng.random() < 0.4:                              # a big open step beside a narrow slot
            t = round(rng.uniform(0.25, 0.6) * T, 1)
            wide = round(rng.uniform(0.25, 0.45) * D)
            body.carve("big step", box(-W, W, D / 2 - wide, D, -t, 5))
            top = Site(Frame((0.0, -wide / 2, 0.0), UP, X), W / 2, (D - wide) / 2)
            across(body, rng, top, "narrow slot", True)
        for kind in rng.sample(("triangle", "triangle", "kidney", "kidney", "narrow slot", "crossed narrow slot", "crossed V groove", "round pocket"), rng.choice((2, 3))):
            decorate(body, rng, [top], 1, (kind,))
        holes(body, rng, top)
        if rng.random() < 0.4:
            holes(body, rng, Site(Frame((0.0, -D / 2, -T / 2), (0.0, -1.0, 0.0), X), W / 2 - r, T / 2), ("side hole",), ("single", "row"))
    else:                                                   # a saddle: a half-round seat, and often a round back
        r, half = rng.choice((10, 12.5, 15, 16, 20, 25)), rng.choice((12, 15, 20, 25, 30))
        ear, t = rng.choice((15, 18, 20, 25)), rng.choice((5, 6, 8, 10))
        W = r + t + ear
        if rng.random() < 0.6:                              # round back over the seat, ears beside it
            e = rng.choice((8, 10, 12))
            x = math.sqrt((r + t) ** 2 - e ** 2)
            segs = [((-W, 0), (-r, 0)), ((-r, 0), (0, r), (r, 0)), ((r, 0), (W, 0)), ((W, 0), (W, e)), ((W, e), (x, e)), ((x, e), (0, r + t), (-x, e)), ((-x, e), (-W, e)), ((-W, e), (-W, 0))]
            body = Body(BRepPrimAPI_MakePrism(face_of(segs, lambda a, b: (a, -float(half), b)), gp_Vec(0, 2 * half, 0)).Shape(), ["saddle", "half-round seat", "large outer radius"])
            top_z, sites = e, [Site(Frame((s * (x + W) / 2, 0.0, float(e)), UP, X), (W - x) / 2, half) for s in (-1, 1)]
        else:
            H = r + rng.choice((8, 10, 15))
            segs = [((-W, 0), (-r, 0)), ((-r, 0), (0, r), (r, 0)), ((r, 0), (W, 0)), ((W, 0), (W, H)), ((W, H), (-W, H)), ((-W, H), (-W, 0))]
            body = Body(BRepPrimAPI_MakePrism(face_of(segs, lambda a, b: (a, -float(half), b)), gp_Vec(0, 2 * half, 0)).Shape(), ["saddle", "half-round seat"])
            top_z, sites = H, [Site(Frame((s * (r + W) / 2, 0.0, float(H)), UP, X), (W - r) / 2, half) for s in (-1, 1)]
            if rng.random() < 0.5:
                across(body, rng, Site(Frame((0.0, 0.0, float(H)), UP, X), W, half), "narrow slot", False)
        for s in sites:
            holes(body, rng, s, patterns=("single", "row", "corners"))
        if rng.random() < 0.4:
            holes(body, rng, Site(Frame((float(W), 0.0, top_z / 2), X, Y), half, top_z / 2), ("side hole",), ("single",), ("blind",))
    if len(body.removed) == 0:
        raise Reject("no feature found room")
    return body, None


# ------------------------------------------------------------------------------------------------------------ family h

FLANGES = ("two-bolt flange", "three-bolt flange", "square flange", "polygon flange", "spider", "cam flange")


def flange_plan(rng, kind, rh):
    """(prism maker, ear centres [(x, y, room)], swing radius) of a milled flange round a hub of radius rh."""
    if kind in ("two-bolt flange", "three-bolt flange"):
        n, re = 2 if kind[1] == "w" else 3, rng.choice((8, 9, 10, 11, 12))
        L, R = round(rh + re + rng.uniform(2, 14), 1), round(rh + rng.uniform(2, 6), 1)
        cs = [(0.0, 0.0, R)] + [(*polar(L, 360 * i / n), re) for i in range(n)]
        try:
            segs = convex_hull(cs)
        except Reject:                                      # the middle does not reach the hull of the ears
            segs = convex_hull([(0.0, 0.0, L * math.cos(math.pi / n) + re + 2)] + cs[1:]) if n == 3 else None
            if segs is None:
                raise
        return lambda a, b: plate_of(segs, a, b), [(c[0], c[1], re) for c in cs[1:]], L + re
    if kind == "square flange":
        h = round(rh * 1.05 + rng.choice((4, 6, 8)))
        r, m = rng.choice((3, 5, 8, 10)), rng.choice((8, 9, 10))
        return lambda a, b: up_prism(rounded(2 * h, 2 * h, r), a, b), [(sx * (h - m), sy * (h - m), m) for sx in (-1, 1) for sy in (-1, 1)], h * math.sqrt(2) - 0.4 * r
    if kind == "polygon flange":
        n = rng.choice((3, 5, 6, 6, 8))
        q = round((rh + rng.choice((3, 5, 8))) / math.cos(math.pi / n), 1)
        r = rng.choice((0, 0, 3, 5)) if n > 3 else rng.choice((5, 8))
        return lambda a, b: up_prism([polar(q, 360 * i / n + 180 / n) + (("r", r) if r else ()) for i in range(n)], a, b), [], q
    if kind == "spider":
        n, w = rng.choice((3, 4, 5, 6)), rng.choice((12, 14, 16, 20))
        L = round(rh + rng.uniform(1.2, 2.5) * w + 4, 1)
        r_in = rng.choice((4, 5, 6, 8))
        root = max(rh + 1, w / 2 / math.sin(math.pi / n) + 1.2 * r_in)
        if root > L - w:
            raise Reject("the arms are too short")
        return lambda a, b: up_prism(star_points(n, L, root, round(0.4 * w, 1), r_in, w), a, b), [(*polar(L - w / 2, 360 * i / n), w / 2) for i in range(n)], math.hypot(L, w / 2)
    r, e = rng.choice((6, 8, 10)), round(rh * rng.uniform(1.1, 1.8), 1)                    # a cam round the hub
    cs = [(0.0, 0.0, rh + 2.0), (e, 0.0, r)] + ([(0.0, e, r)] if rng.random() < 0.4 else [])
    segs = convex_hull(cs)
    return lambda a, b: plate_of(segs, a, b), [], max(math.hypot(c[0], c[1]) + c[2] for c in cs)


def ring_of(plate, r):
    """The plate without its middle, which belongs to the turned part of radius r and may hold a bore."""
    return cut(plate, turned([(0, -500), (r - 1, -500), (r - 1, 500), (0, 500)]))


def hub_on_flange(rng, kind=None, extra=True):
    """A turned hub, small beside the milled flange it stands on; (body, contour, ears, face height, swing)."""
    kind = kind or rng.choice(FLANGES)
    rh = rng.choice((10, 12.5, 15, 16, 18, 20, 22.5, 25, 28, 30))
    for _ in range(30):
        try:
            r0 = round(rng.uniform(0.5, 1.0) * rh, 1)
            p = Pen(r0, notes_of(edge(rng, 0.15 * r0, 1), []))
            p.to(r0, rng.choice((4, 6, 8, 10, 15)) + 2 * broken(p.pts[0]))
            if rng.random() < 0.3:
                p.arc(r0, 6, bulge=1.5)
                p.to(r0, rng.choice((4, 6, 8)))
                p.note("round bead")
            if r0 < rh - 2:
                if rng.random() < 0.75:
                    p.to(rh, round((rh - r0) / math.tan(math.radians(rng.choice((30, 45, 45, 60)))), 1))
                    p.note("hub cone")
                else:
                    p.arc(rh, round((rh - r0) * rng.uniform(1, 2), 1), bulge=-round(0.15 * (rh - r0), 2))
                    p.note("curved blend")
            p.to(p.r, rng.choice((3, 5, 8, 12, 20)))
            face, t = p.z, rng.choice((6, 8, 10, 12))
            p.to(p.r, t)
            if rng.random() < 0.45:
                rb = round(rng.uniform(0.6, 0.95) * rh, 1)
                p.to(rb, 0.0)
                p.to(rb, rng.choice((3, 4, 6, 10, 16)), notes_of(edge(rng, 0.1 * rb, 1), []))
                p.note("hub back")
            plan, ears, swing = flange_plan(rng, kind, p.pts[0][0] if p.r > rh else rh)
            c = with_inside(rng, p.pts, -p.z, p.notes, rng.choice(("through", "through", "stepped", "stepped", "solid")))
            turnable(c, len(p.pts), (swing, face, face - t))
            break
        except Miss as e:
            why = str(e)
    else:
        raise Reject(f"no hub: {why}")
    body = Body(spun(c), ["hub on a flange", kind, *p.notes])
    body.add("flange", ring_of(plan(face - t, face), p.r))
    if ears:
        def make():
            room = min(q[2] for q in ears) - 2.6
            back = rng.random() < 0.3
            f = Frame((0.0, 0.0, face - t if back else face), DOWN if back else UP, X)
            drill(body, rng, f, [(x, -y if back else y) for x, y, _ in ears], room, ("through", "through", "counterbore", "countersink", "blind"), ("ear holes",))
        body.attempt("ear holes", make, 10)
    return body, c, ears, face, swing


def rim_disc(rng):
    """A disc with a hub whose rim, web and hub are cut; (body, contour, R, rim heights, web radii, web height)."""
    for _ in range(30):
        try:
            R, rh = rng.choice((30, 35, 40, 50, 60, 70, 80, 100)), 0
            rh = round(rng.uniform(0.25, 0.45) * R, 0)
            t, hub, deep = rng.choice((8, 10, 12, 15, 20)), rng.choice((0, 5, 8, 12, 20, 30)), rng.choice((0, 0, 2, 3, 5))
            rim = R - rng.choice((6, 8, 10, 12))
            p = Pen(rh if not hub else round(rng.uniform(0.6, 1) * rh, 1), notes_of(edge(rng, 1), []) if hub else ())
            if hub:
                if p.r < rh - 1 and rng.random() < 0.7:
                    p.to(p.r, 3 + 2 * broken(p.pts[0]))
                    p.to(rh, round(min(hub - 1, (rh - p.r) * rng.choice((0.6, 1, 1.7))), 1))
                    p.note("hub cone")
                hub = max(hub, -p.z)
                p.to(p.r, max(1.0, hub + p.z + deep))
            else:
                p.pts, p.r, p.z = [(rh, 0.0)], rh, 0.0
                deep = 0
            web, wide = p.z, deep and rim - rh > 14
            if wide:
                p.to(rim, 0.0)
                p.to(rim, -deep)
            else:
                deep = 0
            p.to(R, 0.0, notes_of(edge(rng, 1.5), p.notes))
            z0 = p.z
            p.to(R, t, notes_of(edge(rng, 1.5), p.notes))
            if t - deep < 5:
                raise Miss("the web is too thin")
            p.to(round(0.6 * rh, 1) + 6, 0.0)
            c = with_inside(rng, p.pts, -p.z, p.notes, rng.choice(("through", "through", "stepped", "solid")))
            body = Body(spun(c), ["rim disc", *p.notes])
            return body, c, R, (z0, z0 - t), (rh, rim if wide else R), web
        except Miss as e:
            why = str(e)
    raise Reject(f"no rim disc: {why}")


def eccentric(rng):
    """Round pieces that do not share an axis: a disc or flange on the main axis, a boss or a hole beside it."""
    R, t = rng.choice((20, 25, 30, 35, 40, 50)), rng.choice((8, 10, 12, 15, 20))
    rs, L = round(rng.uniform(0.35, 0.6) * R, 1), round(rng.uniform(0.8, 2.5) * R)
    pts = [(R, 0.0), (R, -float(t), *notes_of(edge(rng, 1), [])), (rs, -float(t), "r", rng.choice((1, 2, 3))), (rs, -float(t + L), "c", 1), (0, -float(t + L)), (0, 0)]
    c = Contour(pts)
    body = Body(spun(c), ["eccentric boss"])
    r = round(rng.uniform(0.3, 0.6) * R, 1)
    e, h = round(rng.uniform(0.15, 0.95) * (R - r - 1), 1), round(rng.uniform(0.5, 1.6) * r + 4)
    f = Frame((e, 0.0, 0.0), UP, X)
    if e < 1:
        raise Reject("hardly eccentric")
    top = rng.choice(("flat", "dome"))
    if top == "dome":
        q = round(rng.uniform(0.2, 0.5) * r, 1)
        p = Pen(0.0)
        p.arc(r, q, centre=cap(0.0, r, q))
        shape = Contour(p.pts + [(r, -float(h) - 1), (0.0, -float(h) - 1)])
        body.add("eccentric boss", Frame((e, 0.0, float(h)), UP, X).put(spun(shape)))
        body.note("dome")
    else:
        body.add("eccentric boss", f.put(turned([(0, -1), (r, -1), (r, h, *((edge(rng, 1) or ("c", 0.5)))), (0, h)])))
        g = Frame((e, 0.0, float(h)), UP, X)
        body.attempt("eccentric hole", lambda: drill(body, rng, g, [(0, 0)], r - 3, ("blind", "through", "counterbore"), ("eccentric hole",)), 8)
    if rng.random() < 0.5:
        milled_on_turned(body, rng, c, 0, rng.choice(("keyway", "two flats", "cross hole")))
    if rng.random() < 0.5:
        def light():
            d = rng.choice((5, 6, 8, 10, 12))
            q = polar(round(rng.uniform(rs + d / 2 + 2, R - d / 2 - 2.2), 1) if rs + d + 4.5 < R else 0, rng.choice((90, 120, 180, 240)))
            drill(body, rng, Frame((0.0, 0.0, 0.0), UP, X), [q], d / 2, ("through", "blind"), ("eccentric hole",))
        body.attempt("hole beside the boss", light, 10)
    return body, c


def family_h(rng):
    what = rng.choice(("hub", "hub", "hub", "rim", "rim", "eccentric"))
    if what == "eccentric":
        body, c = eccentric(rng)
    elif what == "hub":
        body, c, ears, face, swing = hub_on_flange(rng)
        if rng.random() < 0.6:
            cone_hole(body, rng, c)
        for kind in rng.sample(("radial holes into the bore", "two flats", "cross hole", "slot across the face", "one flat"), rng.choice((0, 1, 1, 2))):
            milled_on_turned(body, rng, c, 0, kind)
    else:
        body, c, R, (z0, z1), (r0, r1), web = rim_disc(rng)
        got = 0
        for kind in rng.sample(("scallops", "rim slots", "kidney slot", "windows", "cone", "axial"), rng.choice((2, 3))):
            if kind in ("scallops", "rim slots"):
                got += bool(rim_cuts(body, rng, R, z0, z1, r1 if r1 < R else r0 + 0.35 * (R - r0), kind))
                r1 = min(r1, 0.8 * R)
            elif kind in ("kidney slot", "windows"):
                got += bool(ring_cuts(body, rng, web, r0, r1, kind))
            elif kind == "cone":
                got += bool(cone_hole(body, rng, c))
            else:
                got += bool(axial_holes(body, rng, c, "axial holes"))
        if not got:
            raise Reject("no milled feature found room")
    return body, c


# ------------------------------------------------------------------------------------------------------------ family i

def family_i(rng):
    what = rng.choice(("hub on a plate", "hub on a plate", "section with an outline", "turned with milled ends", "turned with milled ends", "disc with everything"))
    if what == "hub on a plate":
        kind, notes = rng.choice(("link", "star", "cam", "round triangle")), [what]
        body, site, cs, T = plan_part(rng, kind, notes)
        x, y, r = max(cs, key=lambda q: q[2])
        rb = round(rng.uniform(0.45, 0.8) * r, 1)
        if rb < 6:
            raise Reject("no room for a hub")
        for _ in range(30):                                 # its outline from the top down
            try:
                if rng.random() < 0.5:
                    p = nose(rng, rb, rng.choice(("dome", "half ball")))
                    p.to(rb, rng.choice((2, 4, 6, 10)))
                    name = "domed hub"
                else:
                    p = Pen(rb, notes_of(edge(rng, 1), []))
                    p.to(rb, 3 + 2 * broken(p.pts[0]))
                    p.arc(rb, round(rng.uniform(1, 2) * rb) + 4, bulge=-round(rng.uniform(0.1, 0.25) * rb, 1))
                    p.to(rb, rng.choice((3, 4, 5)))
                    p.note("hollow")
                    name = "waisted hub"
                h = -p.z
                shape = spun(Contour(p.pts[:-1] + [(rb, -h - 1), (0.0, -h - 1)] + ([(0.0, 0.0)] if p.pts[0][0] > 1e-9 else [])))
                break
            except Miss as e:
                why = str(e)
        else:
            raise Reject(f"no hub: {why}")
        body.add(name, Frame((x, y, h), UP, X).put(shape))
        body.note(*p.notes)
        if p.pts[0][0] > 5:
            f = Frame((x, y, h), UP, X)
            body.attempt("eye", lambda: drill(body, rng, f, [(0, 0)], p.pts[0][0] - 2.5, ("through", "blind")), 5)
        eye_holes(body, rng, [q for q in cs if q[:2] != (x, y)], T)
        for kind in rng.sample(("kidney", "narrow slot", "V groove", "triangle", "slot", "holes"), 3):
            decorate(body, rng, [site], 1, (kind,))
        if rng.random() < 0.4:
            decorate(body, rng, [Site(Frame((site.frame.o[0], site.frame.o[1], -float(T)), DOWN, X), site.a, site.b)], 1, ("kidney", "narrow slot", "slot", "triangle"))
        return body, None
    if what == "section with an outline":
        kind = rng.choice(("section T", "section Z", "section horn", "section I"))
        pts, tops, h, (k, b) = section(rng, kind)
        half = rng.choice((15, 20, 25, 30))
        xs = [q[0] for q in pts]
        a = max(xs)
        r1, r2 = half, round(half * rng.uniform(0.55, 0.9), 1)
        cs = [(-(a - r1) if a > r1 else 0.0, 0.0, r1), (a - r2, 0.0, r2)]
        outline = plate_of(convex_hull(cs), -h - 1, 1)
        body = Body(common(along_y(pts, half + 1), outline), [what, kind, "link", "tapered outline"])
        sites = [Site(Frame(((p + q) / 2, 0.0, z), UP, X), (q - p) / 2, half) for p, q, z in tops]
        for kind in rng.sample(("holes", "kidney", "narrow slot", "V groove", "slot", "triangle"), 3):
            decorate(body, rng, sites, 1, (kind,))
        if rng.random() < 0.5:
            f = Frame((0.0, -float(half), -h / 2), (0.0, -1.0, 0.0), X)
            holes(body, rng, Site(f, b / 2, h / 4), ("cross hole",), ("single",))
        if not body.removed:
            raise Reject("no feature found room")
        return body, None
    if what == "turned with milled ends":
        c, notes, ball = curvy(rng, rng.choice(("valve plug", "ball stud", "spool", "roller", "bullet", "free outline", "handle")))
        body, got = Body(spun(c), [what, *notes]), 0
        if ball:
            got += bool(on_ball(body, rng, ball, rng.choice(("flats on a ball", "slot in a ball")), 0.3 * ball[0]))
        wide = [q for q in c.lands if q["z0"] - q["z1"] > 5]
        if rng.random() < 0.5 and wide:                     # one land becomes a polygon or cam that stands out beyond it
            q = rng.choice(wide)

            def collar():
                plan, _, swing = flange_plan(rng, rng.choice(("polygon flange", "cam flange", "polygon flange")), q["r"])
                t = min(q["z0"] - q["z1"], rng.choice((5, 6, 8, 10)))
                turnable(c, sum(1 for v in c.points if v is not None) - _inner(c), (swing, q["z0"], q["z0"] - t))
                body.add("polygon flange", ring_of(plan(q["z0"] - t, q["z0"]), q["r"]))
                return True
            got += bool(body.attempt("polygon flange", collar, 6))
        for kind in rng.sample(("two flats", "cross hole", "keyway", "hex", "square", "flat with hole", "slot across the face", "radial blind holes"), 6):
            got += bool(milled_on_turned(body, rng, c, 0, kind))
            if got >= 3:
                break
        got += bool(cone_hole(body, rng, c)) if rng.random() < 0.7 else 0
        if got < 2:
            raise Reject("fewer than two features found room")
        return body, c
    body, c, R, (z0, z1), (r0, r1), web = rim_disc(rng)
    body.note(what)
    got = 0
    for kind in rng.sample(("scallops", "rim slots"), 1) + rng.sample(("kidney slot", "windows"), 1):
        got += bool(rim_cuts(body, rng, R, z0, z1, r1 if r1 < R else r0 + 0.5 * (R - r0), kind) if kind in ("scallops", "rim slots")
                    else ring_cuts(body, rng, web, r0, min(r1, 0.72 * R), kind))
    got += bool(cone_hole(body, rng, c))
    got += bool(milled_on_turned(body, rng, c, 0, rng.choice(("radial holes into the bore", "slot across the face", "one flat", "eccentric pin"))))
    if got < 2:
        raise Reject("fewer than two features found room")
    return body, c


def _inner(contour):
    """How many points at the end of a contour belong to its inside."""
    z = min(p[1] for p in contour.points)
    last = max(i for i, p in enumerate(contour.points) if abs(p[1] - z) < 1e-9 and p[0] == max(q[0] for q in contour.points if abs(q[1] - z) < 1e-9))
    return len(contour.points) - last - 1


BUILDERS = {"f": family_f, "g": family_g, "h": family_h, "i": family_i}
