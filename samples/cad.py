"""Small modelling helpers over OpenCASCADE, used only to author the sample parts.

Everything is in millimetres in the part's TRUTH frame: Z is the main axis, Z=0 is the finished front face and the
material lies at Z <= 0 (the usual NC convention).
"""
import math

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCP.GC import GC_MakeArcOfCircle, GC_MakeSegment
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain


def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def _corner(prev, cur, nxt):
    """(entry point, exit point, arc middle or None) of one polygon corner; cur = (u, v[, 'r'|'c', size])."""
    p = cur[:2]
    if len(cur) == 2:
        return p, p, None
    a, b = unit((prev[0] - p[0], prev[1] - p[1])), unit((nxt[0] - p[0], nxt[1] - p[1]))
    half = math.acos(max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1]))) / 2
    kind, size = cur[2], cur[3]
    t = size if kind == "c" else size / math.tan(half)
    p1, p2 = (p[0] + a[0] * t, p[1] + a[1] * t), (p[0] + b[0] * t, p[1] + b[1] * t)
    if kind == "c":
        return p1, p2, None
    m = unit((a[0] + b[0], a[1] + b[1]))
    d = size / math.sin(half) - size
    return p1, p2, (p[0] + m[0] * d, p[1] + m[1] * d)


def face(points, to3d):
    """Planar face from a closed polygon; a corner may carry a radius ('r', R) or a chamfer ('c', leg)."""
    n = len(points)
    corners = [_corner(points[i - 1], points[i], points[(i + 1) % n]) for i in range(n)]
    wire = BRepBuilderAPI_MakeWire()
    pnt = lambda p: gp_Pnt(*to3d(*p))
    for i, (p1, p2, mid) in enumerate(corners):
        if mid:
            wire.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(pnt(p1), pnt(mid), pnt(p2)).Value()).Edge())
        elif math.dist(p1, p2) > 1e-7:
            wire.Add(BRepBuilderAPI_MakeEdge(GC_MakeSegment(pnt(p1), pnt(p2)).Value()).Edge())
        q = corners[(i + 1) % n][0]
        if math.dist(p2, q) > 1e-7:
            wire.Add(BRepBuilderAPI_MakeEdge(GC_MakeSegment(pnt(p2), pnt(q)).Value()).Edge())
    return BRepBuilderAPI_MakeFace(wire.Wire()).Face()


def turned(profile):
    """Solid of revolution about Z from (radius, z) points."""
    f = face(profile, lambda r, z: (r, 0.0, z))
    return BRepPrimAPI_MakeRevol(f, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))).Shape()


def prism(points, origin, xdir, normal, height):
    """Extrude a 2D polygon, drawn in the plane (origin, xdir, normal), by height along normal."""
    n, x = unit(normal), unit(xdir)
    y = (n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0])
    f = face(points, lambda u, v: tuple(origin[i] + u * x[i] + v * y[i] for i in range(3)))
    return BRepPrimAPI_MakePrism(f, gp_Vec(*(c * height for c in n))).Shape()


def box(x0, x1, y0, y1, z0, z1, r=0.0):
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return prism([p + ("r", r) for p in c] if r else c, (0, 0, z0), (1, 0, 0), (0, 0, 1), z1 - z0)


def slot(cx, cy, length, width, z_top, depth):
    """Obround (both ends round) of overall length along X, cut downwards from z_top."""
    a, w = length / 2, width / 2
    c = [(cx - a, cy - w), (cx + a, cy - w), (cx + a, cy + w), (cx - a, cy + w)]
    return prism([p + ("r", w) for p in c], (0, 0, z_top - depth), (1, 0, 0), (0, 0, 1), depth + 0.001)


def drill(dia, start, direction, depth, tip=None):
    """Hole tool: cylinder from start along direction; tip = included point angle for a drilled blind hole."""
    d = unit(direction)
    back = tuple(start[i] - d[i] * 0.5 for i in range(3))
    s = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*back), gp_Dir(*d)), dia / 2, depth + 0.5).Shape()
    if tip:
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
        end = gp_Pnt(*(start[i] + d[i] * depth for i in range(3)))
        h = dia / 2 / math.tan(math.radians(tip / 2))
        s = fuse(s, BRepPrimAPI_MakeCone(gp_Ax2(end, gp_Dir(*d)), dia / 2, 0.0, h).Shape())
    return s


def fuse(a, *others):
    for b in others:
        a = BRepAlgoAPI_Fuse(a, b).Shape()
    return a


def cut(a, *others):
    for b in others:
        a = BRepAlgoAPI_Cut(a, b).Shape()
    return a


def clean(shape):
    """Merge the split faces the booleans leave, as a CAD system's export would."""
    u = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
    u.Build()
    return u.Shape()
