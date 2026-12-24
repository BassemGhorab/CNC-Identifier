"""The face-adjacency graph: measured faces, joined by edges that are convex, concave or tangent.

Everything is measured from the B-rep in the PART frame, so the rules never depend on face order or on what
part.json happens to round.
"""
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

TOL = 1e-4          # mm: two measured positions are the same
ANG = 1e-5          # sine of an angle: two directions are the same (a STEP file keeps far better than this)
SMOOTH = 1e-3       # sine of an angle: two faces meet without an edge that can be felt


def clean(v):
    """Remove numerical noise but keep the micrometre's thousandth; works on numbers and on vectors."""
    if isinstance(v, (int, float, np.floating)):
        return round(float(v), 6) + 0.0
    return [clean(x) for x in v]


def same(a, b, tol=TOL):
    return abs(a - b) < tol


def parallel(a, b):
    return float(np.linalg.norm(np.cross(a, b))) < ANG


def square(a, b):
    return abs(float(np.dot(a, b))) < ANG


@dataclass
class Edge:
    """One B-rep edge between two faces. `points` run along the edge; a full circle starts and ends at one point."""
    faces: tuple
    bend: str                       # "convex", "concave", "tangent" or "seam"
    points: np.ndarray
    circle: tuple | None = None     # (centre, axis, radius) when the edge is an arc
    sweep: float = 0.0              # angle of that arc, radians

    def other(self, face):
        return self.faces[1] if self.faces[0] is face else self.faces[0]


@dataclass(eq=False)
class Face:
    id: str
    kind: str                       # plane, cylinder, cone, torus, sphere, freeform
    normal: np.ndarray | None = None     # plane: out of the material
    axis: np.ndarray | None = None
    origin: np.ndarray | None = None
    radius: float = 0.0             # torus: the major one; cone: at `origin`
    minor: float = 0.0
    half_angle: float = 0.0         # cone, radians, signed: the radius grows along `axis` when positive
    outward: bool = True            # curved: the normal points away from the axis (torus, sphere: from the tube / centre)
    sweep: float = 0.0              # curved: angle covered about the axis, radians
    middle: np.ndarray | None = None     # curved: normal, out of the material, at the middle of the angle covered
    normals: np.ndarray | None = None    # freeform: normals on a grid
    edges: list = field(default_factory=list)

    @property
    def points(self):
        return np.vstack([e.points for e in self.edges])

    def meets(self, *bends):
        """[(edge, face on the other side)] over edges of the given bends."""
        return [(e, e.other(self)) for e in self.edges if e.bend in bends]

    def span(self, d):
        """Extent of the boundary along a direction."""
        t = self.points @ np.asarray(d, float)
        return float(t.min()), float(t.max())

    def level(self):
        """Position of a plane along its own normal."""
        return float(self.origin @ self.normal)


def _explore(shape, kind):
    e = TopExp_Explorer(shape, kind)
    while e.More():
        yield e.Current()
        e.Next()


def _vec(g):
    return np.array([g.X(), g.Y(), g.Z()])


def _normal(surface, reversed_, u, v):
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surface.D1(u, v, p, du, dv)
    n = np.cross(_vec(du), _vec(dv))
    size = np.linalg.norm(n)
    return n / size * (-1 if reversed_ else 1) if size > 1e-12 else None


def _face(ident, shape):
    s = BRepAdaptor_Surface(shape)
    rev = shape.Orientation() == TopAbs_REVERSED
    kind = str(s.GetType()).split("_")[-1].split(":")[0].lower()
    if kind == "plane":
        n = _normal(s, rev, 0.0, 0.0)
        return Face(ident, kind, normal=n, origin=_vec(s.Plane().Location()))
    get = {"cylinder": s.Cylinder, "cone": s.Cone, "torus": s.Torus, "sphere": s.Sphere}.get(kind)
    if get is None:
        u0, u1, v0, v1 = BRepTools.UVBounds_s(shape)
        grid = [_normal(s, rev, u0 + (u1 - u0) * i / 8, v0 + (v1 - v0) * j / 8) for i in range(9) for j in range(9)]
        return Face(ident, "freeform", normals=np.array([n for n in grid if n is not None]))
    q = get()
    u0, u1, v0, v1 = BRepTools.UVBounds_s(shape)
    u, v = (u0 + u1) / 2, (v0 + v1) / 2
    middle, p = _normal(s, rev, u, v), _vec(s.Value(u, v))
    pos = q.Position()
    f = Face(ident, kind, axis=_vec(pos.Direction()), origin=_vec(pos.Location()), sweep=u1 - u0, middle=middle)
    away = p - f.origin
    if kind == "cone":
        f.radius, f.half_angle = q.RefRadius(), q.SemiAngle()
    elif kind == "torus":
        f.radius, f.minor = q.MajorRadius(), q.MinorRadius()
        radial = away - (away @ f.axis) * f.axis
        away = away - radial / np.linalg.norm(radial) * f.radius
    else:
        f.radius = q.Radius()
    if kind in ("cone", "cylinder"):
        away = away - (away @ f.axis) * f.axis
    f.outward = middle is not None and float(middle @ away) > 0
    return f


def _bend(edge, shapes):
    """Compare both outward normals at the middle of the edge.

    n1 x t points from the edge into face 1 (t runs with the material of face 1 on its left). If face 2 turns away from
    that direction the solid is convex there."""
    normals, into = [], None
    for shape, e in shapes:
        c = BRepAdaptor_Curve2d(e, shape)
        uv = c.Value((c.FirstParameter() + c.LastParameter()) / 2)
        rev = shape.Orientation() == TopAbs_REVERSED
        n = _normal(BRepAdaptor_Surface(shape), rev, uv.X(), uv.Y())
        if n is None:
            return "tangent"
        normals.append(n)
        if into is None:
            curve, p, t = BRepAdaptor_Curve(e), gp_Pnt(), gp_Vec()
            curve.D1((curve.FirstParameter() + curve.LastParameter()) / 2, p, t)
            t = _vec(t) / np.linalg.norm(_vec(t))
            into = np.cross(n, -t if e.Orientation() == TopAbs_REVERSED else t)
    side = float(normals[1] @ into)
    if float(np.linalg.norm(np.cross(*normals))) < SMOOTH and float(normals[0] @ normals[1]) > 0:
        return "tangent"
    return "convex" if side < 0 else "concave"


def _curve(e):
    c = BRepAdaptor_Curve(e)
    a, b = c.FirstParameter(), c.LastParameter()
    kind = str(c.GetType()).split("_")[-1].split(":")[0].lower()
    pts = np.array([_vec(c.Value(a + (b - a) * i / 16)) for i in ((0, 16) if kind == "line" else range(17))])
    if kind != "circle":
        return pts, None, 0.0
    q = c.Circle()
    return pts, (_vec(q.Location()), _vec(q.Axis().Direction()), q.Radius()), b - a


def build(part):
    """The faces of a Part, in the order of part.json, linked by their edges."""
    shapes = part.faces or {f"f{i}": s for i, s in enumerate(_explore(part.shape, TopAbs_FACE), 1)}
    faces, groups, by_hash = [], [], defaultdict(list)
    for ident, shape in shapes.items():
        shape = TopoDS.Face(shape)
        faces.append(_face(ident, shape))
        for e in _explore(shape, TopAbs_EDGE):
            e = TopoDS.Edge(e)
            if BRep_Tool.Degenerated_s(e):
                continue
            # an edge shared by two faces is two Python objects, so collect by hash and IsSame
            group = next((g for g in by_hash[hash(e)] if g[0][2].IsSame(e)), None)
            if group is None:
                group = []
                by_hash[hash(e)].append(group)
                groups.append(group)
            group.append((faces[-1], shape, e))
    for g in groups:
        owners = {f.id: (f, s, e) for f, s, e in g}
        pts, circle, sweep = _curve(g[0][2])
        if len(owners) == 1:
            f = g[0][0]
            f.edges.append(Edge((f, f), "seam", pts, circle, sweep))
            continue
        (f1, s1, e1), (f2, s2, e2) = list(owners.values())[:2]
        edge = Edge((f1, f2), _bend(e1, [(s1, e1), (s2, e2)]), pts, circle, sweep)
        f1.edges.append(edge)
        f2.edges.append(edge)
    return faces


def entry(point, d, faces):
    """Where a tool moving along `d` through `point` first meets one of these surfaces, as a distance from the point.

    The mouth of a hole or pocket is measured here, on its axis, so that a hole in a round shaft starts at the crown."""
    found = []
    for f in faces:
        if f.kind == "plane" and abs(f.normal @ d) > 1e-6:
            found.append(float((f.origin - point) @ f.normal / (f.normal @ d)))
        elif f.kind == "cylinder" and not parallel(f.axis, d):
            w = point - f.origin
            w, v = w - (w @ f.axis) * f.axis, d - (d @ f.axis) * f.axis
            a, b, c = v @ v, w @ v, w @ w - f.radius ** 2
            if b * b >= a * c:
                root = math.sqrt(b * b - a * c)
                found.append(float((-b - root if f.outward else -b + root) / a))
    return min(found, default=None)


def axis_gap(face, point, direction):
    """Distance of a point from the axis line of a face; infinite when the axis is not parallel to `direction`."""
    if face.axis is None or not parallel(face.axis, direction):
        return math.inf
    w = np.asarray(point, float) - face.origin
    return float(np.linalg.norm(w - (w @ face.axis) * face.axis))
