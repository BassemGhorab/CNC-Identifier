"""The face-adjacency graph: measured faces, joined by edges that are convex, concave or tangent.

Everything is measured from the B-rep in the PART frame, so the rules never depend on face order or on what
part.json happens to round.
"""
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_Plane
from OCP.gp import gp_Circ, gp_Cone, gp_Cylinder, gp_Lin, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Sphere, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.ShapeAnalysis import ShapeAnalysis_CanonicalRecognition
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

TOL = 1e-4          # mm: two measured positions are the same
ANG = 1e-5          # sine of an angle: two directions are the same (a STEP file keeps far better than this)
FIT = 1e-5          # mm: a spline this close to a plane, cylinder, line ... is one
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


@dataclass(eq=False)
class Edge:
    """One B-rep edge between two faces. `points` run along the edge; a full circle starts and ends at one point."""
    faces: tuple
    bend: str                       # "convex", "concave" or "tangent"
    points: np.ndarray
    circle: tuple | None = None     # (centre, axis, radius) when the edge is an arc
    sweep: float = 0.0              # angle of that arc, radians

    def other(self, face):
        return self.faces[1] if self.faces[0] is face else self.faces[0]

    def span(self, d):
        """Extent along a unit vector, exact for lines and arcs."""
        t = self.points @ d
        lo, hi = float(t.min()), float(t.max())
        if self.circle:
            c, a, r = self.circle
            u = d - (d @ a) * a
            size = float(np.linalg.norm(u))
            if size > 1e-9:
                step = 1.01 * self.sweep / (len(self.points) - 1) * r / 2     # nearer than this to a sample = on the arc
                for s in (-1, 1):
                    p = c + s * r * u / size
                    if np.linalg.norm(self.points - p, axis=1).min() <= step:
                        lo, hi = min(lo, float(p @ d)), max(hi, float(p @ d))
        return lo, hi

    @property
    def line(self):
        """Direction of a straight edge, else None."""
        d = self.points[-1] - self.points[0]
        return d / np.linalg.norm(d) if len(self.points) == 2 else None


@dataclass(eq=False)
class Face:
    id: str                         # of the first B-rep face; `ids` has all that lie on this surface side by side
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
    turns: list = field(default_factory=list)  # curved: (direction from the axis, angle covered either way of it) of each piece
    area: float = 0.0
    edges: list = field(default_factory=list)
    ids: tuple = ()
    shapes: list = field(default_factory=list)       # the B-rep faces themselves

    def samples(self, n=7):
        """(points, normals out of the material) spread over the inside of the face."""
        p, v = [], []
        for shape in self.shapes:
            s, rev, count = BRepAdaptor_Surface(shape), shape.Orientation() == TopAbs_REVERSED, 0
            u0, u1, v0, v1 = BRepTools.UVBounds_s(shape)
            for k in (n, 4 * n):                         # a narrow or ragged face may slip through the first grid
                for i in range(k * k):
                    uv = u0 + (u1 - u0) * (i % k + 0.5) / k, v0 + (v1 - v0) * (i // k + 0.5) / k
                    if BRepClass_FaceClassifier(shape, gp_Pnt2d(*uv), 1e-7).State() == TopAbs_IN:
                        normal = _normal(s, rev, *uv)
                        if normal is not None:
                            p.append(_vec(s.Value(*uv)))
                            v.append(normal)
                            count += 1
                if count:
                    break
        return np.array(p).reshape(-1, 3), np.array(v).reshape(-1, 3)

    def height(self):
        """(lowest, highest) z of the face itself, also where it bulges beyond its edges."""
        box = Bnd_Box()
        for s in self.shapes:
            BRepBndLib.AddOptimal_s(s, box, False, False)
        return box.CornerMin().Z(), box.CornerMax().Z()

    @property
    def points(self):
        return np.vstack([e.points for e in self.edges]) if self.edges else self.samples()[0]   # a whole ball or ring has none

    def meets(self, *bends):
        """[(edge, face on the other side)], over the edges of the given bends or over all."""
        return [(e, e.other(self)) for e in self.edges if not bends or e.bend in bends]

    def span(self, d):
        """Extent of the boundary along a direction."""
        ends = [e.span(np.asarray(d, float)) for e in self.edges] or [(k.min(), k.max()) for k in [self.points @ d]]
        return min(e[0] for e in ends), max(e[1] for e in ends)

    def level(self):
        """Position of a plane along its own normal."""
        return float(self.origin @ self.normal)

    @property
    def full(self):
        return self.sweep > 2 * math.pi - 1e-3


def explore(shape, kind):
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


def _torus(points, shape):
    """(axis, origin, major, minor) when the points lie on a torus about the axis of one of the face's arcs, else None.

    A long, flat rounding of a slim shaft has its centre beyond the axis: `major` is then negative. No file format has a
    name for that torus, so it always comes as a spline or a revolution."""
    for e in explore(shape, TopAbs_EDGE):
        c = gp_Circ()
        if BRep_Tool.Degenerated_s(TopoDS.Edge(e)) or not ShapeAnalysis_CanonicalRecognition(e).IsCircle(FIT, c):
            continue
        o, d = _vec(c.Location()), _vec(c.Axis().Direction())
        w = points - o
        rz = np.c_[np.linalg.norm(w - np.outer(w @ d, d), axis=1), w @ d]
        if np.linalg.matrix_rank(rz - rz.mean(0), 1e-3) < 2:
            continue
        x, y, k = np.linalg.lstsq(np.c_[2 * rz, np.ones(len(rz))], (rz ** 2).sum(1), rcond=None)[0]
        r = math.sqrt(max(k + x * x + y * y, 0))
        if np.abs(np.hypot(rz[:, 0] - x, rz[:, 1] - y) - r).max() < TOL and abs(x) > TOL and r < 1e4:
            return d, o + y * d, float(x), r
    return None


def _surface(shape, s, points):
    """(kind, axis or None, a point, radius, minor, half angle). Many systems write planes and cylinders as splines,
    extrusions or revolutions, so what is not labelled is tested for being one."""
    kind = str(s.GetType()).split("_")[-1].split(":")[0].lower()
    q = {"plane": s.Plane, "cylinder": s.Cylinder, "cone": s.Cone, "torus": s.Torus, "sphere": s.Sphere}.get(kind)
    q = q() if q else None
    if q is None:
        test = ShapeAnalysis_CanonicalRecognition(shape)
        for kind, name, blank in (("plane", "IsPlane", gp_Pln()), ("cylinder", "IsCylinder", gp_Cylinder()), ("cone", "IsCone", gp_Cone()),
                                  ("sphere", "IsSphere", gp_Sphere())):
            if getattr(test, name)(FIT, blank):
                q = blank
                break
        else:
            t = _torus(points, shape)
            return ("torus", t[0], t[1], t[2], t[3], 0.0) if t else ("freeform", None, None, 0.0, 0.0, 0.0)
    axis, at = _vec(q.Position().Direction()), _vec(q.Position().Location())
    if kind == "plane":
        return kind, None, at, 0.0, 0.0, 0.0
    if kind == "cone":
        return kind, axis, at, q.RefRadius(), 0.0, q.SemiAngle()
    if kind == "torus":
        return kind, axis, at, q.MajorRadius(), q.MinorRadius(), 0.0
    return kind, axis, at, q.Radius(), 0.0, 0.0


def _face(ident, shape):
    s = BRepAdaptor_Surface(shape)
    rev = shape.Orientation() == TopAbs_REVERSED
    u0, u1, v0, v1 = BRepTools.UVBounds_s(shape)
    # samples all the way along both directions, and a few across
    at = lambda i, j: (u0 + (u1 - u0) * i / 24, v0 + (v1 - v0) * j / 24)
    lines = [at(i, 12) for i in range(25)], [at(12, j) for j in range(25)]
    grid = [at(12, 12), *lines[0], *lines[1]] + [at(i, j) for i in (0, 5, 19, 24) for j in (0, 5, 19, 24)]
    if s.GetType() == GeomAbs_Plane:
        grid = grid[:1]
    found = [(_vec(s.Value(u, v)), n) for u, v in grid for n in [_normal(s, rev, u, v)] if n is not None]
    points, normals = np.array([p for p, _ in found]), np.array([n for _, n in found])
    kind, axis, at, radius, minor, half_angle = _surface(shape, s, points)
    f = Face(ident, kind, axis=axis, origin=at, radius=radius, minor=minor, half_angle=half_angle, ids=(ident,), shapes=[shape])
    if kind == "freeform":
        f.normals = normals
    elif kind == "plane":
        f.normal = normals[0]
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(shape, g)
        f.area = abs(g.Mass())
    else:
        w = points - at
        out = w - np.outer(w @ axis, axis)
        size = np.linalg.norm(out, axis=1)
        keep = size > TOL
        away = w[keep] if kind == "sphere" else out[keep] - (out[keep] / size[keep][:, None] * radius if kind == "torus" else 0) + \
            (np.outer(w[keep] @ axis, axis) if kind == "torus" else 0)
        f.outward = bool(np.median((away * normals[keep]).sum(1)) > 0)
        f.turns = [max((_turn(np.array([_vec(s.Value(*uv)) for uv in line]), at, axis) for line in lines), key=lambda t: t[1])]
        _coverage(f)
        if kind == "sphere":
            f.middle = normals.mean(0) / np.linalg.norm(normals.mean(0)) if np.linalg.norm(normals.mean(0)) > 1e-6 else axis
    return f


def _turn(points, at, axis):
    """(middle direction, half the angle) that a row of points covers about an axis."""
    w = points - at
    w = w - np.outer(w @ axis, axis)
    w = w[np.linalg.norm(w, axis=1) > TOL]
    if len(w) < 2:
        return np.zeros(3), 0.0
    x = w[0] / np.linalg.norm(w[0])
    y = np.cross(axis, x)
    t = np.unwrap(np.arctan2(w @ y, w @ x))
    mid = (t[0] + t[-1]) / 2
    return math.cos(mid) * x + math.sin(mid) * y, abs(float(t[-1] - t[0])) / 2


def _coverage(f):
    """How far a curved face goes round its axis: all but the widest gap between its pieces."""
    x = f.turns[0][0]
    y = np.cross(f.axis, x)
    arcs = sorted((math.atan2(v @ y, v @ x) - half, 2 * half) for v, half in f.turns)
    end, gap, after = arcs[0][0] + arcs[0][1], 0.0, arcs[0][0]
    for start, size in arcs[1:] + [(arcs[0][0] + 2 * math.pi, 0.0)]:
        if start - end > gap:
            gap, after = start - end, start
        end = max(end, start + size)
    f.sweep = 2 * math.pi - gap if gap > 1e-6 else 2 * math.pi
    mid = after + f.sweep / 2
    f.middle = (math.cos(mid) * x + math.sin(mid) * y) * (1 if f.outward else -1)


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
    if float(np.linalg.norm(np.cross(*normals))) < SMOOTH:       # back to back: the solid runs out to nothing between the faces
        return "tangent" if float(normals[0] @ normals[1]) > 0 else "convex"
    return "convex" if side < 0 else "concave"


def curve(e):
    """(points, circle, sweep) of a B-rep edge, as Edge wants them."""
    c = BRepAdaptor_Curve(e)
    a, b = c.FirstParameter(), c.LastParameter()
    kind = str(c.GetType()).split("_")[-1].split(":")[0].lower()
    q = c.Circle() if kind == "circle" else None
    if kind not in ("circle", "line", "ellipse"):        # a line or an arc written as a spline
        test, line, q = ShapeAnalysis_CanonicalRecognition(e), gp_Lin(), gp_Circ()
        kind = "line" if test.IsLine(FIT, line) else "circle" if test.IsCircle(FIT, q) else kind
    pts = np.array([_vec(c.Value(a + (b - a) * i / 16)) for i in ((0, 16) if kind == "line" else range(17))])
    if kind != "circle":
        return pts, None, 0.0
    o, r = _vec(q.Location()), q.Radius()
    turn = sum(2 * math.asin(min(1.0, np.linalg.norm(x) / 2 / r)) for x in np.diff(pts, axis=0))
    return pts, (o, _vec(q.Axis().Direction()), r), float(turn)


def same_surface(f, g):
    """Two faces of one surface. The tangent edge between them is only how the file cuts it up."""
    if f.kind != g.kind or f.outward != g.outward or f.kind == "freeform":
        return False
    if f.kind == "plane":
        return parallel(f.normal, g.normal) and abs((g.origin - f.origin) @ f.normal) < TOL
    if f.kind == "sphere":
        return same(f.radius, g.radius) and np.linalg.norm(f.origin - g.origin) < TOL
    if axis_gap(f, g.origin, g.axis) > TOL:
        return False
    if f.kind == "cone":
        at = lambda c, p: c.radius + (p - c.origin) @ c.axis * math.tan(c.half_angle)
        return all(same(at(f, p), at(g, p)) for p in (g.origin, g.origin + 10 * g.axis))
    return same(f.radius, g.radius) and same(f.minor, g.minor) and (f.kind != "torus" or np.linalg.norm(f.origin - g.origin) < TOL)


def _unite(faces):
    """Read faces that are pieces of one surface, side by side, as one. A cylinder is often written as two halves."""
    owner = {id(f): f for f in faces}
    for f in faces:
        group = [f] if owner[id(f)] is f else []
        for g in group:
            for _, x in g.meets("tangent"):
                if owner[id(x)] is x and x is not f and x not in group and same_surface(f, x):
                    owner[id(x)] = f
                    group.append(x)
        if len(group) > 1:
            f.ids = tuple(g.id for g in group)
            f.area, f.shapes = sum(g.area for g in group), [s for g in group for s in g.shapes]
            f.edges = list(dict.fromkeys(e for g in group for e in g.edges))
            if f.turns:
                f.turns = [t for g in group for t in g.turns]
                _coverage(f)
            if f.kind == "sphere":
                f.middle = sum(g.middle for g in group)
    kept = [f for f in faces if owner[id(f)] is f]
    for f in kept:
        for e in f.edges:
            e.faces = tuple(owner[id(g)] for g in e.faces)
    for f in kept:
        f.edges = [e for e in f.edges if e.faces[0] is not e.faces[1]]
    return kept


def build(part):
    """The faces of a Part, in the order of part.json, linked by their edges."""
    shapes = part.faces or {f"f{i}": s for i, s in enumerate(explore(part.shape, TopAbs_FACE), 1)}
    faces, groups, by_hash = [], [], defaultdict(list)
    for ident, shape in shapes.items():
        shape = TopoDS.Face(shape)
        faces.append(_face(ident, shape))
        for e in explore(shape, TopAbs_EDGE):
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
        owners = list({f.id: (f, s, e) for f, s, e in g}.values())
        if len(owners) == 1:
            continue                                     # the seam of a closed face
        (f1, s1, e1), (f2, s2, e2) = owners[:2]
        edge = Edge((f1, f2), _bend(e1, [(s1, e1), (s2, e2)]), *curve(e1))
        f1.edges.append(edge)
        f2.edges.append(edge)
    return _unite(faces)


def loops(edges):
    """Groups of edges that hang together at their ends: the boundary loops of a face."""
    out = []
    for e in edges:
        ends, mine = [e.points[0], e.points[-1]], [e]
        for lp in [lp for lp in out if any(np.linalg.norm(p - q) < TOL for p in ends for q in lp[1])]:
            out.remove(lp)
            mine, ends = lp[0] + mine, lp[1] + ends
        out.append((mine, ends))
    return [lp[0] for lp in out]


def entry(point, d, faces, least=-math.inf):
    """Where a tool moving along `d` through `point` first meets one of these surfaces, as a distance from the point.

    Hits before `least` do not count: a steep neighbour is met far away from the part. The mouth of a hole or pocket is measured here, on its axis, so that a hole in a round shaft starts at the crown."""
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
    return min((t for t in found if t > least), default=None)


def axis_gap(face, point, direction):
    """Distance of a point from the axis line of a face; infinite when the axis is not parallel to `direction`."""
    if face.axis is None or not parallel(face.axis, direction):
        return math.inf
    w = np.asarray(point, float) - face.origin
    return float(np.linalg.norm(w - (w @ face.axis) * face.axis))
