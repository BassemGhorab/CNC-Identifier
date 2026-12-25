"""Some CAD systems write every surface as a spline. The planes, cylinders, cones, spheres and tori among them are found
again here and the solid is rebuilt on the real ones, because the later stages work with radii and axes.

OpenCASCADE's own recognition misses about half of the exact cases, so the fits are done here: they are least squares
on points and normals. OpenCASCADE does the rebuilding."""
import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.Geom import (Geom_Circle, Geom_ConicalSurface, Geom_CylindricalSurface, Geom_Line, Geom_Plane,
                      Geom_SphericalSurface, Geom_ToroidalSurface)
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line, GeomAbs_Plane, GeomAbs_Sphere
from OCP.GeomProjLib import GeomProjLib
from OCP.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt, gp_Vec
from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Shape
from OCP.TopAbs import (TopAbs, TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_SHELL,
                        TopAbs_SOLID, TopAbs_WIRE)
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shell, TopoDS_Solid, TopoDS_Vertex, TopoDS_Wire

from .measure import ANALYTIC, area_and_centroid, describe, explore, faces_of, kind, rough_volume, xyz

TOL = 1e-3                  # mm: how far the spline may be from the simple shape
ASTRAY = 1e-3               # mm: an edge drawn further than this beside itself on a face is drawn again


# ---- finding the simple shape

def _circle(uv):
    """Best circle through 2D points -> (centre, radius)."""
    a = np.column_stack([2 * uv, np.ones(len(uv))])
    s = np.linalg.lstsq(a, (uv ** 2).sum(axis=1), rcond=None)[0]
    return s[:2], float(np.sqrt(max(s[2] + s[:2] @ s[:2], 0)))


def _least(a):
    """The unit vector v for which a @ v is smallest. (The small matrix, as LAPACK's SVD of the long one starts threads.)"""
    return np.linalg.eigh(a.T @ a)[1][:, 0]


def _basis(axis):
    x = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(axis, x)])


def _ax3(o, z):
    x = _basis(z)[0]
    return gp_Ax3(gp_Pnt(*o.tolist()), gp_Dir(*z.tolist()), gp_Dir(*x.tolist()))


def fit(p, n):
    """Points and outward normals -> (Geom surface, whether its own normal points outwards), or None if it is free-form."""
    middle = p.mean(axis=0)
    q, size = p - middle, float(np.linalg.norm(np.ptp(p, axis=0)))

    def good(error, normals):
        """The points must lie on the shape and the normals must agree with it, or a flat piece of a big spline would pass."""
        return np.abs(error).max() < TOL and np.abs((normals * n).sum(axis=1)).min() > 0.9999

    mean = n.mean(axis=0)
    if np.linalg.norm(mean) > 0.5:
        z = _least(q)
        z = z if z @ mean > 0 else -z
        if good(q @ z, np.tile(z, (len(p), 1))):
            return Geom_Plane(_ax3(middle, z)), True

    spread = _least(n - mean)                          # n . axis is the same all over a cylinder or cone
    tilt = float(mean @ spread)
    if abs(tilt) < 1e-5:
        b = _basis(spread)
        centre, r = _circle(q @ b.T)
        away = q @ b.T - centre
        length = np.linalg.norm(away, axis=1)
        if r < 100 * size and good(length - r, away @ b / length[:, None]):
            return Geom_CylindricalSurface(_ax3(middle + centre @ b, spread), r), _outward(away @ b, n)
    elif abs(tilt) < 0.99999 and np.ptp(n @ spread) < 1e-4:         # all tangent planes of a cone meet in its tip
        tip = np.linalg.lstsq(n, (n * q).sum(axis=1), rcond=None)[0]
        z = spread if np.mean((q - tip) @ spread) > 0 else -spread
        h, half = (q - tip) @ z, float(np.arcsin(min(1.0, abs(tilt))))
        away = q - tip - h[:, None] * z
        r = np.linalg.norm(away, axis=1)
        if h.min() > -TOL:
            use = r > 1e-6 * size
            normal = np.where(use[:, None], away / np.where(use, r, 1)[:, None] * np.cos(half) - z * np.sin(half), n)
            if good(r * np.cos(half) - h * np.sin(half), normal):
                at = float(h.max())
                return Geom_ConicalSurface(_ax3(middle + tip + at * z, z), half, float(at * np.tan(half))), _outward(away, n)

    a = np.column_stack([2 * q, np.ones(len(q))])
    s = np.linalg.lstsq(a, (q ** 2).sum(axis=1), rcond=None)[0]
    centre, r = s[:3], float(np.sqrt(max(s[3] + s[:3] @ s[:3], 0)))
    length = np.linalg.norm(q - centre, axis=1)
    if r < 100 * size and good(length - r, (q - centre) / length[:, None]):
        return Geom_SphericalSurface(_ax3(middle + centre, np.array([0, 0, 1.0])), r), _outward(q - centre, n)

    # Every normal of a turned surface meets its axis: that is linear in the axis' direction and its moment.
    lines = np.column_stack([np.cross(q / size, n), n])
    v = _least(lines)
    if np.linalg.norm(v[:3]) > 1e-6:
        z, m = v[:3] / np.linalg.norm(v[:3]), v[3:] / np.linalg.norm(v[:3]) * size
        o = np.cross(z, m)
        h = (q - o) @ z
        away = q - o - h[:, None] * z
        r = np.linalg.norm(away, axis=1)
        (big, level), small = _circle(np.column_stack([r, h]))
        if big > small and big < 100 * size and r.min() > 0:
            tube = q - (o + level * z + big * away / r[:, None])
            length = np.linalg.norm(tube, axis=1)
            if good(length - small, tube / length[:, None]):
                return Geom_ToroidalSurface(_ax3(middle + o + level * z, z), float(big), small), _outward(tube, n)
    return None


def _outward(away, n):
    return bool((away * n).sum() > 0)


def _surface(face):
    a = BRepAdaptor_Surface(face)
    p, du, dv, points, normals = gp_Pnt(), gp_Vec(), gp_Vec(), [], []
    sign = -1 if face.Orientation() == TopAbs_REVERSED else 1
    for u in np.linspace(a.FirstUParameter(), a.LastUParameter(), 15):
        for v in np.linspace(a.FirstVParameter(), a.LastVParameter(), 9):
            a.D1(float(u), float(v), p, du, dv)
            points.append(p.Coord())
            normals.append(du.Crossed(dv).Coord())
    normals = sign * np.array(normals)
    length = np.linalg.norm(normals, axis=1)
    use = length > 1e-6 * length.max()                              # there is no normal at the tip of a cone
    if use.sum() < 20:
        return None
    found = fit(np.array(points)[use], normals[use] / length[use, None])
    if found and isinstance(found[0], Geom_SphericalSurface):
        return _turned(face, found[0]), found[1]
    seam = _seam(face)
    if found and seam is not None and not isinstance(found[0], Geom_Plane):     # it must run where the new surface closes
        at = found[0].Position()
        x = xyz(seam) - xyz(at.Location())
        if np.linalg.norm(np.cross(x, xyz(at.Direction()))) > TOL:
            found[0].SetPosition(gp_Ax3(at.Location(), at.Direction(), gp_Dir(*x.tolist())))
    return found


def _seam(face):
    """A point on the edge along which a closed face meets itself."""
    for wire in explore(face, TopAbs_WIRE):
        members = explore(wire, TopAbs_EDGE)
        for e in members:
            if sum(e.IsSame(o) for o in members) == 2:
                c = BRepAdaptor_Curve(TopoDS.Edge(e))
                return c.Value((c.FirstParameter() + c.LastParameter()) / 2)
    return None


def _rims(face):
    """The edges round a face, without those along which it meets itself."""
    out = []
    for wire in explore(face, TopAbs_WIRE):
        members = [TopoDS.Edge(e) for e in explore(wire, TopAbs_EDGE)]
        out += [e for e in members if not BRep_Tool.Degenerated_s(e) and sum(e.IsSame(o) for o in members) == 1]
    return out


def _along(edge, count):
    c = BRepAdaptor_Curve(edge)
    return np.array([xyz(c.Value(float(t))) for t in np.linspace(c.FirstParameter(), c.LastParameter(), count)])


def _cap(face):
    """(axis, point) of a face of a sphere that ends in one flat circle: through its middle, towards the face, and where its
    edge begins. None for any other face."""
    wires = [w for w in explore(face, TopAbs_WIRE) if explore(w, TopAbs_EDGE)]
    rims = _rims(face)
    if len(wires) != 1 or not rims:
        return None
    p = np.vstack([_along(e, 25) for e in rims])
    middle = p.mean(axis=0)
    z = _least(p - middle)
    if np.abs((p - middle) @ z).max() > TOL or not all(_ends(a)[1].IsSame(_ends(b)[0]) for a, b in zip(rims, rims[1:] + rims[:1])):
        return None
    side = (area_and_centroid(face)["centroid"] - middle) @ z
    return (z if side > 0 else -z), xyz(BRep_Tool.Pnt_s(_ends(rims[0])[0]))


def _ends(edge):
    """First and last vertex on the way round the face."""
    return TopExp.FirstVertex_s(edge, True), TopExp.LastVertex_s(edge, True)


def _turned(face, sphere):
    """The same sphere with its poles where they do no harm: close to a pole the 2D curves of the edges are crowded, and
    OpenCASCADE draws them wrong there by up to millimetres."""
    cap, centre = _cap(face), xyz(sphere.Location())
    if cap is None:
        return sphere
    z, start = cap
    x = start - centre
    x -= (x @ z) * z
    if np.linalg.norm(x) < TOL:
        return sphere
    return Geom_SphericalSurface(gp_Ax3(sphere.Location(), gp_Dir(*z.tolist()), gp_Dir(*x.tolist())), sphere.Radius())


def astray(face):
    """How far the 2D curves of a face run beside its edges, in mm."""
    a, worst = BRepAdaptor_Surface(face), 0.0
    if a.GetType() == GeomAbs_Plane:
        return worst                                                # it has none
    for edge in map(TopoDS.Edge, explore(face, TopAbs_EDGE)):
        flat = None if BRep_Tool.Degenerated_s(edge) else BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
        if flat is None:
            continue
        c = BRepAdaptor_Curve(edge)
        for t in np.linspace(c.FirstParameter(), c.LastParameter(), 41).tolist():
            uv = flat.Value(t)
            worst = max(worst, c.Value(t).Distance(a.Value(uv.X(), uv.Y())))
    return worst


# ---- building the solid again

def _edge(edge, tol):
    """The same edge on a line or a circle if it is one, otherwise on its old curve; without any 2D curves."""
    c = BRepAdaptor_Curve(edge)
    first, last = c.FirstParameter(), c.LastParameter()
    p = _along(edge, 25)
    q = p - p[0]
    curve = None
    along = q[-1] / (np.linalg.norm(q[-1]) or 1)
    off = np.linalg.norm(q - np.outer(q @ along, along), axis=1).max()
    if c.GetType() in (GeomAbs_Line, GeomAbs_Circle):
        curve = BRep_Tool.Curve_s(edge, 0.0, 0.0)
    elif np.linalg.norm(q[-1]) > 1e-6 and off < TOL:
        curve, first, last = Geom_Line(gp_Pnt(*p[0].tolist()), gp_Dir(*along.tolist())), 0.0, float(np.linalg.norm(q[-1]))
        tol += off
    else:
        z = np.cross(q[1:-1], q[2:]).sum(axis=0)                    # square to the curve, which turns left about it
        z /= np.linalg.norm(z) or 1
        b = _basis(z)
        centre, r = _circle(q @ b.T)
        off = max(np.abs(q @ z).max(), np.abs(np.linalg.norm(q @ b.T - centre, axis=1) - r).max())
        if off < TOL and np.linalg.norm(z) > 0.5:
            o = p[0] + centre @ b
            x = p[0] - o
            y = np.cross(z, x)
            turn = np.unwrap(np.arctan2((p - o) @ y, (p - o) @ x))[-1]
            if turn > 0:
                curve = Geom_Circle(gp_Ax2(gp_Pnt(*o.tolist()), gp_Dir(*z.tolist()), gp_Dir(*x.tolist())), r)
                first, last = 0.0, float(turn)
                tol += off
    build, new = BRep_Builder(), TopoDS_Edge()
    build.MakeEdge(new, curve or BRep_Tool.Curve_s(edge, 0.0, 0.0), tol)
    forward = TopoDS.Edge(edge.Oriented(TopAbs_FORWARD))
    for v, way in ((TopExp.FirstVertex_s(forward), TopAbs_FORWARD), (TopExp.LastVertex_s(forward), TopAbs_REVERSED)):
        build.UpdateVertex(v, tol)
        build.Add(new, v.Oriented(way))
    build.Range(new, first, last)
    return new


def _rebuilt(face, found, edges):
    """`face` on the surface `found`, bounded by the new edges, with their 2D curves."""
    surface, outwards = found
    build, new = BRep_Builder(), TopoDS_Face()
    build.MakeFace(new, surface, 1e-6)
    cap = isinstance(surface, Geom_SphericalSurface) and _cap(face) is not None
    rims, pointed = _rims(face), isinstance(surface, (Geom_SphericalSurface, Geom_ConicalSurface))
    for wire in explore(face, TopAbs_WIRE):
        w = TopoDS_Wire()
        build.MakeWire(w)
        for e in map(TopoDS.Edge, explore(wire, TopAbs_EDGE)):
            if not BRep_Tool.Degenerated_s(e):                      # ShapeFix puts these back where they are needed
                if any(e.IsSame(r) for r in rims):
                    if pointed:
                        _draw(edges.of(e), surface, new)
                elif cap:
                    continue
                way = e.Orientation() if outwards else TopAbs.Complement_s(e.Orientation())
                build.Add(w, edges.of(e).Oriented(way))
        if cap:                                                     # the seam runs from the rim to the pole
            seam = _meridian(surface, _ends(rims[0])[0], BRep_Tool.Tolerance_s(edges.of(rims[0])))
            for way in (TopAbs_FORWARD, TopAbs_REVERSED):
                build.Add(w, seam.Oriented(way))
        w.Closed(True)
        build.Add(new, w)
    fix = ShapeFix_Face(new)
    fix.Perform()
    out = explore(fix.Result(), TopAbs_FACE)
    if len(out) != 1:
        return None
    return TopoDS.Face(out[0] if outwards else out[0].Oriented(TopAbs_REVERSED))


def _meridian(sphere, start, tol):
    """The edge from a vertex on the sphere to its pole."""
    at, first = sphere.Position(), xyz(BRep_Tool.Pnt_s(start)) - xyz(sphere.Location())
    z = xyz(at.Direction())
    normal = np.cross(z, first)
    turn = float(np.arctan2(np.linalg.norm(normal), z @ first))
    circle = Geom_Circle(gp_Ax2(at.Location(), gp_Dir(*(-normal).tolist()), gp_Dir(*first.tolist())), sphere.Radius())
    build, new, pole = BRep_Builder(), TopoDS_Edge(), TopoDS_Vertex()
    build.MakeVertex(pole, circle.Value(turn), tol)
    build.MakeEdge(new, circle, tol)
    build.Add(new, start.Oriented(TopAbs_FORWARD))
    build.Add(new, pole.Oriented(TopAbs_REVERSED))
    build.Range(new, 0.0, turn)
    return new


def _draw(edge, surface, face):
    """Give an edge its 2D curve on a face. ShapeFix would do it, but badly near the pole of a sphere or the tip of a cone."""
    c = BRepAdaptor_Curve(edge)
    flat = GeomProjLib.Curve2d_s(BRep_Tool.Curve_s(edge, 0.0, 0.0), c.FirstParameter(), c.LastParameter(), surface, 1e-6)
    if flat is not None:
        BRep_Builder().UpdateEdge(edge, flat, face, BRep_Tool.Tolerance_s(edge))


class _Edges:
    """Old edge -> new edge, made once for the two faces that share it."""

    def __init__(self, tol):
        self.tol, self.known = tol, {}

    def of(self, edge):
        pairs = self.known.setdefault(hash(edge), [])
        new = next((new for old, new in pairs if old.IsSame(edge)), None)
        if new is None:
            new = _edge(edge, self.tol)
            pairs.append((edge, new))
        return new


def recover(solid):
    """-> (solid, number of spline faces that are simple shapes, whether the solid is rebuilt on them). It stays as it was if
    there is nothing to gain or if the new one is not as good.

    Many files hold no 2D curves. The reader then draws them itself, wrongly near the pole of a sphere or the tip of a cone;
    a solid with such faces is rebuilt as well."""
    faces = faces_of(solid)
    found = [None if kind(BRepAdaptor_Surface(f)) in ANALYTIC else _surface(f) for f in faces]
    count = sum(f is not None for f in found)
    crooked = [n for n, f in enumerate(faces) if found[n] is None and astray(f) > ASTRAY]
    for n in crooked:
        a = BRepAdaptor_Surface(faces[n])
        if a.GetType() == GeomAbs_Sphere:
            at = a.Sphere().Position()
            ball = Geom_SphericalSurface(gp_Ax3(at.Location(), at.Direction(), at.XDirection()), a.Sphere().Radius())
            found[n] = _turned(faces[n], ball), describe(faces[n])["outward"]
    for tol in (1e-6, TOL) if count or crooked else ():             # approximated splines need the wider tolerance
        new = _solid(solid, found, tol, 0.05 if crooked else 1e-4)  # with wrong curves the volume was wrong too
        if new is not None:
            return new, count, True
    return solid, count, False


def _solid(solid, found, tol, volume=1e-4):
    build, edges, new = BRep_Builder(), _Edges(tol), TopoDS_Solid()
    build.MakeSolid(new)
    left = iter(found)
    for shell in explore(solid, TopAbs_SHELL):
        body = TopoDS_Shell()
        build.MakeShell(body)
        for face in faces_of(shell):
            same = (BRep_Tool.Surface_s(face), face.Orientation() != TopAbs_REVERSED)
            f = _rebuilt(face, next(left) or same, edges)
            if f is None:
                return None
            build.Add(body, f)
        body.Closed(True)
        build.Add(new, body)
    fix = ShapeFix_Shape(new)
    fix.Perform()
    out = explore(fix.Shape(), TopAbs_SOLID)
    if len(out) != 1 or not BRepCheck_Analyzer(out[0]).IsValid() or abs(rough_volume(out[0]) / rough_volume(solid) - 1) > volume:
        return None
    if max(map(astray, faces_of(out[0]))) > 3 * TOL:                # OpenCASCADE's check does not see this
        return None
    return TopoDS.Solid(out[0])
