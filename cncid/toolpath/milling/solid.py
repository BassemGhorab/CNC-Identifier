"""The finished solid as area milling needs it: its shadow above a height, its flat floors, and outlines with true arcs."""
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient

from .curves import Seg

CHORD = 0.0035      # deflection of the mesh; its corners lie on the true surface
FIT = 1.5e-3         # distance of mesh corners from an arc put through them


def triangles(shape):
    """(n, 3, 3) corners of a fine mesh in PART coordinates, counter-clockwise seen from outside, and the number of the
    face (1 for f1) of each."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    shape = BRepBuilderAPI_Copy(shape, True, False).Shape()         # the mesh would otherwise stay on the caller's shape
    BRepMesh_IncrementalMesh(shape, CHORD, False, 0.35, True)
    out, number, faces = [], [], TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        face, place = TopoDS.Face(faces.Current()), TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, place)
        if mesh is not None:
            move = place.Transformation()
            nodes = np.array([(p.X(), p.Y(), p.Z()) for p in (mesh.Node(i).Transformed(move) for i in range(1, mesh.NbNodes() + 1))])
            index = np.array([mesh.Triangle(i).Get() for i in range(1, mesh.NbTriangles() + 1)]) - 1
            out.append(nodes[index[:, ::-1] if face.Orientation() == TopAbs_REVERSED else index])
        else:
            out.append(np.empty((0, 3, 3)))
        number.append(np.full(len(out[-1]), len(number) + 1))
        faces.Next()
    return np.vstack(out), np.concatenate(number)


class View:
    """The solid seen along the tool axis of one plane."""

    def __init__(self, mesh, m):
        tris, face = mesh
        t = tris @ m[:, :3].T + m[:, 3]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        size = np.linalg.norm(n, axis=1)
        up = n[:, 2] > 1e-7 * np.maximum(size, 1e-12)               # whatever is above a height has such a face above it
        self.all, self.tris = t, t[up]
        self.face, self.normal = face[up], n[up] / size[up][:, None]
        self.low, self.high = self.tris[:, :, 2].min(1), self.tris[:, :, 2].max(1)
        self.flat = self.high - self.low < 1e-6
        self.shadows = {}

    def floors(self, limit=None):
        """Heights of the flat faces that look at the tool."""
        t = self.tris[self.flat]
        if limit is not None and len(t):
            lo, hi = t[:, :, :2].min(1), t[:, :, :2].max(1)
            t = t[(lo[:, 0] < limit[2]) & (hi[:, 0] > limit[0]) & (lo[:, 1] < limit[3]) & (hi[:, 1] > limit[1])]
        return sorted({round(float(z), 5) for z in t[:, 0, 2]}, reverse=True)

    def shadow(self, z):
        """Outline of everything of the solid that lies above z."""
        key = round(z, 6)
        if key not in self.shadows:
            higher = min((k for k in self.shadows if k > key), default=None)        # only what lies between is new
            use = self.high > z if higher is None else (self.high > z) & (self.low < higher)
            parts = [] if higher is None else [self.shadows[higher]]
            parts += [joined(self.tris[use & (self.face == f)], z) for f in np.unique(self.face[use])]
            self.shadows[key] = tidy(shapely.union_all([p for p in parts if not p.is_empty], grid_size=1e-5)) if parts else Polygon()
        return self.shadows[key]

    def covered(self, z, shape):
        """Area of a small shape that lies under something of the solid above z."""
        x0, y0, x1, y1 = shape.bounds
        t = self.tris[self.high > z]
        t = t[(t[:, :, 0].min(1) < x1) & (t[:, :, 0].max(1) > x0) & (t[:, :, 1].min(1) < y1) & (t[:, :, 1].max(1) > y0)]
        parts = shapely.intersection(_above(t, z), shape)
        return shapely.union_all(parts[shapely.area(parts) > 0], grid_size=1e-6).area


def joined(tris, z):
    """Outline of the part above z of one face, whose triangles normally lie side by side when seen from above."""
    polys = _above(tris, z)
    size = shapely.area(polys)
    polys, size = polys[size > 1e-10], size[size > 1e-10]
    if not len(polys):
        return Polygon()
    try:
        g = shapely.coverage_union_all(polys)                       # quick, but only right without overlaps
        if g.is_valid and abs(g.area - size.sum()) < 1e-6 * (1 + size.sum()):
            return g
    except shapely.GEOSException:
        pass
    return shapely.union_all(polys, grid_size=1e-5)


def _above(tris, z):
    """What of each triangle is above z, seen from above. Neighbours get exactly the same corner on their common edge."""
    up = tris[:, :, 2] >= z
    count, out = up.sum(1), [shapely.polygons(tris[up.all(1)][:, :, :2])]
    for n in (1, 2):                                                # turn them so that corner 0 is the one that differs
        t, u = tris[count == n], up[count == n]
        if len(t):
            first = (u if n == 1 else ~u).argmax(1)
            t = np.take_along_axis(t, ((first[:, None] + [0, 1, 2]) % 3)[:, :, None], 1)
            ab, ac = _at_height(t[:, 0], t[:, 1], z), _at_height(t[:, 0], t[:, 2], z)
            out.append(shapely.polygons(np.stack([t[:, 0, :2], ab, ac] if n == 1 else [ab, t[:, 1, :2], t[:, 2, :2], ac], 1)))
    return np.concatenate(out)


def _at_height(a, b, z):
    swap = (a[:, 0] > b[:, 0]) | (a[:, 0] == b[:, 0]) & ((a[:, 1] > b[:, 1]) | (a[:, 1] == b[:, 1]) & (a[:, 2] > b[:, 2]))
    p, q = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
    return p[:, :2] + (q - p)[:, :2] * ((z - p[:, 2]) / (q[:, 2] - p[:, 2]))[:, None]


def polygons(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and not p.is_empty]


def tidy(g):
    """Without specks, pinholes and needless points."""
    keep = [Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area > 1e-3]) for p in polygons(g) if p.area > 1e-3]
    return MultiPolygon(keep).simplify(2e-5) if keep else Polygon()


def thick(g, width=0.03):
    """Without anything thinner than twice this width."""
    g = g.buffer(-width, join_style="mitre")
    return g.buffer(width * 1.01, join_style="mitre") if not g.is_empty else Polygon()


def outlines(g, fit=FIT):
    """Contours of lines and arcs around the polygons, with the space OUTSIDE them on the left."""
    loops = []
    for p in polygons(g):
        p = orient(p, -1)
        loops += [_with_arcs(np.array(ring.coords)[:-1] @ [1, 1j], fit) for ring in (p.exterior, *p.interiors)]
    return [loop for loop in loops if len(loop) > 1]


def _with_arcs(p, fit):
    """Runs of points on a common circle become arcs."""
    p = p[np.abs(p - np.roll(p, 1)) > 1e-6]
    n = len(p)
    if n < 3:
        return []
    bend = np.abs(np.angle((np.roll(p, -1) - p) / (p - np.roll(p, 1))))
    p = np.roll(p, -int(np.argmax(bend)))
    p = np.append(p, p[0])
    out, i = [], 0
    while i < n:
        best, j, jump = None, i + 3, 1
        while j <= n:                                               # try longer and longer runs, then close in
            c = _circle(p[i:j + 1], fit)
            if c is not None:
                best, j, jump = (j, c), j + jump, 2 * jump
            elif jump > 1:
                j, jump = best[0] + 1, 1
                if _circle(p[i:j + 1], fit) is None:
                    break
            else:
                break
            if j > n and best[0] < n:
                j, jump = best[0] + 1, 1
        if best:
            j, c = best
            out.append(Seg(complex(p[i]), complex(p[j]), complex(c), bool(((p[i] - c).conjugate() * (p[i + 1] - c)).imag > 0)))
            i = j
        else:
            out.append(Seg(complex(p[i]), complex(p[i + 1])))
            i += 1
    return out


def _circle(q, fit):
    """Centre of the circle through the ends that fits all points of q, or None."""
    mid, n = (q[0] + q[-1]) / 2, 1j * (q[-1] - q[0])
    if abs(n) < 1e-6:
        return None
    n /= abs(n)
    v = q[1:-1] - mid
    along = 2 * (v * n.conjugate()).real
    if (along @ along) < 1e-12:
        return None
    c = mid + n * float(along @ (np.abs(v) ** 2 - abs(q[0] - mid) ** 2) / (along @ along))
    r = abs(q[0] - c)
    if r > 3000 or np.abs(np.abs(q - c) - r).max() > fit or (np.abs(np.diff(q)) ** 2).max() > 8 * r * (1.2 * CHORD + fit):
        return None
    turn = np.angle((q[1:] - c) / (q[:-1] - c))
    return c if np.abs(turn).sum() < 3.0 and ((turn > 0).all() or (turn < 0).all()) else None
