"""Measuring a solid: its faces one by one, and a triangle mesh that answers 'what does a tool see from there?'"""
import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

ANALYTIC = {"plane": "Plane", "cylinder": "Cylinder", "cone": "Cone", "torus": "Torus", "sphere": "Sphere"}


def explore(shape, kind):
    e, out = TopExp_Explorer(shape, kind), []
    while e.More():
        out.append(e.Current())
        e.Next()
    return out


def faces_of(shape):
    return [TopoDS.Face(f) for f in explore(shape, TopAbs_FACE)]


def xyz(p):
    return np.array([p.X(), p.Y(), p.Z()])


def volume_and_centroid(shape):
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g, 1e-7)        # adaptive: the default integration is off by 2e-5 on tilted cuts
    return g.Mass(), xyz(g.CentreOfMass())


def rough_volume(shape):
    """Good to about 3e-5 of the volume, and faster: for comparisons."""
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g, 1e-4)
    return g.Mass()


def box_of(shape):
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)     # from the exact surfaces, without the tolerances added
    return np.array([xyz(b.CornerMin()), xyz(b.CornerMax())])


def moved(shape, rotation, zero=(0, 0, 0)):
    """The shape in new coordinates: rotation @ p - zero."""
    t = gp_Trsf()
    t.SetValues(*np.column_stack([rotation, -np.asarray(zero, float)]).ravel().tolist())
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def kind(adaptor):
    """OpenCASCADE's name of a surface or curve type, such as "plane" or "bsplinesurface"."""
    return str(adaptor.GetType()).split("GeomAbs_")[-1].split(":")[0].rstrip(">").lower()


def area_and_centroid(face):
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, g, 1e-5)
    return {"area": abs(g.Mass()), "centroid": xyz(g.CentreOfMass())}


def describe(face):
    """What the surface of a face is, in numpy vectors; the fields are those of part.json."""
    a = BRepAdaptor_Surface(face)
    name = kind(a)
    d = {"surface": name if name in ANALYTIC else "freeform"}
    # The normal comes from the derivatives, not from the axis: this is also right for left-handed surfaces.
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    a.D1((a.FirstUParameter() + a.LastUParameter()) / 2, (a.FirstVParameter() + a.LastVParameter()) / 2, p, du, dv)
    n = np.cross(xyz(du), xyz(dv)) * (-1 if face.Orientation() == TopAbs_REVERSED else 1)
    n, p = n / (np.linalg.norm(n) or 1), xyz(p)
    if d["surface"] == "freeform":
        if name == "surfaceofrevolution":
            q = a.AxeOfRevolution()
            d["revolved"] = (xyz(q.Location()), xyz(q.Direction()))
        return {**d, "info": {"type": name}}
    s = getattr(a, ANALYTIC[name])()
    if name == "plane":
        return {**d, "normal": n, "origin": xyz(s.Location())}
    o = xyz(s.Position().Location())
    axis = xyz(s.Position().Direction())
    away = p - o if name == "sphere" else p - o - axis * ((p - o) @ axis)       # from the axis, or from the centre
    if name == "torus":
        away = p - o - away / np.linalg.norm(away) * s.MajorRadius()            # from the centre of the tube
        d.update(radius=s.MajorRadius(), minor_radius=s.MinorRadius())
    elif name == "cone":
        half = np.degrees(s.SemiAngle())                                        # always given as widening along `axis`
        axis = axis if half > 0 else -axis
        radius = s.RefRadius()
        if radius < 1e-6:                                                       # placed at its tip, which STEP allows
            o, radius = o + axis * ((p - o) @ axis), np.linalg.norm(away)
        d.update(radius=radius, half_angle=abs(half))
    else:
        d.update(radius=s.Radius())
    return {**d, "axis": axis, "origin": o, "outward": bool(n @ away > 0)}


def surface_points(face):
    """Exact points of a surface, over the parameter range of the face; the outer rim of a torus is always among them."""
    a = BRepAdaptor_Surface(face)
    v0, v1 = a.FirstVParameter(), a.LastVParameter()
    nv = 2 if kind(a) in ("cylinder", "cone") else 9                # the widest place of a cone is at an end
    vs = [*np.linspace(v0, v1, nv), *(k * np.pi for k in range(-4, 5) if v0 < k * np.pi < v1)]
    return np.array([xyz(a.Value(u, v)) for u in np.linspace(a.FirstUParameter(), a.LastUParameter(), 37) for v in vs])


def _merged(points, shift=0.0):
    """A number for every point, the same for points in the same place."""
    key = np.floor(points * 1e4 + 0.5 + shift).astype(np.int64) @ np.array([1, 0x9E3779B97F4A7C1, 0x165667B19E3779F9])
    return np.unique(key, return_inverse=True)[1]               # one hashed number each: much faster than comparing rows


def gap_around(points):
    """The widest angle, seen from the origin, without any of these 2D points."""
    if not len(points):
        return 2 * np.pi
    angles = np.sort(np.arctan2(points[:, 1], points[:, 0]))
    return float(np.diff(np.append(angles, angles[0] + 2 * np.pi)).max())


def reach(shape, o, axis):
    """The exact radius of the round about a line that encloses the solid. The farthest point is always on an edge, but for
    turned faces and spheres, which the caller looks at himself."""
    far = 0.0
    for e in explore(shape, TopAbs_EDGE):
        c = BRepAdaptor_Curve(TopoDS.Edge(e))
        lo, hi = c.FirstParameter(), c.LastParameter()
        for _ in range(4):                                          # closing in on the farthest of 17 points
            ts = np.linspace(lo, hi, 17)
            r = np.linalg.norm(np.cross([xyz(c.Value(float(t))) - o for t in ts], axis), axis=1)
            k = int(np.argmax(r))
            lo, hi, far = ts[max(k - 1, 0)], ts[min(k + 1, 16)], max(far, float(r[k]))
    return far


class Mesh:
    """Triangles of the whole solid; `owner` is the index of the face of each. Good to about 1 % on curved faces."""

    def __init__(self, shape, fine=False):
        faces, size = faces_of(shape), float(np.linalg.norm(np.ptp(box_of(shape), axis=0)))
        if fine:
            BRepTools.Clean_s(shape)                    # or the coarse triangles would be kept
        BRepMesh_IncrementalMesh(shape, size * (2e-4 if fine else 1e-3), False, 0.1 if fine else 0.25, False)
        points, tris, owner, base = [], [], [], 0
        for i, face in enumerate(faces):
            loc = TopLoc_Location()
            t = BRep_Tool.Triangulation_s(face, loc)
            if t is None or not t.NbTriangles():
                continue
            nodes = np.array([t.Node(k).Coord() for k in range(1, t.NbNodes() + 1)])
            if not loc.IsIdentity():
                m = loc.Transformation()
                m = np.array([[m.Value(r, k) for k in range(1, 5)] for r in range(1, 4)])
                nodes = nodes @ m[:, :3].T + m[:, 3]
            points.append(nodes)
            new = np.array([t.Triangle(k).Get() for k in range(1, t.NbTriangles() + 1)]) + base - 1
            tris.append(new[:, ::-1] if face.Orientation() == TopAbs_REVERSED else new)
            owner += [i] * len(new)
            base += t.NbNodes()
        self.points, self.nodes, self.owner = np.vstack(points), np.vstack(tris), np.array(owner)
        self.corners = self.points[self.nodes]
        self.centres = self.corners.mean(axis=1)
        n = np.cross(self.corners[:, 1] - self.corners[:, 0], self.corners[:, 2] - self.corners[:, 0])
        length = np.linalg.norm(n, axis=1)
        self.areas, self.normals = length / 2, n / np.maximum(length, 1e-12)[:, None]
        self.tris = _merged(self.points)[self.nodes]    # corners shared between faces have the same number here

    def opening(self):
        """Length in mm of the triangle edges without a partner running the other way: 0 for a closed body whose faces are all
        turned right. A length, not a count, and a partner may be a longer or a shorter edge: points of the mesh that lie
        closer together than its rounding, or that only one of two faces has, are no hole in the solid."""
        alone = True
        for shift in (0.0, 0.5):                        # twice, so that no point is lost at a limit of the rounding
            tris = _merged(self.points, shift)[self.nodes]
            a, b = tris.ravel(), np.roll(tris, -1, axis=1).ravel()
            n = int(tris.max()) + 1
            alone = alone & (a != b) & ~np.isin(a * n + b, b * n + a)
        a, b = self.corners.reshape(-1, 3)[alone], np.roll(self.corners, -1, axis=1).reshape(-1, 3)[alone]
        length = np.linalg.norm(b - a, axis=1)
        a, b, length = a[length > 1e-9], b[length > 1e-9], length[length > 1e-9]
        way, total = (b - a) / length[:, None], 0.0
        for m, w, size in zip((a + b) / 2, way, length):
            back = way @ w < -0.99
            along = np.clip(np.einsum("ij,ij->i", m - a, way), 0, length)
            if not np.any(back & (np.linalg.norm(a + along[:, None] * way - m, axis=1) < 0.01)):
                total += float(size)
        return total

    def volume(self):
        return float(np.einsum("ij,ij", self.corners[:, 0], np.cross(self.corners[:, 1], self.corners[:, 2]))) / 6

    def sunk(self, face, normal, origin):
        """True if other material rises from the border of this plane: a floor or a shoulder, not a chamfer or an outside."""
        mine, others = self.tris[self.owner == face], self.owner != face
        shared = np.isin(self.tris[others], mine)
        up = (self.corners[others] - origin) @ normal
        return bool(np.any(up[shared.sum(axis=1) == 2] > 1e-3))

    def sections(self, frame, origin, faces, levels=64):
        """Cut the solid square to the third row of `frame`; -> for each cut its area, and whether its outline is turned: the
        material farthest from the axis through `origin` belongs to `faces` and leaves no gap of a third of a turn."""
        c = (self.corners - origin) @ frame.T
        h, mine = c[:, :, 2], np.isin(self.owner, faces)
        normal = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        areas, turned = np.zeros(levels), np.zeros(levels, bool)
        for k, z in enumerate(h.min() + np.ptp(h) * (np.arange(levels) + 0.437) / levels):
            up = h > z
            cut = np.flatnonzero(up.any(axis=1) & ~up.all(axis=1))
            q, one = c[cut], (up[cut].sum(axis=1) == 1)[:, None]
            alone = np.argmax(up[cut] == one, axis=1)               # the corner on its own side of the cut
            a, b, d = (q[np.arange(len(cut)), (alone + j) % 3] for j in range(3))
            p1, p2 = ((a + (e - a) * ((z - a[:, 2]) / (e[:, 2] - a[:, 2]))[:, None])[:, :2] for e in (b, d))
            t = p2 - p1
            left = np.sign(t[:, 1] * normal[cut, 0] - t[:, 0] * normal[cut, 1])     # material on the left of the outline
            areas[k] = ((p1[:, 0] * p2[:, 1] - p1[:, 1] * p2[:, 0]) * left).sum() / 2
            ends, own = np.vstack([p1, p2]), np.tile(mine[cut], 2)
            r = np.linalg.norm(ends, axis=1)
            turned[k] = len(r) and gap_around(ends[own & (r > 0.985 * r.max())]) < 2 * np.pi / 3
        return areas, turned

    def along(self, frame, points):
        """Look at the solid along the third row of `frame`, through `points` (given in that frame).

        -> for each point the highest and the lowest surface over it, and the length of solid material in that column."""
        c = self.corners @ frame.T
        a, ab, ac = c[:, 0], c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
        det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        use = np.abs(det) > 1e-9 * np.abs(det).max()    # triangles seen edge-on cover nothing
        c, a, ab, ac, det = c[use], a[use], ab[use], ac[use], det[use]
        lo, hi = c.min(axis=1), c.max(axis=1)
        top, low, solid = np.full(len(points), -np.inf), np.full(len(points), np.inf), np.zeros(len(points))
        # Points that lie close together are done together, against only the triangles whose box they can meet.
        cell = np.floor((points - points.min(axis=0)) / (np.ptp(points, axis=0).max() / 8 + 1e-12)).astype(int)
        order = np.lexsort((cell[:, 1], cell[:, 0]))
        for part in np.split(order, np.flatnonzero(np.any(np.diff(cell[order], axis=0), axis=1)) + 1):
            q = points[part]
            near = np.flatnonzero(np.all((lo[:, :2] <= q.max(axis=0)) & (hi[:, :2] >= q.min(axis=0)), axis=1))
            if not len(near):
                continue
            x, y = (q[:, k, None] - a[near, k] for k in (0, 1))
            p, r, d = ab[near], ac[near], det[near]
            u, v = (x * r[:, 1] - y * r[:, 0]) / d, (y * p[:, 0] - x * p[:, 1]) / d
            hit = (u >= 0) & (v >= 0) & (u + v <= 1)
            z = a[near, 2] + u * p[:, 2] + v * r[:, 2]
            top[part] = np.where(hit, z, -np.inf).max(axis=1)
            low[part] = np.where(hit, z, np.inf).min(axis=1)
            solid[part] = np.where(hit, z * np.sign(d), 0).sum(axis=1)              # out minus in
        return top, low, np.where(np.isfinite(top), np.clip(solid, 0, np.maximum(top - low, 0)), 0)
