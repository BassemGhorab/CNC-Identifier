"""Measuring a solid: its faces one by one, and a triangle mesh that answers 'what does a tool see from there?'"""
import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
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


def volume(shape):
    return volume_and_centroid(shape)[0]


def box_of(shape):
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)     # from the exact surfaces, without the tolerances added
    return np.array([xyz(b.CornerMin()), xyz(b.CornerMax())])


def moved(shape, rotation, zero=(0, 0, 0)):
    """The shape in new coordinates: rotation @ p - zero."""
    t = gp_Trsf()
    t.SetValues(*np.column_stack([rotation, -np.asarray(zero, float)]).ravel().tolist())
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def describe(face):
    """What the surface of a face is, in numpy vectors; the fields are those of part.json plus `centroid`."""
    a, g = BRepAdaptor_Surface(face), GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, g, 1e-7)
    name = str(a.GetType()).split("GeomAbs_")[-1].split(":")[0].rstrip(">").lower()
    d = {"surface": name if name in ANALYTIC else "freeform", "area": abs(g.Mass()), "centroid": xyz(g.CentreOfMass())}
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
        d.update(radius=s.RefRadius(), half_angle=abs(half))
    else:
        d.update(radius=s.Radius())
    return {**d, "axis": axis, "origin": o, "outward": bool(n @ away > 0)}


def surface_points(face, nu=37, nv=9):
    """Exact points of a surface, over the parameter range of the face; the outer rim of a torus is always among them."""
    a = BRepAdaptor_Surface(face)
    v0, v1 = a.FirstVParameter(), a.LastVParameter()
    vs = [*np.linspace(v0, v1, nv), *(k * np.pi for k in range(-4, 5) if v0 < k * np.pi < v1)]
    return np.array([xyz(a.Value(u, v)) for u in np.linspace(a.FirstUParameter(), a.LastUParameter(), nu) for v in vs])


class Mesh:
    """Triangles of the whole solid; `owner` is the index of the face of each. Good to about 1 % on curved faces."""

    def __init__(self, shape, faces, size):
        BRepMesh_IncrementalMesh(shape, size * 1e-3, False, 0.2, False)
        points, tris, owner, base = [], [], [], 0
        for i, face in enumerate(faces):
            loc = TopLoc_Location()
            t = BRep_Tool.Triangulation_s(face, loc)
            if t is None:
                continue
            m = loc.Transformation()
            points += [xyz(t.Node(k).Transformed(m)) for k in range(1, t.NbNodes() + 1)]
            new = [[base + v - 1 for v in t.Triangle(k).Get()] for k in range(1, t.NbTriangles() + 1)]
            tris += [q[::-1] for q in new] if face.Orientation() == TopAbs_REVERSED else new
            owner += [i] * len(new)
            base += t.NbNodes()
        self.points, tris, self.owner = np.array(points), np.array(tris), np.array(owner)
        self.corners = self.points[tris]
        self.centres = self.corners.mean(axis=1)
        self.areas = np.linalg.norm(np.cross(self.corners[:, 1] - self.corners[:, 0], self.corners[:, 2] - self.corners[:, 0]), axis=1) / 2
        _, same = np.unique(np.round(self.points, 5), axis=0, return_inverse=True)
        self.tris = same.reshape(-1)[tris]              # corners shared between faces now have the same number

    def sunk(self, face, normal, origin):
        """True if other material rises from the border of this plane: a floor or a shoulder, not a chamfer or an outside."""
        mine, others = self.tris[self.owner == face], self.owner != face
        shared = np.isin(self.tris[others], mine)
        up = (self.corners[others] - origin) @ normal
        return bool(np.any(up[shared.sum(axis=1) == 2] > 1e-3))

    def along(self, frame, points):
        """Look at the solid along the third row of `frame`, through `points` (given in that frame).

        -> for each point the highest and the lowest surface over it, and the length of solid material in that column."""
        c = self.corners @ frame.T
        a, ab, ac = c[:, 0], c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
        det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        use = np.abs(det) > 1e-9 * np.abs(det).max()    # triangles seen edge-on cover nothing
        a, ab, ac, det = a[use], ab[use], ac[use], det[use]
        top, low, solid = np.full(len(points), -np.inf), np.full(len(points), np.inf), np.zeros(len(points))
        for i in range(0, len(points), 256):
            x, y = (points[i:i + 256, k, None] - a[None, :, k] for k in (0, 1))
            u, v = (x * ac[:, 1] - y * ac[:, 0]) / det, (y * ab[:, 0] - x * ab[:, 1]) / det
            hit = (u >= 0) & (v >= 0) & (u + v <= 1)
            z = a[:, 2] + u * ab[:, 2] + v * ac[:, 2]
            top[i:i + 256] = np.where(hit, z, -np.inf).max(axis=1)
            low[i:i + 256] = np.where(hit, z, np.inf).min(axis=1)
            solid[i:i + 256] = np.where(hit, z * np.sign(det), 0).sum(axis=1)       # out minus in
        return top, low, np.where(np.isfinite(top), np.clip(solid, 0, np.maximum(top - low, 0)), 0)
