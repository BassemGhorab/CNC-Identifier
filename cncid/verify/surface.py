"""Points on the finished solid, taken from the B-rep itself: the reference that the simulated material is compared with."""
import math
from dataclasses import dataclass

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Vec
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

TARGET = 150000             # points per part, at most 1 per 0.6 mm square
DEFLECTION = 0.004          # of the mesh that spreads the points; the points themselves are exact


@dataclass
class Surface:
    ids: list               # face ids
    pts: np.ndarray         # (n, 3)
    normal: np.ndarray      # (n, 3), out of the material
    face: np.ndarray        # (n,) index into ids
    weight: np.ndarray      # (n,) mm2 that the point stands for; 0 on edges
    corners: list           # the sharp inner edges


@dataclass
class Corner:
    faces: tuple            # the two face indices
    line: np.ndarray        # (k, 3) points along the edge, chords within 0.001 mm
    half: float             # half the angle between the faces, on the air side
    index: np.ndarray       # where the same points are in Surface.pts

    def fillet(self, left):
        """Radius of the fillet that leaves `left` mm in the corner itself."""
        return left / (1 / math.sin(self.half) - 1)

    def under(self, radius, pts):
        """Depth of points on the two faces under a fillet of this radius in the corner; 0 beyond its end."""
        reach = radius / math.tan(self.half)
        a, e = self.line[:-1], np.diff(self.line, axis=0)
        s = np.full(len(pts), np.inf)
        for block in np.array_split(np.arange(len(pts)), len(pts) // 2000 + 1):
            w = pts[block, None] - a
            k = np.clip((w * e).sum(2) / (e ** 2).sum(1), 0, 1)
            s[block] = np.sqrt(((w - k[..., None] * e) ** 2).sum(2).min(1))
        return np.where(s < reach, np.hypot(reach - np.minimum(s, reach), radius) - radius, 0.0)

    def length(self):
        return float(np.linalg.norm(np.diff(self.line, axis=0), axis=1).sum())


def _evaluate(face, uv):
    g, p, v = BRepGProp_Face(face), gp_Pnt(), gp_Vec()
    out = np.empty((len(uv), 6))
    for i, (a, b) in enumerate(uv.tolist()):
        g.Normal(a, b, p, v)
        out[i] = p.X(), p.Y(), p.Z(), v.X(), v.Y(), v.Z()
    n = np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
    out[:, 3:] /= np.where(n > 1e-12, n, 1)
    return out


def _mesh(face):
    t = BRep_Tool.Triangulation_s(face, TopLoc_Location())
    if t is None:
        return None
    uv = np.array([[q.X(), q.Y()] for q in (t.UVNode(i) for i in range(1, t.NbNodes() + 1))])
    xyz = np.array([[q.X(), q.Y(), q.Z()] for q in (t.Node(i) for i in range(1, t.NbNodes() + 1))])
    tri = np.array([t.Triangle(i).Get() for i in range(1, t.NbTriangles() + 1)]) - 1
    a, b, c = (xyz[tri[:, k]] for k in range(3))
    return uv, tri, np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


def _edges(face, spacing):
    """Sharp edges of a face: hash -> (points, normals of this face there, directions into this face)."""
    out, e = {}, TopExp_Explorer(face, TopAbs_EDGE)
    while e.More():
        edge = TopoDS.Edge(e.Current())
        e.Next()
        if BRep_Tool.Degenerated_s(edge):
            continue
        key = edge.__hash__()
        if key in out:                                  # the seam of a cylinder
            out[key] = None
            continue
        curve = BRepAdaptor_Curve(edge)
        a, b = curve.FirstParameter(), curve.LastParameter()
        pc = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
        p, d = gp_Pnt(), gp_Vec()

        def along(t):
            out = np.empty((len(t), 6))
            for n, k in enumerate(t.tolist()):
                curve.D1(k, p, d)
                out[n] = p.X(), p.Y(), p.Z(), d.X(), d.Y(), d.Z()
            return out[:, :3], out[:, 3:] / np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
        x, tan = along(np.linspace(a, b, 17))
        length = np.linalg.norm(np.diff(x, axis=0), axis=1).sum()
        bend = np.arccos(np.clip((tan[1:] * tan[:-1]).sum(1), -1, 1)).sum()
        t = np.linspace(a, b, int(min(2000, max(9, length / spacing, math.sqrt(length * bend * 125)))) + 2)
        _, tan = along(t)
        q = [pc.Value(float(k)) for k in t]
        pn = _evaluate(face, np.array([[k.X(), k.Y()] for k in q]))
        out[key] = pn[:, :3], pn[:, 3:], np.cross(pn[:, 3:], -tan if edge.Orientation() == TopAbs_REVERSED else tan)
    return {k: v for k, v in out.items() if v}


def sample(shape, faces, target=None, least=300, seed=1):
    """Random but evenly spread points on every face, plus points along all sharp edges, for both faces."""
    rng = np.random.default_rng(seed)
    BRepMesh_IncrementalMesh(shape, DEFLECTION, False, 0.2, True)
    ids, meshes = list(faces), [_mesh(f) for f in faces.values()]
    lost = [i for i, m in zip(ids, meshes) if m is None or m[2].sum() <= 0]
    if lost:
        raise ValueError(f"cannot sample {', '.join(lost)}")
    spacing = max(0.6 if target is None else 0.0, math.sqrt(sum(m[2].sum() for m in meshes) / (target or TARGET)))
    rows, index, weight, edges, corners, count = [], [], [], {}, [], 0
    for i, (f, (uv, tri, area)) in enumerate(zip(faces.values(), meshes)):
        n = int(max(least, area.sum() / spacing ** 2))
        pick = np.searchsorted(np.cumsum(area), (np.arange(n) + rng.random(n)) / n * area.sum() * (1 - 1e-12))
        s, t = np.sqrt(rng.random(n)), rng.random(n)
        bary = np.stack([1 - s, s * (1 - t), s * t], 1)
        rows.append(_evaluate(f, np.einsum("ij,ijk->ik", bary, uv[tri[pick]])))
        index.append(np.full(n, i))
        weight.append(np.full(n, area.sum() / n))
        count += n
        for key, e in _edges(f, spacing).items():
            edges.setdefault(key, []).append((i, e))
    for pair in edges.values():
        if len(pair) != 2:
            continue
        (i, (p, n1, into)), (j, (q, n2, _)) = pair
        if np.linalg.norm(p[0] - q[0]) > 1e-3 and np.linalg.norm(p[0] - q[-1]) < 1e-3:
            q, n2 = q[::-1], n2[::-1]
        climb = np.median((into * n2).sum(1))           # > 0: face i climbs out of the material of face j
        if abs(climb) < 0.05:
            continue
        if climb > 0:
            bend = math.acos(max(-1.0, min(1.0, float(np.median((n1 * n2).sum(1))))))
            corners.append(Corner((i, j), p, (math.pi - bend) / 2, np.arange(count, count + len(p))))
        for k, normals in ((i, n1), (j, n2)):
            rows.append(np.hstack([p, normals]))
            index.append(np.full(len(p), k))
            weight.append(np.zeros(len(p)))
            count += len(p)
    rows = np.vstack(rows)
    return Surface(ids, rows[:, :3], rows[:, 3:], np.concatenate(index), np.concatenate(weight), corners)


def bounds(shape):
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    lo, hi = b.CornerMin(), b.CornerMax()
    return np.array([[lo.X(), lo.Y(), lo.Z()], [hi.X(), hi.Y(), hi.Z()]])


def dexels(shape, lo, hi, rays=2500, per_ray=16, seed=2):
    """Random points in a box with 'is it inside the solid', and the volume in mm3 that one point stands for."""
    rng = np.random.default_rng(seed)
    side = hi - lo
    nx = max(4, round(math.sqrt(rays * side[0] / side[1])))
    ny = max(4, round(rays / nx))
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    x, y = (lo[k] + (g.ravel() + rng.random(nx * ny)) / n * side[k] for k, g, n in ((0, gx, nx), (1, gy, ny)))
    hit = IntCurvesFace_ShapeIntersector()
    hit.Load(shape, 1e-7)
    pts, inside = [], []
    for a, b in zip(x.tolist(), y.tolist()):
        hit.Perform(gp_Lin(gp_Pnt(a, b, 0), gp_Dir(0, 0, 1)), -1e5, 1e5)
        z = np.sort([hit.WParameter(i) for i in range(1, hit.NbPnt() + 1)])
        z = z[np.diff(z, prepend=-np.inf) > 1e-6]
        q = lo[2] + (np.arange(per_ray) + rng.random(per_ray)) / per_ray * side[2]
        if len(z) % 2 == 0:                             # odd: the ray grazes a face; 1 in a million
            pts.append(np.stack([np.full(per_ray, a), np.full(per_ray, b), q], 1))
            inside.append(np.searchsorted(z, q) % 2 == 1)
    pts = np.vstack(pts)
    return pts, np.concatenate(inside), side.prod() / len(pts)
