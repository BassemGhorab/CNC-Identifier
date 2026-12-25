"""Points on the finished solid, taken from the B-rep itself: the reference that the simulated material is compared with."""
import math
from dataclasses import dataclass

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape, BRepExtrema_IsInFace
from OCP.BRepGProp import BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Vec
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN, TopAbs_REVERSED, TopAbs_SHELL
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

TARGET = 150000             # points per part, at most 1 per 0.6 mm square
BESIDE = 0.05               # mm between an edge and its place on a face: with more, the points would lie beside the face
DEFLECTION = 0.004          # of the mesh that spreads the points; the points themselves are exact


@dataclass
class Surface:
    ids: list               # face ids
    pts: np.ndarray         # (n, 3)
    normal: np.ndarray      # (n, 3), out of the material
    face: np.ndarray        # (n,) index into ids
    weight: np.ndarray      # (n,) mm2 that the point stands for; 0 on edges
    corners: list           # the sharp inner edges

    def table(self):
        return Table(self)


class Table:
    """Boxes that know two surface points in or beside them: a quick, rough answer to 'inside the solid?' near its surface."""

    def __init__(self, surf, cell=0.8):
        self.surf = surf
        self.lo, self.hi = surf.pts.min(0), surf.pts.max(0)
        self.cell = max(cell, float(np.prod(self.hi - self.lo + 4 * cell) / 4e7) ** (1 / 3))
        self.dim = ((self.hi - self.lo) / self.cell).astype(int) + 7
        self.first, self.second = (np.full(self.dim.prod(), -1, np.int32) for _ in range(2))
        at, order = ((surf.pts - self.lo) / self.cell).astype(int) + 3, np.arange(len(surf.pts), dtype=np.int32)
        around = sorted(np.ndindex(3, 3, 3), key=lambda k: -sum(abs(v - 1) for v in k))
        self.members = np.argsort(self._key(at), kind="stable")
        self.starts = np.searchsorted(self._key(at)[self.members], np.arange(self.dim.prod() + 1))
        self.around = np.array(around) - 1
        for table, turn in ((self.first, 1), (self.second, -1)):
            for k in around:                            # the box of the point itself comes last and wins
                table[self._key(at[::turn] + np.array(k) - 1)] = order[::turn]

    def _key(self, at):
        return (at[..., 0] * self.dim[1] + at[..., 1]) * self.dim[2] + at[..., 2]

    def inside(self, pts):
        """(indices of points that may be inside, their rough depths)."""
        ok = np.flatnonzero(((pts > self.lo - self.cell) & (pts < self.hi + self.cell)).all(1))
        k = self._key(((pts[ok] - self.lo) / self.cell + 3).astype(int))
        there = self.first[k] >= 0
        ok, k = ok[there], k[there]
        p, deep = pts[ok], np.full(len(ok), -np.inf)
        for table in (self.first, self.second):
            at = table[k]
            deep = np.maximum(deep, ((self.surf.pts[at] - p) * self.surf.normal[at]).sum(1))
        pick = np.flatnonzero(deep > 1e-3)
        return ok[pick], deep[pick]

    def certain(self, pts):
        """(surface point nearest to each point, depth below its tangent plane): slower and much surer than inside()."""
        best = self._nearest(pts)
        return best, ((self.surf.pts[best] - pts) * self.surf.normal[best]).sum(1)

    def _nearest(self, pts):
        """Index of the surface point nearest to each point, from the 27 boxes around it."""
        out = np.zeros(len(pts), int)
        for k in range(0, len(pts), 20000):
            p = pts[k:k + 20000]
            box = self._key((np.floor((p - self.lo) / self.cell).astype(int) + 3)[:, None] + self.around).ravel()
            count = self.starts[box + 1] - self.starts[box]
            row = np.repeat(np.repeat(np.arange(len(p)), len(self.around)), count)
            k2 = self.members[np.repeat(self.starts[box], count) + np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)]
            d = ((self.surf.pts[k2] - p[row]) ** 2).sum(1)
            order = np.lexsort((d, row))
            first = np.flatnonzero(np.diff(row[order], prepend=-1))
            out[k + row[order[first]]] = k2[order[first]]
        return out


class Solid:
    """The solid itself as the judge of single points.

    OpenCASCADE's classifier is sometimes wrong close to a free-form face, so its answer is held against the normal at the
    nearest surface point; where they differ, rays decide."""

    RAYS = [(0.31, 0.52, 0.80), (-0.71, 0.23, 0.66), (0.12, -0.88, 0.46), (0.57, 0.61, -0.55), (-0.43, -0.37, -0.82)]

    def __init__(self, shape):
        self.state = BRepClass3d_SolidClassifier(shape)
        self.shell = TopExp_Explorer(shape, TopAbs_SHELL).Current()     # to the solid itself an inside point has distance 0
        self.hit = IntCurvesFace_ShapeIntersector()
        self.hit.Load(shape, 1e-7)

    def _crossings(self, p, way):
        self.hit.Perform(gp_Lin(gp_Pnt(*p), gp_Dir(*way)), 0.0, 1e5)
        w = np.sort([self.hit.WParameter(i) for i in range(1, self.hit.NbPnt() + 1)])
        return int((np.diff(w, prepend=-1.0) > 1e-6).sum())

    def depth(self, p, careful=False):
        """Distance from a point inside to the surface; 0 outside. `careful`: do not trust a quick 'outside' either."""
        p = [float(v) for v in p]
        self.state.Perform(gp_Pnt(*p), 1e-6)
        inside = self.state.State() == TopAbs_IN
        if not inside and not careful:
            return 0.0
        near = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex(), self.shell)
        away, vote = float(near.Value()), None
        for i in range(1, near.NbSolution() + 1):
            if away > 1e-5 and near.SupportTypeShape2(i) == BRepExtrema_IsInFace:
                at = _evaluate(TopoDS.Face(near.SupportOnShape2(i)), np.array([near.ParOnFaceS2(i)]))[0]
                lean = float((at[:3] - p) @ at[3:]) / away
                vote = lean > 0 if abs(lean) > 0.99 else None
                break
        if vote is None or vote != inside:
            inside = sum(self._crossings(p, way) % 2 for way in self.RAYS) >= 3
        return away if inside else 0.0


def freeform(face):
    return BRepAdaptor_Surface(face).GetType() not in (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus, GeomAbs_Sphere)


def describe(face):
    """A face in a machinist's words."""
    a = BRepAdaptor_Surface(face)
    way = lambda d: next((f"{'+' if v > 0 else '-'}{n}" for n, v in zip("XYZ", d) if abs(v) > 0.999), "at an angle")
    rev = face.Orientation() == TopAbs_REVERSED
    kind = a.GetType()
    if kind == GeomAbs_Plane:
        n = _evaluate(face, np.array([[(a.FirstUParameter() + a.LastUParameter()) / 2, (a.FirstVParameter() + a.LastVParameter()) / 2]]))[0, 3:]
        side = way(n)
        return "the flat face " + (side if side == "at an angle" else f"looking {side}")
    if kind == GeomAbs_Cylinder:
        c = a.Cylinder()
        inner = c.Position().Direct() == rev
        return f"the round {'inside' if inner else 'outside'} wall, diameter {2 * c.Radius():.2f}"
    return {GeomAbs_Cone: "the cone", GeomAbs_Torus: "the rounding", GeomAbs_Sphere: "the ball surface"}.get(kind, "the free-form surface")


@dataclass
class Corner:
    faces: tuple            # the two face indices
    line: np.ndarray        # (k, 3) points along the edge, chords within 0.001 mm
    half: float             # half the angle between the faces, on the air side
    index: np.ndarray       # where the same points are in Surface.pts
    shapes: tuple           # the two faces themselves
    normals: tuple          # of each face along the edge
    into: tuple             # direction from the edge into each face

    def fillet(self, left):
        """Radius of the fillet that leaves `left` mm in the corner itself, if both faces were flat."""
        return left / (1 / math.sin(self.half) - 1)

    def beside(self, pts):
        """(distance from the edge, place along it as an index with fraction) of points."""
        a, e = self.line[:-1], np.diff(self.line, axis=0)
        s, at = np.full(len(pts), np.inf), np.zeros(len(pts))
        for block in np.array_split(np.arange(len(pts)), len(pts) // 2000 + 1):
            w = pts[block, None] - a
            k = np.clip((w * e).sum(2) / (e ** 2).sum(1), 0, 1)
            d = ((w - k[..., None] * e) ** 2).sum(2)
            n = d.argmin(1)
            s[block], at[block] = np.sqrt(d[np.arange(len(n)), n]), n + k[np.arange(len(n)), n]
        return s, at

    def under(self, radius, pts):
        """Depth of points on the two faces under such a fillet, if both faces were flat; 0 beyond its end."""
        reach, (s, _) = radius / math.tan(self.half), self.beside(pts)
        return np.where(s < reach, np.hypot(reach - np.minimum(s, reach), radius) - radius, 0.0)

    def ball(self, k, radius):
        """(centre, the two points of contact) of the ball that rests on both real faces beside edge point k; None if there is none."""
        foot, u, v = self.line[k], self.into[0][k], self.normals[0][k]
        middle = self.normals[0][k] + self.normals[1][k]
        c = foot + middle / np.linalg.norm(middle) * radius / math.sin(self.half)
        for _ in range(20):
            vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*c.tolist())).Vertex()
            touch = []
            for shape in self.shapes:
                q = BRepExtrema_DistShapeShape(vertex, shape).PointOnShape2(1)
                touch.append(np.array([q.X(), q.Y(), q.Z()]))
            away = [c - q for q in touch]
            d = np.array([np.linalg.norm(w) for w in away])
            if d.min() < 1e-6 or any(w @ n[k] <= 0 for w, n in zip(away, self.normals)):
                return None                                             # through a face: not on its free side
            if abs(d - radius).max() < 1e-7:
                return c, touch
            slope = np.array([[w @ u, w @ v] for w in away]) / d[:, None]
            if abs(np.linalg.det(slope)) < 1e-6:
                return None
            step = np.linalg.solve(slope, radius - d)
            c = c + step[0] * u + step[1] * v
        return None

    def rests(self, radius):
        """What such a ball leaves, all along the edge: rows (index, depth at the edge, centre and ends of contact seen from it)."""
        rows = []
        for k in np.unique(np.linspace(0, len(self.line) - 1, 17).astype(int)):
            found = self.ball(k, radius)
            if found is None:
                return None
            c, touch = found
            w = c - self.line[k]
            rows.append([k, np.linalg.norm(w) - radius, w @ self.into[0][k], w @ self.normals[0][k],
                         *((q - self.line[k]) @ t[k] for q, t in zip(touch, self.into))])
        return np.array(rows)

    def accept(self, left, limit, slack):
        """Radius of the ball that leaves `left` mm along the edge, if it is `limit` or less, else None."""
        most = self.rests(limit)
        if most is None or (left - slack > np.interp(np.arange(len(left)), most[:, 0], most[:, 1])).any():
            return None
        k, lo, hi = int(left.argmax()), 0.0, limit
        for _ in range(12):
            mid = (lo + hi) / 2
            found = self.ball(k, mid)
            leaves = np.linalg.norm(found[0] - self.line[k]) - mid if found else math.inf
            lo, hi = (mid, hi) if leaves < left[k] else (lo, mid)
        return hi

    def allowed(self, radius, pts, face):
        """How much a ball of this radius leaves on points of the two faces: none beyond the point where it touches the face."""
        rows, (_, at) = self.rests(radius), self.beside(pts)
        if rows is None:
            return np.zeros(len(pts))
        n = np.minimum(at.astype(int), len(self.line) - 2)
        along = lambda x: x[n] + (at - n)[:, None] * (x[n + 1] - x[n])
        foot, a, b, *ends = along(self.line), *(np.interp(at, rows[:, 0], rows[:, i]) for i in (2, 3, 4, 5))
        depth = np.linalg.norm(pts - foot - a[:, None] * along(self.into[0]) - b[:, None] * along(self.normals[0]), axis=1) - radius
        short = np.zeros(len(pts), bool)
        for k, t, end in zip(self.faces, self.into, ends):
            short |= (face == k) & (((pts - foot) * along(t)).sum(1) < end + 1e-6)
        return np.where(short, np.maximum(depth, 0), 0.0)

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
        x, tan = along(t)
        q = [pc.Value(float(k)) for k in t]
        pn = _evaluate(face, np.array([[k.X(), k.Y()] for k in q]))
        beside = np.linalg.norm(pn[:, :3] - x, axis=1).max()
        if beside > BESIDE:
            raise ValueError(f"an edge of {describe(face)} lies {beside:.2f} mm beside that face: the solid is not exact enough")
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
        (i, (p, n1, into)), (j, (q, n2, other)) = pair
        if np.linalg.norm(p[0] - q[0]) > 1e-3 and np.linalg.norm(p[0] - q[-1]) < 1e-3:
            q, n2, other = q[::-1], n2[::-1], other[::-1]
        climb = np.median((into * n2).sum(1))           # > 0: face i climbs out of the material of face j
        if abs(climb) < 0.05:
            continue
        if climb > 0:
            bend = math.acos(max(-1.0, min(1.0, float(np.median((n1 * n2).sum(1))))))
            corners.append(Corner((i, j), p, (math.pi - bend) / 2, np.arange(count, count + len(p)),
                                  (faces[ids[i]], faces[ids[j]]), (n1, n2), (into, other)))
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


def dexels(shape, lo, hi, rays=1800, per_ray=12, seed=2):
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
