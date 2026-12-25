"""The finished solid as area milling needs it: its shadow above a height, its flat floors, and outlines with true arcs."""
import math
from functools import cached_property

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient

from .curves import Seg

CHORD = 0.0035      # deflection of the mesh; its corners lie on the true surface
SKIN = 2e-3
FOOT = 0.005        # height by which a cutter may touch: near a flat foot the chords lie far to the side, but not high
TOUCH = 0.012       # how deep, square to its surface, a cutter may seem to go into the part: the mesh is no better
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
            out.append(_refined(nodes, index[:, ::-1] if face.Orientation() == TopAbs_REVERSED else index, _onto(face)))
        else:
            out.append(np.empty((0, 3, 3)))
        number.append(np.full(len(out[-1]), len(number) + 1))
        faces.Next()
    return np.vstack(out), np.concatenate(number)


def _onto(face):
    """The function that moves points onto the round surface under a face; None for the others, whose mesh is good."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Sphere, GeomAbs_Torus
    a = BRepAdaptor_Surface(face)
    kind = a.GetType()
    if kind == GeomAbs_Sphere:
        g = a.Sphere()
    elif kind in (GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus):
        g = a.Cylinder() if kind == GeomAbs_Cylinder else a.Cone() if kind == GeomAbs_Cone else a.Torus()
    else:
        return None
    where = g.Location() if kind != GeomAbs_Torus else g.Position().Location()
    way = g.Position().Direction()
    o, axis = np.array([where.X(), where.Y(), where.Z()]), np.array([way.X(), way.Y(), way.Z()])

    def onto(p):
        v = p - o
        h = v @ axis
        out = v - np.outer(h, axis)
        rho = np.maximum(np.linalg.norm(out, axis=1), 1e-12)
        if kind == GeomAbs_Sphere:
            k = g.Radius() / np.maximum(np.hypot(rho, h), 1e-12)
            to, up = rho * k, h * k
        elif kind == GeomAbs_Cylinder:
            to, up = np.full(len(p), g.Radius()), h
        elif kind == GeomAbs_Torus:
            k = g.MinorRadius() / np.maximum(np.hypot(rho - g.MajorRadius(), h), 1e-12)
            to, up = g.MajorRadius() + (rho - g.MajorRadius()) * k, h * k
        else:
            s, c = math.sin(g.SemiAngle()), math.cos(g.SemiAngle())
            k = (rho - g.RefRadius()) * s + h * c
            to, up = g.RefRadius() + k * s, k * c
        return o + out * (to / rho)[:, None] + np.outer(up, axis)
    return onto


def _refined(nodes, index, onto):
    """The triangles of one face. The mesher joins the rows of points on long, thin roundings badly, up to ten times further
    off than asked. So an inner edge whose middle is too far off gets a corner more, on the surface itself."""
    for _ in range(8 if onto else 0):
        edges = np.sort(np.stack([index, np.roll(index, -1, axis=1)], 2).reshape(-1, 2), axis=1)
        edges, of, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
        mid = nodes[edges].mean(1)
        true = onto(mid)
        split = (count == 2) & (np.linalg.norm(true - mid, axis=1) > CHORD)     # not on the border: the next face has it too
        if not split.any():
            break
        new = np.full(len(edges), -1)
        new[split] = len(nodes) + np.arange(split.sum())
        nodes, m = np.vstack([nodes, true[split]]), new[of.reshape(-1, 3)]
        cut = (m >= 0).sum(1)
        out = [index[cut == 0]]
        for n in (1, 2, 3):
            t, k = index[cut == n], m[cut == n]
            if not len(t):
                continue
            first = ((k >= 0) if n == 1 else (k < 0) if n == 2 else k >= 0).argmax(1)       # turned so that this is edge 0
            turn = (first[:, None] + [0, 1, 2]) % 3
            (a, b, c), (x, y, z) = np.take_along_axis(t, turn, 1).T, np.take_along_axis(k, turn, 1).T
            parts = {1: [(a, x, c), (x, b, c)], 2: [(a, b, y), (a, y, z), (z, y, c)], 3: [(a, x, z), (x, b, y), (z, y, c), (x, y, z)]}[n]
            out += [np.stack(p, 1) for p in parts]
        index = np.vstack(out)
    return nodes[index]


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
        self.round = set(face[n[:, 2] < -0.01 * size].tolist())     # faces that also look away from the tool, at least partly
        self.low, self.high = self.tris[:, :, 2].min(1), self.tris[:, :, 2].max(1)
        self.flat = self.high - self.low < 1e-6
        self.shadows, self.open_tops = {}, {}

    def floors(self, limit=None):
        """Heights of the flat faces that look at the tool."""
        t = self.tris[self.flat]
        if limit is not None and len(t):
            lo, hi = t[:, :, :2].min(1), t[:, :, :2].max(1)
            t = t[(lo[:, 0] < limit[2]) & (hi[:, 0] > limit[0]) & (lo[:, 1] < limit[3]) & (hi[:, 1] > limit[1])]
        return sorted({round(float(z), 5) for z in t[:, 0, 2]}, reverse=True)

    def slope_tops(self, limit=None, low=-math.inf, high=math.inf):
        """Heights between low and high at which sloping and rounded faces end: above them the wall may stand further back."""
        out = set()
        for f in np.unique(self.face[~self.flat]):
            t = self.tris[(self.face == f) & ~self.flat]
            lo, hi, top = t[:, :, :2].min((0, 1)), t[:, :, :2].max((0, 1)), round(float(t[:, :, 2].max()), 5)
            if low < top < high and (limit is None or lo[0] < limit[2] and hi[0] > limit[0] and lo[1] < limit[3] and hi[1] > limit[1]):
                if f not in self.open_tops:                         # not the inside of a cross hole: material covers that
                    self.open_tops[f] = joined(t, -math.inf).difference(self.shadow(top + SKIN)).area > 0.5
                if self.open_tops[f]:
                    out.add(top)
        return out

    @cached_property
    def ends(self):
        """Heights at which a face ends upwards: just below, more of the part may stand in the way than above."""
        return sorted({round(float(self.high[self.face == f].max()), 5) for f in np.unique(self.face)})

    def levels(self, low, high):
        """Heights between low and high of all flat faces that lie square to the tool, whichever way they look."""
        z = self.all[:, :, 2]
        z = z[np.ptp(z, axis=1) < 1e-6, 0]
        return sorted(set(np.round(z[(z > low) & (z < high)], 5).tolist()))

    def section(self, z):
        """The lines in which the surface of the solid crosses the height z, what lies under something included."""
        t = self.all[(self.all[:, :, 2].min(1) < z) & (self.all[:, :, 2].max(1) >= z)]
        up = t[:, :, 2] >= z
        first = np.where(up.sum(1) == 1, up.argmax(1), (~up).argmax(1))             # the corner that is alone on its side
        a, b, c = (np.take_along_axis(t, ((first + k) % 3)[:, None, None], 1)[:, 0] for k in (0, 1, 2))
        return shapely.linestrings(np.stack([_at_height(a, b, z), _at_height(a, c, z)], 1)) if len(t) else np.array([], object)

    def shadow(self, z):
        """Outline of everything of the solid that lies above z."""
        key = z = round(z, 6)
        if key not in self.shadows:
            higher = min((k for k in self.shadows if k > key), default=None)        # only what lies between is new, and what
            use = self.high > z if higher is None else (self.high > z) & (self.low <= higher)       # is exactly that high
            parts = [] if higher is None else [self.shadows[higher]]
            parts += [joined(self.tris[use & (self.face == f)], z) for f in np.unique(self.face[use])]
            self.shadows[key] = tidy(union(parts, 1e-5)) if parts else Polygon()
        return self.shadows[key]

    def covers(self, z, shape, least=0.01):
        """Does more than `least` mm2 of a small shape lie under something of the solid above z?"""
        x0, y0, x1, y1 = shape.bounds
        t = self.tris[self.high > z]
        t = t[(t[:, :, 0].min(1) < x1) & (t[:, :, 0].max(1) > x0) & (t[:, :, 1].min(1) < y1) & (t[:, :, 1].max(1) > y0)]
        t = _above(t, z)
        shapely.prepare(shape)
        parts = shapely.intersection(t[shapely.intersects(shape, t)], shape)
        size = shapely.area(parts)
        if size.sum() <= least or size.max() > least:               # clear without the long way
            return bool(size.sum() > least)
        return union(parts[size > 0]).area > least


def union(shapes, grid=1e-6):
    """Everything in one shape, on a grid that closes the hairline cracks between neighbours. To round the finished union is much
    quicker than to unite on the grid, with the same result. GEOS cannot do every shape every way: then the slower ones."""
    shapes = [g for g in shapes if g is not None and not g.is_empty]
    for ways in (lambda: shapely.set_precision(shapely.union_all(shapes), grid), lambda: shapely.union_all(shapes, grid_size=grid),
                 lambda: shapely.union_all([g.buffer(2e-5, join_style="mitre") for g in shapes]).buffer(-2e-5, join_style="mitre")):
        try:
            g = ways()
            if g.is_valid:
                return g
        except shapely.GEOSException:
            continue
    raise ValueError("the outline of the part could not be put together at one height")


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
    return union(polys, 1e-5)                                       # a rounded face folds over a hair where it turns upright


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


def thick(g, width=0.02):
    """Without anything thinner than twice this width."""
    g = g.buffer(-width, join_style="mitre")
    return g.buffer(width * 1.01, join_style="mitre") if not g.is_empty else Polygon()


def profile(tool):
    """(height above the tip, how much narrower than its full radius the cutter is there)"""
    c = tool.get("corner_r", 0)
    if c < 1e-6:
        return [(0.0, 0.0)]
    return [(c * k, c - c * math.sqrt(1 - (1 - k) ** 2)) for k in (0, 0.03, 0.1, 0.2, 0.35, 0.55, 0.8)] + [(c, 0.0)]


def _edges(s, z):
    """The same at every height at which a face of the part ends beside the rounded corner of a cutter with its tip at z: the edge
    of a floor there would else lie unseen between two of the heights of `profile`."""
    c = s.tool.get("corner_r", 0)
    near = [e - z for e in s.view.ends if FOOT + 2e-3 < e - z < c]
    return [(h - FOOT - 1e-3, c - math.sqrt(c * c - (c - h) ** 2)) for h in near]


def _play(h, tool):
    """How far to the side a point of the cutter's edge moves when it goes TOUCH deep, square to its surface: far near the
    flat end of a rounded corner, only TOUCH at its side. The chords of the mesh reach as far."""
    c = tool.get("corner_r", 0)
    return TOUCH if h >= c else TOUCH / math.sqrt(1 - (1 - max(h / c, 0.03)) ** 2)


def wall(s, z):
    """What a cutter with its tip at z must keep its full radius from: the shadow of the part, and where the cutter is still
    narrow that much less. So a rounded cutter follows a rounded foot, and a square one stays off it."""
    *rounded, (corner, _) = profile(s.tool)
    rounded += _edges(s, z)
    clean = s.view.shadow(z + corner + SKIN / 4)                    # above its rounded corner: the true line of the wall
    foot = [_shrunk(s.view.shadow(z + h + FOOT), inset + _play(h, s.tool), s.r) for h, inset in rounded]
    return union([clean, *foot]) if foot else clean


def _shrunk(g, d, r):
    """A shape made smaller by d, so that r from it is r - d from the true one. That is exact along its sides, but a crest less
    than 2 d wide would be lost, and a sharp corner lies too far back: such places are shrunk only as much as they can bear."""
    out = g.buffer(-d, 32)
    lost = thick(g.difference(out.buffer(d + 5e-4, 32)), 5e-4)
    if lost.is_empty:
        return out
    keep_off = lost.buffer(r - d, 32)
    for part in (0.7, 0.5, 0.3, 0.1, 0):
        if keep_off.difference(out.buffer(r, 32)).area < 1e-3 * (1 + keep_off.length):
            break
        out = union([out, g.buffer(-d * part, 32).intersection(lost.buffer(1e-3))])
    return out


def bites(s, centres, z):
    """Would the cutter go into the part with its tip at z and its centre anywhere in `centres`?"""
    for h, inset in profile(s.tool) + _edges(s, z):
        into = centres.buffer(s.r - inset - _play(h, s.tool), 32).intersection(s.view.shadow(z + h + FOOT))
        if thick(into, 0.002).area > 0.01:
            return True
    return False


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
