"""What an operation asks of its tool: the shape of the walls, the depth and what stands around. No tool is chosen here."""
import math
from functools import cached_property

import numpy as np
import shapely

from ..contracts import frames

SHARP = math.sin(math.radians(5))                           # a kink above this counts as a corner
GOUGE = 0.01                                                # mm, room for the outline being made of points


def setup_of(op, plan):
    return next(s for s in plan["setups"] if s["id"] == op["setup"])


# ---- milling: outlines seen along the tool axis

def _segment(s, view, flip, step):
    """(points in the middle of short pieces, their directions, first and last direction, centre or None)"""
    a, b = (frames.point(view, s[k])[:2] for k in ("from", "to"))
    if s["kind"] == "line":
        n = max(2, min(300, math.ceil(math.dist(a, b) / step)))
        t = (np.arange(n) + 0.5)[:, None] / n
        d = (b - a) / max(math.dist(a, b), 1e-9)
        return a + t * (b - a), np.tile(d, (n, 1)), d, d, None
    m = frames.point(view, s["centre"])[:2]
    r, a0, a1 = math.dist(a, m), *(math.atan2(*(p - m)[::-1]) for p in (a, b))
    sign = 1 if s.get("ccw", True) != flip else -1
    sweep = sign * ((sign * (a1 - a0)) % math.tau or math.tau)
    n = max(4, min(300, math.ceil(r * abs(sweep) / step)))
    w = a0 + sweep * np.array([*(np.arange(n) + 0.5) / n, 0, 1])
    d = sign * np.stack([-np.sin(w), np.cos(w)], 1)
    return m + r * np.stack([np.cos(w), np.sin(w)], 1)[:-2], d[:-2], d[-2], d[-1], m


class Outline:
    """The walls a cutter has to follow. `corner` = the tightest inner radius, 0 = a sharp corner, None = no inner corner."""

    def __init__(self, contour, view, direction, outside):
        flip = bool(direction is not None and frames.vector(view, direction)[2] > 0)
        points, normals, radii = [], [], []
        for i, segments in enumerate([contour["segments"], *contour.get("islands", [])]):
            length = sum(math.dist(s["from"], s["to"]) for s in segments)
            parts = [_segment(s, view, flip, max(0.2, length / 1000)) for s in segments]
            closed = contour["closed"] or i > 0
            p, d = (np.concatenate([q[k] for q in parts]) for k in (0, 1))
            left = -1 if flip else 1                        # which side of the walk the enclosed area is on
            if closed:
                q = np.roll(p, -1, 0)
                left = 1 if np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]) > 0 else -1
            side = left * (-1 if outside != (i > 0) else 1)                 # the tool is around an island
            n = side * np.stack([-d[:, 1], d[:, 0]], 1)
            points.append(p), normals.append(n)
            at = 0
            for k, (q, _, _, last, centre) in enumerate(parts):
                if centre is not None and (centre - q[0]) @ n[at] > 0:
                    radii.append(math.dist(centre, q[0]))
                at += len(q)
                if k + 1 < len(parts) or closed:
                    first = parts[(k + 1) % len(parts)][2]
                    if side * (last[0] * first[1] - last[1] * first[0]) > SHARP:
                        radii.append(0.0)
        self.points, self.normals = np.concatenate(points), np.concatenate(normals)
        self.corner = round(min(radii), 4) if radii else None

    def path(self, radius):
        return self.points + self.normals * radius

    @cached_property
    def widest(self):
        """The largest radius that can touch every point of the walls without cutting into another one.

        A circle that touches at p (normal n) reaches q when its radius is |q-p|^2 / 2n.(q-p); GOUGE is forgiven."""
        best = []
        for i in range(0, len(self.points), 200):
            d = self.points[None] - self.points[i:i + 200, None]
            ahead = np.einsum("ijk,ik->ij", d, self.normals[i:i + 200]) - GOUGE
            size = np.sum(d ** 2, 2) - GOUGE ** 2
            best.append(np.min(np.divide(size, 2 * ahead, out=np.full_like(size, np.inf), where=ahead > 0), 1))
        # no circle gets into a sharp corner: there, ask that at least half of the walls can be touched
        return float(np.median(np.concatenate(best)) if self.corner == 0 else np.min(np.concatenate(best)))


def outlines(f, view):
    """The Outline of every copy of a feature; none if it has no contour or its contour also runs along open sides."""
    found = f.get("info", {}).get("contours") or [f["contour"]] if f.get("contour") else []
    is_open = f.get("open") or f["type"] in ("step", "t_slot") or f.get("closed") is False
    outside = f["type"] in ("outer_profile", "boss") or f["type"] in ("chamfer", "fillet") and f.get("info", {}).get("material") == "left"
    return [Outline(k, view, f.get("dir"), outside) for k in found if not (k["closed"] and is_open)]


def outer_ring(face, k):
    """The outer edge of a real flat face as a polygon, looking along axis k; an L-shaped side is an L, not its box."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.TopAbs import TopAbs_REVERSED
    walk, ring = BRepTools_WireExplorer(BRepTools.OuterWire_s(face), face), []
    while walk.More():
        edge = walk.Current()
        curve = BRepAdaptor_Curve(edge)
        t = np.linspace(curve.FirstParameter(), curve.LastParameter(), 2 if curve.GetType() == GeomAbs_Line else 25)
        ring += [curve.Value(v) for v in (t[::-1] if edge.Orientation() == TopAbs_REVERSED else t)[:-1]]
        walk.Next()
    return shapely.Polygon(np.delete([[q.X(), q.Y(), q.Z()] for q in ring], k, 1)).buffer(0.5)


def _on_real(face, p):
    """Those of the points that lie on a real curved face, and points along its edges: a flat on a shaft leaves no cylinder above it."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.gp import gp_Pnt, gp_Pnt2d
    from OCP.ShapeAnalysis import ShapeAnalysis_Surface
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_OUT
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    surface = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face))
    turns = (0, -math.tau, math.tau) if surface.Surface().IsUPeriodic() else (0,)

    def on(q):
        """In the parameters of the surface: asked in space, the classifier takes a point over a missing piece for one on the face."""
        uv = surface.ValueOfUV(gp_Pnt(*map(float, q)), 1e-3)
        return any(BRepClass_FaceClassifier(face, gp_Pnt2d(uv.X() + turn, uv.Y()), 1e-4).State() != TopAbs_OUT for turn in turns)
    keep = [q for q in p if on(q)]
    walk = TopExp_Explorer(face, TopAbs_EDGE)
    while walk.More():
        edge = TopoDS.Edge(walk.Current())
        if not BRep_Tool.Degenerated_s(edge):
            curve = BRepAdaptor_Curve(edge)
            ends = [curve.Value(t) for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), 25)]
            keep += [np.array([q.X(), q.Y(), q.Z()]) for q in ends]
        walk.Next()
    return np.array(keep).reshape(-1, 3)


def top_of(part, view):
    """The highest point of the finished part in the plane of the tool."""
    corners = [[g["box"][i][0], g["box"][j][1], g["box"][k][2]] for g in part["faces"] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    return max((float(frames.point(view, p)[2]) for p in corners), default=-math.inf)


def _points(face, real=None, step=3.0):
    """Points spread over a face, in part coordinates; holes in a flat face are filled. `real` is its TopoDS_Face: without
    it a flat face is taken as its whole box, and a cylinder as all of it that lies in the box."""
    box = np.array(face["box"], float)
    grids = [np.linspace(lo, hi, 2 + int((hi - lo) / step)) if hi - lo > 1e-6 else np.array([lo]) for lo, hi in box.T]
    if face["surface"] == "plane":
        n = np.abs(face["normal"])
        k = int(np.argmax(n))
        grids[k] = np.array([0.0])
        p = np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, 3)
        p[:, k] = face["origin"][k] - (p - face["origin"]) @ np.where(np.arange(3) == k, 0, face["normal"]) / face["normal"][k]
        if real is not None:
            p = p[shapely.contains_xy(outer_ring(real, k), np.delete(p, k, 1))]
    elif face["surface"] == "cylinder" and "origin" in face:
        axis = np.array(face["axis"], float)
        u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        u /= np.linalg.norm(u)
        w = np.linspace(0, math.tau, 73)[:-1]
        ring = face["radius"] * (np.cos(w)[:, None] * u + np.sin(w)[:, None] * np.cross(axis, u))
        far = np.linalg.norm(box[1] - box[0])
        middle = np.array(face["origin"]) + axis * ((box.mean(0) - face["origin"]) @ axis)
        p = (middle + np.linspace(-far, far, 2 + int(2 * far / step))[:, None, None] * axis + ring).reshape(-1, 3)
    else:
        return np.empty((0, 3))                             # cones and rounds are the small transitions; free-form: not judged
    p = p[np.all((p >= box[0] - 0.5) & (p <= box[1] + 0.5), 1)]
    return p if real is None or face["surface"] == "plane" else _on_real(real, p)


class Around:
    """The rest of the finished part above the start of a cut, as points in the plane of the tool."""

    def __init__(self, part, view, op, own, real=None, step=3.0):
        view, found = np.asarray(view, float), [np.empty((0, 3))]
        for face in part["faces"]:
            level = face["surface"] == "plane" and abs(view[2, :3] @ face["normal"]) > 0.95
            if face["id"] in own or level:                  # a level face, seen from above or below, ends at walls, and those are looked at
                continue
            real = {} if real is None else real
            key = "points", face["id"], step
            if key not in real:                             # kept with the faces: every operation asks for the same ones
                real[key] = _points(face, real.get(face["id"]), step)
            p = real[key] @ view[:, :3].T + view[:, 3]
            found.append(p[p[:, 2] > op["top"] + 0.01])
        self.points, self.near = np.concatenate(found), {}

    def height(self, path, radius):
        """The highest material within `radius` of any of these tool positions, or None."""
        if not len(self.points) or not len(path):
            return None
        z = self.points[self._near(path) < (radius + 0.5) ** 2, 2]
        return float(z.max()) if len(z) else None

    def in_cone(self, path, low, tip, grow, radius):
        """Does a cone get into the material? Its radius is `tip` at height `low` and grows by `grow` per mm up to `radius`."""
        if not len(self.points) or not len(path):
            return False
        return bool(np.any(np.sqrt(self._near(path)) < np.minimum(radius, tip + (self.points[:, 2] - low) * grow) - 0.05))

    def _near(self, path):
        """Square of the distance of every point to the nearest tool position, seen along the tool."""
        path = path[::max(1, len(path) // 200)]
        key = path.tobytes()
        if key not in self.near:                            # many tools share the same path, a drill's for one
            self.near[key] = np.concatenate([np.min(np.sum((q[:, None, :2] - path[None]) ** 2, 2), 1)
                                             for q in np.array_split(self.points, len(self.points) // 2000 + 1)])
        return self.near[key]


class Grip:
    """The chuck or vice, which a tilted tool must stay above."""

    def __init__(self, op, plan):
        setup, turn = setup_of(op, plan), frames.plane_from_setup(op["plane"])[:, :3]
        m = setup["setup_from_part"]
        self.top = max(m[2][2] * z + m[2][3] for z in setup["holding"]["z"])
        self.up, self.tilted = turn[:, 2], abs(op["plane"]["B"]) > 0.01

    def gap(self, path, z, radius):
        """Room between the gripped zone and a round body of this radius that starts at height z over the path."""
        lowest = path @ self.up[:2] + z * self.up[2] - radius * math.sqrt(max(0.0, 1 - self.up[2] ** 2))
        return float(lowest.min()) - self.top


# ---- turning: the half-section as the tool meets it, feeding towards the chuck

def _walk(kind, a, b, centre, ccw):
    """Points along a segment, (height, z), and the direction at each."""
    if kind == "line":
        return np.array([a, b]), np.tile((b - a) / max(math.dist(a, b), 1e-9), (2, 1))
    a0, a1 = (math.atan2(p[0] - centre[0], p[1] - centre[1]) for p in (a, b))      # Z towards X, as in CONTRACTS.md
    sign = 1 if ccw else -1
    w = np.linspace(a0, a0 + sign * ((sign * (a1 - a0)) % math.tau), 721)
    return centre + math.dist(a, centre) * np.stack([np.sin(w), np.cos(w)], 1), sign * np.stack([np.cos(w), -np.sin(w)], 1)


def _inside(points, ways, lo, hi):
    """The part of a walk between two heights z; a line is cut at them, an arc keeps those of its points that lie between."""
    if len(points) == 2:
        (a, b), long = points, points[1, 1] - points[0, 1]
        if abs(long) > 1e-9:
            t0, t1 = sorted(((lo - a[1]) / long, (hi - a[1]) / long))
            points = np.array([a + max(0, t0) * (b - a), a + min(1, t1) * (b - a)])
        return points, ways
    keep = (points[:, 1] >= lo - 1e-6) & (points[:, 1] <= hi + 1e-6)
    return points[keep], ways[keep]


class Profile:
    """slope = steepest fall behind the nose, rise = steepest climb ahead of it, both in degrees from the axis; fillet = smallest inner radius; sharp = z of inner corners without one.
    A left-hand tool feeds from the chuck to the free end: it sees everything the other way round."""

    def __init__(self, features, op, plan):
        inner = op["type"].startswith("id_")
        way_z, from_z = setup_of(op, plan)["setup_from_part"][2][2:]         # z along the feed, which goes down in it
        if op.get("info", {}).get("hand") == "left":
            way_z, from_z = -way_z, -from_z
        sign, turned = (-1 if inner else 1), way_z < 0
        lo, hi = sorted(op.get("z_range", (-1e9, 1e9)))
        to_setup = lambda p: np.array([sign * p[0], way_z * p[1] + from_z])       # noqa: E731  height towards the tool, z
        self.slope, self.slope_z, self.rise, self.rise_z = 0.0, None, 0.0, None
        self.fillet, self.sharp, self.radii = None, [], []
        self.falls, self.widest = [], -math.inf                             # (degrees, z) in order of the feed, up to the last widest place
        end = min(way_z * z + from_z for z in op.get("z_range", (0,)))
        way = [(p[0], s.get("feature")) for s in features.get("turned_profile", {}).get("inner", [])
               for p in (s["from"], s["to"], min(map(tuple, _along(s)))) if way_z * p[1] + from_z >= end - 1e-6]       # an arc can be narrowest in its middle
        self.way_in = min((r for r, _ in way), default=None)                # tightest place on the way into a bore, and whose it is
        self.way_owner = {f for r, f in way if r < self.way_in + 1e-6}
        up_to, profile = (0, 0), features.get("turned_profile", {}).get("inner" if inner else "outer", [])
        profile = profile[::-1] if turned else profile
        walks = []                                                          # seen from inside an arc changes its sense; turned over it does so twice
        for s in profile:
            p, q = (to_setup(s[k]) for k in (("to", "from") if turned else ("from", "to")))
            walks.append(_walk(s["kind"], p, q, to_setup(s["centre"]) if s["kind"] == "arc" else None, s.get("ccw", False) ^ inner))
        corner = [False] * (len(walks) + 1)                                 # is there an inner corner before a segment, whoever cuts its other side?
        for i, ((_, one), (_, two)) in enumerate(zip(walks, walks[1:]), 1):
            corner[i] = two[0] @ (-one[-1][1], one[-1][0]) > SHARP
        for i, s in enumerate(profile):
            a, b = (s["to"], s["from"]) if turned else (s["from"], s["to"])
            low, high = sorted((a[1], b[1]))
            owner = s.get("feature")
            mine = owner is None or owner in op["features"]
            if not mine or min(high, hi) - max(low, lo) < (-1e-6 if low == high else 1e-6):
                continue
            centre = to_setup(s["centre"]) if s["kind"] == "arc" else None
            p, q = to_setup(a), to_setup(b)
            points, ways = _inside(*walks[i], *sorted(way_z * v + from_z for v in (lo, hi)))
            if not len(points):
                continue
            if corner[i] and lo - 1e-6 <= a[1] <= hi + 1e-6 and self.sharp[-1:] != [a[1]]:
                self.sharp.append(a[1])
            self.radii += [float(sign * points[k, 0]) for k in (0, -1)]
            for (height, z), d in zip(points, ways):
                place = (z - from_z) / way_z if centre is not None else a[1]
                if height > self.widest - 1e-6:
                    self.widest, up_to = max(height, self.widest), (len(self.falls), len(self.sharp))
                fall = math.degrees(math.atan2(-d[0], -d[1])) if d[0] < -1e-6 else 0.0
                if fall > self.slope + 1e-6:
                    self.slope, self.slope_z = round(fall, 3), place
                if fall:
                    self.falls.append((round(fall, 3), place, owner))
                climb = math.degrees(math.atan2(d[0], -d[1])) if d[0] > 1e-6 else 0.0
                if climb > self.rise + 1e-6:
                    self.rise, self.rise_z = round(climb, 3), place
            chord = q - p
            if centre is not None and (centre - (p + q) / 2) @ (-chord[1], chord[0]) > 0:
                r = round(math.dist(p, centre), 4)
                self.fillet = r if self.fillet is None else min(r, self.fillet)
            if corner[i + 1] and lo - 1e-6 <= b[1] <= hi + 1e-6:
                self.sharp.append(b[1])
        lines = [(_along(s) * (sign, way_z) + (0, from_z), s.get("feature")) for s in profile]
        self.ahead = self._ahead([p for p, _ in lines], [p for p, f in lines if f in op["features"]], *sorted(way_z * v + from_z for v in (lo, hi)))
        self.behind = {owner for _, _, owner in self.falls[up_to[0]:]}      # whose falls come after the last widest place
        self.falls, self.sharp_before = [f[:2] for f in self.falls[:up_to[0]]], self.sharp[:up_to[1]]

    @staticmethod
    def _ahead(every, mine, lo, hi):
        """Fall from the highest places in front of the operation down to its surface: the insert has to pass under that line behind its nose."""
        if not every or not mine:
            return 0.0
        every, own = (np.concatenate([np.stack([np.interp(np.linspace(0, len(p) - 1, 31), np.arange(len(p)), p[:, k]) for k in (0, 1)], 1)
                                      for p in lines]) for lines in (every, mine))
        front, own = every[every[:, 1] >= hi - 1e-6], own[(own[:, 1] <= hi + 1e-6) & (own[:, 1] >= lo - 1e-6)]
        rise, run = front[:, None, 0] - own[None, :, 0], front[:, None, 1] - own[None, :, 1]
        return round(float(np.degrees(np.arctan2(rise, run))[(rise > 1e-3) & (run > 1e-3)].max(initial=0.0)), 3)


def passable(features, op, plan, drilled, left):
    """The narrowest place, as a radius, on the way of an inside tool through what the operations before it have cut: `drilled`, roughed to within `left`,
    or finished. A finishing cut goes straight on from its narrowest place to the end of its range."""
    skip = op["features"] if op["type"] in ("id_groove", "id_thread") else ()
    walk = [_along(s) for s in features["turned_profile"]["inner"] if s["from"][1] != s["to"][1] and s.get("feature") not in skip]
    if not walk:
        return math.inf
    r, z = np.concatenate([np.stack([np.interp(np.linspace(0, len(p) - 1, 181), np.arange(len(p)), p[:, k]) for k in (0, 1)], 1) for p in walk]).T
    free = np.maximum(drilled, r - left)
    for o in plan["operations"]:
        if o["id"] < op["id"] and o["type"] == "id_finish":
            lo, hi = sorted(o["z_range"])
            order = np.argsort(-setup_of(o, plan)["setup_from_part"][2][2] * z, kind="stable")                    # from the opening inwards
            order = order[(z[order] >= lo - 1e-6) & (z[order] <= hi + 1e-6)]
            free[order] = np.maximum(free[order], np.minimum.accumulate(r[order]))
    m = setup_of(op, plan)["setup_from_part"][2]
    on_way = m[2] * z + m[3] >= min(m[2] * v + m[3] for v in op["z_range"]) - 1e-6
    return float(np.minimum(free, r)[on_way].min(initial=math.inf))


class Groove:
    """width at the deepest level, depth, radius of a round floor or None; from the half-section if the groove is in it."""

    def __init__(self, f, features, op=None, turned=False):
        """f = the feature, or None for the hollow that the operation itself describes: its features within its z_range.
        turned: the tool comes from the back of the part."""
        info = op.get("info", {}) if op else {}
        f = f or {"type": op["type"], "width": info.get("width"), "depth": info.get("depth")}
        ids, (lo, hi) = (op["features"], sorted(op["z_range"])) if op else ([f["id"]], (-math.inf, math.inf))
        inner = f["type"] == "id_groove"
        profile = features.get("turned_profile", {}).get("inner" if inner else "outer", [])
        mine = [i for i, s in enumerate(profile) if s.get("feature") in ids and _between(s, lo, hi)]
        self.z = self.h = self.round = None
        self.width = f.get("width")
        if not mine:
            parent = next((p for p in features["features"] if p["id"] == f.get("parent")), {})
            self.depth = abs(parent["dia"] - f["dia"]) / 2 if "dia" in parent and "dia" in f else f.get("depth")
            return
        zs, hs, arcs, level, sign = [], [], [], None, -1 if inner else 1      # sign * radius = height towards the tool
        for i in range(mine[0], mine[-1] + 1):
            s = profile[i]
            p = _along(s) * (sign, 1)
            if op and s["from"][1] != s["to"][1]:                           # only the part within the operation
                z = np.unique(np.clip(np.r_[p[:, 1], lo, hi], max(lo, p[:, 1].min()), min(hi, p[:, 1].max())))[::-1]
                p = np.stack([np.interp(z, p[::-1, 1], p[::-1, 0]), z], 1)
            if i not in mine:                                               # a smaller groove in this one: the tool passes over it
                level = p[0, 0] if level is None else level
                p = np.array([[level, p[0, 1]], [level, p[-1, 1]]])
            else:
                level = None
                if s["kind"] == "arc" and p[len(p) // 2, 0] < (p[0, 0] + p[-1, 0]) / 2 - 1e-6:                      # hollow
                    arcs.append((p[:, 0].min(), math.dist(s["from"], s["centre"])))
            zs.append(p[:, 1]), hs.append(p[:, 0])
        z, h = np.concatenate(zs), np.concatenate(hs)
        floor = h.min()
        if inner:                                                           # deep from the bore that the bar comes through, whatever stands behind: a
            i, edge = (mine[-1] + 1, h[-1]) if turned else (mine[0] - 1, h[0])                    # floor may run on to the axis
            if edge < floor + 1e-3 and 0 <= i < len(profile):               # the wall belongs to the bore
                edge = (_along(profile[i])[:, 0] * sign).max()
            h = np.minimum(h, edge) if edge > floor + 1e-3 else h
        self.depth, self.z, self.h = round(float(h.max() - floor), 4), np.abs(z - z[0]), h - floor             # from one edge to the other
        low = self.h < 1e-3
        flat = float(max((self.z[j] - self.z[i] for i, j in _runs(low)), default=0.0))
        if flat <= 0.5:
            self.round = min((r for g, r in arcs if g < floor + 1e-3), default=None)
        self.depth = f.get("depth") or self.depth if op else self.depth     # beside a higher shoulder the hollow itself is less deep
        self.width = 2 * self.round if self.round else min([x for x in (f.get("width"), flat) if x], default=None)

    def misses(self, width, nose):
        """What the width of an insert leaves standing in hollows, in mm, beyond what its nose leaves anyway."""
        if self.z is None or self.round:
            return 0.0
        step = max(0.05, float(self.z[-1]) / 2000)
        u = np.arange(step / 2, float(self.z[-1]), step)
        h = np.maximum(np.interp(u - 1e-4, self.z, self.h), np.interp(u + 1e-4, self.z, self.h))
        slim = min(width, 2 * nose + 4 * step)
        return float(np.max(_left(h, step, width, nose) - _left(h, step, slim, nose)))

    def fits(self, width, nose):
        """Can an insert with rounded corners stand on the deepest floor without cutting into the walls?"""
        if self.z is None or self.round:
            return width <= self.width + 1e-6
        full = float(self.z[-1])
        if width > full + 1e-3:
            return False
        u = np.linspace(0, full, 1 + int(max(200, full / 0.02)))
        h = np.maximum(np.interp(u - 1e-4, self.z, self.h), np.interp(u + 1e-4, self.z, self.h))
        for start in np.linspace(0, max(0.0, full - width), 1 + int(max(0.0, full - width) / 0.02)):
            inside = (u > start + 1e-2) & (u < start + width - 1e-2)
            edge = np.minimum(u[inside] - start, start + width - u[inside])
            rise = nose - np.sqrt(np.maximum(0, nose ** 2 - np.maximum(0, nose - edge) ** 2))
            if np.all(h[inside] <= rise + 0.01):
                return True
        return False


def _left(h, step, width, nose):
    """Height of the material that an insert leaves on a profile, given in the middle of every step, when it goes as deep as it can."""
    n = max(1, int(width / step + 1e-6))
    edge = (np.minimum(np.arange(n), np.arange(n)[::-1]) + 0.5) * step
    rise = nose - np.sqrt(np.maximum(0, nose ** 2 - np.maximum(0, nose - edge) ** 2))
    if n > len(h):
        return np.full(len(h), np.inf)
    deep = np.max(np.lib.stride_tricks.sliding_window_view(h, n) - rise, 1)                    # how deep it gets at every place
    over = np.full((n, len(h)), np.inf)
    for j in range(n):
        over[j, j:j + len(deep)] = deep + rise[j]
    return over.min(0) - h


def _runs(flags):
    """(first, last) of every run of true values."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(int)))
    return [(a, b - 1) for a, b in edges.reshape(-1, 2)]


def _between(s, lo, hi):
    """Does a segment lie in this range of z, with more than one end?"""
    low, high = sorted((s["from"][1], s["to"][1]))
    return min(high, hi) - max(low, lo) > (-1e-6 if low == high else 1e-6)


def _along(s):
    """A segment of the half-section as (radius, z) points."""
    a, b = np.array(s["from"], float), np.array(s["to"], float)
    if s["kind"] == "line":
        return np.array([a, b])
    m, size = np.array(s["centre"], float), math.dist(a, s["centre"])
    a0, a1 = (math.atan2(*(p - m)) for p in (a, b))                          # Z towards X, as in _walk
    turn = 1 if s.get("ccw") else -1
    w = a0 + turn * ((turn * (a1 - a0)) % math.tau) * np.linspace(0, 1, 181)
    return m + size * np.stack([np.sin(w), np.cos(w)], 1)
