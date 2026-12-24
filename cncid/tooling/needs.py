"""What an operation asks of its tool: the shape of the walls, the depth and what stands around. No tool is chosen here."""
import math
from functools import cached_property

import numpy as np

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
        best = np.inf
        for i in range(0, len(self.points), 200):
            d = self.points[None] - self.points[i:i + 200, None]
            ahead = np.einsum("ijk,ik->ij", d, self.normals[i:i + 200]) - GOUGE
            size = np.sum(d ** 2, 2) - GOUGE ** 2
            best = min(best, np.min(np.divide(size, 2 * ahead, out=np.full_like(size, np.inf), where=ahead > 0)))
        return float(best)


def outline(f, view):
    """The Outline of a feature, or None if it has no contour or its contour also runs along open sides."""
    contour = f.get("contour")
    if not contour or contour["closed"] and (f.get("open") or f["type"] == "step" or f.get("closed") is False):
        return None
    return Outline(contour, view, f.get("dir"), f["type"] in ("outer_profile", "boss"))


def _distance(face, view, round_part):
    """A function points -> distance to a face that stands up along the tool axis; None if the face says nothing certain."""
    box = np.array(face["box"], float)
    corners = np.array([frames.point(view, [box[i][0], box[j][1], box[k][2]]) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    lo, hi = corners.min(0), corners.max(0)
    axis = face.get("axis") if face["surface"] in ("cylinder", "cone") else face.get("normal")
    along = abs(frames.vector(view, axis)[2]) if axis else 0
    mid, half = (lo + hi)[:2] / 2, (hi - lo)[:2] / 2
    if face["surface"] in ("cylinder", "cone"):
        if along < 0.999:
            return None
        if round_part and math.hypot(*mid) < 1e-3 and abs(half[0] - half[1]) < 1e-2:            # all around the axis
            sign = 1 if face.get("outward", True) else -1
            return lambda p: np.maximum(0, sign * (np.hypot(*(p - mid).T) - half[0]))
    elif face["surface"] != "plane" or along > 0.001 or min(half) > 0.01:
        return None                                         # a level face ends at walls, which are looked at themselves
    return lambda p: np.hypot(*np.maximum(0, np.abs(p - mid) - half).T)


class Around:
    """Faces that rise above the start of a cut and could be hit by the holder."""

    def __init__(self, part, view, op, own):
        round_part = part["envelope"]["kind"] == "cylinder"
        self.faces = []
        for face in part["faces"]:
            z = max(frames.point(view, [x, y, zz])[2] for x, y, zz in
                    ((face["box"][i][0], face["box"][j][1], face["box"][k][2]) for i in (0, 1) for j in (0, 1) for k in (0, 1)))
            if z > op["top"] + 0.01 and face["id"] not in own:
                d = _distance(face, view, round_part)
                if d:
                    self.faces.append((z, d))

    def height(self, points, radius):
        """The highest material within `radius` of any of these tool positions, or None."""
        return max((z for z, d in self.faces if np.min(d(points)) < radius), default=None)


# ---- turning: the half-section as the tool meets it, feeding towards the chuck

def _directions(kind, a, b, centre, ccw):
    if kind == "line":
        return [(b - a) / max(math.dist(a, b), 1e-9)]
    a0, a1 = (math.atan2(p[0] - centre[0], p[1] - centre[1]) for p in (a, b))      # Z towards X, as in CONTRACTS.md
    sign = 1 if ccw else -1
    sweep = sign * ((sign * (a1 - a0)) % math.tau)
    return [sign * np.array([math.cos(w), -math.sin(w)]) for w in np.linspace(a0, a0 + sweep, 9)]


class Profile:
    """slope = steepest fall behind the nose, degrees; fillet = smallest inner radius; sharp = z of inner corners without one."""

    def __init__(self, features, op, plan):
        inner = op["type"].startswith("id_")
        kinds = {f["id"]: f["type"] for f in features["features"]}
        m = setup_of(op, plan)["setup_from_part"]
        sign, turned = (-1 if inner else 1), m[2][2] < 0
        lo, hi = sorted(op.get("z_range", (-1e9, 1e9)))
        to_setup = lambda p: np.array([sign * p[0], m[2][2] * p[1] + m[2][3]])       # noqa: E731  height towards the tool, z
        self.slope, self.slope_z, self.fillet, self.sharp, self.radii = 0.0, None, None, [], []
        before = None
        profile = features.get("turned_profile", {}).get("inner" if inner else "outer", [])
        for s in profile[::-1] if turned else profile:
            a, b = (s["to"], s["from"]) if turned else (s["from"], s["to"])
            low, high = sorted((a[1], b[1]))
            owner = s.get("feature")
            mine = owner is None or owner in op["features"] and "groove" not in kinds.get(owner, "")
            if not mine or min(high, hi) - max(low, lo) < (-1e-6 if low == high else 1e-6):
                before = None
                continue
            self.radii += [a[0], b[0]]
            centre = to_setup(s["centre"]) if s["kind"] == "arc" else None
            p, q = to_setup(a), to_setup(b)
            # seen from inside an arc changes its sense; turned over it does so twice
            ds = _directions(s["kind"], p, q, centre, s.get("ccw", False) ^ inner)
            for d in ds:
                fall = math.degrees(math.atan2(-d[0], -d[1])) if d[0] < -1e-6 else 0.0
                if fall > self.slope + 1e-6:
                    self.slope, self.slope_z = round(fall, 3), a[1]
            chord = q - p
            if centre is not None and (centre - (p + q) / 2) @ (-chord[1], chord[0]) > 0:
                r = round(math.dist(p, centre), 4)
                self.fillet = r if self.fillet is None else min(r, self.fillet)
            if before is not None and ds[0] @ (-before[1], before[0]) > SHARP:
                self.sharp.append(a[1])
            before = ds[-1]


def groove(f, features):
    """(width at the bottom, depth) of a groove, from the half-section if it is there."""
    profile = features.get("turned_profile", {})
    lines = [s for s in profile.get("inner" if f["type"] == "id_groove" else "outer", []) if s.get("feature") == f["id"]]
    radii = [p[0] for s in lines for p in (s["from"], s["to"])]
    flats = [abs(s["from"][1] - s["to"][1]) for s in lines if s["kind"] == "line" and abs(s["from"][0] - s["to"][0]) < 1e-6]
    width = min([x for x in [f.get("width"), *flats] if x], default=None)
    parent = next((p for p in features["features"] if p["id"] == f.get("parent")), {})
    depth = max(radii) - min(radii) if radii else abs(parent["dia"] - f["dia"]) / 2 if "dia" in parent and "dia" in f else f.get("depth")
    return width, depth
