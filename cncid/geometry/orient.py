"""Which way the part stands on the machine: main axis, front end and C zero.

The answer must not depend on how the part lies in the file, so nothing here may use a file axis as a preference."""
import itertools
import math
import re

import numpy as np

from .measure import box_of, gap_around, moved, reach, surface_points

PARALLEL = 1e-4             # radians: directions closer than this are the same one
SLANT = 0.002               # radians, 0.1 degrees: a face less off than this is level or upright
NEAR = 0.02                 # scores closer than this are a tie
WEAK = 0.25
LEANS, FREE = 2, 0.15       # score lost per share of the surface that leans, beyond what chamfers and roundings make of any part
HIDDEN = 5                  # the same for surface that leans and is out of sight from both ends as well: 5 % outweigh a few holes
TALL = 120                  # mm: a part higher than this lies down already when it is twice as high as wide
SQUARE = 1.25               # a flange or shank at most this much longer than wide goes into a round bar
BOSS = 0.5                  # rounds that reach half the radius of the corners are a shaft or a hub, smaller ones a boss on a plate
STEPS, GROOVED = 0.4, 0.2   # share of the length with a round outline that asks for a lathe; the second if a groove hides in the bore
BAR = 100                   # mm, radius: no thicker bar is taken to turn a part that is round in places only
AXES = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}


class Solid:
    """All that the choice is based on, in FILE coordinates."""

    def __init__(self, shape, faces, data, mesh, volume, centroid):
        self.shape, self.faces, self.data, self.mesh = shape, faces, data, mesh
        self.volume, self.centroid = volume, centroid
        self.size = float(np.linalg.norm(np.ptp(mesh.points, axis=0)))
        self.planes = [(i, d) for i, d in enumerate(data) if d["surface"] == "plane"]
        self.holes = _holes(faces, data)
        self.floors = [(i, d) for i, d in self.planes if mesh.sunk(i, d["normal"], d["origin"])]


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def sine(a, b):
    """|a x b|, in plain floats: numpy is slow on single vectors, and this is asked thousands of times."""
    (a1, a2, a3), (b1, b2, b3) = a.tolist(), b.tolist()
    return math.hypot(a2 * b3 - a3 * b2, a3 * b1 - a1 * b3, a1 * b2 - a2 * b1)


def parallel(a, b):
    return sine(a, b) < PARALLEL


def frame(z, x):
    """Rotation whose rows are the part's X, Y and Z in file coordinates."""
    x = unit(x - z * (x @ z))
    return np.array([x, np.cross(z, x), z])


def across(z):
    """Some direction square to z, for when any will do."""
    return unit(np.cross(z, np.eye(3)[np.argmin(np.abs(z))]))


def same_line(o, a, p, b, tol=1e-3):
    return parallel(a, b) and sine(p - o, a) < tol


def _holes(faces, data):
    """Round holes as (radius, point, axis, face numbers, line number). A face may be split or cut, so the pieces on one line are put
    together; less than about half a turn is the corner of a pocket or the end of a slot."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    groups = []
    for i, d in enumerate(data):
        if d["surface"] != "cylinder" or d["outward"]:
            continue
        a = BRepAdaptor_Surface(faces[i])
        turn = a.LastUParameter() - a.FirstUParameter()
        for g in groups:
            if abs(g[0] - d["radius"]) < 1e-3 and same_line(g[1], g[2], d["origin"], d["axis"]):
                g[3].append(i)
                g[4] += turn
                break
        else:
            groups.append([d["radius"], d["origin"], d["axis"], [i], turn])
    holes = [g[:4] for g in groups if g[4] > np.radians(200)]
    for k, h in enumerate(holes):                                   # the steps of one hole share a number
        h.append(next((g[4] for g in holes[:k] if same_line(g[1], g[2], h[1], h[2])), k))
    return holes


# ---- 1. a round envelope

def round_envelope(solid, along=None):
    """-> (point, axis, radius, share, why, block) if the part is a round one, else None. `along`: only axes parallel to this.
    `block`: it could be milled from a block as well.

    Round is a part whose turned surfaces about one line reach its full radius all around (share = 1). So is one whose
    corners or lugs stick out beyond them, if more than half of its material is in stretches with a turned outline: a
    bolt with a hexagon head. A heavy square flange or shank is allowed too if it is about as wide as high and the turned
    outline is no mere boss and takes up a good part of the length: a stub axle, but not a plate with a hub."""
    turned = [(i, *(d.get("revolved") or (d["origin"], d["axis"]))) for i, d in enumerate(solid.data)
              if "revolved" in d or d["surface"] in ("cylinder", "cone", "torus")]
    lines = []
    for i, o, a in turned:
        if along is not None and not parallel(a, along):
            continue
        line = next((n for n in lines if same_line(n[0], n[1], o, a)), None)
        if line:
            line[2].append(i)
        else:
            lines.append((o, a, [i]))
    for i, d in enumerate(solid.data):                              # a ball is turned about every line through its centre
        if d["surface"] == "sphere":
            for o, a, members in lines:
                if np.linalg.norm(np.cross(d["origin"] - o, a)) < 1e-3:
                    members.append(i)
    area = lambda n: sum(solid.data[i]["area"] for i in n[2])
    lines.sort(key=area, reverse=True)
    for o, a, members in lines:
        far = _radii(solid.mesh.points, o, a).max()
        pts = _turned_points(solid, members, o, a)
        r = _radii(pts, o, a)
        rim = (pts[r > r.max() - 1e-3] - o) @ frame(a, across(a)).T
        # The rim may be broken by flats, but must leave no open side: a chuck has to hold it.
        if r.max() > far - 0.005 - 1e-4 * far and gap_around(rim) < np.radians(120):
            return o, a, float(max(r.max(), far)), 1.0, "", False
    partly = []
    for o, a, members in [n for n in lines if any(solid.data[i].get("outward", True) for i in n[2])][:3]:
        f = frame(a, footprint(solid, a)[0])
        # A long arm would need a huge bar: twice the material of a block is the limit (a square head needs 1.57).
        if np.pi * _radii(solid.mesh.points, o, a).max() ** 2 > 2 * np.prod(np.ptp(solid.mesh.points @ f[:2].T, axis=0)):
            continue
        areas, is_turned = solid.mesh.sections(f, o, members)
        share, long = float(areas[is_turned].sum() / areas.sum()), float(is_turned.mean())
        far = float(max(reach(solid.shape, o, a), _radii(_turned_points(solid, members, o, a), o, a).max()))
        if share > 0.5:
            return o, a, far, share, f"which encloses the corners that stick out; {share:.0%} of the material is turned", False
        outside = [i for i in members if solid.data[i].get("outward", True)]
        wide = np.ptp(solid.mesh.points @ f[:2].T, axis=0)
        if long > GROOVED and far < BAR and wide.max() < SQUARE * wide.min() and \
                _radii(_turned_points(solid, outside, o, a), o, a).max() > BOSS * far:
            groove = _hidden_groove(solid, o, a, members)
            if long >= STEPS or groove:
                partly.append((long, o, a, far, "which encloses the corners that stick out; the outside is turned over "
                               f"{long:.0%} of the length" + " and a groove inside cannot be reached from the ends" * groove))
    if partly:
        long, o, a, far, why = max(partly, key=lambda p: p[0])
        return o, a, far, long, why, True
    return None


def _hidden_groove(solid, o, a, members):
    """Is there a wall about this axis that is wider than the bore on both sides of it, as in a groove for a circlip?"""
    m, f = solid.mesh, frame(a, across(a))
    for i in members:
        if solid.data[i].get("outward", True):
            continue
        p = m.centres[m.owner == i]
        foot = o + ((p - o) @ a)[:, None] * a
        p = (foot + 0.98 * (p - foot)) @ f.T
        top, low, _ = m.along(f, p[:, :2])
        if np.mean((top > p[:, 2] + 0.01) & (low < p[:, 2] - 0.01)) > 0.5:
            return True
    return False


def _turned_points(solid, members, o, a):
    out = []
    for i in members:
        d, p = solid.data[i], surface_points(solid.faces[i])
        if d["surface"] == "sphere":                                # its widest ring about this line, as far as it is there
            t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
            ring = d["origin"] + d["radius"] * np.column_stack([np.cos(t), np.sin(t)]) @ frame(a, across(a))[:2]
            p = np.vstack([p, ring[np.linalg.norm(ring[:, None] - p, axis=2).min(axis=1) < 0.2 * d["radius"]]])
        out.append(p)
    return np.vstack(out)


def _radii(points, o, a):
    return np.linalg.norm(np.cross(points - o, a), axis=1)


# ---- 2. scoring a direction

def look(solid, z, x, around=None):
    """What can be reached from +z and from -z: {+1: (items, waste out of reach), -1: ...}, stock volume, footprint, length,
    and {+1: number of holes, a stepped one counted once, -1: ...}.

    An item is one kind of thing to machine: equal holes, floors at one level, all free-form surfaces together. Its weight
    is a weak power of the count (holes) or of the share of the footprint (floors): a second kind of hole says more than ten
    more screws in the same pattern.
    `around` = (point, radius) of round stock."""
    f, tol = frame(z, x), max(0.01, 1e-4 * solid.size)
    pts = solid.mesh.points @ f.T
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    if around:
        c = f @ around[0]
        lo[:2], hi[:2] = c[:2] - around[1], c[:2] + around[1]
    n = 32                                                          # rays per side; not centred, to miss edges and seams
    grid = np.stack(np.meshgrid((np.arange(n) + 0.437) / n, (np.arange(n) + 0.561) / n), -1).reshape(-1, 2) * (hi - lo)[:2] + lo[:2]
    if around:
        grid = grid[np.linalg.norm(grid - c[:2], axis=1) < around[1]]
    foot = np.pi * around[1] ** 2 if around else float(np.prod((hi - lo)[:2]))
    parts = [("ray", None, grid)]
    centres, owner = solid.mesh.centres, solid.mesh.owner
    for k, (_, o, a, members, _) in enumerate(solid.holes):
        if parallel(a, z):
            p = centres[np.isin(owner, members)]
            foot_of = o + ((p - o) @ a)[:, None] * a
            parts.append(("hole", k, (foot_of + 0.98 * (p - foot_of)) @ f.T))       # just off the wall, in the air
    for i, d in solid.floors:
        if parallel(d["normal"], z):
            parts.append(("floor", i, centres[owner == i] @ f.T))
    free = [i for i, d in enumerate(solid.data) if d["surface"] in ("freeform", "sphere") and "revolved" not in d]
    if free:
        parts.append(("form", free, centres[np.isin(owner, free)] @ f.T))
    top, low, solid_len = solid.mesh.along(f, np.vstack([p[:, :2] for _, _, p in parts]))
    lines, result, start = {1: set(), -1: set()}, {1: ({}, 0.0), -1: ({}, 0.0)}, 0
    for kind, key, p in parts:
        t, b, s = (v[start:start + len(p)] for v in (top, low, solid_len))
        start += len(p)
        for sign in (1, -1):
            items = result[sign][0]
            if kind == "ray":
                hidden = np.where(np.isfinite(t), (t - lo[2] if sign > 0 else hi[2] - b) - s, 0)
                result[sign] = (items, float(np.maximum(hidden, 0).mean() * foot))
                continue
            seen = t <= p[:, 2] + tol if sign > 0 else b >= p[:, 2] - tol
            members = solid.holes[key][3] if kind == "hole" else [key] if kind == "floor" else key
            w = solid.mesh.areas[np.isin(owner, members)]
            share = float(w[seen].sum() / w.sum())
            if kind == "hole" and share > 0.5:
                name = ("hole", round(solid.holes[key][0], 2))
                items[name] = items.get(name, 0) + 1
                lines[sign].add(solid.holes[key][4])
            elif kind == "floor" and solid.data[key]["normal"] @ z * sign > 0 and share > 0.05:
                name = ("floor", round(sign * float(hi[2] - p[0, 2]), 2))
                items[name] = items.get(name, 0) + float(w[seen].sum()) / foot
            elif kind == "form":
                items[("form",)] = share
    stock = float(foot * (hi[2] - lo[2]))
    return result, stock, foot, float(hi[2] - lo[2]), {s: len(v) for s, v in lines.items()}


def rank(solid, views):
    """Score every direction of `views` = [(z, x, around)]; -> [(score, direction, x, text)], best first.

    score = share of the things to machine that open this way + half the share of the waste within reach from this side (half,
    because the waste of a step or a through profile opens to several sides and says less than a hole, which opens to one),
    then the footprint and at last the length, both only as strong as a tie-break needs. Surface that leans takes away from
    it, see leaning(): the direction in which the outline stands upright is worth more than a few holes, which can be drilled
    from the side in any case."""
    seen = [look(solid, *v) for v in views]
    smallest = min(s[1] for s in seen)
    spare, least = smallest - solid.volume, 1e-3 * solid.volume
    waste = max(spare, least)
    everything = {}
    for k, s in enumerate(seen):
        for sign in (1, -1):
            for name, count in s[0][sign][0].items():               # a floor faces one way, a through hole both
                full = (*name, k) if name[0] == "hole" else (*name, k, sign) if name[0] == "floor" else name
                everything[full] = max(everything.get(full, 0), count ** WEAK)
    total = sum(everything.values()) or 1.0
    foot, length = max(s[2] for s in seen), max(s[3] for s in seen)
    out = []
    for (z, x, around), (sides, stock, area, extent, drilled) in zip(views, seen):
        lean, hollow = (0.0, 0.0) if around else leaning(solid, z)  # the same for both ends, so no help on a round part
        for sign in (1, -1):
            items, hidden = sides[sign]
            # Air below the part when it stands tilted counts as out of reach: a tilted direction pays for its larger stock.
            # One that needs a larger block and still reaches no waste is never first: a tilted pocket must not tip the part.
            reach = max(0.0, 1 - hidden / waste)
            useless = reach == 0 and stock > 1.01 * smallest
            score = sum(c ** WEAK for c in items.values()) / total + reach / 2 + 0.05 * area / foot + 0.005 * extent / length
            score -= LEANS * max(0.0, lean - FREE) + HIDDEN * hollow + useless
            holes = drilled[sign]
            levels = sum(name[0] == "floor" for name in items)
            text = [f"{holes} hole{'s' * (holes != 1)}"] * bool(holes) + [f"{levels} floor level{'s' * (levels != 1)}"] * bool(levels)
            text = "opening this way: " + (", ".join(text + ["a free-form surface"] * (items.get(("form",), 0) > 0.5)) or "nothing")
            out.append((score, z * sign, x, text + (f"; {reach:.0%} of the waste is within reach" if spare > least else "")
                        + (f"; {lean:.0%} of the surface leans" if lean > FREE else "")))
    return sorted(out, key=lambda e: -e[0])


def directions(solid):
    """The axes worth a look, as [(z, x, None)]: normals of flat faces, axes of rounded walls, and what two flat walls have in
    common, as an extruded part may have no square end. If the part has none of these, its axes of inertia."""
    flat = sorted(((d["area"], d["normal"]) for _, d in solid.planes), key=lambda e: -e[0])
    drilled = {i for h in solid.holes for i in h[3]}
    pool = flat + [(d["area"], d["axis"]) for i, d in enumerate(solid.data) if "axis" in d and d["surface"] != "sphere" and i not in drilled]
    pool += [(0.0, unit(np.cross(a, b))) for (_, a), (_, b) in itertools.combinations(flat[:6], 2) if sine(a, b) > 0.1]
    pool = pool or [(d["area"], d["axis"]) for d in solid.data if "axis" in d] or [(1.0, a) for a in _spread(solid)]
    axes, ends = [], 0
    for k, (_, v) in enumerate(pool):                               # the largest flat face of a direction defines it
        if not any(parallel(e, v) for e in axes):
            axes.append(v)
            ends += k < len(flat)
    m = solid.mesh                                                  # those first that most of the surface is square or parallel to
    up = np.abs(m.normals @ np.transpose(axes))
    fits = m.areas @ ((up < SLANT) | (up > math.cos(SLANT)))
    if ends:                                                        # an axis without a flat end has to fit better than all with one
        fits[ends:][fits[ends:] < fits[:ends].max() * 1.001] = -1
    views = [(axes[k], footprint(solid, axes[k])[0], None) for k in np.argsort(-fits, kind="stable")[:12] if fits[k] >= 0]
    return [v for v in views if not _stands(solid, *v[:2])] or views


def leaning(solid, z):
    """-> (share of the surface that is neither level nor upright, share that is hidden from both ends as well).

    Outline walls, floors and corners rounded along z suit a tool along z. All the rest needs rows with a ball or a tilted
    plane for every face, the more so if it can only be reached from the side. The walls of holes do not count."""
    m = solid.mesh
    up = np.abs(m.normals @ z)
    count = ~np.isin(m.owner, [i for h in solid.holes for i in h[3]])
    use = count & (up > SLANT) & (up < math.cos(SLANT))
    whole = float(m.areas[count].sum())
    if not use.any():
        return 0.0, 0.0
    f, c, n = frame(z, across(z)), m.corners[use], m.normals[use]
    # Long triangles are partly hidden: each is asked at the middles of its four quarters, just off the surface.
    w = np.array([[2, 2, 2], [4, 1, 1], [1, 4, 1], [1, 1, 4]]) / 6
    p = (np.einsum("qk,tkj->tqj", w, c) + 0.02 * n[:, None]).reshape(-1, 3) @ f.T
    top, low, _ = m.along(f, p[:, :2])
    hidden = (top > p[:, 2] + 0.01) & (low < p[:, 2] - 0.01)
    return float(m.areas[use].sum()) / whole, float((hidden.reshape(-1, 4).mean(axis=1) * m.areas[use]).sum()) / whole


def _stands(solid, z, x):
    """A bar on its end: no vice holds it well, and its outline would need cutters as long as the bar. It lies down instead;
    what opens to its ends is then machined from the side."""
    wide, deep, high = np.ptp(solid.mesh.points @ frame(z, x).T, axis=0)
    return high > (2 if high > TALL else 3) * max(wide, deep)


def _spread(solid):
    """Principal directions of the surface, the longest first."""
    p, w = solid.mesh.centres, solid.mesh.areas
    p = p - np.average(p, axis=0, weights=w)
    return np.linalg.eigh((p * w[:, None]).T @ p)[1].T[::-1]


# ---- 3. the direction of X

def footprint(solid, z):
    """Candidates for X: along the longer side of the smallest rectangle around the part that is square to one of its walls."""
    walls = []
    for _, d in sorted(solid.planes, key=lambda e: -e[1]["area"]):
        n = d["normal"]
        if abs(n @ z) < PARALLEL and not any(parallel(n, w) or abs(n @ w) < PARALLEL for w in walls):
            walls.append(n)
    if not walls:                                                   # no flat walls: along the spread of the part
        p = solid.mesh.centres - solid.centroid
        p, w = p - np.outer(p @ z, z), solid.mesh.areas
        walls = [np.linalg.eigh((p * w[:, None]).T @ p)[1][:, 2]]
    sized = []
    for w in walls[:16]:
        f = frame(z, w)
        sized.append((*np.ptp(solid.mesh.points @ f[:2].T, axis=0), f))
    small = min(a * b for a, b, _ in sized)
    out = []
    for a, b, f in sized:
        if a * b < small * (1 + 1e-3):
            if a > b * (1 - 1e-3):
                out += [f[0], -f[0]]
            if b > a * (1 - 1e-3):                                  # both for a square
                out += [f[1], -f[1]]
    return out


def off_axis(solid, o, z):
    """Candidates for C zero on a round part: the angles of its largest feature that is not turned (all of them if equal)."""
    found = []
    for d in solid.data:
        centre = d["centroid"] - o
        centre = centre - z * (centre @ z)
        if d["surface"] == "plane":
            v = d["normal"] - z * (d["normal"] @ z)
            side = np.linalg.norm(np.cross(v, centre)) < 1e-3 * solid.size
            if np.linalg.norm(v) > 1e-3 and side:                   # a flat, or the floor of a keyway or a pocket
                found.append((d["area"], [v if v @ centre >= -1e-6 else -v]))
        elif "axis" in d and parallel(d["axis"], z):
            v = d["origin"] - o
            v = v - z * (v @ z)
            if np.linalg.norm(v) > 1e-2:                            # a hole beside the axis
                found.append((d["area"], [v]))
        elif "axis" in d:                                           # a radial hole
            v = d["axis"] - z * (d["axis"] @ z)
            if np.linalg.norm(v) > 1e-3:
                v = v if v @ centre >= 0 else -v
                found.append((d["area"], [v] if np.linalg.norm(centre) > 1e-2 else [v, -v]))
        elif d["surface"] == "freeform" and np.linalg.norm(centre) > 1e-2:
            found.append((d["area"], [centre]))
    if not found:
        return [across(z)]                                          # turned all over: any angle is as good
    most = max(a for a, _ in found)
    return [unit(v) for a, vs in found if a > most * (1 - 1e-4) for v in vs]


# ---- 4. ties

def settle(solid, frames, centre):
    """Choose between frames that are equally good, by the shape alone; -> (frame, how many different fronts
    are its true equals).

    First the end and the sides where more of the material lies, then higher moments of the faces. Frames that agree in all
    of these are the symmetry of the part, and any of them gives the same result."""
    if len(frames) == 1:
        return frames[0], 1
    areas = np.array([d["area"] for d in solid.data])
    middles = np.array([d["centroid"] for d in solid.data]) - solid.centroid
    keys = []
    for f in frames:
        x, y, z = (middles @ f.T / solid.size).T
        w = areas / areas.sum()
        heavy = f @ (solid.centroid - centre(f)) / solid.size       # light end in front, heavy side at +X
        m = [w @ q for q in (z, x, y, z**3, x**3, y**3, x*y, x*z, y*z, x*x, x*x*z, y*y*z, x*y*z, x*x*y, x*y*y, x*x*x*y, x*y*y*y, x*x*x*z)]
        keys.append([*(np.round(heavy[[2, 0, 1]] * [-1, 1, 1], 12)), *m])
    keys, left = np.array(keys), np.arange(len(frames))
    for k in range(keys.shape[1]):
        tol = 1e-5 if k < 3 else 1e-7
        left = left[keys[left, k] > keys[left, k].max() - tol]
    return frames[left[0]], len({tuple(np.round(frames[k][2], 6)) for k in left})


def parse_axis(text):
    """"X", "-Z" or "0,1,1" -> unit vector in file coordinates."""
    if isinstance(text, str):
        m = re.fullmatch(r"\s*([+-]?)\s*([XYZxyz])\s*", text)
        if m:
            return np.array(AXES[m[2].upper()], float) * (-1 if m[1] == "-" else 1)
        text = text.split(",")
    try:
        v = np.array([float(t) for t in text])
    except (TypeError, ValueError):
        v = np.zeros(0)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-9:
        raise ValueError("axis must be X, Y or Z with an optional sign, or three numbers such as 0,1,1")
    return unit(v)


def orient(solid, axis=None):
    """`axis` is a unit vector in file coordinates, or None for the automatic choice.

    -> rotation (rows = part axes in the file), point on the axis or None, radius or None, `orientation` of part.json."""
    user = axis
    if user is not None:
        known = [d.get("normal", d.get("axis")) for d in sorted(solid.data, key=lambda d: -d["area"]) if "normal" in d or "axis" in d]
        for v in known:                                             # typed numbers are rounded: take the face that was meant
            if np.linalg.norm(np.cross(v, user)) < np.radians(0.1):
                user = v if v @ user > 0 else -v
                break
    ring = round_envelope(solid, user)
    if ring:
        o, a, radius, share, why, block = ring
        xs = off_axis(solid, o, a)
        ranked = rank(solid, [(a, xs[0], (o, radius))])
        x_for = lambda z: xs
        what = f"round envelope of radius {radius:.6g} about this axis"
        if share < 1:
            what += f", {why}"
    else:
        o = radius = None
        ranked = rank(solid, [(user, footprint(solid, user)[0], None)] if user is not None else directions(solid))
        x_for = lambda z: footprint(solid, z)
        what = None
    if user is not None:
        ranked = [e for e in ranked if e[1] @ user > 0]
    level = [e for e in ranked if e[0] > ranked[0][0] - NEAR]

    boxes = {}

    def centre(f):
        """Middle of the exact box in this frame; the frames turned over or by half a turn have the same one."""
        key = tuple(np.abs(np.round(f[2 if ring else slice(None)], 6)).ravel())
        if key not in boxes:
            c = box_of(moved(solid.shape, f)).mean(axis=0)
            if ring:
                c[:2] = (f @ o)[:2]
            boxes[key] = f.T @ c
        return boxes[key]

    f, alike = settle(solid, [frame(e[1], x) for e in level for x in x_for(e[1])], centre)
    won = next(e for e in level if e[1] @ f[2] > 1 - 1e-9)
    others = [e for e in ranked if e is not won]
    if user is not None:
        return f, o, radius, {"method": "user", "confidence": 1.0, "reason": f"axis given by the user; {what + '; ' if what else ''}{won[3]}"}
    if not ring:                                                    # another way up, not just the other end of the same one:
        others = [e for e in others if not parallel(e[1], won[1])] or others        # it is tried when the first one fails
    near = any(e is others[0] for e in level) if others else False
    margin = (won[0] - others[0][0]) / max(won[0], 0.3) if others else 1.0          # of the winner over the runner-up
    note = ""
    if len(level) > 1 and alike == len(level):                      # the choice makes no difference
        note = f"; the part is the same from all {alike} sides that score best"
        if ring or near or not others:
            margin = 1.0
    elif near:
        note = "; close to a tie with the runner-up"
    elif len(level) > 1:
        note = "; the other end would do as well"
    tie = len(level) > 1
    if ring:
        sure = 0.95 if margin > 0.15 else 0.7 + max(margin, 0) * 5 / 3
        info = {"method": "round_envelope", "confidence": sure if share == 1 else min(sure, 0.4 + share / 2),
                "reason": f"{what}; front end: {won[3]}"}
    else:
        info = {"method": "feature_score", "confidence": min(0.95, 0.5 + 1.5 * max(margin, 0)), "reason": won[3]}
        if tie and all("nothing" in e[3] for e in ranked):
            info.update(method="longest_axis", reason="no feature tells the sides apart; the largest side, then the longest axis")
    info["reason"] += note
    second = (others[0][1], others[0][3]) if others else None
    if ring and block:                                              # milled from a block it might lie another way: tried if turning fails
        _, z, _, text = rank(solid, directions(solid))[0]
        if not parallel(z, a):
            second = z, f"milled from a block; {text}"
    if second:
        info["runner_up"] = {"axis_in_file": second[0], "reason": second[1]}
    return f, o, radius, info
