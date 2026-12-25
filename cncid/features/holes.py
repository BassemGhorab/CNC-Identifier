"""Holes: full internal cylinders, followed along their axis through steps, cones, floors and gaps."""
import math
from dataclasses import dataclass, field, replace

import numpy as np

from . import safety
from .graph import TOL, axis_gap, clean, entry, loops, parallel, same, same_surface

# Metric coarse tap drills. M14 (12.0) is left out: far more 12.0 holes are plain holes.
TAP_DRILLS = {2.05: "M2.5", 2.5: "M3", 3.3: "M4", 4.2: "M5", 5.0: "M6", 6.8: "M8", 8.5: "M10", 10.2: "M12", 14.0: "M16", 17.5: "M20", 21.0: "M24"}
# The usual tap drills for UNC and UNF, in inches; looked at only when the file is in inches. 1-8 (7/8) is left out like M14.
INCH_DRILLS = {0.07: "2-56 UNC", 0.089: "4-40 UNC", 0.1065: "6-32 UNC", 0.136: "8-32 UNC", 0.1495: "10-24 UNC", 0.159: "10-32 UNF",
               0.201: "1/4-20 UNC", 0.213: "1/4-28 UNF", 0.257: "5/16-18 UNC", 0.272: "5/16-24 UNF", 0.3125: "3/8-16 UNC", 0.332: "3/8-24 UNF",
               0.368: "7/16-14 UNC", 0.3906: "7/16-20 UNF", 0.4219: "1/2-13 UNC", 0.4531: "1/2-20 UNF", 0.5312: "5/8-11 UNC", 0.5781: "5/8-18 UNF",
               0.6562: "3/4-10 UNC", 0.6875: "3/4-16 UNF"}


@dataclass(eq=False)
class Rim:
    """One end of a cylinder: its extent along the axis, and what the wall meets there."""
    lo: float
    hi: float
    meets: list                         # [(edge, face)]
    kind: str = "open"                  # open, closed, or link (to another coaxial cylinder)
    path: list = field(default_factory=list)    # floors and cones between here and the closed end or the next cylinder
    to: object = None
    beyond: list = field(default_factory=list)  # faces of the part round an open mouth
    lip: object = None                          # the rounding of that mouth, a feature of its own


@dataclass(eq=False)
class Bore:
    """A full internal cylinder of one radius; its positions are measured along `d` from the axis point `o`."""
    faces: list
    o: np.ndarray
    d: np.ndarray
    r: float
    ends: list = None
    interrupted: bool = False


def drill_direction(d):
    """Of the two ways through an open hole take downwards (-Z), else along the positive side of its largest component."""
    big = d[2] if abs(d[2]) > 1e-6 else d[int(np.argmax(np.round(np.abs(d), 6)))]
    return -d if (big > 0) == (abs(d[2]) > 1e-6) else d


def _rims(bore):
    """The two end loops: edge loops that run round the axis. A crossing port also cuts an edge, but not round the axis."""
    whole = all(f.full for f in bore.faces)
    edges = {e: g for f in bore.faces for e, g in f.meets() if g not in bore.faces and (whole or e.line is None)}
    side = np.cross(bore.d, [1.0, 0, 0] if abs(bore.d[0]) < 0.9 else [0, 1.0, 0])
    side /= np.linalg.norm(side)
    up, rims = np.cross(bore.d, side), []
    for loop in loops(edges):
        w = np.vstack([e.points for e in loop]) - bore.o
        turn = np.sort(np.arctan2(w @ up, w @ side))
        gap = max(np.diff(turn, append=turn[0] + 2 * math.pi))
        if gap < math.pi / 3 + 2 * math.pi - bore.faces[0].sweep:
            t = w @ bore.d
            rims.append(Rim(float(t.min()), float(t.max()), [(e, edges[e]) for e in loop]))
    return sorted(rims, key=lambda r: r.lo + r.hi)


def _follow(bore, rim, bores):
    """Walk from the end of a cylinder over coaxial floors, cones and corner roundings to whatever closes it, or to the
    next cylinder. Holes in a floor do not matter; something that stands on it makes the whole a pocket with an island."""
    seen, meets = set(bore.faces), rim.meets
    if not bore.faces[0].full:                           # the cut that laid the hole open is no part of its end
        seen |= {g for f in bore.faces for e, g in f.meets() if e.line is not None}
    coaxial = lambda f: f.kind != "plane" and axis_gap(f, bore.o, bore.d) < TOL and not f.outward
    ball = lambda f: f.kind == "sphere" and not f.outward and np.linalg.norm(np.cross(f.origin - bore.o, bore.d)) < TOL
    rim.kind, rim.path, rim.to = "open", [], None
    while True:
        here = [g for g in dict.fromkeys(g for _, g in meets) if g not in seen]
        # a hole across that just touches this rim is not what the wall ends at
        own = [g for g in here if g.kind == "plane" and parallel(g.normal, bore.d) or coaxial(g) or ball(g)]
        if own and all(g in own or g.kind == "cylinder" and not g.outward and g.full and not parallel(g.axis, bore.d) for g in here):
            here = own
        rim.to = next((b for b in bores if b is not bore and any(g in b.faces for g in here) and axis_gap(b.faces[0], bore.o, bore.d) < TOL), None)
        if rim.to:
            rim.kind = "link"
            return
        if not here:
            rim.kind = "closed"
            return
        f = here[0]
        whole = all(g is f or same_surface(f, g) for g in here)      # holes may part a floor or a tip into pieces
        around = [(e, g) for k in here for e, g in k.meets() if g not in here]
        if whole and f.kind == "plane" and parallel(f.normal, bore.d):
            rest = [(e, g) for e, g in around if g not in seen]
            into = next((b for b in bores if b is not bore and any(g in b.faces for _, g in rest) and axis_gap(b.faces[0], bore.o, bore.d) < TOL), None)
            sink = [(e, g) for e, g in rest if g.kind == "cone" and coaxial(g)]
            inside = any(e.bend != "convex" for e, g in meets if g in here)
            if into or inside and sink:
                meets = [(e, g) for e, g in rest if into and g in into.faces or not into and g is sink[0][1]]
            elif inside:
                rim.kind = "blocked" if any(e.bend != "convex" for e, _ in rest) else "closed"
                rim.path += here
                return
            else:
                break
        elif whole and (f.kind in ("cone", "torus") and coaxial(f) or ball(f)):
            meets = around
        else:
            break
        rim.path += here
        seen |= set(here)
    cone = rim.path[-1] if rim.path else None
    if cone and cone.kind == "cone" and all(f.kind == "cone" for f in rim.path) and \
            max(np.linalg.norm(np.cross(p - bore.o, bore.d)) for p in cone.points) < bore.r + TOL:
        rim.kind = "closed"                              # a drill's tip that has only just broken out, into a hole across
        return
    # Out in the open. Only widening cones still belong to the hole; a rounded mouth is an edge rounding of its own.
    rim.path = [f for f in rim.path if f.kind == "cone"]
    if len(here) == 1 and here[0].kind == "torus" and here[0].outward and axis_gap(here[0], bore.o, bore.d) < TOL:
        rim.lip, meets = here[0], here[0].meets("tangent")
        seen |= set(rim.path)
    rim.beyond = [g for _, g in meets if g not in seen and g not in here] or here


def _flip(b):
    b.d, b.ends = -b.d, [replace(r, lo=-r.hi, hi=-r.lo) for r in b.ends[::-1]]


def _absorb(a, b, bores):
    """Bore a goes on as b, of the same size, which lies beyond its end."""
    if b.d @ a.d < 0:
        _flip(b)
    shift = (b.o - a.o) @ a.d
    a.faces, a.ends = a.faces + b.faces, [a.ends[0], replace(b.ends[1], lo=b.ends[1].lo + shift, hi=b.ends[1].hi + shift)]
    bores.remove(b)
    for r in [r for c in bores for r in c.ends if r.to is b]:
        r.to = a


def _room(bore, start, end, is_air):
    """True when there is nothing but air for a drill as wide as the bore between two places on its axis."""
    x = np.cross(bore.d, [1.0, 0, 0] if abs(bore.d[0]) < 0.9 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(bore.d, x)
    round_ = [np.zeros(3), *(0.95 * bore.r * s * v for v in (x, y) for s in (1, -1))]
    return all(is_air(bore.o + t * bore.d + w) for t in np.linspace(start, end, 9 + min(60, int(abs(end - start) / 2)))[1:-1] for w in round_)


def _join_gaps(bores, is_air):
    """A drill passes through both ears of a clevis in one go: same axis, same size, only air between them."""
    bores = list(bores)
    for a in list(bores):
        for b in list(bores):
            if a is b or a not in bores or b not in bores or not same(a.r, b.r) or axis_gap(b.faces[0], a.o, a.d) > TOL:
                continue
            if b.d @ a.d < 0:
                _flip(b)
            shift = (b.o - a.o) @ a.d
            end, start = a.ends[1], b.ends[0]
            if end.kind == start.kind == "open" and end.lo < start.lo + shift + TOL and _room(a, end.lo, start.hi + shift, is_air):
                _absorb(a, b, bores)
                a.interrupted = True
    return bores


def _recesses(bores, turned):
    """[(bore, wider cylinder, its faces)]: grooves inside a hole, such as one for a circlip. They are wider than whatever leads
    to them, so no drill makes them. The hole itself goes on as if they were not there, down to the far wall of a recess
    at its end. turned(bore): on the axis of a round part, where the half-section has them."""
    out = []
    while True:
        for c in bores:
            near = [r.to for r in c.ends if r.kind == "link"]
            if turned(c) or not near or any(r.kind not in ("link", "closed") for r in c.ends) or any(b.r > c.r - TOL for b in near):
                continue
            a = max(near, key=lambda b: b.r)
            if c.ends[0].to is not a:
                _flip(c)
            if a.d @ c.d < 0:
                _flip(a)
            if a.ends[1].to is c and c.ends[0].to is a:
                break
        else:
            return out
        far, shift = c.ends[1], (c.o - a.o) @ a.d
        faces = c.faces + a.ends[1].path + c.ends[0].path
        if far.to and same(far.to.r, a.r):
            faces += far.path + [f for r in far.to.ends if r.to is c for f in r.path]
            _absorb(a, far.to, bores)
        else:
            a.ends[1] = replace(far, lo=far.lo + shift, hi=far.hi + shift)
        for r in [r for b in bores for r in b.ends if r.to is c]:
            r.to = a
        bores.remove(c)
        out.append((a, c, list(dict.fromkeys(faces))))


def _stacks(bores):
    """Chains of linked cylinders on one axis, each in order along the direction of its first member."""
    left = list(bores)
    while left:
        chain = [left[0]]
        d = chain[0].d
        for front in (False, True):
            while True:
                b = chain[0] if front else chain[-1]
                r = b.ends[0 if front == (b.d @ d > 0) else 1]
                if r.kind != "link" or r.to in chain or r.to not in left:
                    break
                chain.insert(0 if front else len(chain), r.to)
        for b in chain:
            left.remove(b)
        yield chain, d


def _outside(bore, rim, d, clear):
    """False when this end opens into another hole, or when something stands in the way of a drill that comes along d."""
    if any(g.kind == "cylinder" and not g.outward and g.full for _, g in rim.meets):
        return False
    t = min(p @ d for e, _ in rim.meets for p in e.points)
    return clear(bore.o + (t - bore.o @ d) * d, d)


def _wide_open(bore, d, clear):
    """True when a drill as wide as the hole gets to it along d, and not only its axis."""
    t = min(p @ d for f in bore.faces for p in f.points)
    x = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    at = bore.o + (t - bore.o @ d) * d
    return all(clear(at + 0.95 * bore.r * (math.cos(a) * x + math.sin(a) * y), d) for a in np.arange(8) * math.pi / 4)


def _measure(chain, d, on_axis, ends_in_hole=False):
    """The holes of one stack, entered along d from its first cylinder. Depths count from the common mouth, because the
    drill starts there."""
    def rim(b, last):
        r = b.ends[1 if last == (b.d @ d > 0) else 0]
        s, sign = (b.o - o) @ d, 1 if b.d @ d > 0 else -1
        return r, max(s + sign * r.lo, s + sign * r.hi)

    def cone(sinks):
        """Fields of a countersink. A centre drill may leave a second, flatter cone outside the first: a protection."""
        f = sinks[0]
        return {"csink_dia": 2 * max(np.linalg.norm(np.cross(p - o, d)) for p in f.points), "csink_angle": math.degrees(2 * abs(f.half_angle))}

    def sink(f, way, dia):
        """A broken edge deeper in the stack, with the centre of its wide end and the way of the tool that cuts it."""
        r = np.array([np.linalg.norm(np.cross(p - o, d)) for p in f.points])
        return {**cone([f]), "at": o + float((f.points[r > r.max() - TOL] @ d).mean() - o @ d) * d, "dir": way, "dia": dia}

    o = chain[0].o
    first, _ = rim(chain[0], False)
    sinks = first.path if first.kind == "open" else []
    around = [p for f in sinks for p in f.points] or [p for e, _ in first.meets for p in e.points]
    edge = min((p - o) @ d for p in around)
    if first.kind == "open":
        mouth = entry(o, d, first.beyond, edge - chain[0].r)
    else:
        mouth = entry(o, d, [g for _, g in first.meets])
    mouth = edge if mouth is None else mouth
    at, out, below = o + mouth * d, [], []
    small = min(range(len(chain)), key=lambda i: chain[i].r)
    for i, b in enumerate(chain[:small + 1]):
        end, depth = rim(b, True)
        if end.kind == "open" and (end.path or end.lip): # broken edges on the far side: the drill still goes right through
            depth = max((p - o) @ d for f in end.path + ([end.lip] if end.lip else []) for p in f.points)
        if end.kind == "open" and not end.path:          # out through a round side: the crown, not the nearest sample of the edge
            out_at = entry(o, -d, [g for g in end.beyond if g.kind == "cylinder" and g.outward])
            depth = -out_at if out_at is not None and 0 < -out_at - depth < b.r else depth
        hole = {"faces": [*b.faces, *below], "dia": 2 * b.r, "at": at, "dir": d, "through": i == small and not ends_in_hole and end.kind != "closed"}
        if below:
            hole["sinks"] = [sink(f, d, 2 * b.r) for f in below[:1]]
        below = []
        if i < small or ends_in_hole or end.kind != "link":
            own = end.path                               # its floor or tip; at an open end a countersink on the far side
            floor = max((k for k, f in enumerate(own) if f.kind == "plane"), default=None)
            if end.kind == "link" and floor is not None:
                own, below = own[:floor + 1], own[floor + 1:]    # the broken edge of the smaller hole in this floor
            hole["faces"] += own
            if end.kind != "open":
                tip = next((f for f in own if f.kind == "cone"), None)
                corner = next((f for f in own if f.kind in ("torus", "sphere")), None)
                if tip and floor is None:
                    hole["tip"] = math.degrees(2 * abs(tip.half_angle))
                elif corner:                             # depth is then that of the floor, not of the straight wall
                    hole["floor_r"] = corner.minor or corner.radius
                    depth = (own[floor].origin - o) @ d if floor is not None else (corner.origin - o) @ d + corner.radius
        hole["depth"] = depth - mouth
        if end.kind == "open" and end.path:              # one drilling, but this countersink is cut from the other side
            hole["back"] = {**cone(end.path), "at": o + depth * d}
        if i == 0 and sinks:
            hole["faces"] += sinks
            hole.update(cone(sinks))
        if b.interrupted:
            hole["interrupted"] = True
        if on_axis:
            hole["on_axis"] = True
        if out and i == small and "tip" not in out[-1]:
            big = out.pop()                              # flat floor above the last cylinder: a counterbore
            hole["faces"] += big["faces"]
            hole.update(cbore_dia=big["dia"], cbore_depth=big["depth"])
            hole.update({k: big[k] for k in ("csink_dia", "csink_angle", "parent") if k in big})
            if "floor_r" in big:
                hole["floor_r"] = big["floor_r"]
            if "csink_dia" not in hole and "sinks" in hole:      # the only one: a field of the hole itself
                hole.update({k: hole["sinks"][0][k] for k in ("csink_dia", "csink_angle")})
                del hole["sinks"]
            hole["sinks"] = big.get("sinks", []) + hole.get("sinks", [])
        elif out:
            hole["parent"] = out[-1]
        out.append(hole)
    beyond = rim(chain[-1], True)[0].kind
    if small < len(chain) - 1 and beyond == "open":      # wider again behind: those are cut from the other side
        path = rim(chain[small], True)[0].path
        edges = path[:next((k for k, f in enumerate(path) if f.kind == "plane"), 0)]
        out[-1]["faces"] += edges
        out[-1]["sinks"] = out[-1].get("sinks", []) + [sink(f, -d, out[-1]["dia"]) for f in edges if f.kind == "cone"]
        if edges:                                        # the drill comes out in that floor, beyond the broken edge
            out[-1]["depth"] = max((p - o) @ d for f in edges for p in f.points) - mouth
        out += _measure(chain[:small:-1], -d, on_axis, True)
    return out


def _circle(at, d, about_z, axes):
    """Pitch circle diameter of equal holes. Four holes in a rectangle are not a bolt circle, so it takes even spacing
    and a reason: the part's own axis, another hole in the middle, or at least five of them."""
    p = np.array(at)
    if len(p) < 3:
        return None
    r = np.hypot(p[:, 0], p[:, 1])
    if about_z and abs(d[2]) > 1 - 1e-6 and np.ptp(r) < TOL and r[0] > TOL:
        return 2 * r[0]
    centre = p.mean(0)
    w = p - centre
    r = np.linalg.norm(w, axis=1)
    if np.ptp(r) > 1e-3 or r[0] < TOL:
        return None
    x, y = w[0] / r[0], np.cross(d, w[0] / r[0])
    turn = np.sort(np.arctan2(w @ y, w @ x))
    even = np.ptp(np.diff(turn, append=turn[0] + 2 * math.pi)) < 1e-3
    middle = any(np.linalg.norm(np.cross(o - centre, d)) < 1e-3 and parallel(a, d) for o, a in axes)
    return 2 * r[0] if even and (len(p) > 4 or middle) else None


def _groove(bore, c, faces, hole):
    """The groove that a recess makes in a hole, on the line of its axis. Its width runs along the axis, its depth across."""
    d = hole["dir"]
    ends = sorted((c.o + t * c.d for t in (c.ends[0].lo, c.ends[1].hi)), key=lambda p: p @ d)
    more = {"z": sorted((clean(p[2]) for p in ends), reverse=True)} if abs(d[2]) > 1 - 1e-6 else {}
    return {"type": "id_groove", "faces": [f.id for f in faces], "dia": clean(2 * c.r), "width": clean((ends[1] - ends[0]) @ d), "depth": clean(c.r - bore.r),
            **more, "at": [clean(ends[0])], "count": 1, "dir": clean(d)}


def _group(holes, about_z, axes, grooves=(), threads=()):
    """Equal holes in one plane form one entry, so that one drill cycle can make them all. grooves: [(hole, feature)];
    threads: [(tap drill, thread)]"""
    sizes = ("dia", "depth", "tip", "cbore_dia", "cbore_depth", "csink_dia", "csink_angle", "floor_r")
    groups = {}
    for h in holes:
        dims = tuple((k, round(float(h[k]), 4)) for k in sizes if k in h)
        parent = round(h["parent"]["dia"], 4) if "parent" in h else None
        back = tuple(round(float(h["back"][k]), 4) for k in ("csink_dia", "csink_angle")) if "back" in h else None
        sinks = tuple((round(float(k["csink_dia"]), 4), round(float(k["csink_angle"]), 4), round((k["at"] - h["at"]) @ h["dir"], 3), k["dir"] @ h["dir"] > 0)
                      for k in h.get("sinks", []))
        key = (dims, back, sinks, h["through"], h.get("interrupted"), h.get("on_axis"), parent, tuple(np.round(h["dir"], 5) + 0.0), round(h["at"] @ h["dir"], 3))
        groups.setdefault(key, []).append(h)
    if about_z:                                          # two bolt circles of equal holes are two features
        for key, found in list(groups.items()):
            rings = {}
            for h in found:
                rings.setdefault(round(math.hypot(*h["at"][:2]), 3), []).append(h)
            if abs(found[0]["dir"][2]) > 1 - 1e-6 and len(rings) > 1 and all(len(v) > 2 for v in rings.values()):
                del groups[key]
                groups.update({(key, r): v for r, v in rings.items()})
    out, entry_of = [], {}
    for same_holes in sorted(groups.values(), key=lambda v: -round(v[0]["dia"], 4)):
        h = same_holes[0]
        f = {"type": "hole", "faces": [f.id for g in same_holes for f in g["faces"]], "dia": clean(h["dia"]), "depth": clean(h["depth"]),
             "through": h["through"]}
        f.update({k: clean(h[k]) for k in sizes[2:] if k in h})
        same_holes = sorted(same_holes, key=lambda g: clean(g["at"]))
        f.update(at=[clean(g["at"]) for g in same_holes], count=len(same_holes), dir=clean(h["dir"]))
        if "back" in h:                                  # in the order of `at`
            f["info"] = {"back": {"csink_dia": clean(h["back"]["csink_dia"]), "csink_angle": clean(h["back"]["csink_angle"]),
                                  "at": [clean(g["back"]["at"]) for g in same_holes], "dir": clean(-h["dir"])}}
        if h.get("sinks"):                               # every further broken edge, each with one centre for every `at`
            f.setdefault("info", {})["sinks"] = [
                {"at": [clean(g["sinks"][i]["at"]) for g in same_holes], **{k: clean(s[k]) for k in ("dir", "csink_dia", "csink_angle", "dia")}}
                for i, s in enumerate(h["sinks"])]
        f.update({k: True for k in ("on_axis", "interrupted") if h.get(k)})
        pitch = _circle([g["at"] for g in same_holes], h["dir"], about_z, axes)
        if pitch:
            f["pcd"] = clean(pitch)
        thread = next((m for d, m in threads if same(d, h["dia"], 0.01)), None)
        if thread:
            f["thread_hint"] = f"{thread} tap drill"
        entry_of.update((id(g), f) for g in same_holes)
        out.append(f)
    for h in holes:                                      # at the end: a recess behind a narrower mouth is wider than its parent
        parent = entry_of.get(id(h.get("parent")))
        if parent is not None:
            entry_of[id(h)].setdefault("parent", parent)
    return out + [{**f, "parent": entry_of[id(h)]} for h, f in grooves]


def find(faces, about_z, is_air, clear, partial=(), notes=None, inch=False):
    """[hole features]. On a round part a coaxial hole is a bore for the turning tool, unless a drill tip ends it.

    partial: ids of cylinders that no other rule wants. Whole ones that a drill can get to are holes, wherever they lie. So
    are those that a slit or slot has cut open, if they are more than half round or have a drill's tip. A stack of holes that
    cannot be measured is left out, with a note. inch: the file is in inches, so that a hole may be for a UNC or UNF thread."""
    notes = [] if notes is None else notes
    tipped = lambda f: any(g.kind == "cone" and not g.outward and axis_gap(g, f.origin, f.axis) < TOL for _, g in f.meets("concave"))
    # only walls that go all the way round: a rounded pocket corner is part of a cylinder too
    hollow = [f for f in faces if f.kind == "cylinder" and not f.outward and (f.id in partial if partial else f.full)]
    bores = [Bore([f], f.origin, f.axis, f.radius) for f in hollow if f.full or f.sweep > math.pi + 0.1 or tipped(f)]
    for b in bores:
        b.ends, b.interrupted = _rims(b), not b.faces[0].full
    bores = [b for b in bores if len(b.ends) == 2]
    while True:
        for b in bores:
            for r in b.ends:
                _follow(b, r, bores)
        free = [b for b in bores if all(r.kind != "blocked" for r in b.ends)]
        if len(free) == len(bores):
            break
        bores = free
    bores = _join_gaps(bores, is_air)
    coaxial = lambda b: about_z and parallel(b.d, [0, 0, 1.0]) and np.linalg.norm(b.o[:2]) < TOL
    recesses, holes, grooves = _recesses(bores, coaxial), [], []
    for chain, d in _stacks(bores):
        first, last = (c.ends[0 if end == (c.d @ d > 0) else 1] for c, end in ((chain[0], True), (chain[-1], False)))
        if first.kind == last.kind == "closed":
            continue                                     # a cavity: nothing can enter it
        if first.kind == last.kind == "open":
            # enter from outside the part, then from the wider end, then by the usual direction
            rank = [(not _outside(b, r, way, clear), -round(b.r, 4)) for r, b, way in ((first, chain[0], d), (last, chain[-1], -d))]
            back = rank[1] < rank[0] or rank[0] == rank[1] and drill_direction(d) @ d < 0
        else:
            back = first.kind == "closed"
        if back:
            chain, d, last = chain[::-1], -d, first
        if partial and chain[0].faces[0].full and not _wide_open(chain[0], d, clear):
            continue                                     # a chamber behind a narrower hole
        centred = coaxial(chain[0])
        if centred:
            if not (last.kind == "closed" and last.path and last.path[-1].kind == "cone") and not partial:
                continue
            keep = len(chain) - 1                        # only what a drill leaves; the flat-floored steps are bored
            while keep and any(all(f.kind == "cone" for f in r.path) for r in chain[keep - 1].ends if r.to is chain[keep]):
                keep -= 1
            chain = chain[keep:]
        made = safety.attempt(f"holes at {chain[0].faces[0].id}", notes, [], _measure, chain, d, centred)
        holes += made
        for b, c, own in recesses:
            hole = next((h for h in made if b.faces[0] in h["faces"]), None)
            if hole:
                grooves.append((hole, _groove(b, c, own, hole)))
    holes.sort(key=lambda h: -round(h["dia"], 4))       # parents, which are wider, come first
    threads = [*TAP_DRILLS.items(), *((25.4 * d, m) for d, m in INCH_DRILLS.items() if inch)]
    return safety.only_sound("holes", _group(holes, about_z, [(b.o, b.d) for b in bores], grooves, threads), notes)
