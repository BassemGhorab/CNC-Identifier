"""Holes: full internal cylinders, followed along their axis through steps, cones, floors and gaps."""
import math
from dataclasses import dataclass, field

import numpy as np

from .graph import TOL, axis_gap, clean, entry, parallel, same

# Metric coarse tap drills. M14 (12.0) is left out: far more 12.0 holes are plain holes.
TAP_DRILLS = {2.5: "M3", 3.3: "M4", 4.2: "M5", 5.0: "M6", 6.8: "M8", 8.5: "M10", 10.2: "M12", 14.0: "M16", 17.5: "M20", 21.0: "M24"}


@dataclass(eq=False)
class Rim:
    """One end of a cylinder: its extent along the axis, and what the wall meets there."""
    lo: float
    hi: float
    meets: list                         # [(edge, face)]
    kind: str = "open"                  # open, closed, or link (to another coaxial cylinder)
    path: list = field(default_factory=list)    # floors and cones between here and the closed end or the next cylinder
    to: object = None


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


def _bores(faces):
    """Internal cylinders on the same axis that together go all the way round. A rounded pocket corner does not."""
    out, todo = [], [f for f in faces if f.kind == "cylinder" and not f.outward]
    while todo:
        group = [todo.pop(0)]
        for f in group:                             # grows while it is read: halves of one wall share an edge
            more = [g for _, g in f.meets("tangent") if g in todo and same(g.radius, f.radius)
                    and axis_gap(g, f.origin, f.axis) < TOL]
            for g in dict.fromkeys(more):
                todo.remove(g)
                group.append(g)
        if sum(f.sweep for f in group) > 2 * math.pi - 1e-3:
            f = group[0]
            out.append(Bore(group, f.origin, f.axis, f.radius))
    return out


def _rims(bore):
    """The two end loops: edge loops that run round the axis. A crossing port also cuts an edge, but not round the axis."""
    loops = []
    for e, g in [m for f in bore.faces for m in f.meets("convex", "concave", "tangent") if m[1] not in bore.faces]:
        ends = [e.points[0], e.points[-1]]
        near = [lp for lp in loops if any(np.linalg.norm(p - q) < TOL for p in ends for q in lp[1])]
        merged = ([(e, g)], ends)
        for lp in near:
            loops.remove(lp)
            merged = (lp[0] + merged[0], lp[1] + merged[1])
        loops.append(merged)
    side = np.cross(bore.d, [1.0, 0, 0] if abs(bore.d[0]) < 0.9 else [0, 1.0, 0])
    side /= np.linalg.norm(side)
    up, rims = np.cross(bore.d, side), []
    for meets, _ in loops:
        w = np.vstack([e.points for e, _ in meets]) - bore.o
        turn = np.sort(np.arctan2(w @ up, w @ side))
        gap = max(np.diff(turn, append=turn[0] + 2 * math.pi))
        if gap < math.pi / 3:
            t = w @ bore.d
            rims.append(Rim(float(t.min()), float(t.max()), meets))
    return sorted(rims, key=lambda r: r.lo + r.hi)


def _follow(bore, rim, bores):
    """Walk from the end of a cylinder over coaxial floors and cones to whatever closes it or carries it on."""
    path, here, seen = [], {g for _, g in rim.meets}, set(bore.faces)
    while True:
        other = next((b for b in bores if b is not bore and here and here <= set(b.faces)
                      and axis_gap(b.faces[0], bore.o, bore.d) < TOL), None)
        if other:
            rim.kind, rim.path, rim.to = "link", path, other
            return
        if not here:
            rim.kind, rim.path = "closed", path
            return
        step = next(iter(here)) if len(here) == 1 else None
        flat = step and step.kind == "plane" and parallel(step.normal, bore.d)
        cone = step and step.kind == "cone" and not step.outward and axis_gap(step, bore.o, bore.d) < TOL
        if not (flat or cone):
            # Out in the open. Only a widening cone still belongs to the hole (countersink); a plane is the part's own face.
            rim.path = [f for f in path if f.kind == "cone"][:1]
            return
        path.append(step)
        seen.add(step)
        here = {g for _, g in step.meets("convex", "concave", "tangent")} - seen


def _join_gaps(bores, is_air):
    """A drill passes through both ears of a clevis in one go: same axis, same size, only air between them."""
    bores = list(bores)
    for a in list(bores):
        for b in list(bores):
            if a is b or a not in bores or b not in bores or not same(a.r, b.r) or axis_gap(b.faces[0], a.o, a.d) > TOL:
                continue
            if b.d @ a.d < 0:
                b.d, b.ends = -b.d, [Rim(-r.hi, -r.lo, r.meets, r.kind, r.path, r.to) for r in b.ends[::-1]]
            shift = (b.o - a.o) @ a.d
            end, start = a.ends[1], b.ends[0]
            if end.kind == start.kind == "open" and end.lo < start.lo + shift + TOL:
                steps = np.linspace(end.lo, start.hi + shift, 9)
                if all(is_air(a.o + t * a.d) for t in steps[1:-1]):
                    last = b.ends[1]
                    last.lo, last.hi = last.lo + shift, last.hi + shift
                    a.faces, a.ends, a.interrupted = a.faces + b.faces, [a.ends[0], last], True
                    bores.remove(b)
                    for c in bores:
                        for r in c.ends:
                            r.to = a if r.to is b else r.to
    return bores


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


def _outside(rim, bores):
    """False when this end opens into another hole, where no drill can start."""
    inner = {f for b in bores for f in b.faces}
    return not any(g in inner for _, g in rim.meets)


def _measure(chain, d, on_axis, ends_in_hole=False):
    """The holes of one stack, entered along d from its first cylinder. Depths count from the common mouth, because the
    drill starts there."""
    def rim(b, last):
        r = b.ends[1 if last == (b.d @ d > 0) else 0]
        s, sign = (b.o - o) @ d, 1 if b.d @ d > 0 else -1
        return r, max(s + sign * r.lo, s + sign * r.hi)

    o = chain[0].o
    first = rim(chain[0], False)[0]
    sink = next((f for f in first.path if first.kind == "open"), None)
    if sink:
        mouth = min((p - o) @ d for p in sink.points)
    else:
        mouth = entry(o, d, [g for _, g in first.meets])
        if mouth is None:
            mouth = min((p - o) @ d for e, _ in first.meets for p in e.points)
    at, out = o + mouth * d, []
    small = min(range(len(chain)), key=lambda i: chain[i].r)
    for i, b in enumerate(chain[:small + 1]):
        end, depth = rim(b, True)
        if end.kind == "open" and end.path:              # a countersink on the far side: the drill still goes right through
            depth = max((p - o) @ d for p in end.path[0].points)
        hole = {"faces": list(b.faces), "dia": 2 * b.r, "depth": depth - mouth, "at": at, "dir": d,
                "through": i == small and not ends_in_hole and end.kind != "closed"}
        if i < small or ends_in_hole or end.kind != "link":
            hole["faces"] += end.path                    # its floor or tip; at an open end a countersink on the far side
            cone = next((f for f in end.path if f.kind == "cone"), None)
            if cone and end.kind != "open":
                hole["tip"] = math.degrees(2 * abs(cone.half_angle))
        if i == 0 and sink:
            hole["faces"].append(sink)
            hole["csink_dia"] = 2 * max(np.linalg.norm(np.cross(p - o, d)) for p in sink.points)
            hole["csink_angle"] = math.degrees(2 * abs(sink.half_angle))
        if b.interrupted:
            hole["interrupted"] = True
        if on_axis:
            hole["on_axis"] = True
        if out and i == small and "tip" not in out[-1]:
            big = out.pop()                              # flat floor above the last cylinder: a counterbore
            hole["faces"] += big["faces"]
            hole.update(cbore_dia=big["dia"], cbore_depth=big["depth"])
            hole.update({k: big[k] for k in ("csink_dia", "csink_angle", "parent") if k in big})
        elif out:
            hole["parent"] = out[-1]
        out.append(hole)
    if small < len(chain) - 1:                           # wider again behind: those are cut from the other side
        out += _measure(chain[:small:-1], -d, on_axis, True)
    return out


def _group(holes, about_z):
    """Equal holes in one plane form one entry, so that one drill cycle can make them all."""
    groups = {}
    for h in holes:
        dims = tuple((k, round(float(h[k]), 4)) for k in ("dia", "depth", "tip", "cbore_dia", "cbore_depth", "csink_dia", "csink_angle") if k in h)
        parent = round(h["parent"]["dia"], 4) if "parent" in h else None
        key = (dims, h["through"], h.get("interrupted"), h.get("on_axis"), parent, tuple(np.round(h["dir"], 5) + 0.0), round(h["at"] @ h["dir"], 3))
        groups.setdefault(key, []).append(h)
    out = []
    for same_holes in groups.values():
        h = same_holes[0]
        f = {"type": "hole", "faces": [f.id for g in same_holes for f in g["faces"]], "dia": clean(h["dia"]), "depth": clean(h["depth"]),
             "through": h["through"]}
        f.update({k: clean(h[k]) for k in ("tip", "cbore_dia", "cbore_depth", "csink_dia", "csink_angle") if k in h})
        f.update(at=sorted(clean(g["at"]) for g in same_holes), count=len(same_holes), dir=clean(h["dir"]))
        f.update({k: True for k in ("on_axis", "interrupted") if h.get(k)})
        reach = [math.hypot(*g["at"][:2]) for g in same_holes]
        if about_z and len(reach) > 2 and abs(h["dir"][2]) > 1 - 1e-6 and max(reach) - min(reach) < TOL:
            f["pcd"] = clean(2 * reach[0])
        thread = next((m for d, m in TAP_DRILLS.items() if same(d, h["dia"], 0.01)), None)
        if thread:
            f["thread_hint"] = f"{thread} tap drill"
        if "parent" in h:
            f["parent"] = next(g for g in out if h["parent"]["faces"][0].id in g["faces"])
        out.append(f)
    return out


def find(faces, about_z, is_air):
    """[hole features]. On a round part a coaxial hole is a bore for the turning tool, unless a drill tip ends it."""
    bores = _bores(faces)
    for b in bores:
        b.ends = _rims(b)
    bores = [b for b in bores if len(b.ends) == 2]
    for b in bores:
        for r in b.ends:
            _follow(b, r, bores)
    bores = _join_gaps(bores, is_air)
    holes = []
    for chain, d in _stacks(bores):
        first, last = (c.ends[0 if end == (c.d @ d > 0) else 1] for c, end in ((chain[0], True), (chain[-1], False)))
        if first.kind == last.kind == "closed":
            continue                                     # a cavity: nothing can enter it
        if first.kind == last.kind == "open":
            # enter from outside the part, then from the wider end, then by the usual direction
            rank = [(not _outside(r, bores), -round(b.r, 4)) for r, b in ((first, chain[0]), (last, chain[-1]))]
            back = rank[1] < rank[0] or rank[0] == rank[1] and drill_direction(d) @ d < 0
        else:
            back = first.kind == "closed"
        if back:
            chain, d, last = chain[::-1], -d, first
        centred = about_z and parallel(d, [0, 0, 1.0]) and np.linalg.norm(chain[0].o[:2]) < TOL
        if centred:
            if not (last.kind == "closed" and last.path and last.path[-1].kind == "cone"):
                continue
            keep = len(chain) - 1                        # only what a drill leaves; the flat-floored steps are bored
            while keep and any(f.kind == "cone" for r in chain[keep - 1].ends if r.to is chain[keep] for f in r.path):
                keep -= 1
            chain = chain[keep:]
        holes += _measure(chain, d, centred)
    holes.sort(key=lambda h: -round(h["dia"], 4))       # parents, which are wider, come first
    return _group(holes, about_z)
