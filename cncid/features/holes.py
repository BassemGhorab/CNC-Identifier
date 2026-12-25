"""Holes: full internal cylinders, followed along their axis through steps, cones, floors and gaps."""
import math
from dataclasses import dataclass, field

import numpy as np

from .graph import TOL, axis_gap, clean, entry, loops, parallel, same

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
        rim.to = next((b for b in bores if b is not bore and any(g in b.faces for g in here) and axis_gap(b.faces[0], bore.o, bore.d) < TOL), None)
        if rim.to:
            rim.kind = "link"
            return
        if not here:
            rim.kind = "closed"
            return
        f = here[0]
        if len(here) == 1 and f.kind == "plane" and parallel(f.normal, bore.d):
            rest = [(e, g) for e, g in f.meets() if g not in seen]
            into = next((b for b in bores if b is not bore and any(g in b.faces for _, g in rest) and axis_gap(b.faces[0], bore.o, bore.d) < TOL), None)
            sink = [(e, g) for e, g in rest if g.kind == "cone" and coaxial(g)]
            inside = any(e.bend != "convex" for e, g in meets if g is f)
            if into or inside and sink:
                meets = [(e, g) for e, g in rest if into and g in into.faces or not into and g is sink[0][1]]
            elif inside:
                rim.kind = "blocked" if any(e.bend != "convex" for e, _ in rest) else "closed"
                rim.path.append(f)
                return
            else:
                break
        elif len(here) == 1 and (f.kind in ("cone", "torus") and coaxial(f) or ball(f)):
            meets = f.meets()
        else:
            break
        rim.path.append(f)
        seen.add(f)
    # Out in the open. Only widening cones still belong to the hole; a rounded mouth is an edge rounding of its own.
    rim.path = [f for f in rim.path if f.kind == "cone"]
    if len(here) == 1 and here[0].kind == "torus" and here[0].outward and axis_gap(here[0], bore.o, bore.d) < TOL:
        rim.lip, meets = here[0], here[0].meets("tangent")
        seen |= set(rim.path)
    rim.beyond = [g for _, g in meets if g not in seen and g not in here] or here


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


def _outside(bore, rim, d, clear):
    """False when this end opens into another hole, or when something stands in the way of a drill that comes along d."""
    if any(g.kind == "cylinder" and not g.outward and g.full for _, g in rim.meets):
        return False
    t = min(p @ d for e, _ in rim.meets for p in e.points)
    return clear(bore.o + (t - bore.o @ d) * d, d)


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
            floor = next((k for k, f in enumerate(own) if f.kind == "plane"), None)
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


def _group(holes, about_z, axes):
    """Equal holes in one plane form one entry, so that one drill cycle can make them all."""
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
    out = []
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
        thread = next((m for d, m in TAP_DRILLS.items() if same(d, h["dia"], 0.01)), None)
        if thread:
            f["thread_hint"] = f"{thread} tap drill"
        if "parent" in h:
            f["parent"] = next(g for g in out if h["parent"]["faces"][0].id in g["faces"])
        out.append(f)
    return out


def find(faces, about_z, is_air, clear, partial=()):
    """[hole features]. On a round part a coaxial hole is a bore for the turning tool, unless a drill tip ends it.

    partial: ids of cylinders that no other rule wants. More than half round, or with a drill's tip, they are holes that a slit or slot has cut open."""
    tipped = lambda f: any(g.kind == "cone" and not g.outward and axis_gap(g, f.origin, f.axis) < TOL for _, g in f.meets("concave"))
    # only walls that go all the way round: a rounded pocket corner is part of a cylinder too
    bores = [Bore([f], f.origin, f.axis, f.radius) for f in faces if f.kind == "cylinder" and not f.outward and (not f.full and (f.sweep > math.pi + 0.1 or tipped(f)) if partial else f.full) and (not partial or f.id in partial)]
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
    holes = []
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
        centred = about_z and parallel(d, [0, 0, 1.0]) and np.linalg.norm(chain[0].o[:2]) < TOL
        if centred:
            if not (last.kind == "closed" and last.path and last.path[-1].kind == "cone"):
                continue
            keep = len(chain) - 1                        # only what a drill leaves; the flat-floored steps are bored
            while keep and any(all(f.kind == "cone" for f in r.path) for r in chain[keep - 1].ends if r.to is chain[keep]):
                keep -= 1
            chain = chain[keep:]
        holes += _measure(chain, d, centred)
    holes.sort(key=lambda h: -round(h["dia"], 4))       # parents, which are wider, come first
    return _group(holes, about_z, [(b.o, b.d) for b in bores])
