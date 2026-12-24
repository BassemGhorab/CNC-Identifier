"""Turned features: the coaxial faces of a round part, read as one half-section in (radius, z).

A face is turned only if it lies on that half-section. The end walls of a milled slot, say, may also be square to the
axis, but no chain of the half-section passes through them.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .graph import TOL, clean, loops, parallel, same

Z = np.array([0, 0, 1.0])
UNDERCUT = 6.0      # mm; a wider recess before a shoulder is not a mere relief of the step in front of it
CHAMFER = 5.0       # mm along the axis; a longer cone is a taper that needs its own passes


@dataclass(eq=False)
class Seg:
    faces: list
    kind: str                       # plane, cylinder, cone, torus, sphere
    p: tuple                        # (radius, z), in walking order once chained
    q: tuple
    centre: tuple | None = None
    feature: dict | None = None
    tags: dict = field(default_factory=dict)


def _rings(face):
    """{(radius, z): angle covered} of the arcs about Z that bound a face. Milling cuts into a turned face but leaves
    arcs of its rings."""
    out = {}
    for e in face.edges:
        if e.circle and parallel(e.circle[1], Z) and np.hypot(*e.circle[0][:2]) < TOL:
            k = (clean(e.circle[2]), clean(e.circle[0][2]))
            out[k] = out.get(k, 0.0) + e.sweep
    return out


def _disc(face, rings, hole_faces):
    """(inner, outer) radius that a plane across Z had before milling, or None if turning cannot have made it."""
    turn = np.sort(np.arctan2(*face.points[:, 1::-1].T))
    if not rings and np.diff(turn, append=turn[0] + 2 * math.pi).max() > math.pi:
        return None                                      # off the axis and without an arc about it
    r = np.hypot(*face.points[:, :2].T)
    lo, hi = clean(r.min()), clean(r.max())
    inner = [k for k, _ in rings if same(k, lo) and not same(k, hi)]
    if inner:
        drilled = any(g.id in hole_faces and e.circle and same(e.circle[2], lo) and np.hypot(*e.circle[0][:2]) < TOL
                      for e, g in face.meets("convex", "concave"))
        return (0.0 if drilled else inner[0]), hi        # a centre hole is drilled, so it is not in the profile
    for loop in loops(face.edges):                       # a square or hexagon standing on the face: its corners were turned
        p = np.vstack([e.points for e in loop])
        turn = np.sort(np.arctan2(p[:, 1], p[:, 0]))
        if any(face in e.faces and e.bend == "concave" for e in loop) and np.diff(turn, append=turn[0] + 2 * math.pi).max() < math.pi:
            r = np.hypot(p[:, 0], p[:, 1])
            if not same(clean(r.max()), hi):
                return clean(r.max()), hi
    return 0.0, hi


def _segment(face, hole_faces):
    """The line or arc of the half-section that this face makes, as it was before milling."""
    rings = sorted(_rings(face))
    if face.kind == "plane":
        if not parallel(face.normal, Z):
            return None
        z = clean(face.origin[2])
        lo, hi = _disc(face, rings, hole_faces) or (0.0, 0.0)
        return Seg([face], "plane", (lo, z), (hi, z)) if hi - lo > TOL else None
    if face.kind == "freeform" or np.linalg.norm(face.origin[:2]) > TOL or face.kind != "sphere" and not parallel(face.axis, Z):
        return None
    zc = float(face.origin[2])
    if len(rings) < 2:
        lo, hi = face.span(Z)
        if face.kind == "cylinder":
            rings = [(clean(face.radius), clean(lo)), (clean(face.radius), clean(hi))]
        elif face.kind == "sphere" and rings:
            end = zc + math.copysign(face.radius, face.middle[2] * (1 if face.outward else -1))
            rings.append((0.0, clean(end)))
        elif face.kind == "cone" and rings:
            rings.append((0.0, clean(zc - face.radius / math.tan(face.half_angle) * face.axis[2])))
    if len(rings) < 2:
        return None
    rings.sort(key=lambda k: (k[1], k[0]))
    centre = {"torus": (clean(face.radius), clean(zc)), "sphere": (0.0, clean(zc))}.get(face.kind)
    return Seg([face], face.kind, rings[0], rings[-1], centre)


def _near(a, b):
    return same(a[0], b[0]) and same(a[1], b[1])


def _unite(segs):
    """Milling can cut a turned face into pieces that no longer touch. Pieces of one cylinder, cone or plane whose
    extents overlap are one segment. An end face is one plane however deep the rings cut into it."""
    top, low = max(max(s.p[1], s.q[1]) for s in segs), min(min(s.p[1], s.q[1]) for s in segs)
    out = []
    for s in sorted(segs, key=lambda s: (s.p, s.q)):
        k = 0 if s.kind == "plane" else 1                # the coordinate that runs along the segment
        f = s.faces[0]
        for t in out:
            g = t.faces[0]
            if s.kind != t.kind or f.outward != g.outward or s.centre != t.centre:
                continue
            if s.kind == "plane":
                fits = same(s.p[1], t.p[1]) and f.normal @ g.normal > 0
            elif s.kind == "cylinder":
                fits = same(s.p[0], t.p[0])
            else:                                        # cone, torus, sphere: only the very same arc or slope
                fits = _near(s.p, t.p) and _near(s.q, t.q)
            end = s.kind == "plane" and (same(s.p[1], top) and f.normal[2] > 0 or same(s.p[1], low) and f.normal[2] < 0)
            if fits and (end or min(s.q[k], t.q[k]) - max(s.p[k], t.p[k]) > -TOL):
                t.faces += s.faces
                t.p, t.q = min(s.p, t.p, key=lambda x: x[k]), max(s.q, t.q, key=lambda x: x[k])
                break
        else:
            out.append(s)
    return out


def _walk(segs, start, end=None, first=None, bridge=False):
    """Follow the segments from one point to the next; each seg is turned to point along the walk. With `bridge` a gap
    along Z is closed where milling has taken the whole of a cylinder: a square end was turned round first."""
    path, here = [], start
    while not (end and path and _near(here, end)):
        found = [s for s in segs if _near(s.p, here) or _near(s.q, here)]
        if not found and bridge and here[0] > TOL:
            gap = [(abs(z - here[1]), z) for s in segs for r, z in (s.p, s.q) if same(r, here[0]) and z < here[1]]
            if gap:
                to = (here[0], min(gap)[1])
                if path and path[-1].kind == "cylinder":
                    path[-1].q = to
                else:
                    path.append(Seg([], "cylinder", here, to))
                here = to
                continue
        if not found:
            break
        s = min(found, key=first) if first and not path else found[0]
        segs.remove(s)
        if not _near(s.p, here):
            s.p, s.q = s.q, s.p
        s.p, here = here, s.q                            # no gap, not even a rounding one
        path.append(s)
    return path, here


def _profile(faces, hole_faces):
    """(outer, inner) chains front to back, or None when the turned faces do not form a closed half-section."""
    segs = [s for f in faces for s in [_segment(f, hole_faces)] if s]
    if not segs:
        return None
    segs = _unite(segs)
    ends = [e for s in segs for e in (s.p, s.q)]
    zs = [z for _, z in ends]
    start, end = ((min(r for r, z in ends if same(z, k)), k) for k in (max(zs), min(zs)))
    # at the front the outside starts with the end face; on a sharp ring, with the face that leads away from the axis
    outside = lambda s: (s.kind != "plane", -s.p[0] - s.q[0])
    outer, stop = _walk(segs, start, end, outside, True)
    if not _near(stop, end):
        return None
    outer = _bridge(outer)
    if outer is None or not _covers(outer, faces):
        return None
    inner, stop = _walk(segs, start, end)
    if not (inner and _near(stop, end)):
        back, _ = _walk(segs, end)                       # blind from the back: walked mouth to floor, so turn it round
        for s in back:
            s.p, s.q = s.q, s.p
        inner += back[::-1]
    if any(s.kind == "cylinder" and s.faces[0].outward for s in inner):
        # something stands in the recess, so it is milled: the ends of the part are then discs
        for s, side in ((outer[0], "p"), (outer[-1], "q")):
            if s.kind == "plane":
                setattr(s, side, (0.0, s.p[1]))
        return outer, []
    return outer, inner


def _covers(outer, faces):
    """Stretch the envelope over what stands off the axis on an end, such as a pin on a flange: the bar is faced at the
    top of the pin, and the flange is milled. False if anything still sticks out of the envelope."""
    for first, up in ((True, 1), (False, -1)):
        tops = [f for f in faces if f.kind == "plane" and f.normal[2] * up > 1 - 1e-9]
        z = max((f.origin[2] * up for f in tops), default=-math.inf) * up
        s = outer[0 if first else -1]
        if s.kind != "plane" or z * up < s.p[1] * up + TOL:
            continue
        rim, inner = (s.q, s.p) if first else (s.p, s.q)
        high = (rim[0], clean(z))
        s.faces = [f for f in tops if same(f.origin[2], z)]
        s.p, s.q = ((inner[0], high[1]), high) if first else (high, (inner[0], high[1]))
        side = outer[1 if first else -2]
        if side.kind == "cylinder":
            side.p, side.q = (high, side.q) if first else (side.p, high)
        else:
            outer.insert(1 if first else -1, Seg([], "cylinder", *((high, rim) if first else (rim, high))))
    p = np.vstack([f.points for f in faces if f.edges])
    room = np.zeros(len(p))
    for s in outer:
        (r0, z0), (r1, z1) = sorted([s.p, s.q], key=lambda x: x[1])
        within = (p[:, 2] > z0 - TOL) & (p[:, 2] < z1 + TOL)
        k = np.clip((p[:, 2] - z0) / (z1 - z0), 0, 1) if z1 - z0 > TOL else np.zeros(len(p))
        r = np.full(len(p), max(r0, r1)) if s.centre or z1 - z0 <= TOL else r0 + (r1 - r0) * k
        room = np.where(within, np.maximum(room, r), room)
    return bool((np.hypot(p[:, 0], p[:, 1]) <= room + 1e-3).all())


def _full_round(faces):
    """True when at some height the surface still goes all the way round."""
    turn = {}
    for f in faces:
        for k, sweep in _rings(f).items():
            turn[k] = turn.get(k, 0.0) + sweep
    return max(turn.values(), default=0) > 2 * math.pi - 1e-3


def _small(cone):
    """A cone short and steep enough to be a chamfer."""
    dr, dz = abs(cone.p[0] - cone.q[0]), abs(cone.p[1] - cone.q[1])
    return dz <= CHAMFER and 10 < math.degrees(math.atan2(dr, dz)) < 80


def _lowest(s, h):
    """Lowest height of a segment. A groove with a round bottom is lowest inside its arc."""
    ends = min(h(s.p), h(s.q))
    if s.kind == "torus" and not s.faces[0].outward and (s.p[1] - s.centre[1]) * (s.q[1] - s.centre[1]) < 0:
        return min(ends, h(s.centre) - s.faces[0].minor)
    return ends


def _at(s, rim, h):
    """The z where a wall reaches a height; its own rim end if it does not reach that far."""
    a, b = h(s.p), h(s.q)
    if abs(a - b) < TOL or not min(a, b) - TOL <= rim <= max(a, b) + TOL:
        return s.p[1] if a > b else s.q[1]
    return clean(s.p[1] + (s.q[1] - s.p[1]) * (rim - a) / (b - a))


def _dips(chain, h, base=0):
    """[(first wall, last wall, rim height)] of the recesses: the places where water would stand in the profile. No tool
    can turn them in one pass along the part. A recess comes before those in its own floor."""
    pts = [h(chain[0].p)] + [h(s.q) for s in chain]
    left = np.maximum.accumulate(pts)
    right = np.maximum.accumulate(pts[::-1])[::-1]
    fill = np.minimum(left, right)
    out = [(base + i, base + i, float(pts[i])) for i, s in enumerate(chain) if same(pts[i], pts[i + 1]) and _lowest(s, h) < pts[i] - TOL]
    i = 1
    while i < len(pts):
        if fill[i] - pts[i] <= TOL:
            i += 1
            continue
        j = i
        while fill[j + 1] - pts[j + 1] > TOL:
            j += 1
        out.append((base + i - 1, base + j, float(fill[i])))
        floor = [k for k in range(i, j) if chain[k].kind == "cylinder"]
        if len(floor) > 2:                               # from the first level of its floor to the last
            out += _dips(chain[floor[0]:floor[-1] + 1], h, base + floor[0])
        i = j + 1
    return out


def _bridge(chain):
    """Cover the rings cut into a front or back shoulder: they are milled as ring-shaped pockets, so the half-section
    passes over them. Where the two sides of the ring differ in height it passes at the lower one."""
    while True:
        k = next((k for k, s in enumerate(chain) if s.kind == "cylinder" and s.faces and not s.faces[0].outward), None)
        if k is None:
            return chain
        planes = [(i, s) for i, s in enumerate(chain) if s.kind == "plane"]
        pair = [(i, j) for i, s in planes for j, t in planes if i < k < j and same(s.p[1], t.p[1]) and s.faces[0].normal @ t.faces[0].normal > 0]
        if pair:
            i, j = max(pair, key=lambda p: p[0] - p[1])
            chain[i].q, chain[i].faces = chain[j].q, chain[i].faces + chain[j].faces
            del chain[i + 1:j + 1]
            continue
        beside = [s for s in (*chain[:k][::-1], *chain[k + 1:]) if s.kind == "plane"]
        rise = bool(beside) and beside[0].faces[0].normal[2] > 0  # a ring in a front shoulder: the outer wall is its end
        rim = chain[k + 1] if rise and k + 1 < len(chain) else chain[k - 1] if k else None
        if rim is None or rim.kind != "plane":
            return None
        z = rim.p[1]
        step = [i for i, s in enumerate(chain) if s.kind == "cylinder" and s.faces and s.faces[0].outward and (i < k) == rise
                and min(s.p[1], s.q[1]) < z < max(s.p[1], s.q[1])]
        if not step:
            return None
        i = max(step) if rise else min(step)
        if rise:
            chain[i].q = rim.p = (chain[i].p[0], z)
            del chain[i + 1:k + 1]
        else:
            chain[i].p = rim.q = (chain[i].p[0], z)
            del chain[k:i]


def _classify(chain, od):
    """Give every segment of one chain its feature. Heights h grow away from the material: a dip in h is a groove."""
    sign = 1 if od else -1
    pre = "od" if od else "id"
    h = lambda p: sign * p[0]
    made, n = [], len(chain)

    def add(segs, **f):
        for s in segs:
            s.feature = f
        made.append(f)
        return f

    if od:
        for s, side, up in ((chain[0], "front", 1), (chain[-1], "back", -1)):
            if s.kind == "plane" and s.faces[0].normal[2] * up > 0:
                add([s], type="face", side=side, z=[s.p[1], s.q[1]])

    for a, b, rim in _dips(chain, h):
        parent = next((c.feature for c in chain[a + 1:b] if c.feature), None)
        inside = [c for c in chain[a:b + 1] if c.feature is parent]
        for way in (1, -1):                              # a small chamfer or rounding at the rim is an edge, not a wall
            edge, wall = (chain[a], chain[a + 1]) if way > 0 else (chain[b], chain[b - 1])
            if b - a > 2 and wall.kind == "plane" and (edge.kind == "cone" and _small(edge) or edge.kind == "torus" and edge.faces[0].outward):
                inside = [c for c in inside if c is not edge]
                a, b = (a + 1, b) if way > 0 else (a, b - 1)
        # a wall that climbs on past the rim is the shoulder of the next step, and stays with it
        own = [c for c in inside if max(h(c.p), h(c.q)) < rim + TOL]
        if not any(c.faces for c in own):
            continue
        front, back = (_at(chain[a], rim, h), _at(chain[b], rim, h)) if a < b else (chain[a].p[1], chain[a].q[1])
        f = add(own, type=f"{pre}_groove", dia=1.0, width=clean(abs(front - back)), z=[front, back])
        corners = [c.faces[0].minor for c in own if c.kind == "torus" and not c.faces[0].outward]
        if corners:
            f["floor_r"] = clean(min(corners))
        walls = {round(90 - abs(math.degrees(c.faces[0].half_angle)), 6) for c in own if c.kind == "cone"}
        if walls:
            f["info"] = {"wall_angles": sorted(walls)}
        f["rim"] = parent or sign * rim

    # corners: a short cone that breaks the edge of a flat, and every rounding
    for i, s in enumerate(chain):
        if s.feature:
            continue
        z = [s.p[1], s.q[1]]
        if s.kind == "cone":
            angle = math.degrees(math.atan2(abs(s.p[0] - s.q[0]), abs(z[0] - z[1])))
            flat = [not 0 <= k < n or chain[k].kind == "plane" for k in (i - 1, i + 1)]
            if any(flat) and _small(s):
                add([s], type=f"{pre}_chamfer", z=z, width=clean(abs(z[0] - z[1])), angle=clean(angle))
            else:
                add([s], type=f"{pre}_taper", z=z, dia=clean(2 * s.p[0]), dia2=clean(2 * s.q[0]), angle=clean(angle))
                for k in ("dia", "dia2"):
                    if s.feature[k] == 0:
                        del s.feature[k]                 # a point has no diameter
        elif s.kind in ("torus", "sphere"):
            r = s.faces[0].minor if s.kind == "torus" else s.faces[0].radius
            add([s], type=f"{pre}_fillet", z=z, corner_r=clean(r))

    # steps: cylinders of one size with nothing but grooves between them
    corner = lambda s: s.feature and s.feature["type"].endswith(("chamfer", "fillet"))
    groove = lambda s: s.feature and s.feature["type"].endswith("groove")

    def past_groove(k, way):
        """An undercut in the corner before a shoulder does not end the step: the shoulder behind it does."""
        j = k + way
        while 0 <= j < n and groove(chain[j]) and chain[j].feature["width"] <= UNDERCUT:
            j += way
        return j - way if 0 <= j < n and chain[j].kind == "plane" and not chain[j].feature else k

    i = 0
    while i < n:
        s = chain[i]
        if s.kind != "cylinder" or s.feature:
            i += 1
            continue
        run, k = [s], i + 1
        while k < n and (groove(chain[k]) or corner(chain[k]) or chain[k].kind == "cylinder" and not chain[k].feature and same(chain[k].p[0], s.p[0])):
            if not chain[k].feature:
                run.append(chain[k])
            k += 1
        last = chain.index(run[-1])
        a, b = i, last                                   # the step reaches over its chamfers and fillets to the shoulders
        while a > 0 and corner(chain[a - 1]):
            a -= 1
        while b < n - 1 and corner(chain[b + 1]):
            b += 1
        a, b = past_groove(a, -1), past_groove(b, 1)
        # the shoulder at its low side is cut by the tool that turns this step, so it belongs to it
        for j, low in ((a - 1, "q"), (b + 1, "p")):
            if 0 <= j < n and chain[j].kind == "plane" and not chain[j].feature:
                t = chain[j]
                if h(getattr(t, low)) < h(t.p if low == "q" else t.q):
                    run.append(t)
        if not any(c.faces for c in run):                # milled away all round: it is named by a shoulder beside it
            run += [t for t in (chain[b + 1:b + 2] + chain[max(a - 1, 0):a]) if t.kind == "plane" and (not t.feature or groove(t))][:1]
        if not any(c.faces for c in run):
            s.feature = chain[i - 1].feature
            i = last + 1
            continue
        f = add(run, type="od_step" if od else "bore", dia=clean(2 * s.p[0]), z=[chain[a].p[1], chain[b].q[1]])
        if od and not _full_round([x for c in run if c.kind == "cylinder" for x in c.faces]):
            f["interrupted"] = True                      # flats or a hexagon cut through it over its whole length
        i = last + 1
    if not od:
        through = all(_near(x.q, y.p) for x, y in zip(chain, chain[1:])) and min(chain[0].p[0], chain[-1].q[0]) > TOL
        least = min((s.p[0] for s in chain if s.kind == "cylinder"), default=0)
        for f in made:
            if f["type"] == "bore":
                f["through"] = bool(through and same(f["dia"], 2 * least))
    for i, s in enumerate(chain):
        beside = [c for c, low in ((chain[i - 1] if i else None, s.p), (chain[i + 1] if i + 1 < n else None, s.q))
                  if c and groove(c) and h(low) == min(h(s.p), h(s.q))]
        if not s.feature and s.kind == "plane" and beside:
            s.feature = beside[0].feature                # the far wall of a recess, though it climbs past the rim
        if not s.feature and s.kind == "plane":          # a shoulder between tapers: its own small face
            add([s], type="face", z=[s.p[1], s.q[1]], side="front" if s.faces[0].normal[2] > 0 else "back")
    for f in made:
        f["faces"] = [x.id for s in chain if s.feature is f for x in s.faces]
        if "rim" in f:
            f["dia"] = clean(2 * abs(min(_lowest(s, h) for s in chain if s.feature is f)))
            rim = f.pop("rim")
            f["parent"] = rim if isinstance(rim, dict) else next((g for g in made if g["type"] in ("od_step", "bore") and same(g["dia"], 2 * rim)
                                and g["z"][0] >= f["z"][0] - TOL and g["z"][1] <= f["z"][1] + TOL), None)
            if f["parent"] is None:
                del f["parent"]
    return made


def _records(chain, od):
    """Profile records. ccw is seen from +Y, where X x Z points away from the eye: Z to X counts as positive."""
    out = []
    for s in chain:
        r = {"kind": "arc" if s.centre else "line", "from": list(s.p), "to": list(s.q), "feature": s.feature}
        if s.centre:
            (ax, az), (bx, bz) = ((p[0] - s.centre[0], p[1] - s.centre[1]) for p in (s.p, s.q))
            if abs(az * bx - ax * bz) < 1e-6 * (ax * ax + az * az):   # half a turn: which side it bulges to is told by the face
                side = 1 if s.faces[0].outward == od else -1
                bx, bz = side * (s.p[1] - s.q[1]), side * (s.q[0] - s.p[0])
            r.update(centre=list(s.centre), ccw=az * bx - ax * bz > 0)
        out.append(r)
    return out


def find(faces, hole_faces):
    """(features, turned_profile, warnings, segments of the outer half-section)"""
    chains = _profile([f for f in faces if f.id not in hole_faces], hole_faces)
    if chains is None:
        return [], None, ["the coaxial faces do not form a closed half-section, so no turned features are given"], []
    outer, inner = chains
    made = _classify(outer, True) + (_classify(inner, False) if inner else [])
    return made, {"outer": _records(outer, True), "inner": _records(inner, False)}, [], outer
