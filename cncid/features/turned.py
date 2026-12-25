"""Turned features: the coaxial faces of a round part, read as one half-section in (radius, z).

A face is turned only if it lies on that half-section. The end walls of a milled slot, say, may also be square to the
axis, but no chain of the half-section passes through them.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from . import envelope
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
    if not face.edges:                                   # a whole ball or ring
        r = clean(face.radius if face.kind == "torus" else 0.0)
        size = face.minor or face.radius
        return Seg([face], face.kind, (r, clean(zc + size)), (r, clean(zc - size)), (r, clean(zc)), tags={"bulge": True})
    if len(rings) < 2:
        lo, hi = face.span(Z)
        if face.kind == "cylinder":
            rings = [(clean(face.radius), clean(lo)), (clean(face.radius), clean(hi))]
        elif face.kind == "sphere" and rings:
            above = face.samples(5)[0][:, 2].mean() > rings[0][1]    # which of the two caps that the ring cuts off
            rings.append((0.0, clean(zc + (face.radius if above else -face.radius))))
        elif face.kind == "cone":
            at = lambda z: clean(face.radius + (z - zc) * face.axis[2] * math.tan(face.half_angle))
            if rings and all(e.circle for e in face.edges):
                rings.append((0.0, clean(zc - face.radius / math.tan(face.half_angle) * face.axis[2])))
            else:                                        # only slivers are left of a ring, between flats
                rings = [(at(lo), clean(lo)), (at(hi), clean(hi))]
        elif face.kind == "torus":
            side = 1 if np.hypot(*face.points[:, :2].T).mean() > face.radius else -1
            rings = [(clean(face.radius + side * math.sqrt(max(0.0, face.minor ** 2 - (z - zc) ** 2))), clean(z)) for z in (lo, hi)]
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


def _level(chain):
    """A bridge deeper than the shoulders on both sides of it is not turned: the round stays until it is milled."""
    k = 1
    while k < len(chain) - 1:
        a, s, b = chain[k - 1:k + 2]
        if not s.faces and s.kind == "cylinder" and a.kind == b.kind == "plane" and a.p[0] > s.p[0] + TOL and b.q[0] > s.q[0] + TOL:
            rim = min(a.p[0], b.q[0])
            broken = [t.kind in ("cone", "torus") and same(e, rim) for t, e in ((chain[k - 2] if k > 1 else a, a.p[0]), (chain[k + 2] if k + 2 < len(chain) else b, b.q[0]))]
            rim = envelope.bridge_at(rim, s.p[0], any(broken))
            s.p, s.q = (rim, s.p[1]), (rim, s.q[1])
            a.q, b.p = s.p, s.q
            for t in (a, b):
                if same(t.p[0], t.q[0]):
                    chain.remove(t)
        k += 1
    return chain


def _sides(segs):
    """(outside, inside) of the curved segments: whether the face looks away from the axis or towards it."""
    outward = lambda s: s.faces[0].outward if s.kind in ("cylinder", "cone") else \
        envelope.bulge(s) == s.faces[0].outward
    curved = [s for s in segs if s.kind != "plane"]
    curved += [Seg(s.faces, s.kind, s.p, s.q, s.centre, tags={"bulge": False}) for s in curved if s.kind == "torus" and s.tags]
    return [s for s in curved if outward(s)], [s for s in curved if not outward(s)]


def _flats(faces, top, low, taken):
    """flats(z, r0, r1, up): the faces of a flat step of the half-section, each given only once."""
    def flats(z, r0, r1, up=None):
        end = same(z, top) or same(z, low)
        up = up or (1 if r1 > r0 else -1)
        found = [f for f in faces if f.kind == "plane" and f.id not in taken and f.normal[2] * up > 1 - 1e-9 and same(f.origin[2], z, 1e-3)
                 and (end or any(min(r0, r1) - TOL < r < max(r0, r1) + TOL for r, _ in _rings(f)))]
        taken.update(f.id for f in found)
        return found
    return flats


def _new(faces, kind, p, q, centre):
    return Seg(faces, kind, p, q, centre)


def _is_bore(run, front, back, mouths):
    """True for a hollow that a boring bar gets into: open at both ends, with a drilled hole in its floor, closing on the
    axis in a ball, or a cylinder at least as deep as its radius. A shallow recess with a floor across the axis is milled."""
    depth, round_ = run[0].top - run[-1].low, [p for p in run if p.seg and p.seg.kind == "cylinder"]
    if front and back or any(run[-1].low - 0.05 < z < run[0].top + 0.05 for _, z in mouths):
        return bool(round_)
    ball = any(p.seg and p.seg.centre and min(p.r0, p.r1) < TOL for p in run)
    return ball or bool(round_) and depth > min(p.r0 for p in round_) - TOL


def _bores(faces, segs, is_air, top, low, flats, mouths=None):
    """(inner, radius at the front, radius at the back) from the walls round an open axis. A radius is 0 where no bore opens
    in that end of the part: it may still open in a face that lies deeper, inside a recess. mouths: rings where drilled
    centre holes begin; when given, only real bores count, see _is_bore."""
    runs, inner = [r for r in envelope.bore(faces, segs, is_air) if mouths is None or _is_bore(*r, mouths)], []
    for run, front, back in runs:                        # a bore narrows towards a shoulder that faces the front
        a, b = run[0], run[-1]
        inner += envelope.chain(run, None if front else (0.0, a.top), None if back else (0.0, b.low),
                                lambda z, r0, r1: flats(z, r0, r1, 1 if r1 < r0 else -1), _new)
    mouth = runs[0][0][0].r0 if runs and same(runs[0][0][0].top, top) else 0.0
    tail = runs[-1][0][-1].r1 if runs and same(runs[-1][0][-1].low, low) else 0.0
    return inner, mouth, tail


def _section(faces, segs, shape, is_air):
    """(outer, inner) from the envelope, for parts where milling has broken the chain of coaxial faces."""
    outside, inside = _sides(segs)
    pieces = envelope.outside(faces, outside, shape)
    top, low = pieces[0].top, pieces[-1].low
    flats = _flats(faces, top, low, set())
    inner, mouth, tail = _bores(faces, inside, is_air, top, low, flats)
    outer = envelope.chain(pieces, (mouth, top), (tail, low), lambda z, a, b: flats(z, a, b, 1 if same(z, top) else -1 if same(z, low) else None), _new)
    return outer, inner


def _profile(faces, hole_faces, mouths, shape, is_air, exact):
    """(outer, inner) chains front to back. The coaxial faces themselves if they chain up, else the envelope."""
    segs = [s for f in faces for s in [_segment(f, hole_faces)] if s]
    copy = [Seg(list(s.faces), s.kind, s.p, s.q, s.centre, tags=s.tags) for s in segs]
    copy = _unite(copy) if copy else []
    recessed = lambda taken, top, low: _bores(faces, _sides(copy)[1], is_air, top, low, _flats(faces, top, low, taken), mouths)
    return exact and _exact(faces, segs, mouths, recessed) or _section(faces, copy, shape, is_air)


def _exact(faces, segs, mouths=(), recessed=None):
    """(outer, inner), or None when the turned faces do not form a closed half-section. mouths: rings where a drilled centre
    hole begins; a bore may end there, for instance behind the chamfer of the hole. recessed: gives the bores of a part
    that has a hub standing in a recess, see _bores."""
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
    outer = outer and _level(outer)
    if outer is None or not _covers(outer, faces):
        return None
    inner, stop = _walk(segs, start, end)
    if not (inner and _near(stop, end)):
        back, floor = _walk(segs, end)                   # blind from the back: walked mouth to floor, so turn it round
        for run, at in ((inner, stop), (back, floor)):
            if run and at[0] > TOL:
                if not any(_near(at, m) for m in mouths):
                    return None                          # the wall of a bore is cut away all round somewhere
                run.append(Seg([], "plane", at, (0.0, at[1])))
        for s in back:
            s.p, s.q = s.q, s.p
        inner += back[::-1]
    if any(s.kind == "cylinder" and s.faces[0].outward for s in inner):
        # something stands in the recess, so that is milled, and the end of the part is a disc. The hub may still have a bore
        inner, *radii = recessed({f.id for s in outer for f in s.faces}, start[1], end[1])
        for s, side, r in ((outer[0], "p", radii[0]), (outer[-1], "q", radii[1])):
            if s.kind == "plane":
                setattr(s, side, (r, s.p[1]))
    # an end without a face of its own, such as a ridge between two slopes, is still faced from the axis outwards
    if outer[0].p[0] > TOL and not (inner and _near(inner[0].p, start)):
        outer.insert(0, Seg([], "plane", (0.0, start[1]), outer[0].p))
    if outer[-1].q[0] > TOL and not (inner and _near(inner[-1].q, end)):
        outer.append(Seg([], "plane", outer[-1].q, (0.0, end[1])))
    return outer, inner


def _covers(outer, faces):
    """Stretch the envelope over what stands off the axis on an end, such as a pin on a flange: the bar is faced at the
    top of the pin, and the flange is milled. False if anything still sticks out of the envelope."""
    for first, up in ((True, 1), (False, -1)):
        tops = [f for f in faces if f.kind == "plane" and f.normal[2] * up > 1 - 1e-9]
        z = max((f.origin[2] * up for f in tops), default=-math.inf) * up
        s = outer[0 if first else -1]
        if s.kind != "plane" or len(outer) < 2 or z * up < s.p[1] * up + TOL:
            continue
        rim, inner = (s.q, s.p) if first else (s.p, s.q)
        side = outer[1 if first else -2]
        beyond = [np.hypot(*p[:2]) for f in faces for p in f.points if (p[2] - rim[1]) * up > TOL]
        edge = (clean(envelope.bridge_at(rim[0], max(beyond, default=rim[0]), side.kind != "cylinder")), rim[1])
        high = (edge[0], clean(z))
        s.faces = [f for f in tops if same(f.origin[2], z)]
        s.p, s.q = ((inner[0], high[1]), high) if first else (high, (inner[0], high[1]))
        if side.kind == "cylinder":
            side.p, side.q = (high, side.q) if first else (side.p, high)
        else:
            at = 1 if first else len(outer) - 1
            step = [Seg([], "cylinder", *((high, edge) if first else (edge, high)))]
            if edge != rim:
                step.insert(len(step) if first else 0, Seg([], "plane", *((edge, rim) if first else (rim, edge))))
            outer[at:at] = step
    p = np.vstack([f.points for f in faces])
    room = np.zeros(len(p))
    for s in outer:
        (r0, z0), (r1, z1) = sorted([s.p, s.q], key=lambda x: x[1])
        within = (p[:, 2] > z0 - TOL) & (p[:, 2] < z1 + TOL)
        r = np.array([envelope.radius(s, min(z1, max(z0, z))) for z in p[:, 2]]) if z1 - z0 > TOL else np.full(len(p), max(r0, r1))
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


def _dips(chain, h, base=0, nested=False):
    """[(first wall, last wall, rim height)] of the recesses: the places where water would stand in the profile. No tool
    can turn them in one pass along the part. A recess comes before those in its own floor."""
    pts = [h(chain[0].p)] + [h(s.q) for s in chain]
    left = np.maximum.accumulate(pts)
    right = np.maximum.accumulate(pts[::-1])[::-1]
    fill = np.minimum(left, right)
    out = []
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
            out += _dips(chain[floor[0]:floor[-1] + 1], h, base + floor[0], True)
        i = j + 1
    if not nested:                                       # a groove that is one arc; where it is all the floor of a recess it is no groove of its own
        level = lambda k, i: 0 <= k < len(chain) and chain[k].kind == "cylinder" and same(h(chain[k].p), pts[i])
        out += [(i, i, float(pts[i])) for i, s in enumerate(chain) if same(pts[i], pts[i + 1]) and _lowest(s, h) < pts[i] - TOL
                and (level(i - 1, i) or level(i + 1, i) or not any(a < i < b for a, b, _ in out))]
    return out


def _bridge(chain):
    """Cover the rings cut into a front or back shoulder: they are milled as ring-shaped pockets, so the half-section
    passes over them. Where the two sides of the ring differ in height it passes at the lower one.
    The outer wall of a ring may flare a little; a cone without a ring round a hub is a dished face, which is turned."""
    inward = lambda s: s.kind != "plane" and s.faces and not s.faces[0].outward
    steep = lambda s: s.kind == "cone" and abs(s.p[1] - s.q[1]) > abs(s.p[0] - s.q[0])
    passed = set()
    while True:
        k = next((k for k, s in enumerate(chain) if inward(s) and (s.kind == "cylinder" or steep(s) and id(s) not in passed)), None)
        if k is None:
            return chain
        wall = chain[k]
        planes = [(i, s) for i, s in enumerate(chain) if s.kind == "plane"]
        pair = [(i, j) for i, s in planes for j, t in planes if i < k < j and same(s.p[1], t.p[1]) and s.faces[0].normal @ t.faces[0].normal > 0]
        if pair:
            i, j = max(pair, key=lambda p: p[0] - p[1])
            chain[i].q, chain[i].faces = chain[j].q, chain[i].faces + chain[j].faces
            del chain[i + 1:j + 1]
            continue
        beside = [s for s in (*chain[:k][::-1], *chain[k + 1:]) if s.kind == "plane"]
        rise = bool(beside) and beside[0].faces[0].normal[2] > 0  # a ring in a front shoulder: the outer wall is its end
        way = 1 if rise else -1
        while 0 <= k + way < len(chain) and inward(chain[k + way]) and chain[k + way].kind != "torus":
            k += way                                     # the wall may have several slopes
        rim = chain[k + way] if 0 <= k + way < len(chain) else None
        if rim is None or rim.kind != "plane":
            if wall.kind == "cone":
                passed.add(id(wall))
                continue
            return None
        z = rim.p[1]
        step = [i for i, s in enumerate(chain) if s.kind == "cylinder" and s.faces and s.faces[0].outward and (i < k) == rise
                and min(s.p[1], s.q[1]) < z < max(s.p[1], s.q[1])]
        if not step:
            if wall.kind == "cone":
                passed.add(id(wall))
                continue
            return None
        i = max(step) if rise else min(step)
        if rise:
            chain[i].q = rim.p = (chain[i].p[0], z)
            del chain[i + 1:k + 1]
        else:
            chain[i].p = rim.q = (chain[i].p[0], z)
            del chain[k:i]


def _turn_round(chain):
    for s in chain:
        s.p, s.q = s.q, s.p
    chain.reverse()


def _clear(inner, outer, faces):
    """A shoulder in a bore on which something stands off the axis, such as a boss round a hole, cannot be turned: the bore
    ends at the top of what stands there, and the shoulder is left to milling. If that reaches the mouth, there is no wide bore."""
    own = {f.id for s in inner for f in s.faces}
    p = np.vstack([np.zeros((0, 3)), *(f.points for f in faces if f.id not in own)])
    r = np.hypot(p[:, 0], p[:, 1])
    for up, end, side in (1, outer[0], "p"), (-1, outer[-1], "q"):
        if up < 0:                                       # the bores from the back are walked from their mouth as well
            _turn_round(inner)
        k = 1
        while k < len(inner):
            wall, s = inner[k - 1:k + 1]
            k += 1
            if s.kind != "plane" or not s.faces or s.faces[0].normal[2] * up < 0 or wall.kind != "cylinder" or s.q[0] > s.p[0]:
                continue
            (wide, z), narrow, mouth = s.p, s.q[0], wall.p[1]
            over = (p[:, 2] - z) * up
            stands = (r > narrow + TOL) & (r < wide - 0.01) & (over > TOL) & (over < (mouth - z) * up + TOL)
            if not stands.any():
                continue
            level = clean(z + up * min(over[stands].max(), (mouth - z) * up))
            s.faces, s.tags = [], {"raised": True}
            s.p, s.q, wall.q = (wide, level), (narrow, level), (wide, level)
            if narrow > TOL:                             # the narrower bore begins up there
                if k < len(inner) and inner[k].kind == "cylinder":
                    inner[k].p = (narrow, level)
                else:
                    inner.insert(k, Seg([], "cylinder", (narrow, level), (narrow, z), tags={"raised": True}))
            if same(level, mouth):
                k -= 2
                del inner[k:k + 2]
                if k and inner[k - 1].kind == "plane":
                    inner[k - 1].q = (narrow, level)
                elif k:
                    inner.insert(k, s)
                elif end.kind == "plane":
                    setattr(end, side, (narrow, end.p[1]))
                k = max(k, 1)
    _turn_round(inner)
    return inner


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
            if s.kind == "plane" and s.faces and s.faces[0].normal[2] * up > 0:
                add([s], type="face", side=side, z=[s.p[1], s.q[1]])

    for a, b, rim in _dips(chain, h):
        parent = next((c.feature for c in (chain[a:b + 1] if a == b else chain[a + 1:b]) if c.feature), None)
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
        walls = {round(90 - abs(math.degrees(c.faces[0].half_angle)), 6) for c in own if c.kind == "cone" and c.faces}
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
            flat = [not 0 <= k < n or chain[k].kind == "plane" or not chain[k].faces for k in (i - 1, i + 1)]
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
        """An undercut in the corner before a shoulder does not end the step: the shoulder behind it does. The same for a wider
        recess at the floor of a blind bore: the bore goes down to that floor first, and the recess is cut from inside it."""
        j = k + way
        while 0 <= j < n and groove(chain[j]):
            j += way
        blind = not od and 0 <= j < n and min(chain[j].p[0], chain[j].q[0]) < TOL
        if not blind and any(chain[i].feature["width"] > UNDERCUT for i in range(k + way, j, way)):
            return k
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
            beside = chain[b + 1:b + 2] + chain[max(a - 1, 0):a] + [chain[j] for j in range(1, n - 1) if chain[j - 1] in run or chain[j + 1] in run]
            run += [t for t in beside if t.kind == "plane" and (not t.feature or groove(t))][:1]
        f = add(run, type="od_step" if od else "bore", dia=clean(2 * s.p[0]), z=[chain[a].p[1], chain[b].q[1]])
        if od and not _full_round([x for c in run if c.kind == "cylinder" for x in c.faces]):
            f["interrupted"] = True                      # flats or a hexagon cut through it over its whole length
        if not all(c.faces or "raised" in c.tags for c in run):
            f.update(interrupted=True, info={"bridged": True})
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
        if not s.feature and s.kind == "plane" and s.faces:          # a shoulder between tapers: its own small face
            add([s], type="face", z=[s.p[1], s.q[1]], side="front" if s.faces[0].normal[2] > 0 else "back")
    _settle(chain, made)
    for f in made:
        f["faces"] = [x.id for s in chain if s.feature is f for x in s.faces]
        if "rim" in f:
            f["dia"] = clean(2 * abs(min(_lowest(s, h) for s in chain if s.feature is f)))
            rim = f.pop("rim")
            f["parent"] = (rim if any(rim is g for g in made) else None) if isinstance(rim, dict) else next((g for g in made if g["type"] in ("od_step", "bore") and same(g["dia"], 2 * rim)
                                and g["z"][0] >= f["z"][0] - TOL and g["z"][1] <= f["z"][1] + TOL), None)
            if f["parent"] is None:
                del f["parent"]
    return made


def _settle(chain, made):
    """Every segment gets a feature, every feature a face, and no face two features. A bridge without a face of its own
    goes with the nearest step."""
    owner = {}
    for s in chain:
        for x in list(s.faces):
            if s.feature and owner.setdefault(x.id, s.feature) is not s.feature:
                s.faces.remove(x)                        # one face, met again beyond something that stands higher
    for f in list(made):
        if not any(s.faces for s in chain if s.feature is f):
            made.remove(f)
            for s in chain:
                s.feature = None if s.feature is f else s.feature
    named = [(i, s) for i, s in enumerate(chain) if s.feature]
    for i, s in enumerate(chain):
        if not s.feature and named:
            s.feature = min(named, key=lambda k: (not k[1].feature["type"].endswith(("step", "taper", "bore")), abs(k[0] - i)))[1].feature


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


def find(faces, hole_faces, shape, is_air, exact=True):
    """(features, turned_profile, segments of the outer half-section). exact: try the chain of faces before the envelope."""
    mouths = [k for f in faces if f.id in hole_faces and f.kind == "cylinder" and np.linalg.norm(f.origin[:2]) < TOL and parallel(f.axis, Z) for k in _rings(f)]
    outer, inner = _profile([f for f in faces if f.id not in hole_faces], hole_faces, mouths, shape, is_air, exact)
    inner = _clear(inner, outer, faces)
    made = _classify(outer, True)
    mine = {i: f for f in made for i in f["faces"]}
    for f in _classify(inner, False) if inner else []:   # a whole ring is outside and inside in one face
        both = [mine[i] for i in f["faces"] if i in mine]
        f["faces"] = [i for i in f["faces"] if i not in mine]
        if f["faces"]:
            made.append(f)
        else:
            for s in inner:
                s.feature = both[0] if s.feature is f else s.feature
    if not made:
        return [], None, outer
    return made, {"outer": _records(outer, True), "inner": _records(inner, False)}, outer
