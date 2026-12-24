"""Turned features: the coaxial faces of a round part, read as one half-section in (radius, z).

A face is turned only if it lies on that half-section. The end walls of a milled slot, say, may also be square to the
axis, but no chain of the half-section passes through them.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .graph import TOL, axis_gap, clean, parallel, same

Z = np.array([0, 0, 1.0])
CHAMFER = 5.0       # mm along the axis; a longer cone is a taper that needs its own passes
GROOVE = 6.0        # mm; a wider dip is a neck that an ordinary tool can turn, unless it is deep for its width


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


def _segment(face, hole_faces):
    """The line or arc of the half-section that this face makes, as it was before milling."""
    turn = _rings(face)
    rings = sorted(turn)
    if face.kind == "plane":
        if not parallel(face.normal, Z) or not rings:
            return None
        # the inner ring must go most of the way round: an arc-shaped slot in a disc leaves shorter arcs
        z, hi = rings[0][1], rings[-1][0]
        lo = min((r for r, _ in rings if turn[r, z] > math.pi), default=hi)
        drilled = any(g.id in hole_faces and e.circle and same(e.circle[2], lo) and np.hypot(*e.circle[0][:2]) < TOL
                      for e, g in face.meets("convex", "concave"))
        if drilled or lo == hi:
            lo = 0.0                                     # a disc; a centre hole is drilled, so it is not in the profile
        return Seg([face], "plane", (lo, z), (hi, z)) if hi - lo > TOL else None
    if face.kind == "freeform" or axis_gap(face, (0, 0, 0), Z) > TOL:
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


def _walk(segs, start, end=None, first=None):
    """Follow the segments from one point to the next; each seg is turned to point along the walk."""
    path, here = [], start
    while not (end and path and _near(here, end)):
        found = [s for s in segs if _near(s.p, here) or _near(s.q, here)]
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
    merged = {}
    for f in faces:
        s = _segment(f, hole_faces)
        if s:
            key = (s.kind, *(round(v, 3) for v in (*sorted([s.p, s.q])[0], *sorted([s.p, s.q])[1])), s.centre)
            merged.setdefault(key, s).faces.extend([] if merged[key] is s else [f])
    segs = list(merged.values())
    ends = [e for s in segs for e in (s.p, s.q)]
    if not ends:
        return None
    zs = [z for _, z in ends]
    start, end = ((min(r for r, z in ends if same(z, k)), k) for k in (max(zs), min(zs)))
    # at the front the outside starts with the end face; on a sharp ring, with the face that leads away from the axis
    outside = lambda s: (s.kind != "plane", -s.p[0] - s.q[0])
    outer, stop = _walk(segs, start, end, outside)
    if not _near(stop, end):
        return None
    inner, stop = _walk(segs, start, end)
    if not (inner and _near(stop, end)):
        back, _ = _walk(segs, end)                       # blind from the back: walked mouth to floor, so turn it round
        for s in back:
            s.p, s.q = s.q, s.p
        inner += back[::-1]
    return outer, inner


def _full_round(faces):
    """True when at some height the surface still goes all the way round."""
    turn = {}
    for f in faces:
        for k, sweep in _rings(f).items():
            turn[k] = turn.get(k, 0.0) + sweep
    return max(turn.values(), default=0) > 2 * math.pi - 1e-3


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
        f["faces"] = [x.id for s in segs for x in s.faces]
        return f

    if od:
        for s, side, up in ((chain[0], "front", 1), (chain[-1], "back", -1)):
            if s.kind == "plane" and s.faces[0].normal[2] * up > 0:
                add([s], type="face", side=side, z=[s.p[1], s.q[1]])

    # grooves: from each floor, or from the bottom of a V, climb both walls until the profile stops rising
    bottoms = [(i, i, s.p) for i, s in enumerate(chain) if s.kind == "cylinder"]
    bottoms += [(i + 1, i, s.q) for i, s in enumerate(chain[:-1]) if "cylinder" not in (s.kind, chain[i + 1].kind)]
    for a, b, low in bottoms:
        if any(c.feature for c in chain[b:a + 1]):
            continue
        while a > 0 and chain[a - 1].kind != "cylinder" and h(chain[a - 1].p) > h(chain[a - 1].q) + TOL and not chain[a - 1].feature:
            a -= 1
        while b < n - 1 and chain[b + 1].kind != "cylinder" and h(chain[b + 1].q) > h(chain[b + 1].p) + TOL and not chain[b + 1].feature:
            b += 1
        rim = min(h(chain[a].p), h(chain[b].q))
        depth = rim - h(low)
        if depth < TOL or a > b:
            continue
        at_rim = lambda seg: next(p + (q - p) * k for k in [(rim - h(seg.p)) / (h(seg.q) - h(seg.p))] for p, q in [(seg.p[1], seg.q[1])])
        front, back = clean(at_rim(chain[a])), clean(at_rim(chain[b]))
        if abs(front - back) > max(GROOVE, 2 * depth):
            continue
        # a wall that climbs on past the rim is the shoulder of the next step, and stays with it
        own = [c for c in chain[a:b + 1] if max(h(c.p), h(c.q)) < rim + TOL]
        f = add(own, type=f"{pre}_groove", dia=clean(2 * low[0]), width=clean(abs(front - back)), z=[front, back])
        walls = {round(abs(math.degrees(c.faces[0].half_angle)), 6) for c in own if c.kind == "cone"}
        if walls:
            f["info"] = {"wall_angles": sorted(90 - w for w in walls)}
        f["rim"] = sign * rim

    # corners: a short cone that breaks the edge of a flat, and every rounding
    for i, s in enumerate(chain):
        if s.feature:
            continue
        z = [s.p[1], s.q[1]]
        if s.kind == "cone":
            angle = math.degrees(math.atan2(abs(s.p[0] - s.q[0]), abs(z[0] - z[1])))
            flat = [not 0 <= k < n or chain[k].kind == "plane" for k in (i - 1, i + 1)]
            if any(flat) and abs(z[0] - z[1]) <= CHAMFER and 10 < angle < 80:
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
        while 0 <= j < n and groove(chain[j]):
            j += way
        return j - way if 0 <= j < n and chain[j].kind == "plane" and not chain[j].feature else k

    i = 0
    while i < n:
        s = chain[i]
        if s.kind != "cylinder" or s.feature:
            i += 1
            continue
        run, k = [s], i + 1
        while k < n and (groove(chain[k]) or chain[k].kind == "cylinder" and not chain[k].feature and same(chain[k].p[0], s.p[0])):
            if not groove(chain[k]):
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
    for s in chain:
        if not s.feature and s.kind == "plane":          # a shoulder between tapers: its own small face
            add([s], type="face", z=[s.p[1], s.q[1]], side="front" if s.faces[0].normal[2] > 0 else "back")
    for f in made:
        if "rim" in f:
            rim = 2 * f.pop("rim")
            f["parent"] = next((g for g in made if g["type"] in ("od_step", "bore") and same(g["dia"], rim)
                                and g["z"][0] >= f["z"][0] - TOL and g["z"][1] <= f["z"][1] + TOL), None)
            if f["parent"] is None:
                del f["parent"]
    return made


def _records(chain):
    """Profile records. ccw is seen from +Y, where X x Z points away from the eye: Z to X counts as positive."""
    out = []
    for s in chain:
        r = {"kind": "arc" if s.centre else "line", "from": list(s.p), "to": list(s.q), "feature": s.feature}
        if s.centre:
            (ax, az), (bx, bz) = ((p[0] - s.centre[0], p[1] - s.centre[1]) for p in (s.p, s.q))
            r.update(centre=list(s.centre), ccw=az * bx - ax * bz > 0)
        out.append(r)
    return out


def find(faces, hole_faces):
    """(features, turned_profile, warnings)"""
    chains = _profile([f for f in faces if f.id not in hole_faces], hole_faces)
    if chains is None:
        return [], None, ["the coaxial faces do not form a closed half-section, so no turned features are given"]
    outer, inner = chains
    made = _classify(outer, True) + (_classify(inner, False) if inner else [])
    return made, {"outer": _records(outer), "inner": _records(inner)}, []
