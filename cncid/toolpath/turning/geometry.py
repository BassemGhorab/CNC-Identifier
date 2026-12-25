"""Exact chains of lines and arcs in the (x, z) half-plane, as complex numbers x + 1j*z.

A chain runs from the front towards -Z with the material on its right-hand side and the air on its left."""
import cmath
import math
from typing import NamedTuple

import shapely
import shapely.ops


class Seg(NamedTuple):
    a: complex
    b: complex
    c: complex = None       # centre, for an arc
    turn: int = 0           # 0 line, +1 counter-clockwise in the (x, z) drawing, -1 clockwise
    tag: object = None


def cross(a, b):
    return (a.conjugate() * b).imag


def dot(a, b):
    return (a.conjugate() * b).real


def sweep(s):
    angle = s.turn * cmath.phase((s.b - s.c) / (s.a - s.c)) % (2 * math.pi)
    return 0.0 if angle > 2 * math.pi - 1e-9 else angle


def length(s):
    return abs(s.a - s.c) * sweep(s) if s.turn else abs(s.b - s.a)


def at(s, u):
    if u in (0, 1):
        return s.b if u else s.a
    return s.c + (s.a - s.c) * cmath.exp(1j * s.turn * sweep(s) * u) if s.turn else s.a + (s.b - s.a) * u


def heading(s, u):
    t = 1j * s.turn * (at(s, u) - s.c) if s.turn else s.b - s.a
    return t / abs(t)


def where(s, p):
    """Parameter of the point of s next to p; below 0 or above 1 when it lies beyond an end."""
    if not s.turn:
        return dot(s.b - s.a, p - s.a) / abs(s.b - s.a) ** 2
    full, angle = sweep(s), s.turn * cmath.phase((p - s.c) / (s.a - s.c)) % (2 * math.pi)
    return (angle - 2 * math.pi if angle > math.pi + full / 2 else angle) / full


def cut(s, u, v):
    return s._replace(a=at(s, u), b=at(s, v))


def distance(s, p):
    return abs(at(s, min(1, max(0, where(s, p)))) - p)


def meet(s, t):
    """Points common to two segments; parallel lines have none."""
    if s.turn and not t.turn:
        s, t = t, s
    if not t.turn:
        d, e = s.b - s.a, t.b - t.a
        if abs(cross(d, e)) < 1e-12 * abs(d) * abs(e):
            return []
        points = [s.a + d * cross(t.a - s.a, e) / cross(d, e)]
    else:
        r = abs(t.a - t.c)
        if not s.turn:
            d = heading(s, 0)
            foot = s.a + d * dot(d, t.c - s.a)
        else:
            q, gap = abs(s.a - s.c), abs(t.c - s.c)
            if gap < 1e-9:
                return []
            along = (gap * gap + q * q - r * r) / (2 * gap)
            foot, d = s.c + (t.c - s.c) / gap * along, 1j * (t.c - s.c) / gap
        h2 = r * r - abs(foot - t.c) ** 2
        if h2 < -1e-9:
            return []
        h = math.sqrt(max(h2, 0))
        points = [foot + d * h, foot - d * h]
    return [p for p in points if all(-1e-7 <= where(x, p) * length(x) <= length(x) + 1e-7 for x in (s, t))]


def shift(chain, d):
    return [s._replace(a=s.a + d, b=s.b + d, c=s.c + d if s.turn else None) for s in chain]


def mirror(chain):
    """Turned end for end in z, and still material on the right."""
    return [s._replace(a=s.b.conjugate(), b=s.a.conjugate(), c=s.c.conjugate() if s.turn else None) for s in reversed(chain)]


def chords(s):
    """Into how many straight pieces an arc is cut, so that they stay within 0.0005 mm of it."""
    r = abs(s.a - s.c) if s.turn else 0
    return max(1, math.ceil(sweep(s) / (2 * math.acos(1 - 5e-4 / r)))) if r > 1e-3 else 1


def points(chain):
    out = [chain[0].a]
    for s in chain:
        n = chords(s)
        out += [at(s, (i + 1) / n) for i in range(n)]
    return out


def material(chain):
    pts = points(chain)
    low = min(p.real for p in pts) - 1
    end = pts[-1].imag - (50 if heading(chain[-1], 1).real > 0.99 else 0)              # it ends on a floor: all below is material
    return shapely.Polygon([(p.real, p.imag) for p in pts] + [(pts[-1].real, end), (low, end), (low, pts[0].imag)])


def offset(chain, d, lost=None):
    """The path of the centre of a circle of radius d that rolls along the air side; it never cuts into the chain.

    Where not even _bridge() finds the way, the path passes outside, and both ends of the spot go into the list `lost`."""
    if d < 1e-9:
        return chain
    raw, last = [], None
    for s in chain:
        if last:
            t0, t1 = heading(last, 1), heading(s, 0)
            if cross(t0, t1) < -1e-7:                                       # round a convex corner
                raw.append(Seg(s.a + 1j * d * t0, s.a + 1j * d * t1, s.a, -1, last.tag))
        last = s
        if not s.turn:
            raw += shift([s], 1j * d * heading(s, 0))
        elif abs(s.a - s.c) - s.turn * d > 1e-7:                            # a fillet below the nose radius disappears
            k = 1 - s.turn * d / abs(s.a - s.c)
            raw.append(s._replace(a=s.c + (s.a - s.c) * k, b=s.c + (s.b - s.c) * k))
    solid, out = material(chain), []
    for i, s in enumerate(raw):                                             # cut at every crossing, keep what is clear
        ends = sorted({0, 1, *(min(1, max(0, where(s, p))) for j, t in enumerate(raw) if j != i for p in meet(s, t))})
        start = None
        for u, v in zip(ends, ends[1:]):
            m = at(s, (u + v) / 2)
            ok = min(distance(c, m) for c in chain) > d - 1e-6 and not solid.contains(shapely.Point(m.real, m.imag))
            if (v - u) * length(s) < 1e-6:
                continue
            if ok and start is None:
                start = u
            if not ok and start is not None:
                out.append(cut(s, start, u))
                start = None
        if start is not None:
            out.append(cut(s, start, 1))
    if not out:
        raise ValueError("the profile cannot be offset by the nose radius")

    def clear(p):
        return min(distance(c, p) for c in chain) > d - 1e-4

    for i, s in enumerate(out):                                             # an end that a missed crossing left too near
        u, v = (0 if clear(s.a) else _limit(s, 0, clear)), (1 if clear(s.b) else _limit(s, 1, clear))
        if (u, v) != (0, 1):
            out[i] = cut(s, u, v)
    path = out[:1]
    for s in out[1:]:
        last, gap = path[-1], abs(path[-1].b - s.a)
        if gap <= 1e-4:
            path.append(s)
        elif gap < 2e-3 and length(last) > 2 * gap:                         # two segments that are tangent but for a hair
            path[-1:] = [last._replace(b=s.a), s]
        elif gap < 2e-3 and length(s) > 2 * gap:
            path.append(s._replace(a=last.b))
        else:
            way = _bridge(solid, d, last.b, s.a)
            if way is None:
                way = _detour(solid, d, last.b, s.a)
                if lost is not None:
                    lost.append((last.b, s.a))
            path += [Seg(p, q, tag=last.tag) for p, q in zip(way, way[1:]) if abs(q - p) > 1e-5]
            path.append(s)
    return path


def _limit(s, end, clear):
    """The parameter next to a bad end of s from which on it is clear, looking from its middle, which is."""
    good, bad = 0.5, end
    for _ in range(30):
        mid = (good + bad) / 2
        good, bad = (mid, bad) if clear(at(s, mid)) else (good, mid)
    return good


def _detour(solid, d, p, q):
    """From p out to the smallest x at which the way over to q is clear, and in again."""
    near, x = solid.buffer(d - 1e-3), max(p.real, q.real)
    while True:
        way = [p, complex(x, p.imag), complex(x, q.imag), q]
        if x > solid.bounds[2] + d or not shapely.LineString([(z.real, z.imag) for z in way]).intersects(near):
            return way
        x += 0.1


def _bridge(solid, d, p, q):
    """Points from p to q along the edge of everything nearer than d to the material, or None if they are not on it."""
    grown = solid.buffer(d, quad_segs=64)
    if grown.geom_type != "Polygon":
        return None
    ring = shapely.LineString(grown.exterior.coords)
    a, b = (shapely.Point(z.real, z.imag) for z in (p, q))
    if max(ring.distance(a), ring.distance(b)) > 2e-3:
        return None
    u, v = ring.project(a), ring.project(b)
    way = shapely.ops.substring(ring, u, v)
    if way.length > ring.length / 2:                                        # the other way round, past the end of the ring
        lo, hi = shapely.ops.substring(ring, max(u, v), ring.length), shapely.ops.substring(ring, 0, min(u, v))
        rest = [*lo.coords, *hi.coords[1:]]
        way = shapely.LineString(rest if u > v else rest[::-1])
    return [p, *(complex(*z) for z in way.simplify(2e-4).coords[1:-1]), q]


def shadow(chain, d, limit=None):
    """Fill what an edge leaning along d cannot reach: wherever the chain falls more steeply than d, follow d until the
    chain comes back. If that is only beyond z = limit, stay level instead: the part behind is for the other side.

    Directions are counted on along the chain (0 = outwards, -90 degrees = along -Z), since the wall of a hollow that
    leads back to the front is an overhang on the way up and an undercut on the way down, with one and the same heading."""
    def winding(z):
        angle = cmath.phase(z)
        return angle - 2 * math.pi if angle > 0.75 * math.pi else angle

    out, todo, steepest = [], list(chain), winding(d)
    now, last = winding(heading(chain[0], 0)), heading(chain[0], 0)
    while todo:
        s = todo.pop(0)
        begin = now + cmath.phase(heading(s, 0) / last)
        finish = begin + s.turn * sweep(s) if s.turn else begin
        if begin < steepest - 1e-7:
            u = 0
        elif s.turn < 0 and finish < steepest - 1e-7:
            u = where(s, s.c + abs(s.a - s.c) * 1j * d)
        else:
            out.append(s)
            now, last = finish, heading(s, 1)
            continue
        p, rest = at(s, u), [cut(s, u, 1), *todo]
        if u * length(s) > 1e-6:
            out.append(cut(s, 0, u))
        for way in (d,) if limit is None else (d, -1j):
            ray = Seg(p, p + 1000 * way, tag="ray")
            hits = [(abs(q - p), k, q) for k, r in enumerate(rest) for q in meet(ray, r) if abs(q - p) > 1e-5]
            hit = min(hits, key=lambda h: h[:2], default=None)
            if hit and (way != d or limit is None or hit[2].imag >= limit):
                break
        if not hit:
            return [*out, ray]
        _, k, q = hit
        out.append(ray._replace(b=q))
        now, last = winding(way), way / abs(way)
        tail = rest[k]._replace(a=q)
        todo = [tail] * (abs(tail.b - q) > 1e-5) + rest[k + 1:]
    return out


def reachable(chain, lead, insert, limit):
    """The chain as far as an insert gets without its flanks touching: 1 degree of air at both edges, but square walls count
    as reached by any insert with a lead angle of 90 degrees or more."""
    free = math.radians(max(0, 179 - lead - insert))
    lead = math.radians(max(90, lead - 1) if lead >= 90 else lead - 1)
    chain = shadow(chain, complex(-math.sin(free), -math.cos(free)), limit)
    return mirror(shadow(mirror(chain), complex(-math.sin(lead), -math.cos(lead))))


def upright(chain):
    """A groove as far as an insert with parallel sides gets: where a wall undercuts its rim, straight down instead."""
    out = shadow(chain, complex(-1, 0))
    out = mirror(shadow(mirror(out), complex(-1, 0)))
    same = abs(out[0].a - chain[0].a) + abs(out[-1].b - chain[-1].b) < 1e-6
    return [s._replace(tag=chain[0].tag) if s.tag == "ray" else s for s in out] if same else chain


def stand_off(own, after, gap):
    """A groove that ends at a floor, with that end moved up by gap: (own, after); as it was if the floor is not level."""
    i = next((i for i in reversed(range(len(own))) if not own[i].turn and abs(own[i].a.real - own[i].b.real) < 1e-6
              and own[i].a.imag - own[i].b.imag > gap), None)
    if i is None or not after or after[0].turn or abs(after[0].a.imag - after[0].b.imag) > 1e-6:
        return own, after
    return [*own[:i], own[i]._replace(b=own[i].b + 1j * gap), *shift(own[i + 1:], 1j * gap)], shift(after[:1], 1j * gap)


def below(chain, z):
    """The part of a chain after it goes under z; at the largest x, if it does so more than once."""
    if chain and chain[0].a.imag <= z and not any(s.b.imag > z for s in chain):
        return chain
    ways = [(chain[0].a.real, 0, 0)] if chain and chain[0].a.imag <= z else []
    for i, s in enumerate(chain):
        if s.a.imag > z > s.b.imag:
            u = _crossing(s, z)
            ways.append((at(s, u).real, i, u))
        elif s.a.imag > z == s.b.imag and i + 1 < len(chain):
            ways.append((s.b.real, i + 1, 0))
    if not ways:
        return []
    _, i, u = max(ways, key=lambda w: w[0])
    return [cut(chain[i], u, 1), *chain[i + 1:]]


def above(chain, z):
    """The part of a chain until it first goes under z."""
    for i, s in enumerate(chain):
        if s.b.imag < z:
            return chain[:i] + ([cut(s, 0, _crossing(s, z))] if s.a.imag > z + 1e-6 else [])
    return chain


def _crossing(s, z):
    return min(max(0, min(1, where(s, p))) for p in meet(s, Seg(-1e4 + 1j * z, 1e4 + 1j * z)))


def height(chain, z):
    """Greatest x of the chain at z."""
    level = Seg(-1e4 + 1j * z, 1e4 + 1j * z)
    return max((p.real for s in chain for p in ([s.a, s.b] if abs(s.a.imag - z) + abs(s.b.imag - z) < 1e-9 else meet(s, level))),
               default=-math.inf)


def straight_after_peak(chain, own):
    """The chain up to its largest x, and from there straight on along -Z: the far side is cut from the other end.

    Segments tagged as `own` are still followed after that; then the largest x of what comes next counts."""
    last = max((i for i, s in enumerate(chain) if s.tag in own), default=0)
    first = _peak(chain)
    done = last if last > first[0] else 0
    i, u = _peak(chain[done:]) if done else first
    i += done
    p = at(chain[i], u)
    return chain[:i] + ([cut(chain[i], 0, u)] if u else []) + [Seg(p, p - 1000j)]


def _peak(chain):
    """(index, parameter) where the chain first gets to its largest x."""
    peak = (-math.inf, 0, 0)
    for i, s in enumerate(chain):
        for u in (0, 1, *([where(s, s.c + abs(s.a - s.c))] if s.turn < 0 else [])):
            if 0 <= u <= 1 and at(s, u).real > peak[0] + 1e-6:
                peak = (at(s, u).real, i, u)
    return peak[1:]


def merge(chain):
    """Lines that continue in the same direction become one, and so do arcs of one circle, up to half of it."""
    out = []
    for s in chain:
        last = out[-1] if out else None
        if last and s.turn == last.turn and abs(last.b - s.a) < 1e-6 and (
                abs(s.c - last.c) < 1e-6 and sweep(s) + sweep(last) < math.pi if s.turn else abs(heading(s, 0) - heading(last, 0)) < 1e-7):
            s = out.pop()._replace(b=s.b)
        out.append(s)
    return out


def one_way(chain):
    """Arcs cut where x is largest or smallest, so that every segment only rises or only falls."""
    out = []
    for s in chain:
        r = abs(s.a - s.c) if s.turn else 0
        ends = sorted(u for u in (where(s, s.c + r), where(s, s.c - r)) if 1e-3 < u * length(s) < length(s) - 1e-3) if s.turn else []
        out += [cut(s, u, v) for u, v in zip([0, *ends], [*ends, 1])]
    return out


def envelope(front, back, fits):
    """The one path that finishes all a grooving insert can reach: of the paths of its two corners, the pieces that fit."""
    out = []
    for k, (path, other) in enumerate(((front, back), (back, front))):
        for i, s in enumerate(path):
            marks = [p for t in other for p in [*meet(s, t), t.a, t.b] if distance(s, p) < 1e-6]
            if s.turn:
                marks.append(s.c - s.turn * abs(s.a - s.c))                 # lowest point of a hollow, highest of a bump
            ends = sorted({0, 1, *(min(1, max(0, where(s, p))) for p in marks)})
            for u, v in zip(ends, ends[1:]):
                piece = cut(s, u, v)
                if (v - u) * length(s) < 1e-5 or not all(fits(at(piece, w)) for w in (0.25, 0.5, 0.75)):
                    continue
                if k and any(distance(t, at(piece, 0.5)) < 2e-3 for _, _, _, t in out):
                    continue                                                # the same floor again
                out.append((-round(at(piece, 0.5).imag, 6), k, i + u, piece))
    chain = []
    for *_, s in sorted(out, key=lambda o: o[:3]):
        if chain and abs(s.a - chain[-1].b) > 1e-4:
            chain.append(Seg(chain[-1].b, s.a) if fits((chain[-1].b + s.a) / 2) else None)     # flat over a bump, or a gap
        chain.append(s)
    return chain


def split_valleys(chain, overlap):
    """[(down along -Z, down along +Z)] for every hollow of an envelope; the two meet in the middle of its floor."""
    out, down, up = [], [], []

    def close():
        nonlocal down, up
        if down and up and abs(down[-1].a.real - down[-1].b.real) < 1e-6:
            floor, extra = down.pop(), 0
            extra = min(0.5, overlap / length(floor))
            down, up = [*down, cut(floor, 0, 0.5 + extra)], [cut(floor, 0.5 - extra, 1), *up]
        if down or up:
            out.append((down, [s._replace(a=s.b, b=s.a, turn=-s.turn) for s in reversed(up)]))
        down, up = [], []

    for s in [*chain, None]:
        if s is None:
            close()
        elif s.b.real > s.a.real + 1e-6:
            up.append(s)
        elif s.b.real < s.a.real - 1e-6 and up:
            level = []                                                      # the land on top goes with the way down
            while abs(up[-1].a.real - up[-1].b.real) < 1e-6:
                level.insert(0, up.pop())
            close()
            down = [*level, s]
        else:
            (up or down).append(s)
    return out
