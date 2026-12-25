"""Exact chains of lines and arcs in the (x, z) half-plane, as complex numbers x + 1j*z.

A chain runs from the front towards -Z with the material on its right-hand side and the air on its left."""
import cmath
import math
from typing import NamedTuple

import shapely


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
    return shapely.Polygon([(p.real, p.imag) for p in pts] + [(low, pts[-1].imag), (low, pts[0].imag)])


def offset(chain, d):
    """The path of the centre of a circle of radius d that rolls along the air side; it never cuts into the chain."""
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
    if not out or any(abs(s.b - t.a) > 1e-4 for s, t in zip(out, out[1:])):
        raise ValueError("the profile cannot be offset by the nose radius")
    return out


def shadow(chain, d, limit=None):
    """Fill what an edge leaning along d cannot reach: wherever the chain falls more steeply than d, follow d until the
    chain comes back. If that is only beyond z = limit, stay level instead: the part behind is for the other side."""
    def steep(t):
        return cross(d, t) < -1e-7 and dot(d, t) > -0.5

    out, todo = [], list(chain)
    while todo:
        s = todo.pop(0)
        if steep(heading(s, 0)):
            u = 0
        elif s.turn < 0 and steep(heading(s, 1)):
            u = where(s, s.c + abs(s.a - s.c) * 1j * d)
        else:
            out.append(s)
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
        tail = rest[k]._replace(a=q)
        todo = [tail] * (abs(tail.b - q) > 1e-5) + rest[k + 1:]
    return out


def reachable(chain, lead, insert, limit):
    """The chain as far as an insert gets without its flanks touching: both edges, 1 degree of air behind the nose."""
    free, lead = math.radians(max(0, 179 - lead - insert)), math.radians(lead)
    chain = shadow(chain, complex(-math.sin(free), -math.cos(free)), limit)
    return mirror(shadow(mirror(chain), complex(-math.sin(lead), -math.cos(lead))))


def upright(chain):
    """A groove as far as an insert with parallel sides gets: where a wall undercuts its rim, straight down instead."""
    out = shadow(chain, complex(-1, 0))
    out = mirror(shadow(mirror(out), complex(-1, 0)))
    same = abs(out[0].a - chain[0].a) + abs(out[-1].b - chain[-1].b) < 1e-6
    return [s._replace(tag=chain[0].tag) if s.tag == "ray" else s for s in out] if same else chain


def below(chain, z):
    """The part of a chain after it first goes under z."""
    for i, s in enumerate(chain):
        if s.a.imag <= z:
            return chain[i:]
        if s.b.imag < z:
            return [cut(s, _crossing(s, z), 1), *chain[i + 1:]]
    return []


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
