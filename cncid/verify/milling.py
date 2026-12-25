"""Exact distances from points to the space swept by rotating tools.

A cutter is a convex body of revolution: a profile polygon in (rho, h), h up from the programmed point, with rounded
edges. Its signed distance (negative inside) is exact, and the distance to a sweep is the minimum over the move, so no
grid and no facets limit the accuracy: only the move itself is approximated, by nothing for lines, arcs and cycles, and by
a line search along ramps and helices.
"""
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

FAR = 1000.0                # flute length when the tool does not give one
RUB = 0.04                  # mm: a shank this close to a wall rubs on it
WORKERS = ThreadPoolExecutor(min(4, os.cpu_count() or 1))        # numpy lets go of Python's lock while it computes
GOLD = (math.sqrt(5) - 1) / 2


@dataclass
class Cutter:
    profile: list           # (rho, h) from the axis at the bottom to the axis at the top, before rounding
    round: float            # added around the profile
    radius: float
    top: float              # height of the cutting part
    bodies: list            # (name, from h, to h, radius, margin) above it; margin > 0 where even rubbing is wrong
    sideways: bool = True   # may cut sideways
    cuts: bool = True
    reach: float = 0.0      # of a drill, where shorter than its flutes: room for the chips
    lean: float = 0.0       # of a dovetail cutter: angle between bottom and flank; it narrows upwards and ends flat at `top`
    neck: float = 0.0       # its radius there

    @property
    def shoulder(self):
        """Radius where the cutting part ends and the neck or shank begins."""
        return self.neck if self.lean else self.radius


def cutter(t):
    """The Cutter of a tool record; raises ValueError when it cannot be simulated."""
    kind, notes = t["kind"], []

    def need(key):
        if key not in t:
            raise ValueError(f"tool T{t['t']} ({kind}) has no {key}")
        return t[key]
    r = need("dia") / 2
    top = t.get("flute_len")
    c, sideways, cuts, lean, neck = 0.0, True, True, 0.0, 0.0
    if kind == "dovetail_cutter":
        top = need("flute_len")
    elif kind == "t_slot_cutter":
        top = need("width")
    elif top is None and kind == "chamfer_mill" and "point_angle" in t:
        top = 1e-3                                                  # a countersink: its cone, set below
    elif top is None:
        top = FAR
        notes.append(f"T{t['t']} has no flute_len: its cutting length is not checked")
    if kind in ("end_mill", "bull_mill", "face_mill", "t_slot_cutter", "ball_mill"):
        c = r if kind == "ball_mill" else t.get("corner_r", 0)
        if kind == "bull_mill":
            need("corner_r")
        if c > min(r, top) + 1e-9:
            raise ValueError(f"tool T{t['t']}: corner radius does not fit the cutter")
        high = max(c, top - c)
        profile = [(0, c), (r - c, c), (r - c, high), (0, high)]
    elif kind == "dovetail_cutter":
        # dia is measured at the sharp corner where bottom and flank would meet; the rounded tip stays inside it
        c, lean = need("corner_r"), math.radians(need("angle"))
        if not math.radians(20) <= lean <= math.radians(85):
            raise ValueError(f"tool T{t['t']}: an angle of {t['angle']:g} degrees is no dovetail")
        middle = r - c / math.tan(lean / 2)                         # of the tip's rounding
        r, core = middle + c, middle - (top - c) / math.tan(lean)   # largest real radius; profile before rounding, at the end of the cone
        neck = core + c / math.sin(lean)
        if core <= 0 or need("neck_dia") / 2 > r or top <= c * (1 + math.cos(lean)):
            raise ValueError(f"tool T{t['t']}: corner radius, angle, height and neck do not fit the diameter")
        # the tip stands there twice: a vertical move draws an upright side between the two
        profile = [(0, c), (middle, c), (middle, c), (core, top), (0, top)]
    elif kind in ("drill", "spot_drill", "center_drill", "chamfer_mill"):
        half = math.radians(need("point_angle") / 2)
        flat = t.get("tip_dia", 0) / 2
        rise = (r - flat) / math.tan(half) if half < math.pi / 2 - 1e-6 else 0.0
        top = max(top, rise + 1e-3)
        profile = [(0, 0), *([(flat, 0)] if flat else []), (r, rise), (r, top), (0, top)]
        sideways = kind != "drill"
    elif kind == "reamer":
        profile, sideways = [(0, 0), (r, 0), (r, top), (0, top)], False
    elif kind == "tap":                                             # follows a drilled hole: only its core must be clear
        r -= 0.5413 * need("pitch")
        profile, sideways, cuts = [(0, 0), (r, 0), (r, top), (0, top)], False, False
    else:
        raise ValueError(f"tool kind {kind} cannot be simulated as a rotating tool")
    # above the flutes: a neck down to info.reach, then the shank, then the holder
    bodies, stick = [], t.get("stickout", FAR)
    reach = min(stick, t.get("info", {}).get("reach", t.get("flute_len", stick if kind == "t_slot_cutter" else top)))
    if reach > top:
        bodies.append(("shank", top, reach, min(r, t.get("neck_dia", t["dia"]) / 2), 0.0))
    if max(top, reach) < stick:
        bodies.append(("shank", max(top, reach), stick, t.get("shank_dia", t["dia"]) / 2, RUB))
    if stick < FAR and "holder_dia" in t:
        bodies.append(("holder", stick, stick + 60, t["holder_dia"] / 2, 0.0))
    elif cuts or kind == "tap":
        notes.append(f"T{t['t']} has no stickout or holder_dia: its holder is not checked")
    return Cutter(profile, c, r, top, bodies, sideways, cuts, reach if kind == "drill" and reach < min(top, stick) else 0.0, lean, neck), notes


def dovetail_skin(cut, inset=0.0):
    """(rho, h) points `inset` below the bottom, the tip and the flank of a dovetail cutter."""
    c, a = max(cut.round - inset, 0.0), cut.lean
    deep = max(inset - cut.round, 0.0)                              # deeper than the tip is round: along its bisector
    x, y = cut.profile[1][0] - deep / math.tan(a / 2), cut.profile[1][1] + deep
    out = [(k * x, y - c) for k in (0, .5, 1)]
    out += [(x + c * math.sin(k), y - c * math.cos(k)) for k in np.linspace(0, math.pi - a, 7)[1:]] if c else []
    long = (cut.top - inset - y - c * math.cos(a)) / math.sin(a)
    n = max(4, math.ceil(long / 1.5) + 1)
    out += [(x + c * math.sin(a) - k * math.cos(a), y + c * math.cos(a) + k * math.sin(a)) for k in np.linspace(0, long, n)[1:]]
    return [(max(0.0, rho), h) for rho, h in out]


def cylinder(r, h0, h1):
    """A part of a tool that does not cut."""
    return Cutter([(0, h0), (r, h0), (r, h1), (0, h1)], 0.0, r, h1, [])


def body_distance(cut, rho, h, longer=0.0):
    """Signed distance from points in tool coordinates to the cutter; `longer`: its flutes made longer, for a vertical move."""
    v = np.array(cut.profile, float)
    edges = []
    for n, ((x, y), (u, w)) in enumerate(zip(v[:-1], v[1:])):
        last = n - (len(v) - (4 if cut.lean else 3))                # 0: the upright side, above 0: what lies over it
        y, w = y + longer if last > 0 else y, w + longer if last >= 0 else w
        if u - x or np.any(w - y):
            edges.append((x, y, u - x, w - y))
    if not edges:                                                   # a sphere: the profile is a point
        return np.hypot(rho, h - v[0, 1]) - cut.round
    d = np.full(rho.shape, -np.inf)
    for x, y, ex, ey in edges:
        d = np.maximum(d, ((rho - x) * ey - (h - y) * ex) / np.hypot(ex, ey) if ex else rho - x)
    out = np.flatnonzero(d > 0)
    if len(out):
        p, q, best = rho[out], h[out], np.full(len(out), np.inf)
        for x, y, ex, ey in edges:
            y, ey = (k[out] if np.ndim(k) else k for k in (y, ey))
            k = np.clip(((p - x) * ex + (q - y) * ey) / np.maximum(ex * ex + ey * ey, 1e-18), 0, 1)
            best = np.minimum(best, (p - x - k * ex) ** 2 + (q - y - k * ey) ** 2)
        d[out] = np.sqrt(best)
    d = d - cut.round
    if cut.lean:                                                    # only the tip is rounded, the end of the cone is cut off flat
        over = h - cut.top - longer                                 # above it the flat end is nearest, unless the flank is
        flat = np.hypot(np.maximum(rho - cut.neck, 0), over)
        d = np.where(over <= 0, np.maximum(d, over), np.where(over > d * math.cos(cut.lean), flat, d))
    return d


@dataclass
class Sweep:
    """One feed move of one tool in the plane frame `frame`; an arc has centre and turn (signed angle)."""
    cut: Cutter
    a: np.ndarray
    b: np.ndarray
    frame: int
    seq: int                # order in time = index of the record
    centre: np.ndarray = None
    turn: float = 0.0

    @property
    def ball(self):
        return self.cut.round > 0 and self.cut.round >= self.cut.radius - 1e-9

    def box(self):
        pts = np.stack([self.a, self.b])
        lo, hi = pts.min(0), pts.max(0)
        if self.centre is not None:
            r = max(math.dist(p[:2], self.centre[:2]) for p in pts)
            lo[:2], hi[:2] = self.centre[:2] - r, self.centre[:2] + r
        return lo - [self.cut.radius, self.cut.radius, self.cut.round - self.cut.profile[0][1]], hi + [self.cut.radius, self.cut.radius, self.cut.top]

    def pose(self, u):
        """Tool position at u in 0..1, one per point."""
        if self.centre is None:
            return [self.a[k] + u * (self.b[k] - self.a[k]) for k in range(3)]
        s, e = self.a[:2] - self.centre[:2], self.b[:2] - self.centre[:2]
        r = np.hypot(*s) + u * (np.hypot(*e) - np.hypot(*s))
        ang = math.atan2(s[1], s[0]) + u * self.turn
        return [self.centre[0] + r * np.cos(ang), self.centre[1] + r * np.sin(ang), self.a[2] + u * (self.b[2] - self.a[2])]

    def at(self, q, u):
        x, y, z = self.pose(u)
        return body_distance(self.cut, np.hypot(q[:, 0] - x, q[:, 1] - y), q[:, 2] - z)


def simple(s):
    """Kind of a move whose distance has a closed form: 'line' (level, or by a ball at any slope), 'arc' (level), 'plunge'; or None."""
    level = abs(s.a[2] - s.b[2]) < 1e-9
    if s.centre is not None:
        return "arc" if level else None
    return "line" if s.ball else "plunge" if math.dist(s.a[:2], s.b[:2]) < 1e-9 else "line" if level else None


def pairs_line(sweeps, q, i, j):
    """Distances of point i to simple straight move j of one cutter, pair by pair."""
    a, d = np.array([s.a for s in sweeps]), np.array([s.b - s.a for s in sweeps])
    cut, flat = sweeps[0].cut, np.hypot(d[:, 0], d[:, 1])
    way = np.where(flat[:, None] > 1e-9, d[:, :2] / np.maximum(flat, 1e-12)[:, None], [1.0, 0.0])
    x, y, z = (q[i, k] - a[j, k] for k in range(3))
    way, flat = way[j], flat[j]
    along, off = x * way[:, 0] + y * way[:, 1], x * way[:, 1] - y * way[:, 0]
    end = np.minimum(np.maximum(along, 0), flat)
    beyond = along - end
    if not sweeps[0].ball:
        return body_distance(cut, np.sqrt(beyond * beyond + off * off), z)
    # the centre of the ball moves along a line and the shaft stands on it: a flat strip, open at the top
    z, dz = z - cut.round, d[j, 2]
    rise = np.divide(dz, flat, out=np.zeros_like(flat), where=flat > 1e-9)
    low = np.where(flat > 1e-9, end * rise, np.minimum(dz, 0))
    k = np.clip((along * flat + z * dz) / np.maximum(flat ** 2 + dz ** 2, 1e-18), 0, 1)                # nearest point of the lower edge
    under = (along - k * flat) ** 2 + (z - k * dz) ** 2
    d = np.sqrt(np.where(z >= low, beyond * beyond, under) + off * off) - cut.round
    return np.maximum(d, z + cut.round - cut.top - np.where(flat > 1e-9, end * rise, np.maximum(dz, 0)))


def path_distance(sweeps, x, y, i=None, j=None):
    """Distance in the plane from points (x, y) to the path of each sweep: a table, or pair by pair with i and j."""
    a, b = (np.array([getattr(s, k)[:2] for s in sweeps]) for k in ("a", "b"))
    arc = sweeps[0].centre is not None
    c = np.array([s.centre[:2] for s in sweeps]) if arc else a
    turn = np.array([s.turn for s in sweeps])
    if i is None:
        x, y = x[:, None], y[:, None]
    else:
        x, y, a, b, c, turn = x[i], y[i], a[j], b[j], c[j], turn[j]
    if not arc:
        d = b - a
        k = ((x - a[..., 0]) * d[..., 0] + (y - a[..., 1]) * d[..., 1]) / np.maximum((d ** 2).sum(-1), 1e-18)
        k = np.minimum(np.maximum(k, 0), 1)
        return np.hypot(x - a[..., 0] - k * d[..., 0], y - a[..., 1] - k * d[..., 1])
    u, v, r = x - c[..., 0], y - c[..., 1], np.hypot(*(a - c).T)
    start = np.arctan2(a[..., 1] - c[..., 1], a[..., 0] - c[..., 0])
    passed = np.mod((np.arctan2(v, u) - start) * np.sign(turn), 2 * np.pi) <= np.abs(turn) + 1e-12
    ends = np.minimum(np.hypot(x - a[..., 0], y - a[..., 1]), np.hypot(x - b[..., 0], y - b[..., 1]))
    return np.where(passed, np.abs(np.hypot(u, v) - r), ends)


def distances(sweeps, q, i, j, known):
    """Distances of point i to move j, pair by pair, for moves of one cutter and one kind of path.

    `known`: per pair a value the result must beat to matter; a pair that surely cannot may return anything above it."""
    if simple(sweeps[0]) == "line":
        return pairs_line(sweeps, q, i, j)
    cut, rho = sweeps[0].cut, path_distance(sweeps, q[:, 0], q[:, 1], i, j)
    za, zb = np.array([s.a[2] for s in sweeps])[j], np.array([s.b[2] for s in sweeps])[j]
    if simple(sweeps[0]) == "arc":
        return body_distance(cut, rho, q[i, 2] - za)
    if simple(sweeps[0]) == "plunge":
        return body_distance(cut, rho, q[i, 2] - np.minimum(za, zb), np.abs(za - zb))
    # a sloping move: nowhere better than the nearest point of the path met by the best height; search only what is left open
    z, low, high = q[i, 2], np.minimum(za, zb), np.maximum(za, zb)
    out = np.maximum(rho - cut.radius, np.maximum(low - z, z - high - cut.top - cut.round))
    todo = np.flatnonzero(out < known)
    if len(todo):                                                   # where the tool itself, beside the point, is as near as that: done
        real = _beside(sweeps, q[i[todo]], j[todo])
        done = real <= out[todo] + 1e-9
        out[todo[done]], todo = real[done], todo[~done]
    if len(todo):
        out[todo] = search(sweeps, q[i[todo]], j[todo])
    return out


def _beside(sweeps, q, j):
    """Distance to the cutter at the place of move j that lies nearest to the point in the plane."""
    a, b = np.array([s.a for s in sweeps])[j], np.array([s.b for s in sweeps])[j]
    if sweeps[0].centre is None:
        d = b - a
        u = np.clip(((q[:, :2] - a[:, :2]) * d[:, :2]).sum(1) / np.maximum((d[:, :2] ** 2).sum(1), 1e-18), 0, 1)
        at = a + u[:, None] * d
    else:
        c, turn = np.array([s.centre for s in sweeps])[j], np.array([s.turn for s in sweeps])[j]
        r0, r1 = np.hypot(*(a - c)[:, :2].T), np.hypot(*(b - c)[:, :2].T)
        start = np.arctan2(a[:, 1] - c[:, 1], a[:, 0] - c[:, 0])
        u = np.mod((np.arctan2(q[:, 1] - c[:, 1], q[:, 0] - c[:, 0]) - start) * np.sign(turn), 2 * np.pi) / np.abs(turn)
        ends = np.where(np.hypot(*(q - a)[:, :2].T) <= np.hypot(*(q - b)[:, :2].T), 0.0, 1.0)
        u = np.where(u <= 1, u, ends)
        r, ang = r0 + u * (r1 - r0), start + u * turn
        at = np.stack([c[:, 0] + r * np.cos(ang), c[:, 1] + r * np.sin(ang), a[:, 2] + u * (b[:, 2] - a[:, 2])], 1)
    return body_distance(sweeps[0].cut, np.hypot(q[:, 0] - at[:, 0], q[:, 1] - at[:, 1]), q[:, 2] - at[:, 2])


def search(sweeps, q, j):
    """Golden section along sloping moves, for all pairs (point, move j) at once; keeps the best real tool position met."""
    a, b = np.array([s.a for s in sweeps]), np.array([s.b for s in sweeps])
    cut, a, d = sweeps[0].cut, a[j], (b - a)[j]
    length = np.linalg.norm(d, axis=1)
    if sweeps[0].centre is None:
        def at(u):
            return body_distance(cut, np.hypot(q[:, 0] - a[:, 0] - u * d[:, 0], q[:, 1] - a[:, 1] - u * d[:, 1]), q[:, 2] - a[:, 2] - u * d[:, 2])
        windows = [(np.zeros(len(q)), np.ones(len(q)))]
    else:
        c, turn = np.array([s.centre for s in sweeps])[j], np.array([s.turn for s in sweeps])[j]
        r0, r1 = np.hypot(*(a - c)[:, :2].T), np.hypot(*(a + d - c)[:, :2].T)
        start = np.arctan2(a[:, 1] - c[:, 1], a[:, 0] - c[:, 0])
        far, ang = np.hypot(*(q - c)[:, :2].T), np.arctan2(q[:, 1] - c[:, 1], q[:, 0] - c[:, 0])

        def at(u):
            r = r0 + u * (r1 - r0)
            rho = np.sqrt(np.maximum(far * far + r * r - 2 * far * r * np.cos(ang - start - u * turn), 0))
            return body_distance(cut, rho, q[:, 2] - a[:, 2] - u * d[:, 2])
        length = np.maximum(length, np.abs(turn) * r0)
        # one window for each time the arc passes the point
        near, full = np.mod((ang - start) * np.sign(turn), 2 * np.pi) / np.abs(turn), 2 * np.pi / np.abs(turn)
        windows = [(np.clip(near + (k - .5) * full, 0, 1), np.clip(near + (k + .5) * full, 0, 1)) for k in range(-1, math.ceil(1 / full.min()) + 1)]
    best = np.full(len(q), np.inf)
    steps = max(4, math.ceil(math.log(max(length.max(), .01) / 2e-4) / -math.log(GOLD)))
    for lo, hi in windows:
        x, y = hi - GOLD * (hi - lo), lo + GOLD * (hi - lo)
        fx, fy = at(x), at(y)
        best = np.minimum.reduce([best, fx, fy, at(lo), at(hi), at((lo + hi) / 2)])
        for _ in range(steps):
            left = fx < fy
            hi, lo = np.where(left, y, hi), np.where(left, lo, x)
            new = np.where(left, hi - GOLD * (hi - lo), lo + GOLD * (hi - lo))
            f = at(new)
            x, y, fx, fy = np.where(left, new, y), np.where(left, x, new), np.where(left, f, fy), np.where(left, fx, f)
            best = np.minimum(best, f)
    return best


class Grid:
    """Points in square cells of the plane, so that a move is only compared with the points beside its path."""

    def __init__(self, q):
        self.lo = q[:, :2].min(0)
        side = q[:, :2].max(0) - self.lo
        self.cell = max(2.0, math.sqrt(side[0] * side[1] / 3000))
        at = ((q[:, :2] - self.lo) / self.cell).astype(int)
        key = at[:, 0] * (int(side[1] / self.cell) + 2) + at[:, 1]
        self.order = np.argsort(key, kind="stable")
        _, self.start = np.unique(key[self.order], return_index=True)
        self.count = np.diff(self.start, append=len(key))
        self.mid = (at[self.order[self.start]] + 0.5) * self.cell + self.lo

    def near(self, sweeps, wide):
        """Pairs (point, sweep) in cells that come within `wide` of the path; a few may be further away."""
        if wide <= 0:
            return np.zeros(0, int), np.zeros(0, int)
        wide += self.cell * 0.7072
        box = np.array([s.box() for s in sweeps])
        lo, hi = box[:, 0, :2].min(0) + sweeps[0].cut.radius - wide, box[:, 1, :2].max(0) - sweeps[0].cut.radius + wide
        cells = np.flatnonzero(((self.mid >= lo) & (self.mid <= hi)).all(1))
        if not len(cells):
            return np.zeros(0, int), np.zeros(0, int)
        c, j = np.nonzero(path_distance(sweeps, *self.mid[cells].T) <= wide)
        c, count = cells[c], self.count[cells[c]]
        first = np.repeat(np.cumsum(count) - count, count)
        return self.order[np.repeat(self.start[c], count) + np.arange(count.sum()) - first], np.repeat(j, count)


def field(points, sweeps, frames, margin, before=None):
    """(distance, seq of the nearest sweep) of points in PART coordinates to everything swept; capped at `margin`.
    A negative margin looks only for points deeper than that.

    `before`: for each point, only sweeps earlier than this count."""
    best, owner = np.broadcast_to(np.asarray(margin, float), len(points)).copy(), np.full(len(points), -1)
    if not len(points):
        return best, owner
    reach = float(best.max())
    groups = {}
    for s in sweeps:
        groups.setdefault(s.frame, []).append(s)
    for frame, group in groups.items():
        m = frames[frame]
        local = points @ m[:, :3].T + m[:, 3]
        boxes = np.array([s.box() for s in group])
        ok = ((boxes[:, 0] - reach <= local.max(0)) & (boxes[:, 1] + reach >= local.min(0))).all(1)
        group, boxes = [s for s, k in zip(group, ok) if k], boxes[ok]
        if not group:
            continue
        idx = np.flatnonzero(((local >= boxes[:, 0].min(0) - reach) & (local <= boxes[:, 1].max(0) + reach)).all(1))
        if not len(idx):
            continue
        q = local[idx]
        grid, until = Grid(q), None if before is None else np.asarray(before)[idx]
        runs = {}                                                   # neighbouring moves of one tool and one kind go together
        for k, s in enumerate(group):
            runs.setdefault((k // 128, id(s.cut), s.centre is not None, simple(s)), []).append(k)

        def job(run):
            some, cut = [group[k] for k in run], group[run[0]].cut
            i, j = grid.near(some, cut.radius + reach)
            seq = np.array([s.seq for s in some])
            low, high = boxes[run, 0, 2] - reach, boxes[run, 1, 2] + reach
            ok = (q[i, 2] >= low[j]) & (q[i, 2] <= high[j])
            if until is not None:
                ok &= until[i] > seq[j]
            i, j = i[ok], j[ok]
            return (idx[i], distances(some, q, i, j, best[idx[i]]), seq[j]) if len(i) else None
        for got in WORKERS.map(job, runs.values()) if len(runs) > 10 else map(job, runs.values()):
            if got:
                at, d, seq = got
                less = d < best[at]
                at, d, seq = at[less], d[less], seq[less]
                np.minimum.at(best, at, d)
                won = d <= best[at]
                owner[at[won]] = seq[won]
    return best, owner
