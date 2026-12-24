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


def cutter(t):
    """The Cutter of a tool record; raises ValueError when it cannot be simulated."""
    kind, notes = t["kind"], []

    def need(key):
        if key not in t:
            raise ValueError(f"tool T{t['t']} ({kind}) has no {key}")
        return t[key]
    r = need("dia") / 2
    top = t.get("flute_len")
    c, sideways, cuts = 0.0, True, True
    if kind == "t_slot_cutter":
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
    return Cutter(profile, c, r, top, bodies, sideways, cuts, reach if kind == "drill" and reach < min(top, stick) else 0.0), notes


def cylinder(r, h0, h1):
    """A part of a tool that does not cut."""
    return Cutter([(0, h0), (r, h0), (r, h1), (0, h1)], 0.0, r, h1, [])


def body_distance(cut, rho, h):
    """Signed distance from points in tool coordinates to the cutter."""
    v = np.array(cut.profile, float)
    a, e = v[:-1], np.diff(v, axis=0)
    size = np.hypot(*e.T)
    keep = size > 1e-12
    a, e, size = a[keep], e[keep], size[keep]
    if not len(a):                                                  # a sphere: the profile is a point
        return np.hypot(rho, h - v[0, 1]) - cut.round
    d = np.full(rho.shape, -np.inf)
    for (x, y), (ex, ey), s in zip(a, e, size):
        d = np.maximum(d, ((rho - x) * ey - (h - y) * ex) / s)
    out = d > 0
    if out.any():
        p, q, best = rho[out], h[out], np.full(int(out.sum()), np.inf)
        for (x, y), (ex, ey), s in zip(a, e, size):
            k = np.clip(((p - x) * ex + (q - y) * ey) / s ** 2, 0, 1)
            best = np.minimum(best, (p - x - k * ex) ** 2 + (q - y - k * ey) ** 2)
        d[out] = np.sqrt(best)
    return d - cut.round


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
        return lo - [self.cut.radius, self.cut.radius, 0], hi + [self.cut.radius, self.cut.radius, self.cut.top]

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

    def search(self, q, lo, hi):
        """Golden section on every point at once; keeps the best real tool position met."""
        a, b = lo.copy(), hi.copy()
        x, y = b - GOLD * (b - a), a + GOLD * (b - a)
        fx, fy = self.at(q, x), self.at(q, y)
        best = np.minimum(np.minimum(fx, fy), np.minimum(self.at(q, lo), self.at(q, hi)))
        size = math.dist(self.a, self.b) if self.centre is None else abs(self.turn) * math.dist(self.a[:2], self.centre[:2])
        for _ in range(max(4, math.ceil(math.log(max(size, .01) / 2e-4) / -math.log(GOLD)))):
            left = fx < fy
            b, a = np.where(left, y, b), np.where(left, a, x)
            new = np.where(left, b - GOLD * (b - a), a + GOLD * (b - a))
            f = self.at(q, new)
            x, y, fx, fy = np.where(left, new, y), np.where(left, x, new), np.where(left, f, fy), np.where(left, fx, f)
            best = np.minimum(best, f)
        return best

    def distance(self, q):
        d = self.b - self.a
        if simple(self):
            return batch([self], q)[:, 0]
        if self.centre is None:
            flat = math.hypot(d[0], d[1])
            if flat < 1e-9:                                         # vertical: the same tool, only longer
                p = self.cut.profile
                tall = Cutter([*p[:-2], (p[-2][0], p[-2][1] + abs(d[2])), (0, p[-1][1] + abs(d[2]))], self.cut.round,
                              self.cut.radius, 0, [])
                return body_distance(tall, np.hypot(q[:, 0] - self.a[0], q[:, 1] - self.a[1]), q[:, 2] - min(self.a[2], self.b[2]))
            return self.search(q, np.zeros(len(q)), np.ones(len(q)))
        s = self.a[:2] - self.centre[:2]
        ang = np.arctan2(q[:, 1] - self.centre[1], q[:, 0] - self.centre[0]) - math.atan2(s[1], s[0])
        near = np.mod(ang * math.copysign(1, self.turn), 2 * math.pi) / abs(self.turn)    # where the arc passes the point
        turn, best = 2 * math.pi / abs(self.turn), np.full(len(q), np.inf)
        for k in range(-1, math.ceil(1 / turn) + 1):
            lo, hi = np.clip(near + (k - .5) * turn, 0, 1), np.clip(near + (k + .5) * turn, 0, 1)
            use = hi > lo
            if use.any():
                mid = np.clip(near[use] + k * turn, 0, 1)
                best[use] = np.minimum(best[use], np.minimum(self.at(q[use], mid), self.search(q[use], lo[use], hi[use])))
        return best


def simple(s):
    """Kind of a move whose distance has a closed form: 'line' (level, or by a ball at any slope), 'arc' (level), or None."""
    level = abs(s.a[2] - s.b[2]) < 1e-9
    if s.centre is not None:
        return "arc" if level else None
    return "line" if s.ball or level and math.dist(s.a[:2], s.b[:2]) > 1e-9 else None


def batch_arcs(sweeps, q, reach=np.inf):
    """batch() for level arcs."""
    a, b, c = (np.array([getattr(s, k) for s in sweeps]) for k in ("a", "b", "centre"))
    cut, turn = sweeps[0].cut, np.array([s.turn for s in sweeps])
    r = np.hypot(*(a - c)[:, :2].T)
    x, y = q[:, 0, None] - c[:, 0], q[:, 1, None] - c[:, 1]
    far, wide = np.sqrt(x * x + y * y), cut.radius + reach
    out = np.full(far.shape, np.inf)
    i, j = np.nonzero(np.abs(far - r) <= wide)
    x, y, far = x[i, j], y[i, j], np.abs(far[i, j] - r[j])
    start = np.arctan2(*(a - c)[:, 1::-1].T)
    passed = np.mod((np.arctan2(y, x) - start[j]) * np.sign(turn[j]), 2 * np.pi) <= np.abs(turn[j]) + 1e-12
    ends = np.minimum(*(np.hypot(q[i, 0] - p[j, 0], q[i, 1] - p[j, 1]) for p in (a, b)))
    out[i, j] = body_distance(cut, np.where(passed, far, ends), q[i, 2] - a[j, 2])
    return out


def batch(sweeps, q, reach=np.inf):
    """Distances (points, sweeps) to simple moves of one cutter, all at once; infinite where surely beyond `reach`."""
    if sweeps[0].centre is not None:
        return batch_arcs(sweeps, q, reach)
    a, d = np.array([s.a for s in sweeps]), np.array([s.b - s.a for s in sweeps])
    cut, flat = sweeps[0].cut, np.hypot(d[:, 0], d[:, 1])
    way = np.where(flat[:, None] > 1e-9, d[:, :2] / np.maximum(flat, 1e-12)[:, None], [1.0, 0.0])
    x, y = q[:, 0, None] - a[:, 0], q[:, 1, None] - a[:, 1]
    along, off = x * way[:, 0] + y * way[:, 1], x * way[:, 1] - y * way[:, 0]
    wide = cut.radius + reach
    out = np.full(along.shape, np.inf)
    i, j = np.nonzero((np.abs(off) <= wide) & (along >= -wide) & (along <= flat + wide))
    along, off, flat, z = along[i, j], off[i, j], flat[j], q[i, 2] - a[j, 2]
    end = np.minimum(np.maximum(along, 0), flat)
    beyond = along - end
    if not sweeps[0].ball:
        out[i, j] = body_distance(cut, np.sqrt(beyond * beyond + off * off), z)
        return out
    # the centre of the ball moves along a line and the shaft stands on it: a flat strip, open at the top
    z = z - cut.round
    size = flat ** 2 + d[j, 2] ** 2
    rise = np.divide(d[j, 2], flat, out=np.zeros_like(flat), where=flat > 1e-9)
    low = np.where(flat > 1e-9, end * rise, np.minimum(d[j, 2], 0))
    k = np.clip((along * flat + z * d[j, 2]) / np.maximum(size, 1e-18), 0, 1)              # nearest point of the lower edge
    under = (along - k * flat) ** 2 + (z - k * d[j, 2]) ** 2
    out[i, j] = np.sqrt(np.where(z >= low, beyond * beyond, under) + off * off) - cut.round
    return out


def field(points, sweeps, frames, margin, before=None):
    """(distance, seq of the nearest sweep) of points in PART coordinates to everything swept; capped at `margin` (> 0).

    `before`: for each point, only sweeps earlier than this count."""
    best, owner = np.broadcast_to(np.asarray(margin, float), len(points)).copy(), np.full(len(points), -1)
    reach = float(best.max(initial=0))
    groups = {}
    for s in sweeps:
        groups.setdefault(s.frame, []).append(s)
    for frame, group in groups.items():
        m = frames[frame]
        local = points @ m[:, :3].T + m[:, 3]
        boxes = [s.box() for s in group]
        lo, hi = np.min([b[0] for b in boxes], 0) - reach, np.max([b[1] for b in boxes], 0) + reach
        idx = np.flatnonzero(((local >= lo) & (local <= hi)).all(1))
        idx = idx[np.argsort(local[idx, 0])]
        q = local[idx]
        first = None if before is None else np.asarray(before)[idx]
        runs, k = [], 0                                             # neighbouring simple moves go together
        while k < len(group):
            n = k + 1
            if kind := simple(group[k]):
                while n < min(k + 16, len(group)) and group[n].cut is group[k].cut and simple(group[n]) == kind:
                    n += 1
            runs.append((k, n))
            k = n

        def job(run):
            some, box = group[run[0]:run[1]], boxes[run[0]:run[1]]
            lo, hi = np.min([b[0] for b in box], 0) - reach, np.max([b[1] for b in box], 0) + reach
            i, j = np.searchsorted(q[:, 0], [lo[0], hi[0]])
            w = q[i:j]
            ok = (w[:, 1] >= lo[1]) & (w[:, 1] <= hi[1]) & (w[:, 2] >= lo[2]) & (w[:, 2] <= hi[2])
            if first is not None:
                ok &= first[i:j] > some[0].seq
            ok = np.flatnonzero(ok) + i
            if not len(ok):
                return None
            if len(some) == 1:
                return idx[ok], some[0].distance(q[ok]), np.full(len(ok), some[0].seq)
            table, order = batch(some, q[ok], reach), np.array([t.seq for t in some])
            if first is not None:
                table = np.where(first[ok][:, None] > order, table, np.inf)
            pick = table.argmin(1)
            return idx[ok], table[np.arange(len(ok)), pick], order[pick]
        for got in WORKERS.map(job, runs, chunksize=1) if len(runs) > 40 else map(job, runs):
            if got:
                at, d, seq = got
                less = d < best[at]
                best[at[less]], owner[at[less]] = d[less], seq[less]
    return best, owner
