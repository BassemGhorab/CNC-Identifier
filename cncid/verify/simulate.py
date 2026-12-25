"""Plays the records against the stock: what is left, and what the tools run into on the way."""
import math
from functools import lru_cache
from itertools import groupby

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import MultiPoint, Polygon

from ..contracts import frames
from . import milling, openings, turning

TOUCH = 0.02                # mm of overlap that counts as a collision
RADIUS_ERROR = 0.01         # mm between the start and the end radius of an arc


class Unsupported(ValueError):
    """Something that cannot be simulated, so that nothing may be promised about the part."""


class Stock:
    def __init__(self, s):
        need = ("dia", "z") if s["form"] in ("round_bar", "tube") else ("min", "max")
        need += ("bore",) if s["form"] == "tube" else ()
        if any(k not in s for k in need):
            raise Unsupported(f"the stock has no {' / '.join(k for k in need if k not in s)}")
        self.round = "dia" in need
        if self.round:
            self.r, self.bore, (z0, z1) = s["dia"] / 2, s.get("bore", 0) / 2, sorted(s["z"])
            self.lo, self.hi = np.array([-self.r, -self.r, z0]), np.array([self.r, self.r, z1])
        else:
            self.lo, self.hi = np.array(s["min"], float), np.array(s["max"], float)
            self.r, self.bore = float(np.hypot(*np.maximum(abs(self.lo[:2]), abs(self.hi[:2])))), 0.0
        if not (self.hi > self.lo).all() or self.bore >= self.r:
            raise Unsupported("the stock has no volume")
        z0, z1 = self.lo[2], self.hi[2]
        self.section = Polygon([(self.bore, z0), (self.r, z0), (self.r, z1), (self.bore, z1)])

    def inside(self, p):
        d = np.minimum(p[:, 2] - self.lo[2], self.hi[2] - p[:, 2])
        if self.round:
            rho = np.hypot(p[:, 0], p[:, 1])
            d = np.minimum(d, self.r - rho)
            return np.minimum(d, rho - self.bore) if self.bore else d
        return np.minimum(d, np.minimum(p[:, :2] - self.lo[:2], self.hi[:2] - p[:, :2]).min(1))

    def corners(self):
        return np.array([[x, y, z] for x in (self.lo[0], self.hi[0]) for y in (self.lo[1], self.hi[1]) for z in (self.lo[2], self.hi[2])])


class Cleared:
    """Small boxes of the stock that are known to be empty for good, so that tools passing there need no further look.

    A box counts as empty only when one move, or the turning section, covers it completely."""

    def __init__(self, stock):
        self.lo, side = stock.lo, stock.hi - stock.lo
        self.cell = max(1.0, float(side.prod() / 4e5) ** (1 / 3))
        self.dim = np.ceil(side / self.cell).astype(int) + 1
        self.empty = np.zeros(self.dim.prod(), bool)
        self.seen, self.section, self.turned = 0, None, None

    def update(self, sweeps, frame_list, section, original):
        if section is not self.section and section is not original:
            x0, z0, x1, z1 = original.bounds
            nr, nz = math.ceil(x1 / 0.4) + 1, math.ceil((z1 - z0) / 0.4) + 1
            r, z = np.meshgrid((np.arange(nr) + .5) * 0.4, z0 + (np.arange(nz) + .5) * 0.4, indexing="ij")
            self.turned = (turning.distance(turning.clean(section), np.stack([r.ravel(), z.ravel()], 1)) < -0.29).reshape(nr, nz)
        self.section = section
        new, self.seen = sweeps[self.seen:], len(sweeps)
        left = self._beside(new, frame_list)
        if len(left):
            mid = self.lo + (np.stack(np.unravel_index(left, self.dim), 1) + 0.5) * self.cell
            deep = -(0.8661 * self.cell + 1e-3)
            self.empty[left[milling.field(mid, new, frame_list, deep)[0] < deep]] = True

    def _beside(self, sweeps, frame_list):
        """Boxes not yet empty in the part of the stock where these moves work."""
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for s in sweeps:
            m, (a, b) = frames.invert(frame_list[s.frame]), s.box()
            mid, half = m[:, :3] @ ((a + b) / 2) + m[:, 3], abs(m[:, :3]) @ ((b - a) / 2)
            lo, hi = np.minimum(lo, mid - half), np.maximum(hi, mid + half)
        if not (hi >= self.lo).all():
            return np.zeros(0, int)
        first = np.clip(np.floor((lo - self.lo) / self.cell), 0, self.dim).astype(int)
        last = np.clip(np.floor((hi - self.lo) / self.cell) + 1, 0, self.dim).astype(int)
        x, y, z = (np.arange(a, b) for a, b in zip(first, last))
        at = ((x[:, None, None] * self.dim[1] + y[:, None]) * self.dim[2] + z).ravel()
        return at[~self.empty[at]]

    def keep(self, pts):
        """The points (inside the stock) that do not lie in such a box."""
        at = np.floor((pts - self.lo) / self.cell).astype(int)
        gone = self.empty[(at[:, 0] * self.dim[1] + at[:, 1]) * self.dim[2] + at[:, 2]]
        if self.turned is not None:
            gone |= self.turned[(np.hypot(pts[:, 0], pts[:, 1]) / 0.4).astype(int), ((pts[:, 2] - self.lo[2]) / 0.4).astype(int)]
        return pts[~gone]


class Simulation:
    """Runs every operation on construction. `material(points)` then tells how deep points lie in what is left."""

    def __init__(self, records):
        self.stock = Stock(records[0]["stock"])
        self.sweeps, self.frames, self.warnings, self.collisions = [], [], [], []
        self.unchecked = []                             # what could not be judged: the toolpath is then not safe
        self.turned, self.shots = [], [(-1, self.stock.section)]            # insert sweeps; material section after each op
        self.section = self.stock.section               # what stands somewhere round the axis, after every tool so far
        self.lathe, self.opened = self.stock.section, 0  # the same without what milling opened; milling moves looked at for that
        self.ops, self.op_of, self.queries = [], {}, []
        self.setups, self.tools = {}, {}
        self.cleared, self.waiting = Cleared(self.stock), 0
        self.moving = {}                                # kind of collision -> sweeps of what must not touch the finished part
        op = None
        for i, r in enumerate(records):
            kind = r["rec"]
            if kind in ("setup", "tool"):
                book, key = (self.setups, r["id"]) if kind == "setup" else (self.tools, r["t"])
                if book.setdefault(key, r) != r:
                    raise Unsupported(f"{kind} {key} is defined twice, differently")
            elif kind == "op":
                op = r
                self._begin(op)
            elif kind == "end_op":
                self.shots.append((i, self.section))
            elif op is not None:
                self.op_of[i] = op
                self._move(i, r)
        self._resolve()
        self.final = turning.clean(self.lathe)

    # -- operations -------------------------------------------------------------------------------------------------

    def _begin(self, op):
        setup, t = self.setups[op["setup"]], self.tools[op["t"]]
        m = frames.plane_from_part(setup, op["plane"])
        if not np.allclose(m[:, :3] @ m[:, :3].T, np.eye(3), atol=1e-6) or np.linalg.det(m[:, :3]) < 0:
            raise Unsupported(f"setup {op['setup']} is not a pure rotation and shift")
        self.op, self.m, self.last, self.gone, self.climb = op, m, None, {}, None
        self.axial = abs(abs(m[2, 2]) - 1) < 1e-7 and np.hypot(*m[:2, 3]) < 1e-6
        self.ops.append(op)
        turns = t["kind"] in turning.INSERTS | turning.GROOVERS
        try:
            if turns or t["kind"].startswith(("turn", "thread", "groove")):
                self.insert, self.cutter = turning.insert(t), None
            else:
                (self.cutter, notes), self.insert = milling.cutter(t), None
                for n in notes:
                    self._cannot(n)
        except ValueError as e:
            raise Unsupported(f"operation {op['n']}: {e}") from e
        if turns and (op["mode"] != "turn" or not self.axial or abs(m[2, 2]) < 1):
            raise Unsupported(f"operation {op['n']}: turning needs mode 'turn' and the plane B0 of a setup that turns about the part axis")
        if op["mode"] == "turn" and not turns and not self.axial:
            raise Unsupported(f"operation {op['n']}: a drill in turning must stand on the part axis")
        if self.insert and self.insert.inside and not self.insert.bars:
            self._cannot(f"T{t['t']} has no shank_dia, stickout or min_bore: its boring bar is not checked")
        if self.insert and self.opened < len(self.sweeps):
            self.section = self.section.difference(openings.opened(self.sweeps, self.frames, self.stock, self.section))
            self.opened = len(self.sweeps)
        if self.cutter:
            if not self.cutter.cuts:
                self.warnings.append(f"operation {op['n']}: the thread itself is not in the .stp and is not checked")
            for k, f in enumerate(self.frames):
                if np.allclose(f, m, atol=1e-12):
                    self.frame = k
                    break
            else:
                self.frame = len(self.frames)
                self.frames.append(m)
            self.cleared.update(self.sweeps, self.frames, self.section, self.stock.section)
            self.top = (self.stock.corners() @ m[2, :3] + m[2, 3]).max()
        self.zone = sorted(setup["holding_z"]) if "holding_z" in setup else None
        note = f"setup {op['setup']} has no holding_z: tools entering the chuck or vice were not checked"
        if not self.zone:
            self._cannot(note)

    def _cannot(self, note):
        if note not in self.unchecked:
            self.unchecked.append(note)
            self.warnings.append("NOT CHECKED: " + note)

    def _hit(self, i, kind, at, depth=None, local=True):
        """Keep the worst collision of each kind per operation, with a count."""
        if local:
            at = frames.point(frames.invert(self.m), at)
        op = self.op_of[i]["n"]
        old = next((c for c in self.collisions if (c["op"], c["kind"]) == (op, kind)), None)
        new = {"op": op, "record": i, "kind": kind, "at": [round(float(v), 3) + 0.0 for v in at], "info": {"count": 1}}
        if depth is not None:
            new["info"]["depth"] = round(float(depth), 3)
        if old is None:
            self.collisions.append(new)
        else:
            count = old["info"]["count"] + 1
            if depth is not None and depth > old["info"].get("depth", 0):
                old.update(new)
            old["info"]["count"] = count

    def _move(self, i, r):
        kind = r["rec"]
        for v in (*r.get("p", ()), *r.get("centre", ()), r.get("clear", 0), r.get("bottom", 0), *(k for q in r.get("at", ()) for k in q)):
            if not math.isfinite(v):
                raise Unsupported(f"record {i}: a coordinate is not a number")
        if kind == "arc":
            plane = 1 if r["axis"] == "y" else 2
            if (r["axis"] == "y") != (self.insert is not None):
                raise Unsupported(f"record {i}: an arc about {r['axis']} does not fit this tool")
            a, b, c = (np.delete(np.array(q, float), plane) for q in (self.last, r["p"], r["centre"]))
            if min(math.dist(a, c), math.dist(b, c)) < 1e-6 or abs(math.dist(a, c) - math.dist(b, c)) > RADIUS_ERROR:
                self._hit(i, "bad_arc", r["p"], abs(math.dist(a, c) - math.dist(b, c)))
                if min(math.dist(a, c), math.dist(b, c)) < 1e-6:
                    raise Unsupported(f"record {i}: an arc starts or ends in its own centre")
        if self.insert:
            if kind == "cycle":
                raise Unsupported(f"record {i}: a drilling cycle with a turning tool")
            self._turn(i, r)
        elif kind == "cycle":
            self._cycle(i, r)
        else:
            self._mill(i, kind == "rapid", np.array(r["p"], float), r)

    # -- turning ----------------------------------------------------------------------------------------------------

    def _turn(self, i, r):
        if abs(r["p"][1]) > 1e-6:
            raise Unsupported(f"record {i}: Y is not 0 in turning")
        p, s, t = (r["p"][0], r["p"][2]), self.m[2, 2], self.m[2, 3]
        a = p if self.last is None else (self.last[0], self.last[2])
        arc, rapid = r["rec"] == "arc", r["rec"] == "rapid"
        to_part = lambda g: affinity.affine_transform(g, [1, 0, 0, s, 0, -t * s])
        sweep = lambda g, way: to_part(shapely.union_all([turning.swept(g, u, v) for u, v in zip(way, way[1:])]))
        ways = [("rapid" if rapid else "", [a, *turning.path(a, p, (r["centre"][0], r["centre"][2]) if arc else None, r.get("ccw"))])]
        bent = turning.dogleg(a, p) if rapid else None
        for name, way in ways + ([("dogleg", bent)] if bent else []):
            body, holder = sweep(self.insert.body, way), sweep(self.insert.holder, way)
            if name:
                self._overlap(i, name + "_in_material", shapely.union(body, holder))
            else:
                self.section, self.lathe = self.section.difference(body), self.lathe.difference(body)
                self.turned.append((i, body, self.insert, sweep(self.insert.front, way)))
                self._overlap(i, "beyond_insert", holder)
            for bar in (sweep(g, way) for g in self.insert.bars):
                self._overlap(i, "boring_bar_in_material", shapely.union(bar, affinity.scale(bar, -1, 1, origin=(0, 0))))
            if self.zone:
                _, z0, _, z1 = shapely.union_all([body, holder, *(sweep(g, way) for g in self.insert.bars)]).bounds
                self._zone(i, r["p"], z0, z1)
        if self.insert.inside and self.insert.min_bore:
            front = Polygon([(0, p[1] + .5), (999, p[1] + .5), (999, 9999), (0, 9999)])
            left = self.section.intersection(to_part(front))
            if not left.is_empty and left.bounds[0] < self.insert.min_bore / 2 - 0.01:
                self._hit(i, "bore_too_small", r["p"], self.insert.min_bore / 2 - left.bounds[0])
        self.last = r["p"]

    def _overlap(self, i, kind, area):
        if self.section.intersects(area):
            both = self.section.intersection(area)
            d = 2 * turning.depth(both, TOUCH / 2)
            if d and self._still_there(i, both):
                q = both.representative_point()
                self._hit(i, kind, [q.x, 0, q.y], d, local=False)

    def _still_there(self, i, area):
        """The turning section ignores what was milled away before: look at real points all round."""
        if not self.sweeps:
            return True
        x0, z0, x1, z1 = area.bounds
        rng = np.random.default_rng(3)
        q = np.array([x0, z0]) + rng.random((4000, 2)) * [x1 - x0, z1 - z0]
        q = q[shapely.contains_xy(area.buffer(-TOUCH / 4), q[:, 0], q[:, 1])][:150]
        ang = np.radians(np.arange(0, 360, 5))
        pts = np.stack([np.outer(q[:, 0], np.cos(ang)), np.outer(q[:, 0], np.sin(ang)), np.repeat(q[:, 1:], len(ang), 1)], -1).reshape(-1, 3)
        return not len(pts) or bool((milling.field(pts, self.sweeps, self.frames, 0.1)[0] > TOUCH / 4).any())

    def _zone(self, i, at, z0, z1):
        deep = min(z1, self.zone[1]) - max(z0, self.zone[0])
        if deep > 1e-3:
            self._hit(i, "tool_in_holding", at, deep)

    # -- rotating tools ---------------------------------------------------------------------------------------------

    def _cycle(self, i, r):
        z0 = self.last[2]
        if r["bottom"] >= r["clear"]:
            raise Unsupported(f"record {i}: the cycle's bottom is not below its clear height")
        for x, y in r["at"]:
            for p, rapid in (((x, y, max(z0, r["clear"])), True), ((x, y, r["clear"]), True), ((x, y, r["bottom"]), False)):
                self._mill(i, rapid, np.array(p, float), r)
            self.last = np.array([x, y, r["clear"]], float)
            z0 = r["clear"]

    def _mill(self, i, rapid, p, r):
        a, self.last = p if self.last is None else self.last, p
        cut, arc = self.cutter, r["rec"] == "arc"
        s = milling.Sweep(cut, a, p, self.frame, i)
        if arc:
            s.centre = np.array(r["centre"], float)
            u, v = a[:2] - s.centre[:2], p[:2] - s.centre[:2]
            turn = math.atan2(v[1], v[0]) - math.atan2(u[1], u[0])
            s.turn = turn % (2 * math.pi) if r["ccw"] else -(-turn % (2 * math.pi))
            if abs(s.turn) < 1e-9 or math.dist(a[:2], p[:2]) < 1e-6:
                s.turn = 2 * math.pi if r["ccw"] else -2 * math.pi
        flat, down = math.dist(a[:2], s.centre[:2]) * abs(s.turn) if arc else math.dist(a[:2], p[:2]), a[2] - p[2]
        if self.op["mode"] == "turn" and max(np.hypot(*a[:2]), np.hypot(*p[:2])) > 1e-6 and not rapid:
            raise Unsupported(f"record {i}: a drill off the axis in turning")
        moves = [("rapid" if rapid else "tap" if not cut.cuts else "", s)]
        square = min(abs(self.op["plane"]["B"] - b) for b in (0, 90)) < 1e-6         # oblique planes are written as straight G01
        if rapid and square and (bent := turning.dogleg(a, p)):
            moves += [("dogleg", milling.Sweep(cut, u, v, self.frame, i)) for u, v in zip(bent, bent[1:])]
        if not moves[0][0]:
            if flat > 1e-3 and not cut.sideways:
                self._hit(i, "drill_moved_sideways", p)
            self.sweeps.append(s)
            if self.axial and max(np.hypot(*a[:2]), np.hypot(*p[:2])) < 1e-6:
                self._bore(s)
            if down > 0.05 and flat < down and self.tools[self.op["t"]]["kind"] in ("end_mill", "bull_mill", "face_mill"):
                self.queries.append((i, "plunge", frames.point(frames.invert(self.m), p + [0, 0, 0.01])[None], i, 0.0))
            if cut.lean and abs(down) > 1e-6:                       # widest at the bottom: only level moves may cut
                self.climb = i if self.climb is None else self.climb        # many small steps count as one
                self._probe(i, s, "plunge_in_material", self._outline(cut), self.climb, fine=False)
            else:
                self.climb = None
        for name, m in moves:
            low = min(m.a[2], m.b[2])
            if name:
                self._probe(i, m, name + "_in_material", self._outline(cut), i, fine=False)
                self.moving.setdefault(name + "_in_material", []).append(m)
            inner = cut.shoulder
            for body, h0, h1, radius, rub in cut.bodies:
                if low + h0 < self.top:
                    top = min(h1, self.top - low)
                    ring = [(radius + rub, h) for h in np.linspace(h0 + .05, max(top, h0 + .05), math.ceil((top - h0) / (1 if cut.lean else 5)) + 1)]
                    ring += [(rho, h0) for rho in np.arange(inner + 1, radius, 2.0)]      # the face where the tool gets thicker
                    self.gone[body] = self.gone.get(body, radius) + flat + abs(down)
                    if name or self.gone[body] >= max(1.0, radius / 4):                     # not at every 0.1 mm step
                        self._probe(i, m, body + "_in_material", ring, i + 1, fine=rub > 0)
                        self.gone[body] = 0.0
                    self.moving.setdefault(body + "_in_material", []).append(
                        milling.Sweep(self.solid_of(radius, h0, h1), m.a, m.b, m.frame, i, m.centre, m.turn))
                inner = radius
            if cut.reach and not name and low + cut.reach < self.top:
                self._probe(i, m, "chips", [(cut.radius + 2 * TOUCH, cut.reach)], i + 1)
            self._grip(i, m)

    @staticmethod
    @lru_cache
    def solid_of(radius, h0, h1):
        return milling.cylinder(radius, h0, h1)

    def _grip(self, i, m):
        """How far any part of a tool, its shank or its holder reaches into the gripped slab of the part."""
        if not self.zone:
            return
        cut, up = m.cut, self.m[2, 2]                               # up: part Z of the tool axis
        side = math.sqrt(max(0.0, 1 - up ** 2))
        z = [frames.point(frames.invert(self.m), q)[2] for q in (m.a, m.b)]
        rims = [(rho, h, cut.round) for rho, h in cut.profile] + [(r, h, 0) for _, h0, h1, r, _ in cut.bodies for h in (h0, h1)]
        ends = [v + up * min(h, 200) + k * (rho * side + c) for v in z for rho, h, c in rims for k in (-1, 1)]
        self._zone(i, m.b, min(ends), max(ends))

    @staticmethod
    def _outline(cut, inset=0.0):
        """(rho, h) points on the surface of a cutter, without its top; or at least `inset` below that surface."""
        if cut.lean:
            return milling.dovetail_skin(cut, inset)
        v, out = np.array(cut.profile, float), []
        for a, b in zip(v[:-2], v[1:-1]):
            e = b - a
            size = math.hypot(*e)
            if size > 1e-9:
                n = np.array([e[1], -e[0]]) / size * cut.round
                steps = np.linspace(0, 1, 3) if a[0] != b[0] else np.minimum(np.array([0, 2, 5, 10, 18, 30, 45, 60]) / size, 1)
                out += [tuple(a + e * k + n) for k in np.unique(steps)]
        c = v[1] if len(v) == 4 else v[0]
        out += [(c[0] + cut.round * math.sin(k), c[1] - cut.round * math.cos(k)) for k in (0, .5, 1, 1.4)] if cut.round else []
        return [(max(0.0, rho - inset), min(h + inset, cut.top - inset) if inset else h) for rho, h in out]

    def _probe(self, i, sweep, kind, outline, before, fine=True):
        """Queue points on a moving body of revolution; _resolve() looks which of them were in material at that time."""
        low = min(sweep.a[2], sweep.b[2])
        outline = np.array([q for q in outline if low + q[1] < self.top - TOUCH])
        if not len(outline):
            return
        wide = outline[:, 0].max()
        length = math.hypot(math.dist(sweep.a[:2], sweep.b[:2]) if sweep.centre is None
                            else abs(sweep.turn) * math.dist(sweep.a[:2], sweep.centre[:2]), sweep.a[2] - sweep.b[2])
        u = np.linspace(0, 1, min(400, math.ceil(length / max(1.0, wide / 4))) + 1)
        if before > i and len(u) > 1 and self.sweeps and len(self.sweeps) > 1 and np.array_equal(self.sweeps[-2].b, sweep.a):
            u = u[1:]                                               # the move before ended there
        pose = np.stack([np.broadcast_to(c, len(u)) for c in sweep.pose(u)], 1)
        n = max(16, math.ceil(math.pi / math.acos(1 - min(1, (.008 if fine else .05) / max(wide, .01)))))
        ang = 2 * math.pi * np.arange(n) / n
        ring = np.stack([np.outer(outline[:, 0], np.cos(ang)), np.outer(outline[:, 0], np.sin(ang)),
                         np.repeat(outline[:, 1:], n, 1)], -1).reshape(-1, 3)
        pts = (pose[:, None] + ring[None]).reshape(-1, 3)
        inv = frames.invert(self.m)
        pts = pts @ inv[:, :3].T + inv[:, 3]
        pts = self.cleared.keep(pts[self.stock.inside(pts) > TOUCH])
        if len(pts):
            self.queries.append((i, kind, pts, before, TOUCH))
            self.waiting += len(pts)
            if self.waiting > 200000:
                self._resolve()

    def _bore(self, s):
        """A tool on the axis also takes its hole out of the turning section."""
        prof = np.array(s.cut.profile, float)
        z = [s.a[2], s.b[2]]
        shape = MultiPoint([(rho, h + v) for rho, h in prof for v in z]).convex_hull.buffer(s.cut.round, quad_segs=64)
        if s.cut.lean:                                              # its end is flat, not rounded
            shape = shape.intersection(shapely.box(-9999, -9999, 9999, s.cut.top + max(z)))
        sign, t = self.m[2, 2], self.m[2, 3]
        shape = affinity.affine_transform(shape, [1, 0, 0, sign, 0, -t * sign])
        self.section, self.lathe = self.section.difference(shape), self.lathe.difference(shape)

    # -- answers ----------------------------------------------------------------------------------------------------

    def _resolve(self):
        if not self.queries:
            return
        queries, self.queries, self.waiting = self.queries, [], 0
        self.cleared.update(self.sweeps, self.frames, self.section, self.stock.section)
        pts = np.vstack([q[2] for q in queries])
        size = [len(q[2]) for q in queries]
        before = np.repeat([q[3] for q in queries], size)
        depth = self.stock.inside(pts)
        rz = np.stack([np.hypot(pts[:, 0], pts[:, 1]), pts[:, 2]], 1)
        done = [k for k, _ in self.shots]
        shot = np.searchsorted(done, before, side="right") - 1
        for k in np.unique(shot):
            if self.turned and k:
                use = shot == k
                depth[use] = np.minimum(depth[use], turning.distance(turning.clean(self.shots[k][1]), rz[use]))
        depth = self._milled(pts, depth, 0.03, before)
        deep = np.flatnonzero(depth > 0.03)
        for part in np.array_split(deep, len(deep) // 20000 + 1):
            depth[part] = np.minimum(depth[part], milling.field(pts[part], self.sweeps, self.frames, 30.0, before[part])[0])
        for (i, kind, p, _, floor), d in zip(queries, np.split(depth, np.cumsum(size)[:-1])):
            k = int(np.argmax(d))
            if d[k] > floor:
                if kind == "chips":
                    note = f"operation {self.op_of[i]['n']}: the drill goes deeper than its reach, chips may jam: take a longer one"
                    if note not in self.warnings:
                        self.warnings.append(note)
                elif kind == "plunge":
                    op, t = self.op_of[i]["n"], self.tools[self.op_of[i]["t"]]["kind"]
                    note = (f"operation {op}: the {t.replace('_', ' ')} plunges straight into solid material: "
                            "it needs a centre-cutting tool or a ramp")
                    if note not in self.warnings:
                        self.warnings.append(note)
                else:
                    self._hit(i, kind, p[k], d[k], local=False)

    def _milled(self, pts, depth, margin, before=None):
        """Lower the depths below `margin` that some milling move causes. For points that mostly lie where the stock is long
        gone: the big cutters and the latest moves are asked first, and what they removed is not asked again."""
        slabs = [list(g)[::-1] for _, g in groupby(self.sweeps, key=lambda s: id(s.cut))][::-1]
        slabs = [g[k:k + 400][::-1] for g in sorted(slabs, key=lambda g: -g[0].cut.radius) for k in range(0, len(g), 400)]
        for sweeps in slabs:
            live = np.flatnonzero(depth > 0)
            d = milling.field(pts[live], sweeps, self.frames, margin, None if before is None else before[live])[0]
            depth[live] = np.where(d < margin, np.minimum(depth[live], d), depth[live])
        return depth

    def left(self, pts, margin):
        """Like material(), but quick and only right below `margin`."""
        depth = self.stock.inside(pts)
        if self.turned:
            depth = np.minimum(depth, turning.distance(self.final, np.stack([np.hypot(pts[:, 0], pts[:, 1]), pts[:, 2]], 1)))
        return self._milled(pts, depth, margin)

    def material(self, pts, margin=1.0):
        """(depth, record): depth of points in the final material in mm, negative outside it; capped at `margin` inside.

        `record` is the milling move that reaches deepest past a point, or -1."""
        depth, owner = np.minimum(self.stock.inside(pts), margin), np.full(len(pts), -1)
        if self.turned:
            depth = np.minimum(depth, turning.distance(self.final, np.stack([np.hypot(pts[:, 0], pts[:, 1]), pts[:, 2]], 1)))
        d, k = milling.field(pts, self.sweeps, self.frames, margin)
        return np.minimum(depth, d), np.where(d < depth, k, owner)

    def against(self, pts):
        """Rapids, shanks and holders against points of the finished surface, which is there at every moment."""
        for kind, sweeps in self.moving.items():
            d, k = milling.field(pts, sweeps, self.frames, -TOUCH)
            if len(d) and d.min() < -TOUCH:
                n = int(np.argmin(d))
                self._hit(int(k[n]), kind, pts[n], -d[n], local=False)

    def digs(self, surf, tol):
        """The cutter's own surface against the solid: (point of `surf`, depth, record) wherever a feed move leans into it.

        It finds gouges too small to hold a point of the part's surface. Points `tol` inside the cutter must not be inside
        the solid: a table of nearby surface points sorts out most of them, the solid itself judges the rest."""
        near, found = surf.table(), []
        for _, group in groupby(self.sweeps, key=lambda s: (id(s.cut), s.frame)):
            group = list(group)
            cut, m = group[0].cut, frames.invert(self.frames[group[0].frame])
            ring, step = self._skin(cut, tol)
            box = np.array([s.box() for s in group])
            c = np.stack([box[:, [x, y, z], [0, 1, 2]] for x in (0, 1) for y in (0, 1) for z in (0, 1)], 1) @ m[:, :3].T + m[:, 3]
            hits = ((c.min(1) <= near.hi) & (c.max(1) >= near.lo)).all(1)
            poses, seqs, last, room = [], [], None, max(1, 60000 // len(ring))
            for s, hit in zip(group, hits):
                if hit:
                    flat = math.dist(s.a[:2], s.b[:2]) if s.centre is None else abs(s.turn) * math.dist(s.a[:2], s.centre[:2])
                    u = np.linspace(0, 1, math.ceil(math.hypot(flat, s.a[2] - s.b[2]) / step) + 1)
                    u = u[1:] if last is not None and np.array_equal(last.b, s.a) else u           # its start was the last one's end
                    if len(u):
                        poses.append(np.stack([np.broadcast_to(k, len(u)) for k in s.pose(u)], 1))
                        seqs.append(np.full(len(u), s.seq))
                last = s if hit else None
            if not poses:
                continue
            poses, seqs, ring = np.vstack(poses) @ m[:, :3].T + m[:, 3], np.concatenate(seqs), ring @ m[:, :3].T

            def look(k):
                some = poses[k:k + room]
                skin = ring[((ring + some.min(0) <= near.hi) & (ring + some.max(0) >= near.lo)).all(1)]        # the rest is beside the part
                if not len(skin):
                    return None
                pts = (some[:, None] + skin).reshape(-1, 3)
                flag, deep = near.inside(pts)
                seq = seqs[k + flag // len(skin)]
                order = np.lexsort((-deep, seq))                    # the worst of every move first, then the second worst...
                first = np.flatnonzero(np.diff(seq[order], prepend=-1))
                rank = np.empty(len(flag), int)
                rank[order] = np.arange(len(flag)) - np.repeat(first, np.diff(first, append=len(flag)))
                pick = (rank < 12) | (rank % 25 == 0)
                return rank[pick], seq[pick], pts[flag[pick]]
            found += [f for f in milling.WORKERS.map(look, range(0, len(poses), room)) if f]
        if not found:
            return []
        rank, seq, pts = (np.concatenate(k) for k in zip(*found))
        at, deep = near.certain(pts)
        order = np.flatnonzero(deep > 2e-3)
        return [(pts[k], int(seq[k]), int(at[k]), deep[k]) for k in order[np.argsort(rank[order], kind="stable")]]

    def _skin(self, cut, inset):
        """Points `inset` below the surface of a cutter, and the step along its path."""
        out = sorted(set(self._outline(cut, inset)))
        ring = []
        for rho, h in out:
            n = max(12, math.ceil(math.pi / math.acos(1 - .01 / rho))) if rho > .02 else 1
            ring += [(rho * math.cos(a), rho * math.sin(a), h) for a in np.arange(n) * 2 * math.pi / n]
        return np.array(ring), min(2.0, max(.5, max(rho for rho, _ in out) / 5))

    def turning_record(self, p):
        """(record, by its front?) of the first turning move that covers a point."""
        q = shapely.Point(math.hypot(p[0], p[1]), p[2])
        for i, body, _, front in self.turned:
            if body.contains(q):
                return i, front.contains(q)
        return None, None

    def cuts(self):
        return bool(self.turned or self.sweeps)
