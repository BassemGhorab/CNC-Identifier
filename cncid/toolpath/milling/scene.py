"""What one operation sees in its PLANE frame: stock, holding zone, the work done before it, and the features to cut."""
import hashlib
import json
import math
from functools import cached_property

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point

from ...contracts import frames
from . import curves, solid, stock
from .curves import Seg

SAFE = 10.0     # height of the first and the last point above all stock
SPECK = 0.02    # an arc of a smaller radius is written as short lines
RUB = 0.04      # a shank as wide as the cutter must not even come this close to a wall
NEAR = 0.02     # how deep shank, neck or holder may seem to go into material: no more than what the model is wrong by
AIR = 2.0       # gap to solid material at rapid


_last = {}


def remember(job):
    """What the operations of one part have in common: the mesh of the solid, and what each of them has removed. Only the
    last part is kept; it is known by its solid and data, which are the same objects in every call. A new plan for the same
    part brings new tools: then the mesh and the finished paths (see `key`) stay."""
    same, tools = (job.get("solid"), job["part"]), job["tools"]
    if not _last or any(a is not b for a, b in zip(_last["same"], same)):
        _last.clear()
        _last.update(same=same, mesh=None, views={}, paths={})
    if _last.get("tools") is not tools:
        _last.update(tools=tools, gone={}, keys={})
    return _last


def key(op, assignment, tool, job):
    """Everything that the path of an operation depends on, as one short text: when a new plan has the same, so is the path.
    The stock comes from the earlier operations, each with its own key. Of a later one only its place and its faces count."""
    keys, operations = remember(job)["keys"], job["plan"]["operations"]
    at = [o["id"] for o in operations].index(op["id"])
    by, tools = {a["op"]: a for a in job["tools"]["assignments"]}, {t["t"]: t for t in job["tools"]["tools"]}
    early = [(o, by.get(o["id"]), tools.get(by.get(o["id"], {}).get("t")), keys.get(o["id"])) for o in operations[:at]]
    late = [({k: v for k, v in o.items() if k != "info"}, o.get("info", {}).get("faces"), o["id"] in by) for o in operations[at + 1:]]
    rest = {k: v for k, v in job["plan"].items() if k in ("stock", "setups")}
    text = json.dumps([op, assignment, tool, early, late, rest, job["features"]], sort_keys=True, default=lambda x: x.tolist())
    keys[op["id"]] = hashlib.sha256(text.encode()).hexdigest()
    return keys[op["id"]]


class Scene:
    def __init__(self, op, assignment, tool, job):
        self.op, self.job, self.plan = op, job, job["plan"]
        self.a, self.tool = assignment, tool
        self.r = tool["dia"] / 2
        self.setup = self._setup(op)
        self.m = frames.plane_from_part(self.setup, op["plane"])
        self.features = {f["id"]: f for f in job["features"]["features"]}
        self.limit = op.get("info", {}).get("limit")
        self.lift = None                                    # see `body_lift`
        self.corners = self._stock_corners() @ self.m[:, :3].T + self.m[:, 3]
        done = [o["id"] for o in self.plan["operations"]].index(op["id"])
        cut = {a["op"] for a in job["tools"]["assignments"]}
        self.before = [o for o in self.plan["operations"][:done] if o["id"] in cut]     # refused operations cut nothing
        self.memory = remember(job)
        self.gone = self.memory["gone"]                     # op id -> (op, its plane, what it has removed)
        self.gone[op["id"]] = (op, self.m, stock.Levels())
        self.solid_top = self._solid_top()
        self.safe = max(self.corners[:, 2].max(), op["top"]) + SAFE
        self.air = max(self.solid_top, op["top"]) + AIR
        self.top = op["top"] if any(o["setup"] == op["setup"] for o in self.before) else max(op["top"], self.solid_top)
        self.bottom = op["bottom"]
        if self.bottom >= self.top:
            raise ValueError(f"operation {op['id']}: bottom {self.bottom} is not below top {self.top}")

    def _setup(self, op):
        return next(s for s in self.plan["setups"] if s["id"] == op["setup"])

    def _stock_corners(self):
        s = self.plan["stock"]
        if "min" in s:
            return np.array([[x, y, z] for x in (s["min"][0], s["max"][0]) for y in (s["min"][1], s["max"][1])
                             for z in (s["min"][2], s["max"][2])], float)
        n = 64                                              # a prism around the bar
        r, turn = s["dia"] / 2 / math.cos(math.pi / n), np.arange(n) * 2 * math.pi / n
        return np.array([[r * math.cos(t), r * math.sin(t), z] for t in turn for z in s["z"]])

    def _solid_top(self):
        """Top of the stock after the facing operations that came before in this setup."""
        top = float(self.corners[:, 2].max())
        for o in self.before:
            if o["setup"] == self.op["setup"] and o["type"] == "face_mill" and o["plane"] == self.op["plane"]:
                top = min(top, o["bottom"])
            elif (o["setup"] == self.op["setup"] and o["type"] == "face_turn" and "z_range" in o
                  and self.op["plane"]["B"] == 0):
                top = min(top, float(frames.point(self.setup["setup_from_part"], [0, 0, o["z_range"][1]])[2]))
        return top

    @cached_property
    def stock(self):
        """The material in front of this operation."""
        earlier = [self.gone[o["id"]][1:] for o in self.before if self.gone.get(o["id"], [None])[0] == o]
        outline = None if "min" in self.plan["stock"] else stock.turned_outline(self.job, self.before)
        return stock.Material(self.m, self.plan["stock"], outline, earlier)

    @cached_property
    def view(self):
        """The finished solid from the side of the tool; None when the job has no solid."""
        if self.job.get("solid") is None:
            return None
        if self.memory["mesh"] is None:
            self.memory["mesh"] = solid.triangles(self.job["solid"].shape)
        key = np.round(self.m, 9).tobytes()
        if key not in self.memory["views"]:
            self.memory["views"][key] = solid.View(self.memory["mesh"], self.m)
        return self.memory["views"][key]

    def warn(self, text):
        """Something that the operation leaves; it goes into job["warnings"] for the report."""
        self.job.setdefault("warnings", []).append(f"operation {self.op['id']}: {text}")

    @property
    def edge(self):
        """How far up from its tip the cutter can cut."""
        return self.tool.get("flute_len", math.inf)

    def cut(self, z, polygon):
        """A level is done: remember it, but only if the flutes reached the top of everything that stood there."""
        over = solid.thick(self.stock.above(z + self.edge + 0.05).intersection(polygon), 0.05) if self.edge < math.inf else polygon
        if self.edge < math.inf and over.area > 0.5:
            x, y = over.representative_point().coords[0]
            high = self.stock.height(over)
            raise ValueError(f"operation {self.op['id']}: near X{x:.1f} Y{y:.1f} of its plane material stands {high - z:.1f} mm above the tip, and the "
                             f"cutter has only {self.edge:g} mm of flutes; the operation starts too low or needs smaller steps")
        self.removed(z, polygon)

    def removed(self, z, polygon):
        """Remember that the material inside the polygon is gone down to z."""
        if not polygon.is_empty:
            self.stock.own = self.gone[self.op["id"]][2]
            self.stock.own.add(z, polygon)

    def section(self, z):
        """Outline, seen from the tool, of the stock above height z (the stock is convex)."""
        up, down = self.corners[self.corners[:, 2] > z + 1e-6], self.corners[self.corners[:, 2] <= z + 1e-6]
        if not len(up):
            return None
        pts = [up[:, :2]]
        if len(down):
            t = ((up[:, None, 2] - z) / (up[:, None, 2] - down[None, :, 2]))[..., None]
            pts.append((up[:, None, :2] + (down[None, :, :2] - up[:, None, :2]) * t).reshape(-1, 2))
        return MultiPoint(np.vstack(pts)).convex_hull

    def levels(self, bottom, top=None, step=None):
        """Heights of the depth passes, each at most depth_of_cut deep."""
        top = self.top if top is None else top
        step = step or self.a.get("depth_of_cut") or self.r
        n = max(1, math.ceil((top - bottom) / step - 1e-6))
        return [top + (bottom - top) * (k + 1) / n for k in range(n)]

    def earlier(self, kinds, fid):
        """The last operation of these kinds on this feature from the same side, with its tool."""
        for o in reversed(self.before):
            if o["type"] in kinds and fid in o["features"] and o["setup"] == self.op["setup"] and o["plane"] == self.op["plane"]:
                t = next(a["t"] for a in self.job["tools"]["assignments"] if a["op"] == o["id"])
                return o, next(t_ for t_ in self.job["tools"]["tools"] if t_["t"] == t)
        return None, None

    def holes(self):
        """Centres of all holes of the operation, nearest neighbour first."""
        todo = [complex(*frames.point(self.m, p)[:2]) for p in self.op.get("info", {}).get("at", [])]
        for f in self.op["features"] if not todo else []:
            f = self.features[f]
            if "at" not in f:
                raise ValueError(f"operation {self.op['id']}: neither the plan nor {f['id']} says where the hole is")
            if "dir" in f and frames.vector(self.m, f["dir"])[2] ** 2 < 0.99999:
                raise ValueError(f"operation {self.op['id']}: {f['id']} is not parallel to the tool")
            todo += [complex(*frames.point(self.m, p)[:2]) for p in f["at"]]
        out = [todo.pop(min(range(len(todo)), key=lambda i: (round(todo[i].real, 6), todo[i].imag)))]
        while todo:
            out.append(todo.pop(min(range(len(todo)), key=lambda i: abs(todo[i] - out[-1]))))
        return out

    def contours(self, outside):
        """Per copy of every feature: (feature id, Boundary), with the region to be cut on the left of the curves."""
        out = []
        for fid in self.op["features"]:
            f = self.features[fid]
            if "contour" not in f:
                raise ValueError(f"operation {self.op['id']}: {fid} has no contour")
            if not f["contour"]["closed"]:
                raise NotImplementedError(f"operation {self.op['id']}: {fid} has an open contour, not supported yet")
            view = frames.vector(self.m, f.get("dir", [0, 0, -1]))[2]
            if abs(view) < 0.99999:
                raise ValueError(f"operation {self.op['id']}: {fid} is not square to the tool")
            loops = [curves.oriented(self.loop(f["contour"]["segments"], view > 0), not outside)]
            if not outside:
                loops += [curves.oriented(self.loop(i, view > 0), False) for i in f["contour"].get("islands", [])]
            at = [complex(*frames.point(self.m, p)[:2]) for p in f.get("at", [[0, 0, 0]])]
            for p in at:
                d = p - at[0]
                out.append((fid, curves.Boundary([[Seg(s.a + d, s.b + d, None if s.c is None else s.c + d, s.ccw)
                                                   for s in loop] for loop in loops])))
        return out

    def loop(self, segments, mirrored):
        """`ccw` is given as seen from the feature's own side; from the other side it is reversed."""
        def xy(p):
            return complex(*frames.point(self.m, p)[:2])
        loop = []
        for s in segments:
            if s["kind"] == "line":
                loop.append(Seg(xy(s["from"]), xy(s["to"])))
                continue
            arc = Seg(xy(s["from"]), xy(s["to"]), xy(s["centre"]), bool(s["ccw"] != mirrored))
            loop += [arc] if abs(arc.sweep) < 3.2 else [arc.part(0, 0.5), arc.part(0.5, 1)]
        return [s for s in loop if s.length > 1e-5]

    def check_nothing_stands_above(self, z, inside=None):
        """Facing, or clearing around a boss, would cut into parts that are higher. Only checked in square planes."""
        if np.abs(self.m[:, :3]).max(axis=1).min() < 0.99999:
            return
        for face in self.job["part"].get("faces", []):
            lo, hi = np.sort([frames.point(self.m, p) for p in face["box"]], axis=0)
            if hi[2] > z + 0.01 and (inside is None or (lo[:2] < np.array(inside[:2]) - 0.01).any()
                                     or (hi[:2] > np.array(inside[2:]) + 0.01).any()):
                raise NotImplementedError(f"operation {self.op['id']}: face {face['id']} stands above the floor being cut")

    @cached_property
    def grip(self):
        """(row, height, hang): row gives the height over the setup's holding of a plane point; the cutter's point must stay
        `hang` above the gripped zone, so that its low side, shank and holder do too."""
        row = frames.invert(frames.plane_from_setup(self.op["plane"]))[2]
        top = max(frames.point(self.setup["setup_from_part"], [0, 0, z])[2] for z in self.setup["holding"]["z"])
        lean, up, t = math.hypot(row[0], row[1]), max(0.0, row[2]), self.tool
        reach = t.get("info", {}).get("reach", t.get("flute_len", 0))
        hang = max(self.r * lean, t.get("shank_dia", 0) / 2 * lean - up * reach,
                   t.get("holder_dia", 0) / 2 * lean - up * t.get("stickout", 0))
        return row, top, hang

    def check_holding(self, moves):
        """No part of the tool in the gripped zone."""
        (row, top, hang), last = self.grip, None
        if row[2] < -1e-9:
            raise ValueError(f"operation {self.op['id']}: the tool would come from below; use the other setup")
        for m in moves:
            pts = [m["p"]] if "p" in m else [[*xy, m["bottom"]] for xy in m["at"]]
            if m["rec"] == "arc":
                a, b, c = (complex(*q[:2]) for q in (last, m["p"], m["centre"]))
                low_z = min(last[2], m["p"][2])
                pts += [[q.real, q.imag, low_z] for q in Seg(a, b, c, m["ccw"]).samples()]
            last = pts[0]
            low = min(float(row[:3] @ p + row[3]) for p in pts) - hang
            if low < top - 1e-6:
                lo, hi = sorted(self.setup["holding"]["z"])
                raise ValueError(f"operation {self.op['id']} ({self.op['name']}): the tool would enter the holding zone "
                                 f"Z{lo:g}..{hi:g} (part frame) by {top - low:.3f} mm")


def _bodies(t, r, slim=False):
    """(name, height above the tip, radius, how close to a wall is too close) of what stands above the edges of a tool; those
    that are narrower than the cutter only if `slim`: they follow in its way."""
    edge = t.get("width") if t["kind"] == "t_slot_cutter" else t.get("flute_len", math.inf)
    reach, stick = max(edge, t.get("info", {}).get("reach", 0)), t.get("stickout", math.inf)
    neck = t.get("neck_dia", t.get("shank_dia", 0) if t["kind"] in ("t_slot_cutter", "dovetail_cutter") else 0)
    bodies = [("shank", edge, reach, neck / 2, 0.0), ("shank", reach, stick, t.get("shank_dia", 0) / 2, RUB),
              ("holder", stick, math.inf, t.get("holder_dia", 0) / 2, 0.0)]
    return [(name, h, wide, rub) for name, h, end, wide, rub in bodies
            if h < end and wide and (name == "holder" or slim or wide + rub > r + 1e-6)]


def _hit(s, z, lines, h, wide, rub):
    """A point of the material that a part of the tool h above the tip would go into along the lines, or None."""
    if z + h >= s.stock.top - NEAR:
        return None
    there = s.stock.above(z + h + NEAR)
    if s.view is not None:
        there = there.union(s.view.shadow(z + h + NEAR))
    there = solid.thick(there, NEAR / 2)
    if there.is_empty:
        return None
    gap = shapely.distance(there, lines)
    k = int(gap.argmin())
    return shapely.shortest_line(there, lines[k]).coords[0] if gap[k] < wide + rub - NEAR else None


def between(p, q):
    """The ways a rapid may take from p to q: straight, or both axes at one rate and then the longer one alone."""
    (x, y), (u, v) = p[:2], q[:2]
    d = min(abs(u - x), abs(v - y))
    return [LineString([(x, y), (u, v)]), LineString([(x, y), (x + math.copysign(d, u - x), y + math.copysign(d, v - y)), (u, v)])]


def way_is_free(s, p, q, z):
    """May the tool, with its shank and holder, go across from p to q with its tip at z?"""
    return all(_hit(s, z, between(p, q), h, wide, rub) is None for _, h, wide, rub in _bodies(s.tool, s.r))


def body_in_material(s, moves):
    """What of the tool above its edges would run into the part or the stock beside the cut: a sentence, or None."""
    ways, last = {}, None                                           # height of the tool's point -> where it goes at that height

    def add(z, *lines):
        ways.setdefault(math.floor(z * 20) / 20, []).extend(lines)
    for m in moves:
        if m["rec"] == "cycle":                                     # down at every hole, and across between them
            add(m["bottom"], *(Point(p) for p in m["at"]))
            for p, q in zip(m["at"], m["at"][1:]):
                add(m["clear"], *between(p, q))
            last = [*m["at"][-1], m["clear"]]
            continue
        p = m["p"]
        a = p if last is None else last
        way = [a[:2], p[:2]]
        if m["rec"] == "arc":
            g = Seg(complex(*a[:2]), complex(*p[:2]), complex(*m["centre"][:2]), m["ccw"]).samples(0.3)
            way = list(zip(g.real, g.imag))
        add(min(a[2], p[2]), LineString(way) if tuple(way[0]) != tuple(way[-1]) else Point(way[0]))
        last = p
    # levels are checked one by one in `cut`; the other operations must find free what stands higher than the flutes reach
    for name, h, wide, rub in _bodies(s.tool, s.r, slim=not s.stock.own):
        bands = {}
        for z in sorted(z for z in ways if z + h < s.stock.top - NEAR):
            bands.setdefault(math.floor(z), []).append(z)
        for band in bands.values():                                 # all at the lowest height first: that hits at least as much
            if _hit(s, band[0], [w for z in band for w in ways[z]], h, wide, rub) is None:
                continue
            for z in band:
                at = _hit(s, z, ways[z], h, wide, rub)
                if at:
                    return (f"the {name} ({2 * wide:g} mm wide, {h:g} mm above the tip) would run into material near X{at[0]:.1f} Y{at[1]:.1f} "
                            f"of its plane at height {z:.2f}")
    return None


def body_lift(s, step=0.5):
    """A function that gives for points of the plane the lowest height of the tip at which shank and holder are free there."""
    bans = []
    for _, h, wide, rub in _bodies(s.tool, s.r, slim=True):
        up = []
        for k in range(math.ceil((s.stock.top - h - s.bottom) / step) - 1, -1, -1):      # falling, as the stock likes to be asked
            z = s.bottom + k * step
            there = s.stock.above(z + h).union(s.view.shadow(z + h))
            if not there.is_empty:
                ban = there.buffer(wide + rub + NEAR)
                shapely.prepare(ban)
                up.insert(0, (z + step, ban))
        bans.append(up)

    def lift(q):
        out = np.full(np.shape(q), -math.inf)
        for up in bans:
            inside = np.arange(len(q))
            for z, ban in up:                                       # what is free at one height is free at all above
                inside = inside[shapely.intersects_xy(ban, q.real[inside], q.imag[inside])]
                if not len(inside):
                    break
                out[inside] = np.maximum(out[inside], z)
        return out
    return lift


def _round(p, z):
    return [round(float(v), 4) + 0.0 for v in (p.real, p.imag, z)]


class Path:
    """Collects the move records; drops moves of no length."""

    def __init__(self, scene):
        self.s, self.moves, self.p, self.z = scene, [], None, None
        self.feed = scene.a["feed"]
        self.plunge = scene.a.get("plunge_feed", self.feed / 3)

    def at(self, p, z):
        """Where a cycle has left the tool."""
        self._last, self.p, self.z = None, p, z

    def _add(self, rec, p, z, **more):
        new = _round(p, z)
        if not self.moves or new != self._last:
            self.moves.append({"rec": rec, "p": new, **more})
        self._last, self.p, self.z = new, complex(p), float(z)

    def rapid(self, p=None, z=None):
        self._add("rapid", self.p if p is None else p, self.z if z is None else z)

    def line(self, p=None, z=None, f=None):
        self._add("line", self.p if p is None else p, self.z if z is None else z, f=f or self.feed)

    def seg(self, s, z=None, f=None):
        z = self.z if z is None else z
        if s.c is None:
            return self.line(s.b, z, f)
        if abs(s.sweep) > 3.2:                              # never a full circle in one record
            mid = (self.z + z) / 2
            self.seg(s.part(0, 0.5), mid, f)
            return self.seg(s.part(0.5, 1), z, f)
        if s.radius < SPECK or abs(s.b - s.a) < SPECK / 4:      # G-code has 3 decimals: too few for an arc as small as that
            n, z0 = max(1, math.ceil(abs(s.sweep) / 0.8)) if s.radius > SPECK / 4 else 1, self.z
            for k in range(1, n + 1):
                self.line(complex(s.at(k / n)) if k < n else s.b, z0 + (z - z0) * k / n, f)
            return None
        self._add("arc", s.b, z, f=f or self.feed, axis="z", ccw=s.ccw,
                  centre=_round(s.c, z))

    def loop(self, loop):
        for s in loop:
            self.seg(s)

    def over(self, p):
        """To a point above p that is clear of all material."""
        if self.p is None:
            return self.rapid(p, self.s.safe)
        self.rapid(z=self.s.air)
        self.rapid(p)

    def down(self, p, z, clear):
        """Above p, then down to z: at rapid as far as `clear`, the height known to be free there."""
        self.over(p)
        self.rapid(z=min(self.s.air, max(z, clear)))
        self.line(z=z, f=self.plunge)

    def end(self):
        self.rapid(z=self.s.safe)
        return self.moves
