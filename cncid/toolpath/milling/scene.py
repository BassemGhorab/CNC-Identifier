"""What one operation sees in its PLANE frame: stock, holding zone, the work done before it, and the features to cut."""
import math
from functools import cached_property

import numpy as np
from shapely.geometry import MultiPoint

from ...contracts import frames
from . import curves, solid, stock
from .curves import Seg

SAFE = 10.0     # height of the first and the last point above all stock
AIR = 2.0       # gap to solid material at rapid


_last = {}


def _remember(job):
    """What the operations of one part have in common: the mesh of the solid, and what each of them has removed. Only the
    last part is kept; it is known by its tools and solid, which are the same objects in every call."""
    same = (job["tools"], job.get("solid"))
    if not _last or any(a is not b for a, b in zip(_last["same"], same)):
        _last.clear()
        _last.update(same=same, gone={}, mesh=None, views={})
    return _last


class Scene:
    def __init__(self, op, assignment, tool, job):
        self.op, self.job, self.plan = op, job, job["plan"]
        self.a, self.tool = assignment, tool
        self.r = tool["dia"] / 2
        self.setup = self._setup(op)
        self.m = frames.plane_from_part(self.setup, op["plane"])
        self.features = {f["id"]: f for f in job["features"]["features"]}
        self.limit = op.get("info", {}).get("limit")
        self.corners = self._stock_corners() @ self.m[:, :3].T + self.m[:, 3]
        done = [o["id"] for o in self.plan["operations"]].index(op["id"])
        cut = {a["op"] for a in job["tools"]["assignments"]}
        self.before = [o for o in self.plan["operations"][:done] if o["id"] in cut]     # refused operations cut nothing
        self.memory = _remember(job)
        self.gone = self.memory["gone"]                     # op id -> (op, its plane, what it has removed)
        self.gone[op["id"]] = (op, self.m, [])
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

    def removed(self, z, polygon):
        """Remember that the material inside the polygon is gone down to z."""
        levels = self.gone[self.op["id"]][2]
        if polygon.is_empty:
            return
        if levels and levels[-1][0] > z and levels[-1][1].symmetric_difference(polygon).area < 1e-3:
            levels.pop()
        levels.append((z, polygon))
        self.stock.own = levels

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

    def earlier(self, kind, fid):
        """The last operation of this kind on this feature from the same side, with its tool."""
        for o in reversed(self.before):
            if o["type"] == kind and fid in o["features"] and o["setup"] == self.op["setup"] and o["plane"] == self.op["plane"]:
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
