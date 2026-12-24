"""What one operation sees in its PLANE frame: stock, holding zone, the work done before it, and the features to cut."""
import math

import numpy as np
from shapely.geometry import MultiPoint

from ...contracts import frames
from . import curves
from .curves import Seg

SAFE = 10.0     # height of the first and the last point above all stock
AIR = 2.0       # gap to solid material at rapid


class Scene:
    def __init__(self, op, assignment, tool, job):
        self.op, self.job, self.plan = op, job, job["plan"]
        self.a, self.tool = assignment, tool
        self.r = tool["dia"] / 2
        self.setup = self._setup(op)
        self.m = frames.plane_from_part(self.setup, op["plane"])
        self.features = {f["id"]: f for f in job["features"]["features"]}
        self.corners = self._stock_corners() @ self.m[:, :3].T + self.m[:, 3]
        done = [o["id"] for o in self.plan["operations"]].index(op["id"])
        cut = {a["op"] for a in job["tools"]["assignments"]}
        self.before = [o for o in self.plan["operations"][:done] if o["id"] in cut]     # refused operations cut nothing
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
        todo = []
        for f in self.op["features"]:
            f = self.features[f]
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
            loops = [curves.oriented(self._loop(f["contour"]["segments"], view > 0), not outside)]
            if not outside:
                loops += [curves.oriented(self._loop(i, view > 0), False) for i in f["contour"].get("islands", [])]
            at = [complex(*frames.point(self.m, p)[:2]) for p in f.get("at", [[0, 0, 0]])]
            for p in at:
                d = p - at[0]
                out.append((fid, curves.Boundary([[Seg(s.a + d, s.b + d, None if s.c is None else s.c + d, s.ccw)
                                                   for s in loop] for loop in loops])))
        return out

    def _loop(self, segments, mirrored):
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

    def check_holding(self, moves):
        """No tool in the gripped zone: the tool is a cylinder from its point upwards."""
        lo, hi = sorted(self.setup["holding"]["z"])
        row = frames.invert(self.m)[2]
        reach = self.r * math.hypot(row[0], row[1])
        last = None
        for m in moves:
            pts = [m["p"]] if "p" in m else [[*xy, m["bottom"]] for xy in m["at"]]
            if m["rec"] == "arc":
                a, b, c = (complex(*q[:2]) for q in (last, m["p"], m["centre"]))
                low_z = min(last[2], m["p"][2])
                pts += [[q.real, q.imag, low_z] for q in Seg(a, b, c, m["ccw"]).samples()]
            last = pts[0]
            for p in pts:
                z = float(row[:3] @ p + row[3])
                low = z - reach if row[2] > -1e-9 else -math.inf
                high = z + reach if row[2] < 1e-9 else math.inf
                if low < hi - 1e-6 and high > lo + 1e-6:
                    raise ValueError(f"operation {self.op['id']} ({self.op['name']}): the tool would enter the holding zone "
                                     f"Z{lo:g}..{hi:g} (part frame); it reaches Z{low if row[2] > -1e-9 else high:.3f}")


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
