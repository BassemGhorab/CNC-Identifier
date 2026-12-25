"""Everything that a rotating tool cuts, square to the part, from its side or tilted. Used for milled and for turned parts.

A feature becomes one or more Cuts in the plane of its own direction. `Cut.low` is what the grip has to respect: the height
in the SETUP frame below which the jaws must stay, for the point of the tool as well as for its holder beside the part.
"""
import math
import re
from dataclasses import dataclass, field, replace

import numpy as np
import shapely

from ..contracts import frames
from .common import EPS, Failures, end_of, SIZES, num, tip

RULE = SIZES["milling"]
AREA = ("step", "slot", "pocket", "keyway", "boss", "flat", "angled_face", "outer_profile", "flat_face")
# order of work within a setup
FACE, BODY, AREA_ROUGH, AREA_FINISH, POCKET, HOLE, EDGE = range(7)


class Refuse(Exception):
    """This feature cannot be planned, and why."""


@dataclass
class Cut:
    rank: int
    kind: str
    name: str
    features: list
    plane: dict
    top: float
    bottom: float
    low: float
    more: dict = field(default_factory=dict)


def axial(f):
    return abs(f.get("dir", [0, 0, 0])[2]) > 0.9999


def is_closed(f):
    return f["type"] in ("pocket", "keyway", "slot") and f.get("closed", False) and f.get("contour", {}).get("closed", False)


def thread(f):
    """(name, diameter, pitch) from a hint such as 'M6 tap drill', or None."""
    hit = re.search(r"\bM(\d+(?:\.\d+)?)(?:\s*x\s*(\d+(?:\.\d+)?))?", f.get("thread_hint", ""))
    if not hit:
        return None
    dia = float(hit[1])
    pitch = float(hit[2]) if hit[2] else SIZES["thread_pitch"].get(dia)
    return (hit[0].replace(" ", "").upper(), dia, pitch) if pitch else None


def narrowest(fs):
    """The smallest gap between bosses that are cleared together, or None."""
    shapes = [shapely.Polygon(_trace(c, f["dir"])[:, :2] + (0 if "contours" in f.get("info", {}) else np.subtract(at, f["at"][0])[:2]))
              for f in fs if f["type"] == "boss" and axial(f) and f.get("contour", {}).get("closed")
              for at, c in zip(f["at"], f.get("info", {}).get("contours") or [f["contour"]] * len(f["at"]))]
    gaps = [a.distance(b) for i, a in enumerate(shapes) for b in shapes[i + 1:]]
    return num(min(gaps)) if gaps else None


def remains(cuts, fs, ring=None):
    """The same area cuts once more for a cutter that fits between the bosses; it finds only what the first one left."""
    gap = min((g for g in (narrowest(fs), ring) if g), default=None)
    if gap is None or not 2.6 < gap < RULE["wide_gap"]:
        return []
    return [(n, replace(c, name=c.name.replace("AREA", "AREA_REST"), rank=c.rank + 0.1, more={**c.more, "info": {**c.more.get("info", {}), "gap": gap}}))
            for n, c in cuts]


def channel(f, faces):
    """(width of a cutter, highest z, lowest z) of the slots in an outline that the cutters for an outline do not get into, or None."""
    if not f.get("contour", {}).get("closed"):
        return None
    shape = shapely.Polygon(_trace(f["contour"], f["dir"])[:, :2]).buffer(0)
    air = shape.buffer(30).difference(shape)
    missed = lambda d: air.difference(air.buffer(-d / 2 + 0.01).buffer(d / 2))       # noqa: E731
    width, zs = None, []
    for spot in getattr(g := missed(RULE["outline_cutter"]), "geoms", [g]):
        if spot.area > 0.3 * RULE["outline_cutter"] ** 2:       # more than a corner that keeps the cutter's radius
            fits = next((d for d in (8, 6, 5, 4, 3) if missed(d).intersection(spot).area < 0.3 * d * d), None)
            if fits:
                width = min(width or fits, fits)
                zs += [z for g in faces if g["id"] in f["faces"] for z in (g["box"][0][2], g["box"][1][2])
                       if spot.buffer(1).contains(shapely.box(*g["box"][0][:2], *g["box"][1][:2]))]
    return (width + 0.7, max(zs), min(zs)) if zs else None


def hollow(f):
    """The smallest radius of the inner corners that an outline has, or None."""
    if not f.get("contour", {}).get("closed"):
        return None
    shape = shapely.Polygon(_trace(f["contour"], f["dir"])[:, :2]).buffer(0)
    out = []
    for s in f["contour"]["segments"]:
        if s["kind"] == "arc":
            a, b, c = (np.array(s[k][:2], float) for k in ("from", "to", "centre"))
            middle = _trace({"segments": [s]}, f["dir"])[8, :2]
            if not shape.contains(shapely.Point(middle + 0.05 * (c - middle) / np.linalg.norm(c - middle))):
                out.append(float(np.linalg.norm(a - c)))
    return min(out, default=None)


def upright(f, faces):
    """Is this a smooth wall that stands along the tool? No tool sees it as a surface; it is cut like any other wall."""
    if f["type"] not in ("freeform_surface", "fillet") or "dir" not in f or len(f.get("info", {}).get("dirs", [])) > 1:
        return False
    along = [abs(np.dot(g.get("axis") or g.get("normal") or [0, 0, 0], f["dir"])) if g["surface"] in ("cylinder", "plane") else None
             for g in faces if g["id"] in f["faces"]]
    kinds = [g["surface"] for g in faces if g["id"] in f["faces"]]
    return "cylinder" in kinds and all(a is not None and (a > 0.9999 if k == "cylinder" else a < 1e-4) for k, a in zip(kinds, along))


def along_outline(f, faces):
    """Is this seen from the side, but all its faces stand upright? Then it is a notch in the outline, which a cutter from the end makes.

    Not if its corners are sharp: only a cutter from the side gets into those."""
    own = [g for g in faces if g["id"] in f["faces"]]
    return f["type"] in ("slot", "step", "pocket") and not axial(f) and not f.get("closed") and f.get("floor_r", 0) >= RULE["least_hollow"] and all(
        g["surface"] == "cylinder" and abs(g["axis"][2]) > 0.9999 or g["surface"] == "plane" and abs(g["normal"][2]) < 1e-4 for g in own)


def as_wall(f, faces):
    boxes = [g["box"] for g in faces if g["id"] in f["faces"]]
    middle = [(min(b[0][i] for b in boxes) + max(b[1][i] for b in boxes)) / 2 for i in range(3)]
    own = [g for g in faces if g["id"] in f["faces"]]
    outer = all(g["surface"] == "cylinder" and g.get("outward") for g in own)       # what lies before it is waste to the edge of the stock
    way = np.subtract(middle, own[0]["origin"]) if outer else np.zeros(3)
    way = way - (way @ np.array(f["dir"])) * np.array(f["dir"])
    size = np.linalg.norm(way)
    return {"id": f["id"], "type": "angled_face", "faces": f["faces"], "normal": (way / size).tolist() if outer and size > 0.1 else [0, 0, 0],
            "dir": f["dir"], "at": [middle], "info": {"wall": True, **({"outer": True} if outer and size > 0.1 else {})}}


def _trace(contour, direction):
    """Points along a contour in their order, arcs included. Arcs are counter-clockwise as seen by the tool."""
    out, axis = [], -np.asarray(direction, float)
    for s in contour["segments"]:
        a, b = np.array(s["from"], float), np.array(s["to"], float)
        out.append(a)
        if s["kind"] == "arc":
            c = np.array(s["centre"], float)
            u, sign = a - c, 1 if s.get("ccw", True) else -1
            v = np.cross(axis, u) * sign
            sweep = math.atan2((b - c) @ v, (b - c) @ u) % math.tau or math.tau
            out += [c + u * math.cos(t) + v * math.sin(t) for t in np.linspace(0, sweep, 17)[1:-1]]
        out.append(b)
    return np.array(out)


class Live:
    def __init__(self, part, features, side, margin, tap=False, free=math.inf, failed=Failures(), cleared=None):
        """margin: how far a cleared area may reach past its edges. free: depth to which setup 1 has cut the outside."""
        self.part, self.side, self.margin, self.tap, self.free = part, side, margin, tap, free
        self.failed, self.cleared = failed, free if cleared is None else cleared     # so deep the outside is really finished in setup 1
        self.length, self.fs = side.length, {f["id"]: f for f in features["features"]}
        self.box = np.array([part["envelope"]["min"], part["envelope"]["max"]], float)
        self.round = part["envelope"].get("radius") if part["envelope"]["kind"] == "cylinder" else None

    # ---- where a feature can be cut

    def tilt(self, n, d):
        """Height of a direction in a setup: -1 straight down, 0 from the side."""
        return float(frames.vector(self.side.matrix[n], d)[2])

    def depths(self, f):
        """(start, end) of an axial feature below the end face that it opens to, and the setup that sees that face."""
        n = 1 if self.tilt(1, f["dir"]) < 0 else 2
        start = -float(frames.point(self.side.matrix[n], f["at"][0])[2])
        return n, start, start + f.get("depth", 0)

    def front(self, n):
        return self.side.matrix[n][2][2] > 0

    def options(self, f):
        """Setups in which this feature can be cut, the best one first; one that has failed before comes last."""
        return sorted(self._options(f), key=lambda n: self.failed(None, f["id"], self.front(n)))

    def _options(self, f):
        if not axial(f):
            zs = [self.side.z(p[2]) for i in range(len(f["at"])) for p in self.region(f, i)]
            ok = {1: min(zs) > -self.free - EPS, 2: True}
            inside = "dir" in f and self.opened(f["at"][0], f["dir"])
            if inside and not (f.get("through") and f["type"] == "hole"):
                ok[3 - inside] = False
            ways = self.directions(f)
            return [n for n in (1, 2) if ok[n] and all(self.tilt(n, d) < 1e-6 for d in ways)]
        n, start, end = self.depths(f)
        if not f.get("through") or end < self.length - EPS or not (f["type"] == "hole" or is_closed(f)):
            return [n]
        # through: from either end, but not from the floor of something deep if the other end is flush
        near = f["type"] != "hole" or start <= RULE["deep_mouth"] * f.get("dia", 0) + EPS
        return [1, 2] if near and (n == 1 or start < EPS) else [n, 3 - n] if near else [3 - n, n]

    def opened(self, at, d):
        """The setup that clears the room inside the part from which a tool along d comes to this point, or None if it comes from outside."""
        at, d = np.array(at, float), np.array(d, float)
        if abs(d[2]) > 0.9999 or self._depth_from_outside(at, d) < 1:
            return None
        p, boxes = at - 0.5 * d, {g["id"]: g["box"] for g in self.part["faces"]}
        for f in self.fs.values():
            if f["type"] in ("pocket", "slot", "step") and "depth" in f and axial(f) and not f.get("through"):
                lo, hi = np.min([boxes[i][0] for i in f["faces"]], 0), np.max([boxes[i][1] for i in f["faces"]], 0)
                if (lo - 0.1 < p).all() and (p < hi + 0.1).all():
                    return 1 if self.tilt(1, f["dir"]) < 0 else 2
        for f in self.fs.values():                              # above a level that does not reach from end to end
            if f["type"] == "flat_face" and abs(f.get("normal", [0, 0, 0])[2]) > 0.9999 and not end_of(f, self.length) and "at" in f:
                lo, hi, up = np.min([boxes[i][0] for i in f["faces"]], 0), np.max([boxes[i][1] for i in f["faces"]], 0), f["normal"][2]
                if (lo[:2] - 0.1 < p[:2]).all() and (p[:2] < hi[:2] + 0.1).all() and (p[2] - f["at"][0][2]) * up > 0.1:
                    return 1 if self.tilt(1, [0, 0, -up]) < 0 else 2
        return None

    def directions(self, f):
        return [np.multiply(n, -1.0) for n in f["info"]["normals"]] if f["type"] == "flat" and "normals" in f.get("info", {}) else [
            np.array(f["dir"], float)]

    def view(self, n, d):
        """(plane, function part point -> plane point)"""
        plane = frames.plane_for(frames.vector(self.side.matrix[n], d))
        m = frames.compose(frames.plane_from_setup(plane), self.side.matrix[n])
        return plane, lambda p: frames.point(m, p)

    def region(self, f, i=0):
        """Part points around the i-th copy of a feature, at its mouth."""
        at = np.array(f["at"][i], float)
        if f["type"] == "flat":
            out = np.array(f["info"]["normals"][i] if "normals" in f.get("info", {}) else np.multiply(f["dir"], -1), float)
            across = np.cross([0, 0, 1.0], out) * f["width"] / 2
            return np.array([[*(at + s * across)[:2], z] for s in (-1, 1) for z in f["z"]])
        contour = (f.get("info", {}).get("contours") or [f.get("contour")])[i if "contours" in f.get("info", {}) else 0]
        if contour and (contour["closed"] or "size" not in f):
            moved = at - np.array(f["at"][0]) if "contours" not in f.get("info", {}) else 0
            return _trace(contour, f["dir"]) + moved
        size = f.get("size") or [f.get("dia") or max(f.get("length", 0), f.get("width", 0))] * 2
        m = frames.plane_from_setup(frames.plane_for(f["dir"]))[:, :3]
        return np.array([at + (x * size[0] * m[0] + y * size[1] * m[1]) / 2 for x in (-1, 1) for y in (-1, 1)])

    def _side_low(self, n, plane, points, reach):
        """The jaws' limit for a tilted tool above these points, whose axis stays within `reach` of their middle."""
        z = [frames.point(self.side.matrix[n], p)[2] for p in points]
        return (min(z) + max(z)) / 2 - reach * math.sin(math.radians(plane["B"]))

    # ---- holes

    def hole(self, f, n):
        """[(setup, Cut)] of a hole drilled in setup n; its counterbore and countersink are cut from its own side."""
        if any(k not in f for k in ("at", "depth", "dia", "dir")):
            raise Refuse("The size or position of this hole is missing.")
        d, at, depth, dia = np.array(f["dir"], float), np.array(f["at"], float), f["depth"], f["dia"]
        if np.ptp(at @ d) > EPS:
            raise Refuse("Its copies start at different heights; not planned yet.")
        parent = self.fs.get(f.get("parent"), {})
        start = parent["depth"] if parent.get("type") == "hole" and parent["depth"] < depth else 0
        backwards = self.tilt(n, d) > 0.999
        if f.get("through") and not axial(f) and self.tilt(n, -d) < 1e-6:       # from the end that is nearer to the outside
            here, there = self._depth_from_outside(at[0], d), self._depth_from_outside(at[0] + depth * d, -d)
            backwards = (there < here - EPS) != self.failed(("drill", "bore_mill"), f["id"], self.front(n))
        if backwards:
            at, d, start = at + depth * d, -d, 0
        plane, view = self.view(n, d)
        mouth, end = view(at[0])[2], at[0] + depth * d
        over = 0 if not f.get("through") else RULE["overcut"] if backwards or self._outside(end) else RULE["break_in"]
        t = thread(f) if self.tap else None
        if t and over == RULE["overcut"]:
            over += 3 * t[2]                                    # room for the lead of the tap
        top, bottom = mouth - start, mouth - depth - over
        milled = dia > RULE["max_drill"] and "tip" not in f
        point = tip(dia, f.get("tip", 118))
        base = {0: "AXIAL", 90: "RADIAL" if self.round else "SIDE"}.get(round(plane["B"]), "TILTED")

        def cut(kind, name, top, bottom, dia, point=0, rank=HOLE, setup=n, view=view, plane=plane, at=at, d=d, **more):
            if plane["B"] < 1e-6:
                low = bottom - point - RULE["drill_clearance" if point else "cutter_clearance"]
            else:
                lift = math.sin(math.radians(plane["B"]))
                deepest = at + (view(at[0])[2] - bottom + point) * d
                swing = max(0, dia / 2 - RULE["swing"]) if kind == "bore_mill" else 0       # the tool runs round inside the bore
                low = min(self._side_low(setup, plane, [p], RULE["side_clearance"] + swing) for p in at)
                low = min(low, *(frames.point(self.side.matrix[setup], p)[2] - dia / 2 * lift - RULE["cutter_clearance"] for p in deepest))
            return setup, Cut(rank, kind, name, [f["id"]], plane, top, bottom, low, {"dia": num(dia), **more})

        flat = "tip" not in f and not f.get("through")          # a drill would leave its cone in the floor
        lost = self.failed(("drill",), f["id"], self.front(n), pilot=None)
        other = next((m for m in (n, 3 - n) if self.tilt(m, -d) < 1e-6), None)      # the setup that sees the far end
        if f.get("through") and other and not milled and not t and start == 0 and over == RULE["overcut"] and (
                depth > RULE["deep_hole"] * dia or lost) and not self.failed(("drill",), f["id"], None, half=True):
            half, far = depth / 2 + RULE["halves_meet"], at + depth * d
            back_plane, back_view = self.view(other, -d)
            back = back_view(far[0])[2]
            out = [cut("drill", f"{base}_DRILLING", top, mouth - half, dia, point, info={"half": True}),
                   cut("drill", f"{base}_DRILLING", back, back - half, dia, point, setup=other, view=back_view, plane=back_plane, at=far, d=-d,
                       info={"half": True, "at": far.round(6).tolist()})]
            return [*out, *self.rims(f, n, backwards, cut)]
        milled = milled or lost and dia >= RULE["least_milled"]
        if milled or flat:
            pilot = min(SIZES["turning"]["max_pilot"], math.floor(dia - 2) if dia > 6 else math.floor(num(10 * (dia - 1))) / 10)
            deep = bottom + (tip(pilot) + RULE["leave"]["wall"] if flat else 0)
            out = [cut("drill", "PILOT_DRILLING", top, deep, pilot, tip(pilot), info={"pilot": True})] if pilot >= 1 and top - deep > 1 else []
            out.append(cut("bore_mill", "BORE_MILL", top, bottom, dia, **({"info": {"floor_r": f["floor_r"]}} if flat and f.get("floor_r") else {})))
        else:
            out = [cut("drill", f"{base}_DRILLING", top, bottom, dia, point)]
        if t:
            deep = bottom if f.get("through") else mouth - depth + t[2]
            out.append(cut("tap", f"TAP_{t[0]}".replace(".", "_"), top, deep, t[1], info={"pitch": t[2], "thread_dia": t[1]}))
        return [*out, *self.rims(f, n, backwards, cut)]

    def rims(self, f, n, backwards, cut):
        """Counterbore and countersinks of a hole, each from its own side. `cut`: see hole()."""
        out, dia = [], f["dia"]

        def cone(mouth, c, dia=dia):
            angle = c.get("csink_angle", 90)                    # the cutter, flat at its point, goes on into the hole
            return mouth - tip(c["csink_dia"] - dia, angle), c["csink_dia"], {"angle": angle, "hole_dia": dia}, max(0, tip(min(dia - 1.5, RULE["cone"]), angle))

        if f.get("cbore_depth") or f.get("csink_dia"):
            every, d = np.array(f["at"], float), np.array(f["dir"], float)
            for own, at in self._by_setup(every, d, n):
                own_plane, own_view = self.view(own, d)
                mouth, here = own_view(at[0])[2], dict(setup=own, view=own_view, plane=own_plane, at=at, d=d)
                some = {"at": at.round(6).tolist()} if len(at) < len(every) else {}
                if f.get("cbore_depth"):
                    out.append(cut("bore_mill", "COUNTERBORE", mouth, mouth - f["cbore_depth"], f["cbore_dia"], **here, **({"info": some} if some else {})))
                if f.get("csink_dia"):
                    stepped = f.get("cbore_depth") and f["cbore_dia"]     # it breaks the edge of the counterbore, or lies on its floor
                    outer = stepped and f["csink_dia"] > stepped
                    sink = num(mouth - f["cbore_depth"]) if stepped and not outer else mouth
                    deep, wide, more, point = cone(sink, f, stepped if outer else dia)
                    out.append(cut("chamfer_mill", "COUNTERSINK", sink, deep, wide, point, info={**more, **some}, **here))
        far = f.get("info", {}).get("back")                     # a countersink where the hole comes out
        for far in [*([far] if far else []), *f.get("info", {}).get("sinks", [])]:
            every, d = np.array(far["at"], float), np.array(far["dir"], float)
            for own, at in self._by_setup(every, d, n):
                plane, view = self.view(own, d)
                mouth = view(at[0])[2]
                deep, wide, more, point = cone(mouth, far, far.get("dia", dia))
                out.append(cut("chamfer_mill", "COUNTERSINK", mouth, deep, wide, point, setup=own, view=view, plane=plane, at=at, d=d,
                               info={**more, "at": at.round(6).tolist()}))
        return out

    def _by_setup(self, at, d, n):
        """[(setup, copies)]: each copy in the setup that clears the room before it."""
        default, groups = next(m for m in (n, 3 - n) if self.tilt(m, d) < 1e-6), {}
        for p in at:
            groups.setdefault(self.opened(p, d) or default, []).append(p)
        return [(m, np.array(ps)) for m, ps in sorted(groups.items())]

    def _outside(self, p):
        """Is this the outside of the part, and not the wall of another hole?"""
        if self.round and math.hypot(*p[:2]) > self.round - 0.01:
            return True
        lo, hi = self.box
        axes = (2,) if self.round else (0, 1, 2)
        return any(p[i] < lo[i] + 0.01 or p[i] > hi[i] - 0.01 for i in axes)

    # ---- closed pockets, areas and T-slots

    def pocket(self, f, n):
        at, d, depth = np.array(f["at"], float), np.array(f["dir"], float), f["depth"]
        if np.ptp(at @ d) > EPS:
            raise Refuse("Its copies start at different heights; not planned yet.")
        if self.tilt(n, d) > 0.999:
            at, d = at + depth * d, -d
        plane, view = self.view(n, d)
        top = view(at[0])[2]
        bottom = top - depth - (RULE["overcut"] if f.get("through") else 0)
        if plane["B"] < 1e-6:
            low = bottom - RULE["cutter_clearance"]
        else:
            low = min(self._side_low(n, plane, r, max(RULE["side_clearance"], np.ptp([view(p)[0] for p in r]) / 2 + 20))
                      for r in (self.region(f, i) for i in range(len(at))))
        name = f["type"].upper()
        leave = {**RULE["leave"], **({"floor": 0} if f.get("through") else {})}
        kinds, m = ("pocket_rough", "pocket_finish"), 3 - n
        if f.get("through") and self.failed(kinds, f["id"]) and self.tilt(m, -d) < 1e-6 and not self.failed(kinds, f["id"], None, half=True):
            half, out = depth / 2 + RULE["halves_meet"], []     # too deep for the cutter its corners allow: half from each end
            back_plane, back_view = self.view(m, -d)
            back = back_view(at[0] + depth * d)[2]
            for setup, p, z in ((n, plane, top), (m, back_plane, back)):
                for kind, more in (("rough", {"leave": leave}), ("finish", {})):
                    out.append((setup, Cut(POCKET, f"pocket_{kind}", f"{name}_{kind.upper()}", [f["id"]], p, z, z - half,
                                           z - half - RULE["cutter_clearance"] if p["B"] < 1e-6 else low, {**more, "info": {"half": True}})))
            return out
        base = f.get("floor_r", 0)
        if base and any(self.failed(kinds, f["id"], None, floor_r=r) for r in (None, base)):        # no bull-nose gets there: sharp, then steps
            base, feet = 0, [(f"{name}_FINISH", {"info": {"floor_r": 0, **self._between_feet(f)}})]
        elif base and f.get("info", {}).get("sharp_foot"):        # a sharp cutter for one wall, a rounded one for the other
            feet = [(f"{name}_FINISH", {"info": {"floor_r": 0, **self._between_feet(f)}}), (f"{name}_FOOT", {"info": {"floor_r": f["floor_r"]}})]
        else:
            feet = [(f"{name}_FINISH", {})]
        return [(n, Cut(POCKET, "pocket_rough", f"{name}_ROUGH", [f["id"]], plane, top, bottom, low, {"leave": leave, **feet[0][1]})),
                *((n, Cut(POCKET, "pocket_finish", title, [f["id"]], plane, top, bottom, low, more)) for title, more in feet), *self.larger_feet(f, n, bottom, low, base)]

    def _between_feet(self, f):
        """The way that a square cutter has round an island, beside a foot that it must stay off."""
        if f["type"] == "slot" and "width" in f:                # the strip of floor in the middle
            strip = f["width"] - 2 * f["floor_r"]
            return {"gap": num(strip)} if 2 <= strip < RULE["wide_gap"] else {}
        islands = [shapely.Polygon(_trace({"segments": loop}, f["dir"])[:, :2]) for loop in f["contour"].get("islands", [])] if axial(f) else []
        wall = shapely.Polygon(_trace(f["contour"], f["dir"])[:, :2]).exterior if islands else None
        gap = min((wall.distance(i) for i in islands), default=0) - f["floor_r"]
        return {"gap": num(gap)} if 2.6 < gap < RULE["wide_gap"] else {}

    def larger_feet(self, f, n, bottom, low, base):
        """A foot with a larger radius than the others of a pocket: the cutter for those goes down it in steps."""
        if not f.get("floor_r") or f.get("through"):
            return []
        d, feet = np.array(f["dir"], float), {}
        for g in self.part["faces"]:
            if g["id"] in f["faces"] and not g.get("outward", True):
                r = g.get("minor_radius") if g["surface"] == "torus" else g["radius"] if g["surface"] == "cylinder" and abs(np.dot(g["axis"], d)) < 0.01 else 0
                if r and r > base + 0.05:
                    feet.setdefault(num(r), []).append(g["id"])
        plane = self.view(n, d if self.tilt(n, d) < 1e-6 else -d)[0]
        return [(n, Cut(POCKET + 0.1, "waterline_finish", "FOOT_FINISH", [f["id"]], plane, bottom + r, bottom, low,
                        {"info": {"faces": ids, "floor_r": base, **self._between_feet(f)}}))
                for r, ids in sorted(feet.items())]

    def area(self, f, n):
        """One roughing and one finishing cut for every copy, in its own plane and bounded to its own place."""
        out = []
        for i, at in enumerate(np.array(f["at"], float)):
            ways = self.directions(f)
            d = ways[i % len(ways)]
            points, over = self.region(f, i), 0
            if f["type"] == "outer_profile":                    # cut from the nearer side of the part, right through
                far = at + f["depth"] * d
                if self._depth_from_outside(far, -d) < self._depth_from_outside(at, d) - EPS and self.tilt(n, -d) < 1e-6:
                    at, d, points = far, -d, points + f["depth"] * d
                over = RULE["overcut"]
            plane, view = self.view(n, d)
            if f["type"] == "boss":                             # clear all that is beside it on this side of the part
                points = np.array([[self.box[i][0], self.box[j][1], self.box[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
            seen = np.array([view(p) for p in points])
            mouth = view(at)[2]
            top, bottom = mouth, mouth - f.get("depth", 0) - over
            if f["type"] in ("angled_face", "flat_face"):
                bottom, top = mouth, max(self._corner(f, view), mouth + 0.5)
            open_ends = self.round and f["type"] == "slot" and "width" in f and not is_closed(f)
            edge = max(self.margin, f["width"] / 2 + 0.5) if open_ends else self.margin        # the round cutter has to come right out there
            limit = [num(v) for v in (*(seen.min(0)[:2] - edge), *(seen.max(0)[:2] + edge))]
            behind = self._into_raw(n, plane, points, f)
            limit[2] = max(limit[2], num(seen.max(0)[0] + behind))
            if f["type"] == "flat" and self.round:              # nothing beside a flat is as high, but the raw bar behind it is
                limit[1], limit[3] = num(-self.round - RULE["into_raw"]), num(self.round + RULE["into_raw"])
            if f["type"] in ("angled_face", "flat_face") and plane["B"] > 89.99 and not self.round:
                # all that stands higher beside an upright face is waste too, and the cutter needs the room; only the chuck side counts
                whole = np.array([view([self.box[i][0], self.box[j][1], self.box[k][2]]) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
                limit[0] = min(limit[0], num(whole.min(0)[0] - edge))
                limit[1], limit[3] = num(whole.min(0)[1] - RULE["into_raw"]), num(whole.max(0)[1] + RULE["into_raw"])
            low = bottom - RULE["cutter_clearance"] if plane["B"] < 1e-6 else self._side_low(
                n, plane, points, np.ptp(seen[:, 0]) / 2 + RULE["side_reach"] + max(0, behind - RULE["into_raw_free"]) + (edge - self.margin if plane["B"] > 1e-6 else 0))
            name, more = {"outer_profile": "CONTOUR", "angled_face": "FACE"}.get(f["type"], f["type"].upper()), {"info": {"limit": limit}}
            # no cutter that long has such a corner: the feet on their own
            if f.get("floor_r") and (f["depth"] > RULE["slender"] * f["floor_r"] or self.failed(("area_rough", "area_finish"), f["id"])):
                more["info"]["floor_r"] = 0
                for m, c in self.larger_feet(f, n, bottom, low, 0):
                    out.append((m, replace(c, rank=AREA_FINISH + 0.1, more={"info": {**c.more["info"], "limit": limit}})))
                strip = f.get("width", 0) - 2 * f["floor_r"]
                if 2 <= strip < RULE["wide_gap"]:
                    out.append((n, Cut(AREA_FINISH + 0.2, "area_finish", "AREA_REST_FLOOR", [f["id"]], plane, top, bottom, low,
                                       {"info": {"limit": limit, "gap": num(strip), "floor_r": 0}})))
            if f["type"] == "angled_face" and 2.6 < min(f.get("size", [0])) < RULE["wide_gap"] and 0.1 < plane["B"] < 89.9:
                more["info"]["gap"] = min(f["size"])            # it may lie in a corner between two other faces
            out += [(n, Cut(AREA_ROUGH, "area_rough", f"{name}_ROUGH", [f["id"]], plane, top, bottom, low, {**more, "leave": dict(RULE["leave"])})),
                    (n, Cut(AREA_FINISH, "area_finish", f"{name}_FINISH", [f["id"]], plane, top, bottom, low, more))]
        return out

    def _into_raw(self, n, plane, points, f):
        """How far an area at the end of the finished stretch goes on into the raw stock behind it, towards the chuck: far
        enough for the corners that the cutter leaves there to lie outside the part."""
        end, low = min(self.cleared, self.length), -min(self.side.z(p[2]) for p in points)
        if n == 2 or plane["B"] < 1e-6 or low < end - (3 if self.round else RULE["into_raw"]):
            return 0
        past = min(RULE["into_raw"], f["width"] / 2 + 1 if "width" in f and f["type"] != "flat" else RULE["into_raw"])
        return past if self.round else max(0, end - low) + past         # a milled part has no more than waste down to its end

    def around(self, fs, n):
        """Bosses that stand on a face across the axis: everything else above that face is cleared in one go."""
        plane, view = self.view(n, fs[0]["dir"])
        tops = [view(f["at"][0])[2] for f in fs]
        bottom = min(z - (f["depth"] if f["type"] == "boss" else 0) for z, f in zip(tops, fs))
        top, low, ids = max(0.0, *tops), bottom - RULE["cutter_clearance"], [f["id"] for f in fs]
        cuts = [(n, Cut(AREA_ROUGH, "area_rough", "AREA_ROUGH", ids, plane, top, bottom, low, {"leave": dict(RULE["leave"])})),
                (n, Cut(AREA_FINISH, "area_finish", "AREA_FINISH", ids, plane, top, bottom, low))]
        return [*cuts, *remains(cuts, fs, self._ring(fs))]

    def _ring(self, fs):
        """The narrowest way between a round boss and a round wall around it, down to the floor that these features share, or None."""
        holes = {i for f in self.fs.values() if f["type"] in ("hole", "bore") for i in f["faces"]}
        round_ = [g for g in self.part["faces"] if g["surface"] == "cylinder" and "outward" in g and abs(g["axis"][2]) > 0.9999 and g["id"] not in holes]
        floors = [f["at"][0][2] + (f["dir"][2] * f["depth"] if f["type"] == "boss" else 0) for f in fs]
        stands = [g for g in round_ if any(g["box"][0][2] - 0.05 < z < g["box"][1][2] + 0.05 for z in floors)]
        gaps = [w["radius"] - b["radius"] - math.dist(w["origin"][:2], b["origin"][:2]) for w in stands if not w["outward"] for b in stands if b["outward"]]
        return min((num(g) for g in gaps if g > 0.1), default=None)

    def _depth_from_outside(self, p, d):
        """How far a point lies behind the outside of the part, for a tool that comes along d."""
        corners = np.array([[self.box[i][0], self.box[j][1], self.box[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        return float((corners @ -d).max() - p @ -d)

    def _corner(self, f, view):
        """Height of the edge that a tilted face has cut off: the outer corner of the box around it."""
        boxes = [g["box"] for g in self.part["faces"] if g["id"] in f["faces"]]
        if f["type"] == "flat_face":
            boxes = [self.box.tolist()]
        return max(view([b[i][0], b[j][1], b[k][2]])[2] for b in boxes for i in (0, 1) for j in (0, 1) for k in (0, 1))

    def t_slot(self, f, n):
        if any(k not in f for k in ("neck_width", "head_width")) or "head_height" not in f.get("info", {}):
            raise Refuse("The sizes of the T-slot are not complete.")
        neck = self.area(f, n)                                  # to the full depth, so that the T-slot cutter cuts two flanks only
        for _, c in neck:
            c.name = "T_SLOT_NECK_" + c.name.rsplit("_", 1)[1]
        last = neck[-1][1]
        head = f["info"]["head_height"]
        info = {"part": "head", "head_height": head, "neck_width": f["neck_width"], "head_width": f["head_width"]}
        return [*neck, *((n, Cut(POCKET, "t_slot_mill", "T_SLOT_HEAD", [f["id"]], c.plane, c.bottom + head, c.bottom, last.low, {"info": info}))
                         for _, c in neck[1::2])]

    def _corners(self, f):
        """Corners of the boxes around the faces of a feature."""
        return np.array([[b[i][0], b[j][1], b[k][2]] for g in self.part["faces"] if g["id"] in f["faces"] for b in [g["box"]]
                         for i in (0, 1) for j in (0, 1) for k in (0, 1)])

    def surfaces(self, f, dirs):
        """A free-form surface in the planes that see it, each in the first setup that can: [(setup, Cut)]"""
        deep, out = min(self.side.z(p[2]) for p in self._corners(f)), []
        axis, dirs = self._upright_axis(f), [np.array(d, float) for d in dirs]
        if axis is not None and len(dirs) == 2 and all(abs(d[2]) < 1e-4 for d in dirs) and dirs[0] @ dirs[1] < -0.999:
            if any(self.failed.along(f["id"], d) or self._depth_from_outside(axis, d) > RULE["long_way_in"] for d in dirs):
                return self.neck(f, axis, dirs[0])
            info = f["info"]                                    # round about Z: each half reaches to the axis
            levels = [max([float(d @ axis), *(s for e, s in zip(info.get("dirs", []), info.get("levels", [])) if d @ e > 0.999)]) for d in dirs]
            f = {**f, "info": {**info, "dirs": [d.tolist() for d in dirs], "levels": levels}}
        for d in dirs:
            ways = [n for n in (1, 2) if self.tilt(n, d) < 1e-6 and (n == 2 or deep > -self.free - EPS or abs(d[2]) > 0.9999)]
            if not ways:
                raise Refuse("No setup reaches this direction.")
            out += self.surface(f, d, ways[0], RULE["halves"] if len(dirs) > 1 else 0)
        return out

    def _upright_axis(self, f):
        """A point on the axis of a surface that is round about Z, or None."""
        own = [g for g in self.part["faces"] if g["id"] in f["faces"]]
        round_ = [g for g in own if "origin" in g and (g["surface"] == "sphere" or "axis" in g and abs(g["axis"][2]) > 0.9999)]
        same = own and len(round_) == len(own) and all(math.dist(g["origin"][:2], round_[0]["origin"][:2]) < 0.01 for g in own)
        return np.array(round_[0]["origin"], float) if same else None

    def neck(self, f, axis, d):
        """A round neck from four sides, with the tool leaning up from the ground around it, so that its holder stays clear of that."""
        out, lean, box = [], math.radians(RULE["neck_lean"]), self._corners(f)
        wide, low, high = np.ptp(box[:, 0]) / 2, box[:, 2].min(), box[:, 2].max()
        level = [g["box"] for g in self.part["faces"] if g["surface"] == "plane" and abs(g["normal"][2]) > 0.9999]
        below, above = (max((b[1][0] - b[0][0] for b in level if test(b[0][2])), default=0) for test in (lambda z: z < low + 0.01, lambda z: z > high - 0.01))
        up = 1.0 if below >= above else -1.0                    # it stands on the wider side
        room = min((up * (low - b[0][2]) if up > 0 else b[0][2] - high for b in level if (b[0][2] < low + 0.01) == (up > 0)), default=99)
        ball = {"gap": num(max(1.5 * room, 6) + 0.1)} if 1.5 * room < 12 else {}               # it has to get in between the neck and the ground
        n = 1 if (up > 0) == self.side.front_first else 2
        for turn in range(4):
            a = turn * math.pi / 2
            flat = np.array([d[0] * math.cos(a) - d[1] * math.sin(a), d[0] * math.sin(a) + d[1] * math.cos(a), 0.0])
            way = np.array([*(flat[:2] * math.cos(lean)), -up * math.sin(lean)])
            plane, view = self.view(n, way)
            around = [axis + wide * np.array([math.cos(t), math.sin(t), 0]) for t in np.arange(0, 2 * math.pi, 0.1)]
            seen = np.array([view([p[0], p[1], z]) for p in around for z in (low, high)])
            facing = np.array([view([*(axis[:2] - k * wide * (flat[:2] * math.cos(t) + np.array([-flat[1], flat[0]]) * math.sin(t))), z])
                               for t in (-0.9, 0.9) for z in (low, high) for k in (0.6, 1)])
            top, bottom, reach = seen[:, 2].max(), facing[:, 2].min(), RULE["into_raw"]
            limit = lambda more: {"info": {"limit": [num(v) for v in (*(seen.min(0)[:2] - more), *(seen.max(0)[:2] + more))]}}      # noqa: E731
            deep = self._side_low(n, plane, box, np.ptp(seen[:, 0]) / 2 + RULE["side_reach"])
            out += [(n, Cut(AREA_ROUGH, "area_rough", "NECK_ROUGH", [f["id"]], plane, top, bottom, deep, {**limit(self.margin), "leave": dict(RULE["leave"])})),
                    (n, Cut(AREA_FINISH, "surface_finish", "NECK_FINISH", [f["id"]], plane, top, bottom, deep,
                             {"info": {**limit(self.margin + reach)["info"], **ball}}))]
        return out

    def surface(self, f, d, n, past=0):
        """A free-form surface seen along d: cleared, then a ball, and an end mill where it is steep. past: overlap of two halves."""
        d = np.array(d, float)
        plane, view = self.view(n, d)
        corners = self._corners(f)
        seen, info = np.array([view(p) for p in corners]), f.get("info", {})
        top, bottom = seen[:, 2].max(), seen[:, 2].min()
        if "levels" in info and "dirs" in info:
            i = min(range(len(info["dirs"])), key=lambda i: np.linalg.norm(np.subtract(info["dirs"][i], d)))
            bottom = max(bottom, view(corners[0])[2] + corners[0] @ d - info["levels"][i])
        limit = [num(v) for v in (*(seen.min(0)[:2] - self.margin), *(seen.max(0)[:2] + self.margin))]
        end = bottom - past
        low = end - RULE["cutter_clearance"] if plane["B"] < 1e-6 else self._side_low(n, plane, corners, np.ptp(seen[:, 0]) / 2 + RULE["side_reach"])
        # from the end of the part nothing but waste is in the way; from the side the limit keeps the tools out of the raw stock
        reach = RULE["into_raw"]
        more = {} if plane["B"] < 1e-6 else {"info": {"limit": limit}}
        foot = more
        if past and more and self._upright_axis(f) is not None:                 # a neck: near its shoulders a wide cutter would stand off
            gap = num(max(np.ptp(seen[:, 0]) / 3, 4.1))
            foot = {"info": {**more["info"], "gap": gap, **({"long": True} if gap < 8 else {})}}        # a cutter that slim is short, too
        ball = {} if plane["B"] < 1e-6 else {"info": {"limit": [num(v) for v in (limit[0] - reach, limit[1] - reach, limit[2] + reach, limit[3] + reach)]}}
        return [(n, Cut(AREA_ROUGH, "area_rough", "AREA_ROUGH", [f["id"]], plane, top, end, low, {**more, "leave": dict(RULE["leave"])})),
                (n, Cut(AREA_FINISH - 0.1, "area_finish", "FLOOR_FINISH", [f["id"]], plane, end + RULE["leave"]["floor"], end, low, more)),
                (n, Cut(AREA_FINISH, "surface_finish", "SURFACE_FINISH", [f["id"]], plane, top, bottom, low, ball)),
                (n, Cut(AREA_FINISH + 0.1, "waterline_finish", "FOOT_FINISH", [f["id"]], plane, min(top, bottom + RULE["foot"]), end, low, foot))]

    def depth_in(self, n, p):
        """How far a part point lies below the end face that setup n works on."""
        return -float(frames.point(self.side.matrix[n], p)[2])

    def foot(self, f, n):
        """The rounded foot of a wall, with a ball that comes half way between wall and floor, or [] if there is more than one wall."""
        d0 = np.array(f["dir"], float)
        round_ = [g for g in self.part["faces"] if g["id"] in f["faces"] and g["surface"] == "cylinder" and abs(np.dot(g["axis"], d0)) < 0.01
                  and abs(g["radius"] - f["floor_r"]) < 0.05]
        if len(round_) != 1 or f["type"] != "step" or self.failed(("surface_finish",), f["id"], self.front(n)):
            return []
        g = round_[0]
        axis, box = np.array(g["axis"], float), np.array(g["box"], float)
        out = np.array(g["origin"], float) - box.mean(0)
        out -= (out @ axis) * axis
        d = -out / np.linalg.norm(out)
        plane, view = self.view(n, d)
        points = np.array([[box[i][0], box[j][1], box[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        seen = np.array([view(p) for p in points])
        limit = [num(v) for v in (*(seen.min(0)[:2] - self.margin - f["floor_r"]), *(seen.max(0)[:2] + self.margin + f["floor_r"]))]
        low, middle = self._side_low(n, plane, points, np.ptp(seen[:, 0]) / 2 + RULE["side_reach"]), view(np.array(g["origin"]))[2]
        return [(n, Cut(BODY + 0.2, "surface_finish", "STEP_FOOT", [f["id"]], plane, float(np.median(seen[:, 2])) + 0.1, middle - f["floor_r"], low,
                        {"info": {"limit": limit, "faces": [g["id"]]}}))]

    def notches(self, f, deep):
        """Sharp inner corners of an outline, which no upright cutter gets into, from the side along one of their two walls."""
        if not f.get("contour", {}).get("closed"):
            return []
        a, b = sorted(-self.side.z(f["at"][0][2] + k * f["depth"] * f["dir"][2]) for k in (0, 1))
        zones = [(1, a, min(b, deep))] + ([(2, deep - RULE["halves_meet"], b)] if b > deep + EPS else [])      # a tall one from both setups
        shape, lines, ways, out = shapely.Polygon(_trace(f["contour"], f["dir"])[:, :2]).buffer(0), f["contour"]["segments"], [], []
        for s, t in zip(lines, lines[1:] + lines[:1]):
            if s["kind"] != "line" or t["kind"] != "line":
                continue
            a, b, c = (np.array(p[:2], float) for p in (s["from"], s["to"], t["to"]))
            u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
            if abs(u @ v) > 0.1 or shape.contains(shapely.Point(b + 0.05 * (u + v))):       # not square, or an outer corner
                continue
            ways.append([self._notch(shape, b, *e) for e in ((a, v), (c, u))])
        for (height, floor, up), (n, a, b) in [(min((w for w in both if w), key=lambda w: w[0]), zone) for both in ways if any(both) for zone in zones]:
            z = [self.side.z(-a), self.side.z(-b)]
            points = np.array([[*p, h] for p in floor for h in z])
            plane, view = self.view(n, [*-up, 0])
            seen = np.array([view(p) for p in points])
            bottom, room = seen[:, 2].min(), RULE["into_raw"]
            limit = [num(v) for v in (seen[:, 0].min() - room, seen[:, 1].min() - room, seen[:, 0].max() + room, seen[:, 1].max() + room)]
            low = self._side_low(n, plane, points, np.ptp(seen[:, 0]) / 2 + RULE["side_reach"])
            info, (a, b) = {"limit": limit}, floor
            if shape.contains(shapely.Point(b + 0.05 * (b - a) / np.linalg.norm(b - a) + 0.05 * up)):          # a slot: walls at both ends
                info["gap"] = num(np.linalg.norm(b - a))
            cuts = [(AREA_ROUGH, "rough", "SIDE_ROUGH", info, {"leave": dict(RULE["leave"])}), (AREA_FINISH, "finish", "SIDE_FINISH", info, {})]
            # rounded corners that stand along the tool here, though not for a tool from the end
            lo, hi = points.min(0) - 0.05, points.max(0) + 0.05 + np.abs([*up, 0]) * height
            tight = [g for g in self.part["faces"] if g["surface"] == "cylinder" and not g.get("outward", True) and abs(np.dot(g["axis"][:2], up)) > 0.999
                     and (np.array(g["box"][0]) > lo - np.abs([*up, 0]) * height).all() and (np.array(g["box"][1]) < hi).all() and g["area"] < math.pi * g["radius"] * height]
            if tight and 2 * min(g["radius"] for g in tight) < info.get("gap", RULE["wide_gap"]):
                around = np.array([view([g["box"][i][0], g["box"][j][1], g["box"][k][2]])[:2] for g in tight for i in (0, 1) for j in (0, 1) for k in (0, 1)])
                wide = 2 * max(g["radius"] for g in tight)
                rest = {"limit": [num(v) for v in (*(around.min(0) - wide), *(around.max(0) + wide))], "gap": num(2 * min(g["radius"] for g in tight))}
                cuts += [(AREA_ROUGH + 0.1, "rough", "AREA_REST_SIDE_ROUGH", rest, {"leave": dict(RULE["leave"])}),
                         (AREA_FINISH + 0.1, "finish", "AREA_REST_SIDE_FINISH", rest, {})]
            out += [(n, Cut(rank, f"area_{kind}", name, [f["id"]], plane, bottom + height, bottom, low, {"info": dict(i), **more})) for rank, kind, name, i, more in cuts]
        return out

    def _notch(self, shape, corner, end, up):
        """(height of the part above this wall, its ends, the way out) if nothing stands over the wall from `corner` to `end`."""
        far = 500 * up
        above = shapely.Polygon([corner + 0.05 * up, end + 0.05 * up, end + far, corner + far])
        if shape.intersection(above.buffer(-0.02)).area > 0.1:
            return None
        height = max((np.array(p) - corner) @ up for p in shape.convex_hull.exterior.coords)
        return float(height), (corner, end), up

    def wall(self, f, n):
        """A face that something stands in front of: cut with the side of the tool, which runs along it."""
        plane, view = self.view(n, f["dir"])
        corners = self._corners(f)
        seen, out = np.array([view(p) for p in corners]), view(np.array(f["normal"])) - view(np.zeros(3))
        out = out[:2] if np.abs(out).max() > 0.1 else np.array([[1, 1], [-1, -1]])      # a round wall: room on all sides
        room = RULE["wall_room"]
        if f.get("info", {}).get("outer"):
            room = max(room, self._depth_from_outside(np.array(f["at"][0]), -np.array(f["normal"])) + RULE["into_raw"])
        reach = np.maximum(out * room, 0), np.minimum(out * room, 0)
        reach = tuple(r.max(0) if r.ndim > 1 and i == 0 else r.min(0) if r.ndim > 1 else r for i, r in enumerate(reach))
        limit = [num(v) for v in (*(seen.min(0)[:2] + reach[1] - self.margin), *(seen.max(0)[:2] + reach[0] + self.margin))]
        top, bottom, more = seen[:, 2].max(), seen[:, 2].min(), {"info": {"limit": limit}}
        hollows = [g["radius"] for g in self.part["faces"] if g["id"] in f["faces"] and g["surface"] == "cylinder" and not g.get("outward", True)
                   and abs(np.dot(g["axis"], f["dir"])) > 0.999]
        if hollows and 2 * min(hollows) < RULE["wide_gap"]:
            more["info"]["gap"] = num(2 * min(hollows) + 0.1)
        low = bottom - RULE["cutter_clearance"] if plane["B"] < 1e-6 else self._side_low(n, plane, corners, np.ptp(seen[:, 0]) / 2 + RULE["side_reach"])
        return [(n, Cut(AREA_ROUGH, "area_rough", "WALL_ROUGH", [f["id"]], plane, top, bottom, low, {**more, "leave": dict(RULE["leave"])})),
                (n, Cut(AREA_FINISH, "area_finish", "WALL_FINISH", [f["id"]], plane, top, bottom, low, more))]

    def edge(self, f, n):
        """A broken edge: a chamfer along the sharp edge that Features gives as the contour, a rounding with a ball mill over it."""
        if "contour" not in f or f.get("depth", 0) <= 0:
            raise Refuse(f"The edge that this {f['type']} follows is not clear.")
        plane, view = self.view(n, f["dir"])
        top = view(f["at"][0])[2]
        bottom = top - f["depth"]
        if f["type"] == "fillet":                               # the ball has to go past the lower end of the rounding
            bottom -= max(0, min(RULE["ball_overrun"], self._depth_through(f) - f["depth"] - 1))
            bottom = max(bottom, self._floor_beside(f, view) or bottom)
        low = bottom - 2 if plane["B"] < 1e-6 else min(
            self._side_low(n, plane, r, np.ptp([view(p)[0] for p in r]) / 2 + RULE["side_clearance"]) for r in (self.region(f, i) for i in range(len(f["at"]))))
        kind, name = ("chamfer_mill", "CHAMFER") if f["type"] == "chamfer" else ("surface_finish", "ROUNDING")
        whole = Cut(EDGE, kind, name, [f["id"]], plane, top, bottom, low)
        if f["type"] == "fillet" and plane["B"] < 1e-6 and (self.failed(("surface_finish",), f["id"], self.front(n)) or self._crowded(f, view, top)):
            leaning, rest = self._leaning_edges(f, n)
            # the bent pieces: a long tool, unless inner corners of the outline below them already ask for a small one
            inner = [g for g in self.part["faces"] if g["surface"] == "cylinder" and not g.get("outward", True) and abs(np.dot(g["axis"], f["dir"])) > 0.999
                     and g["radius"] < RULE["crowded"] and abs(max(view(p)[2] for p in g["box"]) - top + f["depth"]) < 0.05
                     and g["area"] < 0.9 * 2 * math.pi * g["radius"] * abs(g["box"][1][2] - g["box"][0][2])]
            return leaning + [(n, replace(whole, more={"info": {"faces": rest, **({} if inner else {"long": True})}}))] * bool(rest)
        return [(n, whole)]

    def _crowded(self, f, view, top):
        """Does something higher stand so close to this rounding that a ball from the end would hardly get between?"""
        own = [np.array(g["box"])[:, :2] for g in self.part["faces"] if g["id"] in f["faces"]]
        high = [np.array(g["box"])[:, :2] for g in self.part["faces"] if g["id"] not in f["faces"] and max(view(p)[2] for p in g["box"]) > top + 1]
        return any(np.maximum(0, np.maximum(a[0] - b[1], b[0] - a[1])).max() < RULE["crowded"] for a in own for b in high)

    def _leaning_edges(self, f, n):
        """([(setup, Cut)], faces that are left): the straight pieces of a rounded edge with a ball that leans outwards, away from what
        stands beside the edge; the bent ones stay with the tool from the end."""
        out, rest, d0 = [], [], np.array(f["dir"], float)
        for g in [g for g in self.part["faces"] if g["id"] in f["faces"]]:
            if g["surface"] != "cylinder" or not g.get("outward") or abs(np.dot(g["axis"], d0)) > 0.01:
                rest.append(g["id"])
                continue
            axis, box, at = np.array(g["axis"], float), np.array(g["box"], float), np.array(g["origin"], float)
            away = box.mean(0) - at                             # from the axis of the rounding to its middle
            away -= (away @ axis) * axis + (away @ d0) * d0
            d = d0 - away / np.linalg.norm(away)
            d /= np.linalg.norm(d)
            if self.tilt(n, d) > 1e-6:
                rest.append(g["id"])
                continue
            plane, view = self.view(n, d)
            points = np.array([[box[i][0], box[j][1], box[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
            seen, r = np.array([view(p) for p in points]), g["radius"]
            top, room = float(view(at)[2] + r), self.margin + r
            limit = [num(v) for v in (*(seen.min(0)[:2] - room), *(seen.max(0)[:2] + room))]
            out.append((n, Cut(EDGE, "surface_finish", "ROUNDING", [f["id"]], plane, top + 0.1, top - r * (1 - math.sqrt(0.5)) - 0.1, self._side_low(
                n, plane, points, np.ptp(seen[:, 0]) / 2 + RULE["side_clearance"]), {"info": {"limit": limit, "faces": [g["id"]]}})))
        return out, rest

    def _floor_beside(self, f, view):
        """Height of the floor below a rounded edge: the ball must end above it. None if no feature tells."""
        boxes = {g["id"]: np.array(g["box"]) for g in self.part["faces"]}
        around = lambda g: (np.min([boxes[i][0] for i in g["faces"]], 0), np.max([boxes[i][1] for i in g["faces"]], 0))      # noqa: E731
        lo, hi = around(f)
        floors = [view(g["at"][0])[2] - g["depth"] for g in self.fs.values() if g["type"] in ("pocket", "slot", "step", "boss", "hole") and "depth" in g
                  and not g.get("through") and np.dot(g["dir"], f["dir"]) > 0.999 and abs(view(g["at"][0])[2] - view(f["at"][0])[2]) < f["depth"] + 0.05
                  and (np.abs(np.subtract(around(g), (lo, hi)))[:, :2] < f["depth"] + 0.05).all()]
        return max(floors, default=None)

    def _depth_through(self, f):
        """From the mouth of a feature to the far side of the part."""
        d = np.array(f["dir"], float)
        corners = np.array([[self.box[i][0], self.box[j][1], self.box[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        return float((corners @ d).max() - np.dot(f["at"][0], d))

    def plan(self, f, n):
        """[(setup, Cut)] of any feature that is planned on its own."""
        try:
            return self._plan(f, n)
        except KeyError as lack:
            raise Refuse(f"The description of this {f['type'].replace('_', ' ')} lacks {lack}.") from lack
        except (ValueError, IndexError, ZeroDivisionError) as why:
            raise Refuse(f"The description of this {f['type'].replace('_', ' ')} does not fit together ({why}).") from why

    def _plan(self, f, n):
        kind = f["type"]
        if kind == "hole":
            return self.hole(f, n)
        if is_closed(f):
            return self.pocket(f, n)
        if kind == "t_slot":
            return self.t_slot(f, n)
        if kind == "chamfer" and self.failed(("chamfer_mill",), f["id"]):       # no room for a cone: an end mill square to it
            own, groups = [g for g in self.part["faces"] if g["id"] in f["faces"]], []
            for g in own if all(g["surface"] == "plane" for g in own) else []:      # one cut for each plane
                same = next((h for h in groups if np.dot(g["normal"], h[0]["normal"]) > 0.9999
                             and abs(np.dot(np.subtract(g["origin"], h[0]["origin"]), g["normal"])) < 0.01), None)
                same.append(g) if same else groups.append([g])
            out = []
            for group in groups:
                normal, box = np.array(group[0]["normal"], float), np.array([g["box"][k] for g in group for k in (0, 1)])
                middle = (box.min(0) + box.max(0)) / 2
                at = middle - ((middle - group[0]["origin"]) @ normal) * normal
                face = {"id": f["id"], "type": "angled_face", "faces": [g["id"] for g in group], "normal": normal.tolist(), "dir": (-normal).tolist(),
                        "at": [at.tolist()], "size": [float(np.ptp(box, 0).max())] * 2}
                out += self.area(face, next(m for m in (n, 3 - n) if self.tilt(m, -normal) < 1e-6))
            if out:
                return out
        if kind in ("chamfer", "fillet"):
            return self.edge(f, n)
        if f.get("info", {}).get("wall"):
            return self.wall(f, n)
        if kind in AREA:
            return self.area(f, n)
        raise Refuse(f"Milling a {kind.replace('_', ' ')} is not planned yet.")
