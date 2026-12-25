"""The hard limits of one operation, and how well a tool that passes them suits it."""
import math
import re

import numpy as np

from ..contracts import frames
from . import needs
from .catalogue import cutting_data

CLOSE_FOOT = 0.1            # a corner radius this much above the floor's leaves 0.04 mm, less than the Verifier's 0.05
FOOT = 0.5                  # corner radius a rest cut may leave at the foot of a wall if no square cutter reaches it
ROOM = 1.0                  # mm between the holder and the material it stands over
MISSES = 0.05               # mm: what a grooving insert may leave in a hollow only because it is wide
FLANK = 2.0                 # degrees between a falling profile and the flank behind the nose; with less, the path keeps off the wall
SHARP_NOSE = 0.4            # largest fillet that may stay in a turned corner drawn sharp, CONTRACTS.md section 8
RINGS = 0.9                 # largest tool for a milled bore, as a share of the bore: it has to go down on a helix
PILOT = 0.5                 # mm per side that a pilot drill leaves at least for the cut after it; own choice
FREE = 0.5                  # mm between a cutter and the drilled hole it goes down in
NECK = 0.2                  # mm between the neck of a slotting cutter and the edge of its groove, or a shank and the wall it passes over
LEAN = 0.1                  # degrees between a leaning wall and the flank of its cutter, CONTRACTS.md section 9
SHAPES = {"rough": {"CNMG": 1.0, "CCMT": 1.0, "DNMG": 0.45, "DCMT": 0.6, "VNMG": 0.2},
          "finish": {"DNMG": 1.0, "DCMT": 1.0, "CCMT": 0.8, "VNMG": 0.45, "SOLID": 0.8}}
KINDS = {
    "face_turn": ["turn_od"], "od_rough": ["turn_od"], "od_finish": ["turn_od"], "id_rough": ["turn_id"], "id_finish": ["turn_id"],
    "od_groove": ["groove_od"], "id_groove": ["groove_id"], "od_thread": ["thread_od"], "id_thread": ["thread_id"],
    "cutoff": ["cutoff"], "face_mill": ["face_mill"], "contour_rough": ["end_mill", "bull_mill"],
    "contour_finish": ["end_mill", "bull_mill", "ball_mill"], "pocket_rough": ["end_mill", "bull_mill"],
    "pocket_finish": ["end_mill", "bull_mill", "ball_mill"], "slot_mill": ["end_mill", "bull_mill"], "bore_mill": ["end_mill"],
    "area_rough": ["end_mill", "bull_mill"], "area_finish": ["end_mill", "bull_mill"], "t_slot_mill": ["t_slot_cutter"], "dovetail_mill": ["dovetail_cutter"],
    "surface_finish": ["ball_mill"], "waterline_finish": ["end_mill", "bull_mill"], "chamfer_mill": ["chamfer_mill"], "spot_drill": ["spot_drill"], "drill": ["drill"], "ream": ["reamer"], "tap": ["tap"]}
WORDS = {"turn_od": "turning insert", "turn_id": "boring bar", "groove_od": "grooving insert", "groove_id": "internal grooving bar",
         "thread_od": "threading insert", "thread_id": "internal threading bar", "drill": "drill", "spot_drill": "spot drill",
         "reamer": "H7 reamer", "tap": "tap", "chamfer_mill": "chamfer mill", "t_slot_cutter": "T-slot cutter", "dovetail_cutter": "dovetail cutter", "face_mill": "face mill",
         "cutoff": "cut-off insert", "ball_mill": "ball mill", "bull_mill": "bull-nose mill"}


def over(value, limit, text):
    """A failed limit as (how far off, text), or None. A limit of None does not apply."""
    return None if limit is None or value <= limit + 1e-6 else (value / max(limit, 0.1) - 1, text)


def pitch_of(op, fs, taps):
    """(nominal diameter, pitch) of a thread, from the operation, the feature or its hint."""
    for info in (op.get("info", {}), *(f.get("info", {}) for f in fs)):
        if "pitch" in info:
            return info.get("thread_dia", op.get("dia")), info["pitch"]
    hit = re.search(r"\bM(\d+(?:\.\d+)?)(?:\s*x\s*(\d+(?:\.\d+)?))?", " ".join([op["name"], *(f.get("thread_hint", "") for f in fs)]))
    dia = float(hit[1]) if hit else op.get("dia")
    coarse = {t["dia"]: t["pitch"] for t in taps}
    return dia, float(hit[2]) if hit and hit[2] else coarse.get(dia)


class Job:
    def __init__(self, part, features, plan, op, material, real=None):
        self.real = real                                                    # {face id: TopoDS_Face}, if the solid is at hand
        self.op, self.material, self.type = op, material, op["type"]
        self.fs = [f for f in features["features"] if f["id"] in op["features"]]
        self.kinds, self.refuse, self.advice, self.pitch = list(KINDS[self.type]), None, "", None
        self.rest = op["name"].upper().startswith("AREA_REST")              # only what the first area operation could not reach
        self.drilled = None                                                 # size of the drilled hole whose floor this operation squares
        self.bore_groove = None                                             # (narrowest way in, height and depth) of a groove inside a hole
        self.fine = False                                                   # may it be one of the smallest noses, that are weak?
        self.loose = self.tight_places = False                              # material may stay where the cutter is too wide
        self.planned = None                                                 # the size in the plan, if a pilot drill of another size is taken
        self.extra = []                                                     # notes that hold for any tool
        turning = self.type in ("face_turn", "cutoff") or self.type[:3] in ("od_", "id_")
        (self._turning if turning else self._milling)(part, features, plan)
        self.wanted = WORDS.get(self.kinds[0], "end mill") if self.kinds else "tool"

    def first(self, *keys):
        return next((f[k] for f in self.fs for k in keys if f.get(k)), None)

    # ---- turning

    def _turning(self, part, features, plan):
        op, m = self.op, needs.setup_of(self.op, plan)["setup_from_part"]
        z = [m[2][2] * v + m[2][3] for v in op.get("z_range", [0])]
        self.deep = max(0.0, -min(z))                                       # from the face of the setup to the end of the cut
        self.profile = p = needs.Profile(features, op, plan)
        self.bore = None
        if self.type.startswith("id_"):
            self._pilot(plan, features)
        if self.type.endswith("groove"):
            self.grooves = sizes = [needs.Groove(f, features, turned=m[2][2] < 0) for f in self.fs if f["type"].endswith("groove")]
            if op.get("info", {}).get("recess") and len(sizes) < len(self.fs):              # a hollow made of steps, tapers and faces
                sizes.append(needs.Groove(None, features, op, m[2][2] < 0))
            self.width = min((g.width for g in sizes if g.width), default=None)
            self.depth = max((g.depth for g in sizes if g.depth), default=None)
            self.round = min((g.round for g in sizes if g.round), default=None)   # a round floor needs a full-radius insert
            if not self.width or not self.depth:
                self.refuse = "The width or depth of the groove is not known."
            self.stand = op.get("info", {}).get("reach", 0)                 # from a shoulder beside the groove to its floor
        elif self.type.endswith("thread"):
            from .catalogue import tools
            self.dia, self.pitch = pitch_of(op, self.fs, [t for t in tools() if t["kind"] == "tap"])
            self.dia = self.dia or self.first("dia")
            if not self.pitch or not self.dia:
                self.refuse = "The thread's pitch is not known: the .stp has no threads, so the plan must name it."
        elif self.type == "cutoff":
            stock = plan["stock"]
            self.depth = (stock.get("dia", 2 * max(p.radii, default=0)) - stock.get("bore", 0)) / 2
        elif p.behind and all(any(o["type"] == self.type and o["setup"] != op["setup"] and f in o["features"] for o in plan["operations"]) for f in p.behind):
            slope, z = max(p.falls, default=(0.0, None))                    # only the overlap of the two setups: the other one cuts that side
            p.slope, p.slope_z, p.sharp = slope, z, p.sharp_before
        self.ahead = p.ahead if self.type in ("od_rough", "od_finish", "id_rough", "id_finish") else 0
        if self.type.startswith(("od_", "id_")) and not self.type.endswith(("groove", "thread")) and p.slope >= 89.9:
            self.advice = " Turn that wall from the other side, or cut it as a groove."

    def _pilot(self, plan, features):
        """The hole that is there before this operation: the bar has to go into it."""
        op, axial = self.op, {f["id"] for f in features["features"] if f.get("on_axis") or f["type"] == "bore"}

        def on_axis(o):                                                     # by its feature, or by its place: the hole may be all tapers and arcs
            at = o.get("info", {}).get("at", [])
            return axial & set(o["features"]) or at and abs(o["plane"]["B"]) < 1e-6 and all(math.hypot(*p[:2]) < 1e-3 for p in at)
        ready = [o["dia"] for o in plan["operations"] if o["id"] < op["id"] and o["type"] == "drill" and o.get("dia") and (o["mode"] == "turn" or on_axis(o))]
        bored = any(o["id"] < op["id"] and o["type"] == "id_rough" for o in plan["operations"])
        # a milled bore counts as far down as it goes; across the setups the depth cannot be compared
        ready += [o["dia"] for o in plan["operations"] if o["id"] < op["id"] and o["type"] == "bore_mill" and o.get("dia") and on_axis(o)
                  and (o["setup"] != op["setup"] or -o["bottom"] >= self.deep - 0.01)]
        ready.append(plan["stock"].get("bore", 0))
        finished = 2 * (self.profile.way_in or min(self.profile.radii, default=0)) or self.first("dia") or 0
        if op["type"] == "id_rough" or not bored:
            self.bore = min(max(ready), finished or 1e9)
        elif any(o["id"] < op["id"] and o["type"] == "id_finish" and self.profile.way_owner & set(o["features"]) for o in plan["operations"]):
            self.bore = min(finished, round(2 * needs.passable(features, op, plan, min(max(ready), finished) / 2, 0.5), 3))
        else:
            self.bore = max(min(max(ready), finished), finished - 1)        # the roughed bore: 0.5 mm a side is left at most
        if self.bore <= 0:
            self.refuse = "There is no hole for a boring bar to go into; drill one first."

    # ---- milling

    def _milling(self, part, features, plan):
        op = self.op
        self.wall = op.get("leave", {}).get("wall", 0)
        self.view = view = frames.plane_from_part(needs.setup_of(op, plan), op["plane"])
        if "top" not in op or "bottom" not in op:
            self.refuse = "The operation has no top and bottom, so its depth is not known."
            return
        self.drilled = op.get("info", {}).get("drilled") if self.type == "bore_mill" else None
        if self.drilled:                                                    # it cuts at the foot of a drilled hole, but the whole tool goes in from the mouth
            mouths = [op["info"]["mouth"]] if "mouth" in op["info"] else [float(frames.point(view, p)[2]) for f in self.fs for p in f.get("at", [])]
            op = self.op = {**op, "top": max([op["top"], *mouths])}
        self.depth = round(float(op["top"] - op["bottom"]), 4)
        self.dia = op.get("dia") or self.first("dia")
        holes = self.type in ("drill", "ream", "tap", "spot_drill", "bore_mill")
        self.walls = [w for f in self.fs for w in needs.outlines(f, view)] if not holes else []
        self.spots = np.array([frames.point(view, p)[:2] for f in self.fs for p in op.get("info", {}).get("at", f.get("at", []))]).reshape(-1, 2)
        self.grip = needs.Grip(op, plan)
        # what the operation cuts is not in its way; steps down the foot of a wall have the wall itself beside them
        own = op.get("info", {}).get("faces") if self.type == "waterline_finish" else None
        self.around = needs.Around(part, view, op, set(own or [i for f in self.fs for i in f["faces"]]), self.real)
        # inner corners, floor and width
        corners = [w.corner for w in self.walls if w.corner is not None]
        for f in self.fs:
            if f["type"] not in ("pocket", "slot", "keyway", "t_slot", "step") or "corner_r" not in f:
                continue                                                    # elsewhere it is an outside corner, or the rounding itself
            if f["corner_r"] or f["type"] == "pocket":
                corners.append(f["corner_r"])
        self.corner = min(corners, default=None)
        self.sharp = self.corner == 0 and self.type != "chamfer_mill"
        self.floor = op.get("info", {}).get("floor_r", max((f.get("floor_r", 0) for f in self.fs), default=0))
        self.width = min((v for f in self.fs if f["type"] in ("slot", "keyway", "pocket", "t_slot") for v in
                          (f.get("width"), f.get("neck_width"), *(f.get("size") or [None] if not f.get("open") else [None])) if v), default=None)
        if self.type == "bore_mill":                                        # the foot of a blind hole counts only for the cut that makes it
            foot = next((f["floor_r"] for f in self.fs if f["type"] == "hole" and f.get("floor_r") and not f.get("through")
                         and abs(f["dia"] - (self.dia or 0)) < 1e-3), 0)
            self.floor = op.get("info", {}).get("floor_r", foot)
            self.kinds = ["bull_mill"] if self.floor > 0 else ["end_mill", "drill"] if self.drilled else ["end_mill"]
        # the faces a ball is to follow, and the tightest hollow among them
        self.follows = op.get("info", {}).get("faces") if self.type == "surface_finish" else None
        hollows = [g.get("minor_radius", 0) if g["surface"] == "torus" else g["radius"] for g in part["faces"]
                   if g["id"] in (self.follows or []) and g["surface"] in ("cylinder", "torus", "sphere") and not g.get("outward", True)]
        self.hollow = min((r for r in hollows if r), default=None)
        # the foot of a bore: the cutter walks round inside it
        rings = [2 * (g["radius"] + g.get("minor_radius", 0)) for g in part["faces"] if g["id"] in op.get("info", {}).get("faces", [])
                 and self.type == "waterline_finish" and g["surface"] in ("torus", "cylinder") and not g.get("outward", True)
                 and abs(frames.vector(view, g["axis"])[2]) > 0.999]
        self.ring = min(rings, default=None)
        self.head, self.gap = None, op.get("info", {}).get("gap")           # gap: the narrowest way between bosses
        self.edge = max((f["depth"] for f in self.fs if f["type"] == "fillet" and "depth" in f), default=None) if self.type == "surface_finish" else None
        if self.type in ("tap", "ream", "drill", "bore_mill") and not self.dia:
            self.refuse = "The diameter of the hole is not known."
        if self.type.startswith("pocket") and self.corner is None and not self.walls:
            self.refuse = "The corner radius of the pocket is not known."
        elif self.type == "t_slot_mill" and op.get("info", {}).get("groove"):
            self._bore_groove(features)
        elif self.type in ("slot_mill", "t_slot_mill"):
            self._t_slot(plan)
        elif self.type == "dovetail_mill":
            self._dovetail(part)
        elif self.type == "chamfer_mill":
            self._chamfer()
        elif self.type == "tap":
            self._tap()
        elif self.type == "face_mill":
            self.stands = "limit" in op.get("info", {}) or needs.top_of(part, view) > op["bottom"] + 0.02
            sizes = [f["size"] for f in self.fs if f.get("size")]
            box = np.array([frames.point(view, [x, y, z]) for x in _ends(part, 0) for y in _ends(part, 1) for z in _ends(part, 2)])
            self.width = max((min(s) for s in sizes), default=float(min(np.ptp(box[:, :2], axis=0))))
        elif self.floor > 0 and not holes and self.type not in ("surface_finish", "waterline_finish"):
            self.kinds = ["bull_mill", "ball_mill"]
        if self.sharp:
            self._compromise()

    def _opened(self):
        """Does the cutter go around the part, not into it?"""
        return self.type.startswith(("area", "contour")) and not any(
            f["type"] in ("slot", "keyway", "t_slot", "pocket")
            or f["type"] == "step" and any(w.corner is not None for w in needs.outlines(f, self.view)) for f in self.fs)

    def mills_around(self):
        """Is a thin cutter with a long neck only the last choice here? Around a part it would clear everything for the sake of one narrow
        slit. A bigger one may leave that slit; the plan can come back to it, with `info.gap` for its width."""
        return self._opened() and bool(self.walls) and not (self.rest or self.loose or self.gap)

    def _compromise(self):
        """The size to aim for when no cutter gets into every corner: small enough to leave little, stiff enough to cut."""
        opened = self._opened()
        self.loose = opened or self.tight_places
        size = min(12.0, max(10.0, self.depth / 3)) if opened else max(3.0, self.depth / 3)
        self.target = size if self.type.endswith("finish") else 2 * size

    def _ends_at_the_widest(self):
        """No insert follows the last wall down: leave out what falls behind the widest place, for the other side to cut."""
        p = self.profile
        slope, z = max(p.falls, default=(0.0, None))
        if slope >= p.slope - 1e-6:
            return False
        self.extra.append(f"stops at the widest diameter: the wall that falls behind it at Z{p.slope_z:g} is not cut here")
        p.slope, p.slope_z, p.sharp = slope, z, p.sharp_before
        return True

    def relax(self):
        """Nothing fits: may something stay uncut here? In an open area the tight places, in turning what lies behind the widest one."""
        if self.type in ("od_rough", "od_finish", "id_rough", "id_finish"):
            if self.ahead > self.profile.slope:
                self.ahead = 0
                self.extra.append("a higher place in front of this cut keeps the insert from its first part, so material may stay there")
                return True
            return self._ends_at_the_widest()
        if self.rest:
            self.advice = " A bigger cutter has nothing left to do here: the area operation before has already cut what it can reach."
            return False
        if self.loose or not getattr(self, "walls", None) or not self.type.startswith(("area", "contour")):
            return False
        self.tight_places = self.sharp = True
        self._compromise()
        return True

    def _bore_groove(self, features):
        """A groove in the wall of a hole: the cutter goes down the middle, out into the wall and once round."""
        info, f = self.op["info"], self.fs[0]
        way = info.get("hole_dia") or next((p["dia"] for p in features["features"] if p["id"] == f.get("parent") and "dia" in p), None)
        if not self.dia or not way or not len(self.spots):
            self.refuse = "The size or the place of the groove in the hole is not known."
            return
        mouths = [float(frames.point(self.view, p)[2]) for g in features["features"] if g["id"] == f.get("parent") for p in g.get("at", [])]
        self.bore_groove = way, round(self.depth, 4), round(max(f.get("depth", 0), (self.dia - way) / 2), 4)
        self.depth = round(float(max([self.op["top"], info.get("mouth", self.op["top"]), *mouths]) - self.op["bottom"]), 4)

    def _dovetail(self, part):
        """Walls that lean over a floor: the cutter runs along their feet with its flank on the wall."""
        info = self.op.get("info", {})
        self.lean, self.high = info.get("angle") or self.first("angle"), info.get("height") or self.first("depth") or self.depth
        self.between = info.get("floor_width") or min((f["floor_width"] for f in self.fs if f.get("floor_width")), default=None)
        self.feet = [[np.array(v[:2]) for v in (*(frames.point(self.view, p) for p in w["foot"]), frames.vector(self.view, w["into"]))]
                     for f in self.fs for w in f.get("info", {}).get("walls", [])]
        if not self.lean or not self.feet:
            self.refuse = "The angle or the place of the leaning walls is not known."
            return
        self.beside = needs.Around(part, self.view, {**self.op, "top": self.op["bottom"]}, {i for f in self.fs for i in f["faces"]}, self.real, step=0.5)

    def _along_feet(self, r):
        """Where the axis goes, without the ends: whether they are open is for Milling to see."""
        out = []
        for p, q, into in self.feet:
            long, back = math.dist(p, q), r * into / np.linalg.norm(into)
            t = np.linspace(min(0.5, r / long), 1 - min(0.5, r / long), max(2, int(long)))[:, None]
            out.append(p + t * (q - p) - back)
        return np.concatenate(out)

    def _t_slot(self, plan):
        f = next((f for f in self.fs if f["type"] == "t_slot"), None)
        if not f:
            self.refuse = "There is no T-slot among the features." if self.type == "t_slot_mill" else None
            return
        name, mouth = self.op["name"].upper(), max((frames.point(self.view, p)[2] for p in f.get("at", [])), default=self.op["top"])
        self.width = f.get("neck_width")
        if self.op.get("info", {}).get("part") == "head" or self.type == "t_slot_mill" or any(w in name for w in ("HEAD", "T_SLOT", "TSLOT", "UNDERCUT")) \
                or self.op["top"] < mouth - 0.1:
            self.head, self.kinds = (f.get("head_width"), f.get("neck_width")), ["t_slot_cutter"]
            self.head_height = f.get("info", {}).get("head_height") or (self.depth if self.op["top"] < mouth - 0.1 else None)
            self.depth = round(float(max(self.depth, mouth - self.op["bottom"])), 4)
            if None in self.head:
                self.refuse = "The widths of the T-slot are not known."
        else:
            if not any(o["type"] == "t_slot_mill" and f["id"] in o["features"] for o in plan["operations"]):
                self.extra.append("this cuts the neck of the T-slot only; the head needs its own operation with a T-slot cutter")

    def pilot(self, plan, tools):
        """Before a boring or milling cut a drill need not have the size in the plan: if there is none, take the largest that leaves enough to cut."""
        size, mine = self.dia, set(self.op["features"])
        later = any(o["id"] > self.op["id"] and o["type"] in ("id_rough", "id_finish", "bore_mill") and not o.get("info", {}).get("drilled")
                    and mine & set(o["features"]) for o in plan["operations"])
        if self.refuse or not size or not (later or self.op.get("info", {}).get("pilot")) or any(abs(t["dia"] - size) <= t["info"].get("loose", 1e-3) for t in tools):
            return
        most = min([size, *(f[k] - 2 * PILOT for f in self.fs for k in ("dia", "dia2") if f.get(k))])
        for self.dia in sorted({t["dia"] for t in tools if t["dia"] <= most + 1e-6 and "loose" not in t["info"]}, reverse=True):
            if any(t["dia"] == self.dia and not any(self.failures(t)) for t in tools):
                self.planned = size
                return
        self.dia = size

    def _chamfer(self):
        op, info = self.op, self.op.get("info", {})
        hole = any(f["type"] == "hole" for f in self.fs)
        self.csink = op.get("dia") or (self.first("csink_dia") if hole else None)               # a hole can have one at each end
        if not self.csink:
            self.angle, self.chamfer = 2 * (self.first("angle") or 45), self.first("width") or op["top"] - op["bottom"]
            return
        self.angle, self.mouth = info.get("angle") or self.first("csink_angle") or 90, info.get("hole_dia") or self.first("dia")
        if not self.mouth:
            self.refuse = "The diameter of the hole under the countersink is not known."
            return
        self.chamfer = (self.csink - self.mouth) / 2
        # a pointed cutter goes down past its cone into the hole, so the hole must be deep enough; None: it is through or not known
        f = next((f for f in self.fs if f["type"] == "hole" and "depth" in f and abs(f.get("dia", 0) - self.mouth) < 1e-3), None)
        self.bottom = None if f is None or f.get("through") else f["depth"] + (self.mouth / 2 / math.tan(math.radians(f["tip"] / 2)) if "tip" in f else 0)

    def _tap(self):
        from .catalogue import tools
        taps = [t for t in tools() if t["kind"] == "tap"]
        self.dia, self.pitch = pitch_of(self.op, self.fs, taps)
        hole = self.first("dia")
        if self.pitch is None:                                              # the plan gave the hole, not the thread
            t = next((t for t in taps if abs(t["info"]["tap_drill"] - (hole or 0)) < 0.05), None)
            if t:
                self.dia, self.pitch = t["dia"], t["pitch"]
        if self.pitch is None:
            self.refuse = f"No ISO coarse thread belongs to a {hole:g} mm hole." if hole else "The thread is not known."

    # ---- limits: a list of (how far off, text) or None

    def suits(self, t):
        """Is the tool meant for this work at all? Silent, unlike a limit."""
        info = t["info"]
        if self.type == "face_turn":
            return "face" in info["uses"]
        if self.type in ("od_rough", "od_finish", "id_rough", "id_finish"):
            if info.get("hand") != self.op.get("info", {}).get("hand"):
                return False
            return self.type[3:] in info["uses"] and info["shape"] in SHAPES[self.type[3:]] and (self.fine or t["nose_r"] > info.get("fine", 0))
        if t["kind"] == "t_slot_cutter" and info.get("ring") and not self.bore_groove:
            return False
        if t["kind"] == "drill" and bool(info.get("flat")) != (self.type == "bore_mill"):
            return False
        if self.drilled and info.get("thin"):                               # for the floor of a drilled hole there are flat drills
            return False
        if self.type == "chamfer_mill" and info.get("plunge_only"):
            return bool(self.csink)
        if self.type.endswith("groove") and bool(info.get("round")) != bool(self.round):
            return False
        return self.material in info.get("for", [self.material])

    def failures(self, t):
        if self.type in ("face_turn", "od_rough", "od_finish", "id_rough", "id_finish"):
            return self._insert(t)
        if hasattr(self, "deep"):
            return self._plunge(t)
        if self.type in ("drill", "ream", "tap", "spot_drill"):
            return self._hole(t)
        return self._mill(t)

    def _bar(self, t):
        return [over(t["min_bore"], self.bore, f"needs a hole of {t['min_bore']:g} mm and there is one of {self.bore:g} mm"),
                over(self.deep, t["info"]["reach"], f"reaches {t['info']['reach']:g} mm and the cut ends {self.deep:g} mm deep")] \
            if "min_bore" in t else []

    def _insert(self, t):
        if self.type == "face_turn":
            return []
        p, free = self.profile, 180 - t["lead_angle"] - t["insert_angle"]
        sharp = SHARP_NOSE if p.sharp and self.type.endswith("finish") else None
        climb = t["lead_angle"] - 0.5 if t["lead_angle"] < 90 else None     # from 90 on it can turn a square shoulder
        return [over(p.rise, climb, f"turns a rise of {climb or 0:g} degrees and the profile rises by {p.rise:g} degrees at Z{p.rise_z or 0:g}"),
                over(t["nose_r"], sharp, f"would leave R{t['nose_r']:g} in a sharp inner corner, and at most R{SHARP_NOSE:g} is accepted"),
                over(t["nose_r"], p.fillet, f"has a nose radius of {t['nose_r']:g} mm and the smallest inner fillet is {p.fillet or 0:g} mm"),
                over(p.slope, free, f"clears a fall of {free:g} degrees behind its nose and the profile falls by {p.slope:g} degrees "
                                    f"at Z{p.slope_z or 0:g}"),
                over(self.ahead, free, f"clears {free:g} degrees behind its nose and a higher place in front of the cut needs {self.ahead:g} degrees"),
                *self._bar(t)]

    def _plunge(self, t):
        if self.type.endswith("thread"):
            lo, hi = t["info"]["pitches"]
            return [over(self.pitch, hi, f"cuts pitches up to {hi:g} mm, not {self.pitch:g} mm"),
                    over(lo, self.pitch, f"cuts pitches from {lo:g} mm, not {self.pitch:g} mm"), *self._bar(t)]
        misfit = self.type != "cutoff" and not all(g.fits(t["width"], t["nose_r"]) for g in self.grooves)
        stand = getattr(self, "stand", 0) if self.depth <= t["max_depth"] else 0
        return [(max(0.1, t["width"] / self.width - 1), f"is {t['width']:g} mm wide and " + (
                    f"the groove is {self.width:g} mm at its floor" if t["width"] > self.width else "the deepest place of the groove has no level floor of that width")) if misfit else None,
                over(t["nose_r"], getattr(self, "round", None), f"has a radius of {t['nose_r']:g} mm and the floor of the groove has {getattr(self, 'round', 0) or 0:g} mm"),
                over(stand, t["max_depth"], f"reaches {t['max_depth']:g} mm and the shoulder beside the groove stands {stand:g} mm above its floor"),
                over(self.depth, t["max_depth"], f"cuts {t['max_depth']:g} mm deep and {self.depth:g} mm is needed"), *self._bar(t)]

    def _holder(self, t, path, deep, tip=0.0):
        """Shank and holder against the surface they stand over, the walls beside the cut and the chuck or vice."""
        low, out = self.op["bottom"] - tip, []
        body = ("shank", t.get("shank_dia", 0) / 2, t["info"].get("reach", t["stickout"]) if tip == 0 else t["flute_len"])
        if t["kind"] == "chamfer_mill":
            grow = math.tan(math.radians(t["point_angle"] / 2))
            if self.around.in_cone(path, low, t["tip_dia"] / 2, grow, t["dia"] / 2):
                out.append((1, f"is {t['dia']:g} mm wide, too wide for the walls beside the cut"))
        for part, radius, start in (body,
                                    ("holder", t["holder_dia"] / 2, t["stickout"])):
            top = self.around.height(path, radius) if len(path) else None
            need = max(deep + ROOM if part == "holder" else 0, 0 if top is None else round(top - low + ROOM, 2))
            beside = " beside higher walls" if top is not None and top - low > deep else ""
            out.append(over(need, start, f"has its {part} {start:g} mm above the tip and {need:g} mm is needed{beside}"))
            if self.grip.tilted and len(path):
                gap = self.grip.gap(path, low + start, radius)
                out.append((1 - gap / 10, f"has a {part} that would go {-gap:.1f} mm into the chuck or vice") if gap < 0 else None)
        return out

    def _hole(self, t):
        if self.type == "spot_drill":
            return [over(2 * self.depth, t["dia"], f"is too small for a spot {self.depth:g} mm deep"), *self._holder(t, self.spots, self.depth)]
        tip = t["dia"] / 2 / math.tan(math.radians(t["point_angle"] / 2)) if self.type == "drill" else 0
        deep, reach = round(self.depth + tip, 2), t["info"]["reach"]
        off = abs(t["dia"] - self.dia)
        return [(10 + off, f"is {t['dia']:g} mm and the hole is {self.dia:g} mm") if off > t["info"].get("loose", 1e-3) + 1e-6 else None,
                over(deep, reach, f"works {reach:g} mm deep and {deep:g} mm is needed"), *self._holder(t, self.spots, deep, tip)]

    def _mill(self, t):
        info, dia, corner = t["info"], t["dia"], t.get("corner_r", 0)
        reach, r = info.get("reach", t["stickout"]), dia / 2 + self.wall
        if self.type == "face_mill":                                        # layer by layer over the whole section, if nothing of the part stands there
            return self._holder(t, [], self.depth if self.stands else min(self.depth, cutting_data()["materials"][self.material]["face_mill"]["ap"]))
        if self.follows:                                                    # its tip runs up and down: Milling checks shank and holder move by move
            return [over(self.depth, reach, f"reaches {reach:g} mm and the cut is {self.depth:g} mm deep"),
                    over(dia / 2, self.hollow, f"has a radius of {dia / 2:g} mm, too big for the R{self.hollow or 0:g} hollow it follows")]
        if self.edge:                                                       # a rounded edge: the ball goes down until its side meets the wall
            deep, low = self.edge + dia / 2, self.depth
            return [over(deep, reach, f"reaches {reach:g} mm and {deep:g} mm is needed"),
                    over(deep, low, f"needs {deep:g} mm of depth beside the edge and there is {low:g} mm"), self._corner(r, dia),
                    *self._holder(t, self._path(r), deep, tip=deep - low)]
        out = [over(self.depth, reach, f"reaches {reach:g} mm and the cut is {self.depth:g} mm deep") if self.type != "chamfer_mill" else None]
        if self.type == "bore_mill":
            size = over(dia, RINGS * (self.dia - 2 * self.wall), f"is too big to go down on a helix in a {self.dia:g} mm bore")
            if self.drilled:
                size = over(dia, min(self.drilled, self.dia - 2 * self.wall) - FREE, f"is too big to go down freely in the drilled {self.drilled:g} mm hole")
                if self._plunges(t):
                    size = None
                elif t["kind"] == "drill":
                    size = 10 + abs(dia - self.drilled), f"is {dia:g} mm and the drilled hole is {self.drilled:g} mm"
            return [*out, (1 + abs(corner - self.floor), f"has a corner radius of {corner:g} mm and the floor has {self.floor:g} mm")
                    if not self._foot(corner) else None, size, *self._holder(t, self.spots, self.depth)]
        if self.type == "chamfer_mill":
            room = ((0.9 if self.csink else 1) * dia - t["tip_dia"]) / 2    # a countersink wider than the cutter is circled
            bad = abs(t["point_angle"] - self.angle) > 0.5
            out += [(5, f"has a {t['point_angle']:g} degree point and {self.angle:g} degrees is needed") if bad else None,
                    over(self.csink, dia, f"is smaller than the {self.csink or 0:g} mm countersink") if info.get("plunge_only") else None,
                    over(self.chamfer, room, f"cuts chamfers up to {room:g} mm and {self.chamfer:g} mm is needed")]
            r, corner = t["tip_dia"] / 2 + self.chamfer, 0
            if self.csink:
                deep = round((self.csink - t["tip_dia"]) / 2 / math.tan(math.radians(t["point_angle"] / 2)), 3)        # how far the tip goes down
                if self.csink > 0.9 * dia:
                    deep = min(deep, round((0.9 * dia - t["tip_dia"]) / 2 / math.tan(math.radians(t["point_angle"] / 2)), 3))   # circled
                return [*out, over(t["tip_dia"], self.mouth, f"has a {t['tip_dia']:g} mm tip, which does not go into the {self.mouth:g} mm hole"),
                        over(deep, self.bottom, f"has its tip {deep:g} mm deep for this rim and the hole ends at {self.bottom or 0:g} mm"),
                        *self._holder(t, self.spots, deep, tip=deep - self.depth)]
        elif self.bore_groove:
            way, high, deep = self.bore_groove
            w = np.linspace(0, math.tau, 36, endpoint=False)
            ring = np.concatenate([c + (self.dia - dia) / 2 * np.stack([np.cos(w), np.sin(w)], 1) for c in self.spots])
            return [*out, over(t["width"], high, f"is {t['width']:g} mm wide and the groove is {high:g} mm"),
                    over(dia, way - FREE, f"is {dia:g} mm wide, too wide to go down the {way:g} mm hole"),
                    over(deep + NECK, (dia - t["neck_dia"]) / 2, f"cuts {(dia - t['neck_dia']) / 2 - NECK:g} mm deep beside its neck and the groove is {deep:g} mm deep"),
                    *self._holder(t, ring, self.depth)]
        elif self.type == "dovetail_mill":
            path, slope = self._along_feet(dia / 2), 1 / math.tan(math.radians(t["angle"]))
            blocked = self.beside.in_cone(path, self.op["bottom"], dia / 2, -slope, dia / 2)
            return [*out, (5, f"has a flank of {t['angle']:g} degrees and the wall leans by {self.lean:g}") if abs(t["angle"] - self.lean) > LEAN + 1e-6 else None,
                    over(self.high, t["flute_len"], f"has a cone {t['flute_len']:g} mm high and the wall is {self.high:g} mm"),
                    over(self.high + NECK, reach, f"has its shank {reach:g} mm above the tip and the wall is {self.high:g} mm high"),
                    over(corner, SHARP_NOSE, f"would leave R{corner:g} at the foot of the wall, and at most R{SHARP_NOSE:g} is accepted"),
                    over(dia, self.between and self.between - FREE, f"is {dia:g} mm wide, too wide for the {self.between or 0:g} mm between the feet"),
                    (1, f"is {dia:g} mm wide, too wide for the place beside the wall") if blocked else None, *self._holder(t, path, self.depth)]
        elif self.head:
            head, neck = self.head
            side, play = (head - dia) / 2, (neck - t["neck_dia"]) / 2
            return [*out, over(dia, head, f"is wider than the {head:g} mm head of the slot"),
                    over(side, max(play, 0), f"has a {t['neck_dia']:g} mm neck, which hits the {neck:g} mm slot before the head is full width"),
                    over(neck, dia, f"is no wider than the {neck:g} mm neck"),
                    over(t["width"], self.head_height, f"is {t['width']:g} mm high and the head is {self.head_height or 0:g} mm"),
                    *self._holder(t, self._path(r), self.depth)]
        else:
            fl = self.floor
            if self.type == "surface_finish" or self.rest and fl == 0 and corner <= FOOT:
                pass
            elif not self._foot(corner) and not (self.type.endswith("rough") and corner > fl > 0):
                out.append((1 + abs(corner - fl), f"has a corner radius of {corner:g} mm and the floor has {fl:g} mm"))
        return [*out, self._corner(r, dia), *self._holder(t, self._path(r), self.depth)]

    def _plunges(self, t):
        """Just as wide as the drilled hole and cutting to its centre: straight down it takes out the cone. HSS ones may have a centre hole."""
        return self.drilled and abs(t["dia"] - self.drilled) < 1e-3 and abs(self.dia - self.drilled) < 1e-3 and not self.wall and not t["info"].get("hss")

    def _foot(self, corner):
        """Does the corner of the cutter fit the radius at the foot of the wall? A smaller one would cut into it."""
        over_by = corner - self.floor
        if self.type == "waterline_finish":                                 # small steps down a wall: any corner that stays inside the foot
            return over_by <= 1e-3
        return abs(over_by) <= 1e-3 or self.floor > 0 and 0 < over_by <= CLOSE_FOOT + 1e-6

    def _corner(self, r, dia):
        """Inner corners and narrow places. r = radius of the cutter and the material it leaves."""
        tight = None
        if not self.sharp and self.type != "chamfer_mill" and self.corner is not None:
            tight = over(dia / 2, self.corner, f"has a radius of {dia / 2:g} mm, too big for the {self.corner:g} mm inner corners")
        if not tight and self.ring:
            tight = over(2 * r, RINGS * self.ring, f"is {dia:g} mm wide, too wide to walk round in the {self.ring:g} mm bore")
        if not tight and self.width and self.type != "chamfer_mill":
            tight = over(2 * r, self.width, f"is {dia:g} mm wide, too wide for the {self.width:g} mm opening")
        if not tight and self.gap and 2 * r >= self.gap:
            left = f" with {self.wall:g} mm left on each wall" if self.wall else ""
            tight = (2 * r / self.gap - 0.99, f"is {dia:g} mm wide and does not pass the {self.gap:g} mm gap between the bosses{left}")
        touch = r if self.type == "chamfer_mill" else dia / 2
        if not tight and not self.loose and any(touch > w.widest + 1e-6 for w in self.walls):
            tight = (1, f"at {dia:g} mm is too wide to follow all the walls")
        return tight

    def _path(self, r):
        if self.ring:                                                       # round inside a bore
            w = np.linspace(0, math.tau, 37)[:-1]
            return np.concatenate([c + max(0, self.ring / 2 - r) * np.stack([np.cos(w), np.sin(w)], 1) for c in self.spots]) if len(self.spots) else self.spots
        return np.concatenate([w.path(r) for w in self.walls]) if self.walls else self.spots

    # ---- how well a tool suits, reasons and notes

    def _nose(self, t):
        nose, p = t["nose_r"], self.profile
        if self.type.endswith("finish"):
            if p.sharp:
                return 0.4 / nose                                           # the smallest leaves least in a sharp corner
            return {0.4: 0.9, 0.8: 1.0}.get(nose, 0.6) * (0.8 if nose == p.fillet else 1)
        return {0.8: 1.0, 1.2: 0.7}.get(nose, 0.6)

    def score(self, t):
        info = t["info"]
        if t["kind"] in ("turn_od", "turn_id"):
            use = "finish" if self.type.endswith("finish") else "rough"
            stiff = 1
            if "bar" in info:                                               # thick, but with room to come off the wall
                back = t["min_bore"] - 0.1 if info["bar"] == "solid" else (t["min_bore"] + t["shank_dia"]) / 2
                stiff = t["shank_dia"] ** 4 * (0.9 if info["bar"] == "E" else 1) * (1 if self.bore - back >= 0.8 else 0.1)
            fall, free = max(self.profile.slope, self.ahead), 180 - t["lead_angle"] - t["insert_angle"]
            close = 0.1 if self.type != "face_turn" and fall and free - fall < FLANK else 1           # only if no other insert can take over
            return SHAPES[use][info["shape"]] * self._nose(t) * stiff * close * (0.8 if t["lead_angle"] < 90 else 1)
        if t["kind"] in ("groove_od", "groove_id", "cutoff"):
            if self.type == "cutoff":
                return 1 / t["width"]                                       # wastes least material
            if self.round:                                                  # well inside the floor radius, so that it can follow it
                return math.exp(-2 * abs(math.log(t["width"] / (0.6 * self.round)))) * self._room(t)
            misses = max((g.misses(t["width"], t["nose_r"]) for g in self.grooves), default=0) > MISSES
            return t["width"] ** 1.5 * (0.6 if "DEEP" in t["catalogue"] else 1) * self._room(t) * (0.05 if misses else 1)
        if t["kind"].startswith("thread"):
            return self._room(t)
        if self.drilled and self._plunges(t):                               # second choice: it rubs along the wall. A flat drill is the third
            return (1e-6 if t["kind"] == "end_mill" else 1e-9) / t["stickout"] ** 3
        if t["kind"] in ("drill", "spot_drill"):
            if t["kind"] == "spot_drill":
                return 1 / abs(t["dia"] - (self.dia or 10) - 0.5)
            point = self.op.get("info", {}).get("point")                    # the cone drawn at the end of the hole: the nearest point leaves least of it
            off = 2 + 200 * abs(t["dia"] - self.dia) if "loose" in info else 0                       # an inch drill: only if no metric one does it, then the nearest
            return (1 + 1e-3 / t["flute_len"]) * math.exp((-abs(t["point_angle"] - point) / 5 if point else 0) - off)
        if t["kind"] == "face_mill":
            return 1 / self.passes(t) - t["dia"] * 1e-4                      # fewest passes, then the smallest
        if self.bore_groove:                                                # few times round, about 0.7 of the hole across, carbide before HSS, then the thickest
            way, high, _ = self.bore_groove
            return math.exp(-abs(math.log(t["dia"] / (0.7 * way)))) / math.ceil(high / t["width"] - 1e-6) * (0.7 if info.get("hss") else 1) * (1 + 0.01 * t["width"])
        if t["kind"] in ("t_slot_cutter", "dovetail_cutter"):               # the largest that fits, but carbide before HSS
            return t["dia"] * (0.7 if info.get("hss") else 1)
        if t["kind"] in ("reamer", "tap", "chamfer_mill"):
            return (0.4 if info.get("spare") else 1) * (100 / t["dia"] if info.get("plunge_only") else 1)
        if self.type in ("surface_finish", "waterline_finish"):             # a big one takes fewer passes, a small one gets further
            tight = self.hollow and t["dia"] / 2 > self.hollow - 0.05
            foot = self.floor - t["corner_r"] if self.type == "waterline_finish" else 0                  # best as round as the foot beside it
            size = 0.5 if self.type == "waterline_finish" and self.floor else 2                          # beside a foot, rather the cutter at hand
            return math.exp(-size * abs(math.log(t["dia"] / (10 if self.edge else 12))) - 4 * foot) / t["stickout"] * (0.3 if tight else 1)
        if self.sharp:
            wide = self.loose and any(t["dia"] / 2 > w.widest for w in self.walls)
            return math.exp(-4 * abs(math.log(t["dia"] / self.target))) * math.sqrt(10 / t["stickout"]) * (0.05 if info.get("rare") else 1) * (0.1 if wide else 1)
        r = t["dia"] / 2 + self.wall
        # better if the cutter does not fill an inner corner or a slot, also with the material left for finishing
        snug = self.corner and r > self.corner - 0.05 or self.width and 2 * r > self.width - 0.1 or any(r > w.widest for w in self.walls)
        stiff = min(t["dia"], 20) ** 4 / t["stickout"] ** 3
        if self.type == "bore_mill" and 2 * t["dia"] < self.dia:
            stiff *= 0.7                                                    # needs more than one ring
        stiff /= 1 + 5 * max(0, t["corner_r"] - self.floor)                 # roughing: leave little on a floor radius
        stiff *= 0.1 if self.rest and t["corner_r"] > self.floor else 0.2 if t["corner_r"] > self.floor + 1e-3 and not self.type.endswith("rough") else 1
        return stiff * (0.05 if snug else 1) * (0.05 if info.get("rare") else 1)

    def _room(self, t):
        """A thick bar is good, but it must also come off the wall: in a bore of its smallest size it can hardly move."""
        if "min_bore" not in t:
            return 1
        return t["shank_dia"] ** 0.5 * (1 if self.bore >= t["min_bore"] + 1 else 0.1)

    def passes(self, t):
        """Side by side passes of a face mill: it overhangs a little when one is enough, else overlaps by a third."""
        return 1 if t["dia"] >= 1.2 * self.width else math.ceil(self.width / (0.67 * t["dia"]))

    def reason(self, t):
        kind, info = t["kind"], t["info"]
        if self.type == "face_turn":
            return "Stiff 80 degree insert, usual for facing"
        if kind in ("turn_od", "turn_id"):
            p = self.profile
            text = f"{'Left-hand ' if info.get('hand') else ''}{t['insert_angle']:g} degree insert, nose {t['nose_r']:g} mm"
            text += ", feeds from the chuck to the free end" if info.get("hand") else ""
            text += f" inside the {p.fillet:g} mm fillet" if p.fillet else ""
            text += f", clears the {p.slope:g} degree fall of the profile" if p.slope else ""
            text += f", passes under the higher place in front of the cut, {self.ahead:g} degrees behind its nose" if self.ahead > p.slope else ""
            return text + (f"; goes into the {self.bore:g} mm hole and reaches {self.deep:g} mm" if "min_bore" in t else "")
        if kind in ("groove_od", "groove_id"):
            if self.round:
                return f"Full-radius insert, {t['width']:g} mm wide, to follow the R{self.round:g} floor {self.depth:g} mm deep"
            same = "as wide as the groove" if abs(t["width"] - self.width) < 1e-3 else f"widest that fits the {self.width:g} mm groove"
            beside = f" and the shoulder {self.stand:g} mm above its floor" if self.stand > self.depth else ""
            return f"Insert {same}, deep enough for {self.depth:g} mm{beside}"
        if kind == "cutoff":
            return f"Narrowest blade that reaches {self.depth:g} mm to the centre"
        if kind.startswith("thread") or kind == "tap":
            return f"Fits the {self.pitch:g} mm pitch" + (f" of M{self.dia:g}" if self.dia else "")
        if kind in ("drill", "reamer") and not info.get("flat"):
            off = t["dia"] - self.dia
            size = f"Pilot, the largest standard size under the planned {self.planned:g} mm that leaves enough to cut" if self.planned else "Size of the hole" if abs(off) <= 1e-3 else f"Inch size {info['inch']}, {abs(off):.4f} mm {'larger' if off > 0 else 'smaller'} than the {self.dia:g} mm hole"
            return f"{size}, long enough for {self.depth:g} mm" + (f" ({info['standard']})" if "standard" in info else "")
        if kind == "spot_drill":
            return "90 degree point, wide enough for the spot"
        if kind == "face_mill":
            n = self.passes(t)
            return f"Covers the {self.width:g} mm face in {n} pass{'es side by side' if n > 1 else ''}"
        if kind == "chamfer_mill":
            if self.csink:
                return f"{t['point_angle']:g} degree point for the {self.csink:g} mm countersink of a {self.mouth:g} mm hole"
            return f"{t['point_angle']:g} degree point, edge long enough for {self.chamfer:g} mm"
        if self.bore_groove:
            way, high, deep = self.bore_groove
            n = math.ceil(high / t["width"] - 1e-6)
            return (f"Goes down the {way:g} mm hole and cuts the {high:g} mm wide groove in {n} round{'s' if n > 1 else ''}; its {t['neck_dia']:g} mm neck "
                    f"leaves room for {deep:g} mm of depth")
        if kind == "dovetail_cutter":
            room = f", passes between the feet {self.between:g} mm apart" if self.between else ""
            return f"Flank of {t['angle']:g} degrees like the wall, cone {t['flute_len']:g} mm high for {self.high:g} mm{room}"
        if kind == "t_slot_cutter":
            return f"Fills the {self.head[0]:g} mm head and its {t['neck_dia']:g} mm neck passes the {self.head[1]:g} mm slot"
        text = f"D{t['dia']:g}"
        if self.type == "bore_mill":
            text += (f" goes straight down the drilled {self.drilled:g} mm hole and squares its floor" if self._plunges(t) else
                     f" goes down freely in the drilled {self.drilled:g} mm hole and mills its floor" if self.drilled else
                     f" can go down on a helix in the {self.dia:g} mm bore") + (f", has its R{self.floor:g} floor radius" if self.floor else "")
        elif self.edge:
            text += f" ball rolls over the {self.edge:g} mm rounding" + (f" and fits its {self.corner:g} mm inner corners" if self.corner else "")
        elif self.follows:
            text += " ball follows the given faces" + (f" and fits their R{self.hollow:g} hollow" if self.hollow else "")
        elif self.type == "surface_finish":
            text += " ball: large enough for few passes, small enough to get close to the foot of the surface"
        elif self.tight_places:
            text += " is a compromise: no cutter gets into the tightest places of the outline, so material stays there. It"
        elif self.sharp and self.type.endswith("finish"):
            text += f" leaves R{t['dia'] / 2:g} in the inner corners, which are drawn sharp and cannot be milled sharp; a smaller one would bend. It"
        elif self.sharp:
            text += " opens the space for a smaller cutter in the sharp corners"
        elif self.corner:
            text += f" (radius {t['dia'] / 2:g}) fits the {self.corner:g} mm inner corners"
        elif self.ring:
            text += f" can walk round in the {self.ring:g} mm bore"
        elif self.gap:
            text += f" passes the {self.gap:g} mm gap between the bosses"
        elif self.width:
            text += f" fits the {self.width:g} mm opening"
        else:
            text += ": no inner corner limits the size"
        slim = info.get("reach", 0) > 3.5 * t["dia"]
        return f"{text} {'reaches' if text.endswith('It') else 'and reaches'} {self.depth:g} mm" + (", slowed down because it is long" if slim else "")

    def info(self, t):
        """assignment.info"""
        notes = self.notes(t)
        left = {"leaves_corner_r": t["dia"] / 2} if getattr(self, "sharp", False) and self.type.endswith("finish") else {}
        return {**left, **({"notes": notes} if notes else {})}

    def notes(self, t):
        out = list(self.extra)
        if self.type.endswith("finish") and t["kind"] in ("turn_od", "turn_id") and self.profile.sharp:
            where = ", ".join(f"Z{z:g}" for z in dict.fromkeys(round(z, 3) for z in self.profile.sharp))
            out.append(f"leaves R{t['nose_r']:g} in the sharp inner corners at {where}")
        if t["kind"].startswith("groove") and not self.round:
            out.append(f"leaves about R{t['nose_r']:g} in the corners of the groove")
        if t["kind"] == "bull_mill" and self.rest and t["corner_r"] > self.floor:
            out.append(f"leaves R{t['corner_r']:g} at the foot of the walls; no square cutter reaches this deep into the corners")
        elif t["kind"] == "bull_mill" and self.type.startswith(("pocket", "bore", "slot", "contour", "area")) and self.floor + 1e-3 < t["corner_r"] <= self.floor + 0.11:
            out.append(f"R{t['corner_r']:g} instead of the R{self.floor:g} drawn at the foot of the walls, the nearest that is sold")
        if t["kind"] == "dovetail_cutter":
            size, tip = t["info"]["measured_dia"], t["corner_r"]
            out.append(f"measure the cutter: {size:g} mm across its tips is expected, and the program assumes a tip radius of {tip:g}"
                       + (", which the maker does not state" if t["info"].get("assumed") else "") +
                       f"; with a sharper tip up to {(t['dia'] - size) / 2:.2f} mm stays on each leaning wall, with a rounder one the wall is cut too deep")
        if t["kind"] == "chamfer_mill" and t["info"].get("assumed"):
            out.append(f"measure the flat at the tip of the countersink: the program assumes {t['tip_dia']:.2f} mm, with a smaller one the rim gets smaller")
        if t["kind"] == "reamer":
            out.append("reaming needs a hole drilled 0.1 to 0.3 mm smaller")
        return out


def _ends(part, axis):
    return part["envelope"]["min"][axis], part["envelope"]["max"][axis]
