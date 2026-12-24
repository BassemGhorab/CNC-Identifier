"""Milling plan for a part cut from plate or block in two setups.

Setup 1 holds the lowest part of the stock and makes everything but the second end; setup 2 grips finished faces and takes
the rest off. A plain outline keeps its contour operations; with steps, open slots or ears one area operation clears it all.
"""
import math

import numpy as np

from .common import EPS, SIZES, Operations, Side, at_least, end_of, num, standard, tip
from .live import BODY, FACE, Cut, Live, Refuse, axial, is_closed, remains

RULE = SIZES["milling"]
UP = {"B": 0, "C": 0}
ALONE = ("hole", "t_slot", "chamfer", "fillet")


def _facing(f):
    """Direction of the tool that makes a flat face."""
    return [-v for v in f["normal"]]


def order(f):
    """Pockets from the top down, then holes: what lies inside another one comes after it, else the larger first."""
    start = -f["at"][0][2] * (1 if f.get("dir", [0, 0, -1])[2] <= 0 else -1) if "at" in f else 0
    return f["type"] == "hole", "parent" in f, start if f["type"] != "hole" else 0, -f.get("dia", 0)


class Milling:
    def __init__(self, part, features, tap):
        self.part, self.features, self.tap = part, features, tap
        self.length, self.not_planned, self.notes = -part["envelope"]["min"][2], [], []
        self.fs = []
        for f in features["features"]:
            f = {**f, "dir": _facing(f)} if f["type"] == "flat_face" and "normal" in f else f
            why = self.refusal(f)
            if why:
                self.refuse(f, why)
            else:
                self.fs.append(f)
        # the end with the deeper features goes first, while the part is held by stock that is removed later
        self.side = Side(self.length, self.own_depth("front") >= self.own_depth("back"))
        self.ends = {n: [f["id"] for f in self.fs if end_of(f, self.length) == e] for n, e in ((1, self.side.first), (2, self.side.second))}
        self.cut_to = min(self.length, RULE["max_depth"])       # depth of the outside made in setup 1
        self.live = Live(part, features, self.side, RULE["face_allowance"] + 1, tap, self.cut_to if self.cut_to < self.length else math.inf)

    def refuse(self, f, why):
        self.not_planned.append({"feature": f["id"], "reason": why})

    def refusal(self, f):
        kind = f["type"].replace("_", " ")
        if f["type"] == "freeform_surface":
            return None if axial(f) else "This surface is not open to a single end of the part; not planned yet."
        if any(k not in f for k in ("at", "dir")) or f["type"] not in ("flat_face", "angled_face", "flat") and "depth" not in f:
            return f"The size or position of this {kind} is missing."
        return None

    def own_depth(self, end):
        """How deep the features go that can only be cut from this end."""
        live, deepest = Live(self.part, self.features, Side(self.length, end == "front"), 0), 0.0
        for f in self.fs:
            if f["type"] == "freeform_surface" and (f["dir"][2] < 0) == (end == "front"):
                deepest = max(deepest, -live.side.z(f["z"][0 if end == "back" else 1]))
            elif f["type"] == "angled_face" and (f["dir"][2] < 0) == (end == "front"):
                deepest = max(deepest, 1.0)
            elif axial(f) and "depth" in f and f["type"] != "outer_profile" and live.tilt(1, f["dir"]) < 0:
                _, start, stop = live.depths(f)
                if live.options(f)[0] == 1 and len(live.options(f)) == 1:
                    deepest = max(deepest, stop + (tip(f["dia"], f["tip"]) if "tip" in f else 0))
                deepest = max(deepest, start + f.get("cbore_depth", 0))
        return deepest

    # ---- cuts

    def body(self):
        """[(setup, Cut)] of the outside, and of everything that one tool from the end clears along with it."""
        out, side, rule = [], self.side, RULE
        level = {n: 0.0 if self.ends[n] else None for n in (1, 2)}              # None: the raw stock is not faced
        areas, surfaces, outlines = {1: [], 2: []}, {1: [], 2: []}, []
        for f in self.fs:
            if end_of(f, self.length) or f["type"] in ALONE or is_closed(f) or not axial(f):
                continue
            n = 1 if self.live.tilt(1, f["dir"]) < 0 else 2
            if f["type"] == "freeform_surface":
                surfaces[n].append(f)
            elif f["type"] == "outer_profile" and f.get("contour", {}).get("closed"):
                outlines.append(f)
            else:
                areas[n].append(f)

        def pair(n, kind, fs, top, bottom, rank=BODY, floor=0.0):
            low = bottom - rule["cutter_clearance"]
            name, ids = kind.upper(), [f["id"] for f in fs]
            return [(n, Cut(rank, f"{kind}_rough", f"{name}_ROUGH", ids, UP, top, bottom, low, {"leave": {**rule["leave"], "floor": floor}})),
                    (n, Cut(rank, f"{kind}_finish", f"{name}_FINISH", ids, UP, top, bottom, low))]

        def deepest(n, fs):
            view = self.live.view(n, [0, 0, -1.0 if (n == 1) == side.front_first else 1.0])[1]
            return min(view(f["at"][0])[2] - (0 if f["type"] == "flat_face" else f["depth"]) for f in fs)

        # the outline reaches from end to end in most parts; a long one is shared between the setups
        spans = [sorted((-side.z(f["at"][0][2]), -side.z(f["at"][0][2] + f["depth"] * f["dir"][2]))) for f in outlines]
        merged = areas[1] and not surfaces[1]
        for f, (a, b) in [] if merged else list(zip(outlines, spans)):
            low = min(b, self.cut_to)
            out += pair(1, "contour", [f], level[1] if a < EPS else -a, -low - (rule["overcut"] if b > self.cut_to - EPS else 0))
        if merged:
            low = min(-max([b for _, b in spans], default=0), deepest(1, areas[1]))
            low = -self.cut_to if low < -self.cut_to else low
            made = pair(1, "area", [*outlines, *areas[1]], level[1], low - (rule["overcut"] if low < -self.cut_to + EPS else 0),
                        floor=rule["leave"]["floor"])
            out += [*made, *remains(made, areas[1])]
        rest = [f for f, (_, b) in zip(outlines, spans) if b > self.cut_to + EPS]
        if areas[2] or rest:
            low = min([deepest(2, areas[2])] if areas[2] else [0.0])
            low = min(low, -(self.length - self.cut_to) - rule["overcut"] if rest else 0)
            made = pair(2, "area" if areas[2] else "contour", [*rest, *areas[2]], level[2], low, floor=rule["leave"]["floor"] if areas[2] else 0)
            out += [*made, *remains(made, areas[2])]
        for n in (1, 2):
            if surfaces[n]:
                out += self.surface(n, surfaces[n], areas[n], level[n], deepest)
        return out

    def surface(self, n, surfaces, areas, top, deepest):
        """Free form: clear in levels, finish the flat floors, then the surface with a ball and its foot with an end mill."""
        local = lambda z: self.side.z(z) if n == 1 else -self.length - self.side.z(z)       # noqa: E731
        spans = {f["id"]: sorted((local(z) for z in f["z"]), reverse=True) for f in surfaces}
        low = min([z[1] for z in spans.values()] + ([deepest(n, areas)] if areas else []))
        clear, rough = RULE["cutter_clearance"], [f["id"] for f in [*areas, *surfaces]]
        out = [(n, Cut(BODY - 0.5, "area_rough", "AREA_ROUGH", rough, UP, top, low, low - clear, {"leave": dict(RULE["leave"])}))]
        if areas:
            start = max(self.live.view(n, f["dir"])[1](f["at"][0])[2] - f.get("depth", 0) for f in areas) + RULE["leave"]["floor"]
            out.append((n, Cut(BODY + 0.5, "area_finish", "FLOOR_FINISH", [f["id"] for f in areas], UP, start, low, low - clear)))
        for i, (a, b) in spans.items():
            out.append((n, Cut(BODY + 0.6, "surface_finish", "SURFACE_FINISH", [i], UP, a, b, b - clear)))
            out.append((n, Cut(BODY + 0.7, "waterline_finish", "FOOT_FINISH", [i], UP, min(a, b + RULE["foot"]), b, b - clear)))
        return out

    def singles(self, forced):
        """[(setup, Cut)] of the features that are cut one by one. `forced`: ids that must not go to setup 2."""
        out = []
        for f in sorted(self.fs, key=order):
            alone = f["type"] in ALONE or is_closed(f) or not axial(f)
            if end_of(f, self.length) or not alone or f["type"] == "freeform_surface":
                continue
            try:
                ways = self.live.options(f)
                if not ways:
                    raise Refuse("No setup reaches this direction.")
                made = {n: self.live.plan(f, n) for n in ways}
                n = ways[0]
                if not axial(f) and len(ways) == 2:             # the raw stock gets longer for a tool that comes low
                    lowest = {n: min(c.low for _, c in made[n]) for n in ways}
                    if lowest[1] < -self.length - 1.5 and lowest[2] >= at_least(RULE["min_grip_finished"], self.length) - self.length:
                        n = 2
                if n == 2 and f["id"] in forced and 1 in ways:
                    n = 1
                out += made[n]
            except Refuse as why:
                self.refuse(f, str(why))
        return out

    # ---- holding

    def grip(self, low):
        """Two parallel faces for the vice in setup 2. `low`: height in that setup that the jaws must stay below.

        -> (long enough, area, distance, [z, z] in the local frame) or None. Jaws never press on the walls of an open slot."""
        limit = -self.length - low                              # local: the jaws end above (in front of) this height
        need = at_least(RULE["min_grip_finished"], self.length)
        planes = [g for g in self.part["faces"] if g["surface"] == "plane" and "normal" in g and abs(g["normal"][2]) < EPS]
        slots = {i for f in self.features["features"] if f["type"] in ("slot", "t_slot") and not is_closed(f) for i in f["faces"]}
        holes = [f for f in self.features["features"] if f["type"] == "hole" and not axial(f) and "dia" in f]
        found = []
        for i, a in enumerate(planes):
            for b in planes[i + 1:]:
                n = np.array(a["normal"])
                if n @ b["normal"] > -0.99999:
                    continue
                width = n @ a["origin"] + np.dot(b["normal"], b["origin"])
                if width < 3:                                   # the space of a slot, or a sliver
                    continue
                along, zs = [], []
                for g in (a, b):
                    c = np.array([[g["box"][j][0], g["box"][k][1]] for j in (0, 1) for k in (0, 1)]) @ [-n[1], n[0]]
                    along.append((c.min(), c.max()))
                    zs.append(sorted((self.side.z(g["box"][0][2]), self.side.z(g["box"][1][2]))))
                span = min(s[1] for s in along) - max(s[0] for s in along)
                bottom, top = max(z[0] for z in zs), min(z[1] for z in zs)
                bottom = max(bottom, -self.cut_to)
                high, deep = n @ a["origin"] + 0.01, 0.01 + np.dot(b["normal"], b["origin"])
                bad = []                                        # walls of a slot between the jaws, or anything in their way
                for g in planes:
                    if abs(n @ g["normal"]) > 0.9999:
                        level = n @ g["origin"]
                        if level > high or -level > deep or g["id"] in slots and -deep + 0.02 < level < high - 0.02:
                            bad.append(sorted((self.side.z(g["box"][0][2]), self.side.z(g["box"][1][2]))))
                for top, bottom in _without((top, bottom), bad):
                    top -= 0 if top > -EPS else 0.5
                    hard = math.ceil(num(2 * max(limit, bottom))) / 2
                    wish = hard + RULE["jaw_clearance"] - RULE["cutter_clearance"]
                    end = wish if top - wish >= need else hard
                    top = min(top, end + RULE["jaw_height"])
                    if span > 3 and top - end >= 3 - EPS:
                        bent = any(f["dia"] > RULE["squeezed_bore"] * width and abs(np.dot(f["dir"], n)) < 0.7
                                   and top > self.side.z(f["at"][0][2]) > end for f in holes)
                        area = span * (top - end) * (0.3 if bent else 1)
                        found.append((bool(top - end >= need - EPS), num(area), num(width), [num(top), num(end)]))
        return max(found, default=None)

    # ---- everything together

    def plan(self):
        forced, side, rule, length = set(), self.side, RULE, self.length
        body, count = self.body(), len(self.not_planned)
        while True:
            del self.not_planned[count:]
            cuts = [*body, *self.singles(forced)]
            for n in (1, 2):
                if self.ends[n]:
                    cuts.append((n, Cut(FACE, "face_mill", "FACE_MILL", self.ends[n], UP, None, 0.0, -rule["cutter_clearance"])))
            keep = at_least(rule["min_grip_finished"], length)
            deep = {i for n, c in cuts if n == 2 and c.low < keep - length for i in c.features}
            movable = {f["id"] for f in self.fs if "at" in f and f["type"] == "hole" and 1 in self.live.options(f)}
            if deep & movable <= forced:
                break
            forced |= deep & movable
        for f in [f for f in self.fs if f["id"] in deep]:
            self.refuse(f, "It is too deep to cut from the second side above the vice jaws.")
        cuts = [(n, c) for n, c in cuts if not deep & set(c.features)]

        # stock: the jaws of setup 1 stay below the deepest cutter, the tips of the drills and the holders of tilted tools
        lo, hi = self.part["envelope"]["min"], self.part["envelope"]["max"]
        top = rule["face_allowance"]
        jaws = math.ceil(num(-2 * min([-self.cut_to - rule["cutter_clearance"], *(c.low for n, c in cuts if n == 1)]))) / 2
        need = max(top + jaws + at_least(rule["min_grip"], length), 2 * top + length)
        thick = standard("plate", need, self.notes)
        rest, step = num(thick - top - length), SIZES["sawn_step"]
        size = [math.ceil(num(hi[i] - lo[i] + 2 * rule["side_allowance"]) / step) * step for i in (0, 1)]
        low = [(lo[i] + hi[i] - size[i]) / 2 for i in (0, 1)]
        z = sorted((side.z(top), side.z(-length - rest)))
        form = "plate" if 3 * length <= min(hi[i] - lo[i] for i in (0, 1)) else "block"
        stock = {"form": form, "min": [num(low[0]), num(low[1]), z[0]], "max": [num(low[0] + size[0]), num(low[1] + size[1]), z[1]]}

        ops = Operations()
        for n, raw in ((1, float(top)), (2, rest)):
            mine = [c for m, c in cuts if m == n]
            opened = any(c.rank in (FACE, BODY, BODY - 0.5) for c in mine)
            for c in mine:
                if c.top is None or c.plane["B"] == 0 and abs(c.top) < EPS and not opened:
                    c.top = raw
            ops.add_cuts(n, mine)

        used = {o["setup"] for o in ops}
        setups = [side.setup(1, "vice", [-jaws, -length - rest], f"raw sides of the lowest {num(length + rest - jaws):g} mm of the stock")]
        notes = self.notes
        notes.append(f"Stock is a {form} {thick} mm thick, sawn to {size[0]} x {size[1]} mm: {top} mm to face at the {side.first}, "
                     f"{rest:g} mm at the {side.second} to hold it by, {num((size[0] - hi[0] + lo[0]) / 2):g} and "
                     f"{num((size[1] - hi[1] + lo[1]) / 2):g} mm on the sides.")
        notes.append(f"Setup 1 holds the lowest {num(length + rest - jaws):g} mm of the raw stock in a vice, below every tool.")
        if 2 in used:
            limit = min(c.low for n, c in cuts if n == 2)
            grip = self.grip(limit)
            if grip:
                enough, _, width, zone = grip
                text = f"finished faces {width:g} mm apart, over {num(zone[0] - zone[1]):g} mm of height"
            else:
                zone, enough, text = [0, -min(math.floor(num(2 * (length + limit))) / 2, rule["jaw_height"])], True, "finished outline, in soft jaws made to its shape"
            setups.append(side.setup(2, "vice", zone, text))
            notes.append(f"For setup 2 the part is turned over by hand and held in a vice on its {text}.")
            if not enough:
                notes.append("That grip in setup 2 is short for the height of the part; check it, or use special jaws.")
        return {"stock": stock, "setups": [s for s in setups if s["id"] in used], "operations": list(ops),
                "not_planned": self.not_planned, "notes": notes}


def _without(span, gaps):
    """A (top, bottom) range with other ranges taken out."""
    out = [span]
    for low, high in gaps:
        out = [p for t, b in out for p in ((t, max(b, high)), (min(t, low), b)) if p[0] - p[1] > EPS]
    return list(dict.fromkeys(out))


def plan(part, features, tap=False):
    return Milling(part, features, tap).plan()
