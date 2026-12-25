"""Milling plan for a part cut from plate or block in two setups.

Setup 1 holds the lowest part of the stock and makes everything but the second end; setup 2 grips finished faces and takes
the rest off. A plain outline keeps its contour operations; with steps, open slots or ears one area operation clears it all.
"""
import math
from dataclasses import replace

import numpy as np

from ..contracts import schemas
from .common import EPS, Failures, SIZES, Operations, Side, at_least, best_of, clear_of_jaws, end_of, num, standard, tip
from .live import AREA_FINISH, BODY, FACE, Cut, Live, Refuse, along_outline, as_wall, at_mouth, axial, channel, hollow, is_closed, remains, upright

RULE = SIZES["milling"]
UP = {"B": 0, "C": 0}
ALONE = ("hole", "t_slot", "dovetail", "chamfer", "fillet", "id_groove")


def _facing(f):
    """Direction of the tool that makes a flat face."""
    return [-v for v in f["normal"]]


def order(f):
    """Pockets from the top down, then holes: what lies inside another one comes after it, else the larger first."""
    start = -f["at"][0][2] * (1 if f.get("dir", [0, 0, -1])[2] <= 0 else -1) if "at" in f else 0
    return f["type"] == "hole", "parent" in f, start if f["type"] != "hole" else 0, -f.get("dia", 0)


class Milling:
    def __init__(self, part, features, tap, swap=False, failed=Failures()):
        """swap: the other end first than the depth of the features suggests."""
        self.part, self.features, self.tap = part, features, tap
        self.length, self.not_planned, self.notes = -part["envelope"]["min"][2], [], []
        self.fs, self.by_copy, self.notched = [], set(), set()                       # by_copy: features whose copies go to different setups
        whole = any(f["type"] == "outer_profile" and axial(f) and f.get("contour", {}).get("closed") for f in features["features"])
        for f in features["features"]:
            f = {**f, "dir": _facing(f)} if f["type"] == "flat_face" and "normal" in f else f
            if whole and along_outline(f, part["faces"]):       # a notch in the outline, seen from the side
                f = {**as_wall(f, part["faces"]), "dir": [0.0, 0.0, -1.0]}
                self.notched.add(f["id"])
            f = at_mouth(f, part["faces"])
            f = as_wall(f, part["faces"]) if upright(f, part["faces"]) else self.rounded_edge(f)
            why = self.refusal(f)
            if why:
                self.refuse(f, why)
            else:
                self.fs.append(f)
        # the end with the deeper features goes first, while the part is held by stock that is removed later
        self.side = Side(self.length, (self.own_depth("front") >= self.own_depth("back")) != swap)
        self.contact, self.sound = 0.0, True                    # what the jaws of setup 2 get hold of
        self.ends = {n: [f["id"] for f in self.fs if end_of(f, self.length) == e] for n, e in ((1, self.side.first), (2, self.side.second))}
        self.cut_to = min(self.length, RULE["max_depth"])       # depth of the outside made in setup 1
        if failed.alone(("area_rough", "contour_rough"), [f["id"] for f in self.fs if f["type"] == "outer_profile"]):
            self.cut_to = min(self.cut_to, max(self.length / 2 + RULE["halves_meet"], RULE["least_shared"]))         # no cutter is that long
        self.live = Live(part, features, self.side, RULE["face_allowance"] + 1, tap, self.cut_to if self.cut_to < self.length else math.inf, failed)

    def rounded_edge(self, f):
        """A round wall across the main axis that runs into an end of the part: a cutter from the side would have no room
        in the raw stock behind that end, so it is made like a free-form surface, half from the front and half from the back."""
        if f["type"] != "outer_profile" or axial(f) or "at" not in f:
            return f
        zs = [z for g in self.part["faces"] if g["id"] in f["faces"] for z in (g["box"][0][2], g["box"][1][2])]
        if not zs or min(zs) > 1 - self.length and max(zs) < -1:
            return f
        if min(zs) > 1 - self.length or max(zs) < -1:           # only at one end: that end goes first and is open
            return f
        mid = up = down = f["at"][0][2]
        if np.ptp([p[2] for p in f["at"]]) > EPS:               # separate pieces at both ends
            mid, spans = (min(zs) + max(zs)) / 2, list(zip(zs[::2], zs[1::2]))
            up, down = min((a for a, b in spans if a + b > 2 * mid), default=mid), max((b for a, b in spans if a + b < 2 * mid), default=mid)
        ways = [(d, end) for d, end, there in (([0, 0, -1.0], max(up, mid), max(zs) > mid + EPS), ([0, 0, 1.0], min(down, mid), min(zs) < mid - EPS)) if there]
        return {**f, "type": "freeform_surface", "dir": ways[0][0], "z": [max(zs), min(zs)],
                "info": {"dirs": [d for d, _ in ways], "levels": [z for _, z in ways]}}

    def refuse(self, f, why):
        self.not_planned.append({"feature": f["id"], "reason": why})

    def refusal(self, f):
        kind = f["type"].replace("_", " ")
        if f["type"] in schemas.TURNED and not (f["type"] == "id_groove" and "at" in f and "dir" in f):
            return f"This {kind} needs a lathe, and the half-section of the part is not known."
        if f["type"] == "freeform_surface":
            return None if self.dirs(f) else "No tool sees the whole of this surface."
        if any(k not in f for k in ("at", "dir")) or f["type"] not in ("flat_face", "angled_face", "flat") and "depth" not in f:
            return f"The size or position of this {kind} is missing."
        return None

    @staticmethod
    def dirs(f):
        """Directions of the tool that together see a free-form surface."""
        return f.get("info", {}).get("dirs") or [d for d in [f.get("dir")] if d]

    def seen(self, f, side):
        """[(setup, top, lowest height it sees)] of a free-form surface for its directions along Z, heights in that setup."""
        info, high, out = f.get("info", {}), sorted(f["z"], reverse=True), []
        round_ = [g["origin"][2] for g in self.part["faces"] if g["id"] in f["faces"] and "origin" in g and (
            g["surface"] in ("sphere", "torus") or g["surface"] == "cylinder" and abs(g["axis"][2]) < EPS)]
        for i, d in enumerate(self.dirs(f)):
            if abs(d[2]) < 0.9999:
                continue
            down = d[2] < 0
            low = high[down]
            if "levels" in info:
                low = info["levels"][i]
            elif round_ and len(self.dirs(f)) > 1:              # the widest place
                low = min(round_) if down else max(round_)
            n = 1 if down == side.front_first else 2
            out.append((n, *(side.z(z) if n == 1 else num(-self.length - side.z(z)) for z in (high[not down], low))))
        return out

    def own_depth(self, end):
        """How deep the features go that can only be cut from this end."""
        live, deepest = Live(self.part, self.features, Side(self.length, end == "front"), 0), 0.0
        for f in self.fs:
            if f["type"] == "freeform_surface":
                deepest = max([deepest, *(-low for n, _, low in self.seen(f, live.side) if n == 1)])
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
        areas, surfaces, outlines, roots = {1: [], 2: []}, {1: [], 2: []}, [], []
        for f in self.fs:
            if f["type"] == "freeform_surface":
                for n, a, b in self.seen(f, side):
                    surfaces[n].append((f, a, b))
                continue
            if end_of(f, self.length) or f["type"] in ALONE or is_closed(f) or not axial(f):
                continue
            n = 1 if self.live.tilt(1, f["dir"]) < 0 else 2
            if f["type"] == "outer_profile" and f.get("contour", {}).get("closed"):
                outlines.append(f)
            elif self.at_a_root(f, n):
                roots.append((f, n))
            else:
                areas[n].append(f)

        tall = [f for f in outlines if max(-side.z(f["at"][0][2]), -side.z(f["at"][0][2] + f["depth"] * f["dir"][2])) > self.cut_to + EPS]
        if len(outlines) > 1 or any("levels" in f.get("info", {}) for f in outlines):       # not one shape from end to end
            areas[1], outlines = [*outlines, *areas[1]], []

        def pair(n, kind, fs, top, bottom, rank=BODY, floor=0.0):
            low = bottom - rule["cutter_clearance"]
            name, ids = kind.upper(), [f["id"] for f in fs]
            return [(n, Cut(rank, f"{kind}_rough", f"{name}_ROUGH", ids, UP, top, bottom, low, {"leave": {**rule["leave"], "floor": floor}})),
                    (n, Cut(rank, f"{kind}_finish", f"{name}_FINISH", ids, UP, top, bottom, low))]

        def cleared(n, fs, top, low, floor):
            """One area for all of these; then what its cutter cannot do in one go: tight corners, rounded feet, edges on a wall."""
            if len(fs) > 1 and all(self.live.failed(("area_rough",), f["id"], self.live.front(n)) for f in fs):
                out = []                                        # no cutter suits them all: the outline first, then each one to its own depth
                around = [f for f in fs if f["type"] == "outer_profile"]
                around = around if len(around) < len(fs) else fs[:1]
                for own in [around, *([f] for f in sorted((f for f in fs if f not in around), key=lambda f: -deepest(n, [f])))]:
                    if own:
                        out += cleared(n, own, top, low if own is around or not around else max(low, deepest(n, own)), floor)
                return out
            made = pair(n, "area", fs, top, low, floor=floor)
            gap = min((self.live.failed.left.get((f["id"], self.live.front(n)), 99) for f in fs), default=99)
            if gap < 99:                                        # the simulation still found material: once more with a cutter that gets further
                made += [(m, replace(c, name=c.name.replace("AREA", "AREA_REST"), rank=BODY + 0.3, more={**c.more, "info": {"gap": gap, "floor_r": 0}})) for m, c in made]
            deep, more = min(-low, self.length), []
            round_feet = [f for f in fs if f.get("floor_r") and "depth" in f]
            refused = [f for f in round_feet if self.live.failed(("area_rough", "area_finish"), f["id"], self.live.front(n))]
            if round_feet and (refused or max(f["floor_r"] for f in round_feet) > rule["large_foot"] or deep > rule["slender"] * min(f["floor_r"] for f in round_feet) or any(
                    f["type"] in ("pocket", "slot", "step") and (not f.get("floor_r") or f.get("info", {}).get("sharp_foot")) for f in fs)):
                for _, c in made:
                    c.more["info"] = {"floor_r": 0}
                for f in round_feet:
                    level = num(deepest(n, [f]))                # no cutter has that radius and is wide enough: down the foot in steps
                    more += self.feet(n, f, level) if f in refused or self.no_room_for_foot(n, f) else self.live.foot(f, n) or [(n, replace(pair(n, "area", [f], None, num(deepest(n, [f])))[1][1], name="AREA_FOOT", rank=BODY + 0.2,
                                                                  top=num(deepest(n, [f]) + f["depth"]), more={"info": {"floor_r": f["floor_r"]}}))]
            for f in self.fs:                                   # where a slope meets a wall, the steps of the area would show
                if f["type"] == "angled_face" and 0.1 < -self.live.tilt(n, f["dir"]) < 0.99 and not f.get("info", {}).get("wall"):
                    edge = num(self.live.view(n, [0, 0, -1.0 if (n == 1) == side.front_first else 1.0])[1](max(
                        self.live._corners(f), key=lambda p: -self.live.depth_in(n, p)))[2])
                    if low + 1 < edge < -1:
                        more.append((n, replace(pair(n, "area", fs, top, edge)[1][1], name="AREA_EDGE", rank=BODY + 0.2, more={"info": {"floor_r": 0}})))
            levels = {}                                         # shallow floors beside a deep outline: a cutter that long is not sharp enough
            for f in fs:
                if "depth" in f and f["type"] in ("boss", "step", "pocket", "slot"):
                    levels.setdefault(num(deepest(n, [f])), []).append(f)
            for level, own in levels.items():
                rest = made if level < low + 1 else pair(n, "area", own, top, level, floor=floor)
                bosses = [f for f in own if f["type"] == "boss"]
                again = remains(rest, bosses, self.live.beside_bosses(bosses, level, self.live.view(n, bosses[0]["dir"])[1]) if bosses else None)
                if not again and level > low + 1 and deep > rule["long_cutter"]:
                    again = [(m, replace(c, name=c.name.replace("AREA", "AREA_REST"), rank=BODY + 0.1)) for m, c in rest]
                more += again
            more = [*corners(n, fs, low), *more]
            for _, c in more if "floor_r" in made[0][1].more.get("info", {}) else []:       # the feet are cut on their own
                if c.name.startswith("AREA_REST"):
                    c.more["info"] = {"floor_r": 0, **c.more.get("info", {})}
            return [*made, *more]

        def deepest(n, fs):
            view = self.live.view(n, [0, 0, -1.0 if (n == 1) == side.front_first else 1.0])[1]
            return min(view(f["at"][0])[2] - f["depth"] if "depth" in f else min(view(p)[2] for p in self.live._corners(f)) for f in fs)

        def corners(n, fs, low):
            """Places with tight corners once more, each to its own floor: a cutter that long would have left them."""
            return [(n, replace(c, name=c.name.replace("AREA", "AREA_REST"), rank=BODY + 0.1)) for f in fs
                    if f["type"] in ("pocket", "slot", "step") and 0 < f.get("corner_r", 0) < -low / rule["slender"]
                    for _, c in pair(n, "area", [f], num(deepest(n, [f]) + f["depth"]), num(deepest(n, [f])), floor=rule["leave"]["floor"])]

        # the outline reaches from end to end in most parts; a long one is shared between the setups
        spans = [sorted((-side.z(f["at"][0][2]), -side.z(f["at"][0][2] + f["depth"] * f["dir"][2]))) for f in outlines]
        merged = areas[1] and not surfaces[1]
        if not outlines and not merged and not surfaces[1]:     # nothing names the outside: the solid itself is the guide
            areas[1] = [f for f in self.fs if f["id"] in self.ends[1]] or [f for f in self.fs if f["id"] in self.ends[2]]
            merged = bool(areas[1])
        for f, (a, b) in [] if merged else list(zip(outlines, spans)):
            low = min(b, self.cut_to)
            out += pair(1, "contour", [f], level[1] if a < EPS else -a, -low - (rule["overcut"] if b > self.cut_to - EPS else 0))
        if merged:
            low = min(-max([b for _, b in spans], default=self.length), deepest(1, areas[1]))
            low = -self.cut_to if low < -self.cut_to else low
            out += cleared(1, [*outlines, *areas[1]], level[1], low - (rule["overcut"] if low < -self.cut_to + EPS else 0), rule["leave"]["floor"])
        rest = tall
        if areas[2] and not surfaces[2] or rest:
            low = deepest(2, areas[2]) if areas[2] and not surfaces[2] else 0.0
            low = min(low, -(self.length - self.cut_to) - rule["overcut"] if rest else 0)
            if areas[2] and not surfaces[2]:
                out += cleared(2, [*rest, *areas[2]], level[2], low, rule["leave"]["floor"])
            else:
                out += pair(2, "contour", rest, level[2], low, floor=rule["leave"]["floor"] if areas[2] else 0)
        for f in self.fs:
            found = channel(f, self.part["faces"]) if f["type"] == "outer_profile" and axial(f) else None
            if found:                                           # slots in the outline, from the end where they are less deep
                a, b = sorted(-side.z(z) for z in found[1:])
                ways = [(1, b)] if b <= self.length - a + EPS else [(2, self.length - a)]
                if ways[0][1] > min(rule["deep_slot"] * found[0], self.cut_to) and a < EPS and b > self.length - EPS:
                    ways = [(n, self.length / 2 + rule["halves_meet"]) for n in (1, 2)]
                for n, deep in ways:
                    out += [(n, replace(c, name=f"SLOT_{c.kind[5:].upper()}", rank=BODY + 0.1, more={**c.more, "info": {"gap": found[0]}}))
                            for _, c in pair(n, "area", [f], level[n], -deep - rule["overcut"])]
        for f in self.fs:
            if f["type"] == "outer_profile" and axial(f):
                out += self.live.notches(f, self.cut_to)
                r = hollow(f)
                if r and rule["least_hollow"] <= r < self.length / rule["slender"]:        # its inner corners with a cutter of their own
                    a, b = sorted(-side.z(f["at"][0][2] + k * f["depth"] * f["dir"][2]) for k in (0, 1))
                    deep = min(b, self.cut_to)
                    ends = [(1, level[1], num(-deep - (rule["overcut"] if deep > self.length - EPS else 0)))]
                    if a < EPS and b > self.length - EPS and any(self.live.failed(("area_rough",), f["id"], end, gap=num(2 * r + 0.1)) for end in (True, False)):
                        ends = [(n, level[n], -num(self.length / 2 + rule["halves_meet"])) for n in (1, 2)]        # too deep for so slim a cutter: from both ends
                    out += [(n, replace(c, name=f"AREA_REST_{c.kind[5:].upper()}", rank=BODY + 0.1, more={**c.more, "info": {"gap": num(2 * r + 0.1), "floor_r": 0}}))
                            for n, top, low in ends for _, c in pair(n, "area", [f], top, low)]
        for f, n in roots:                                      # once the slopes above are cut, so that it is no deeper than itself
            seen = np.array([self.live.view(n, f["dir"])[1](p)[:2] for p in self.live._corners(f)])
            past = [0.1 if span < f["width"] + 0.1 else rule["into_raw"] for span in np.ptp(seen, 0)]         # it runs out at its ends only
            limit = [num(v) for v in (*(seen.min(0) - past), *(seen.max(0) + past))]
            out += [(n, replace(c, name=c.name.replace("AREA", "ROOT"), rank=AREA_FINISH + 0.05, more={**c.more, "info": {"limit": limit}})) for _, c in pair(
                n, "area", [f], num(deepest(n, [f]) + f["depth"]), num(deepest(n, [f])), floor=rule["leave"]["floor"])]
        for n in (1, 2):
            if surfaces[n]:
                out += self.surface(n, surfaces[n], areas[n], level[n], deepest, n == 1 and not outlines)
        return out

    def at_a_root(self, f, n):
        """Does this slot begin where a tilted face ends, as the relief at the bottom of a V does?"""
        if f["type"] != "slot" or "depth" not in f or "width" not in f:
            return False
        mouth, own = self.live.depth_in(n, f["at"][0]), self.live._corners(f)
        for g in self.fs:
            if g["type"] == "angled_face" and 0.1 < -self.live.tilt(n, g["dir"]) < 0.99 and not g.get("info", {}).get("wall"):
                box = self.live._corners(g)
                beside = np.maximum(own.min(0) - box.max(0), box.min(0) - own.max(0))[:2].max() < 0.1
                if beside and mouth > 1 and abs(max(self.live.depth_in(n, p) for p in box) - mouth) < 0.05:
                    return True
        return False

    def surface(self, n, surfaces, areas, top, deepest, outside):
        """Free form: clear in levels, finish the flat floors, then the surface with a ball and its foot with an end mill.

        `outside`: no feature names the outside of the part, so the clearing goes right through."""
        every = [*areas, *(s[0] for s in surfaces)]
        outer, areas = [f for f in areas if f["type"] == "outer_profile"], [f for f in areas if f["type"] != "outer_profile"]
        floors = {num(self.live.view(n, f["dir"])[1](f["at"][0])[2] - f.get("depth", 0)) for f in areas if "depth" in f or f["type"] == "flat_face"}
        # the halves of a surface that is seen from two sides overlap, unless a floor ends one of them
        spans = [(f, a, b, b if len(self.dirs(f)) == 1 or any(abs(b - z) < 0.01 for z in floors) else max(b - RULE["halves"], -self.length))
                 for f, a, b in surfaces]
        low = min([z for *_, z in spans] + ([deepest(n, areas)] if areas else []))
        clear, every = RULE["cutter_clearance"], [f["id"] for f in every]
        through = -self.cut_to - (RULE["overcut"] if self.cut_to == self.length else 0)
        base = through if outside else low
        out = [(n, Cut(BODY - 0.5, "area_rough", "AREA_ROUGH", every, UP, top, base, base - clear, {"leave": dict(RULE["leave"])}))]
        if outside:
            out.append((n, Cut(BODY + 0.55, "area_finish", "OUTSIDE_FINISH", every, UP, low, through, through - clear)))
        if areas or outer:                                      # upright walls among them are finished from the top
            walls = outer or any("depth" not in f and f["type"] != "flat_face" for f in areas)
            out.append((n, Cut(BODY + 0.5, "area_finish", "FLOOR_FINISH", [f["id"] for f in [*outer, *areas]], UP, top if walls else max(floors) + RULE["leave"]["floor"],
                               low if walls else min(floors), low - clear)))
        round_feet = [f for f in areas if f.get("floor_r") and "depth" in f]
        for _, c in out if round_feet else []:                  # these feet are cut on their own, down in steps
            c.more["info"] = {"floor_r": 0}
        for f in round_feet:
            level = num(deepest(n, [f]))
            out += self.feet(n, f, level)
        for f, a, b, past in spans:
            out.append((n, Cut(AREA_FINISH + 0.3, "surface_finish", "SURFACE_FINISH", [f["id"]], UP, a, b, b - clear)))
            # the end mill goes where the ball leaves a fillet: at the lowest place, and where a higher floor runs into the surface
            for z in [past, *sorted(z for z in floors if b + 0.01 < z < a - 0.01)]:
                out.append((n, Cut(AREA_FINISH + 0.4, "waterline_finish", "FOOT_FINISH", [f["id"]], UP, min(a, z + RULE["foot"]), z, z - clear)))
            z = max(b, a - RULE["foot"])
            if z > past + EPS and self.wall_above(n, f, a):
                out.append((n, Cut(AREA_FINISH + 0.4, "waterline_finish", "FOOT_FINISH", [f["id"]], UP, a, z, z - clear)))
        return out

    def no_room_for_foot(self, n, f):
        """Would the tilted tool for this foot come so low that nothing is left for the jaws of setup 2?"""
        return n == 2 and any(c.low < RULE["min_grip_finished"][0] - self.length for _, c in self.live.foot(f, n))

    def feet(self, n, f, level):
        """Rounded feet, down in steps, and the strip of floor between them if the cutter for the rest may be too wide for it."""
        out = self.live.foot(f, n)
        if out and not self.no_room_for_foot(n, f):
            return out
        out, strip = self.live.larger_feet(f, n, level, level - RULE["cutter_clearance"], 0), f.get("width", 0) - 2 * f["floor_r"]
        if out and 2 <= strip < RULE["wide_gap"]:
            out.append((n, Cut(BODY + 0.3, "area_finish", "AREA_REST_FLOOR", [f["id"]], UP, num(level + f["depth"]), level, level - RULE["cutter_clearance"],
                               {"info": {"gap": num(strip), "floor_r": 0}})))
        return out

    def wall_above(self, n, f, top):
        """Does an upright wall rise from the upper edge of this slope? The ball does not get into that corner."""
        view, own = self.live.view(n, [0, 0, -1.0 if (n == 1) == self.side.front_first else 1.0])[1], [g for g in self.part["faces"] if g["id"] in f["faces"]]
        if any(g["surface"] not in ("cone", "plane") for g in own):
            return False
        lo, hi = (pick([g["box"][k] for g in own], 0)[:2] for k, pick in ((0, np.min), (1, np.max)))
        return any((g["surface"] == "cylinder" and abs(g["axis"][2]) > 0.9999 or g["surface"] == "plane" and abs(g["normal"][2]) < 1e-4)
                   and abs(min(view(p)[2] for p in g["box"]) - top) < 0.01 and (np.array(g["box"][0][:2]) < hi).all() and (np.array(g["box"][1][:2]) > lo).all()
                   for g in self.part["faces"])

    def singles(self, forced):
        """[(setup, Cut)] of the features that are cut one by one. `forced`: ids that must not go to setup 2."""
        out = []
        for f in sorted(self.fs, key=order):
            if f["type"] == "freeform_surface":
                try:
                    out += self.live.surfaces(f, [d for d in self.dirs(f) if abs(d[2]) < 0.9999])
                except Refuse as why:
                    self.refuse(f, str(why))
                continue
            alone = f["type"] in ALONE or is_closed(f) or not axial(f)
            if end_of(f, self.length) or not alone:
                continue
            try:
                ways = self.live.options(f)
                if f["type"] == "hole" and not axial(f) and len(f.get("at", [])) > 1 and (not ways or f["id"] in self.by_copy):
                    out += self.each_copy(f)
                    continue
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
            except (Refuse, KeyError, ValueError) as why:
                self.refuse(f, str(why) if isinstance(why, Refuse) else f"Its description does not fit together ({why}).")
        return out

    def each_copy(self, f):
        """A row of side holes along a tall part: each one in the setup that works on its end."""
        groups, out = {}, []
        for p in f["at"]:
            z, one = self.side.z(p[2]), {**f, "at": [p]}
            ways = self.live.options(one)
            if not ways:
                raise Refuse("No setup reaches this direction.")
            groups.setdefault(ways[0] if len(ways) == 1 else 1 if z > -self.length / 2 else 2, []).append(p)
        for n, at in groups.items():
            for m, cut in self.live.plan({**f, "at": at}, n):
                cut.more["info"] = {"at": at, **cut.more.get("info", {})}
                out.append((m, cut))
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
                bottom, top = max(z[0] for z in zs), min(z[1] for z in zs)
                bottom = max(bottom, -self.cut_to)
                high, deep = n @ a["origin"] + 0.01, 0.01 + np.dot(b["normal"], b["origin"])
                bad = []                                        # anything in the way of the jaws
                if max(abs(n)) > 0.99999:
                    for g in self.part["faces"]:
                        reach = [n[:2] @ [g["box"][j][0], g["box"][k][1]] for j in (0, 1) for k in (0, 1)]
                        if max(reach) > high or -min(reach) > deep:
                            bad.append(sorted((self.side.z(g["box"][0][2]), self.side.z(g["box"][1][2]))))
                for g in planes:
                    if abs(n @ g["normal"]) > 0.9999:
                        level = n @ g["origin"]
                        if level > high or -level > deep:
                            bad.append(sorted((self.side.z(g["box"][0][2]), self.side.z(g["box"][1][2]))))
                for top, bottom, span in self._stretches(a, b, max(s[0] for s in along), min(s[1] for s in along), _without((top, bottom), bad), slots):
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

    def _stretches(self, a, b, lo, hi, zones, slots):
        """[(top, bottom, width)] where both jaw faces are really there, and no open slot lies between them.

        A level face that ends at a jaw has air on one side."""
        n, level, gaps, out = np.array(a["normal"]), [], [], []
        for g in self.part["faces"]:
            if g["id"] in slots and "normal" in g and abs(n @ g["normal"]) > 0.9999 and (
                    0.01 - np.dot(b["normal"], b["origin"]) < n @ g["origin"] < n @ a["origin"] - 0.01):
                t = [[g["box"][j][0], g["box"][k][1]] @ np.array([-n[1], n[0]]) for j in (0, 1) for k in (0, 1)]
                gaps.append((*sorted((self.side.z(g["box"][0][2]), self.side.z(g["box"][1][2]))), min(t), max(t)))
            if g["surface"] == "plane" and "normal" in g and abs(g["normal"][2]) > 0.9999:
                c = np.array([[g["box"][j][0], g["box"][k][1]] for j in (0, 1) for k in (0, 1)])
                if (c @ n[:2]).max() > n @ a["origin"] - 0.01 or (c @ n[:2]).min() < -np.dot(b["normal"], b["origin"]) + 0.01:
                    t = c @ [-n[1], n[0]]
                    level.append((self.side.z(g["origin"][2]), (g["normal"][2] > 0) == self.side.front_first, t.min(), t.max()))
        for top, bottom in zones:
            marks = sorted({top, bottom, *(z for z in [*(v[0] for v in level), *(z for v in gaps for z in v[:2])] if bottom + EPS < z < top - EPS)}, reverse=True)
            width = []
            for x, y in zip(marks, marks[1:]):
                left, m = [(lo, hi)], (x + y) / 2
                for t0, t1 in [v[2:] for v in level if (m > v[0]) == v[1]] + [v[2:] for v in gaps if v[0] < m < v[1]]:
                    if t1 > t0:
                        left = [p for u, v in left for p in ((u, min(v, t0)), (max(u, t1), v)) if p[1] - p[0] > EPS]
                width.append(sum(v - u for u, v in left))
            out += [(marks[i], marks[j], min(width[i:j])) for i in range(len(width)) for j in range(i + 1, len(marks))]
        return out

    # ---- everything together

    def plan(self):
        forced, side, rule, length = set(), self.side, RULE, self.length
        body, count = self.body(), len(self.not_planned)
        while True:
            del self.not_planned[count:]
            cuts = [*body, *self.singles(forced)]
            for _, c in body:                                   # what their description calls a floor radius is an upright corner here
                if self.notched & set(c.features) and c.kind.startswith("area"):
                    c.more["info"] = {"floor_r": 0, **c.more.get("info", {})}
            for n in (1, 2):
                if self.ends[n]:
                    cuts.append((n, Cut(FACE, "face_mill", "FACE_MILL", self.ends[n], UP, None, 0.0, -rule["cutter_clearance"])))
            keep = at_least(rule["min_grip_finished"], length)
            deep = {i for n, c in cuts if n == 2 and c.low < keep - length for i in c.features}
            rows = {f["id"] for f in self.fs if f["type"] == "hole" and not axial(f) and np.ptp([p[2] for p in f["at"]]) > 1}
            if deep & rows - self.by_copy:
                self.by_copy |= deep & rows
                continue
            movable = {f["id"] for f in self.fs if "at" in f and f["type"] != "freeform_surface" and (
                f["type"] in ALONE or is_closed(f) or not axial(f)) and 1 in self.live.options(f)}
            if deep & movable <= forced:
                if deep:                                        # rather a short grip than a feature left out; grip() says that it is short
                    deep = {i for n, c in cuts if n == 2 and c.low < min(keep, rule["min_grip_finished"][0]) - length for i in c.features}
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
                enough, self.contact, width, zone = grip
                self.sound = enough
                text = f"finished faces {width:g} mm apart, over {num(zone[0] - zone[1]):g} mm of height"
            else:
                zone, enough, text = [0, -min(math.floor(num(2 * (length + limit))) / 2, rule["jaw_height"])], True, "finished outline, in soft jaws made to its shape"
            setups.append(side.setup(2, "vice", zone, text))
            notes.append(f"For setup 2 the part is turned over by hand and held in a vice on its {text}.")
            if not enough:
                notes.append("That grip in setup 2 is short for the height of the part; check it, or use special jaws.")
        return clear_of_jaws({"stock": stock, "setups": [s for s in setups if s["id"] in used], "operations": list(ops),
                              "not_planned": self.not_planned, "notes": notes}, length)


def _without(span, gaps):
    """A (top, bottom) range with other ranges taken out."""
    out = [span]
    for low, high in gaps:
        out = [p for t, b in out for p in ((t, max(b, high)), (min(t, low), b)) if p[0] - p[1] > EPS]
    return list(dict.fromkeys(out))


def plan(part, features, tap=False, failed=Failures()):
    """The end with the deeper features first, unless that leaves something out or gives setup 2 a much poorer grip."""
    def way(swap):
        made = Milling(part, features, tap, swap, failed)
        return made, made.plan()

    done = []
    best_of([lambda s=s: done.append(way(s)) or 0 for s in (False, True)], int)     # raises only if neither can be planned
    if len(done) == 1:
        return done[0][1]
    (first, a), (other, b) = done
    lost = failed.lost(a) - failed.lost(b)
    better = lost > 0 or lost == 0 and (other.sound > first.sound or other.sound == first.sound and other.contact > 2 * first.contact)
    return b if better and b["operations"] else a
