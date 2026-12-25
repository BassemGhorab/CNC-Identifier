"""What both planners share: the stock table, the two ends of a part, and the list of operations."""
import math
from pathlib import Path

import numpy as np
import yaml

from ..contracts import frames

SIZES = yaml.safe_load((Path(__file__).parent / "stock.yaml").read_text(encoding="utf-8"))
EPS = 1e-3
FAULTS = (Exception,)          # whatever a description that does not hang together may lead to: it is caught, named and planned around


def best_of(ways, key):
    """The best of several ways to plan a part, each a function; one that breaks down on an odd description is left out."""
    done, trouble = [], None
    for way in ways:
        try:
            done.append(way())
        except FAULTS as why:
            trouble = why
    if not done:
        raise trouble
    return max(done, key=key)


def num(x):
    return round(float(x), 4) + 0.0


def at_least(rule, length):
    """A [minimum, share of a length] rule of stock.yaml."""
    return max(rule[0], rule[1] * length)


def standard(form, need, notes):
    """The next standard size, or a rounded-up one and a note if the table ends before it."""
    for size in SIZES[form]:
        if size >= need - 1e-6:
            return size
    size = math.ceil(need / 10) * 10
    notes.append(f"{size} mm {form.replace('_', ' ')} is larger than the standard sizes listed; check that it can be bought.")
    return size


def tip(dia, angle=118):
    """Height of the point of a drill."""
    return dia / 2 / math.tan(math.radians(angle / 2))


def end_of(f, length):
    """'front' or 'back' if a flat feature is one of the two end faces of the part, else None."""
    if f["type"] not in ("face", "flat_face"):
        return None
    if "normal" in f and abs(f["normal"][2]) < 0.999:
        return None
    z = f["z"][0] if "z" in f else f["at"][0][2] if "at" in f else None
    if z is None:
        return f.get("side")
    facing = f["normal"][2] if "normal" in f else 0
    if abs(z) < EPS and facing >= 0:
        return "front"
    return "back" if abs(z + length) < EPS and facing <= 0 else None


class Side:
    """The part seen from the end that is machined first. Local z is 0 there and falls towards the other end."""

    def __init__(self, length, front_first=True):
        self.length, self.front_first = length, front_first
        self.first, self.second = ("front", "back") if front_first else ("back", "front")
        self.matrix = {n: frames.IDENTITY if (n == 1) == front_first else frames.flip(length) for n in (1, 2)}

    def z(self, z):
        """part <-> local; the same formula both ways."""
        return num(z if self.front_first else -self.length - z)

    def setup(self, n, kind, z, note):
        return {"id": n, "setup_from_part": self.matrix[n], "holding": {"kind": kind, "z": [self.z(v) for v in z], "note": note}}


def tool_way(op, setup):
    """The way a milling tool goes, in the part frame; None for a turning tool."""
    return None if op["mode"] == "turn" else (-np.array(frames.plane_from_part(setup, op["plane"]))[2][:3]).round(4).tolist()


class Failures:
    """Operations that a later stage refused or could not make in an earlier round, so that this plan can try something else."""

    def __init__(self, entries=()):
        self.ways = [(set(e["features"]), e["dir"]) for e in entries if "dir" in e and e["type"] in ("surface_finish", "waterline_finish")
                     and "of material is left" not in e.get("reason", "")]
        left = "of material is left"
        smooth = {e["reason"] for e in entries if left in e.get("reason", "") and e["type"] in ("surface_finish", "waterline_finish")}
        entries = [e for e in entries if e.get("reason") not in smooth or e["type"] in ("surface_finish", "waterline_finish")]     # clearing is not to blame
        self.left = {}                                          # (feature, end): width for one more pass where clearing left material
        for e in [e for e in entries if left in e.get("reason", "") and e["type"].startswith("area_") and e.get("dir") and abs(e["dir"][2]) > 0.999]:
            fid = e["reason"].split(":")[0]
            self.left[fid, e.get("front")] = min(self.left.get((fid, e.get("front")), 99), num(0.6 * (e.get("info") or {}).get("gap", 13.6)))
        entries = [e for e in entries if left not in e.get("reason", "") or not e["type"].startswith("area_") or abs((e.get("dir") or [0, 0, 0])[2]) <= 0.999]
        floor = "a flat floor needs an end mill"                # it was taken for a through hole; so the drill is not to blame
        self.floored = {i for e in entries if floor in e.get("reason", "") for i in e["features"]}
        entries = [e for e in entries if floor not in e.get("reason", "")]
        self.entries, self.other = [], []                       # other: the same operation once more with another tool comes first
        for e in entries:
            info, reason = {**(e.get("info") or {}), "dir": e.get("dir")}, e.get("reason", "")
            wish = "long" if "would run into" in reason else "narrow" if "does not fit between" in reason or "does not fit where" in reason else None
            entry = e["type"], set(e["features"]), e.get("front"), info
            if "smaller nose" in reason:
                wish = "narrow"
            if left in reason and e["type"] in ("surface_finish", "waterline_finish"):
                wish = "narrow"                                 # a slimmer ball gets further into the corners
            if "groove" in e["type"]:                           # an insert has one reach; only its width can change
                wish = "narrow" if "cannot reach" in reason else None
            if wish and not info.get(wish):
                self.other.append((*entry[:3], wish, e.get("dir")))
            else:
                self.entries.append(entry)

    def other_tools(self, plan):
        """Ask for a longer or a narrower tool where the first one ran into something."""
        setups = {s["id"]: s for s in plan["setups"]}
        for o in plan["operations"]:
            front, way = setups[o["setup"]]["setup_from_part"][2][2] > 0, tool_way(o, setups[o["setup"]])
            wishes = {wish: True for t, fs, seen, wish, d in self.other if t == o["type"] and fs & set(o["features"]) and seen == front and d in (None, way)}
            if wishes:
                o["info"] = {**o.get("info", {}), **wishes}

    def __call__(self, kinds, fid, front=None, **info):
        """Has an operation of one of these types failed on this feature, from this end of the part?"""
        return any((kinds is None or t in kinds) and fid in fs and (front is None or seen is None or seen == front)
                   and all(i.get(k) == v for k, v in info.items()) for t, fs, seen, i in self.entries)

    def along(self, fid, d):
        """Has finishing this surface failed for a tool that came this way?"""
        return any(fid in fs and sum(a * b for a, b in zip(d, seen)) > 0.999 for fs, seen in self.ways)

    def alone(self, kinds, ids):
        """Has an operation of one of these types failed that had none but these features? One for narrow places only does not count."""
        return any(t in kinds and fs <= set(ids) and "gap" not in i for t, fs, _, i in self.entries)

    def lost(self, plan):
        """How much a plan leaves undone: a feature that is not planned at all weighs more than an operation that failed before."""
        return 3 * len(plan["not_planned"]) + self.repeated(plan)

    def repeated(self, plan):
        """How many operations of a plan have failed before."""
        setups = {s["id"]: s for s in plan["setups"]}
        front = {i: s["setup_from_part"][2][2] > 0 for i, s in setups.items()}
        return sum(any(t == o["type"] and fs == set(o["features"]) and seen == front[o["setup"]] and i.get("half") == o.get("info", {}).get("half")
                       and i.get("dir") in (None, tool_way(o, setups[o["setup"]])) for t, fs, seen, i in self.entries) for o in plan["operations"])


def merged(cuts):
    """Area cuts that differ in nothing but the feature become one."""
    out = {}
    for i, c in enumerate(cuts):
        key = repr((c.kind, c.name, c.plane, num(c.top), num(c.bottom), c.more)) if c.kind.startswith("area") else i
        if key in out:
            out[key].features = [*out[key].features, *(f for f in c.features if f not in out[key].features)]
        else:
            out[key] = c
    return list(out.values())


def clear_of_jaws(plan, length):
    """The plan without operations whose own depths lead into the jaws of their setup, tip of a drill included.

    The grip is chosen so that there are none. Should one slip through, its features are listed as not planned."""
    lost = {}
    for s in plan["setups"]:
        up, (low, high) = s["setup_from_part"][2][2] > 0, sorted(s["holding"]["z"])
        for o in plan["operations"]:
            if o["setup"] != s["id"] or "z_range" not in o and (o["plane"]["B"] or o.get("bottom") is None):
                continue
            deep = o["bottom"] - (tip(o["dia"]) if o["type"] == "drill" else 0) if "z_range" not in o else None
            ends = o["z_range"] if deep is None else [deep if up else -length - deep]
            into = high - min(ends) if up else max(ends) - low
            if into > 10 * EPS:
                lost[o["id"]] = f"{o['name']} would go {num(into):g} mm into the jaws of setup {s['id']}."
    if not lost:
        return plan
    why = {i: lost[o["id"]] for o in plan["operations"] if o["id"] in lost for i in o["features"]}
    known = {n["feature"] for n in plan["not_planned"]}
    left = [{**o, "id": i} for i, o in enumerate((o for o in plan["operations"] if o["id"] not in lost), 1)]
    return {**plan, "operations": left, "not_planned": [*plan["not_planned"], *({"feature": i, "reason": r} for i, r in why.items() if i not in known)]}


class Operations(list):
    def add(self, setup, kind, name, features, mode="mill", plane=None, **more):
        self.append({"id": len(self) + 1, "setup": setup, "type": kind, "mode": mode, "name": name, "features": list(features),
                     "plane": plane or {"B": 0, "C": 0}, **more})

    def add_cuts(self, setup, cuts):
        for c in merged(sorted(cuts, key=lambda c: c.rank)):
            self.add(setup, c.kind, c.name, c.features, plane=c.plane, top=num(c.top), bottom=num(c.bottom), **c.more)
