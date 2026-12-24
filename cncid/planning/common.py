"""What both planners share: the stock table, the two ends of a part, and the list of operations."""
import math
from pathlib import Path

import yaml

from ..contracts import frames

SIZES = yaml.safe_load((Path(__file__).parent / "stock.yaml").read_text(encoding="utf-8"))
EPS = 1e-3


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


class Failures:
    """Operations that a later stage refused or could not make in an earlier round, so that this plan can try something else."""

    def __init__(self, entries=()):
        self.entries, self.other = [], []                       # other: the same operation once more with another tool comes first
        for e in entries:
            info, reason = e.get("info") or {}, e.get("reason", "")
            wish = "long" if "would run into" in reason else "narrow" if "does not fit between" in reason or "does not fit where" in reason else None
            entry = e["type"], set(e["features"]), e.get("front"), info
            if "groove" in e["type"]:                           # an insert has one reach; only its width can change
                wish = "narrow" if "cannot reach" in reason else None
            if wish and not info.get(wish):
                self.other.append((*entry[:3], wish))
            else:
                self.entries.append(entry)

    def other_tools(self, plan):
        """Ask for a longer or a narrower tool where the first one ran into something."""
        front = {s["id"]: s["setup_from_part"][2][2] > 0 for s in plan["setups"]}
        for o in plan["operations"]:
            wishes = {wish: True for t, fs, seen, wish in self.other if t == o["type"] and fs & set(o["features"]) and seen == front[o["setup"]]}
            if wishes:
                o["info"] = {**o.get("info", {}), **wishes}

    def __call__(self, kinds, fid, front=None, **info):
        """Has an operation of one of these types failed on this feature, from this end of the part?"""
        return any((kinds is None or t in kinds) and fid in fs and (front is None or seen is None or seen == front)
                   and all(i.get(k) == v for k, v in info.items()) for t, fs, seen, i in self.entries)

    def repeated(self, plan):
        """How many operations of a plan have failed before."""
        front = {s["id"]: s["setup_from_part"][2][2] > 0 for s in plan["setups"]}
        return sum(any(t == o["type"] and fs & set(o["features"]) and seen == front[o["setup"]] and i.get("half") == o.get("info", {}).get("half")
                       for t, fs, seen, i in self.entries) for o in plan["operations"])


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


class Operations(list):
    def add(self, setup, kind, name, features, mode="mill", plane=None, **more):
        self.append({"id": len(self) + 1, "setup": setup, "type": kind, "mode": mode, "name": name, "features": list(features),
                     "plane": plane or {"B": 0, "C": 0}, **more})

    def add_cuts(self, setup, cuts):
        for c in merged(sorted(cuts, key=lambda c: c.rank)):
            self.add(setup, c.kind, c.name, c.features, plane=c.plane, top=num(c.top), bottom=num(c.bottom), **c.more)
