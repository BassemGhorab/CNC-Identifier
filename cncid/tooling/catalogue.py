"""Turns the tables of catalogue.yaml into tools: the fields of the contract, everything else in `info`."""
import math
from functools import lru_cache
from pathlib import Path

import yaml

from .. import contracts as c

HERE = Path(__file__).parent
FIELDS = {**c.schemas.TOOL_FIELDS[0], **c.schemas.TOOL_FIELDS[1]}
LENGTHS = {"dia", "measured_dia", "shank_dia", "neck_dia", "l1", "flute_len", "neck", "tip_dia", "stickout"}  # what `unit` turns into mm
LISTS = {"dias": "dia", "noses": "nose_r", "corners": "corner_r", "widths": "width", "angles": "point_angle"}       # one row, several tools


def _read(name):
    return yaml.safe_load((HERE / name).read_text(encoding="utf-8"))


@lru_cache
def cutting_data():
    return _read("cutting_data.yaml")


def _sizes(rule):
    dias = [round(a + i * step, 2) for a, b, step in rule.get("steps", []) for i in range(round((b - a) / step) + 1)]
    return sorted({*dias, *rule.get("extra", [])})


def _rows(family, sizes):
    for row in family["rows"]:
        base = {**family["common"], **dict(zip(family["fields"], row, strict=True))}
        if "sizes" in family:
            lo, hi = base.pop("from"), base.pop("to")
            yield from ({**base, "dia": d} for d in sorted({*sizes[family["sizes"]], *_sizes(family.get("also", {}))}) if lo <= d <= hi)
            continue
        if "inches" in base:                                                # {name of the size: inches}
            yield from ({**base, "inch": name, "dia": dia} for name, dia in base.pop("inches").items())
            continue
        many = next((k for k in LISTS if k in base), None)
        yield from ({**base, LISTS[many]: v} for v in base.pop(many)) if many else [base]


def _length(t, shank):
    """Fill in how far the tool sticks out of the holder, how deep it can work (`reach`) and the holder's diameter."""
    unit = t.pop("unit", 1)
    t.update({k: round(t[k] * unit, 4) for k in LENGTHS & t.keys()} if unit != 1 else {})
    kind, l1 = t["kind"], t.pop("l1", None)
    if kind == "dovetail_cutter":
        _cone(t)
    if kind == "chamfer_mill" and "flute_len" not in t:                     # the cone itself, no more
        t["flute_len"] = round((t["dia"] - t["tip_dia"]) / 2 / math.tan(math.radians(t["point_angle"] / 2)), 2)
    if t.get("indexable"):
        pass                                                                # everything is in its row
    elif t.get("flat"):                                                     # goes on behind its flutes, with a neck of 10 x D or a thin shank
        t["stickout"] = l1 - shank[t["shank_dia"]]
        t["reach"] = min(t.pop("neck", 1e3) * t["dia"], t["stickout"])
    elif kind == "drill":
        t.update(stickout=t["flute_len"], reach=round(t["flute_len"] - 1.5 * t["dia"], 2))      # room for the chips
    elif kind in ("turn_id", "groove_id", "thread_id"):
        t.setdefault("reach", t["shank"] * (6 if t.get("bar") == "E" else 4))
        t["stickout"] = t["reach"]
    elif l1:
        if kind == "tap":                                                   # the neck behind the thread, thinner than the hole:
            t["neck_dia"] = min(t["shank_dia"], round(0.88 * t["tap_drill"], 1))                # UNVERIFIED share, see the yaml
        held = 40 if kind in ("reamer", "tap") else shank.get(t.get("shank_dia"), 40)
        t["stickout"] = l1 - held
        t.setdefault("reach", t["flute_len"] if kind.endswith("mill") and "flute_len" in t else t["stickout"])
        t["reach"] = min(t["reach"], t["stickout"])
    if kind == "face_mill":
        t["reach"] = t["stickout"]
    if kind == "ball_mill":
        t["corner_r"] = t["dia"] / 2
    if "shank" in t:
        t["shank_dia"] = t.pop("shank")
    if "stickout" in t and "min_bore" not in t and kind != "face_mill":
        t.setdefault("shank_dia", t["dia"])


def _cone(t):
    """`dia` at the sharp corner from the one measured over the round tip; the cone ends where it meets the neck."""
    tan, half = (math.tan(math.radians(t["angle"] / k)) for k in (1, 2))
    t["dia"] = round(t["measured_dia"] + 2 * t["corner_r"] * (1 / half - 1), 4)
    if "neck_dia" in t:
        t["flute_len"] = round(min(t["flute_len"], (t["dia"] - t["neck_dia"]) / 2 * tan), 3)
    t.setdefault("neck_dia", round(min(t["dia"] - 2 * t["flute_len"] / tan, t["shank_dia"]), 2))
    t["reach"] = round(t["flute_len"] + t.pop("neck", 0), 3)


@lru_cache
def slim():
    """The rotating tools once more, in a slim holder."""
    out, holders = [], _read("catalogue.yaml")["slim_holders"]
    for t in tools():
        fit = next((h for h in holders if t.get("shank_dia", 99) <= h[0]), None) if "holder_dia" in t else None
        if fit and fit[1] < t["holder_dia"]:
            out.append({**t, "catalogue": t["catalogue"] + "_SLIM", "name": t["name"] + "_SLIM_HOLDER", "holder_dia": fit[1],
                        "info": {**t["info"], "holder": f"{fit[2]} collet extension"}})
    return out


@lru_cache
def tools():
    data, out = _read("catalogue.yaml"), []
    sizes = {k: _sizes(v) for k, v in data["drill_sizes"].items()}
    for family in data["families"]:
        for t in _rows(family, sizes):
            t = {k: v for k, v in t.items() if v is not None}
            _length(t, data["shank_length"])
            if "stickout" in t and "min_bore" not in t and "holder_dia" not in t:
                t["holder_dia"] = next(d for shank, d in data["holders"] if t["shank_dia"] <= shank)
            if "size" in t and "shape" in t:
                t["insert"] = f"{t['shape']} {t['size'][:2]} {t['size'][2:]} {round(t['nose_r'] * 10):02d}"
            words = {k: f"{v:g}" if isinstance(v, (int, float)) else v for k, v in t.items()}
            words.update(nn=f"{round(t.get('nose_r', 0) * 10):02d}", use="{use}")
            tool = {k: t.pop(k) for k in list(t) if k in FIELDS}
            out.append({"catalogue": family["id"].format(**words), "name": family["name"].format(**words), **tool, "info": t})
    return out
