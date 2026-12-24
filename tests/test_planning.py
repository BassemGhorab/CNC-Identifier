"""The Planner: the two example parts, the same parts turned round or resized, and simple made-up shafts and plates."""
import copy
import json
import math
from pathlib import Path

import pytest

from cncid import contracts as c
from cncid.planning import classify, make_plan

ROOT = Path(__file__).parent.parent
T01, M01 = "T01_motor_shaft", "M01_mounting_plate"
MANIFEST = {p["id"]: p for p in json.loads((ROOT / "samples/manifest.json").read_text())["parts"]}


def example(ident):
    return [c.load(ROOT / "examples" / ident / f"{k}.json") for k in ("part", "features")]


def deepest(op):
    """The deepest tool point of a milling operation, tip of the drill included."""
    return op["bottom"] - (op["dia"] / 2 / math.tan(math.radians(59)) if op["type"] == "drill" else 0)


def verify(part, features, plan):
    """What must hold for every plan."""
    length, (z_lo, z_hi) = -part["envelope"]["min"][2], (part["envelope"]["min"][2], 0)
    c.check("plan", plan), c.check_chain(part, features, plan)
    stock, setups = plan["stock"], {s["id"]: s for s in plan["setups"]}
    lo, hi = (stock["min"][2], stock["max"][2]) if "min" in stock else (stock["z"][1], stock["z"][0])
    assert lo < z_lo and hi > z_hi
    assert [o["id"] for o in plan["operations"]] == list(range(1, len(plan["operations"]) + 1))
    assert [o["setup"] for o in plan["operations"]] == sorted(o["setup"] for o in plan["operations"])
    roughed = set()
    for o in plan["operations"]:
        front = setups[o["setup"]]["setup_from_part"][2][2] > 0
        a, b = sorted(setups[o["setup"]]["holding"]["z"])
        assert b - a > 2
        if o["mode"] == "turn":
            start, end = o["z_range"]
            assert (start > end) == front, "z_range runs in feeding direction"
        else:
            start, end = (z if front else -length - z for z in (o["top"], deepest(o)))
            assert o["top"] > o["bottom"]
        assert min(start, end) >= b if front else max(start, end) <= a, (o, a, b)
        kind, _, step = o["type"].partition("_")
        if step == "rough":
            assert o["leave"]
            roughed |= {(o["setup"], kind, f) for f in o["features"]}
        if step == "finish":
            assert {(o["setup"], kind, f) for f in o["features"]} <= roughed
    return plan


def planned(part, features):
    return verify(part, features, make_plan(part, features))


def kinds(plan, setup):
    return [o["type"] for o in plan["operations"] if o["setup"] == setup]


# ---- the two parts of this stage

@pytest.mark.parametrize("ident", [T01, M01])
def test_examples_agree_with_the_manifest(ident):
    plan, truth = planned(*example(ident)), MANIFEST[ident]
    assert plan["process"] == truth["process"] and len(plan["setups"]) == truth["setups"]
    assert plan["not_planned"] == []
    stock, least = plan["stock"], truth["stock"]
    assert stock["form"] == least["form"]
    if "dia" in stock:
        assert least["min_dia"] < stock["dia"] <= least["min_dia"] + 6
        assert stock["z"][0] - stock["z"][1] > least["min_len"]
    else:
        assert all(b - a > n for a, b, n in zip(stock["min"], stock["max"], least["min_size"]))


def test_shaft_order_and_meeting_point():
    plan = planned(*example(T01))
    assert kinds(plan, 1) == ["face_turn", "od_rough", "od_finish", "od_groove"]
    assert kinds(plan, 2) == ["face_turn", "od_rough", "od_finish"]
    one, two = (next(o for o in plan["operations"] if o["setup"] == n and o["type"] == "od_finish") for n in (1, 2))
    assert one["z_range"][1] < -109 and two["z_range"][1] == -109      # both reach the end of the 40 mm cylinder
    assert two["features"] == ["F5", "F11", "F12", "F14"]


def test_plate_holds_below_the_drill_tips():
    part, features = example(M01)
    plan = planned(part, features)
    drill = next(o for o in plan["operations"] if o.get("dia") == 9)
    assert drill["bottom"] < -20 and deepest(drill) > plan["setups"][0]["holding"]["z"][0]
    assert plan["stock"]["max"][2] - plan["stock"]["min"][2] == 35
    assert kinds(plan, 1) == ["face_mill", "contour_rough", "contour_finish", "pocket_rough", "pocket_finish", "drill", "bore_mill", "drill"]
    assert kinds(plan, 2) == ["face_mill"]
    features["features"] = [f for f in features["features"] if f["type"] != "hole"]
    part["faces"] = [f for f in part["faces"] if any(f["id"] in x["faces"] for x in features["features"])]
    assert planned(part, features)["stock"]["min"][2] > plan["stock"]["min"][2], "without drills a thinner plate will do"


# ---- turned round

def reversed_shaft(part, features):
    part, features, length = copy.deepcopy(part), copy.deepcopy(features), -part["envelope"]["min"][2]
    for f in features["features"]:
        f["z"] = [-length - z for z in f["z"][::-1]]
        if "side" in f:
            f["side"] = {"front": "back", "back": "front"}[f["side"]]
    outer = features["turned_profile"]["outer"][::-1]
    for s in outer:                                 # walked the other way and mirrored: ccw stays as it is
        s["from"], s["to"] = s["to"], s["from"]
        for k in {"from", "to", "centre"} & set(s):
            s[k] = [s[k][0], -length - s[k][1]]
    features["turned_profile"]["outer"] = outer
    return part, features


def reversed_plate(part, features):
    part, features, length = copy.deepcopy(part), copy.deepcopy(features), -part["envelope"]["min"][2]

    def turn(p):
        return [p[0], -p[1], -length - p[2]]
    for f in features["features"]:
        f["at"] = [turn(p) for p in f["at"]]
        for k in {"dir", "normal"} & set(f):
            f[k] = [f[k][0], -f[k][1], -f[k][2]]
        if "side" in f:
            f["side"] = {"front": "back", "back": "front"}[f["side"]]
        for s in f.get("contour", {}).get("segments", []):
            for k in {"from", "to", "centre"} & set(s):
                s[k] = turn(s[k])
    return part, features


def test_shaft_end_for_end():
    plan = planned(*reversed_shaft(*example(T01)))
    assert len(plan["setups"]) == 2 and plan["not_planned"] == []
    assert kinds(plan, 1) == ["face_turn", "od_rough", "od_finish"]
    assert kinds(plan, 2) == ["face_turn", "od_rough", "od_finish", "od_groove"]
    assert plan["operations"][-1]["z_range"] == [-100, -98.4]


def test_plate_upside_down_is_cut_from_its_pocket_side_first():
    plan = planned(*reversed_plate(*example(M01)))
    assert plan["not_planned"] == [] and kinds(plan, 2) == ["face_mill"]
    assert plan["setups"][0]["setup_from_part"][2][2] == -1
    assert plan["stock"]["max"][2] == 13 and plan["stock"]["min"][2] == -22


# ---- other sizes

def scaled(data, k):
    lengths = {"z", "dia", "width", "size", "corner_r", "floor_r", "depth", "at", "cbore_dia", "cbore_depth", "from", "to",
               "centre", "min", "max", "radius"}

    def walk(x, key=None):
        if isinstance(x, dict):
            return {a: walk(b, a) for a, b in x.items()}
        if isinstance(x, list):
            return [walk(v, key) for v in x]
        return x * k if key in lengths and isinstance(x, (int, float)) and not isinstance(x, bool) else x
    return walk(data)


@pytest.mark.parametrize("k", [0.4, 0.7, 1.3, 2.5])
@pytest.mark.parametrize("ident, turn", [(T01, reversed_shaft), (M01, reversed_plate)])
def test_other_sizes(ident, turn, k):
    part, features = example(ident)
    part["envelope"], features = scaled(part["envelope"], k), scaled(features, k)
    for p, f in ((part, features), turn(part, features)):
        plan = planned(p, f)
        assert plan["not_planned"] == [] and len(plan["setups"]) == 2


# ---- made-up parts

def make(features, envelope, outer=None):
    faces = [{"id": f"f{i}", "surface": "plane", "area": 1, "box": [[0, 0, 0], [1, 1, 1]]} for i in range(1, len(features) + 1)]
    part = {"contract": "part/1", "id": "made_up", "source": {"file": "", "unit": "MM", "schema": ""}, "volume": 1, "area": 1,
            "file_from_part": c.frames.IDENTITY, "envelope": envelope, "faces": faces,
            "orientation": {"method": "user", "confidence": 1, "reason": ""}}
    fs = [{"id": f"F{i}", "faces": [f"f{i}"], **f} for i, f in enumerate(features, 1)]
    return part, {"contract": "features/1", "part": "made_up", "features": fs, "unrecognised": [],
                  **({"turned_profile": {"outer": outer, "inner": []}} if outer else {})}


def shaft(*steps, extra=()):
    """A shaft of (diameter, length) steps without chamfers."""
    length, radius = sum(n for _, n in steps), max(d for d, _ in steps) / 2
    features, outer, z, r = [{"type": "face", "z": [0, 0]}], [], 0, 0

    def line(r1, z1, i):
        nonlocal r, z
        if (r1, z1) != (r, z):
            outer.append({"kind": "line", "from": [r, z], "to": [r1, z1], "feature": f"F{i}"})
        r, z = r1, z1
    for i, (dia, n) in enumerate(steps):
        features.append({"type": "od_step", "dia": dia, "z": [z, z - n]})
        # a shoulder belongs to the smaller step
        line(dia / 2, z, i + 1 if dia / 2 > r else i + 2)
        line(dia / 2, z - n, i + 2)
    features.append({"type": "face", "z": [-length, -length]})
    line(0, z, len(steps) + 2)
    return make([*features, *extra], {"kind": "cylinder", "radius": radius, "min": [-radius, -radius, -length],
                                      "max": [radius, radius, 0]}, outer)


@pytest.mark.parametrize("steps", [[(20, 60)], [(20, 30), (40, 20)], [(90, 12), (40, 80)], [(40, 80), (90, 12)],
                                   [(10, 20), (25, 60), (18, 40), (12, 15)], [(50, 10), (150, 20)], [(8, 400)]])
def test_made_up_shafts(steps):
    plan = planned(*shaft(*steps))
    assert plan["process"] == "turning" and len(plan["setups"]) == 2 and plan["not_planned"] == []


def test_flange_in_front_is_turned_from_the_back_first():
    plan = planned(*shaft((90, 12), (40, 80)))
    assert plan["setups"][0]["setup_from_part"][2][2] == -1
    assert min(plan["setups"][1]["holding"]["z"]) >= -92 and max(plan["setups"][1]["holding"]["z"]) < -12
    assert planned(*shaft((40, 80), (90, 12)))["setups"][0]["setup_from_part"][2][2] == 1


def test_short_grip_and_long_overhang_are_reported():
    assert any("is short" in a for a in planned(*shaft((50, 10), (150, 12), (50, 10)))["assumptions"])
    assert any("tailstock" in a for a in planned(*shaft((8, 400)))["assumptions"])


def test_recess_is_not_guessed():
    plan = planned(*shaft((40, 30), (20, 30), (40, 30)))
    assert [n["feature"] for n in plan["not_planned"]] == ["F3"] and "recess" in plan["not_planned"][0]["reason"]


def hole(dia, depth, at, d=(0, 0, -1), **more):
    return {"type": "hole", "dia": dia, "depth": depth, "at": [list(at)], "dir": list(d), **more}


def plate(*extra, size=(100, 60, 30)):
    x, y, h = size[0] / 2, size[1] / 2, size[2]
    ring = [[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]]
    contour = {"closed": True, "segments": [{"kind": "line", "from": a, "to": b} for a, b in zip(ring, ring[1:] + ring[:1])]}
    ends = [{"type": "flat_face", "at": [[0, 0, z]], "normal": [0, 0, n]} for z, n in ((0, 1), (-h, -1))]
    outline = {"type": "outer_profile", "depth": h, "at": [[0, 0, 0]], "dir": [0, 0, -1], "contour": contour}
    return make([*ends, outline, *extra], {"kind": "box", "min": [-x, -y, -h], "max": [x, y, 0]})


def test_holes_from_both_ends():
    plan = planned(*plate(hole(8, 12, (0, 0, 0), tip=118), hole(6, 5, (20, 0, -30), (0, 0, 1), tip=118),
                          hole(9, 30, (-20, 0, -30), (0, 0, 1), through=True, cbore_dia=15, cbore_depth=9)))
    assert plan["not_planned"] == []
    assert kinds(plan, 1).count("drill") == 2 and sorted(kinds(plan, 2)) == ["bore_mill", "drill", "face_mill"]
    bore = next(o for o in plan["operations"] if o["type"] == "bore_mill")
    assert (bore["setup"], bore["top"], bore["bottom"]) == (2, 0, -9)


def test_hole_in_a_pocket_floor_starts_there():
    part, features = example(M01)
    part["faces"].append({**part["faces"][0], "id": "f99"})
    features["features"].append({"id": "F9", "faces": ["f99"], **hole(5, 10, (0, 0, -10), through=True)})
    drill = next(o for o in planned(part, features)["operations"] if o.get("dia") == 5)
    assert (drill["top"], drill["bottom"]) == (-10, -20.5)


def test_what_is_not_handled_is_said():
    side = hole(6, 10, (0, -30, -15), (0, 1, 0))
    plan = planned(*plate(side, {"type": "slot", "width": 10, "at": [[0, 0, 0]], "dir": [0, 0, -1]},
                          hole(5, 27, (0, 0, -30), (0, 0, 1)), hole(6, 28, (9, 9, 0)), hole(40, 30, (0, 0, 0), through=True)))
    reasons = {n["feature"]: n["reason"] for n in plan["not_planned"]}
    assert set(reasons) == {"F4", "F5", "F6"}
    assert "side" in reasons["F4"] and "slot" in reasons["F5"] and "too deep" in reasons["F6"]
    assert "bore_mill" in kinds(plan, 1), "a 40 mm hole is milled, not drilled"


def test_thread_hint_and_material_reach_the_user():
    plan = make_plan(*plate(hole(5, 12, (0, 0, 0), tip=118, thread_hint="M6 tap drill")), material="steel")
    assert plan["material"] == "steel" and any("M6 tap drill" in a for a in plan["assumptions"])
    assert not any("hread" in a for a in planned(*plate())["assumptions"])


# ---- turning, milling or both

@pytest.mark.parametrize("ident", MANIFEST)
def test_process_of_every_sample(ident):
    truth = MANIFEST[ident]
    stock = truth["stock"]
    if stock["form"] == "round_bar":
        r = stock["min_dia"] / 2
        envelope = {"kind": "cylinder", "radius": r, "min": [-r, -r, -stock["min_len"]], "max": [r, r, 0]}
    else:
        x, y, z = stock["min_size"]
        envelope = {"kind": "box", "min": [-x / 2, -y / 2, -z], "max": [x / 2, y / 2, 0]}
    process, reason = classify({"envelope": envelope}, {"features": truth["features"]})
    assert process == truth["process"] and reason.endswith(".")


def test_mill_turn_parts_are_turned_and_the_rest_is_listed():
    extra = [{"type": "keyway", "width": 6, "at": [[10, 0, -20]], "dir": [-1, 0, 0]}, hole(5, 20, (0, 0, 0), on_axis=True)]
    plan = planned(*shaft((20, 60), (40, 20), extra=extra))
    assert plan["process"] == "mill_turn" and "keyway" in plan["reason"] and "hole" not in plan["reason"]
    assert [n["feature"] for n in plan["not_planned"]] == ["F5", "F6"]
    assert planned(*shaft((20, 60), (40, 20), extra=extra[1:]))["process"] == "turning"
    hexagon = plate({"type": "od_step", "dia": 20, "z": [0, -10]})
    assert classify(*hexagon)[0] == "mill_turn"
