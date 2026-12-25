"""The Planner: all samples, also from their other end, the example parts resized, and made-up shafts and plates."""
import copy
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from cncid import contracts as c
from cncid import features as recogniser
from cncid import geometry
from cncid.planning import classify, make_plan

ROOT = Path(__file__).parent.parent
T01, M01 = "T01_motor_shaft", "M01_mounting_plate"
MANIFEST = {p["id"]: p for p in json.loads((ROOT / "samples/manifest.json").read_text())["parts"]}


def example(ident):
    return [c.load(ROOT / "examples" / ident / f"{k}.json") for k in ("part", "features")]


@lru_cache(maxsize=None)
def _recognised(ident, over):
    path, axis = ROOT / f"samples/parts/{ident}.stp", None
    if over:
        axis = [-row[2] for row in _recognised(ident, False)[0]["file_from_part"]]
    solid = geometry.load(path, axis=axis)
    return solid.data, recogniser.recognise(solid)


def sample(ident, over=False):
    """The real (part, features) of a sample; `over`: with its other end to the front."""
    return copy.deepcopy(_recognised(ident, over))


def deepest(op):
    """The deepest tool point of a milling operation, tip of the drill included."""
    return op["bottom"] - (op["dia"] / 2 / math.tan(math.radians(59)) if op["type"] == "drill" else 0)


def heights(op, features, setup):
    """[lowest, highest] height in the setup frame that the operation reaches at its features, and sin B of its tool."""
    back, lift = c.frames.invert(c.frames.plane_from_part(setup, op["plane"])), math.sin(math.radians(op["plane"]["B"]))
    if lift < 1e-6:
        return deepest(op), op["top"], 0.0
    if any("at" not in f for f in features):                # a free-form surface has no single place
        return math.inf, math.inf, lift
    view, z = c.frames.plane_from_part(setup, op["plane"]), []
    ways = [np.negative(n) for f in features for n in f.get("info", {}).get("normals", [])]
    points = [p for f in features for p in f["at"]]
    if ways:
        points = [p for p, d in zip(points, ways) if c.frames.vector(view, d)[2] < -0.999]
    for p in points:
        x, y, _ = c.frames.point(view, p)
        z += [c.frames.point(setup["setup_from_part"], c.frames.point(back, [x, y, h]))[2] for h in (deepest(op), op["top"])]
    return min(z), max(z), lift


def verify(part, features, plan):
    """What must hold for every plan."""
    length, by_id = -part["envelope"]["min"][2], {f["id"]: f for f in features["features"]}
    c.check("plan", plan), c.check_chain(part, features, plan)
    stock, setups = plan["stock"], {s["id"]: s for s in plan["setups"]}
    lo, hi = (stock["min"][2], stock["max"][2]) if "min" in stock else (stock["z"][1], stock["z"][0])
    assert lo < -length and hi > 0 and len(setups) <= 2
    assert [o["id"] for o in plan["operations"]] == list(range(1, len(plan["operations"]) + 1))
    assert [o["setup"] for o in plan["operations"]] == sorted(o["setup"] for o in plan["operations"])
    done = set()
    for o in plan["operations"]:
        setup = setups[o["setup"]]
        grip = max(c.frames.point(setup["setup_from_part"], [0, 0, z])[2] for z in setup["holding"]["z"])
        assert np.ptp(setup["holding"]["z"]) >= 3 - 1e-6
        if o["mode"] == "turn":
            start, end = (c.frames.point(setup["setup_from_part"], [0, 0, z])[2] for z in o["z_range"])
            assert (start > end) == (o.get("info", {}).get("hand") != "left"), "z_range runs in feeding direction"
            assert min(start, end) >= grip + (3 if o["type"].startswith("id_") else 1.5) - 1e-6, (o, setup)
        else:
            assert o["top"] > o["bottom"]
            some = {"at": o["info"]["at"]} if "at" in o.get("info", {}) else {}             # only these copies of the feature
            low, _, lift = heights(o, [{**by_id[i], **some} for i in o["features"]], setup)
            assert low >= grip - 1e-6, (o, setup)
            if lift and o["type"] in ("drill", "bore_mill", "tap"):         # room for the holder beside the part
                mouths = [c.frames.point(setup["setup_from_part"], p)[2] for i in o["features"] for p in {**by_id[i], **some}["at"]]
                assert min(mouths) - 32 * lift >= grip - 1e-6, (o, setup)
            if lift and o["type"].startswith("area"):
                assert "limit" in o["info"]
        kind, _, step = o["type"].partition("_")
        plane = (o["plane"]["B"], o["plane"]["C"])
        if step == "rough":
            assert o["leave"]
        if step == "finish" and kind in ("contour", "pocket", "area", "od"):
            assert all((o["setup"], kind, plane, f) in done for f in o["features"])
        if o["type"] == "id_finish" or o["type"] in ("tap", "id_rough"):
            assert any(d[1] == "drill" for d in done)
        done |= {(o["setup"], kind, plane, f) for f in o["features"]}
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


@pytest.mark.parametrize("over", [False, True])
@pytest.mark.parametrize("ident", MANIFEST)
def test_every_sample_is_planned_completely(ident, over):
    part, features = sample(ident, over)
    plan = planned(part, features)
    assert plan["not_planned"] == [] and features["unrecognised"] == []
    assert plan["process"] == MANIFEST[ident]["process"] and len(plan["setups"]) == 2
    tapped = verify(part, features, make_plan(part, features, tap=True))
    hints = {f["id"] for f in features["features"] if "thread_hint" in f}
    taps = [o for o in tapped["operations"] if o["type"] == "tap"]
    assert {i for o in taps for i in o["features"]} == hints and all(o["info"]["pitch"] > 0 for o in taps)
    assert len(tapped["operations"]) == len(plan["operations"]) + len(taps)


def grip(ident):
    """(note, distances of the grip below the end that is held) in setup 2"""
    part, features = sample(ident)
    plan = planned(part, features)
    s = plan["setups"][1]
    z = s["holding"]["z"]
    down = [abs(v) if s["setup_from_part"][2][2] < 0 else -part["envelope"]["min"][2] + v for v in z]
    return s["holding"]["note"], sorted(down), plan


def test_second_grip_of_the_samples():
    note, z, _ = grip("M04_clevis_bracket")
    assert "50 mm apart" in note and z[0] >= 50, "the base is solid; the ears above it are not squeezed"
    note, z, _ = grip("M02_bearing_block")
    assert "40 mm apart" in note, "along the bearing bore, not across it"
    note, z, _ = grip("E02_freeform_core")
    assert z[0] >= 30, "not on the free-form surface"
    note, z, plan = grip("T03_belt_pulley")
    assert "150 mm" in note and plan["setups"][0]["setup_from_part"][2][2] == -1
    note, z, _ = grip("X01_flanged_shaft")
    assert "40 mm" in note and z[0] >= 55, "behind the keyway"
    note, z, _ = grip("X03_nozzle_flange")
    assert "156 mm" in note and z[0] >= 10, "clear of the 45 degree face"
    _, _, plan = grip("X02_hex_fitting")
    assert all(o["setup"] == 1 for o in plan["operations"] if o["plane"]["B"] == 90), "the cross hole is free from the back"


def ops(plan, *kinds_):
    return [o for o in plan["operations"] if o["type"] in kinds_]


def test_order_and_depths_of_the_samples():
    plan = planned(*sample("T02_bearing_sleeve"))
    assert kinds(plan, 1) == ["face_turn", "od_rough", "drill", "id_rough", "id_finish", "od_finish", "id_groove"]
    assert kinds(plan, 2) == ["face_turn", "od_rough", "id_finish", "od_finish"]
    drill, bore = ops(plan, "drill")[0], ops(plan, "id_rough")[0]
    assert drill["bottom"] < bore["z_range"][1] - 1.5 and drill["info"]["at"] == [[0, 0, 0]]
    plan = planned(*sample("X02_hex_fitting"))
    assert not ops(plan, "id_rough") and len(ops(plan, "id_finish")) == 2, "a 12 mm bore is drilled to size"
    assert len(ops(plan, "area_finish")) == 6
    plan = planned(*sample("X01_flanged_shaft"))
    assert next(o for o in ops(plan, "drill") if o["dia"] == 9)["setup"] == 2, "the bolt circle from the flat side of the flange"
    plan = planned(*sample("M03_manifold_block"))
    assert [o["dia"] for o in ops(plan, "drill")] == [11.8, 10, 6.6, 6, 6]
    inner = ops(plan, "drill")[-1]
    assert inner["top"] == -15 and -35 < deepest(inner) < -26, "opens the gallery, but does not reach its far wall"
    plan = planned(*sample("E01_tslot_sharp_pocket"))
    assert [o["name"] for o in plan["operations"]][3:6] == ["T_SLOT_NECK_ROUGH", "T_SLOT_NECK_FINISH", "T_SLOT_HEAD"]
    plan = planned(*sample("E02_freeform_core"))
    assert kinds(plan, 1) == ["face_mill", "area_rough", "contour_rough", "contour_finish", "area_finish", "surface_finish", "waterline_finish"]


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
    assert any("is short" in a for a in planned(*shaft((120, 6), (110, 6)))["assumptions"])
    assert any("tailstock" in a for a in planned(*shaft((8, 400)))["assumptions"])


def test_recess_is_plunged_or_refused():
    plan = planned(*shaft((40, 30), (20, 30), (40, 30)))
    recess, = ops(plan, "od_groove")
    assert plan["not_planned"] == [] and recess["features"] == ["F3"] and recess["info"] == {"recess": True, "width": 30, "depth": 10}
    assert all("F3" not in o["features"] for o in ops(plan, "od_rough", "od_finish"))
    plan = planned(*shaft((100, 30), (20, 30), (100, 30)))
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
    plan = planned(*plate({"type": "slot", "width": 10, "at": [[0, 0, 0]], "dir": [0, 0, -1]}, hole(5, 27, (0, 0, -30), (0, 0, 1)),
                          hole(6, 28, (9, 9, 0)), {"type": "fillet", "corner_r": 2, "depth": 2, "at": [[0, 0, 0]], "dir": [0, 0, -1]}))
    reasons = {n["feature"]: n["reason"] for n in plan["not_planned"]}
    assert set(reasons) == {"F4", "F5", "F7"}
    assert "slot is missing" in reasons["F4"] and "too deep" in reasons["F5"] and "edge" in reasons["F7"]


def test_side_holes_lengthen_the_stock_only_if_they_must():
    high, low = (planned(*plate(hole(6, 10, (0, -30, z), (0, 1, 0)), size=(100, 60, 50))) for z in (-15, -43))
    assert high["stock"] == planned(*plate(size=(100, 60, 50)))["stock"]
    assert ops(high, "drill")[0]["plane"] == {"B": 90, "C": 270} and ops(high, "drill")[0]["top"] == 30
    assert ops(low, "drill")[0]["setup"] == 2 and low["stock"] == high["stock"]
    middle = planned(*plate(hole(6, 10, (0, -30, -25), (0, 1, 0)), size=(100, 60, 50)))
    assert ops(middle, "drill")[0]["setup"] == 1 and middle["stock"]["min"][2] < high["stock"]["min"][2]


def test_large_holes_are_piloted_and_milled():
    plan = planned(*plate(hole(40, 30, (0, 0, 0), through=True), hole(9, 30, (30, 0, 0), through=True, csink_dia=18, csink_angle=90)))
    assert [(o["type"], o["dia"]) for o in ops(plan, "drill", "bore_mill", "chamfer_mill")] == [
        ("drill", 30), ("bore_mill", 40), ("drill", 9), ("chamfer_mill", 18)]
    assert ops(plan, "chamfer_mill")[0]["bottom"] == -4.5


def step(at, size, depth, d=(0, 0, -1)):
    return {"type": "step", "open": True, "size": size, "depth": depth, "at": [at], "dir": list(d)}


def test_steps_are_cleared_with_the_outline():
    plan = planned(*plate(step([-40, 0, 0], [20, 60], 12), hole(8, 30, (20, 0, 0), through=True)))
    assert kinds(plan, 1) == ["face_mill", "area_rough", "area_finish", "drill"]
    assert ops(plan, "area_rough")[0]["features"] == ["F3", "F4"] and ops(plan, "area_rough")[0]["bottom"] == -30.5
    plan = planned(*plate(step([-40, 0, 0], [20, 60], 12), step([40, 0, -30], [20, 60], 5, (0, 0, 1))))
    assert plan["not_planned"] == [] and ops(plan, "area_rough")[1]["setup"] == 2 and ops(plan, "area_rough")[1]["bottom"] == -5


def test_tall_outline_is_shared_between_the_setups():
    plan = planned(*plate(size=(100, 80, 130)))
    first, second = ops(plan, "contour_finish")
    assert first["bottom"] == -90.5 and second["setup"] == 2 and second["bottom"] < -40


def sleeve(outside, bore, *more):
    """A sleeve with a through bore: shaft steps, bore diameter and (diameter, depth from the back) of a counterbore."""
    part, features = shaft(*outside)
    length, fs = -part["envelope"]["min"][2], features["features"]
    walk = [(bore, 0, -length)] if not more else [(bore, 0, more[0][1] - length), (more[0][0], more[0][1] - length, -length)]
    inner = []
    for dia, a, b in walk:
        k = len(fs) + 1
        fs.append({"id": f"F{k}", "type": "bore", "dia": dia, "z": [a, b], "through": True, "faces": [f"f{k}"]})
        part["faces"].append({**part["faces"][0], "id": f"f{k}"})
        if inner:
            inner.append({"kind": "line", "from": inner[-1]["to"], "to": [dia / 2, a], "feature": f"F{k}"})
        inner.append({"kind": "line", "from": [dia / 2, a], "to": [dia / 2, b], "feature": f"F{k}"})
    outer = features["turned_profile"]["outer"]
    outer[0]["from"], outer[-1]["to"] = [bore / 2, 0], [walk[-1][0] / 2, -length]
    features["turned_profile"]["inner"] = inner
    return part, features


@pytest.mark.parametrize("bore", [8, 13, 16, 30, 60])
@pytest.mark.parametrize("steps", [[(80, 40)], [(70, 30), (90, 15)], [(110, 12), (80, 40)]])
def test_bores_are_drilled_then_bored(steps, bore):
    plan = planned(*sleeve(steps, bore))
    long = steps[-1][1] + sum(length for _, length in steps[:-1])
    halves = long > bore * (10 if bore < 14 else 5)
    assert plan["not_planned"] == [] and [o["setup"] for o in ops(plan, "drill")] == ([1, 2] if halves else [1])
    if bore < 14 or halves:
        assert ops(plan, "drill")[0]["dia"] == bore and not ops(plan, "id_rough", "id_finish")
    else:
        assert ops(plan, "drill")[0]["dia"] <= min(30, bore - 2) and len(ops(plan, "id_rough", "id_finish")) == 2


def test_counterbore_at_the_back_is_bored_from_there():
    plan = planned(*sleeve([(80, 50)], 20, (40, 12)))
    first, second = ops(plan, "id_finish")
    assert first["features"] == ["F4"] and first["z_range"] == [0, -39]
    assert second["features"] == ["F5"] and second["z_range"] == [-50, -38] and second["setup"] == 2


def test_live_tools_stay_clear_of_the_chuck():
    """A radial hole anywhere along a shaft: verify() checks the distance to both grips."""
    for z in range(-10, -100, -10):
        r = 15 if z > -60 else 20
        extra = [hole(5, 8, (0, r, z), (0, -1, 0), tip=118)]
        plan = planned(*shaft((30, 60), (40, 40), extra=extra))
        assert plan["not_planned"] == [] and ops(plan, "drill")[0]["plane"]["C"] in (90, 270)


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


def test_mill_turn_parts():
    ring = [[10, -3, -10], [10, -3, -30], [10, 3, -30], [10, 3, -10]]
    key = {"type": "keyway", "closed": True, "width": 6, "length": 20, "depth": 3.5, "corner_r": 0.5, "at": [[10, 0, -20]], "dir": [-1, 0, 0],
           "contour": {"closed": True, "segments": [{"kind": "line", "from": a, "to": b} for a, b in zip(ring, ring[1:] + ring[:1])]}}
    centre = hole(5, 20, (0, 0, 0), on_axis=True, tip=118)
    plan = planned(*shaft((20, 60), (40, 20), extra=[key, centre]))
    assert plan["process"] == "mill_turn" and "keyway" in plan["reason"] and "hole" not in plan["reason"]
    assert plan["not_planned"] == [] and ops(plan, "pocket_rough")[0]["plane"] == {"B": 90, "C": 0}
    assert planned(*shaft((20, 60), (40, 20), extra=[centre]))["process"] == "turning"
    hexagon = plate({"type": "od_step", "dia": 20, "z": [0, -10]})
    assert classify(*hexagon)[0] == "mill_turn"


def test_broken_rim_is_cut_with_its_groove():
    part, features = shaft((40, 45), (54, 20))
    outer = features["turned_profile"]["outer"]
    i = next(k for k, s in enumerate(outer) if s["from"] == [20, 0])
    path = [("F2", [20, 0]), ("F5", [20, -12]), ("F5", [14, -12]), ("F5", [14, -32]), ("F6", [19, -32]), ("F2", [20, -33]), (None, [20, -45])]
    outer[i:i + 1] = [{"kind": "line", "from": a, "to": b, "feature": f} for (f, a), (_, b) in zip(path, path[1:])]
    for k, f in enumerate([{"type": "od_groove", "dia": 28, "width": 20, "z": [-12, -32]}, {"type": "od_chamfer", "z": [-32, -33]}], 5):
        features["features"].append({"id": f"F{k}", "faces": [f"f{k}"], **f})
        part["faces"].append({**part["faces"][0], "id": f"f{k}"})
    groove, = ops(planned(part, features), "od_groove")
    assert groove["features"] == ["F5", "F6"] and groove["z_range"] == [-12, -33]
