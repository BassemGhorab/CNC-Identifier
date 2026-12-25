"""Tooling: the choices for the two examples, and each hard limit provoked on small made-up parts.

within_limits() works the limits out again from the raw files, without any code of cncid.tooling."""
import copy
import math
from pathlib import Path

import pytest

from cncid import contracts as c
from cncid.tooling import catalogue, select

ROOT = Path(__file__).parent.parent / "examples"
EXAMPLES = ["T01_motor_shaft", "M01_mounting_plate"]


def example(name):
    return [c.load(ROOT / name / f"{k}.json") for k in ("part", "features", "plan")]


# ---- the limits, worked out independently

def _turning(tool, op, features, plan):
    fs = {f["id"]: f for f in features["features"]}
    mine = [fs[i] for i in op["features"]]
    if "groove" in op["type"]:
        assert all(tool["width"] <= f["width"] + 1e-9 for f in mine)
        for f in mine:
            assert tool["max_depth"] >= abs(fs[f["parent"]]["dia"] - f["dia"]) / 2
        return
    if op["type"] == "face_turn":
        return
    assert all(tool["nose_r"] <= f["corner_r"] for f in mine if f["type"].endswith("fillet"))
    inner = op["type"].startswith("id")
    towards_back = next(s for s in plan["setups"] if s["id"] == op["setup"])["setup_from_part"][2][2] > 0
    free = 180 - tool["lead_angle"] - tool["insert_angle"]
    for s in features["turned_profile"]["inner" if inner else "outer"]:
        if s["feature"] not in op["features"] or s["kind"] != "line":
            continue
        a, b = (s["from"], s["to"]) if towards_back else (s["to"], s["from"])
        away = (b[0] - a[0]) * (1 if inner else -1)                         # how far the wall runs away from the tool
        if away > 1e-6:
            assert math.degrees(math.atan2(away, abs(a[1] - b[1]))) <= free


def _milling(tool, op, features):
    mine = [f for f in features["features"] if f["id"] in op["features"]]
    depth, wall = op["top"] - op["bottom"], op.get("leave", {}).get("wall", 0)
    if op["type"] in ("drill", "ream"):
        tip = tool["dia"] / 2 / math.tan(math.radians(59)) if op["type"] == "drill" else 0
        assert tool["dia"] == pytest.approx(op["dia"])
        assert tool["flute_len"] >= depth + tip and tool["stickout"] > depth
        return
    assert tool["stickout"] > depth
    if op["type"] == "face_mill":
        return
    assert max(tool["flute_len"], tool["info"]["reach"]) >= depth
    if op["type"] == "bore_mill":
        assert tool["dia"] < op["dia"]
    for f in mine:
        if f["type"] == "pocket":
            assert tool["dia"] / 2 <= f["corner_r"] + 1e-9
            assert tool["dia"] + 2 * wall <= min(f["size"])
            assert tool["corner_r"] == f.get("floor_r", 0)


def within_limits(result, features, plan):
    tools = {t["t"]: t for t in result["tools"]}
    ops = {o["id"]: o for o in plan["operations"]}
    for a in result["assignments"]:
        op, tool = ops[a["op"]], tools[a["t"]]
        _turning(tool, op, features, plan) if op["mode"] == "turn" else _milling(tool, op, features)
        assert a["reason"] and a.get("rpm", 1) <= 8000 and a.get("max_rpm", 1) <= 2000
        if "depth_of_cut" in a and "flute_len" in tool:
            assert a["depth_of_cut"] <= tool["flute_len"]
    assert [t["t"] for t in result["tools"]] == list(range(1, len(tools) + 1)) == list(dict.fromkeys(a["t"] for a in result["assignments"]))
    assert len({t["name"] for t in result["tools"]}) == len(tools)


def by_op(result):
    tools = {t["t"]: t for t in result["tools"]}
    return {a["op"]: (tools[a["t"]], a) for a in result["assignments"]}


# ---- made-up parts

def rounded(w, h, r):
    """Counter-clockwise outline of a rectangle at Z0."""
    x, y, segs = w / 2, h / 2, []
    corners = [(x, -y, 1, 0), (x, y, 0, 1), (-x, y, -1, 0), (-x, -y, 0, -1)]
    last = [-x + r, -y, 0]
    for cx, cy, dx, dy in corners:
        a, b = [cx - r * dx, cy - r * dy, 0], [cx - r * dy, cy + r * dx, 0]
        segs.append({"kind": "line", "from": last, "to": a})
        if r:
            segs.append({"kind": "arc", "from": a, "to": b, "centre": [cx - r * (dx + dy), cy - r * (dy - dx), 0], "ccw": True})
        last = b
    return {"closed": True, "segments": segs}


def milled(feature, *ops, material="aluminium", faces=()):
    part, _, plan = example("M01_mounting_plate")
    part = {**part, "faces": list(faces)}
    f = {"id": "F1", "faces": ["f1"], "at": [[0, 0, 0]], "dir": [0, 0, -1], **feature}
    plan = {**plan, "material": material, "operations": [
        {"id": i + 1, "setup": 1, "mode": "mill", "name": o["type"].upper(), "features": ["F1"], "plane": {"B": 0, "C": 0}, "top": 0, **o}
        for i, o in enumerate(ops)]}
    return part, {"contract": "features/1", "part": "x", "features": [f], "unrecognised": []}, plan


def pocket(w, h, r, depth, **more):
    f = {"type": "pocket", "closed": True, "size": [w, h], "corner_r": r, "depth": depth, "contour": rounded(w, h, r), **more}
    return milled(f, {"type": "pocket_rough", "bottom": -depth, "leave": {"wall": 0.3, "floor": 0.1}},
                  {"type": "pocket_finish", "bottom": -depth})


def turned(outer=(), inner=(), op="od_finish", features=(), **more):
    """points: [(radius, z)...] front to back, all one feature"""
    part, _, plan = example("T01_motor_shaft")
    line = lambda ps: [{"kind": "line", "from": list(a), "to": list(b), "feature": "F1"} for a, b in zip(ps, ps[1:])]     # noqa: E731
    fs = {"contract": "features/1", "part": "x", "unrecognised": [], "turned_profile": {"outer": line(outer), "inner": line(inner)},
          "features": [{"id": "F1", "type": "bore" if inner else "od_step", "faces": ["f1"]}, *features]}
    zs = [z for _, z in [*outer, *inner]]
    ops = [*more.pop("before", []), {"type": op, "features": ["F1"], "z_range": [max(zs), min(zs)], **more}]
    ops = [{"id": i + 1, "setup": 1, "mode": "turn", "name": o["type"].upper(), "plane": {"B": 0, "C": 0}, **o} for i, o in enumerate(ops)]
    return part, fs, {**plan, "operations": ops}


# ---- catalogue

def test_catalogue_follows_the_contract():
    tools = catalogue.tools()
    assert len({t["catalogue"] for t in tools}) == len(tools)
    c.check("tools", {"contract": "tools/1", "part": "x", "material": "x", "tools": [{"t": 1, **t} for t in tools], "assignments": [], "refused": []})
    for t in tools:
        if t["kind"] in ("end_mill", "bull_mill", "ball_mill", "drill"):
            assert 0 < t["flute_len"] <= t["stickout"] and t["holder_dia"] >= t["shank_dia"] and t["info"]["reach"] <= t["stickout"]


# ---- the examples

@pytest.mark.parametrize("name", EXAMPLES)
def test_example_is_within_all_limits(name):
    part, features, plan = example(name)
    before = copy.deepcopy((part, features, plan))
    result = select(part, features, plan)
    assert not result["refused"]
    within_limits(result, features, plan)
    assert (part, features, plan) == before


def test_shaft_gets_the_usual_three_tools():
    part, features, plan = example("T01_motor_shaft")
    result = select(part, features, plan)
    assert [t["catalogue"][:4] for t in result["tools"]] == ["CNMG", "DNMG", "GROO"]
    groove = next(f for f in features["features"] if f["type"] == "od_groove")
    assert result["tools"][2]["width"] == groove["width"]
    finish = [a for a, o in zip(result["assignments"], plan["operations"]) if o["type"] == "od_finish"]
    assert "sharp inner corners" in finish[0]["info"]["notes"][0]


def test_plate_shares_tools_and_faces_in_passes():
    part, features, plan = example("M01_mounting_plate")
    result = select(part, features, plan)
    drills = {o["dia"] for o in plan["operations"] if o["type"] == "drill"}
    assert len(result["tools"]) == 3 + len(drills)                          # face mill, a big and a small end mill, drills
    got = by_op(result)
    for op in plan["operations"]:
        if op["type"] == "face_mill":
            tool, a = got[op["id"]]
            assert a["depth_of_cut"] <= min(2, op["top"] - op["bottom"]) and a["stepover"] < tool["dia"]


def test_small_face_gets_the_small_face_mill():
    flat = {"type": "flat", "size": [14, 15.6]}
    assert select(*milled(flat, {"type": "face_mill", "bottom": -1.5}))["tools"][0]["dia"] == 40


# ---- hard limits of milling

@pytest.mark.parametrize("contour", [True, False])
def test_sharp_pocket_gets_a_small_cutter_and_says_what_stays(contour):
    part, features, plan = pocket(30, 30, 0, 12)
    if not contour:
        del features["features"][0]["contour"]
    got = by_op(select(part, features, plan))
    (rough, a), (finish, b) = got[1], got[2]
    assert rough["dia"] > finish["dia"] and 3 <= finish["dia"] <= 5 and finish["info"]["reach"] >= 12
    assert b["info"]["leaves_corner_r"] == finish["dia"] / 2 and "drawn sharp" in b["reason"]
    assert "leaves_corner_r" not in a.get("info", {})


def test_a_deeper_sharp_pocket_gets_a_stiffer_cutter():
    small, big = (by_op(select(*pocket(60, 60, 0, d)))[2][0]["dia"] for d in (6, 36))
    assert small < big <= 12


def test_sharp_corner_hidden_behind_a_wrong_corner_r():
    part, features, plan = pocket(30, 30, 0, 5)
    features["features"][0]["corner_r"] = 5
    assert "leaves_corner_r" in by_op(select(part, features, plan))[2][1]["info"]


def test_sharp_pocket_too_deep_for_any_cutter_is_refused():
    refused = select(*pocket(8, 8, 0, 60))["refused"]
    assert len(refused) == 2 and refused[0]["closest"]


@pytest.mark.parametrize("r, biggest", [(6, 10), (4, 6), (2.5, 4), (1.6, 3)])
def test_tighter_corners_get_a_smaller_tool(r, biggest):
    part, features, plan = pocket(60, 40, r, 6)
    result = select(part, features, plan)
    within_limits(result, features, plan)
    assert max(t["dia"] for t in result["tools"]) == biggest


def test_exact_corner_radius_is_a_last_resort():
    part, features, plan = pocket(60, 40, 1, 4)
    assert [t["dia"] for t in select(part, features, plan)["tools"]] == [2]


def test_deep_pocket_respects_reach():
    shallow, deep = (select(*pocket(60, 40, 5.5, d)) for d in (20, 45))
    assert shallow["tools"][0]["info"]["reach"] < 45 <= deep["tools"][0]["info"]["reach"]
    assert deep["tools"][0]["stickout"] >= 46
    a, b = shallow["assignments"][0], deep["assignments"][0]
    assert b["depth_of_cut"] < a["depth_of_cut"] and b["feed"] < a["feed"]
    refused = select(*pocket(60, 40, 2.6, 80))["refused"]
    assert refused and "80 mm" in refused[0]["reason"] and refused[0]["closest"]


def test_floor_radius_needs_a_matching_corner():
    result = select(*pocket(60, 40, 6, 10, floor_r=1))
    assert {(t["kind"], t["corner_r"]) for t in result["tools"]} == {("bull_mill", 1)}
    assert select(*pocket(60, 40, 6, 10, floor_r=5))["tools"][0]["kind"] == "ball_mill"
    odd = select(*pocket(60, 40, 6, 10, floor_r=0.65))
    assert odd["tools"][0]["corner_r"] == 0.8 and "floor" in odd["refused"][0]["reason"]


def test_no_finishing_where_roughing_was_refused():
    part, features, plan = pocket(60, 40, 6, 100)
    plan["operations"][1]["bottom"] = -10
    assert "follows operation 1" in select(part, features, plan)["refused"][1]["reason"]


@pytest.mark.parametrize("gap, rough, finish", [(13, 12, 12), (12, 10, 10), (10.6, 8, 10), (6.5, 5, 6)])
def test_rest_milling_passes_the_gap_between_bosses(gap, rough, finish):
    boss = {"type": "boss", "dia": 20, "depth": 10, "at": [[-20, 0, 0], [20, 0, 0]]}
    pair = [{"type": "area_rough", "bottom": -10, "leave": {"wall": 0.3, "floor": 0.1}}, {"type": "area_finish", "bottom": -10}]
    rest = [{**o, "name": n, "info": {"gap": gap}} for o, n in zip(pair, ("AREA_REST_ROUGH", "AREA_REST_FINISH"))]
    got = by_op(select(*milled(boss, *pair, *rest)))
    assert got[1][0]["dia"] == got[2][0]["dia"] == 20                       # the first pair keeps its choice
    assert got[3][0]["dia"] + 0.6 < gap and got[4][0]["dia"] < gap
    assert got[3][0]["dia"] >= rough and got[4][0]["dia"] >= min(rough, finish) and "gap" in got[3][1]["reason"]


def test_gap_too_narrow_for_any_cutter_is_refused():
    boss = {"type": "boss", "dia": 20, "depth": 30}
    refusal = select(*milled(boss, {"type": "area_rough", "bottom": -30, "info": {"gap": 2.5}}))["refused"][0]
    assert refusal["closest"]


@pytest.mark.parametrize("dia, depth", [(2.5, 5), (4, 8), (5, 12), (6, 15), (8, 20), (12, 30)])
@pytest.mark.parametrize("material", ["aluminium", "steel"])
def test_flat_bottomed_blind_hole_gets_a_cutter_that_fits(dia, depth, material):
    hole = {"type": "hole", "dia": dia, "depth": depth, "through": False}
    result = select(*milled(hole, {"type": "bore_mill", "dia": dia, "bottom": -depth}, material=material))
    tool = result["tools"][0]
    assert dia / 2 <= tool["dia"] <= 0.9 * dia and tool["corner_r"] == 0 and tool["info"]["reach"] >= depth


@pytest.mark.parametrize("material", ["aluminium", "steel"])
def test_round_floor_of_a_bore_gets_the_same_corner_radius(material):
    hole = {"type": "hole", "dia": 30, "depth": 20, "through": False}
    op = {"type": "bore_mill", "dia": 30, "bottom": -20}
    tool = select(*milled(hole, {**op, "info": {"floor_r": 2}}, material=material))["tools"][0]
    assert tool["kind"] == "bull_mill" and tool["corner_r"] == 2 and tool["dia"] <= 27 and tool["info"]["reach"] >= 20
    assert select(*milled(hole, op, material=material))["tools"][0]["kind"] == "end_mill"
    refusal = select(*milled(hole, {**op, "info": {"floor_r": 1.7}}, material=material))["refused"][0]
    assert "floor has 1.7 mm" in refusal["reason"] and refusal["closest"].startswith("BULL")


def outline(points, op="area", depth=20.5, **more):
    """Rough and finish around a closed outline of straight lines."""
    segments = [{"kind": "line", "from": [*a, 0], "to": [*b, 0]} for a, b in zip(points, [*points[1:], points[0]])]
    f = {"type": "outer_profile", "corner_r": 0, "depth": depth, "contour": {"closed": True, "segments": segments}}
    return select(*milled(f, {"type": f"{op}_rough", "bottom": -depth, "leave": {"wall": 0.3, "floor": 0}}, {"type": f"{op}_finish", "bottom": -depth}, **more))


CROSS = [(-35, -6), (15, -6), (15, -10), (35, -10), (35, 10), (15, 10), (15, 6), (-35, 6)]


@pytest.mark.parametrize("op", ["area", "contour"])
@pytest.mark.parametrize("material", ["aluminium", "steel"])
def test_outline_with_sharp_inner_corners_gets_a_compromise(op, material):
    result = outline(CROSS, op, material=material)
    (rough, a), (finish, b) = by_op(result)[1], by_op(result)[2]
    assert not result["refused"] and rough["dia"] >= 16 and 8 <= finish["dia"] <= 12
    assert b["info"]["leaves_corner_r"] == finish["dia"] / 2 and "leaves_corner_r" not in a.get("info", {})


@pytest.mark.parametrize("feature", [
    {"type": "slot", "open": True, "width": 8, "length": 20, "corner_r": 0},
    {"type": "pocket", "open": True, "size": [20, 20], "corner_r": 0},
    {"type": "step", "open": True, "size": [20, 20]}])
def test_recess_with_sharp_corners_keeps_the_small_cutter(feature):
    """Two sharp corners at the closed end; an outline in the same operation does not change that."""
    corners = [(20, 4), (0, 4), (0, -4), (20, -4)]
    walls = [{"kind": "line", "from": [*a, 0], "to": [*b, 0]} for a, b in zip(corners, corners[1:])]
    feature = {**feature, "depth": 5, "contour": {"closed": False, "segments": walls}}
    part, features, plan = milled(feature, {"type": "area_rough", "bottom": -5, "leave": {"wall": 0.3}}, {"type": "area_finish", "bottom": -5})
    outer = {"id": "F2", "type": "outer_profile", "faces": ["f2"], "depth": 20, "at": [[0, 0, 0]], "dir": [0, 0, -1], "contour": rounded(80, 60, 5)}
    for extra in ([], [outer]):
        for op in plan["operations"]:
            op["features"] = ["F1", *(f["id"] for f in extra)]
        tool, a = by_op(select(part, {**features, "features": [*features["features"], *extra]}, plan))[2]
        assert tool["dia"] <= 4 and a["info"]["leaves_corner_r"] == tool["dia"] / 2


def test_outline_without_inner_corners_is_not_a_compromise():
    result = outline([(-35, -10), (35, -10), (35, 10), (-35, 10)])
    assert [t["dia"] for t in result["tools"]] == [20] and "info" not in result["assignments"][1]


def test_outline_that_doubles_back_still_gets_a_tool():
    """A contour with a spike: no circle touches all of it, but the area around the part can be cleared all the same."""
    result = outline([(-35, -10), (25, -10), (35, 0), (25, 10), (35, 10), (-35, 10)])
    assert not result["refused"]
    assert result["assignments"][1]["info"]["leaves_corner_r"] >= 4


def test_outline_deeper_than_any_cutter_is_still_refused():
    result = outline(CROSS, depth=140)
    assert len(result["refused"]) == 2 and "140 mm deep" in result["refused"][0]["reason"]


def rounding(material, contour, depth=1, below=10):
    f = {"type": "fillet", "corner_r": depth, "depth": depth, "contour": contour, "info": {"material": material}}
    return select(*milled(f, {"type": "surface_finish", "name": "ROUNDING", "bottom": -depth - below}))


def test_rounded_outside_edge_gets_a_middle_ball():
    for r in (0, 1, 8):                                                     # sharp or round outside corners do not matter
        result = rounding("left", rounded(60, 40, r))
        assert result["tools"][0]["kind"] == "ball_mill" and 6 <= result["tools"][0]["dia"] <= 12
        assert "leaves_corner_r" not in result["assignments"][0].get("info", {})


@pytest.mark.parametrize("r, biggest", [(6, 12), (3.5, 6), (2, 4)])
def test_rounded_pocket_rim_limits_the_ball(r, biggest):
    dia = rounding("right", rounded(60, 40, r))["tools"][0]["dia"]
    assert dia / 2 <= r and biggest / 2 < dia <= biggest


def test_a_ball_needs_only_its_radius_below_the_rounding():
    assert rounding("left", rounded(60, 40, 5), depth=2, below=3)["tools"][0]["dia"] <= 6
    assert "beside the edge" in rounding("left", rounded(60, 40, 5), below=1)["refused"][0]["reason"]
    small = rounding("right", rounded(60, 40, 2), below=30)                 # 31 mm deep for the op, 3 mm for the ball
    assert small["tools"][0]["dia"] <= 4


def test_island_leaves_a_narrow_gap():
    part, features, plan = pocket(60, 60, 8, 10)
    features["features"][0]["contour"]["islands"] = [rounded(46, 46, 2)["segments"]]       # 7 mm all round
    result = select(part, features, plan)
    assert result["tools"][0]["dia"] == 6


def test_pocket_cut_from_the_far_side_sees_the_same_corners():
    part, features, plan = pocket(60, 40, 6, 10)
    for op in plan["operations"]:
        op["setup"] = 2
    assert select(part, features, plan)["tools"][0]["dia"] == 10


def test_keyway_and_open_slot():
    keyway = {"type": "keyway", "closed": True, "width": 12, "length": 45, "corner_r": 6, "depth": 5}
    assert select(*milled(keyway, {"type": "slot_mill", "bottom": -5}))["tools"][0]["dia"] == 10
    slot = {"type": "slot", "open": True, "width": 26, "length": 36, "depth": 50}
    tool = select(*milled(slot, {"type": "slot_mill", "bottom": -50}))["tools"][0]
    assert tool["dia"] < 26 and tool["info"]["reach"] >= 50


def test_t_slot_needs_two_tools():
    slot = {"type": "t_slot", "neck_width": 11, "head_width": 20, "depth": 18}
    result = select(*milled(slot, {"type": "slot_mill", "bottom": -18}, {"type": "slot_mill", "name": "T_SLOT_HEAD", "top": -9, "bottom": -18}))
    neck, head = (by_op(result)[i][0] for i in (1, 2))
    assert neck["kind"] == "end_mill" and neck["dia"] < 11
    assert head["kind"] == "t_slot_cutter" and head["width"] <= 9 and (20 - head["dia"]) <= 11 - head["neck_dia"]


def test_holder_beside_a_shoulder_needs_a_long_drill():
    """A hole 33 mm from the axis, at the foot of an 80 mm long shaft of 20 mm radius: the holder has 13 mm of room."""
    hole = {"type": "hole", "dia": 9, "depth": 12, "through": True, "at": [[33, 0, -80]]}
    drill = {"type": "drill", "dia": 9, "top": -80, "bottom": -92.5}
    shaft = {"id": "f2", "surface": "cylinder", "area": 1, "box": [[-20, -20, -80], [20, 20, 0]], "origin": [0, 0, 0], "axis": [0, 0, 1], "radius": 20, "outward": True}
    part, features, plan = milled(hole, drill, faces=[shaft])
    part["envelope"] = {"kind": "cylinder", "min": [-45, -45, -92], "max": [45, 45, 0], "radius": 45}
    assert select(part, features, plan)["tools"][0]["stickout"] > 92.5
    features["features"][0]["at"] = [[43, 0, -80]]
    assert select(part, features, plan)["tools"][0]["stickout"] < 60


def test_side_hole_keeps_the_holder_out_of_the_vice():
    """A radial hole: at B90 the holder lies along the vice, so its radius counts."""
    hole = {"type": "hole", "dia": 11, "depth": 20, "at": [[30, 0, -10]], "dir": [-1, 0, 0]}
    part, features, plan = milled(hole, {"type": "drill", "dia": 11, "plane": {"B": 90, "C": 0}, "top": 30, "bottom": 10})
    setup = plan["setups"][0]["holding"]
    setup["z"] = [-10 - 25, -60]                                            # the holder's radius is 17 mm
    assert not select(part, features, plan)["refused"]
    setup["z"] = [-10 - 8, -60]
    assert "vice" in select(part, features, plan)["refused"][0]["reason"]


def test_drill_reamer_and_tap():
    hole = {"type": "hole", "dia": 5, "depth": 12, "thread_hint": "M6 tap drill"}
    result = select(*milled(hole, {"type": "drill", "dia": 5, "bottom": -14}, {"type": "tap", "bottom": -12}))
    tap, a = by_op(result)[2]
    assert (tap["dia"], tap["pitch"]) == (6, 1) and a["feed"] == a["rpm"] * tap["pitch"]
    odd = select(*milled({**hole, "dia": 7.77}, {"type": "drill", "dia": 7.77, "bottom": -12}))
    assert odd["refused"][0]["closest"].startswith("DRILL_D7.75")
    assert select(*milled({**hole, "dia": 8}, {"type": "ream", "dia": 8, "bottom": -12}))["tools"][0]["name"] == "D8_REAMER_H7"
    deep = select(*milled({**hole, "dia": 10}, {"type": "drill", "dia": 10, "bottom": -85}))
    assert deep["tools"][0]["flute_len"] > 85 and deep["assignments"][0]["peck"] <= 10


def test_chamfers():
    edge = {"type": "chamfer", "width": 1, "angle": 45}
    tool = select(*milled(edge, {"type": "chamfer_mill", "bottom": -1}))["tools"][0]
    assert tool["point_angle"] == 90 and (tool["dia"] - tool["tip_dia"]) / 2 >= 1
    assert select(*milled({**edge, "angle": 30}, {"type": "chamfer_mill", "bottom": -1}))["tools"][0]["point_angle"] == 60
    assert "degree" in select(*milled({**edge, "angle": 20}, {"type": "chamfer_mill", "bottom": -1}))["refused"][0]["reason"]


@pytest.mark.parametrize("angle", [82, 100, 120])
def test_american_screws_and_rivets_get_their_countersink(angle):
    slope = math.tan(math.radians(angle / 2))
    for bore, rim in ((2.95, 5.72), (5.55625, 11.1125), (6.7564, 12.9), (13.5, 22)):         # about No 4, 3/16, 1/4 and 1/2 inch flat heads
        op = {"type": "chamfer_mill", "name": "COUNTERSINK", "dia": rim, "bottom": -(rim - bore) / 2 / slope, "info": {"angle": angle, "hole_dia": bore}}
        tool, a = by_op(select(*milled({"type": "hole", "dia": bore, "depth": 20, "through": True}, op)))[1]
        assert tool["point_angle"] == angle and tool["dia"] >= rim and tool["tip_dia"] < bore
        assert "measure the flat" in a["info"]["notes"][0]
    tool = select(*milled({"type": "chamfer", "width": 1, "angle": angle / 2}, {"type": "chamfer_mill", "bottom": -1 / slope}))["tools"][0]
    assert tool["point_angle"] == angle and tool["catalogue"].startswith("CHAMFER") and (tool["dia"] - tool["tip_dia"]) / 2 >= 1


def tapered(dia, **drill):
    """A through hole that is all cone, 11.2987 mm at its narrow end: drill, then the boring bar."""
    part, features, plan = turned(inner=[(7, 0), (5.64935, -11)], op="id_rough", before=[
        {"type": "drill", "mode": "mill", "features": ["F1"], "dia": dia, "top": 0, "bottom": -11.5, "info": {"at": [[0, 0, 0]]}, **drill}])
    features["features"][0].update(type="id_taper", dia=14, dia2=11.2987, z=[0, -11])
    return part, features, plan


def test_a_pilot_drill_may_be_smaller_than_planned():
    result = select(*tapered(11.2987))
    drill, a = by_op(result)[1]
    assert drill["dia"] == 10.25 and a["reason"].startswith("Pilot") and by_op(result)[2][0]["min_bore"] <= 10.25       # 0.5 mm a side is left
    assert by_op(select(*tapered(10)))[1][0]["dia"] == 10                       # a size that is sold is kept
    part, features, plan = tapered(11.2987)
    plan["operations"].pop()                                                    # nothing comes after it: then it has to be the size of the hole
    assert "11.2987" in select(part, features, plan)["refused"][0]["reason"]


def test_a_drill_on_the_axis_counts_for_the_bar_whatever_its_feature_is():
    assert "no hole" in select(*tapered(10, info={"at": [[5, 0, 0]]}))["refused"][0]["reason"]
    assert not select(*tapered(10))["refused"]


def through_bore(segments, first, second):
    """Drilled and bored from both ends: the ranges of setup 1 and setup 2."""
    part, features, plan = turned(inner=[(9, 0), (9, -40)])
    features["features"] = [{"id": i, "type": "id_taper", "faces": ["f1"]} for i in ("F1", "F2")]
    features["turned_profile"]["inner"] = segments
    before = {"id": 1, "setup": 1, "type": "drill", "mode": "mill", "features": ["F1"], "dia": 10, "top": 0, "bottom": -42, "info": {"at": [[0, 0, 0]]}}
    bars = [(1, "id_rough", first), (1, "id_finish", first), (2, "id_rough", second), (2, "id_finish", second)]
    own = {1: ["F1"], 2: [segments[-1]["feature"]]}
    plan["setups"] = copy.deepcopy(plan["setups"])
    plan["setups"][1]["setup_from_part"][2][3] = -40                            # turned over, a part 40 mm long
    plan["operations"] = [before, *({"id": i, "setup": n, "type": t, "mode": "turn", "features": own[n], "z_range": z} for i, (n, t, z) in enumerate(bars, 2))]
    plan["operations"] = [{"name": o["type"].upper(), "plane": {"B": 0, "C": 0}, **o} for o in plan["operations"]]
    return {op: tool["min_bore"] for op, (tool, _) in by_op(select(part, features, plan)).items() if op > 1}


def test_a_bar_fits_the_narrowest_place_of_an_arc():
    arc = [{"kind": "arc", "from": [10, 0], "to": [10, -40], "centre": [58, -20], "ccw": False, "feature": "F1"}]
    bores = through_bore(arc, [0, -40.5], [-40, -20])                           # 12 mm at Z-20, 20 mm at the ends
    assert max(bores[2], bores[4]) <= 10 and bores[3] <= 11 and bores[5] <= 12


def test_a_bar_fits_the_roughed_hole_behind_a_finished_throat():
    cones = [{"kind": "line", "from": [9, 0], "to": [6, -20], "feature": "F1"}, {"kind": "line", "from": [6, -20], "to": [9, -40], "feature": "F2"}]
    assert through_bore(cones, [0, -21], [-40, -20])[5] < 12                    # finished to 12 mm only as far as Z-21
    assert through_bore(cones, [0, -40.5], [-40, -20])[5] == 12                 # there the first bar went straight on to the end


# ---- hard limits of turning

def test_falling_profile_needs_a_slimmer_insert():
    def insert(angle, op="od_finish"):
        drop = 10 * math.tan(math.radians(angle))
        return select(*turned([(20, 0), (20, -20), (20 - drop, -30), (20 - drop, -60)], op=op))
    assert insert(0)["tools"][0]["insert_angle"] == 55
    assert insert(30)["tools"][0]["insert_angle"] == 55 == insert(30, "od_rough")["tools"][0]["insert_angle"]
    for angle in (45, 60):
        tool = insert(angle)["tools"][0]
        assert tool["insert_angle"] == 35 and 180 - 35 - tool["lead_angle"] >= angle
    square = select(*turned([(15, 0), (20, -10), (20, -20), (15, -20), (15, -60)]))      # the wall belongs to the other side
    assert square["tools"][0]["insert_angle"] == 55 and "Z-20 is not cut here" in square["assignments"][0]["info"]["notes"][0]
    refusal = select(*turned([(20, 0), (20, -20), (15, -20), (15, -40), (20, -40), (20, -60)]))["refused"][0]
    assert "falls by 90" in refusal["reason"] and refusal["closest"].startswith("VNMG")


def test_countersink_is_sized_by_the_operation():
    """The hole's own countersink is the front one, 8 mm; the operation cuts the one at the back, 16 mm."""
    hole = {"type": "hole", "dia": 6, "depth": 20, "through": True, "csink_dia": 8, "csink_angle": 90, "info": {"back": {"csink_dia": 16}}}
    op = {"type": "chamfer_mill", "name": "COUNTERSINK", "dia": 16, "bottom": -5, "info": {"angle": 90, "hole_dia": 6}}
    tool, a = by_op(select(*milled(hole, op)))[1]
    assert (tool["dia"] - tool["tip_dia"]) / 2 >= 5 and tool["tip_dia"] < 6 and a["depth_of_cut"] == 5
    del hole["csink_dia"], hole["csink_angle"]
    assert select(*milled(hole, op))["tools"][0] == tool
    assert "75 degrees" in select(*milled(hole, {**op, "info": {"angle": 75, "hole_dia": 6}}))["refused"][0]["reason"]
    tiny = {**op, "dia": 2.4, "bottom": -0.8, "info": {"angle": 90, "hole_dia": 0.8}}
    assert select(*milled(hole, tiny))["tools"][0]["tip_dia"] < 0.8


def waist(fall, rise, op="od_finish", listed=True):
    """A V-shaped recess, a groove feature of its own, between two plain diameters."""
    a, b = (5 / math.tan(math.radians(x)) if x < 90 else 0 for x in (fall, rise))
    points = [(20, -20), (15, -20 - a), (15, -30 - a), (20, -30 - a - b)]
    part, features, plan = turned([(20, 0), *points, (20, -60)], op=op)
    for s in features["turned_profile"]["outer"][1:4]:
        s["feature"] = "F2"
    features["features"].append({"id": "F2", "type": "od_groove", "faces": ["f2"]})
    if listed:
        plan["operations"][0]["features"] = ["F2"]
    return select(part, features, plan)


@pytest.mark.parametrize("op", ["od_rough", "od_finish"])
@pytest.mark.parametrize("fall, rise, insert, lead", [(30, 90, 55, 93), (45, 45, 35, 93), (50, 90, 35, 93), (70, 70, 35, 72.5), (70, 45, 35, 72.5)])
def test_waist_gets_the_insert_that_clears_its_walls(op, fall, rise, insert, lead):
    tool = waist(fall, rise, op)["tools"][0]
    assert (tool["insert_angle"], tool["lead_angle"]) == (insert, lead)


def test_waist_limits():
    cuts = [waist(f, 60, "od_rough")["assignments"][0]["depth_of_cut"] for f in (20, 45)]
    assert cuts[0] > cuts[1]                                                # the slimmer insert takes less
    assert "rises by 90" in waist(70, 90)["refused"][0]["reason"]
    assert "falls by 90" in waist(90, 45)["refused"][0]["reason"]
    assert waist(70, 70, listed=False)["tools"][0]["insert_angle"] == 55       # not part of the operation: does not count


@pytest.mark.parametrize("dia, rim", [(1, 2.12), (1.25, 2.65), (1.6, 3.35), (2, 4.25), (2.5, 5.3), (3.15, 6.7), (4, 8.5), (5, 10.6), (6.3, 13.2), (8, 17), (10, 21.2)])
def test_pilots_of_din_332_centre_holes_are_stocked(dia, rim):
    drill = {"type": "drill", "dia": dia, "bottom": -rim}
    assert select(*milled({"type": "hole", "dia": dia, "depth": rim}, drill))["tools"][0]["dia"] == dia


@pytest.mark.parametrize("rim, bore", [(5, 2), (8.4, 4), (13.2, 6.3), (17, 8), (22, 10)])
def test_centre_hole_gets_a_60_degree_countersink(rim, bore):
    deep = (rim - bore) / 2 / math.tan(math.radians(30))
    op = {"type": "chamfer_mill", "name": "COUNTERSINK", "dia": rim, "bottom": -deep, "info": {"angle": 60, "hole_dia": bore}}
    tool, a = by_op(select(*milled({"type": "hole", "dia": bore, "depth": 2 * rim}, op)))[1]
    assert tool["point_angle"] == 60 and tool["tip_dia"] < bore and tool["dia"] / 2 * 0.9 - tool["tip_dia"] / 2 >= (rim - bore) / 2
    assert tool["flute_len"] >= deep


def test_the_second_setup_feeds_the_other_way():
    part, features, plan = turned([(10, 0), (10, -20), (16, -30), (16, -60)])                  # rises by 31 degrees in setup 1
    assert select(part, features, plan)["tools"][0]["insert_angle"] == 55
    plan["operations"][0]["setup"] = 2
    features["turned_profile"]["outer"][1]["from"], features["turned_profile"]["outer"][0]["to"] = [6, -20], [6, -20]     # 45 degrees
    assert select(part, features, plan)["tools"][0]["insert_angle"] == 35


def test_nose_radius_stays_below_the_smallest_fillet():
    part, features, plan = example("T01_motor_shaft")
    for f in features["features"]:
        if f["type"] == "od_fillet":
            f["corner_r"] = 0.5
    for s in features["turned_profile"]["outer"]:                          # the same fillets, half as big
        if s["kind"] == "arc":
            front = s["from"][1] - s["to"][1]
            s.update({"from": [15, -69.5], "to": [15.5, -70], "centre": [15.5, -69.5]} if s["from"][0] == 15 else
                     {"from": [15.5, -110], "to": [15, -110.5], "centre": [15.5, -110.5]})
            assert front > 0
    result = select(part, features, plan)
    within_limits(result, features, plan)
    assert {t["nose_r"] for t in result["tools"] if t["kind"] == "turn_od"} == {0.4}


def test_groove_width_and_depth():
    groove = {"id": "F2", "type": "od_groove", "faces": ["f2"], "dia": 30, "width": 3.4, "z": [-20, -23.4], "parent": "F3"}
    step = {"id": "F3", "type": "od_step", "faces": ["f3"], "dia": 36}
    part, features, plan = turned([(18, 0), (18, -60)], op="od_groove", features=[groove, step])
    plan["operations"][0]["features"] = ["F2"]
    assert select(part, features, plan)["tools"][0]["width"] == 3
    groove["dia"] = 16                                                      # 10 mm deep
    assert select(part, features, plan)["tools"][0]["max_depth"] >= 10
    groove["width"] = 0.8
    assert "0.8 mm" in select(part, features, plan)["refused"][0]["reason"]


def test_groove_beside_a_shoulder_needs_a_longer_insert():
    groove = {"id": "F2", "type": "od_groove", "faces": ["f2"], "dia": 25, "width": 2.6, "z": [-20, -22.6], "parent": "F3"}
    step = {"id": "F3", "type": "od_step", "faces": ["f3"], "dia": 28}
    part, features, plan = turned([(14, 0), (14, -60)], op="od_groove", features=[groove, step])
    op = plan["operations"][0]
    op["features"] = ["F2"]
    plain = select(part, features, plan)
    assert plain["tools"][0]["width"] == 2.5 and plain["tools"][0]["max_depth"] < 7.5
    op["info"] = {"reach": 7.5}
    beside = select(part, features, plan)
    assert beside["tools"][0]["max_depth"] >= 7.5 and "shoulder" in beside["assignments"][0]["reason"]
    assert beside["assignments"][0]["depth_of_cut"] == plain["assignments"][0]["depth_of_cut"] == 1.5
    op["info"] = {"reach": 40}
    assert "shoulder" in select(part, features, plan)["refused"][0]["reason"]


def round_groove(radius, quarters=True, op="od_groove"):
    """A half-round groove in a 50 mm shaft (or bore), drawn as one arc or as two quarters."""
    sign = 1 if op == "od_groove" else -1
    a, low, b = [25, -20], [25 - sign * radius, -20 - radius], [25, -20 - 2 * radius]
    arc = lambda p, q: {"kind": "arc", "from": p, "to": q, "centre": [25, -20 - radius], "ccw": sign < 0, "feature": "F2"}      # noqa: E731
    part, features, plan = turned([(25, 0), (25, -60)], op="od_groove") if sign > 0 else turned(
        inner=[(25, 0), (25, -60)], op=op, before=[{"type": "drill", "features": ["F1"], "dia": 40, "top": 0, "bottom": -60}])
    features["turned_profile"]["outer" if sign > 0 else "inner"] = [arc(a, low), arc(low, b)] if quarters else [arc(a, b)]
    features["features"].append({"id": "F2", "type": op, "faces": ["f2"]})
    plan["operations"][-1].update(features=["F2"], z_range=[-20, -20 - 2 * radius])
    return select(part, features, plan)


@pytest.mark.parametrize("quarters", [True, False])
@pytest.mark.parametrize("radius, width", [(5, 3), (8, 5), (1.5, 1.5)])
def test_round_groove_gets_a_full_radius_insert(radius, width, quarters):
    tool = round_groove(radius, quarters)["tools"][0]
    assert tool["width"] == width and tool["nose_r"] == width / 2 < radius and tool["max_depth"] >= radius


def test_round_groove_limits():
    assert round_groove(2, op="id_groove")["tools"][-1]["nose_r"] <= 1
    assert "floor of the groove" in round_groove(0.6)["refused"][0]["reason"]
    assert "deep" in round_groove(12)["refused"][0]["reason"]


def test_groove_goes_into_the_finished_bore():
    """The bar needs 20 mm: the bore has them after id_finish, not before."""
    part, features, plan = turned(inner=[(10, 0), (10, -30)], op="id_groove", before=[
        {"type": "drill", "features": ["F1"], "dia": 18, "top": 0, "bottom": -30}, {"type": "id_rough", "mode": "turn", "features": ["F1"], "z_range": [0, -30]},
        {"type": "id_finish", "mode": "turn", "features": ["F1"], "z_range": [0, -30]}])
    features["features"].append({"id": "F2", "type": "id_groove", "faces": ["f2"], "dia": 28, "width": 3, "parent": "F1", "z": [-10, -13]})
    features["features"][0]["dia"] = 20
    plan["operations"][-1].update(features=["F2"], z_range=[-10, -13])
    result = select(part, features, plan)
    assert not result["refused"] and by_op(result)[4][0]["min_bore"] == 20
    plan["operations"] = [o for o in plan["operations"] if o["type"] != "id_finish"]
    assert "one of 19 mm" in select(part, features, plan)["refused"][0]["reason"]


@pytest.mark.parametrize("bore, deep", [(8.2, 1), (10.5, 2), (14, 2.4)])
def test_small_bores_get_a_small_grooving_bar(bore, deep):
    part, features, plan = turned(inner=[(bore / 2, 0), (bore / 2, -20)], op="id_groove", before=[
        {"type": "drill", "features": ["F1"], "dia": bore, "top": 0, "bottom": -20}])
    features["features"].append({"id": "F2", "type": "id_groove", "faces": ["f2"], "dia": bore + 2 * deep, "width": 1.6, "parent": "F1", "z": [-10, -11.6]})
    features["features"][0]["dia"] = bore
    plan["operations"][-1].update(features=["F2"], z_range=[-10, -11.6])
    tool = by_op(select(part, features, plan))[2][0]
    assert tool["min_bore"] <= bore and tool["width"] <= 1.6 and tool["max_depth"] >= deep


def test_grooving_bar_keeps_room_to_come_off_the_wall():
    part, features, plan = turned(inner=[(10, 0), (10, -30)], op="id_groove", before=[{"type": "drill", "features": ["F1"], "dia": 20, "top": 0, "bottom": -30}])
    features["features"][0]["dia"] = 20
    features["features"].append({"id": "F2", "type": "id_groove", "faces": ["f2"], "dia": 24, "width": 3, "parent": "F1", "z": [-10, -13]})
    plan["operations"][-1].update(features=["F2"], z_range=[-10, -13])
    assert by_op(select(part, features, plan))[2][0]["min_bore"] == 16


def test_deep_big_holes_get_long_taper_shank_drills():
    for depth, standard in ((60, "indexable 3xD"), (121, "DIN 341"), (240, "DIN 1870")):
        tool = select(*milled({"type": "hole", "dia": 24, "depth": depth}, {"type": "drill", "dia": 24, "bottom": -depth}))["tools"][0]
        assert tool["info"]["standard"] == standard and tool["info"]["reach"] >= depth + 7


def test_boring_bar_goes_into_the_drilled_hole():
    bore = [(21, 0), (21, -16), (17.5, -16), (17.5, -45)]

    def bars(dia, depth=45):
        before = [{"type": "drill", "features": ["F1"], "dia": dia, "top": 0, "bottom": -depth}]
        profile = [(r, z * depth / 45) for r, z in bore]
        return select(*turned(inner=profile, op="id_rough", before=before))
    for dia in (12, 20, 30):
        bar = by_op(bars(dia))[2][0]
        assert bar["min_bore"] <= dia and bar["stickout"] >= 45 and bar["tip"] == [1, -1]
    assert by_op(bars(30))[2][0]["shank_dia"] > by_op(bars(12))[2][0]["shank_dia"]
    assert "reaches" in select(*turned(inner=[(21, 0), (21, -200)], op="id_rough", before=[
        {"type": "drill", "features": ["F1"], "dia": 30, "top": 0, "bottom": -100}]))["refused"][0]["reason"]
    assert "no hole" in select(*turned(inner=bore, op="id_rough"))["refused"][0]["reason"]


# ---- speeds

def test_material_changes_speeds():
    part, features, plan = example("M01_mounting_plate")
    rpm = [select(part, features, {**plan, "material": m})["assignments"][1]["rpm"] for m in ("aluminium", "steel", "stainless")]
    assert rpm == sorted(rpm, reverse=True) and rpm[0] > rpm[2]
    part, features, plan = example("T01_motor_shaft")
    css = [select(part, features, {**plan, "material": m})["assignments"][1]["css"] for m in ("aluminium", "steel", "stainless")]
    assert css == sorted(css, reverse=True) and css[0] > css[2]


def test_unknown_material_names_the_known_ones():
    part, features, plan = example("T01_motor_shaft")
    with pytest.raises(ValueError, match="cheese.*aluminium, stainless, steel"):
        select(part, features, {**plan, "material": "cheese"})


def test_spindle_limits():
    part, features, plan = pocket(20, 20, 1.6, 4)
    assert max(a["rpm"] for a in select(part, features, plan)["assignments"]) == 8000
    assert max(a["rpm"] for a in select(part, features, plan, max_mill_rpm=5000)["assignments"]) == 5000
    shaft = select(*example("T01_motor_shaft"), max_turn_rpm=1500)
    assert {a["max_rpm"] for a in shaft["assignments"]} == {1500}


def test_speeds_are_plausible_beside_the_shop_programs():
    """Order of magnitude only: the material of those programs is not known."""
    drill = select(*milled({"type": "hole", "dia": 8.5, "depth": 20}, {"type": "drill", "dia": 8.5, "bottom": -20}))["assignments"][0]
    assert 0.5 < drill["rpm"] / 2696 < 2 and 0.5 < drill["feed"] / 323.5 < 2


def test_tilted_pocket():
    """The 8 x 24 pocket of a 45 degree face: its size and corners must be read in the tilted plane."""
    part, features, plan = pocket(24, 8, 2.5, 4)
    a = math.sqrt(0.5)
    turn = lambda p: [round(a * p[0] + a * p[2] + 70, 6), p[1], round(a * p[2] - a * p[0] - 5, 6)]      # noqa: E731
    f = features["features"][0]
    f.update(at=[turn([0, 0, 0])], dir=[-a, 0, -a])
    for s in f["contour"]["segments"]:
        s.update({k: turn(s[k]) for k in ("from", "to", "centre") if k in s})
    top = (70 - 5) * a
    for op in plan["operations"]:
        op.update(plane={"B": 45, "C": 0}, top=top, bottom=top - 4)
    assert [t["dia"] for t in select(part, features, plan)["tools"]] == [4]


# ---- second round: the holder ran into something, or the floor is cut in two goes

HOLE = {"type": "hole", "dia": 8, "depth": 12}


@pytest.mark.parametrize("feature, op", [
    (HOLE, {"type": "drill", "dia": 8, "bottom": -12}),
    ({"type": "hole", "dia": 47, "depth": 20}, {"type": "bore_mill", "dia": 47, "bottom": -20}),
    ({**HOLE, "csink_dia": 12}, {"type": "chamfer_mill", "dia": 12, "bottom": -2, "info": {"angle": 90, "hole_dia": 8}})])
def test_long_raises_the_holder(feature, op):
    usual = select(*milled(feature, op))["tools"][0]
    long = select(*milled(feature, {**op, "info": {**op.get("info", {}), "long": True}}))
    tool = long["tools"][0]
    assert tool["stickout"] > usual["stickout"] and tool["stickout"] <= 15 * tool["dia"]
    assert feature.get("csink_dia") or tool["holder_dia"] <= usual["holder_dia"]
    assert "holder clear" in long["assignments"][0]["reason"]


def test_long_does_not_touch_the_other_operations():
    drill = {"type": "drill", "dia": 8, "bottom": -12}
    got = by_op(select(*milled(HOLE, drill, {**drill, "info": {"long": True}})))
    assert got[1][0]["stickout"] < got[2][0]["stickout"]


def test_long_is_refused_when_there_is_nothing_longer():
    refusal = select(*turned([(20, 0), (20, -60)], info={"long": True}))["refused"][0]
    assert refusal["closest"].startswith("DNMG") and "further from the part" in refusal["reason"]


def test_slim_holder_where_the_usual_one_does_not_fit():
    """At B90, 18 mm above the vice: too near for the 34 mm nut of an 11 mm drill, not for a mini nut."""
    hole = {"type": "hole", "dia": 11, "depth": 20, "at": [[30, 0, -10]], "dir": [-1, 0, 0]}
    part, features, plan = milled(hole, {"type": "drill", "dia": 11, "plane": {"B": 90, "C": 0}, "top": 30, "bottom": 10})
    plan["setups"][0]["holding"]["z"] = [-10 - 15, -60]
    tool = select(part, features, plan)["tools"][0]
    assert tool["holder_dia"] == 28 and "ER20M" in tool["info"]["holder"]


def test_deep_countersink_gets_a_long_chamfer_tool():
    hole = {**HOLE, "csink_dia": 12, "at": [[33, 0, -50]]}
    op = {"type": "chamfer_mill", "dia": 12, "top": -50, "bottom": -52, "info": {"angle": 90, "hole_dia": 8}}
    shaft = {"id": "f2", "surface": "cylinder", "area": 1, "box": [[-24, -24, -50], [24, 24, 0]], "origin": [0, 0, 0], "axis": [0, 0, 1], "radius": 24, "outward": True}
    tool = select(*milled(hole, op, faces=[shaft]))["tools"][0]
    assert tool["stickout"] >= 53 and tool["point_angle"] == 90


@pytest.mark.parametrize("asked, corner", [(0, 0), (2, 2)])
def test_floor_radius_of_the_operation_comes_first(asked, corner):
    part, features, plan = pocket(60, 40, 6, 10, floor_r=1)
    for op in plan["operations"]:
        op["info"] = {"floor_r": asked}
    assert {t["corner_r"] for t in select(part, features, plan)["tools"]} == {corner}


@pytest.mark.parametrize("bore", [3.5, 4.2, 6, 8, 9.5])
def test_mouth_of_a_small_bore_gets_a_small_bar(bore):
    r = bore / 2
    mouth = {"type": "id_finish", "features": ["F1"], "z_range": [0, -1]}
    before = [{"type": "drill", "features": ["F1"], "dia": bore, "top": 0, "bottom": -20}]
    result = select(*turned(inner=[(r + 1, 0), (r, -1), (r, -20)], op="id_finish", before=before, **{"z_range": mouth["z_range"]}))
    bar, a = by_op(result)[2]
    assert bar["min_bore"] < bore and bar["nose_r"] <= 0.2 and bar["stickout"] >= 1
    assert a["feed"] <= 0.05 and a["depth_of_cut"] <= 0.4


def test_countersink_beside_a_wall_is_no_wider_than_the_room():
    """A 14 mm rim in a pocket floor, 8 mm from a wall that is 11 mm high."""
    hole = {**HOLE, "dia": 12, "csink_dia": 14, "at": [[0, 0, -11]]}
    op = {"type": "chamfer_mill", "dia": 14, "top": -11, "bottom": -12, "info": {"angle": 90, "hole_dia": 12}}
    wall = {"id": "f2", "surface": "plane", "area": 1, "box": [[8, -20, -11], [8, 20, 0]], "origin": [8, 0, 0], "normal": [-1, 0, 0]}
    assert select(*milled(hole, op, faces=[wall]))["tools"][0]["dia"] / 2 <= 8


def rest(r, depth):
    corners = {"type": "pocket", "open": True, "size": [40, 45], "corner_r": r, "floor_r": 0, "depth": depth}
    return select(*milled(corners, {"type": "area_rough", "name": "AREA_REST_ROUGH", "bottom": -depth, "leave": {"wall": 0.3, "floor": 0.1}},
                          {"type": "area_finish", "name": "AREA_REST_FINISH", "bottom": -depth}))


def test_rest_cut_beside_a_high_wall_gets_a_long_neck():
    result = rest(5, 60)
    assert not result["refused"]
    for a in result["assignments"]:
        tool = by_op(result)[a["op"]][0]
        assert tool["dia"] <= 10 and tool["info"]["reach"] >= 60 and tool["neck_dia"] < tool["dia"] and tool["corner_r"] <= 0.5
        assert "foot of the walls" in a["info"]["notes"][0] and a["depth_of_cut"] <= tool["flute_len"]
    assert {t["kind"] for t in rest(5, 25)["tools"]} == {"end_mill"}         # a square cutter wherever one reaches


def test_rest_cut_is_refused_rather_than_done_with_a_bigger_cutter():
    refused = rest(3, 60)["refused"]
    assert len(refused) == 2 and "already cut" in refused[0]["reason"]


def test_nearly_the_floor_radius_is_near_enough():
    """R0.5 in a foot of R0.4 leaves 0.04 mm; R0.3 would cut into it, and an exact one wins."""
    for r, corner in ((0.4, 0.5), (1.9, 2), (1, 1), (0.8, 0.8)):
        result = select(*pocket(60, 40, 6, 10, floor_r=r))
        tool, a = by_op(result)[2]
        assert not result["refused"] and tool["corner_r"] == corner
        assert ("instead of" in str(a.get("info"))) == (corner != r)
    assert select(*pocket(60, 40, 6, 10, floor_r=2.1))["refused"]


@pytest.mark.parametrize("kind", ["drill", "ream", "bore_mill"])
def test_floor_radius_of_the_feature_does_not_disturb_hole_tools(kind):
    hole = {"type": "pocket", "closed": True, "size": [8, 8], "corner_r": 4, "floor_r": 1, "depth": 10}
    assert select(*milled(hole, {"type": kind, "dia": 8, "bottom": -10}))["tools"][0]["kind"] in ("drill", "reamer", "end_mill")


def test_milled_bore_is_a_hole_for_the_boring_bar():
    def finish(bottom, deep=0.5):
        mill = {"type": "bore_mill", "mode": "mill", "features": ["F1"], "dia": 25, "top": 0, "bottom": bottom}
        return select(*turned(inner=[(13, 0), (12.5, -0.5), (12.5, -20)], op="id_finish", before=[mill], z_range=[0, -deep]))
    assert by_op(finish(-5))[2][0]["min_bore"] <= 25
    assert "no hole" in finish(-5, deep=12)["refused"][0]["reason"]         # only as far as it is milled


def test_round_floor_of_a_blind_hole_counts_for_its_bore_mill_only():
    hole = {"type": "hole", "dia": 12, "depth": 15, "through": False, "floor_r": 2, "cbore_dia": 20, "cbore_depth": 5}
    result = select(*milled(hole, {"type": "drill", "name": "PILOT_DRILLING", "dia": 10, "bottom": -5}, {"type": "bore_mill", "dia": 12, "bottom": -15},
                            {"type": "bore_mill", "name": "COUNTERBORE", "dia": 20, "bottom": -5}))
    got = by_op(result)
    assert not result["refused"] and got[2][0]["corner_r"] == 2 and got[3][0]["corner_r"] == 0


@pytest.mark.parametrize("hollow, biggest", [(6, 10), (4, 6), (3, 6)])
def test_ball_along_given_faces_fits_their_hollow(hollow, biggest):
    """The foot of a 60 mm wall, cut from B45: the ball follows one hollow face, and only Milling can judge the room move by move."""
    step = {"type": "step", "open": True, "size": [57, 55], "depth": 60, "floor_r": hollow, "at": [[0, 0, 0]]}
    foot = {"id": "f9", "surface": "cylinder", "area": 1, "box": [[0, -20, -60], [hollow, 20, -60 + hollow]], "origin": [hollow, 0, -60 + hollow],
            "axis": [0, 1, 0], "radius": hollow, "outward": False}
    wall = {"id": "f8", "surface": "plane", "area": 1, "box": [[0, -20, -60], [0, 20, 0]], "origin": [0, 0, 0], "normal": [1, 0, 0]}
    op = {"type": "surface_finish", "plane": {"B": 45, "C": 0}, "top": -38, "bottom": -43, "info": {"faces": ["f9"]}}
    result = select(*milled(step, op, faces=[wall, foot]))
    assert not result["refused"] and result["tools"][0]["kind"] == "ball_mill"
    assert result["tools"][0]["dia"] <= min(biggest, 2 * hollow)
    assert "hollow" in select(*milled(step, op, faces=[wall, {**foot, "radius": 1}]))["refused"][0]["reason"]


def groove_in(points, op="od_groove", small=()):
    """points of the groove, front to back; `small` = indices of the pieces that belong to a smaller groove in it."""
    part, features, plan = turned([(20, 0), *points, (20, -60)], op=op)
    for i, s in enumerate(features["turned_profile"]["outer"][1:-1]):
        s["feature"] = "F3" if i in small else "F2"
    features["features"] += [{"id": "F2", "type": op, "faces": ["f2"]}, {"id": "F3", "type": op, "faces": ["f3"], "parent": "F2"}]
    plan["operations"][-1].update(features=["F2"], z_range=[points[0][1], points[-1][1]])
    return select(part, features, plan)


def test_wide_groove_is_measured_across_a_small_one_in_its_floor():
    points = [(20, -10), (16, -10), (16, -12), (15.5, -12), (15.5, -13.3), (16, -13.3), (16, -15), (20, -15)]
    assert groove_in(points, small=(2, 3, 4))["tools"][0]["width"] == 5


def test_groove_with_a_narrow_deepest_floor():
    """2.2 mm at the bottom, then a slope to a wide upper floor: the insert has to stand on the lower one."""
    points = [(20, -10), (15, -10), (15, -12.2), (16, -13.9), (16, -25), (20, -25)]
    tool = groove_in(points)["tools"][0]
    assert 2 <= tool["width"] <= 2.5
    steps = [(20, -10), (18, -10), (18, -11), (15, -11), (15, -14), (18, -14), (18, -15), (20, -15)]            # narrow ledges do not matter
    assert groove_in(steps)["tools"][0]["width"] == 3


@pytest.mark.parametrize("pilot, rim", [(1, 2.12), (1.25, 2.65), (1.5, 3.2)])
def test_small_centre_hole_gets_a_pointed_60_degree_cutter(pilot, rim):
    deep = (rim - pilot) / 2 / math.tan(math.radians(30))
    hole = {"type": "hole", "dia": pilot, "depth": deep + 1.3 * pilot, "tip": 118}
    ops = [{"type": "drill", "dia": pilot, "bottom": -hole["depth"]},
           {"type": "chamfer_mill", "name": "COUNTERSINK", "dia": rim, "bottom": -deep, "info": {"angle": 60, "hole_dia": pilot}}]
    got = by_op(select(*milled(hole, *ops)))
    tool, a = got[2]
    assert got[1][0]["dia"] == pilot
    assert (tool["kind"], tool["point_angle"]) == ("chamfer_mill", 60) and tool["tip_dia"] <= 0.5 and tool["dia"] * 0.9 >= rim
    # its tip ends inside the drilled hole
    assert (rim - tool["tip_dia"]) / 2 / math.tan(math.radians(30)) <= hole["depth"] + pilot / 2 / math.tan(math.radians(59))
    assert select(*milled({**hole, "depth": deep}, ops[1]))["refused"]       # the hole is too shallow for the point


def test_every_tool_is_described_to_its_tip():
    """Nothing with a pilot in front of its cone, which no field of a tool could show."""
    assert all(t["kind"] != "center_drill" and "pilot" not in t["info"] for t in catalogue.tools())


def test_narrow_takes_a_slimmer_tool():
    hole = {**HOLE, "dia": 12, "csink_dia": 13}
    op = {"type": "chamfer_mill", "dia": 13, "bottom": -0.5, "info": {"angle": 90, "hole_dia": 12}}
    usual = select(*milled(hole, op))["tools"][0]
    result = select(*milled(hole, {**op, "info": {**op["info"], "narrow": True}}))
    tool = result["tools"][0]
    assert tool["dia"] < usual["dia"] and tool["dia"] <= 6 and "slim one" in result["assignments"][0]["reason"]
    assert (0.9 * tool["dia"] - tool["tip_dia"]) / 2 >= 0.5                 # its edge covers the chamfer when it circles
    both = select(*milled(hole, {**op, "info": {**op["info"], "narrow": True, "long": True}}))["tools"][0]
    assert both["stickout"] > usual["stickout"]


def test_narrow_mill_is_about_half_as_big():
    area = {"type": "outer_profile", "depth": 10, "contour": rounded(60, 40, 5)}
    ops = [{"type": "area_finish", "bottom": -10}, {"type": "area_finish", "bottom": -10, "info": {"narrow": True}}]
    usual, slim = (by_op(select(*milled(area, *ops)))[i][0]["dia"] for i in (1, 2))
    assert (usual, slim) == (20, 10)


def test_narrow_is_refused_when_there_is_nothing_slimmer():
    refusal = select(*milled({**HOLE, "dia": 2.3, "depth": 4}, {"type": "bore_mill", "dia": 2.3, "bottom": -4, "info": {"narrow": True}}))["refused"][0]
    assert "is slimmer than EM_D2" in refusal["reason"]


def test_narrow_slot_with_a_round_floor():
    slot = {"type": "slot", "closed": True, "width": 6, "length": 40, "corner_r": 3, "floor_r": 1, "depth": 17}
    result = select(*milled(slot, {"type": "pocket_rough", "bottom": -17, "leave": {"wall": 0.3, "floor": 0.1}}, {"type": "pocket_finish", "bottom": -17}))
    assert not result["refused"]
    for t in result["tools"]:
        assert t["dia"] + 0.6 <= 6 and t["corner_r"] >= 1 and t["info"]["reach"] >= 17
    assert by_op(result)[2][0]["corner_r"] == 1


def test_face_mill_needs_room_for_one_layer_only():
    """54 mm of spare stock come off layer by layer, unless something of the part stands beside the cutter."""
    face = {"type": "flat_face", "size": [60, 60]}
    assert not select(*milled(face, {"type": "face_mill", "top": 54, "bottom": 0}))["refused"]
    post = {"id": "f2", "surface": "plane", "area": 1, "box": [[40, -5, 0], [40, 5, 53]], "origin": [40, 0, 0], "normal": [1, 0, 0]}
    assert select(*milled(face, {"type": "face_mill", "top": 54, "bottom": 0}, faces=[post]))["refused"]


def test_passes_of_a_bull_nose_cutter_overlap():
    """Each pass leaves a round foot, which the flutes of the next one must still reach."""
    got = select(*pocket(60, 40, 5.5, 45, floor_r=1))
    for a in got["assignments"]:
        tool = by_op(got)[a["op"]][0]
        assert a["depth_of_cut"] <= tool["flute_len"] - 2 * tool["corner_r"]


@pytest.mark.parametrize("name", EXAMPLES)
def test_notes_can_stand_in_a_program(name):
    for a in select(*example(name))["assignments"]:
        for note in a.get("info", {}).get("notes", []):
            assert note.isascii() and len(note) <= 120 and not set(note) & set("()[]{}")


def test_waterline_beside_a_round_foot_takes_the_bull_nose_cutter():
    recess = {"type": "pocket", "closed": True, "size": [60, 60], "corner_r": 20, "floor_r": 2, "depth": 12}
    foot = {"type": "pocket_finish", "name": "POCKET_FOOT", "bottom": -12, "info": {"floor_r": 1}}
    water = {"type": "waterline_finish", "bottom": -12, "info": {"faces": ["f9"], "floor_r": 1}}
    result = select(*milled(recess, foot, water))
    assert not result["refused"] and len(result["tools"]) == 1 and result["tools"][0]["corner_r"] == 1
    assert 0 < by_op(result)[2][1]["depth_of_cut"] <= 0.2
    odd = select(*milled(recess, {**water, "info": {"floor_r": 0.7}}))["tools"][0]
    assert odd["corner_r"] == 0.5                                           # never rounder than the foot
    assert select(*milled({**recess, "floor_r": 0}, {"type": "waterline_finish", "bottom": -12}))["tools"][0]["kind"] == "end_mill"


def test_foot_of_a_bore_is_limited_by_the_bore():
    """R0.8 at the foot of a 12 mm bore, 5 deep under a 30 mm one that is 29 deep."""
    foot = {"id": "f9", "surface": "torus", "area": 1, "box": [[-6, -6, -34], [6, 6, -33.2]], "origin": [0, 0, -33.2], "axis": [0, 0, 1], "radius": 5.2,
            "minor_radius": 0.8, "outward": False}
    wall = {"id": "f8", "surface": "cylinder", "area": 1, "box": [[-6, -6, -33.2], [6, 6, -29]], "origin": [0, 0, -34], "axis": [0, 0, 1], "radius": 6, "outward": False}
    upper = {**wall, "id": "f7", "box": [[-15, -15, -29], [15, 15, 0]], "radius": 15}
    fillet = {"type": "id_fillet", "corner_r": 0.8, "z": [-33.2, -34], "faces": ["f9"]}
    op = {"type": "waterline_finish", "top": -33.2, "bottom": -34, "info": {"faces": ["f9"], "floor_r": 0, "at": [[0, 0, 0]]}}
    result = select(*milled(fillet, op, faces=[foot, wall, upper]))
    tool = result["tools"][0]
    assert not result["refused"] and 3 < tool["dia"] <= 0.9 * 12 and "walk round" in result["assignments"][0]["reason"]
    assert tool["info"]["reach"] >= 5 and tool["stickout"] >= 34            # the wall beside it, and the holder above the part


def test_ceiling_of_a_groove_is_no_wall():
    """A level face that looks away from the tool, with a hole in it: the countersink below it has the whole hole as its room."""
    hole = {**HOLE, "dia": 8, "csink_dia": 9, "at": [[0, 0, -9]]}
    op = {"type": "chamfer_mill", "dia": 9, "top": -9, "bottom": -9.5, "info": {"angle": 90, "hole_dia": 8}}
    ceiling = {"id": "f2", "surface": "plane", "area": 1, "box": [[-30, -30, -8], [30, 30, -8]], "origin": [0, 0, -8], "normal": [0, 0, -1]}
    assert not select(*milled(hole, op, faces=[ceiling]))["refused"]


def test_narrow_groove_takes_the_next_narrower_insert_with_the_reach():
    points = [(20, -10), (12, -10), (12, -40), (20, -40)]
    seen = []
    for info in ({}, {"narrow": True}):
        part, features, plan = turned([(20, 0), *points, (20, -60)], op="od_groove", info={"reach": 8, **info})
        for s in features["turned_profile"]["outer"][1:-1]:
            s["feature"] = "F2"
        features["features"].append({"id": "F2", "type": "od_groove", "faces": ["f2"]})
        plan["operations"][-1].update(features=["F2"], z_range=[-10, -40])
        tool = select(part, features, plan)["tools"][0]
        assert tool["max_depth"] >= 8
        seen.append(tool["width"])
    assert seen == [5, 4]


def test_narrow_turning_takes_a_more_pointed_insert():
    usual, slim = (select(*turned([(20, 0), (20, -60)], op="od_rough", info=i))["tools"][0]["insert_angle"] for i in ({}, {"narrow": True}))
    assert (usual, slim) == (80, 55)


def test_narrow_finish_turning_takes_the_next_smaller_nose():
    def nose(points, op="od_finish", **more):
        return select(*turned(**{"inner" if op == "id_finish" else "outer": points}, op=op, **more))["tools"][-1]["nose_r"]
    plain, corner = [(20, 0), (20, -60)], [(20, 0), (20, -30), (30, -30), (30, -60)]
    bore = {"op": "id_finish", "before": [{"type": "drill", "features": ["F1"], "dia": 20, "top": 0, "bottom": -30}]}
    narrow = {"info": {"narrow": True}}
    assert (nose(plain), nose(plain, **narrow)) == (0.8, 0.4)
    assert (nose(corner), nose(corner, **narrow)) == (0.4, 0.2)
    assert nose([(11, 0), (11, -20), (10, -20), (10, -30)], **bore, **narrow) < nose([(11, 0), (11, -20), (10, -20), (10, -30)], **bore)
    small = {"op": "id_finish", "before": [{"type": "drill", "features": ["F1"], "dia": 4, "top": 0, "bottom": -12}]}
    assert nose([(2.2, 0), (2.2, -10)], **small, **narrow) == 0.15          # there is none smaller: it stays


def test_inner_corners_count_however_open_and_at_the_ends_of_the_cut():
    open_corner = [(10, 0), (10, -20), (12, -30), (12, -40)]                # 11 degrees
    assert select(*turned(open_corner, op="od_finish"))["tools"][0]["nose_r"] == 0.4
    part, features, plan = turned(open_corner, op="od_finish")
    features["features"].append({"id": "F2", "type": "od_step", "faces": ["f2"]})
    for segment, z_range in ((0, [-20, -40]), (1, [0, -20])):               # the other side of the corner is cut by another operation
        for i, s in enumerate(features["turned_profile"]["outer"]):
            s["feature"] = "F1" if (i > 0) == (segment == 0) else "F2"
        plan["operations"][0]["z_range"] = z_range
        assert select(part, features, plan)["tools"][0]["nose_r"] == 0.4
    assert select(*turned(open_corner, op="od_rough"))["tools"][0]["nose_r"] == 0.8


def test_groove_insert_reaches_every_hollow():
    """Two floors: a wide one, and at the same depth a hollow of 3.4 mm with a slope beside it. The insert has to reach both."""
    points = [(20, -10), (12, -10), (12, -30), (14, -30), (14, -36), (12, -39.4), (12, -42.8), (20, -42.8)]
    assert 3 <= groove_in(points)["tools"][0]["width"] <= 4
    assert groove_in([(20, -10), (12, -10), (12, -30), (20, -30)])["tools"][0]["width"] == 5


def ball(z_range, setup=1, op="od_finish"):
    """A ball of 60 mm on the axis, Z0 to Z-60, one arc from pole to pole."""
    part, features, plan = turned([(0, 0), (0, -60)], op=op)
    features["turned_profile"]["outer"] = [{"kind": "arc", "from": [0, 0], "to": [0, -60], "centre": [0, -30], "ccw": True, "feature": "F1"}]
    plan["operations"][0].update(z_range=z_range, setup=setup)
    plan["setups"][1]["setup_from_part"] = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, -60]]
    return select(part, features, plan)


@pytest.mark.parametrize("op", ["od_rough", "od_finish"])
def test_an_arc_is_judged_only_inside_the_z_range(op):
    usual = "CNMG" if op == "od_rough" else "DNMG"
    for z_range, setup in (([0, -30], 1), ([-60, -30], 2)):                 # each half rises towards the equator
        result = ball(z_range, setup, op)
        assert not result["refused"] and result["tools"][0]["catalogue"].startswith(usual)
        assert not any("not cut here" in n for n in result["assignments"][0].get("info", {}).get("notes", []))
    past = ball([0, -40], op=op)["tools"][0]                                # 19.5 degrees down on the far side
    assert 180 - past["lead_angle"] - past["insert_angle"] >= 19.4


def test_a_line_is_cut_at_the_z_range_too():
    """A fall that starts behind the range does not count, one that starts in it does."""
    points = [(15, 0), (20, -10), (20, -30), (12, -34), (12, -50), (20, -58), (20, -60)]
    assert select(*turned(points, z_range=[0, -30]))["tools"][0]["insert_angle"] == 55
    assert "not cut here" not in str(select(*turned(points, z_range=[0, -30]))["assignments"])


def test_overlap_of_two_setups_does_not_ask_for_a_slim_insert():
    """Setup 1 runs 6 mm past the equator of a ball (falling by 12 degrees there); setup 2 turns that half anyway."""
    part, features, plan = turned([(0, 0), (0, -60)], op="od_rough")
    features["turned_profile"]["outer"] = [{"kind": "arc", "from": [0, 0], "to": [0, -60], "centre": [0, -30], "ccw": True, "feature": "F1"}]
    op = plan["operations"][0]
    op["z_range"] = [0, -36]
    alone = select(part, features, plan)["tools"][0]["insert_angle"]
    plan["setups"][1]["setup_from_part"] = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, -60]]
    plan["operations"].append({**op, "id": 2, "setup": 2, "z_range": [-60, -30]})
    result = select(part, features, plan)
    assert alone < 80 and [t["insert_angle"] for t in result["tools"]] == [80]


def recess_of_steps(points, op="od_groove", sign=1, outer=30, **info):
    """points of a hollow whose pieces are steps and tapers, each a feature; the last one is outside the operation."""
    part, features, plan = turned([(outer, 0), (outer, -100)], op=op, info={"recess": True, **info})
    ids = [f"F{k}" for k in range(2, len(points) + 1)]
    features["features"] += [{"id": i, "type": "od_step", "faces": [i.lower()]} for i in ids]
    features["turned_profile"]["outer"] = [{"kind": "line", "from": list(a), "to": list(b), "feature": i} for a, b, i in zip(points, points[1:], ids)]
    plan["operations"][0].update(features=ids[:-1], z_range=[-20, points[-2][1]])
    return select(part, features, plan)


def test_recess_without_a_groove_feature_is_measured_from_the_profile():
    steps = [(27.2, -5), (27.2, -20), (16, -20), (16, -30), (22.4, -50)]           # the first step begins outside the recess
    result = recess_of_steps(steps, width=10, depth=6.4, reach=11.2)
    tool, = result["tools"]
    assert not result["refused"] and tool["kind"] == "groove_od" and tool["width"] <= 10 and tool["max_depth"] >= 11.2
    taper = [(32.8, -20), (19.6, -21.6), (19.6, -40.8), (16, -90)]
    tool, = recess_of_steps(taper, width=20.8, depth=13.2, reach=13.2)["tools"]
    assert tool["max_depth"] >= 13.2
    narrow = [(27.2, -20), (24, -20), (24, -22.2), (27.2, -40)]
    assert recess_of_steps(narrow, width=2.2, depth=3.2)["tools"][0]["width"] <= 2.2
    assert "deep" in recess_of_steps(steps, width=10, depth=60)["refused"][0]["reason"]


def test_insert_passes_under_a_higher_place_in_front_of_the_cut():
    points = [(32.8, 0), (32.8, -20), (19.6, -21.6), (19.6, -40.8), (24, -60), (24, -90)]
    part, features, plan = turned(points, op="od_rough")
    features["features"].append({"id": "F2", "type": "od_step", "faces": ["f2"]})
    for s in features["turned_profile"]["outer"][:3]:
        s["feature"] = "F2"                                                 # the wall and the recess belong to other operations
    plan["operations"][0]["z_range"] = [-40.8, -90]
    result = select(part, features, plan)
    tool, = result["tools"]
    assert 180 - tool["lead_angle"] - tool["insert_angle"] >= 32.4          # atan(13.2 / 20.8)
    assert "in front of the cut" in result["assignments"][0]["reason"]
    features["turned_profile"]["outer"][2]["feature"] = "F1"
    plan["operations"][0]["z_range"] = [-22, -90]                           # right behind the wall: no insert gets there, said in a note
    result = select(part, features, plan)
    assert result["tools"] and "in front" in result["assignments"][0]["info"]["notes"][0]


def test_recess_without_a_level_floor_is_refused_with_that_reason():
    slope = [(27, -20), (16, -20), (10, -50), (27, -90)]                           # deepest at its open end
    refused, = recess_of_steps(slope, width=30, depth=17)["refused"]
    assert "no level floor" in refused["reason"]


@pytest.mark.parametrize("fall, free", [(2, 5), (4, 32), (29, 32), (31, 52), (49, 52), (51.84, 72.5), (71.5, 72.5)])
def test_insert_keeps_its_flank_off_the_falling_wall(fall, free):
    deep = 10
    end = -20 - deep / math.tan(math.radians(fall))
    part, features, plan = turned([(30, 0), (30, -20), (20, end), (20, end - 20)], op="od_rough")
    tool, = select(part, features, plan)["tools"]
    assert 180 - tool["lead_angle"] - tool["insert_angle"] == free          # 2 degrees of room, or the next insert if there is one


def test_small_ball_mills_with_a_neck():
    necks = {t["dia"]: t for t in catalogue.tools() if t["catalogue"].startswith("BALL") and "NECK" in t["catalogue"] and t["dia"] < 6}
    assert set(necks) == {3, 4, 5}
    for d, t in necks.items():
        assert t["neck_dia"] < d and t["flute_len"] <= 5 and t["info"]["reach"] in (20, 25) and t["stickout"] >= 39


def test_floor_of_a_drilled_hole_takes_a_cutter_that_goes_down_freely():
    """The drill has the full size, only its cone is milled: no helix, but the reach counts from the mouth."""
    hole = {"type": "hole", "dia": 11, "depth": 49, "through": False, "cbore_dia": 17, "cbore_depth": 32}
    op = {"type": "bore_mill", "dia": 11, "bottom": -49}
    drill = {"type": "drill", "dia": 11, "bottom": -45.6}
    assert select(*milled(hole, op))["refused"]
    for material in ("aluminium", "steel"):
        result = select(*milled(hole, drill, {**op, "top": -45.6, "info": {"drilled": 11}}, material=material))
        tool = result["tools"][-1]
        assert not result["refused"] and tool["dia"] == 10 and tool["corner_r"] == 0 and tool["info"]["reach"] >= 49 and tool["stickout"] >= 50
        assert "goes down freely" in result["assignments"][-1]["reason"]
    tight = select(*milled({**hole, "dia": 10.45}, {**op, "dia": 10.45, "top": -45.6, "info": {"drilled": 10.45}}))["refused"][0]
    assert "drilled 10.45 mm hole" in tight["reason"]
    deep = select(*milled({**hole, "depth": 130}, {**op, "top": -126.6, "bottom": -130, "info": {"drilled": 11}}))["refused"][0]
    assert "the cut is 130 mm deep" in deep["reason"]
    low = {"drilled": 11, "mouth": -32}                                     # drilled from the floor of a counterbore that is there already
    assert select(*milled({**hole, "depth": 70}, {**op, "top": -66.6, "bottom": -70, "info": low}))["tools"][0]["info"]["reach"] >= 38


def test_groove_at_the_foot_of_a_blind_bore_is_measured_from_the_bore():
    """The flat floor of the bore belongs to the groove, and it runs on to the axis."""
    bore, groove = [(18, 0), (18, -46)], [(18, -46), (19.5, -49), (19.5, -55), (0, -55)]
    drill = {"type": "drill", "features": ["F1"], "dia": 36, "top": 0, "bottom": -55}
    for turn in (False, True):
        part, features, plan = turned(inner=[*bore, *groove[1:]], op="id_groove", before=[drill], info={"reach": 1.5}, z_range=[-46, -55])
        lines = features["turned_profile"]["inner"]
        for s in lines[1:]:
            s["feature"] = "F2"
        features["features"].append({"id": "F2", "type": "id_groove", "faces": ["f2"], "dia": 39, "width": 9, "z": [-46, -55]})
        plan["operations"][-1]["features"] = ["F2"]
        if turn:                                                            # the same bore from the back of the part
            features["turned_profile"]["inner"] = [{**s, "from": [s["to"][0], -s["to"][1]], "to": [s["from"][0], -s["from"][1]]} for s in lines[::-1]]
            features["features"][-1]["z"] = [55, 46]
            plan["operations"][-1]["z_range"] = [46, 55]
            plan["setups"][0]["setup_from_part"] = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0]]
            plan["operations"][0].update(top=0, bottom=-55)
        result = select(part, features, plan)
        tool = result["tools"][-1]
        assert tool["kind"] == "groove_id" and 1.5 <= tool["max_depth"] <= 4.5, result["refused"]
        assert "deep enough for 1.5 mm" in result["assignments"][-1]["reason"]


@pytest.mark.parametrize("dia, depth, tool", [(3, 8, "EM_D3"), (10, 78, "FLAT_DRILL_D10"), (9, 78, "FLAT_DRILL_D9"), (11, 49, "EM_D10_XXL"), (4, 38, "FLAT_DRILL_D4")])
def test_floor_of_a_drilled_hole_down_to_the_last_choice(dia, depth, tool):
    """First a cutter with room around it, then an end mill of the size of the hole, then a flat drill of that size."""
    hole = {"type": "hole", "dia": dia, "depth": depth, "through": False}
    op = {"type": "bore_mill", "dia": dia, "top": 0.3 * dia - depth, "bottom": -depth, "info": {"drilled": dia, "mouth": 0}}
    result = select(*milled(hole, op))
    found, = result["tools"]
    assert found["catalogue"] == tool and found["info"]["reach"] >= depth and found["stickout"] > depth
    assert "peck" not in result["assignments"][0]
    assert not any(t["catalogue"].startswith("FLAT") for t in select(*milled(hole, {"type": "drill", "dia": dia, "bottom": -min(depth, 30)}))["tools"])


def test_flat_drills_are_not_for_stainless_and_need_their_own_size():
    op = {"type": "bore_mill", "top": -75, "bottom": -78, "info": {"mouth": 0}}
    for dia, material in ((10, "stainless"), (10.6, "aluminium")):
        hole = {"type": "hole", "dia": dia, "depth": 78, "through": False}
        assert select(*milled(hole, {**op, "dia": dia, "info": {"drilled": dia, "mouth": 0}}, material=material))["refused"]


def test_no_cutter_works_deeper_than_its_flutes_with_a_neck_of_its_own_width():
    """In a hole of its own size such a neck would slide along the wall."""
    for t in catalogue.tools():
        if t["kind"] in ("end_mill", "bull_mill", "ball_mill") and t["info"]["reach"] > t["flute_len"]:
            assert t.get("neck_dia", t["dia"]) < t["dia"], t["catalogue"]


BARBS = [(8.5, 0), (9.5, -3), (11.25, -13), (9.5, -13), (11.25, -23), (9.5, -23), (11.25, -33), (9.5, -33), (9.5, -51), (12.5, -51), (12.5, -56), (18, -56), (18, -63)]


def barbs(op, z_range, turn=False, **info):
    """A hose tail: square shoulders that face the chuck, a slope behind each. turn = the part the other way round."""
    part, features, plan = turned(BARBS, op=op, info=info)
    features["features"].append({"id": "F2", "type": "od_step", "faces": ["f2"]})
    for s in features["turned_profile"]["outer"]:
        s["feature"] = "F1" if s["from"][1] <= 0 and s["to"][1] >= -33 else "F2"
    if turn:
        lines = features["turned_profile"]["outer"]
        features["turned_profile"]["outer"] = [{**s, "from": [s["to"][0], -s["to"][1]], "to": [s["from"][0], -s["from"][1]]} for s in lines[::-1]]
        plan["setups"][0]["setup_from_part"] = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0]]
        z_range = [-z for z in z_range]
    plan["operations"][0]["z_range"] = z_range
    return select(part, features, plan)


@pytest.mark.parametrize("turn", [False, True])
@pytest.mark.parametrize("op", ["od_rough", "od_finish"])
def test_left_hand_tool_for_shoulders_that_face_the_chuck(op, turn):
    result = barbs(op, [-33, 0], turn, hand="left")
    tool, = result["tools"]
    assert tool["tip"] == [-1, 1] and tool["catalogue"].endswith("_LEFT") and tool["insert_angle"] == 55 and tool["info"]["hand"] == "left"
    reason = result["assignments"][0]["reason"]
    assert reason.startswith("Left-hand") and "clears the 18.435 degree fall" in reason          # the slope at the free end
    for t in barbs(op, [0, -33], turn)["tools"]:                            # without the hint the usual ones, whatever comes of it
        assert t["tip"][1] == -1


def test_left_hand_tool_looks_back_at_the_shoulders_near_the_chuck():
    part, features, plan = turned([(10, 0), (10, -30), (10, -40), (20, -40), (20, -60)], op="od_rough", info={"hand": "left"})
    for s in features["turned_profile"]["outer"][2:]:
        s["feature"] = "F2"
    features["features"].append({"id": "F2", "type": "od_step", "faces": ["f2"]})
    for start, angle in ((-10, 55), (-28, 35)):                             # atan(10 / 30) = 18 degrees, atan(10 / 12) = 40 degrees
        plan["operations"][0]["z_range"] = [start, 0]
        assert select(part, features, plan)["tools"][0]["insert_angle"] == angle


def test_drill_with_the_point_that_is_drawn():
    def drill(depth, dia=25, **info):
        hole = {"type": "hole", "dia": dia, "depth": depth, "through": False, "tip": 118}
        result = select(*milled(hole, {"type": "drill", "dia": dia, "bottom": -depth, "info": info}))
        return result["tools"][0]["point_angle"] if result["tools"] else result["refused"]
    assert (drill(40), drill(40, point=118), drill(40, point=175)) == (175, 118, 175)
    assert drill(40, point=140) == 118
    assert drill(12, dia=8, point=90) == 118                                # never refused for the angle alone


def ring_groove(dia=65, wide=2.2, deep=1.5, top=-4, material="aluminium", **info):
    hole = {"type": "hole", "dia": dia - 2 * deep, "depth": 30, "id": "F2", "through": True}
    part, features, plan = milled({"type": "id_groove", "dia": dia, "width": wide, "depth": deep, "at": [[0, 0, top]], "parent": "F2"},
                                  {"type": "t_slot_mill", "name": "GROOVE_MILL", "dia": dia, "top": top, "bottom": top - wide,
                                   "info": {"groove": True, "hole_dia": dia - 2 * deep, **info}}, material=material)
    features["features"].append({"faces": ["f2"], "at": [[0, 0, 0]], "dir": [0, 0, -1], **hole})
    return select(part, features, plan)


@pytest.mark.parametrize("material", ["aluminium", "steel", "stainless"])
@pytest.mark.parametrize("dia, wide, deep", [(65, 2.2, 1.5), (31.4, 1.3, 0.7), (10.4, 1.1, 0.2), (103.5, 3.15, 1.75)])
def test_circlip_groove_in_a_hole(dia, wide, deep, material):
    result = ring_groove(dia, wide, deep, material=material)
    tool, = result["tools"]
    assert tool["kind"] == "t_slot_cutter" and tool["width"] <= wide and tool["dia"] <= dia - 2 * deep - 0.5
    assert (tool["dia"] - tool["neck_dia"]) / 2 >= deep + 0.2 and tool["info"]["reach"] >= 4 + wide


def test_circlip_groove_limits():
    assert "deep beside its neck" in ring_groove(80, 5, 12)["refused"][0]["reason"]
    assert "groove is 0.4 mm" in ring_groove(65, 0.4)["refused"][0]["reason"]
    assert "is needed" in ring_groove(top=-40)["refused"][0]["reason"]      # counted from the mouth of the hole
    assert ring_groove(way=1, hole_dia=9)["refused"]                         # a narrow place on the way in
    slot = {"type": "t_slot", "neck_width": 11, "head_width": 20, "depth": 18}
    head = select(*milled(slot, {"type": "t_slot_mill", "name": "T_SLOT_HEAD", "top": -10, "bottom": -18, "info": {"part": "head", "head_height": 8}}))
    assert all(t["catalogue"].startswith("TSLOT") for t in head["tools"])


# ---- drills in between the tenths, and inch sizes

ISO_TAP_DRILLS = {                                                          # nominal diameter: {pitch: drill}
    1.6: {.35: 1.25}, 2: {.4: 1.6, .25: 1.75}, 2.5: {.45: 2.05, .35: 2.15}, 3: {.5: 2.5, .35: 2.65}, 4: {.7: 3.3, .5: 3.5}, 5: {.8: 4.2, .5: 4.5},
    6: {1: 5, .75: 5.25}, 8: {1.25: 6.8, 1: 7, .75: 7.25}, 10: {1.5: 8.5, 1.25: 8.8, 1: 9, .75: 9.25}, 12: {1.75: 10.2, 1.5: 10.5, 1.25: 10.8, 1: 11},
    14: {2: 12, 1.5: 12.5, 1.25: 12.8, 1: 13}, 16: {2: 14, 1.5: 14.5, 1: 15}, 18: {2.5: 15.5, 2: 16, 1.5: 16.5, 1: 17}, 20: {2.5: 17.5, 2: 18, 1.5: 18.5, 1: 19},
    22: {2.5: 19.5, 2: 20, 1.5: 20.5, 1: 21}, 24: {3: 21, 2: 22, 1.5: 22.5, 1: 23}, 27: {3: 24, 2: 25, 1.5: 25.5, 1: 26}, 30: {3.5: 26.5, 3: 27, 2: 28, 1.5: 28.5, 1: 29}}


def drilled(dia, depth=5, **op):
    hole = {"type": "hole", "dia": dia, "depth": depth, "through": False, "tip": 118}
    return select(*milled(hole, {"type": "drill", "dia": dia, "bottom": -depth, **op}))


def test_every_iso_tap_drill_is_there():
    for d in sorted({d for threads in ISO_TAP_DRILLS.values() for d in threads.values()}):
        tool, = drilled(d)["tools"]
        assert tool["dia"] == d and "INCH" not in tool["name"]


@pytest.mark.parametrize("dia, size", [(5.1562, "13/64"), (5.1594, "13/64"), (5.105, "NO7"), (1.778, "NO50"), (6.528, "F"), (8.433, "Q"), (19.05, "3/4")])
def test_inch_holes_get_inch_drills(dia, size):
    result = drilled(dia)
    tool, = result["tools"]
    assert tool["name"].endswith("_INCH_" + size) and abs(tool["dia"] - dia) <= 0.0127
    off = abs(tool["dia"] - dia)
    assert (f"{off:.4f} mm" in result["assignments"][0]["reason"]) == (off > 1e-3)


def test_inch_drills_stay_out_of_metric_holes():
    for t in catalogue.tools():
        if t["kind"] == "drill" and "INCH" not in t["catalogue"] and not t["info"].get("flat"):
            assert "INCH" not in drilled(t["dia"], 0.5 * t["dia"])["tools"][0]["name"]
    assert drilled(5.14)["refused"] and drilled(5.18)["refused"] == []      # 5.1594 is 0.019 off, number 6 is 0.0016 off
    assert drilled(7.77)["refused"]


# ---- small cutters with a long neck

def test_a_narrow_slot_far_down_gets_a_long_neck():
    slot = {"type": "slot", "open": True, "width": 3, "depth": 23}
    tool, = select(*milled(slot, {"type": "area_finish", "bottom": -23}))["tools"]
    assert tool["dia"] <= 3 and tool["info"]["reach"] >= 23 and tool["neck_dia"] < tool["dia"]
    tool, = select(*milled({**slot, "depth": 6}, {"type": "area_finish", "bottom": -6}))["tools"]
    assert "NECK" not in tool["name"]


# ---- dovetails

def dovetail(angle=45, high=5, floor=40, material="aluminium", faces=(), kind="groove", **info):
    lean = high / math.tan(math.radians(angle))
    y = floor / 2
    walls = [{"foot": [[-40, k * y, -high], [40, k * y, -high]], "into": [0, k if kind == "groove" else -k, 0]} for k in (1, -1)]
    f = {"type": "dovetail", "angle": angle, "depth": high, "at": [[0, 0, -high]], "info": {"walls": walls},
         **({"floor_width": floor, "width": floor - 2 * lean} if kind == "groove" else {})}
    return select(*milled(f, {"type": "dovetail_mill", "bottom": -high, "info": {"angle": angle, "height": high, **info}}, material=material, faces=faces))


@pytest.mark.parametrize("material", ["aluminium", "steel", "stainless"])
@pytest.mark.parametrize("angle, high, floor", [(45, 5, 40), (45, 2, 12), (60, 8, 30), (60, 3, 9), (55, 5, 25), (45, 3.5, 17)])
def test_dovetail_cutter_suits_the_groove(angle, high, floor, material):
    result = dovetail(angle, high, floor, material)
    (tool, a), = by_op(result).values()
    assert tool["kind"] == "dovetail_cutter" and tool["angle"] == angle and tool["flute_len"] >= high and tool["corner_r"] <= 0.4
    assert tool["dia"] < floor and tool["info"]["reach"] > high
    core = tool["dia"] - 2 * tool["flute_len"] / math.tan(math.radians(angle))
    assert tool["neck_dia"] <= core + 0.01                                   # so the neck follows where the cone has been
    assert a["depth_of_cut"] == high and 0 < a["stepover"] < tool["dia"] / 4
    note = a["info"]["notes"][0]
    assert f"{tool['info']['measured_dia']:g} mm across its tips" in note and f"tip radius of {tool['corner_r']:g}" in note
    assert f"up to {(tool['dia'] - tool['info']['measured_dia']) / 2:.2f} mm stays" in note


def test_dovetail_diameter_is_at_the_sharp_corner():
    for t in catalogue.tools():
        if t["kind"] == "dovetail_cutter":
            half, r = math.radians(t["angle"] / 2), t["corner_r"]
            assert t["dia"] == pytest.approx(t["info"]["measured_dia"] + 2 * (r / math.tan(half) - r), abs=1e-3)
            assert 0 < r <= 0.4 and t["dia"] > t["info"]["measured_dia"]    # never taken as sharp: that would be the unsafe side


def test_dovetail_limits():
    reason = lambda **k: dovetail(**k)["refused"][0]["reason"]              # noqa: E731
    assert "flank of" in reason(angle=47)
    assert not dovetail(angle=45.05)["refused"] and dovetail(angle=45.2)["refused"]
    assert "cone" in reason(high=12, floor=80)
    assert "between the feet" in reason(floor=3)
    slide = dovetail(kind="slide", floor=30)
    assert slide["tools"][0]["dia"] > 25
    beside = {"id": "f9", "surface": "plane", "area": 1, "normal": [0, 1, 0], "origin": [0, -30, 0], "box": [[-40, -30, -3], [40, -30, 5]]}
    near = dovetail(kind="slide", high=3, floor=30, faces=[beside, {**beside, "id": "f8", "normal": [0, -1, 0], "origin": [0, 30, 0], "box": [[-40, 30, -3], [40, 30, 5]]}])
    assert near["tools"][0]["dia"] <= 15


def test_a_thin_cutter_does_not_clear_an_outline_for_one_slit():
    """A block with a 5 mm slit from the side: a stiff cutter goes round and leaves the slit, unless the operation is for the slit."""
    points = [(-60, -40), (60, -40), (60, -2.5), (20, -2.5), (20, 2.5), (60, 2.5), (60, 40), (-60, 40)]
    contour = {"closed": True, "segments": [{"kind": "line", "from": [*a, 0], "to": [*b, 0]} for a, b in zip(points, points[1:] + points[:1])]}
    rounded_slit = {**contour, "segments": [*contour["segments"][:3],
                    {"kind": "arc", "from": [20, -2.5, 0], "to": [20, 2.5, 0], "centre": [20, 0, 0], "ccw": False}, *contour["segments"][4:]]}
    outline = {"type": "outer_profile", "contour": rounded_slit, "depth": 34.5}

    def tools(bottom=-34.5, **info):
        ops = [{"type": f"contour_{k}", "bottom": bottom, "info": info, **more} for k, more in (("rough", {"leave": {"wall": 0.3}}), ("finish", {}))]
        return by_op(select(*milled(outline, *ops)))
    around = tools()
    assert around[1][0]["dia"] >= 10 and around[2][0]["dia"] >= 10 and "compromise" in around[2][1]["reason"]
    slit = tools(gap=5)
    assert slit[2][0]["dia"] < 5 and slit[2][0]["info"]["reach"] >= 34.5
    slot = {"type": "slot", "open": True, "width": 5, "depth": 34.5}
    assert by_op(select(*milled(slot, {"type": "area_finish", "bottom": -34.5})))[1][0]["dia"] < 5
