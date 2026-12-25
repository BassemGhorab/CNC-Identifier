"""Plans for shapes that the samples do not have, through the real geometry, features and tooling stages."""
import math

import pytest
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeSphere
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

import cad
from cncid import features as recogniser
from cncid import geometry, tooling
from cncid.planning import failures, leftovers, make_plan, worth_trying
from cncid.planning.common import Side
from cncid.planning.live import Live
from test_planning import verify

DOWN, UP = (0, 0, -1), (0, 0, 1)


def block(*cuts, r=0, x=50, y=30, h=20):
    return cad.cut(cad.box(-x, x, -y, y, -h, 0, r=r), *cuts)


def cone(at, r0, r1, h, direction=DOWN):
    return BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*at), gp_Dir(*direction)), r0, r1, h).Shape()


def rod(dia, start, direction, length, below=None):
    d = [c * 0.5 for c in direction]
    s = cad.drill(dia, tuple(a + b for a, b in zip(start, d)), direction, length - 0.5)
    return s if below is None else cad.cut(s, cad.box(-99, 99, -99, 99, -99, below))


def ball(x, y, z, r):
    return BRepPrimAPI_MakeSphere(gp_Pnt(x, y, z), r).Shape()


def edges(shape, size, wanted, tool=BRepFilletAPI_MakeChamfer):
    shape = cad.clean(shape)
    make, walk = tool(shape), TopExp_Explorer(shape, TopAbs_EDGE)
    done = []
    while walk.More():
        e = TopoDS.Edge(walk.Current()) if hasattr(TopoDS, "Edge") else TopoDS.Edge_s(walk.Current())
        walk.Next()
        if any(e.IsSame(d) for d in done):
            continue
        done.append(e)
        curve = BRepAdaptor_Curve(e)
        a, b = curve.FirstParameter(), curve.LastParameter()
        if all(wanted(p.X(), p.Y(), p.Z()) for p in (curve.Value(a), curve.Value((a + b) / 2), curve.Value(b))):
            make.Add(size, e)
    make.Build()
    return make.Shape()


def top(x, y, z):
    return z > -1e-6


BAR = [(0, 0), (20, 0, "c", 1), (20, -50, "c", 1), (0, -50)]
STEPPED = [(0, 0), (15, 0, "c", 1), (15, -30), (25, -30, "c", 1), (25, -60, "c", 1), (0, -60)]


def bar(*cuts, profile=BAR):
    return cad.cut(cad.turned(profile), *cuts)


def outside(half, z0, z1):
    return cad.cut(cad.box(-90, 90, -90, 90, z0, z1), cad.box(-half, half, -half, half, z0 - 1, z1 + 1))


six = cad.drill(6, (0, 0, 0), DOWN, 21)
# name: (shape, features that may be left out, types of operations that must be there)
SHAPES = {
    "chamfered_block": (lambda: edges(block(r=8), 2, top), "", {"chamfer_mill"}),
    "chamfered_ends": (lambda: edges(block(), 2, lambda x, y, z: top(x, y, z) and abs(x) > 49.9), "", {"chamfer_mill"}),
    "filleted_block": (lambda: edges(block(r=8), 2, top, BRepFilletAPI_MakeFillet), "", {"surface_finish"}),
    "rounded_rim": (lambda: edges(block(cad.box(-30, 30, -20, 20, -10, 1, r=6)), 1, lambda x, y, z: top(x, y, z) and abs(x) < 31 and abs(y) < 21, BRepFilletAPI_MakeFillet), "",
                    {"surface_finish"}),
    "chamfered_pocket": (lambda: edges(block(cad.box(-30, 30, -20, 20, -10, 1, r=6)), 1, lambda x, y, z: top(x, y, z) and abs(x) < 31 and abs(y) < 21), "",
                         {"pocket_finish", "chamfer_mill"}),
    "chamfers_all_round": (lambda: edges(block(r=8), 1, lambda x, y, z: top(x, y, z) or z < -19.99), "", {"chamfer_mill"}),
    "island": (lambda: block(cad.cut(cad.box(-30, 30, -20, 20, -10, 1, r=6), cad.box(-8, 8, -5, 5, -11, 2, r=3))), "", {"pocket_finish"}),
    "window": (lambda: block(cad.box(-30, 30, -20, 20, -21, 1, r=6)), "", {"pocket_finish"}),
    "window_in_pocket": (lambda: block(cad.box(-30, 30, -20, 20, -5, 1, r=6), cad.box(-15, 15, -10, 10, -22, 1, r=4)), "", {"pocket_finish"}),
    "open_pocket": (lambda: block(cad.box(-30, 60, -20, 20, -10, 1, r=6)), "", {"area_finish"}),
    "obround_through": (lambda: block(cad.slot(0, 0, 40, 10, 0, 21)), "", {"pocket_finish"}),
    "side_slot": (lambda: block(cad.box(-60, 60, -31, -20, -14, -6)), "", {"area_finish"}),
    "side_pocket": (lambda: block(cad.box(-20, 20, -31, -22, -30, -10), h=40), "", {"pocket_finish"}),
    "cross_slots": (lambda: block(cad.box(-5, 5, -31, 31, -8, 1), cad.box(-60, 60, -5, 5, -8, 1)), "", {"area_finish"}),
    "channel": (lambda: block(cad.box(-10, 10, -31, 10, -8, 1), cad.box(-10, 60, -10, 10, -8, 1)), "", {"area_finish"}),
    "boss": (lambda: cad.fuse(cad.box(-50, 50, -30, 30, -20, -10), cad.drill(20, (0, 0, -0.5), DOWN, 10)), "", {"area_finish"}),
    "two_bosses": (lambda: cad.fuse(cad.box(-50, 50, -30, 30, -20, -10), *[cad.drill(20, (x, 0, -0.5), DOWN, 10) for x in (-16.5, 16.5)]), "", {"area_finish"}),
    "flat_blind_holes": (lambda: block(cad.drill(8, (-20, 0, 0), DOWN, 10), cad.drill(24, (20, 0, 0), DOWN, 6), cad.drill(5, (0, -30, -10), (0, 1, 0), 12)), "",
                         {"bore_mill"}),
    "both_sides": (lambda: block(cad.box(-30, 30, -20, 20, -6, 1, r=6), cad.box(-40, -35, -31, 31, -21, -15), cad.drill(14, (40, 0, -20), UP, 5),
                                 cad.drill(6, (40, 0, 0), DOWN, 21)), "", {"pocket_finish", "area_finish", "bore_mill"}),
    "countersinks": (lambda: block(six, cone((0, 0, 0), 6, 3, 3), cone((0, 0, -20), 5, 3, 2, UP)), "", {"chamfer_mill"}),
    "back_countersink": (lambda: block(six, cone((0, 0, -20), 5, 3, 2, UP)), "", {"chamfer_mill"}),
    "counterbores": (lambda: block(six, cad.drill(12, (0, 0, 0), DOWN, 5), cad.drill(14, (0, 0, -20), UP, 4)), "", {"bore_mill"}),
    "stepped_hole": (lambda: block(cad.drill(5, (0, 0, 0), DOWN, 21), cad.drill(12, (0, 0, 0), DOWN, 8), cad.drill(20, (0, 0, 0), DOWN, 4)), "", {"drill"}),
    "clamp": (lambda: cad.cut(cad.box(-40, 40, -15, 15, -50, 0), cad.drill(30, (0, -15, -25), (0, 1, 0), 31), cad.box(0, 41, -16, 16, -27, -23)), "",
              {"bore_mill", "area_finish"}),
    "tilted_hole": (lambda: block(cad.drill(6, (-3, 0, 6 * math.sqrt(0.75)), (0.5, 0, -math.sqrt(0.75)), 20, tip=118)), "", {"drill"}),
    "dovetail": (lambda: block(cad.prism([(-8, 1), (-8, 0), (-14, -10), (14, -10), (8, 0), (8, 1)], (0, 60, 0), (1, 0, 0), (0, -1, 0), 120)), "", {"face_mill"}),
    "end_slot": (lambda: bar(cad.box(-30, 30, -2, 2, -15, 1)), "", {"area_finish"}),
    "d_shape": (lambda: bar(cad.box(15, 30, -30, 30, -20, 1)), "", {"area_finish"}),
    "flat_along": (lambda: bar(cad.box(15, 30, -30, 30, -60, 1)), "", {"area_finish"}),
    "square_end": (lambda: bar(outside(12, -20, 1)), "", {"area_finish"}),
    "square_middle": (lambda: bar(outside(22, -50, -40), profile=STEPPED), "", {"area_finish"}),
    "open_keyway": (lambda: bar(cad.box(15, 30, -4, 4, -30, 1)), "", {"area_finish"}),
    "ring_groove": (lambda: cad.turned([(0, 0), (10, 0), (10, -20), (20, -20), (20, -25), (25, -25), (25, -20), (40, -20), (40, -50), (0, -50)]), "",
                    {"pocket_finish"}),
    "pin": (lambda: cad.fuse(cad.turned([(0, -10), (40, -10), (40, -30), (0, -30)]), cad.drill(12, (20, 0, -0.5), DOWN, 12)), "", {"area_finish"}),
    "bored_twice": (lambda: cad.turned([(15, 0), (30, 0), (30, -50), (18, -50), (18, -38), (8, -38), (8, -20), (10, -20)]), "", {"id_finish"}),
    "wide_blind_bore": (lambda: cad.turned([(0, -20), (30, -20), (30, -8), (36, -8), (36, 0), (45, 0), (45, -50), (0, -50)]), "", {"id_finish", "bore_mill"}),
    "shallow_bore": (lambda: cad.turned([(0, -4), (18, -4), (18, 0), (25, 0), (25, -50), (0, -50)]), "", {"bore_mill"}),
    "round_floor": (lambda: cad.turned([(0, -20), (15, -20, "r", 2), (15, 0), (25, 0), (25, -50), (0, -50)]), "", {"bore_mill"}),
    "stepped_blind_bore": (lambda: cad.turned([(0, -30), (10, -30), (10, -12), (16, -12), (16, 0, "c", 1), (25, 0), (25, -50), (0, -50)]), "", {"id_finish", "bore_mill"}),
    "blind_bore_and_hole": (lambda: cad.cut(cad.turned([(0, -20), (10, -20), (10, 0), (20, 0, "c", 1), (20, -50), (0, -50)]),
                                            cad.drill(6, (0, 0, -20), DOWN, 15, tip=118)), "", {"bore_mill"}),
    "recess": (lambda: cad.turned([(0, 0), (20, 0), (20, -10), (15, -10), (15, -25), (14.3, -25), (14.3, -26.6), (15, -26.6), (15, -40), (20, -40),
                                   (20, -50), (0, -50)]), "", {"od_groove"}),
    "vee_neck": (lambda: cad.turned([(0, 0), (20, 0), (20, -10), (15, -15), (20, -20), (20, -50), (0, -50)]), "", {"od_finish"}),
    "taper": (lambda: cad.turned([(0, 0), (10, 0), (18, -30), (25, -30), (25, -45), (12, -70), (0, -70)]), "", {"od_finish"}),
    "ball_end": (lambda: cad.turned([(0, 0), (15, 0, "r", 10), (15, -60), (0, -60)]), "", {"od_finish"}),
    "chamfered_flange_pocket": (lambda: bar(cad.box(-12, 12, -8, 8, -6, 1, r=3)), "", {"pocket_finish"}),
    # smooth surfaces that need more than one view
    "rib": (lambda: cad.fuse(cad.box(-40, 40, -30, 30, -20, -8), rod(16, (-40, 0, -8), (1, 0, 0), 80, below=-14)), "", {"surface_finish", "waterline_finish"}),
    "dome": (lambda: cad.fuse(cad.box(-40, 40, -30, 30, -20, -12), cad.cut(ball(0, 0, -12, 12), cad.box(-50, 50, -50, 50, -60, -14))), "",
             {"surface_finish", "waterline_finish"}),
    "two_knuckles": (lambda: cad.fuse(cad.box(-40, 40, -25, 25, -30, -10), *[rod(20, (x, 0, -10), (1, 0, 0), 20, below=-14) for x in (-30, 10)]), "",
                     {"surface_finish"}),
    "lying_lever": (lambda: cad.fuse(cad.box(-10, 60, -6, 6, -16, -4), rod(20, (0, -10, -10), (0, 1, 0), 20)), "", {"surface_finish"}),
    "pin_on_edge": (lambda: cad.fuse(cad.box(-30, 30, 0, 40, -10, 0), rod(10, (-30, 0, -5), (1, 0, 0), 60)), "", {"face_mill"}),
    "side_flute": (lambda: block(rod(16, (0, -30, -30), (0, 0, 1), 40)), "", {"contour_finish"}),
    "saddle": (lambda: block(rod(30, (-51, 0, 5), (1, 0, 0), 102)), "", {"surface_finish"}),
    "disc_with_rib": (lambda: cad.fuse(cad.turned([(0, -8), (40, -8), (40, -30), (0, -30)]), rod(16, (-25, 0, -8), (1, 0, 0), 50, below=-14)), "", {"surface_finish"}),
    "bar_with_saddle": (lambda: bar(rod(24, (0, -30, 4), (0, 1, 0), 60)), "", {"surface_finish"}),
    "neck_at_shoulder": (lambda: cad.turned([(0, 0), (12, 0), (12, -20), (20, -20), (20, -35), (6.6, -35), (6.6, -39), (8, -39), (8, -80), (0, -80)]), "",
                         {"od_groove"}),
    "waist": (lambda: cad.turned([(0, 0), (15, 0, "c", 1), (15, -15), (10, -32), (10, -45), (18, -62), (18, -80), (0, -80)]), "", {"od_finish"}),
    "handle": (lambda: cad.turned([(0, 0), (12, 0, "r", 9), (12, -25, "r", 20), (8, -45, "r", 20), (14, -70, "r", 20), (14, -95), (0, -95)]), "", {"od_finish"}),
    "slit_collar": (lambda: cad.cut(cad.turned([(15, 0), (30, 0), (30, -16), (15, -16)]), cad.box(-2.5, 2.5, -40, 0, -20, 1)), "", {"area_finish"}),
    "flat_to_the_end": (lambda: cad.cut(cad.turned([(0, 0), (20, 0), (20, -15), (40, -15), (40, -45), (0, -45)]), cad.box(36, 50, -50, 50, -46, -30)), "",
                        {"area_finish"}),
    "fork": (lambda: bar(cad.box(-30, 30, -6, 6, -30, 1), cad.cut(cad.box(-30, 30, -30, 30, -20, 5), cad.drill(40, (-31, 0, -20), (1, 0, 0), 62))), "", {"surface_finish"}),
    "centre_hole": (lambda: bar(cone((0, 0, 0), 3.35, 1.575, 1.775 / math.tan(math.radians(30))), cad.drill(3.15, (0, 0, 0), DOWN, 5, tip=118)), "", {"chamfer_mill"}),
    "bolt_flange": (lambda: cad.cut(cad.turned([(12, 0), (20, 0), (20, -25), (45, -25), (45, -40), (12, -40)]),
                                    *[cad.drill(7, (32 * math.cos(a), 32 * math.sin(a), -25), DOWN, 16) for a in (0.3, 1.9, 3.4, 5)],
                                    *[cad.drill(11, (32 * math.cos(a), 32 * math.sin(a), -25), DOWN, 5) for a in (0.3, 1.9, 3.4, 5)]), "", {"bore_mill"}),
}


def load(name, folder, shape=None):
    path, writer = folder / f"{name}.stp", STEPControl_Writer()
    writer.Transfer(cad.clean(shape or SHAPES[name][0]()), STEPControl_StepModelType.STEPControl_AsIs)
    writer.Write(str(path))
    solid = geometry.load(path, axis="Z")
    return solid, recogniser.recognise(solid)


@pytest.mark.parametrize("name", SHAPES)
def test_shape_is_planned_and_tooled(name, tmp_path):
    solid, features = load(name, tmp_path)
    plan = verify(solid.data, features, make_plan(solid.data, features, tap=True))
    types = {f["id"]: f["type"] for f in features["features"]}
    _, left_out, wanted = SHAPES[name]
    assert {types[n["feature"]] for n in plan["not_planned"]} <= set(left_out.split()), plan["not_planned"]
    assert wanted <= {o["type"] for o in plan["operations"]}
    tooling.select(solid.data, features, plan)


def test_narrow_gaps_and_flat_floors(tmp_path):
    solid, features = load("two_bosses", tmp_path)
    areas = [(o["name"], o.get("info", {}).get("gap")) for o in make_plan(solid.data, features)["operations"] if o["type"].startswith("area")]
    assert areas == [("AREA_ROUGH", None), ("AREA_FINISH", None), ("AREA_REST_ROUGH", 13), ("AREA_REST_FINISH", 13)]
    solid, features = load("flat_blind_holes", tmp_path)
    plan = make_plan(solid.data, features)
    for f in [f for f in features["features"] if f["type"] == "hole"]:
        *drills, mill = [o for o in plan["operations"] if f["id"] in o["features"]]
        assert mill["type"] == "bore_mill" and mill["dia"] == f["dia"] and len(drills) == (0 if f["dia"] == 24 else 1)
        for o in drills:
            assert mill["bottom"] < o["bottom"] - o["dia"] / 2 / math.tan(math.radians(59)) < mill["bottom"] + 0.5


@pytest.mark.parametrize("name", ["bolt_flange", "bored_twice", "recess", "flat_along"])
def test_round_part_without_a_half_section_is_milled(name, tmp_path):
    solid, features = load(name, tmp_path)
    del features["turned_profile"]
    plan = make_plan(solid.data, features)
    assert plan["process"] == "milling" and "half-section" in plan["reason"] and all(n["reason"] for n in plan["not_planned"])


def test_areas_run_out_into_the_raw_stock(tmp_path):
    """The corner radius of the cutter has to lie outside the part, and the jaws behind it."""
    for name, more in (("slit_collar", 3.5), ("flat_to_the_end", 11)):
        solid, features = load(name, tmp_path)
        plan = make_plan(solid.data, features)
        op = next(o for o in plan["operations"] if o["type"] == "area_finish")
        end = -solid.data["envelope"]["min"][2]
        assert op["setup"] == 2 or op["info"]["limit"][2] == end + more
        grip = max(plan["setups"][0]["holding"]["z"]) if plan["setups"][0]["setup_from_part"][2][2] > 0 else None
        assert grip is None or op["setup"] == 2 or op["info"]["limit"][2] < -grip - 10


def test_an_open_slot_too_narrow_for_the_outline_is_cut_from_the_nearer_end(tmp_path):
    plate = cad.cut(cad.box(-60, 60, -30, 30, -50, 0), *(cad.box(*x, -31, 31, -38, 1) for x in ((-61, -40), (40, 61))),
                    *(cad.box(*x, -4, 4, -51, 1) for x in ((-61, -52), (52, 61))))
    solid, features = load("feet", tmp_path, plate)
    plan = verify(solid.data, features, make_plan(solid.data, features))
    slots = [o for o in plan["operations"] if o["name"].startswith("SLOT_")]
    assert slots and all(o["info"]["gap"] <= 8.7 and o["top"] - o["bottom"] == 12.5 for o in slots)


def test_a_refused_operation_is_planned_another_way(tmp_path):
    """The other end, then halves from both ends, then a mill."""
    part = cad.cut(cad.box(-30, 30, -30, 30, -60, 0), cad.drill(8, (0, 0, 0), DOWN, 60), cad.drill(6.6, (20, 0, 0), DOWN, 60))
    (solid, features), avoid, seen = load("deep", tmp_path, part), [], []
    hole = next(f["id"] for f in features["features"] if f.get("dia") == 8)
    for _ in range(4):
        plan = verify(solid.data, features, make_plan(solid.data, features, avoid=avoid))
        mine = [o for o in plan["operations"] if hole in o["features"]]
        front = {s["id"]: s["setup_from_part"][2][2] > 0 for s in plan["setups"]}
        seen.append([(o["type"], front[o["setup"]], o.get("info", {}).get("half", False)) for o in mine])
        avoid += failures(plan, {"refused": [{"op": o["id"], "reason": "too deep"} for o in mine]})
    assert seen[:2] == [[("drill", True, False)], [("drill", False, False)]]
    assert sorted(seen[2]) == [("drill", False, True), ("drill", True, True)] and seen[3][-1][0] == "bore_mill"


def test_leftovers_name_the_operations_of_what_is_uncut(tmp_path):
    solid, features = load("two_bosses", tmp_path)
    plan = make_plan(solid.data, features)
    boss = next(f["id"] for f in features["features"] if f["type"] == "boss")
    said = lambda note: leftovers(plan, {"features": [{"id": boss, "passed": False, "note": note}], "collisions": []})      # noqa: E731
    assert {e["type"] for e in said("up to 3 mm is left")} == {o["type"] for o in plan["operations"] if boss in o["features"]}
    assert said("corner left with R2.0") == []


def planned(shape, folder):
    solid, features = load("made", folder, shape)
    plan = verify(solid.data, features, make_plan(solid.data, features))
    assert plan["not_planned"] == []
    return plan["operations"]


def test_steps_and_edges_of_a_small_bore_are_milled(tmp_path):
    """No boring bar goes into a hole of 8."""
    ops = planned(cad.turned([(33, 0), (40, 0), (40, -15), (6, -15), (4, -13), (4, -3), (33, -3)]), tmp_path)
    assert [o["dia"] for o in ops if o["type"] in ("drill", "bore_mill", "chamfer_mill")] in ([8, 66, 12], [8, 12, 66])
    assert not any(o["type"].startswith("id_") for o in ops)


def test_a_chamfered_hole_in_the_floor_of_a_bore_is_countersunk(tmp_path):
    ops = planned(cad.turned([(26, 0), (40, 0), (40, -45), (0, -45), (0, -31.5), (7.5, -27), (7.5, -16.5), (8, -16), (26, -16)]), tmp_path)
    mill, sink = (next(o for o in ops if o["type"] == t) for t in ("bore_mill", "chamfer_mill"))
    assert mill["bottom"] == -16 and (sink["top"], sink["bottom"], sink["dia"], sink["info"]["hole_dia"]) == (-16, -16.5, 16, 15)


def test_a_hole_through_a_wall_is_drilled_from_outside(tmp_path):
    bracket = cad.cut(cad.box(-40, 40, -25, 25, -40, 0), cad.box(-41, 28, -26, 26, -30, 1), cad.drill(5, (28, 10, -12), (1, 0, 0), 14))
    drill = next(o for o in planned(bracket, tmp_path) if o["type"] == "drill")
    assert drill["top"] == 40 and drill["bottom"] < 28


def test_tight_corners_of_a_shallow_pocket_beside_a_deep_outline(tmp_path):
    block = cad.cut(cad.box(-20, 20, -15, 15, -60, 0), cad.box(-8, 8, -16, 5, -20, 1, r=4))
    ops = [o for o in planned(block, tmp_path) if o["name"].startswith("AREA")]
    assert [o["bottom"] for o in ops] == [-60.5, -60.5, -20, -20] and ops[3]["name"] == "AREA_REST_FINISH"


def test_pocket_with_one_rounded_foot(tmp_path):
    ops = planned(cad.turned([(0, 0), (8.5, 0), (8.5, -16), (20, -16, "r", 0.8), (20, -10), (50, -10), (50, -34), (0, -34)]), tmp_path)
    assert [(o["name"], o["info"]["floor_r"]) for o in ops if o["name"].startswith("POCKET")] == [
        ("POCKET_ROUGH", 0), ("POCKET_FINISH", 0), ("POCKET_FOOT", 0.8)]


def test_sharp_corners_of_an_outline_are_cut_from_the_side(tmp_path):
    """A bearing block seen along its bore: no upright cutter gets into the corner between foot and body."""
    ops = planned(cad.cut(cad.box(-45, 45, -25, 25, -16, 0), cad.box(-46, -25, -17, 26, -17, 1), cad.box(25, 46, -17, 26, -17, 1),
                          cad.drill(30, (0, 0, 0), DOWN, 16)), tmp_path)
    side = [o for o in ops if o["type"] == "area_finish" and o["plane"]["B"] == 90]
    assert len(side) == 2 and all(o["bottom"] == -17 or o["bottom"] == 25 for o in side)


def test_a_high_wall_with_a_rounded_foot(tmp_path):
    """The area with a square cutter, the fillet from half way between wall and floor."""
    bracket = edges(cad.cut(cad.box(-30, 30, -25, 25, -70, 0), cad.box(-31, 22, -26, 26, -60, 1)), 6, lambda x, y, z: abs(x - 22) < 0.01 and abs(z + 60) < 0.01,
                    BRepFilletAPI_MakeFillet)
    ops = planned(bracket, tmp_path)
    assert next(o for o in ops if o["type"] == "area_finish")["info"]["floor_r"] == 0
    foot = next(o for o in ops if o["type"] == "surface_finish")
    assert foot["plane"]["B"] == 45 and len(foot["info"]["faces"]) == 1


def test_a_bore_that_starts_below_a_pin(tmp_path):
    """The pin beside the bore stands higher: what is around it goes first, and no turning tool comes near."""
    disc = cad.fuse(cad.turned([(26, -4), (60, -4), (60, -40), (0, -40), (0, -20), (26, -20)]), rod(8, (40, 0, 0), DOWN, 5))
    ops = planned(disc, tmp_path)
    names = [o["name"] for o in ops]
    bore = next(o for o in ops if o["type"] == "bore_mill")
    assert names.index("AREA_FINISH") < names.index("BORE_MILL") and (bore["top"], bore["bottom"]) == (-4, -20)
    assert not any(o["type"].startswith("id_") for o in ops)


def test_a_countersink_inside_waits_for_the_room_before_it(tmp_path):
    """A hole through the wall of a pocket: drilled from outside, countersunk from inside in the setup that opens the pocket."""
    box = cad.cut(cad.box(-40, 40, -30, 30, -40, 0), cad.box(-32, 32, -22, 22, -30, 1, r=6), cad.drill(6, (32, 0, -15), (1, 0, 0), 9), cone((32, 0, -15), 4, 3, 1, (1, 0, 0)))
    ops = planned(box, tmp_path)
    pocket, drill, sink = (next(o for o in ops if o["name"].startswith(t)) for t in ("POCKET_FINISH", "SIDE_DRILLING", "COUNTERSINK"))
    assert drill["top"] == 40 and sink["setup"] == pocket["setup"] and pocket["id"] < sink["id"] and sink["plane"]["C"] != drill["plane"]["C"]


def test_chamfer_behind_a_groove_belongs_to_the_groove(tmp_path):
    """An insert that comes over the groove would leave its nose radius in the corner before the chamfer."""
    ops = planned(cad.turned([(0, 0), (9, 0), (9, -40, "c", 0.5), (7.5, -40), (7.5, -48), (8.5, -48), (8.5, -70), (0, -70)]), tmp_path)
    groove = next(o for o in ops if o["type"] == "od_groove")
    assert len(groove["features"]) == 2 and sorted(groove["z_range"]) in ([-48, -39.5], [-30.5, -22])


def test_a_tool_that_hits_something_is_replaced_before_the_way_is(tmp_path):
    solid, features = load("two_bosses", tmp_path)
    plan = make_plan(solid.data, features)
    op = next(o for o in plan["operations"] if o["type"].startswith("area"))
    for reason, wish in (("operation 3: the holder would run into material", "long"), ("the 16 mm cutter does not fit between the walls", "narrow")):
        new = make_plan(solid.data, features, avoid=failures(plan, {"refused": [{"op": op["id"], "reason": reason}]}))
        assert [bool(o.get("info", {}).get(wish)) for o in new["operations"] if o["type"] == op["type"]][0] and len(new["operations"]) == len(plan["operations"])


def test_rounded_feet_of_bores_and_recesses(tmp_path):
    """One operation for a bore and its foot; steps along the foot if no bull-nose goes in; and for a larger foot beside a smaller one."""
    solid, features = load("cup", tmp_path, cad.turned([(4, 0), (30, 0), (30, -40), (21, -40), (21, -31, "r", 0.5), (4, -31)]))
    plan = verify(solid.data, features, make_plan(solid.data, features))
    mills = [o for o in plan["operations"] if o["type"] == "bore_mill"]
    assert len(mills) == 1 and mills[0]["info"]["floor_r"] == 0.5 and len(mills[0]["features"]) == 2
    again = make_plan(solid.data, features, avoid=failures(plan, {"refused": [{"op": mills[0]["id"], "reason": "too deep"}]}))["operations"]
    assert [o["dia"] for o in again if o["type"] == "bore_mill"] == [42, 41]
    foot = next(o for o in again if o["type"] == "waterline_finish")
    assert foot["top"] - foot["bottom"] == 0.5 and len(foot["info"]["faces"]) == 1
    ops = planned(cad.turned([(0, 0), (8, 0), (8, -16, "r", 1), (25, -16, "r", 2), (25, -10), (50, -10), (50, -34), (0, -34)]), tmp_path)
    foot = next(o for o in ops if o["type"] == "waterline_finish")
    assert (foot["top"], foot["bottom"], foot["info"]["floor_r"]) == (-14, -16, 1)


def test_a_thin_pulley_is_held_across_its_groove(tmp_path):
    ops = planned(cad.turned([(12, 0), (30, 0), (30, -2.5), (20, -5.9), (20, -8.8), (30, -12.2), (30, -14.7, "c", 0.5), (12, -14.7)]), tmp_path)
    assert {o["setup"] for o in ops} == {1, 2}


def test_a_ring_between_a_boss_and_a_wall_gets_a_cutter_that_fits(tmp_path):
    ring = cad.cut(cad.turned([(0, 0), (12, 0), (12, -14), (16, -14), (16, -18), (22, -18), (22, -14), (30, -14), (30, -40), (0, -40)]), cad.box(20, 40, -40, 40, -41, -10))
    gaps = [o["info"]["gap"] for o in planned(ring, tmp_path) if "REST" in o["name"]]
    assert gaps and max(gaps) <= 6


def test_corners_that_a_long_cutter_leaves_get_one_of_their_own(tmp_path):
    """Inner corners R4 all the way down a tall block, and the roof of a notch with R2 that only a tool from the side can round."""
    tall = cad.cut(cad.box(-20, 20, -20, 20, -60, 0), cad.box(5, 21, 5, 21, -61, 1, r=4), cad.box(12, 21, 5, 21, -61, 1), cad.box(5, 21, 12, 21, -61, 1))
    ops = planned(tall, tmp_path)
    assert {o["info"]["gap"] for o in ops if o["name"].startswith("AREA_REST")} == {8.1}
    notch = cad.cut(cad.box(-32, 32, -22, 22, -30, 0), cad.prism([(-6, -31), (-6, -9, "r", 2), (6, -9, "r", 2), (6, -31)], (0, 23, 0), (1, 0, 0), (0, -1, 0), 14), cad.box(-33, -12, -23, 23, -12, 1))
    rest = [o for o in planned(notch, tmp_path) if o["name"].startswith("AREA_REST_SIDE")]
    assert {o["type"] for o in rest} == {"area_rough", "area_finish"} and all(o["info"]["gap"] == 4 and o["plane"]["B"] == 90 for o in rest)


def test_a_flat_that_runs_down_into_a_recess_is_finished_from_the_end(tmp_path):
    hub = cad.turned([(0, 0), (19, 0), (19, -30), (34, -30), (34, -24), (50, -24), (50, -44), (0, -44)])
    ops = planned(cad.cut(hub, cad.box(15, 19.5, -20, 20, -28, 1)), tmp_path)
    wall = next(o for o in ops if o["name"] == "WALL_FINISH")
    assert wall["plane"]["B"] == 0 and (wall["top"], wall["bottom"]) == (-24, -28) and any(o["type"] == "area_finish" and o["plane"]["B"] == 90 for o in ops)


def test_a_chamfer_without_room_for_a_cone_is_milled_flat(tmp_path):
    solid, features = load("bevel", tmp_path, edges(cad.box(-30, 30, -20, 20, -30, 0), 3, lambda x, y, z: z > -0.01 and x > 29.9))
    slope = next(f for f in features["features"] if f["type"] in ("chamfer", "angled_face"))
    plan = make_plan(solid.data, features)
    if slope["type"] == "chamfer":
        bad = [{"type": "chamfer_mill", "features": [slope["id"]], "front": True, "info": {}, "reason": "too wide"}]
        plan = make_plan(solid.data, features, avoid=bad)
    assert [o["plane"]["B"] for o in plan["operations"] if slope["id"] in o["features"]] == [45, 45]


def test_contours_are_walked_in_order():
    """Polygons are made of them: a full circle has its area."""
    import shapely

    from cncid.planning import live
    circle = {"segments": [{"kind": "arc", "from": [0, s, 0], "to": [0, -s, 0], "centre": [0, 0, 0], "ccw": True} for s in (-10, 10)]}
    for d in (UP, DOWN):
        assert abs(shapely.Polygon(live._trace(circle, d)[:, :2]).area - 100 * math.pi) < 3


def common_ball(r, half, bore):
    disc = cad.cut(cad.turned([(0, half), (2 * r, half), (2 * r, -half), (0, -half)]), cad.box(-3 * r, 3 * r, -3 * r, 3 * r, half, half + 1))
    outer = cad.cut(disc, cad.cut(cad.turned([(0, half + 1), (3 * r, half + 1), (3 * r, -half - 1), (0, -half - 1)]), ball(0, 0, 0, r)))
    return cad.cut(outer, cad.turned([(0, half + 1), (bore / 2, half + 1), (bore / 2, -half - 1), (0, -half - 1)]))


def test_a_ball_is_held_by_its_finished_half(tmp_path):
    """No cylinder anywhere: each setup turns its half up to the widest place, and soft jaws hold the first one."""
    solid, features = load("ball", tmp_path, common_ball(25, 20, 24))
    plan = verify(solid.data, features, make_plan(solid.data, features))
    assert plan["not_planned"] == [] and "bored to it" in plan["setups"][1]["holding"]["note"]
    first, second = (next(o["z_range"] for o in plan["operations"] if o["name"] == "OD_FINISH" and o["setup"] == n) for n in (1, 2))
    middle = -20 if min(p[2] for p in solid.data["envelope"].values() if isinstance(p, list)) < -30 else 0
    assert min(max(first), max(second)) - 3 < middle < max(min(first), min(second)) + 3
    assert not tooling.select(solid.data, features, plan)["refused"]


def test_no_operation_leads_into_the_jaws(tmp_path):
    """What the choice of the grip should have prevented is taken out here at the latest, and said."""
    from cncid.planning.common import clear_of_jaws
    solid, features = load("stepped", tmp_path, bar(profile=STEPPED))
    plan = make_plan(solid.data, features)
    length = -solid.data["envelope"]["min"][2]
    assert clear_of_jaws(plan, length) is plan
    s = plan["setups"][1]
    ids = {i for o in plan["operations"] if o["setup"] == 2 and "z_range" in o and o["type"] != "face_turn" for i in o["features"]}
    s["holding"]["z"] = sorted((plan["operations"][-1]["z_range"][0], plan["operations"][-1]["z_range"][1]), reverse=True)
    left = clear_of_jaws(plan, length)
    assert len(left["operations"]) < len(plan["operations"]) and [o["id"] for o in left["operations"]] == list(range(1, len(left["operations"]) + 1))
    assert ids & {n["feature"] for n in left["not_planned"]} and "into the jaws of setup 2" in left["not_planned"][-1]["reason"]


def test_a_steep_bead_beside_a_waist_does_not_hold_up_the_outside(tmp_path):
    """Its far side is too steep for the insert of the outside, so the whole bead goes with the waist."""
    r, half = 4, 3.2
    centre = 16
    neck = cad.fuse(cad.turned([(8, 0), (30, 0), (30, -12), (13, -12), (13, -50), (8, -50)]),
                    cad.cut(cad.turned([(8, -40 + half), (24, -40 + half), (24, -40 - half), (8, -40 - half)]),
                            cad.cut(cad.turned([(12, -30), (40, -30), (40, -50), (12, -50)]), torus(centre, -40, r), cad.turned([(8, -30), (centre, -30), (centre, -50), (8, -50)]))))
    solid, features = load("neck", tmp_path, neck)
    plan = verify(solid.data, features, make_plan(solid.data, features))
    assert plan["not_planned"] == [] and not tooling.select(solid.data, features, plan)["refused"]


def torus(centre, z, r):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus
    return BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), centre, r).Shape()


def test_a_rim_that_is_not_round_is_cleared_from_the_end(tmp_path):
    """The outline of a two-bolt flange on a turned neck: one area for all its walls, not one cut from the side for each."""
    rim = cad.prism([(-45, -10, "r", 9), (-20, -28, "r", 12), (20, -28, "r", 12), (45, -10, "r", 9), (45, 10, "r", 9), (20, 28, "r", 12), (-20, 28, "r", 12), (-45, 10, "r", 9)],
                    (0, 0, -10), (1, 0, 0), UP, 10)
    neck = cad.turned([(0, 0), (18, 0), (18, -50), (0, -50)])
    part = cad.cut(cad.fuse(rim, neck), cad.drill(20, (0, 0, 0), DOWN, 51), *(cad.drill(9, (x, 0, 0), DOWN, 11) for x in (-34, 34)))
    solid, features = load("flange", tmp_path, part)
    plan = verify(solid.data, features, make_plan(solid.data, features))
    if plan["process"] == "mill_turn":
        area = [o for o in plan["operations"] if o["name"] == "AREA_FINISH"]
        assert area and area[0]["plane"]["B"] == 0 and len(area[0]["features"]) >= 3


def test_one_refused_area_is_taken_apart(tmp_path):
    """An outline and a deep narrow slot have no cutter in common: each gets its own area, the slot only to its own depth."""
    part = block(cad.box(-51, 51, -2.5, 2.5, -14, 1), x=50, y=16, h=40)
    solid, features = load("jaw", tmp_path, part)
    plan = make_plan(solid.data, features)
    body = [o for o in plan["operations"] if o["type"] == "area_rough" and o["plane"]["B"] == 0 and len(o["features"]) > 1]
    if not body:
        pytest.skip("outline and slot are apart already")
    front = plan["setups"][body[0]["setup"] - 1]["setup_from_part"][2][2] > 0
    again = make_plan(solid.data, features, avoid=[{"type": "area_rough", "features": body[0]["features"], "front": front, "info": {}, "reason": "No tool fits."}])
    slot = next(f["id"] for f in features["features"] if f["type"] == "slot")
    assert again["not_planned"] == []
    assert min(o["bottom"] for o in again["operations"] if slot in o["features"] and o["plane"]["B"] == 0) >= -14.5


def test_a_notch_from_the_side_is_part_of_the_outline(tmp_path):
    """Slots open at both ends of the main axis, whose corners stand upright, are cut with the outline from the ends."""
    part = cad.cut(cad.box(-60, 60, -20, 20, -40, 0), cad.box(20, 61, -8, 10, -41, 1, r=5), cad.box(40, 61, -8, 10, -41, 1))
    ops = planned(part, tmp_path)
    assert any(o["name"].startswith(("AREA", "CONTOUR", "OUTSIDE")) and o["plane"]["B"] == 0 for o in ops)


def test_rows_of_side_holes_on_a_tall_part_are_shared_between_the_setups(tmp_path):
    tall = cad.cut(cad.box(-20, 20, -20, 20, -150, 0), *(cad.drill(8, (20, 0, z), (-1, 0, 0), 15) for z in (-20, -75, -130)))
    drills = [o for o in planned(tall, tmp_path) if o["type"] == "drill"]
    at = [p for o in drills for p in o.get("info", {}).get("at", [[20, 0, z] for z in (-20, -75, -130)])]
    assert len(at) == 3 and sorted(p[2] for p in at) == [-130, -75, -20]


def hub_on_a_plate(x=50.0, edge=None):
    """A plate with a waisted hub on it, `x` from its middle."""
    waist = cad.cut(cad.turned([(0, 0), (12, 0), (12, -30), (0, -30)]), torus(42, -14, 34))
    return cad.fuse(cad.box(-60, 60, -45, 45, -42, -30), moved(waist, x))


def moved(shape, x):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Vec
    way = gp_Trsf()
    way.SetTranslation(gp_Vec(x, 0, 0))
    return BRepBuilderAPI_Transform(shape, way, True).Shape()


def test_a_neck_on_a_plate_is_finished_with_a_leaning_ball(tmp_path):
    """From the far side of the plate a tool lying flat would lay its holder on it."""
    plan = make_plan(*_loaded(hub_on_a_plate(0.0), tmp_path))
    neck = [o for o in plan["operations"] if o["name"].startswith("NECK")]
    assert plan["not_planned"] == [] and {o["type"] for o in neck} == {"area_rough", "surface_finish"}
    assert len({o["plane"]["C"] for o in neck}) == 4 and all(o["plane"]["B"] == 60 for o in neck)


def _loaded(shape, folder):
    solid, features = load("made", folder, shape)
    return solid.data, features


def test_an_edge_beside_a_hub_is_rounded_with_a_leaning_ball(tmp_path):
    plate = edges(cad.box(-40, 40, -30, 30, -52, -40), 2, lambda x, y, z: z > -40.01, BRepFilletAPI_MakeFillet)
    shape = cad.fuse(plate, moved(cad.turned([(0, 0), (12, 0), (12, -41), (0, -41)]), 25))
    data, features = _loaded(shape, tmp_path)
    if not any(f["type"] == "fillet" for f in features["features"]):
        pytest.skip("the rounding is not one feature")
    rounding = [o for o in make_plan(data, features)["operations"] if o["name"] == "ROUNDING"]
    assert {o["plane"]["B"] for o in rounding} >= {45}


def test_the_same_plan_is_not_made_twice(tmp_path):
    """If all that failed would be tried again the very same way, the earlier plan stands."""
    data, features = _loaded(block(cad.box(-20, 20, -10, 10, -5, 1, r=5)), tmp_path)
    plan = make_plan(data, features)
    bad = failures(plan, {"refused": [{"op": plan["operations"][0]["id"], "reason": "No tool fits."}]})
    with pytest.raises(ValueError, match="no other way"):
        make_plan(data, features, avoid=bad)


def test_a_turned_corner_is_tried_again_with_a_smaller_nose(tmp_path):
    data, features = _loaded(bar(profile=STEPPED), tmp_path)
    plan = make_plan(data, features)
    finish = next(o for o in plan["operations"] if o["type"] == "od_finish")
    result = {"features": [{"id": finish["features"][0], "passed": False, "note": "corner left with R0.4: needs a smaller nose radius"}], "collisions": []}
    found = leftovers(plan, result)
    assert {e["type"] for e in found} == {"od_finish"}
    again = make_plan(data, features, avoid=found)
    assert any(o["type"] == "od_finish" and o.get("info", {}).get("narrow") for o in again["operations"])


def test_every_broken_edge_of_a_stepped_hole_is_countersunk(tmp_path):
    shape = block(cad.drill(8, (0, 0, 0), DOWN, 21), cad.drill(18, (0, 0, 0), DOWN, 9), cone((0, 0, 0), 9.5, 9, 0.5), cone((0, 0, -9), 5, 4, 1), h=20)
    sinks = [o for o in planned(shape, tmp_path) if o["name"] == "COUNTERSINK"]
    assert sorted((o["top"], o["info"]["hole_dia"]) for o in sinks) == [(-9, 8), (0, 18)]


def test_a_dished_end_is_cut_with_a_ball(tmp_path):
    shape = cad.cut(bar(), ball(0, 0, 20, 22))
    ops = planned(shape, tmp_path)
    assert any(o["type"] == "surface_finish" and o["plane"]["B"] == 0 for o in ops)


def test_square_wall_and_slope_of_one_hollow_get_an_insert_each(tmp_path):
    profile = [(0, 0), (30, 0), (30, -20), (18, -20), (18, -40), (34, -49), (34, -60), (10, -90), (0, -90)]
    ops = planned(cad.turned(profile), tmp_path)
    names = [o["name"] for o in ops]
    square = next(i for i, name in enumerate(names) if name in ("OD_RECESS", "OD_GROOVE"))
    assert "WAIST_FINISH" in names and square < names.index("WAIST_ROUGH")


def test_a_countersink_in_the_floor_of_a_recess_waits_for_the_recess(tmp_path):
    shape = cad.cut(cad.turned([(0, 0), (12, 0), (12, -10), (50, -10), (50, -30), (0, -30)]), cad.turned([(0, -26), (40, -26), (40, -31), (0, -31)]),
                    cad.drill(6.8, (0, 0, -26), UP, 9, 118), cone((0, 0, -26), 3.9, 3.4, 0.5, UP))
    ops = planned(shape, tmp_path)
    sink = next(i for i, o in enumerate(ops) if o["name"] == "COUNTERSINK")
    room = [i for i, o in enumerate(ops) if o["setup"] == ops[sink]["setup"] and (o.get("dia", 0) > 70 or o["type"] in ("id_rough", "area_rough"))]
    assert room and min(room) < sink


def test_a_bore_that_opens_below_the_rim_is_bored_through(tmp_path):
    """The hub ends 2 mm below the end of the part; the half-section closes there with a line to the axis."""
    ops = planned(cad.turned([(8, 0), (17, 0), (17, -20), (50, -20), (50, -42), (44, -42), (44, -30), (14, -30), (14, -40), (8, -40)]), tmp_path)
    assert any(o["type"] == "drill" for o in ops)


def test_an_odd_half_section_is_no_crash(tmp_path, monkeypatch):
    """What cannot be turned is milled, and the plan says why."""
    from cncid.planning import turning
    data, features = _loaded(bar(profile=STEPPED), tmp_path)
    monkeypatch.setattr(turning.Turning, "_outside", lambda self: max([]))
    plan = make_plan(data, features)
    assert plan["process"] == "milling" and "half-section cannot be used" in plan["reason"]


def test_a_blind_bore_with_the_cone_of_a_drill_is_drilled(tmp_path):
    tip = 3 / math.tan(math.radians(59))
    ops = planned(cad.turned([(4.4, 0), (15, 0), (15, -90), (0, -90), (0, -46 - tip), (3, -46), (3, -12), (4.4, -12)]), tmp_path)
    drills = [o for o in ops if o["type"] == "drill"]
    assert [o["dia"] for o in drills] == [6] and drills[0]["bottom"] == -46 and not any(o["type"] == "chamfer_mill" for o in ops)


def test_deep_round_holes_are_drilled_and_only_their_floor_is_milled(tmp_path):
    data, features = _loaded(block(cad.drill(11, (0, 0, 0), DOWN, 45), cad.drill(20, (30, 0, 0), DOWN, 12), h=55), tmp_path)
    plan = make_plan(data, features)
    deep = next(f["id"] for f in features["features"] if f["type"] == "hole" and f["dia"] == 11)
    drill, floor = (next(o for o in plan["operations"] if o["type"] == t and deep in o["features"]) for t in ("drill", "bore_mill"))
    assert floor["info"]["drilled"] == drill["dia"] == 11 and floor["bottom"] == -45 and floor["top"] == drill["bottom"] > -45
    shallow = [o for o in plan["operations"] if deep not in o["features"] and o["type"] in ("drill", "bore_mill")]
    assert [(o["type"], "drilled" in o.get("info", {})) for o in shallow] == [("drill", False), ("bore_mill", False)]
    again = make_plan(data, features, avoid=failures(plan, {"refused": [{"op": floor["id"], "reason": "no cutter reaches"}]}))
    assert not any("drilled" in o.get("info", {}) for o in again["operations"])


def test_a_long_bore_too_wide_for_a_drill_is_bored_from_both_ends(tmp_path):
    ops = planned(cad.turned([(20.5, 0), (45, 0), (45, -186), (20.5, -186)]), tmp_path)
    finish = [o for o in ops if o["type"] == "id_finish"]
    assert {o["setup"] for o in finish} == {1, 2} and all(abs(o["z_range"][0] - o["z_range"][1]) < 97 for o in finish)


def test_a_step_that_ends_in_the_cone_of_a_drill_is_drilled(tmp_path):
    cone_ = 0.75 / math.tan(math.radians(59))
    ops = planned(cad.turned([(2.25, 0), (8, 0), (8, -66), (3, -66), (3, -28), (2.25, -28 + cone_)]), tmp_path)
    assert 6 in {o["dia"] for o in ops if o["type"] == "drill"} and not any(o["type"] == "bore_mill" for o in ops)


def test_the_way_between_a_boss_and_a_fence_gets_a_cutter_that_fits(tmp_path):
    shape = cad.fuse(cad.box(-60, 60, -45, 45, -40, -30), cad.box(-60, 60, 22, 45, -31, 0), cad.turned([(0, -22), (12, -22), (12, -31), (0, -31)]))
    gaps = [o["info"]["gap"] for o in planned(shape, tmp_path) if o["name"].startswith("AREA_REST") and "gap" in o.get("info", {})]
    assert gaps and all(abs(g - 10) < 0.1 for g in gaps)


def test_windows_through_both_walls_are_cut_one_by_one(tmp_path):
    cage = cad.cut(cad.turned([(22, 0), (28, 0), (28, -60), (22, -60)]), cad.box(-40, 40, -10, 10, -45, -15))
    solid, features = load("cage", tmp_path, cage)
    plan = make_plan(solid.data, features)
    cuts = [o for o in plan["operations"] if o["type"] == "pocket_finish"]
    if any(f["type"] == "pocket" and f.get("through") for f in features["features"]):
        assert len(cuts) == 2 and len({o["plane"]["C"] for o in cuts}) == 2 and all(o["top"] - o["bottom"] < 15 for o in cuts)


def test_clearing_that_left_material_is_followed_by_a_smaller_cutter(tmp_path):
    data, features = _loaded(block(cad.box(20, 51, -31, 31, -8, 1)), tmp_path)
    plan = make_plan(data, features)
    area = next(o for o in plan["operations"] if o["type"] == "area_finish")
    fid = next(f["id"] for f in features["features"] if f["type"] == "step")
    result = {"features": [{"id": fid, "passed": False, "note": "up to 1.0 mm of material is left"}], "collisions": []}
    again = make_plan(data, features, avoid=leftovers(plan, result))
    rest = [o for o in again["operations"] if o["name"].startswith("AREA_REST") and fid in o["features"]]
    assert area and {o["type"] for o in rest} == {"area_rough", "area_finish"} and all(o["info"]["gap"] < 10 for o in rest)


def test_a_long_hole_across_two_arms_is_drilled_through_each_from_its_own_side(tmp_path):
    fork = cad.cut(cad.box(-100, 100, -30, 30, -30, 0), cad.box(-80, 80, -10, 31, -31, 1), cad.drill(8, (100, 20, -15), (-1, 0, 0), 200))
    drills = [o for o in planned(fork, tmp_path) if o["type"] == "drill"]
    assert len(drills) == 2 and len({o["plane"]["C"] for o in drills}) == 2 and all(20 < o["top"] - o["bottom"] < 21 for o in drills)


def test_barbs_are_turned_with_a_left_hand_tool_in_one_go(tmp_path):
    barbs = [(6, 0), (9, 0), (11, -10), (9, -10), (11, -20), (9, -20), (11, -30), (9, -30), (9, -40), (18, -40), (18, -55), (6, -55)]
    ops = planned(cad.turned(barbs), tmp_path)
    left = [o for o in ops if o.get("info", {}).get("hand") == "left"]
    assert [o["type"] for o in left] == ["od_rough", "od_finish"] and all(o["z_range"] == [-30, -10] for o in left)
    assert ops.index(left[0]) > max(ops.index(o) for o in ops if o["type"] == "od_groove")
    assert "hand" not in str([o for o in planned(cad.turned([(0, 0), (20, 0), (20, -20), (15, -20), (15, -30), (20, -30), (20, -50), (0, -50)]), tmp_path)])


def test_a_drawn_drill_cone_names_its_angle(tmp_path):
    deep = cad.fuse(cad.drill(9, (0, 0, 0), DOWN, 15), cone((0, 0, -15), 4.5, 0, 4.5 / math.tan(math.radians(59))))
    drill = next(o for o in planned(block(deep, h=30), tmp_path) if o["type"] == "drill")
    assert abs(drill["info"]["point"] - 118) < 0.1


def test_a_feature_that_makes_the_planner_throw_is_left_out_alone(tmp_path, monkeypatch):
    data, features = _loaded(block(cad.drill(6, (0, 0, 0), DOWN, 20), cad.drill(9, (30, 0, 0), DOWN, 20)), tmp_path)
    whole, bad = Live.hole, next(f["id"] for f in features["features"] if f.get("dia") == 9)

    def hole(self, f, n):
        if f["id"] == bad:
            raise IndexError("odd")
        return whole(self, f, n)
    monkeypatch.setattr(Live, "hole", hole)
    plan = make_plan(data, features)
    assert [n["feature"] for n in plan["not_planned"]] == [bad] and any(o.get("dia") == 6 for o in plan["operations"])


def test_another_main_axis_is_only_worth_it_if_the_lost_feature_is_cut_another_way_there(tmp_path):
    shape = block(cad.drill(6, (0, 0, 0), DOWN, 20), cad.box(20, 30, -31, 31, -8, 1))
    first, features = load("made", tmp_path, shape)
    other = geometry.load(tmp_path / "made.stp", axis="X")
    seen, plan = recogniser.recognise(other), make_plan(first.data, features)

    def result(kind, safe=True):
        return {"part": first.data, "features": features, "plan": plan, "verify": {"safe": safe, "features": [
            {"id": f["id"], "passed": f["type"] != kind} for f in features["features"]]}}
    assert not worth_trying(result("hole"), other.data, seen) and worth_trying(result("hole", safe=False), other.data, seen)


def test_a_square_flange_gets_its_shape_before_a_hole_goes_into_its_side(tmp_path):
    """Both in setup 1 where the hub is too short to hold the part beside a tool that lies flat."""
    disc = cad.cut(cad.turned([(12, 0), (20, 0), (20, -14), (45, -14), (45, -26), (12, -26)]), outside(32, -30, -10))
    ops = planned(cad.cut(disc, cad.drill(5, (32, 0, -20), (-1, 0, 0), 25)), tmp_path)
    side = next(k for k, o in enumerate(ops) if o["type"] == "drill" and o["plane"]["B"] == 90)
    rim = [k for k, o in enumerate(ops) if o["type"] == "area_finish"]
    assert rim and max(rim) < side


def test_a_long_square_shank_is_milled_from_the_side(tmp_path):
    shank = cad.cut(cad.turned([(0, 0), (10, 0), (10, -40), (14, -40), (14, -90), (30, -90), (30, -170), (0, -170)]), outside(22, -171, -90))
    areas = [o for o in planned(shank, tmp_path) if o["type"] == "area_finish"]
    assert areas and all(o["plane"]["B"] == 90 for o in areas)


def test_a_ring_recess_with_a_steep_wall_is_cut_round_and_round(tmp_path):
    """The high cone first, then the rounding at its foot; no ball that crosses the ring in rows."""
    rim = [(0, 0), (12, 0), (12, -30), (40, -30), (42, -4), (50, -4), (50, -45), (0, -45)]
    wheel = edges(cad.turned(rim), 4, lambda x, y, z: abs(z + 30) < 0.01 and abs(math.hypot(x, y) - 40) < 0.01, BRepFilletAPI_MakeFillet)
    data, features = _loaded(wheel, tmp_path)
    ops = make_plan(data, features)["operations"]
    if any(f["type"] == "freeform_surface" for f in features["features"]):
        names = [o["name"] for o in ops]
        assert "SURFACE_FINISH" not in names and names.index("WALL_FINISH") < names.index("FOOT_FINISH")
        assert next(o for o in ops if o["name"] == "FOOT_FINISH")["top"] > -27


def test_a_wide_hollow_edge_of_a_bore_is_roughed_first(tmp_path):
    ops = planned(cad.turned([(6, 0), (45, 0), (45, -50), (30, -50), (6, -35)]), tmp_path)
    assert [o["type"] for o in ops if o["type"] in ("id_rough", "id_finish")] == ["id_rough", "id_finish"]


def test_a_hole_that_leaves_a_floor_on_one_side_gets_an_end_mill(tmp_path):
    """Taken for a through hole, until Milling finds that the point of the drill would cut into the part."""
    data, features = _loaded(block(cad.drill(9, (0, 0, 0), DOWN, 20)), tmp_path)
    plan = make_plan(data, features)
    drill = next(o for o in plan["operations"] if o["type"] == "drill")
    why = "the point of the drill would cut into the part, at height 4 of a hole that is 9 mm wide; a flat floor needs an end mill"
    again = make_plan(data, features, avoid=failures(plan, {"refused": [{"op": drill["id"], "reason": why}]}))
    mine = [o for o in again["operations"] if set(o["features"]) & set(drill["features"])]
    assert [o["type"] for o in mine] == ["drill", "bore_mill"] and mine[1]["bottom"] == -20 < mine[0]["bottom"]


def test_the_rounded_mouth_of_a_drilled_hole_on_the_axis_is_turned(tmp_path):
    hole = cad.fuse(cad.drill(18, (0, 0, 0), DOWN, 20), cone((0, 0, -20), 9, 0, 9 / math.tan(math.radians(59))))
    shape = edges(bar(hole), 1, lambda x, y, z: abs(z) < 0.01 and abs(math.hypot(x, y) - 9) < 0.01, BRepFilletAPI_MakeFillet)
    ops = planned(shape, tmp_path)
    assert any(o["type"] == "id_finish" for o in ops) and not any(o["type"] == "surface_finish" for o in ops)


def posts(top, r=24, foot=-20):
    return [cad.drill(12, (r * math.cos(a), r * math.sin(a), top - 0.5), DOWN, top - 0.5 - foot) for a in (0, math.pi / 2, math.pi, -math.pi / 2)]


def test_a_cutter_goes_round_what_stands_in_a_bore(tmp_path):
    """Four posts on the floor of a wide bore: turned above them, milled down to the floor, also in the way between them and the wall."""
    ring = cad.turned([(15, -15), (35, -15), (35, 0), (45, 0), (45, -40), (15, -40)])
    ops = planned(cad.fuse(ring, *posts(-13)), tmp_path)
    areas = [o for o in ops if o["type"] == "area_finish"]
    assert areas and all(o["bottom"] == -15 for o in areas) and any(o.get("info", {}).get("gap") == pytest.approx(5) for o in areas)


def test_walls_that_face_each_other_get_a_cutter_that_goes_between(tmp_path):
    """The jaws of a coupling."""
    ring = cad.turned([(12, 0), (32, 0), (32, -50), (12, -50)])
    data, features = _loaded(cad.cut(ring, cad.box(-40, 40, -8, 8, -18, 1)), tmp_path)
    sides = [f["id"] for f in data["faces"] if f["surface"] == "plane" and abs(f["normal"][1]) > 0.99]
    assert Live(data, features, Side(50), 1)._opposite({"faces": sides, "dir": [0, 0, -1.0]}) == pytest.approx([16] * len(sides))


def test_a_relief_slot_at_the_root_of_a_v_comes_after_its_slopes(tmp_path):
    vee = cad.prism([(-20, 1), (-20, 0), (0, -20), (20, 0), (20, 1)], (0, 60, 0), (1, 0, 0), (0, -1, 0), 120)
    ops = planned(cad.cut(cad.box(-30, 30, -50, 50, -40, 0), vee, cad.box(-1.5, 1.5, -51, 51, -23, 0)), tmp_path)
    slopes = [k for k, o in enumerate(ops) if o["name"] == "FACE_FINISH"]
    root = [(k, o) for k, o in enumerate(ops) if o["name"].startswith("ROOT")]
    assert len(slopes) == 2 and len(root) == 2 and all(k > max(slopes) and o["top"] == -18.5 and o["bottom"] == -23 for k, o in root)


@pytest.mark.parametrize("groove", [True, False])
def test_a_dovetail_is_cleared_with_a_straight_cutter_first(tmp_path, groove):
    lean = 8 / math.tan(math.radians(60))
    outline = [(-10, 1), (10, 1), (10, 0), (10 + lean, -8), (-10 - (lean if groove else 0), -8), (-10, 0)]
    shape = block(cad.prism(outline, (0, 60, 0), (1, 0, 0), (0, -1, 0), 120), h=25)
    data, features = _loaded(shape, tmp_path)
    fid = next(f["id"] for f in features["features"] if f["type"] == "dovetail")
    ops = [o for o in make_plan(data, features)["operations"] if fid in o["features"]]
    assert [o["type"] for o in ops] == ["area_rough", "area_finish", "dovetail_mill"]
    assert all((o["top"], o["bottom"]) == (0, -8) for o in ops) and ops[-1]["info"]["angle"] == 60
    assert not groove or ops[0]["info"]["gap"] == pytest.approx(20)
    assert not groove or ops[-1]["info"]["floor_width"] == pytest.approx(20 + 2 * lean, abs=1e-3)


def test_the_floor_between_two_horns_is_cut_from_the_end(tmp_path):
    """The flats on their sides are cut from the side, and that tool never comes to the middle."""
    horns = cad.cut(cad.box(-40, 40, -40, 40, -12, 1), *[cad.box(x - 6, x + 6, -6, 6, -13, 2) for x in (-14, 14)])
    ops = planned(cad.cut(cad.turned([(0, 0), (17, 0), (17, -30), (22, -30), (22, -40), (0, -40)]), horns), tmp_path)
    assert any(o["type"] == "area_finish" and o["plane"]["B"] == 0 and o["bottom"] == -12 for o in ops)


@pytest.mark.parametrize("bore, dias", [
    ([(9, -30), (6, -12), (8, 0)], [10]),                       # two cones that meet: a bar from each end
    ([(6, -30), (8, 0)], [10]),
    ([(12, -30), (15, 0)], [22])])
def test_a_bore_that_is_narrowest_on_a_cone_is_drilled_smaller_and_bored(tmp_path, bore, dias):
    ops = planned(cad.turned([(20, 0), (20, -30), *bore]), tmp_path)
    assert [o["dia"] for o in ops if o["type"] == "drill"] == dias
    cones = {tuple(o["features"]) for o in ops if o["type"] == "id_finish"}
    assert len(cones) == len(bore) - 1 and cones == {tuple(o["features"]) for o in ops if o["type"] == "id_rough"}


def test_a_cone_is_bored_from_its_wide_end(tmp_path):
    ops = planned(cad.turned([(20, 0), (20, -30), (8, -30), (5.8, 0)]), tmp_path)
    bored = [o["z_range"] for o in ops if o["type"].startswith("id_")]
    assert len(bored) == 2 and all(a == -30 and b > 0 for a, b in bored)


def test_an_arc_is_bored_to_its_throat_from_both_ends(tmp_path):
    ops = planned(cad.cut(cad.turned([(0, 0), (25, 0), (25, -40), (0, -40)]), cad.cut(cad.drill(33, (0, 0, 0), DOWN, 41), torus(48, -20, 36))), tmp_path)
    assert [o["dia"] for o in ops if o["type"] == "drill"] == [22] and [o["setup"] for o in ops if o["type"] == "id_finish"] == [1, 2]


def test_a_blind_cone_gets_a_flat_floor_first(tmp_path):
    ops = planned(cad.turned([(0, -30), (13, -30), (16, 0), (30, 0), (30, -50), (0, -50)]), tmp_path)
    inside = [(o["type"], o.get("dia")) for o in ops if o["type"] in ("drill", "bore_mill", "id_rough", "id_finish")]
    assert inside == [("drill", 23), ("bore_mill", 25.5), ("id_rough", None), ("id_finish", None)]


def test_a_thin_stepped_ring_is_turned_in_one_clamping(tmp_path):
    """A spring retainer: no step is long enough to hold it by, and its cone is wide at the end that would come second."""
    steps = [(5.649, 0), (9.25, 0, "c", 0.5), (9.25, -4.5, "r", 0.8), (12.5, -4.5, "c", 0.5), (12.5, -8, "r", 0.8), (16, -8, "c", 0.5), (16, -11, "c", 0.5), (7, -11)]
    data, features = _loaded(cad.turned(steps), tmp_path)
    plan = make_plan(data, features)
    assert plan["not_planned"] == [] and any(o["name"] == "OD_RECESS" for o in plan["operations"])
    assert {o["type"] for o in plan["operations"] if o["setup"] == 2} <= {"face_turn", "od_rough", "od_finish"}


def test_ports_that_lean_do_not_keep_the_jaws_off_a_short_spigot(tmp_path):
    """The holder of a small drill stays above its hole. The notches in the spigot are cut from its end, so that their corners get sharp."""
    k = 9 * math.tan(math.pi / 6)
    head = [(0, -2), (20, -2), (20, 0), (35 - k, 0), (35 - k, -3), (35, -12), (38, -12), (38, -17), (30, -17), (30, -22), (27, -22), (27, -6), (8, -6), (8, -20), (0, -20)]
    r, c = 35 - 4.5 * math.tan(math.pi / 6), math.cos(math.pi / 6)
    ports = [cad.drill(2.2, (r * math.cos(a), r * math.sin(a), -7.5), (-c * math.cos(a), -c * math.sin(a), -0.5), 8) for a in (0.2, 1.8, 3.4, 5)]
    data, features = _loaded(cad.cut(cad.turned(head), *ports, cad.box(-31, -20, -2.5, 2.5, -23, -18)), tmp_path)
    plan = make_plan(data, features)
    ops = plan["operations"]
    assert plan["not_planned"] == [] and sum(o["name"] == "TILTED_DRILLING" for o in ops) == 4
    notch = [o for o in ops if o["name"].startswith("SLOT")]
    assert len(notch) == 2 and all(o["plane"]["B"] == 0 and o["bottom"] == -4 for o in notch)


def test_a_round_nose_gets_room_beyond_its_ends(tmp_path):
    """The peen of a hammer: raw stock still stands over the slope that is cut from the other side."""
    peen = cad.prism([(-30, 0), (0, 0), (0, -26), (-30, -26), (-50, -16, "r", 3), (-50, -10, "r", 3)], (0, 12, 0), (1, 0, 0), (0, -1, 0), 24)
    data, features = _loaded(cad.fuse(peen, cad.box(-1, 40, -12, 12, -26, 0)), tmp_path)
    nose = [o for o in make_plan(data, features)["operations"] if o["name"].startswith("WALL")]
    assert nose and all(o["info"]["limit"][2] - o["info"]["limit"][0] > 16 for o in nose)
