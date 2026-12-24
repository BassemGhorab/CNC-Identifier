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
from cncid.planning import make_plan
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


def load(name, folder):
    path, writer = folder / f"{name}.stp", STEPControl_Writer()
    writer.Transfer(cad.clean(SHAPES[name][0]()), STEPControl_StepModelType.STEPControl_AsIs)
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
