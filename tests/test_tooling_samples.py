"""Tooling on all samples: a hand-made plan that cuts every feature, and the real plan of the Planner.

sound() works the limits out again: from the features, and with the CAD kernel for shanks and holders. It uses no code of
cncid.tooling. The hand-made plans are for choosing tools only; their order of work is not meant to be good."""
import math
from functools import lru_cache
from pathlib import Path

import pytest
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from cncid import contracts as c
from cncid import features, geometry, planning
from cncid.contracts import frames
from cncid.tooling import select

SAMPLES = sorted(Path(__file__).parent.parent.glob("samples/parts/*.stp"))
NAMES = [p.stem for p in SAMPLES]
AREA = ("step", "slot", "outer_profile", "flat", "angled_face", "boss", "flat_face")


@lru_cache
def sample(name):
    part = geometry.load(next(str(p) for p in SAMPLES if p.stem == name))
    return part, features.recognise(part)


def hand_plan(part, feats, material="aluminium", tap=False):
    length, ops = -part["envelope"]["min"][2], []
    setups = [{"id": 1, "setup_from_part": frames.IDENTITY, "holding": {"kind": "chuck", "z": [-length - 45, -length - 80]}},
              {"id": 2, "setup_from_part": frames.flip(length), "holding": {"kind": "chuck", "z": [-1, -5]}}]

    def add(kind, fs, setup=1, plane=None, mode="mill", **more):
        ops.append({"id": len(ops) + 1, "setup": setup, "type": kind, "mode": mode, "name": kind.upper(), "features": [f["id"] for f in fs],
                    "plane": plane or {"B": 0, "C": 0}, **more})
    fs = feats["features"]
    outside = [f for f in fs if f["type"] in ("od_step", "od_chamfer", "od_fillet", "od_taper")]
    if outside:
        split = max((f for f in outside if f["type"] == "od_step"), key=lambda f: f["dia"])["z"][1]
        for n in (1, 2):
            mine = [f for f in outside if (min(f["z"]) >= split - 1e-6 and not (f["type"] == "od_chamfer" and f["z"][1] <= split + 1e-6)) == (n == 1)]
            for kind in ("od_rough", "od_finish") if mine else ():
                add(kind, mine, n, mode="turn", z_range=[0, split] if n == 1 else [-length, split])
    add("od_groove", [f], mode="turn", z_range=f["z"]) if (f := next((f for f in fs if f["type"] == "od_groove"), None)) else None
    bores = [f for f in fs if f["type"] == "bore"]
    if bores:
        least = min(f["dia"] for f in bores)
        add("drill", bores, dia=least if least <= 12 else min(50, math.floor(least - 2)), top=0, bottom=-length - 1)
        front = [f for f in fs if f["type"] in ("bore", "id_chamfer") and f["z"][0] > -length + 2]
        for kind in ("id_rough", "id_finish") if least > 12 else ():
            add(kind, front, mode="turn", z_range=[0, -length])
        for n, end in (1, 0), (2, -length):
            chamfer = [f for f in fs if f["type"] == "id_chamfer" and end in f["z"]]
            if chamfer:
                add("id_finish", chamfer, n, mode="turn", z_range=chamfer[0]["z"])
        for f in fs:
            if f["type"] == "id_groove":
                add("id_groove", [f], mode="turn", z_range=f["z"])
    for f in fs:
        if f["type"] in ("face", "bore") or f["type"][:3] in ("od_", "id_"):
            continue
        for d in f.get("info", {}).get("normals", [[-v for v in f.get("dir", [0, 0, -1])]]):
            setup = setups[0] if d[2] > -1e-6 and f.get("side") != "back" else setups[1]
            plane = {"B": 0, "C": 0} if f["type"] in ("freeform_surface", "flat_face") else \
                frames.plane_for([-v for v in frames.vector(setup["setup_from_part"], d)])
            view = frames.plane_from_part(setup, plane)
            top = max(frames.point(view, p)[2] for p in f.get("at", [[0, 0, 0]]))
            cut = {"setup": setup["id"], "plane": plane, "top": top, "bottom": top - f.get("depth", 0)}
            leave = {"wall": 0.3, "floor": 0.1}
            if f["type"] == "hole":
                bottom = cut["bottom"] - (0.5 if f.get("through") else 0)
                add("bore_mill" if f["dia"] > 20 else "drill", [f], **{**cut, "bottom": bottom}, dia=f["dia"])
                if f.get("cbore_dia"):
                    add("bore_mill", [f], **{**cut, "bottom": top - f["cbore_depth"]}, dia=f["cbore_dia"])
                if tap and f.get("thread_hint"):
                    add("tap", [f], **{**cut, "bottom": top - 0.7 * f["depth"]}, dia=f["dia"])
            elif f["type"] == "pocket":
                add("pocket_rough", [f], **cut, leave=leave), add("pocket_finish", [f], **cut)
            elif f["type"] == "keyway":
                add("slot_mill", [f], **cut)
            elif f["type"] == "t_slot":
                add("slot_mill", [f], **cut), add("t_slot_mill", [f], **{**cut, "top": cut["bottom"] + f["info"]["head_height"]})
            elif f["type"] == "freeform_surface":
                cut["top"], cut["bottom"] = f["z"]
                add("area_rough", [f], **cut, leave=leave), add("surface_finish", [f], **cut), add("waterline_finish", [f], **cut)
            elif f["type"] == "flat_face":
                add("face_mill", [f], **{**cut, "top": top + 2, "bottom": top})
            else:
                more = {"top": top + 9, "bottom": top} if f["type"] == "angled_face" else {}
                add("area_rough", [f], **{**cut, **more}, leave=leave), add("area_finish", [f], **{**cut, **more})
    return c.check("plan", {"contract": "plan/1", "part": part["id"], "process": "mill_turn", "reason": "by hand", "material": material,
                            "stock": {"form": "round_bar", "dia": 200, "z": [2, -length - 80]}, "setups": setups, "operations": ops,
                            "not_planned": [], "assumptions": []})


# ---- the limits, worked out independently

def turning(tool, a, op, feats, plan, part):
    fs = {f["id"]: f for f in feats["features"]}
    mine = [fs[i] for i in op["features"]]
    setup = next(s for s in plan["setups"] if s["id"] == op["setup"])["setup_from_part"]
    inner = op["type"].startswith("id_")
    profile = feats["turned_profile"]["inner" if inner else "outer"]
    if inner:
        deep = -min(setup[2][2] * z + setup[2][3] for z in op["z_range"])
        assert tool["stickout"] >= deep, "the bar is too short"
        before = [o for o in plan["operations"] if o["id"] < op["id"]]
        drilled = max((o["dia"] for o in before if o["type"] == "drill" and any(fs[i]["type"] == "bore" for i in o["features"])), default=plan["stock"].get("bore", 0))
        way = [2 * p[0] for s in profile for p in (s["from"], s["to"]) if setup[2][2] * p[1] + setup[2][3] >= -deep - 1e-6]
        bored = any(o["type"] == "id_rough" for o in before)
        assert tool["min_bore"] <= (min(way) if bored else min(drilled, *way)) + 1e-6, "the bar does not go into the hole"
    if "groove" in op["type"]:
        for f in mine:
            radii = [p[0] for s in profile if s["feature"] == f["id"] for p in (s["from"], s["to"])]
            floor = [abs(s["from"][1] - s["to"][1]) for s in profile if s["feature"] == f["id"] and s["from"][0] == s["to"][0]]
            assert tool["width"] <= min(floor) + 1e-6 and tool["max_depth"] >= max(radii) - min(radii)
        return
    if op["type"] == "face_turn":
        return
    assert all(tool["nose_r"] <= f["corner_r"] for f in mine if "fillet" in f["type"])
    assert tool["nose_r"] <= 0.4 or not a.get("info", {}).get("notes")
    free = 180 - tool["lead_angle"] - tool["insert_angle"]
    lo, hi = sorted(op["z_range"])
    for s in profile:
        p, q = (s["from"], s["to"]) if setup[2][2] > 0 else (s["to"], s["from"])
        away = (q[0] - p[0]) * (1 if inner else -1)
        inside = min(max(p[1], q[1]), hi) - max(min(p[1], q[1]), lo) > 1e-6
        if s["feature"] in op["features"] and s["kind"] == "line" and away > 1e-6 and inside:
            assert math.degrees(math.atan2(away, abs(p[1] - q[1]))) <= free


def tilt(plan, op):
    return frames.plane_from_part(next(s for s in plan["setups"] if s["id"] == op["setup"]), op["plane"])


def clear(tool, op, view, spots, part, plan, tip):
    """Shank and holder over the given positions, against the finished solid and the gripped zone."""
    back = frames.invert(view)
    up = frames.vector(back, [0, 0, 1])
    setup = next(s for s in plan["setups"] if s["id"] == op["setup"])
    down = setup["setup_from_part"][2][2]                                   # 1: the setup looks at the front, -1: at the back
    grip = max(down * z for z in setup["holding"]["z"])
    bodies = [(tool["stickout"], 60, tool["holder_dia"] / 2)]
    start = max(tool.get("flute_len", 0), tool["info"].get("reach", 0)) + 0.01
    if "shank_dia" in tool and start < tool["stickout"] - 0.1:
        bodies.append((start, tool["stickout"] - start, tool["shank_dia"] / 2 - 0.02))
    for spot in spots:
        for start, long, r in bodies:
            foot = frames.point(back, [spot[0], spot[1], op["bottom"] - tip + start])
            body = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*map(float, foot)), gp_Dir(*map(float, up))), r, long).Shape()
            assert BRepExtrema_DistShapeShape(body, part.shape).Value() > 1e-3, f"op {op['id']}: T{tool['t']} {tool['name']} hits the part"
            if op["plane"]["B"]:
                assert down * foot[2] - r * math.hypot(up[0], up[1]) > grip, f"op {op['id']}: T{tool['t']} goes into the chuck"


def milling(tool, a, op, feats, plan, part):
    mine = [f for f in feats["features"] if f["id"] in op["features"]]
    depth, kind, r = op["top"] - op["bottom"], op["type"], tool["dia"] / 2
    view = tilt(plan, op)
    spots = [frames.point(view, p)[:2] for f in mine for p in f.get("at", [])]
    tip = r / math.tan(math.radians(tool["point_angle"] / 2)) if kind == "drill" else 0
    assert tool["stickout"] > depth + tip
    assert max(tool.get("flute_len", 0), tool["info"].get("reach", 0)) >= depth + tip - 1e-6 or kind == "face_mill"
    if kind in ("drill", "ream", "tap", "bore_mill", "pocket_finish", "slot_mill", "t_slot_mill"):
        clear(tool, op, view, spots, part, plan, tip)
    if kind == "drill":
        assert tool["dia"] == pytest.approx(op["dia"])
    if kind == "bore_mill":
        assert tool["dia"] < op["dia"]
    if kind == "surface_finish":
        ridge = r - math.sqrt(r * r - (a["stepover"] / 2) ** 2)
        assert tool["kind"] == "ball_mill" and ridge < 0.02
    if kind == "waterline_finish":
        assert tool["kind"] == "end_mill" and tool["corner_r"] == 0 and 0 < a["depth_of_cut"] <= 0.2        # Milling makes it smaller on a slope
    if kind == "t_slot_mill":
        f = mine[0]
        side = (f["head_width"] - tool["dia"]) / 2
        assert tool["kind"] == "t_slot_cutter" and side >= 0 and tool["width"] <= f["info"]["head_height"]
        assert tool["neck_dia"] / 2 + side <= f["neck_width"] / 2 and tool["info"]["reach"] >= f["depth"]
        return
    if kind in ("slot_mill", "area_rough", "area_finish"):
        assert all(tool["dia"] <= f.get("width", f.get("neck_width", 1e9)) for f in mine if f["type"] in ("slot", "keyway", "t_slot"))
    sharp = False
    for f in mine:
        if f["type"] in ("pocket", "keyway") and kind not in ("drill", "bore_mill"):
            assert tool["dia"] <= min(f.get("size") or [f["width"]]) and tool["corner_r"] == f.get("floor_r", 0)
            sharp |= f["corner_r"] == 0
            assert f["corner_r"] == 0 or r <= f["corner_r"]
    assert a.get("info", {}).get("leaves_corner_r") == (r if sharp and kind.endswith("finish") else None)
    if sharp and kind.endswith("finish"):
        assert "sharp" in a["reason"] and 1.5 <= r <= 3


def sound(result, plan, feats, part):
    tools, ops = {t["t"]: t for t in result["tools"]}, {o["id"]: o for o in plan["operations"]}
    for a in result["assignments"]:
        op, tool = ops[a["op"]], tools[a["t"]]
        (turning if op["mode"] == "turn" and op["type"] != "drill" else milling)(tool, a, op, feats, plan, part)
        assert a.get("rpm", 1) <= 8000 and a["feed"] > 0 and a["reason"]
        assert a.get("depth_of_cut", 0) <= tool.get("flute_len", 1e9)


# ---- tests

@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("material", ["aluminium", "steel"])
def test_every_feature_gets_a_sound_tool(name, material):
    part, feats = sample(name)
    plan = hand_plan(part.data, feats, material, tap=True)
    result = select(part.data, feats, plan)
    assert not result["refused"]
    sound(result, plan, feats, part)


@pytest.mark.parametrize("name", NAMES)
def test_the_real_plan_gets_sound_tools(name):
    part, feats = sample(name)
    plan = planning.make_plan(part.data, feats)
    result = select(part, feats, plan)                                      # with the solid, as the program does it
    assert not result["refused"]
    sound(result, plan, feats, part)


def picked(name, *kinds):
    part, feats = sample(name)
    plan = hand_plan(part.data, feats)
    result = select(part.data, feats, plan)
    tools = {t["t"]: t for t in result["tools"]}
    return [tools[a["t"]] for a, o in zip(result["assignments"], plan["operations"]) if o["type"] in kinds]


def test_belt_groove_and_circlip_groove():
    belt, = picked("T03_belt_pulley", "od_groove")
    assert belt["width"] == 3 and belt["max_depth"] >= 14
    assert picked("T02_bearing_sleeve", "id_groove")[0]["width"] == 1.85


def test_long_gallery_and_opening_drill():
    gallery = next(t for t in picked("M03_manifold_block", "drill") if t["dia"] == 10)
    assert gallery["flute_len"] >= 85 + 15
    assert picked("T02_bearing_sleeve", "drill")[0]["dia"] > 30


def test_long_tools_run_slower():
    part, feats = sample("M02_bearing_block")
    plan = hand_plan(part.data, feats)
    step = next(o for o in plan["operations"] if o["type"] == "area_rough" and o["top"] - o["bottom"] == 60)

    def roughing(depth):
        step["bottom"] = step["top"] - depth
        return next(a for a in select(part.data, feats, {**plan, "operations": [step]})["assignments"])
    deep, shallow = roughing(60), roughing(20)
    assert all(deep[k] < shallow[k] for k in ("rpm", "feed", "depth_of_cut", "stepover"))


@pytest.mark.parametrize("turn", [0, 77, 180, 300])
def test_holder_room_uses_the_true_faces(turn):
    """A flat on a shaft leaves no cylinder above it: a countersink there has room, which only the solid can tell, not its data.
    The second flat, across the seam of the cylinder, makes its face one that spans less than a turn."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.gp import gp_Ax1, gp_Trsf
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from cncid.tooling import needs

    def turned_by(shape, angle):
        t = gp_Trsf()
        t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), math.radians(angle))
        return BRepBuilderAPI_Transform(shape, t).Shape()
    solid = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -100), gp_Dir(0, 0, 1)), 20, 100).Shape()
    for box, angle in ((BRepPrimAPI_MakeBox(gp_Pnt(14, -30, -64), gp_Pnt(30, 30, -47)), turn), (BRepPrimAPI_MakeBox(gp_Pnt(17, -30, -101), gp_Pnt(30, 30, 1)), turn + 100)):
        solid = BRepAlgoAPI_Cut(solid, turned_by(box.Shape(), angle)).Shape()
    walk, faces = TopExp_Explorer(solid, TopAbs_FACE), []
    while walk.More():
        faces.append(TopoDS.Face(walk.Current()))
        walk.Next()
    data = {"id": "f1", "surface": "cylinder", "area": 1, "box": [[-20, -20, -100], [20, 20, 0]], "origin": [0, 0, -100], "axis": [0, 0, 1], "radius": 20,
            "outward": True}
    real = [f for f in faces if BRepAdaptor_Surface(f).GetType() == GeomAbs_Cylinder]                 # the flats can cut it in two
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))

    def room(points):
        """Distance along the shaft from the middle of the flat to material above it."""
        return min(math.hypot(-s * p[0] + c * p[1], p[2] + 55.5) for p in points if c * p[0] + s * p[1] > 14.1)
    assert room(needs._points(data)) < 3 and room([p for f in real for p in needs._points(data, f)]) == pytest.approx(8.5, abs=0.01)


def test_hub_beside_a_hole_counts_as_a_wall():
    """Real faces and all: 2.5 mm holes 33 mm below the top of a hub, 12 mm and 16 mm from it. The usual holder has a radius of 14."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    disc, hub = (BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), r, h).Shape() for z, r, h in ((-48, 45, 15), (-34, 22.5, 34)))
    walk, real = TopExp_Explorer(BRepAlgoAPI_Fuse(disc, hub).Shape(), TopAbs_FACE), {}
    while walk.More():
        real[f"f{len(real) + 1}"] = TopoDS.Face(walk.Current())
        walk.Next()
    part = {"envelope": {"kind": "cylinder", "min": [-45, -45, -48], "max": [45, 45, 0], "radius": 45}, "faces": [
        {"id": k, "surface": "cylinder", "area": 1, "box": [[-22.5, -22.5, -33], [22.5, 22.5, 0]], "origin": [0, 0, 0], "axis": [0, 0, 1], "radius": 22.5, "outward": True}
        for k, f in real.items() if geometry_is_hub(f)]}
    assert len(part["faces"]) == 1

    class Solid:
        data, faces = {**sample("M01_mounting_plate")[0].data, **part}, real
    sticks = {}
    for x in (34.5, 38.5):
        hole = {"id": "F1", "type": "hole", "faces": ["f99"], "dia": 2.5, "depth": 7, "tip": 118, "at": [[x, 0, -33]], "dir": [0, 0, -1]}
        plan = hand_plan(Solid.data, {"features": [hole]})
        sticks[x] = select(Solid, {"contract": "features/1", "part": "x", "features": [hole], "unrecognised": []}, plan)["tools"][0]
    assert sticks[34.5]["stickout"] > 40 or sticks[34.5]["holder_dia"] / 2 < 12
    assert sticks[38.5]["stickout"] < 40


def geometry_is_hub(face):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    s = BRepAdaptor_Surface(face)
    return s.GetType() == GeomAbs_Cylinder and abs(s.Cylinder().Radius() - 22.5) < 1e-6


def test_select_hands_the_true_faces_on(monkeypatch):
    from cncid.tooling import limits
    seen, make = [], limits.Job.__init__
    monkeypatch.setattr(limits.Job, "__init__", lambda self, *a: (seen.append(a[5] if len(a) > 5 else None), make(self, *a))[1])
    part, feats = sample("M03_manifold_block")
    select(part, feats, planning.make_plan(part.data, feats))
    assert seen and all(real and set(part.faces) <= set(real) for real in seen)
