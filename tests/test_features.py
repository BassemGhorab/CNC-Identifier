"""Features stage: the 12 samples against their design truth, the hand-made examples, and parts turned round."""
import copy
import functools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "samples")]

import build as samples  # noqa: E402
import cad  # noqa: E402
from cncid import contracts as c  # noqa: E402
from cncid import features as stage  # noqa: E402
from cncid.features import contour, holes, milled, turned  # noqa: E402
from OCP.Bnd import Bnd_Box  # noqa: E402
from OCP.BRepBndLib import BRepBndLib  # noqa: E402
from OCP.BRepAdaptor import BRepAdaptor_Curve  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert, BRepBuilderAPI_Transform  # noqa: E402
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet  # noqa: E402
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus  # noqa: E402
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf  # noqa: E402
from OCP.ShapeUpgrade import ShapeUpgrade_ShapeDivideAngle, ShapeUpgrade_ShapeDivideClosed  # noqa: E402
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE  # noqa: E402
from OCP.TopoDS import TopoDS  # noqa: E402

MANIFEST = {p["id"]: p for p in json.loads((ROOT / "samples/manifest.json").read_text())["parts"]}
DOWN = (0, 0, -1)
# Faces that must go somewhere but that the manifest, which lists only the design features, does not name.
SUPPORTING = {"face", "flat_face", "od_chamfer", "id_chamfer", "od_fillet", "id_fillet"}
# M02, M03, E01 and E02 have a plain block outside; on M04 it comes on top of the rounded ears.
BLOCK_OUTSIDE = {"M02_bearing_block", "M03_manifold_block", "M04_clevis_bracket", "E01_tslot_sharp_pocket", "E02_freeform_core"}


def recognise(part):
    """The stage under test. Its safety net hides a fault in a rule from the user, never from these tests."""
    result = stage.recognise(part)
    assert not [w for w in result.get("warnings", []) if w.startswith("the rule '") or "named by two rules" in w]
    return result


def moved(shape, matrix):
    t = gp_Trsf()
    t.SetValues(*[float(v) for row in matrix for v in row])
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def make_part(ident, shape, round_part, order=None):
    """A Part as the Geometry stage hands it over; `order` renumbers the faces."""
    faces = [TopoDS.Face(f) for f in samples.explore(shape, TopAbs_FACE)]
    faces = [faces[i] for i in order] if order else faces
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    lo, hi = ([round(v, 6) + 0.0 for v in (p.X(), p.Y(), p.Z())] for p in (box.CornerMin(), box.CornerMax()))
    env = {"kind": "cylinder" if round_part else "box", "min": lo, "max": hi}
    if round_part:
        env["radius"] = max(*hi[:2], *(-v for v in lo[:2]))
    faces = {f"f{i}": f for i, f in enumerate(faces, 1)}
    return c.Part({"id": ident, "envelope": env, "faces": [{"id": i} for i in faces]}, shape, faces)


SHAPES = {}


def truth_shape(ident):
    """The sample read from its .stp and brought back into the truth frame."""
    if ident not in SHAPES:
        m = MANIFEST[ident]
        SHAPES[ident] = moved(samples.read_step(samples.HERE / m["file"]), c.frames.invert(m["file_from_truth"]))
    return SHAPES[ident]


def is_round(ident):
    return MANIFEST[ident]["process"] != "milling"


def found_in(ident, matrix=None, order=None):
    if matrix is None and order is None:
        return copy.deepcopy(plain_result(ident))
    shape = truth_shape(ident)
    return recognise(make_part(ident, moved(shape, matrix) if matrix is not None else shape, is_round(ident), order))


@functools.cache
def plain_result(ident):
    return recognise(make_part(ident, truth_shape(ident), is_round(ident)))


def close(a, b, tol=0.01):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=0)


def same_places(a, b, tol=0.01):
    return len(a) == len(b) and all(any(close(p, q, tol) for q in b) for p in a)


def matches(want, got):
    """One manifest feature against one recognised feature. An open hole may be entered from either end."""
    if want["type"] != got["type"]:
        return False
    for k in ("dia", "depth", "width", "length", "tip", "cbore_dia", "cbore_depth", "pcd", "corner_r", "neck_width", "head_width",
              "across_flats", "angle", "size", "z", "normal"):
        if k in want and not (k in got and close(want[k], got[k])):
            return False
    for k in ("count", "through", "closed", "open", "on_axis", "interrupted"):
        if k in want and want[k] != got.get(k):
            return False
    if "at" not in want:
        return "dir" not in want or close(want["dir"], got["dir"])
    ends = [(want["at"], np.array(want["dir"], float))]
    if want.get("through"):
        ends.append(([np.add(p, ends[0][1] * want["depth"]) for p in want["at"]], -ends[0][1]))
    return any(close(d, got["dir"]) and same_places(at, got["at"]) for at, d in ends)


def compare(ident):
    """(number found, missing from the result, extra in the result, unrecognised faces)"""
    result = found_in(ident)
    left, missing = list(result["features"]), []
    for want in MANIFEST[ident]["features"]:
        hit = next((g for g in left if matches(want, g)), None)
        if hit:
            left.remove(hit)
        else:
            missing.append(want)
    extra = [g for g in left if g["type"] not in SUPPORTING]
    return len(MANIFEST[ident]["features"]) - len(missing), missing, extra, result["unrecognised"]


@pytest.mark.parametrize("ident", MANIFEST)
def test_sample_against_manifest(ident):
    _, missing, extra, left = compare(ident)
    if ident in BLOCK_OUTSIDE:
        block = [g for g in extra if g["type"] == "outer_profile"]
        assert len(block) == 1 and close(block[0]["size"], [hi for hi in MANIFEST[ident]["stock"]["min_size"][:2]])
        extra.remove(block[0])
    assert not missing and not extra and not left


@pytest.mark.parametrize("ident", ["T01_motor_shaft", "M01_mounting_plate"])
def test_same_as_hand_made_example(ident):
    """Field for field, segment for segment, in the same order. The faces of a feature may be in any order."""
    want = c.load(ROOT / "examples" / ident / "features.json")
    got = found_in(ident)
    c.check_chain(c.load(ROOT / "examples" / ident / "part.json"), got)

    def equal(a, b, path):
        if isinstance(a, dict):
            assert set(a) == set(b), path
            for k in a:
                equal(sorted(a[k]) if k == "faces" else a[k], sorted(b[k]) if k == "faces" else b[k], f"{path}.{k}")
        elif isinstance(a, list):
            assert len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b)):
                equal(x, y, f"{path}[{i}]")
        elif isinstance(a, (int, float)) and not isinstance(a, bool):
            assert abs(a - b) < 1e-5, path
        else:
            assert a == b, path
    for f in got["features"]:                    # a hint the examples do not carry
        f.pop("thread_hint", None)
    equal(want, got, ident)


# ---- the same part in another pose ----

def turn_z(degrees):
    a = math.radians(degrees)
    return [[math.cos(a), -math.sin(a), 0, 0], [math.sin(a), math.cos(a), 0, 0], [0, 0, 1, 0]]


def back_to_truth(f, inverse):
    """A feature as comparable facts in the truth frame, blind to which open end of a hole counts as its mouth."""
    out = {"type": f["type"], "faces": frozenset(f["faces"])}
    out.update({k: round(f[k], 3) for k in ("dia", "depth", "width", "length", "tip", "cbore_dia", "cbore_depth", "corner_r", "angle", "across_flats",
                                            "neck_width", "head_width", "count", "pcd") if k in f})
    if "size" in f:
        out["size"] = tuple(sorted(round(v, 2) for v in f["size"]))
    if "at" in f:
        d = np.array(f["dir"], float) if "dir" in f else np.zeros(3)
        either = f.get("through") or f["type"] == "outer_profile"
        at = [c.frames.point(inverse, np.add(p, d * f["depth"] / 2 if either else 0)) for p in f["at"]]
        out["at"] = tuple(sorted(tuple(np.round(p, 2) + 0.0) for p in at))
        if "dir" in f and not either:
            out["dir"] = tuple(np.round(c.frames.vector(inverse, f["dir"]), 4) + 0.0)
    if "z" in f:
        out["z"] = tuple(sorted(round(float(c.frames.point(inverse, [0, 0, z])[2]), 3) + 0.0 for z in f["z"]))
    return out


POSES = {"end_for_end": lambda n: c.frames.flip(n), "z180": lambda n: turn_z(180), "z90": lambda n: turn_z(90),
         "flip_and_z37": lambda n: c.frames.compose(turn_z(37), c.frames.flip(n))}


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("ident", MANIFEST)
def test_pose_does_not_matter(ident, pose):
    if pose == "flip_and_z37" and not is_round(ident):
        pytest.skip("a block is always square to X and Y in the PART frame")
    box = make_part(ident, truth_shape(ident), False).data["envelope"]
    m = np.array(POSES[pose](-box["min"][2]), float)
    plain, turned = found_in(ident), found_in(ident, m)
    assert turned["unrecognised"] == []
    keys = lambda r, inv: sorted((repr(sorted((k, sorted(v) if k == "faces" else v) for k, v in back_to_truth(f, inv).items())) for f in r["features"]))
    assert keys(turned, c.frames.invert(m)) == keys(plain, c.frames.IDENTITY)
    if "turned_profile" in plain:
        for side in ("outer", "inner"):
            a, b = plain["turned_profile"][side], turned["turned_profile"][side]
            if pose.startswith("z"):
                assert len(a) == len(b) and (not a or np.allclose([s["to"] for s in a], [s["to"] for s in b], atol=1e-5))
            else:                                # walked from the other end; seen from +Y a flipped arc keeps its sense when reversed
                back = [[s["to"][0], box["min"][2] - s["to"][1]] for s in b[::-1]]
                assert not a and not b or np.allclose(back, [s["from"] for s in a], atol=1e-5)
                assert [s.get("ccw") for s in b[::-1]] == [s.get("ccw") for s in a]


def test_face_order_does_not_matter():
    for ident in ("T01_motor_shaft", "M01_mounting_plate", "M04_clevis_bracket", "X01_flanged_shaft"):
        n = MANIFEST[ident]["faces"]
        order = list(range(n))[::-1]
        plain, other = found_in(ident), found_in(ident, order=order)
        renamed = lambda f: sorted(f"f{order[int(i[1:]) - 1] + 1}" for i in f["faces"])
        assert sorted((f["type"], sorted(f["faces"])) for f in plain["features"]) == sorted((f["type"], renamed(f)) for f in other["features"])


# ---- contours and profiles ----

def test_profiles_are_chained_and_named():
    for ident in filter(is_round, MANIFEST):
        r = found_in(ident)
        ids = {f["id"]: f for f in r["features"]}
        for side, path in r["turned_profile"].items():
            assert all(a["to"] == b["from"] for a, b in zip(path, path[1:]))
            assert all(ids[s["feature"]]["type"].startswith(("od_", "face") if side == "outer" else ("id_", "bore")) for s in path)
        outer, inner = r["turned_profile"]["outer"], r["turned_profile"]["inner"]
        bored = any(f["type"] == "bore" for f in r["features"])
        assert bool(inner) == bored and (outer[0]["from"][0] > 0) == bored
        if bored:                                # through on all samples: both runs share their ends
            assert (outer[0]["from"], outer[-1]["to"]) == (inner[0]["from"], inner[-1]["to"])


def test_envelope_ignores_milling():
    """The hexagon and the 45 degree face must not show in the half-section that the lathe turns."""
    points = lambda ident: [s["to"] for s in found_in(ident)["turned_profile"]["outer"]]
    assert [15, -20] in points("X02_hex_fitting") and [15, -34] in points("X02_hex_fitting")
    assert points("X03_nozzle_flange")[:3] == [[77, 0], [78, -1], [78, -39]]


def test_contours_are_counter_clockwise_at_the_mouth():
    n = 0
    for ident in MANIFEST:
        for f in found_in(ident)["features"]:
            if not f.get("contour", {}).get("closed"):
                continue
            n += 1
            segs, up = f["contour"]["segments"], -np.array(f["dir"])
            assert all(a["to"] == b["from"] for a, b in zip(segs, segs[1:] + segs[:1]))
            p = np.array([s["from"] for s in segs])
            assert np.cross(p - p[0], np.roll(p, -1, 0) - p[0]).sum(0) @ up > 0
            assert np.allclose((p - f["at"][0]) @ up, 0, atol=1e-5)
            for s in segs:
                if s["kind"] == "arc":           # here all arcs are outside corners, so they turn with the contour
                    r = np.array(s["from"]) - s["centre"], np.array(s["to"]) - s["centre"]
                    assert s["ccw"] and abs(np.linalg.norm(r[0]) - np.linalg.norm(r[1])) < 1e-5
    assert n >= 9


# ---- shapes the samples do not have ----

def block(*cuts, r=0):
    return cad.cut(cad.box(-50, 50, -30, 30, -20, 0, r=r), *cuts) if cuts else cad.box(-50, 50, -30, 30, -20, 0, r=r)


def look(shape, round_part=False):
    r = recognise(make_part("own", cad.clean(shape), round_part))
    return r, [f for f in r["features"] if f["type"] not in ("face", "flat_face", "outer_profile", "od_chamfer")]


def test_counterbore_from_both_sides_and_double_step():
    r, (small, wide) = look(block(cad.drill(6, (0, 0, 0), DOWN, 21), cad.drill(12, (0, 0, 0), DOWN, 5), cad.drill(14, (0, 0, -20), (0, 0, 1), 4)))
    small, wide = (small, wide) if small["dia"] == 6 else (wide, small)
    # entered from the wider end, which is the back; the 12 mm one is then cut from the front
    assert (small["cbore_dia"], small["cbore_depth"], small["depth"], small["through"], small["dir"]) == (14, 4, 15, True, [0, 0, 1])
    assert (wide["dia"], wide["depth"], wide["dir"], wide["through"]) == (12, 5, [0, 0, -1], False)
    r, (big, small) = look(block(cad.drill(5, (0, 0, 0), DOWN, 21), cad.drill(12, (0, 0, 0), DOWN, 8), cad.drill(20, (0, 0, 0), DOWN, 4)))
    assert (big["dia"], big["depth"], small["cbore_dia"], small["cbore_depth"], small["parent"]) == (20, 4, 12, 8, big["id"])
    assert small["thread_hint"] == "M6 tap drill" and not r["unrecognised"]


def test_pockets_open_through_and_with_island():
    _, (p,) = look(block(cad.box(-30, 60, -20, 20, -10, 1, r=6)))
    assert (p["type"], p["open"], p["corner_r"], p["size"], len(p["contour"]["segments"])) == ("pocket", True, 6, [80, 40], 5)
    _, (p,) = look(block(cad.box(-30, 30, -20, 20, -21, 1, r=6)))
    assert (p["type"], p["through"], p["depth"]) == ("pocket", True, 20)
    _, (p,) = look(block(cad.cut(cad.box(-30, 30, -20, 20, -10, 1, r=6), cad.box(-8, 8, -5, 5, -11, 2, r=3))))
    assert len(p["contour"]["islands"]) == 1 and p["corner_r"] == 6
    _, (p,) = look(block(cad.box(-30, -10, -10, 10, -5, 1, r=3), cad.box(10, 30, -10, 10, -5, 1, r=3)))
    assert p["count"] == 2 and p["at"] == [[-20, 0, 0], [20, 0, 0]] and len(p["info"]["contours"]) == 2


def test_slot_from_the_side_and_boss():
    _, (s,) = look(block(cad.box(-60, 60, -31, -20, -14, -6)))
    assert (s["type"], s["width"], s["depth"], s["dir"], s["at"]) == ("slot", 8, 10, [0, 1, 0], [[0, -30, -10]])
    r, (b,) = look(cad.fuse(cad.box(-50, 50, -30, 30, -20, -10), cad.drill(20, (0, 0, -0.5), DOWN, 10)))
    assert (b["type"], b["dia"], b["depth"]) == ("boss", 20, 10) and not r["unrecognised"]


def test_blind_bore_then_drilled_centre():
    body = cad.turned([(0, -20), (10, -20), (10, 0), (20, 0, "c", 1), (20, -50), (0, -50)])
    r, (_, bore, hole) = look(cad.cut(body, cad.drill(6, (0, 0, -20), DOWN, 15, tip=118)), True)
    assert (bore["type"], bore["dia"], bore["z"], bore["through"]) == ("bore", 20, [0, -20], False)
    assert (hole["dia"], hole["on_axis"], hole["at"], hole["depth"]) == (6, True, [[0, 0, -20]], 15)
    assert [s["to"] for s in r["turned_profile"]["inner"]] == [[10, -20], [0, -20]]


def test_grooves_necks_and_undercuts():
    turned = lambda *p: look(cad.turned([(0, 0), *p, (20, -50), (0, -50)]), True)
    r, f = turned((10, 0), (10, -28), (9, -28), (9, -30), (20, -30))
    assert [x["type"] for x in f] == ["od_step", "od_step", "od_groove"] and f[0]["z"] == [0, -30] and f[2]["parent"] == f[0]["id"]
    r, f = turned((20, 0), (20, -10), (15, -10), (15, -25), (14.3, -25), (14.3, -26.6), (15, -26.6), (15, -40), (20, -40))
    assert [(x["type"], x["dia"]) for x in f] == [("od_step", 40), ("od_groove", 30), ("od_groove", 28.6)]
    assert f[1]["z"] == [-10, -40] and f[2]["width"] == 1.6 and f[2]["parent"] == f[1]["id"]
    _, f = turned((20, 0), (20, -10, "c", 0.5), (15, -10, "r", 1), (15, -20, "r", 1), (20, -20))
    assert (f[1]["dia"], f[1]["width"], f[1]["floor_r"], len(f[1]["faces"])) == (30, 10, 1, 5)
    _, f = turned((20, 0), (20, -10), (15, -15), (20, -20))
    assert [(x["type"], x["dia"]) for x in f] == [("od_step", 40), ("od_groove", 30)]


def test_milled_cuts_do_not_pass_as_turned():
    disc = cad.turned([(0, 0), (40, 0), (40, -20), (0, -20)])
    ring = cad.cut(cad.drill(60, (0, 0, 0), DOWN, 5), cad.drill(40, (0, 0, 1), DOWN, 9), cad.box(-60, 0, -60, 60, -9, 9))
    r, f = look(cad.cut(disc, ring), True)
    assert [x["type"] for x in f] == ["od_step", "pocket"] and r["turned_profile"]["inner"] == [] and f[1]["corner_r"] == 0
    shaft = cad.turned([(0, 0), (20, 0), (20, -50), (0, -50)])
    _, f = look(cad.cut(shaft, cad.box(15, 30, -4, 4, -30, 1)), True)
    assert (f[1]["type"], f[1]["open"], f[1]["depth"], f[1]["length"], f[1]["dir"]) == ("keyway", True, 5, 30, [-1, 0, 0])


def test_what_no_rule_explains_is_said_so():
    """A dovetail slot: its tilted walls have no rule, so neither they nor its floor may get a name."""
    tail = cad.prism([(-8, 1), (-8, 0), (-14, -10), (14, -10), (8, 0), (8, 1)], (0, 60, 0), (1, 0, 0), (0, -1, 0), 120)
    r, f = look(block(tail))
    assert not f and len(r["unrecognised"]) == 3 and "not recognised" in r["warnings"][0]


# ---- edges, bosses, holes and shafts as they come in real parts ----

def edges(shape, size, wanted, tool=BRepFilletAPI_MakeFillet):
    """Round or chamfer every edge whose points all satisfy `wanted(x, y, z)`."""
    shape = cad.clean(shape)
    make = tool(shape)
    for e in samples.explore(shape, TopAbs_EDGE):
        e = TopoDS.Edge(e)
        curve = BRepAdaptor_Curve(e)
        a, b = curve.FirstParameter(), curve.LastParameter()
        if all(wanted(p.X(), p.Y(), p.Z()) for p in (curve.Value(a), curve.Value((a + b) / 2), curve.Value(b))):
            make.Add(size, e)
    make.Build()
    return make.Shape()


def at_z(z):
    return lambda *p: abs(p[2] - z) < 1e-6


def only(shape, round_part=False):
    r, f = look(shape, round_part)
    assert not r["unrecognised"]
    return r, f


def cone(at, r0, r1, h, direction=DOWN):
    return BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*at), gp_Dir(*direction)), r0, r1, h).Shape()


@pytest.mark.parametrize("corner, sides", [(0, 4), (8, 8)])
def test_broken_edges_follow_the_sharp_edge(corner, sides):
    body = block(r=corner)
    for tool, kind in ((BRepFilletAPI_MakeChamfer, "chamfer"), (BRepFilletAPI_MakeFillet, "fillet")):
        r, (f,) = only(edges(body, 2, at_z(0), tool))
        assert (f["type"], f["depth"], f["at"], f["info"]["material"]) == (kind, 2, [[0, 0, 0]], "left")
        assert f["contour"]["closed"] and len(f["contour"]["segments"]) == sides
        assert (f["width"], f["angle"]) == (2, 45) if kind == "chamfer" else f["corner_r"] == 2
        outline = next(x for x in r["features"] if x["type"] == "outer_profile")
        front = next(x for x in r["features"] if x["type"] == "flat_face")
        assert front["size"] == [100, 60] and (outline["depth"], outline["at"]) == (20, [[0, 0, 0]])    # as if still sharp
    _, f = only(edges(body, 2, lambda *p: True))
    assert [x["type"] for x in f] == ["fillet"] * 2 and all(x["contour"]["closed"] for x in f)


def test_single_edges_and_pocket_rims():
    _, (f,) = only(edges(block(), 2, lambda x, y, z: z > -1e-6 and abs(x) > 49.9, BRepFilletAPI_MakeChamfer))
    assert (f["count"], f["at"], f["contour"]["closed"]) == (2, [[-50, 0, 0], [50, 0, 0]], False)
    rim = lambda x, y, z: z > -1e-6 and abs(x) < 31 and abs(y) < 21
    _, (p, f) = only(edges(block(cad.box(-30, 30, -20, 20, -10, 1, r=6)), 1, rim, BRepFilletAPI_MakeChamfer))
    assert (p["depth"], p["size"]) == (10, [60, 40]) and (f["type"], f["info"]["material"]) == ("chamfer", "right")


def test_floor_radii():
    floor = lambda x, y, z: abs(z + 8) < 1e-6 and x < 49 and abs(y) < 29
    _, (p,) = only(edges(block(cad.box(-30, 30, -20, 20, -8, 1, r=6)), 2, floor))
    assert (p["type"], p["floor_r"], p["corner_r"], p["depth"]) == ("pocket", 2, 6, 8)
    _, (p,) = only(edges(block(cad.box(-20, 60, -20, 20, -8, 1, r=6)), 2, floor))
    assert (p["type"], p["open"], p["floor_r"], p["corner_r"]) == ("pocket", True, 2, 6)
    _, (p,) = only(edges(block(cad.box(20, 60, -31, 31, -8, 1)), 2, lambda x, y, z: abs(z + 8) < 1e-6 and x < 21))
    assert (p["type"], p["floor_r"], p["size"], p["depth"]) == ("step", 2, [30, 60], 8)


def test_one_foot_rounded_and_the_other_sharp():
    """floor_r is what the last cutter may have; sharp_foot says that a square one has to come as well."""
    ring = lambda *foot: cad.turned([(0, 0), (12, 0), (12, -8, *foot[0]), (30, -8, *foot[1]), (30, 0), (40, 0), (40, -20), (0, -20)])
    for feet, r, sharp in (((("r", 0.4), ()), 0.4, True), (((), ("r", 0.8)), 0.8, True), ((("r", 0.4), ("r", 0.8)), 0.4, None), (((), ()), 0, None)):
        _, (_, p) = only(ring(*feet), True)
        assert (p["type"], p["floor_r"], p.get("info", {}).get("sharp_foot")) == ("pocket", r, sharp)
    left = lambda x, y, z: abs(z + 8) < 1e-6 and abs(x + 10) < 1e-6
    _, (s,) = only(edges(block(cad.box(-10, 10, -31, 31, -8, 1)), 2, left))
    assert (s["type"], s["floor_r"], s["info"]) == ("slot", 2, {"sharp_foot": True})
    back = lambda x, y, z: abs(z + 8) < 1e-6 and abs(y - 20) < 1e-6
    _, (p,) = only(edges(block(cad.box(-30, 60, -20, 20, -8, 1)), 2, back))
    assert (p["type"], p["open"], p["floor_r"], p["info"]["sharp_foot"]) == ("pocket", True, 2, True)


def test_outline_below_steps_with_holes_in_the_side():
    """The widest outline lies where the side holes are, and only just above and below them is a section whole."""
    body = cad.cut(cad.box(-50, 50, -30, 30, -20, 0), cad.box(-60, -20, -40, 40, -6, 1), cad.box(-60, 60, 20, 40, -9, 1))
    r, f = only(cad.cut(body, cad.drill(5, (51, 0, -14), (-1, 0, 0), 20), cad.drill(5, (0, -31, -14), (0, 1, 0), 12)))
    (out,) = [x for x in r["features"] if x["type"] == "outer_profile"]
    assert out["size"] == [100, 60] and out["info"]["levels"] == [-9, -20] and len(out["faces"]) == 4


def test_ring_recess_round_a_hub_with_a_centre_hole():
    """The axis is open where the ring is, but the hub stands between them: the ring is a pocket, not a wider bore."""
    body = [(0, 0), (14, 0), (14, -15), (47, -15), (47, -12), (70, -12), (70, -37), (23, -37), (23, -32), (9, -32), (9, -20), (0, -20)]
    drilled = cad.cut(cad.turned(body), cad.drill(14, (0, 0, -20), (0, 0, 1), 12, tip=118))
    rounded = edges(drilled, 0.5, lambda x, y, z: abs(z + 20) < 1e-6 and math.hypot(x, y) < 7.1)
    for shape in (drilled, rounded):
        r, f = only(shape, True)
        ring = next(x for x in f if x["type"] == "pocket")
        assert (ring["size"], ring["depth"], ring["dir"], len(ring["contour"]["islands"])) == ([94, 94], 3, [0, 0, -1], 1)
        assert not any(x["type"] == "id_groove" for x in f) and {x["dia"] for x in f if x["type"] == "bore"} == {18, 46}
        inner = r["turned_profile"]["inner"]
        assert min(s["to"][1] for s in inner) == -37 and max(s["from"][1] for s in inner) >= -20 and inner[0]["from"][0] == 0
        assert all(s["from"][1] <= -19.5 for s in inner)


def test_keyway_that_breaks_into_a_bore():
    """Its round end stands only in the thin wall outside the bore, and yet it is one cut from the side."""
    body = cad.turned([(0, 0), (40, 0), (40, -111), (35, -111), (35, -61), (0, -61)])
    key = lambda low: cad.prism([p + ("r", 11) for p in ((low, -11), (-34.5, -11), (-34.5, 11), (low, 11))], (31, 0, 0), (0, 0, 1), (1, 0, 0), 20)
    r, f = only(cad.cut(body, key(-104.5)), True)
    k = next(x for x in f if x["type"] == "keyway")
    assert (k["closed"], k["width"], k["length"], k["depth"], k["at"], k["dir"]) == (True, 22, 70, 9, [[40, 0, -69.5]], [-1, 0, 0])
    assert k["info"] == {"open_floor": True} and len(k["faces"]) == 5 and "warnings" not in r
    # a bore across the middle of a pocket leaves its floor in two pieces
    r, (p, _) = only(block(cad.box(-30, 30, -10, 10, -8, 1, r=4), cad.drill(24, (0, -31, -14), (0, 1, 0), 62)))
    p = next(x for x in r["features"] if x["type"] == "pocket")
    assert (p["closed"], p["size"], p["depth"], p["info"]) == (True, [60, 20], 8, {"open_floor": True})


@pytest.mark.parametrize("noise", [0, 2e-14, -2e-14, 1e-6])
def test_outline_stays_in_the_envelope_when_the_sides_are_round(noise):
    """Two bars lying one on the other: only the ends are upright, and numerical noise must not make four sides of them."""
    bars = cad.fuse(cad.drill(40, (-22, 0, -30), (1, 0, 0), 44.5), cad.drill(36, (-22, 0, -18), (1, 0, 0), 44.5))
    r, _ = look(moved(bars, [[1, noise, 0, 1e3 * noise], [-noise, 1, 0, 0], [0, 0, 1, 0]]))
    out = next(x for x in r["features"] if x["type"] == "outer_profile" and x["dir"] == [0, 0, -1])
    assert close(out["size"], [45, 40], 0.001) and close(out["at"], [[0, 0, 0]], 0.001) and out["contour"]["closed"] and "warnings" not in r


def test_recess_whose_floor_is_one_long_arc():
    """The arc is the floor of the recess, not a second groove in it. Between cylinders of its own size it is one."""
    waist = lambda z, half, at: cad.cut(BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1)), at + math.sqrt(45 ** 2 - half ** 2), 45).Shape(),
                                        cad.box(-120, 120, -120, 120, z + half, 99), cad.box(-120, 120, -120, 120, -99, z - half))
    body = cad.turned([(0, 0), (18, 0), (18, -20), (14, -20), (14, -54), (22, -54), (22, -70), (0, -70)])
    r, f = only(cad.cut(body, waist(-37, 17, 14)), True)
    (g,) = [x for x in f if x["type"] == "od_groove"]
    assert g["z"] == [-20, -54] and close(g["dia"], 2 * (14 - 45 + math.sqrt(45 ** 2 - 17 ** 2)))
    r, f = only(cad.cut(body, waist(-37, 8, 14)), True)
    wide, arc = [x for x in f if x["type"] == "od_groove"]
    assert (wide["dia"], wide["width"], arc["width"], arc["parent"]) == (28, 34, 16, wide["id"])


def test_v_groove_beside_chamfers_is_measured_at_the_groove():
    """The chamfers run the length of the part; how far they reach says nothing about the height of the groove's walls."""
    vee = cad.prism([(-8, 0), (0, -8), (8, 0)], (0, 31, 0), (1, 0, 0), (0, -1, 0), 62)
    body = edges(block(), 3, lambda x, y, z: z > -1e-6 and abs(x) > 49.9, BRepFilletAPI_MakeChamfer)
    long = edges(body, 3, lambda x, y, z: z > -1e-6 and y < -29.9, BRepFilletAPI_MakeChamfer)
    r, _ = look(cad.cut(long, vee))
    v = next(x for x in r["features"] if x["type"] == "step")
    assert close(v["depth"], 8 * math.sqrt(2)) and close(v["at"], [[4, 0, 4]]) or close(v["at"], [[-4, 0, 4]])


def test_chamber_behind_a_hole_is_not_drilled_from_nowhere():
    """A wider space at the end of a hole that nothing opens to the outside: no straight tool gets there."""
    chamber = cad.cut(cad.box(-20, 20, -20, 20, -40, 0), cad.drill(8, (0, 0, 0), DOWN, 20), cad.drill(14, (0, 0, -20), DOWN, 0.5), cad.turned([(0, -20), (7, -20), (7, -27), (0, -27)]))
    r, f = look(chamber)
    assert [(x["type"], x["dia"]) for x in f if x["type"] in ("hole", "id_groove")] == [("id_groove", 14), ("hole", 8)] and not r["unrecognised"]


def test_bores_that_open_in_the_hub_of_a_recess():
    """The hubs end below the rims: the recess is milled, and the bore opens in a face that is not the end of the part."""
    hub = [(8, -45, "c", 0.5), (8, -28), (4.5, -28), (4.5, -19), (8, -19), (8, -2)]
    spool = cad.turned([(26, 0), (30, 0), (30, -5), (15, -5), (15, -42), (30, -42), (30, -47), (26, -47), (26, -44), (12, -44), (12, -45), *hub, (12, -2),
                        (12, -3), (26, -3)])
    for shape in (cad.clean(spool), halves(cad.clean(spool))):
        r = recognise(make_part("own", shape, True))
        assert [(x["dia"], x["z"], x["through"]) for x in r["features"] if x["type"] == "bore"] == \
            [(16, [-2, -19], False), (9, [-19, -28], True), (16, [-28, -45], False)]
        assert [x["z"] for x in r["features"] if x["type"] == "id_chamfer"] == [[-44.5, -45]] and not r["unrecognised"]
        assert (r["turned_profile"]["inner"][0]["from"], r["turned_profile"]["inner"][-1]["to"]) == ([8, -2], [8.5, -45])
        assert sum(x["type"] == "pocket" for x in r["features"]) == 2 and not any(x["type"] == "id_groove" for x in r["features"])


def test_what_counts_as_a_bore_beside_a_recess():
    """A ball that closes on the axis is turned; a shallow recess with a floor across the axis stays with the mill."""
    ring = lambda *hub: [(0, -30), (20, -30), (20, 0), (15, 0), (15, -4), (12, -4), (12, -1), *hub]
    socket = cad.cut(cad.turned(ring((0, -1))), cad.drill(18, (0, 0, 0), DOWN, 3), BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, -3), 9).Shape())
    r, f = only(socket, True)
    assert [(x["type"], x["z"]) for x in f if x["type"] in ("bore", "id_fillet")] == [("bore", [-1, -12]), ("id_fillet", [-3, -12])]
    for wall in ([(9, -1), (9, -3), (0, -3)], [(9, -1), (8, -3), (0, -3)]):              # upright, and as a cone of 63 degrees
        r, f = only(cad.turned(ring(*wall)), True)
        assert not any(x["type"].startswith(("bore", "id_")) for x in f) and r["turned_profile"]["inner"] == []


def test_hole_on_the_axis_between_two_square_pockets():
    """No other rule wants its wall: the pockets are milled, and nothing is bored from either end."""
    disc = cad.turned([(0, 0), (30, 0), (30, -40), (0, -40)])
    r, f = only(cad.cut(disc, cad.box(-10, 10, -10, 10, -12, 1, r=2), cad.box(-10, 10, -10, 10, -41, -28, r=2), cad.drill(9, (0, 0, -5), DOWN, 30)), True)
    h = next(x for x in f if x["type"] == "hole")
    assert (h["dia"], h["through"], h["on_axis"], h["at"], h["depth"], h["dir"]) == (9, True, True, [[0, 0, -12]], 16, [0, 0, -1])
    assert {x["type"] for x in f} == {"od_step", "pocket", "hole"}


def test_drilled_hole_laid_open_by_a_slot():
    """Less than half of its wall is left, but the tip tells how it was made."""
    r, f = only(block(cad.box(-60, 60, -6, 6, -8, 1), cad.drill(5, (51, 0, -8.6), (-1, 0, 0), 21, tip=118)))
    hole = next(x for x in f if x["type"] == "hole")
    assert (hole["dia"], hole["through"], hole["tip"], hole["interrupted"], hole["dir"]) == (5, False, 118, True, [-1, 0, 0])


def test_long_hole_that_a_pocket_cuts_open():
    hole = cad.prism([p + ("r", 6) for p in ((-16, -26), (-4, -26), (-4, 24), (-16, 24))], (0, 0, -21), (1, 0, 0), (0, 0, 1), 22)
    r, f = only(block(hole, cad.box(-22, 25, -4, 31, -8, 1, r=2)))
    slot = next(x for x in f if x["type"] == "slot")
    assert (slot["through"], slot["width"], slot["length"], slot["depth"]) == (True, 12, 50, 20) and "warnings" not in r


def test_countersinks_and_floors_with_holes():
    six, wide = cad.drill(6, (0, 0, 0), DOWN, 21), cad.drill(14, (0, 0, 0), DOWN, 5)
    pick = lambda f, *k: tuple(f.get(x) for x in k)
    _, (h,) = only(block(six, cone((0, 0, 0), 6, 3, 3), cone((0, 0, -20), 5, 3, 2, (0, 0, 1))))
    assert pick(h, "dia", "depth", "csink_dia", "csink_angle") == (6, 20, 12, 90)
    assert h["info"]["back"] == {"csink_dia": 10, "csink_angle": 90, "at": [[0, 0, -20]], "dir": [0, 0, 1]}
    _, (h,) = only(block(six, wide, cone((0, 0, -5), 5, 3, 2)))
    assert pick(h, "cbore_dia", "cbore_depth", "csink_dia") == (14, 5, 10)
    _, (h,) = only(block(six, wide, cone((0, 0, 0), 8, 7, 1)))
    assert pick(h, "cbore_dia", "cbore_depth", "csink_dia") == (14, 5, 16)
    # one at the mouth, one on the floor of the counterbore, and one where the hole comes out in a blind hole from behind
    _, f = only(block(six, wide, cone((0, 0, 0), 8, 7, 1), cone((0, 0, -5), 4, 3, 1), cad.drill(12, (0, 0, -20), (0, 0, 1), 6), cone((0, 0, -14), 3.5, 3, 0.5, (0, 0, 1))))
    h, far = (next(x for x in f if x["dia"] == k) for k in (6, 12))
    assert pick(h, "cbore_dia", "csink_dia", "depth") == (14, 16, 14) and len(far["faces"]) == 2 and "info" not in far
    assert h["info"]["sinks"] == [{"at": [[0, 0, -5]], "dir": [0, 0, -1], "csink_dia": 8, "csink_angle": 90, "dia": 6},
                                  {"at": [[0, 0, -14]], "dir": [0, 0, 1], "csink_dia": 7, "csink_angle": 90, "dia": 6}]
    # an edge on the floor of the upper of three steps belongs to the step below it
    _, f = only(block(cad.drill(5, (0, 0, 0), DOWN, 21), cad.drill(12, (0, 0, 0), DOWN, 8), cad.drill(20, (0, 0, 0), DOWN, 4), cone((0, 0, -4), 6.5, 6, 0.5)))
    h = next(x for x in f if x["dia"] == 5)
    assert "csink_dia" not in h and [(k["at"], k["csink_dia"], k["dia"]) for k in h["info"]["sinks"]] == [([[0, 0, -4]], 13, 12)]
    ring = [cad.drill(5, (*xy, 0), DOWN, 21) for xy in ((12, 0), (0, 12), (-12, 0), (0, -12))]
    _, (big, bolts) = only(block(cad.drill(40, (0, 0, 0), DOWN, 8), *ring))
    assert pick(big, "dia", "depth", "through") == (40, 8, False) and pick(bolts, "count", "pcd", "depth") == (4, 24, 12)


def test_holes_on_steps_and_across_slots():
    _, f = only(block(cad.box(20, 60, -31, 31, -8, 1), cad.drill(6, (35, 0, 0), DOWN, 21)))
    assert (f[1]["depth"], f[1]["at"]) == (12, [[35, 0, -8]])
    _, (slot, hole) = only(block(cad.box(-6, 6, -31, 31, -8, 1), cad.drill(5, (-60, 0, -4), (1, 0, 0), 200)))
    assert (slot["type"], hole["depth"], hole["interrupted"]) == ("slot", 100, True)
    clamp = cad.cut(cad.box(-40, 40, -15, 15, -50, 0), cad.drill(30, (0, -15, -25), (0, 1, 0), 31), cad.box(0, 41, -16, 16, -27, -23))
    _, (slit, bore) = only(clamp)
    assert (slit["type"], slit["width"], slit["through"], bore["dia"], bore["interrupted"]) == ("slot", 4, True, 30, True)


def test_slots_windows_and_channels():
    _, (s,) = only(block(cad.slot(0, 0, 40, 10, 0, 21)))
    assert (s["type"], s["through"], s["width"], s["length"]) == ("slot", True, 10, 40)
    _, (s,) = only(block(cad.box(0, 60, -5, 5, -8, 1), cad.drill(10, (0, 0, 0), DOWN, 8)))
    assert (s["type"], s["open"], s["width"], s["length"], s["corner_r"]) == ("slot", True, 10, 55, 5)
    _, f = only(block(cad.box(-5, 5, -31, 31, -8, 1), cad.box(-60, 60, -5, 5, -8, 1)))
    assert sorted((x["type"], x["length"]) for x in f) == [("slot", 60), ("slot", 100)]
    _, (p,) = only(block(cad.box(-10, 10, -31, 10, -8, 1), cad.box(-10, 60, -10, 10, -8, 1)))
    assert (p["type"], p["open"], len(p["info"]["runs"])) == ("pocket", True, 2)
    _, f = only(block(cad.box(-30, 30, -20, 20, -5, 1, r=6), cad.box(-15, 15, -10, 10, -22, 1, r=4)))
    assert {(x["depth"], x.get("through")) for x in f} == {(5, None), (15, True)}


def test_rib_with_a_sloping_top_between_two_pockets():
    """The rib meets the floor with its slope, and the floor runs on past the ends of its walls."""
    angle = cad.fuse(cad.box(-50, 50, -35, 35, -52, -40), cad.box(-50, -36, -35, 35, -41, 0))
    rib = cad.prism([(-37, 0), (-36, 0), (40, -40), (40, -41), (-37, -41)], (0, 5, 0), (1, 0, 0), (0, -1, 0), 10)
    for r in (0, 6):
        body = cad.clean(cad.fuse(angle, rib))
        if r:
            body = edges(body, r, lambda x, y, z: abs(x + 36) < 1e-6 and abs(abs(y) - 5) < 1e-6)
        _, f = only(body)
        assert [x["type"] for x in f] == ["pocket", "angled_face"] and len(f[0]["info"]["runs"]) == 2
        assert (f[0]["corner_r"], f[0]["depth"], f[0]["at"][0][2]) == (r, 40, 0) and close(f[1]["angle"], math.degrees(math.atan2(40, 76)))


def test_pads_and_bosses():
    base = cad.box(-50, 50, -30, 30, -20, -10)
    _, (pad,) = only(cad.fuse(base, cad.box(-20, 20, -10, 10, -11, 0, r=4)))
    assert (pad["type"], pad["size"], pad["corner_r"], pad["depth"]) == ("boss", [40, 20], 4, 10)
    stud = edges(cad.fuse(base, cad.drill(16, (0, 0, -0.5), DOWN, 10)), 1, lambda x, y, z: abs(z + 10) < 1e-6 and math.hypot(x, y) < 9)
    _, (boss, edge) = only(edges(stud, 1, at_z(0), BRepFilletAPI_MakeChamfer))
    assert (boss["dia"], boss["floor_r"], boss["depth"], edge["type"]) == (16, 1, 10, "chamfer")
    # a pin beside the axis of a round part: the bar is turned over the top of the pin, never through it
    r, f = only(cad.fuse(cad.turned([(0, -10), (40, -10), (40, -30), (0, -30)]), cad.drill(12, (20, 0, -0.5), DOWN, 12)), True)
    assert [x["type"] for x in f] == ["od_step", "boss"] and r["turned_profile"]["outer"][0]["to"] == [40, 0]


BAR = [(0, 0), (20, 0, "c", 1), (20, -50, "c", 1), (0, -50)]


def test_cuts_in_shafts():
    shaft = cad.turned(BAR)
    outside = lambda s, z: cad.cut(cad.box(-60, 60, -60, 60, z, 1), cad.box(-s, s, -s, s, z - 1, 2))
    _, (_, s) = only(cad.cut(shaft, cad.box(-30, 30, -2, 2, -15, 1)), True)
    assert (s["type"], s["width"], s["depth"], s["dir"]) == ("slot", 4, 15, [0, 0, -1])
    _, (step, flat) = only(cad.cut(shaft, cad.box(15, 30, -30, 30, -60, 1)), True)
    assert (flat["type"], flat["count"], flat["depth"], flat["z"], step["interrupted"]) == ("flat", 1, 5, [0, -50], True)
    for half, dia in ((16, 40), (12, 24 * math.sqrt(2))):        # with and without anything of the round left between the flats
        r, f = only(cad.cut(shaft, outside(half, -20)), True)
        assert (f[-1]["type"], f[-1]["count"], f[-1]["across_flats"]) == ("flat", 4, 2 * half) and close(f[0]["dia"], dia)
        assert r["turned_profile"]["outer"][-1]["to"] == [0, -50]


def test_centre_holes_tapers_and_bores_from_both_sides():
    h = 1.775 / math.tan(math.radians(30))
    centre = lambda z, d: (cone((0, 0, z), 3.35, 1.575, h, (0, 0, d)), cad.drill(3.15, (0, 0, z), (0, 0, d), 5, tip=118))
    r, (_, *both) = only(cad.cut(cad.turned(BAR), *centre(0, -1), *centre(-50, 1)), True)
    assert [(x["on_axis"], x["csink_dia"], x["csink_angle"], x["dir"]) for x in both] == [(True, 6.7, 60, [0, 0, -1]), (True, 6.7, 60, [0, 0, 1])]
    assert r["turned_profile"]["inner"] == []
    r, f = only(cad.turned([(15, 0), (30, 0), (30, -50), (18, -50), (18, -38), (8, -38), (8, -20), (10, -20)]), True)
    assert [(x["type"], x["dia"], x.get("through")) for x in f[1:]] == [("bore", 16, True), ("bore", 36, False), ("id_taper", 30, None)]
    assert [s["to"] for s in r["turned_profile"]["inner"]] == [[10, -20], [8, -20], [8, -38], [18, -38], [18, -50]]


def test_long_flat_roundings_of_a_handle_are_turned():
    """An arc whose centre lies beyond the axis has no name as a torus in any file, and always comes as a free surface."""
    r, f = only(cad.turned([(0, 0), (12, 0, "r", 9), (12, -25, "r", 20), (8, -45, "r", 20), (14, -70, "r", 20), (14, -95), (0, -95)]), True)
    assert {x["type"] for x in f} == {"od_step", "od_taper", "od_groove", "od_fillet"} and not any("info" in x and "bridged" in x["info"] for x in f)
    arcs = [s for s in r["turned_profile"]["outer"] if s["kind"] == "arc"]
    assert [round(math.dist(s["from"], s["centre"]), 4) for s in arcs] == [9, 20, 20, 20] and [s["centre"][0] < 0 for s in arcs] == [False, True, False, True]
    assert [s["ccw"] for s in arcs] == [True, True, False, True]


def test_ring_grooves_in_faces_are_milled_and_the_profile_passes_over():
    r, f = only(cad.turned([(0, 0), (10, 0), (10, -20), (20, -20), (20, -25), (25, -25), (25, -20), (40, -20), (40, -50), (0, -50)]), True)
    assert (f[2]["type"], f[2]["depth"], len(f[2]["contour"]["islands"])) == ("pocket", 5, 1)
    assert [s["to"] for s in r["turned_profile"]["outer"]] == [[10, 0], [10, -20], [40, -20], [40, -50], [0, -50]]


def test_profile_where_flats_cut_a_groove_a_chamfer_and_a_step():
    body = cad.turned([(0, 0), (20, 0, "c", 1), (20, -20), (18, -20), (18, -22), (20, -22), (20, -30), (25, -30, "c", 1), (25, -50), (0, -50)])
    path = lambda r: [(s["from"], s["to"]) for s in r["turned_profile"]["outer"]]
    cut, f = only(cad.cut(body, cad.box(10, 40, -40, 40, -35, 1), cad.box(-40, -10, -40, 40, -35, 1)), True)
    assert path(cut) == path(look(body, True)[0]) and f[-1]["across_flats"] == 20


def test_keyway_in_a_bore_is_left_to_a_broach():
    hub = cad.cut(cad.turned([(10, 0), (30, 0), (30, -20), (10, -20)]), cad.box(0, 13, -3, 3, -21, 1))
    r, f = look(hub, True)
    assert [x["type"] for x in f] == ["od_step", "bore"] and len(r["unrecognised"]) == 3 and "broach" in r["warnings"][1]


# ---- round surfaces milled away, and faces that no rule names ----

def prism_end(shape, sides, across, top, low):
    """Mill a square, hexagon ... of this size across the flats between two heights."""
    for k in range(sides):
        a = 2 * math.pi * k / sides
        n = (math.cos(a), math.sin(a), 0.0)
        half = (top - low) / 2
        shape = cad.cut(shape, cad.prism([(-half, -60), (half, -60), (half, 60), (-half, 60)], (n[0] * across / 2, n[1] * across / 2, (top + low) / 2),
                                         (0, 0, 1), n, 60))
    return shape


def envelope_of(r):
    return [tuple(r["turned_profile"]["outer"][0]["from"])] + [tuple(s["to"]) for s in r["turned_profile"]["outer"]]


STEPPED = [(0, 0), (10, 0), (10, -20), (20, -20, "c", 2), (20, -50), (12, -50, "r", 2), (12, -80), (0, -80)]


@pytest.mark.parametrize("sides", [4, 6])
def test_square_and_hexagon_anywhere_on_a_shaft(sides):
    shaft = cad.turned([(0, 0), (15, 0, "c", 1), (15, -80, "c", 1), (0, -80)])
    corner = round(8 / math.cos(math.pi / sides), 6)
    for top, low in ((1, -20), (-60, -81)):              # at an end the bar is turned down to the corners first
        r, f = only(prism_end(shaft, sides, 16, top, low), True)
        bridge = next(x for x in f if x.get("info", {}).get("bridged"))
        assert close(bridge["dia"], 2 * corner) and bridge["interrupted"] and any(close(p[0], corner) for p in envelope_of(r))
        assert (f[-1]["type"], f[-1]["count"], f[-1]["across_flats"]) == ("flat", sides, 16)
    r, f = only(prism_end(shaft, sides, 16, -30, -50), True)     # in the middle the round stays until it is milled
    assert {p[0] for p in envelope_of(r)} == {0, 14, 15} and close(f[-1]["depth"], 7)
    r, f = only(prism_end(cad.turned(STEPPED), sides, 13, -10, -60), True)       # across a step and a fillet
    assert max(p[0] for p in envelope_of(r)) == 12 and f[-1]["count"] == sides


def test_square_whose_corners_lie_in_the_chamfer():
    """Only four slivers of the chamfer are left of the round end."""
    shaft = cad.turned([(0, 0), (12, 0, "c", 1), (12, -24), (15, -24, "c", 1), (15, -34), (0, -34)])
    r, f = only(prism_end(shaft, 4, 16, 1, -18), True)
    k = round(8 * math.sqrt(2), 6)
    assert envelope_of(r)[:5] == [(0, 0), (11, 0), (k, round(11 - k, 6)), (k, -18), (12, -18)]


def test_crossing_flats_and_a_window_through_a_bore():
    shaft = cad.turned(BAR)
    r, f = only(cad.cut(shaft, cad.box(-40, 40, 2, 40, -30, -10), cad.box(-40, 40, -40, -2, -45, -25)), True)
    assert [x["type"] for x in f] == ["od_step", "flat", "flat"] and {p[0] for p in envelope_of(r)} == {0, 19, 20}
    tube = cad.turned([(8, 0), (20, 0), (20, -60), (8, -60)])
    r, f = only(cad.cut(tube, cad.box(-9, 9, -40, 40, -40, -20)), True)
    assert f[1]["type"] == "bore" and f[1]["through"] and {s["to"][0] for s in r["turned_profile"]["inner"]} == {8}


def test_envelope_without_any_chain_of_coaxial_faces(monkeypatch):
    """The fallback finds by cutting the solid what the coaxial faces say where they do chain up."""
    from cncid.features import turned
    rounds = [i for i in MANIFEST if is_round(i)]
    want = [found_in(i)["turned_profile"] for i in rounds]
    monkeypatch.setattr(turned, "_exact", lambda *a: None)
    for ident, profile in zip(rounds, want):
        r = recognise(make_part(ident, truth_shape(ident), True))
        for side in ("outer", "inner"):
            a, b = ([s["to"] for s in x[side]] for x in (profile, r["turned_profile"]))
            assert len(a) == len(b) and (not a or np.allclose(a, b, atol=1e-4)), (ident, side)


def test_fork_with_rounded_ends_has_a_plain_round_envelope():
    """Nothing is left of the front face, and right at the front the arms reach a hair less far out than the bar."""
    fork = cad.turned([(0, 0), (22, 0), (22, -62), (15, -76), (15, -95), (0, -95)])
    round_off = cad.cut(cad.box(-30, 30, -30, 30, -22, 5), cad.drill(44, (0, -31, -22), (0, 1, 0), 62))
    r, f = only(cad.cut(fork, round_off, cad.box(-30, 30, -8, 8, -42, 1), cad.box(-30, 30, 18, 30, -40, 1), cad.box(-30, 30, -30, -18, -40, 1)), True)
    assert {p[0] for p in envelope_of(r)} == {0, 15, 22} and f[0]["z"] == [0, -62]
    assert [x["type"] for x in f if x["type"] not in ("od_step", "od_taper")] == ["slot", "flat", "freeform_surface", "freeform_surface"]


def test_round_bars_lying_in_the_plane_are_seen_from_both_sides():
    both = {"dirs": [[0, 0, -1], [0, 0, 1]]}
    rod = lambda d, x, size: cad.drill(d, (x + 0.5, 0, -9), (1, 0, 0), size - 0.5)
    leaf = cad.fuse(cad.box(-40, 40, 0, 50, -18, -9), rod(18, -40, 80))
    r, f = only(cad.cut(leaf, cad.box(-14, 14, -20, 12, -30, 10)))
    knuckles = [x for x in f if x["type"] == "freeform_surface"]
    assert len(knuckles) == 2 and all(x["info"] == {**both, "levels": [-9, -9]} and x["z"] == [0, -18] and x["dir"] == [0, 0, -1] for x in knuckles)
    assert any(x["type"] == "flat_face" and x["at"][0][2] == -9 for x in r["features"])
    _, f = only(cad.cut(cad.fuse(cad.box(-40, 40, -30, 30, -20, -10), rod(16, -40, 80)), cad.box(-60, 60, -60, 60, -40, -20)))
    assert (f[0]["type"], f[0]["z"], f[0]["dir"], "info" in f[0]) == ("freeform_surface", [-1, -10], [0, 0, -1], False)    # half-round rib


def test_outline_of_a_web_narrower_than_its_boss():
    """The hull of this lever is a rectangle that no wall of the web lies on. Its outline is that of the largest section."""
    web = cad.box(-35, 35, -6, 6, -16, -4)
    r, f = look(cad.fuse(web, cad.drill(20, (25, 0, -0.5), DOWN, 19.5)))
    (out,) = [x for x in r["features"] if x["type"] == "outer_profile"]
    assert not f and not r["unrecognised"] and "warnings" not in r
    assert out["size"] == [70, 20] and out["info"]["levels"] == [-4, -16] and len(out["contour"]["segments"]) == 8
    assert {abs(p["from"][1]) for p in out["contour"]["segments"]} == {6} and len(out["faces"]) == 7


def outline(*points):
    pts = [np.array(p, float) for p in points]
    return [contour.Foot(a, b) for a, b in zip(pts, pts[1:] + pts[:1])]


def test_only_sound_contours_are_handed_on(monkeypatch):
    assert contour.fault(outline((0, 0), (20, 0), (20, 10), (0, 10))) is None
    assert contour.fault(outline((0, 0), (20, 0), (0, 10), (20, 10))) == "crosses itself"
    assert contour.fault(outline((0, 0), (10, 0), (10, 5), (30, 5), (30, 5.01), (10, 5.01), (10, 10), (0, 10))) == "has parts without width"
    monkeypatch.setattr(contour, "fault", lambda loop: "crosses itself")
    monkeypatch.setattr("cncid.features.milled.fault", contour.fault)
    r = recognise(make_part("own", truth_shape("M01_mounting_plate"), False))
    assert not any("contour" in f for f in r["features"]) and sum("left out" in w for w in r["warnings"]) == 2


def test_a_bridge_leaves_no_corner_on_a_chamfer():
    """An insert's nose cannot cut the corner between a finished edge and a cylinder that starts on it."""
    body = [(0, 0), (20, 0), (20, -40), (35, -40), (35, -78, "c", 1), (0, -78)]
    pin = lambda x: cad.fuse(cad.turned(body), cad.drill(24, (x, 0, -77.5), DOWN, 22.5))
    r, _ = only(pin(14), True)
    assert envelope_of(r)[-4:] == [(34, -78), (33, -78), (33, -100), (0, -100)]
    r, _ = only(pin(21.9), True)                 # the pin itself reaches almost to the edge, and is never cut
    assert envelope_of(r)[-3:] == [(34, -78), (34, -100), (0, -100)]
    shaft = cad.turned([(0, 0), (20, 0), (20, -20, "c", 1), (19, -20), (19, -40), (20, -40, "c", 1), (20, -60), (0, -60)])
    r, _ = only(prism_end(shaft, 4, 20, -20, -40), True)
    assert envelope_of(r)[3:7] == [(19, -20), (18, -20), (18, -40), (19, -40)]


def test_tray_with_posts_in_its_walls():
    """The posts end below the rim: the outline just above the floor runs round them, and holds up to their tops."""
    tray = cad.cut(cad.box(-60, 60, -40, 40, -30, 0, r=8), cad.box(-56, 56, -36, 36, -26, 1, r=6))
    at = [(x, y) for x in (-52, 52) for y in (-32, 32)] + [(0, 34), (0, -34)]
    posts = [cad.cut(cad.drill(10, (x, y, -10), DOWN, 17), cad.box(-90, 90, -90, 90, -60, -29)) for x, y in at]
    r, f = only(cad.fuse(tray, *posts, cad.box(20, 32, -6, 6, -27, -15, r=2)))
    p = next(x for x in f if x["type"] == "pocket" and x["closed"])
    assert p["info"]["levels"] == [-9.5, -26] and p["depth"] == 26 and len(p["contour"]["islands"]) == 1 and len(p["faces"]) == 23 - 4
    assert not any(x["type"] in ("freeform_surface", "fillet") for x in f)
    ledges = [x for x in f if x["type"] == "step"]
    assert all(max(x["size"]) < 11 for x in ledges)      # a post's top, not all the tray beyond it


def test_domes_dishes_side_grooves_and_lying_levers():
    ball = lambda z, r: cad.cut(BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, z), r).Shape())
    _, (f,) = only(cad.cut(cad.fuse(cad.box(-40, 40, -30, 30, -30, -20), ball(-20, 20)), cad.box(-60, 60, -60, 60, -60, -30)))
    assert (f["type"], f["z"], f["dir"]) == ("freeform_surface", [0, -20], [0, 0, -1])
    _, (f,) = only(block(ball(10, 20)))
    assert (f["type"], f["z"]) == ("freeform_surface", [0, -10])
    _, (f,) = only(block(cad.drill(8, (-51, -30, -10), (1, 0, 0), 102)))
    assert (f["type"], f["dir"]) == ("freeform_surface", [0, 1, 0])       # half round, open to the side
    r, f = only(cad.fuse(cad.box(-30, 30, -10, 10, -12, 0), *[cad.drill(20, (x, 0, -0.5), DOWN, 11.5) for x in (-30, 30)]))
    assert not f and next(x for x in r["features"] if x["type"] == "outer_profile")["corner_r"] == 10
    _, (pin,) = only(cad.fuse(cad.box(-40, 40, -30, 30, -30, 0), cad.drill(12, (39.5, 0, -15), (1, 0, 0), 16)))
    assert (pin["type"], pin["dia"], pin["dir"]) == ("boss", 12, [-1, 0, 0])


def test_slot_through_one_wall():
    """Cut across the wall it breaks through, whether it runs out at an end or not, with a round or a square end."""
    post = cad.cut(cad.turned([(0, 0), (15, 0), (15, -60), (0, -60)]), cad.drill(20, (0, 0, 1), DOWN, 41))
    square = cad.box(5, 20, -3, 3, -30, 1)
    rounded = cad.fuse(square, cad.drill(6, (5, 0, -30), (1, 0, 0), 15))
    closed = cad.cut(rounded, cad.box(0, 30, -10, 10, -10, 2))
    deep = 15 - math.sqrt(10 ** 2 - 3 ** 2)
    for cutter, length, r, is_open in ((square, 30, 0, True), (rounded, 33, 3, True), (closed, 23, 0, False)):
        r_, _ = only(cad.cut(post, cutter), True)
        (s,) = [f for f in r_["features"] if f["type"] in ("slot", "pocket", "angled_face", "freeform_surface")]
        assert (s["through"], s.get("open", False), s["dir"], s["corner_r"]) == (True, is_open, [-1, 0, 0], r)
        assert close(s["depth"], deep, 1e-3) and max(s.get("size", [0]) + [s.get("length", 0)]) == length
    tray = cad.cut(cad.box(-50, 50, -30, 30, -40, 0), cad.box(-42, 42, -22, 22, -32, 1, r=6))
    for cutter, length, r in ((cad.box(30, 60, -3, 3, -20, 1), 20, 0), (cad.fuse(cad.box(30, 60, -3, 3, -20, 1), cad.drill(6, (30, 0, -20), (1, 0, 0), 30)), 23, 3)):
        r_, _ = only(cad.cut(tray, cutter))
        (s,) = [f for f in r_["features"] if f["type"] == "slot"]
        assert (s["through"], s["width"], s["length"], s["depth"], s["dir"], s["corner_r"]) == (True, 6, length, 8, [-1, 0, 0], r)
    # shallower than the wall is thick: from the end, as any slot
    r_, _ = only(cad.cut(post, cad.box(5, 20, -3, 3, -4, 1)), True)
    (s,) = [f for f in r_["features"] if f["type"] == "slot"]
    assert (s["dir"], s["depth"]) == ([0, 0, -1], 4)


def test_recess_at_the_floor_of_a_blind_bore():
    """The bore goes down to its floor, however wide the recess; the recess is only what lies outside the bore."""
    for wide in (4, 9):
        hollow = [(0, 1), (10, 1), (10, -40 + wide), (12, -40 + wide), (12, -40), (0, -40)]
        r, _ = only(cad.cut(cad.turned([(0, 0), (20, 0), (20, -60), (0, -60)]), cad.turned(hollow)), True)
        (bore,), (groove,) = ([f for f in r["features"] if f["type"] == t] for t in ("bore", "id_groove"))
        assert (bore["z"], bore["through"], groove["z"], groove["dia"], groove["parent"]) == ([0, -40], False, [-40 + wide, -40], 24, bore["id"])
        assert len(bore["faces"]) == 2


def test_groove_inside_a_hole():
    """A circlip groove is wider than the hole that leads to it: no drill makes it, and the hole runs on through it."""
    ring = lambda z: cad.drill(33, (0, 0, z), DOWN, 2)
    r, _ = only(block(cad.drill(30, (0, 0, 1), DOWN, 16), cad.drill(20, (0, 0, 0), DOWN, 21), ring(-4)))
    (hole,), (groove,) = ([f for f in r["features"] if f["type"] == t] for t in ("hole", "id_groove"))
    assert (hole["dia"], hole["cbore_dia"], hole["cbore_depth"], hole["through"]) == (20, 30, 15, True)
    assert (groove["dia"], groove["width"], groove["depth"], groove["z"], groove["dir"], groove["parent"]) == (33, 2.5, 1.5, [-3.5, -6], [0, 0, -1], hole["id"])
    # across the main axis and near both mouths; then right before the floor of a blind hole
    across = lambda x: cad.drill(13, (x, 0, -10), (1, 0, 0), 1.5)
    r, _ = only(block(cad.drill(12, (-51, 0, -10), (1, 0, 0), 102), across(-46), across(40)))
    assert [f["depth"] for f in r["features"] if f["type"] == "hole"] == [100]
    assert sorted(f["width"] for f in r["features"] if f["type"] == "id_groove") == [2, 2]
    r, _ = only(block(cad.drill(10, (0, 0, 1), DOWN, 10), cad.drill(14, (0, 0, -9), DOWN, 5)))
    assert [(f["depth"], f["through"]) for f in r["features"] if f["type"] == "hole"] == [(14, False)]


def test_holes_in_line_with_a_narrower_one_between():
    """Two clamp ears on one axis: the wide drill cannot pass through the tapped hole behind the slit."""
    fork = block(cad.box(-30, -26, -31, 31, -21, 1), cad.box(26, 30, -31, 31, -21, 1), cad.box(-10, 10, -31, 31, -21, 1))
    x = (1, 0, 0)
    r, _ = look(cad.cut(fork, cad.drill(10, (-51, 0, -10), x, 22), cad.drill(6, (-29, 0, -10), x, 58), cad.drill(10, (29, 0, -10), x, 22)))
    assert sorted((f["dia"], f.get("count", 1) * len(f["at"])) for f in r["features"] if f["type"] == "hole" and f["dia"] == 10) in ([(10, 1), (10, 1)], [(10, 4)])
    assert all(f["depth"] < 25 for f in r["features"] if f["type"] == "hole" and f["dia"] == 10)


def test_drill_tip_touched_by_a_cross_hole():
    bolt = cad.cut(cad.turned([(0, 0), (8, 0), (8, -40), (0, -40)]), cad.drill(7, (0, 0, 0), DOWN, 21, tip=118), cad.drill(5, (0, -10, -18.5), (0, 1, 0), 20))
    r, _ = only(bolt, True)
    hole = next(f for f in r["features"] if f.get("on_axis"))
    assert (hole["dia"], hole["depth"], hole["tip"], hole["through"]) == (7, 21, 118, False)


def test_ring_with_a_flaring_wall_and_a_window_cut_by_a_bore():
    pulley = cad.cut(cad.turned([(0, 0), (60, 0), (60, -40), (0, -40)]), cad.turned([(25, 1), (52, 1), (50, -25), (25, -25)]))
    r, _ = only(pulley, True)
    assert not any(f["type"] == "od_taper" for f in r["features"]) and all(k["to"][1] > -1e-6 or k["to"][1] == -40 for k in r["turned_profile"]["outer"])
    yoke = cad.cut(cad.turned([(0, 0), (30, 0), (30, -90), (0, -90)]), cad.drill(20, (0, 0, 1), DOWN, 80), cad.box(-15, 15, -40, 40, -60, -20, r=0))
    r, _ = only(yoke, True)
    (window,) = [f for f in r["features"] if f["type"] in ("pocket", "slot")]
    assert (window["through"], window["depth"], sorted(window["size"]), abs(window["dir"][1])) == (True, 60, [30, 40], 1)


# ---- a fault in one rule ----

def test_a_failing_rule_does_not_cost_the_part(monkeypatch):
    """Whatever rule throws, the stage gives a valid result, says which rule it was, and the other rules still work."""
    def broken(*_, **__):
        raise StopIteration
    broken.__name__ = "broken"
    rules = [(milled.Milled, n) for n in ("broken_edges", "end_faces", "closed_pockets", "windows", "notches", "flats", "outside", "bosses", "floors", "other_outlines",
                                          "roundings", "slits", "tilted", "lone_floors", "rest", "group", "check_contours", "pocket", "slot", "surface")]
    rules += [(holes, n) for n in ("find", "_follow", "_measure", "_group", "_recesses")] + [(turned, n) for n in ("find", "_exact", "_classify", "_section")]
    for ident in ("M01_mounting_plate", "X01_flanged_shaft"):
        part = make_part(ident, truth_shape(ident), is_round(ident))
        whole = recognise(part)
        for owner, name in rules:
            with monkeypatch.context() as patch:
                patch.setattr(owner, name, broken)
                r = stage.recognise(part)
            assert r["features"], name
            if r != whole:
                assert any(w.startswith("the rule '") and "StopIteration" in w for w in r["warnings"]), name
        monkeypatch.undo()


def test_only_the_face_that_fails_is_lost(monkeypatch):
    shape = block(*[cad.box(x, x + 12, -10, 10, -8, 1, r=3) for x in (-40, -10, 20)], cad.drill(8, (10, 20, 0), DOWN, 21), cad.drill(6, (-10, 20, 0), DOWN, 21))
    pocket, measure = milled.Milled.pocket, holes._measure

    def sometimes(self, own, loop, islands, m, at, *args, **more):
        if abs(at[0] + 4) < 1e-6:                        # the one in the middle
            raise IndexError("list index out of range")
        return pocket(self, own, loop, islands, m, at, *args, **more)
    monkeypatch.setattr(milled.Milled, "pocket", sometimes)
    monkeypatch.setattr(holes, "_measure", lambda chain, *args: 1 / 0 if chain[0].r == 3 else measure(chain, *args))
    r = stage.recognise(make_part("own", cad.clean(shape), False))
    assert sum(f.get("count", 1) for f in r["features"] if f["type"] == "pocket") == 2
    assert [f["dia"] for f in r["features"] if f["type"] == "hole"] == [8]
    assert any("closed_pockets" in w and "IndexError" in w for w in r["warnings"]) and any("ZeroDivisionError" in w for w in r["warnings"])


# ---- the same solid as other CAD systems write it ----

def along_y(*profile, length=80):
    """A bar along Y with this section in x and z."""
    return cad.prism(profile, (0, length / 2, 0), (1, 0, 0), (0, -1, 0), length)


def dovetail_groove(floor, deep, angle, round_foot=0.0, blunt=0.0, start=-45, end=45):
    """The cutter's way: open upwards at z = 0, along Y. `blunt`: height of an upright flat at the upper edges."""
    lean = (deep - blunt) / math.tan(math.radians(angle))
    half = [(floor / 2, -deep, "r", round_foot) if round_foot else (floor / 2, -deep), (floor / 2 - lean, -blunt), (floor / 2 - lean, 1)]
    profile = half + [(-x, *rest) for x, *rest in half[::-1]]
    return moved(along_y(*dict.fromkeys(profile), length=end - start), [[1, 0, 0, 0], [0, 1, 0, (start + end) / 2], [0, 0, 1, 0]])


def feet(f):
    """{(x, z) of the foot, x of `into`} of a dovetail along Y; the ends of each foot are compared on the way."""
    walls = f["info"]["walls"]
    assert all(close(np.delete(w["foot"][0], 1), np.delete(w["foot"][1], 1)) for w in walls)
    return {(round(w["foot"][0][0], 3), round(w["foot"][0][2], 3), w["into"][0]) for w in walls}


@pytest.mark.parametrize("angle, foot, blunt", [(45, 0, 0), (55, 0.8, 0.7), (60, 0, 0.5)])
def test_dovetail_groove_with_and_without_relief(angle, foot, blunt):
    r, found = look(block(dovetail_groove(40, 10, angle, foot, blunt)))
    assert not r["unrecognised"] and [f["type"] for f in found] == ["dovetail"]
    f, = found
    assert close([f["angle"], f["depth"], f["floor_width"], f["length"]], [angle, 10, 40, 60]) and f["open"] and f["through"]
    assert close(f["width"], 40 - 2 * (10 - blunt) / math.tan(math.radians(angle))) and close(f["at"], [[0, 0, -10]]) and f["dir"] == [0, 0, -1]
    assert feet(f) == {(20, -10, 1), (-20, -10, -1)} and f.get("floor_r", 0) == foot
    assert len(f["faces"]) == 3 + 2 * bool(foot) + 2 * bool(blunt)


def test_dovetail_slides_and_single_walls():
    lean = 10 / math.tan(math.radians(60))
    rail = along_y((-50, -30), (50, -30), (50, -10), (15, -10), (15 + lean, 0), (-15 - lean, 0), (-15, -10), (-50, -10))
    for shape, at, down in ((rail, [0, 0, -10], [0, 0, -1]), (moved(rail, [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0]]), [0, 10, 0], [0, 1, 0])):
        r, found = look(shape)                           # the same with the slide lying along Z
        f, = [f for f in found if f["type"] == "dovetail"]
        assert not r["unrecognised"] and close(f["at"], [at]) and f["dir"] == down and "width" not in f and len(f["faces"]) == 2
        assert {(w["foot"][0][0], w["into"][0]) for w in f["info"]["walls"]} == {(15, -1), (-15, 1)}
    r, _ = look(rail)
    assert sum(f["type"] == "flat_face" and close(f["at"][0][2], -10) for f in r["features"]) == 2     # the floors are faces of their own
    r, found = look(along_y((-50, -30), (50, -30), (50, 0), (20, 0), (20, -10), (-20, -10), (-10, 0), (-50, 0)))
    assert not r["unrecognised"] and [f["type"] for f in found] == ["step", "dovetail"]     # one wall leans, for a gib; the other is upright
    assert feet(found[1]) == {(-20, -10, -1)} and close(found[1]["angle"], 45)


def test_dovetails_with_a_blind_end_across_a_slot_and_in_a_flange():
    end = 10 / math.tan(math.radians(60))
    r, found = look(block(dovetail_groove(40, 10, 60, end=0), cone((0, 0, -10), 20, 20 - end, 10, (0, 0, 1))))
    assert not r["unrecognised"] and len(found) == 1 and not found[0]["through"] and len(found[0]["faces"]) == 4 and close(found[0]["length"], 30)
    r, found = look(block(dovetail_groove(40, 10, 60), cad.box(-60, 60, -8, 8, -10, 1)))
    assert not r["unrecognised"] and sorted(f["type"] for f in found) == ["dovetail", "slot"]
    assert close(found[1]["length"], 60) and close([found[0]["length"], found[0]["width"]], [100, 16])
    flange = cad.turned([(0, 0), (45, 0), (45, -20), (20, -20), (20, -60), (0, -60)])
    r, found = look(cad.cut(flange, dovetail_groove(30, 8, 60)), True)
    assert not r["unrecognised"] and [f["type"] for f in found] == ["od_step", "od_step", "dovetail"]


LAYS = {"along Y": np.eye(3), "along X": [[0, -1, 0], [1, 0, 0], [0, 0, 1]], "askew": [[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]],
         "on its side": [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], "standing": [[1, 0, 0], [0, 0, -1], [0, 1, 0]]}


def posed(shape, pose):
    return moved(shape, np.c_[np.array(LAYS[pose], float), np.zeros(3)])


def broken_bar(wide, high, leg, corners=4):
    """A bar along Y whose long edges are broken by 45 degrees: all four, or the two at the top."""
    w, h = wide / 2, high / 2
    low = [(-w, -h + leg), (-w + leg, -h), (w - leg, -h), (w, -h + leg)] if corners == 4 else [(-w, -h), (w, -h)]
    return along_y(*low, (w, h - leg), (w - leg, h), (-w + leg, h), (-w, h - leg))


@pytest.mark.parametrize("pose", LAYS)
def test_an_octagon_has_no_chamfers(pose):
    for side in (2, 4, 9):                               # also where every face is as narrow as a chamfer
        r, found = look(posed(broken_bar(side * (1 + math.sqrt(2)), side * (1 + math.sqrt(2)), side / math.sqrt(2)), pose))
        assert not r["unrecognised"] and not any(f["type"] in ("chamfer", "fillet") for f in found)
        assert {f.get("side") for f in r["features"] if f["type"] == "flat_face"} >= {"front", "back"}


@pytest.mark.parametrize("pose", [p for p in LAYS if p != "standing"])
@pytest.mark.parametrize("wide, high, leg, corners", [(24, 26, 4, 4), (24, 26, 4, 2), (12, 10, 3.4, 4), (30, 5, 2, 4)])
def test_of_faces_at_45_degrees_the_narrow_ones_are_chamfers(pose, wide, high, leg, corners):
    r, found = look(posed(broken_bar(wide, high, leg, corners), pose))
    broken = [f for f in found if f["type"] == "chamfer"]
    assert not r["unrecognised"] and len(found) == len(broken) and sum(len(f["faces"]) for f in broken) == corners
    assert all(close([f["width"], f["depth"], f["angle"]], [leg, leg, 45]) for f in broken)
    assert {f.get("side") for f in r["features"] if f["type"] == "flat_face"} >= {"front", "back"}


def test_narrow_land_between_two_chamfers_is_an_end_face():
    eye = cad.cut(broken_bar(24, 26, 4), cad.drill(12, (0, 0, 13), DOWN, 26), cone((0, 0, 13), 7, 6, 1), cone((0, 0, -13), 7, 6, 1, (0, 0, 1)),
                  cad.box(-6, 6, -20, 0, -14, 14))
    r, found = look(eye)
    assert sum(f["type"] == "flat_face" for f in r["features"]) >= 2 and {f["width"] for f in found if f["type"] == "chamfer"} == {1, 4}


def test_what_is_no_dovetail():
    v = along_y((0, -15), (15 / math.sqrt(3), 0), (-15 / math.sqrt(3), 0), length=90)
    closed = dovetail_groove(40, 10, 60, start=-20, end=20)
    for cut in (dovetail_groove(40, 10, 50), v, closed):     # no cutter for the angle; a V; no way in
        r, found = look(block(cut))
        assert not any(f["type"] == "dovetail" for f in found) and r["unrecognised"]


def test_hole_whose_tip_is_cut_by_a_cross_hole():
    for z in (-11.5, -12.2):                             # one parts the tip in two, the other only just meets its point
        r, found = only(block(cad.drill(6, (0, 0, 0), DOWN, 10, 118), cad.drill(3, (0, -30, z), (0, 1, 0), 60)))
        assert [f["type"] for f in found] == ["hole", "hole"]
        main = next(f for f in found if close(f["dia"], 6))
        assert close([main["depth"], main["tip"]], [10, 118]) and not main["through"] and "info" not in main


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
def test_hole_whose_flat_floor_just_touches_a_bore(turn):
    disc = cad.cut(cad.turned([(0, 0), (45, 0), (45, -26), (0, -26)]), cad.turned([(0, 1), (12, 1), (12, -27), (0, -27)]))
    r, found = only(cad.cut(disc, moved(cad.drill(5, (45, 0, -13), (-1, 0, 0), 33), turn_z(turn))), True)
    hole, = [f for f in found if f["type"] == "hole"]
    assert [f["type"] for f in found] == ["od_step", "bore", "hole"] and close([hole["dia"], hole["depth"]], [5, 33]) and not hole["through"]


def test_ring_groove_whose_floor_is_parted_by_holes():
    ring = cad.turned([(12, 1), (15, 1), (15, -5), (12, -5)])
    r, found = only(block(ring, *(cad.drill(3, (x, 0, -5), DOWN, 8, 118) for x in (13.5, -13.5))))
    ring = next(f for f in found if f["type"] == "pocket")
    assert close([ring["size"], [ring["depth"]] * 2], [[30, 30], [5, 5]]) and len(ring["faces"]) == 4 and "levels" not in ring.get("info", {})
    assert len(ring["contour"]["islands"]) == 1


def test_slots_in_line_are_one_only_where_the_cutter_can_pass():
    pocket, windows = cad.box(-30, 30, -20, 20, -15, 1), [cad.box(x, x + 25, -6, 6, -10, 1) for x in (-55, 30)]
    r, found = look(block(pocket, *windows))
    assert [(f["count"], f.get("interrupted", False)) for f in found if f["type"] == "slot"] == [(1, True)]
    post = cad.cut(cad.drill(8, (0, 0, -15), (0, 0, 1), 11), cad.drill(4, (0, 0, -4), DOWN, 6))     # its own hole lies in the middle of the slot
    r, found = look(cad.fuse(block(pocket, *windows), post))
    assert not any(f.get("interrupted") for f in found) and sum(f["count"] for f in found if f["type"] == "slot") == 2
    turned_by = lambda a: moved(cad.box(-70, 70, -3, 3, -4, 1), turn_z(a))
    r, found = look(block(turned_by(30), turned_by(-30)))    # two slots that cross are not one
    assert len([f for f in found if f["type"] == "slot"]) == 2 and not r["unrecognised"]


def test_slots_between_the_jaws_of_a_coupling():
    hub = cad.turned([(12, 0), (32, 0), (32, -40), (12, -40)])
    gaps = [moved(cad.box(0, 40, -8.5, 8.5, -18, 1), turn_z(a)) for a in (0, 120, 240)]
    r, found = only(cad.cut(hub, cad.turned([(0, 1), (15, 1), (15, -18), (0, -18)]), *gaps), True)
    slots = [f for f in found if f["type"] == "slot"]
    assert len(slots) == 3 and all(close([f["width"], f["depth"]], [17, 18]) for f in slots)
    assert any(f["type"] == "bore" and close([f["dia"], f["z"][1]], [30, -18]) for f in found)


def test_shoulder_with_bosses_on_it_is_not_turned():
    ring = cad.turned([(0, 0), (45, 0), (45, -40), (0, -40)])
    base = cad.cut(ring, cad.turned([(0, 1), (30, 1), (30, -14), (12, -14), (12, -41), (0, -41)]))
    pin = lambda high: moved(cad.turned([(0, 0), (5, 0), (5, -15), (0, -15)]), [[1, 0, 0, 20], [0, 1, 0, 0], [0, 0, 1, high]])
    for shape, z in ((cad.fuse(base, pin(-10)), [0, -10]), (moved(cad.fuse(base, pin(-10)), [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, -40]]), [-30, -40])):
        r, found = only(shape, True)
        assert any(f["type"] == "bore" and close(f["dia"], 60) and close(f["z"], z) for f in found) and any(f["type"] == "boss" for f in found)
    r, found = only(cad.fuse(base, pin(0)), True)        # as high as the rim: the wide part is a pocket
    assert sorted(f["type"] for f in found) == ["bore", "od_step", "pocket"]


def test_thread_hints_of_a_file_in_inches():
    part = make_part("own", block(cad.drill(0.201 * 25.4, (0, 0, 0), DOWN, 10, 118), cad.drill(6.8, (20, 0, 0), DOWN, 10, 118)), False)
    hints = lambda: {f.get("thread_hint") for f in recognise(part)["features"] if f["type"] == "hole"}
    assert hints() == {None, "M8 tap drill"}
    part.data["source"] = {"unit": "INCH"}
    assert hints() == {"1/4-20 UNC tap drill", "M8 tap drill"}


def halves(shape):
    cut = ShapeUpgrade_ShapeDivideClosed(shape)
    cut.SetNbSplitPoints(1)
    cut.Perform()
    return cut.Result()


def quarters(shape):
    cut = ShapeUpgrade_ShapeDivideAngle(math.pi / 2, shape)
    cut.Perform()
    return cut.Result()


def splines(shape):
    return BRepBuilderAPI_NurbsConvert(shape, True).Shape()


@pytest.mark.parametrize("ident", MANIFEST)
def test_split_and_spline_faces_give_the_same_features(ident):
    def facts(r):
        return sorted(repr(sorted((k, v) for k, v in back_to_truth(f, c.frames.IDENTITY).items() if k != "faces")) for f in r["features"])
    plain = facts(found_in(ident))
    for rewrite in (halves, quarters, splines):
        other = recognise(make_part(ident, rewrite(truth_shape(ident)), is_round(ident)))
        assert facts(other) == plain and not other["unrecognised"], rewrite.__name__


if __name__ == "__main__":
    print(f"{'part':24} found missing extra unrecognised")
    for name in MANIFEST:
        n, missing, extra, left = compare(name)
        tell = lambda fs: ", ".join(f"{f['type']} {f.get('dia', f.get('size', ''))}" for f in fs) or "-"
        print(f"{name:24} {n}/{len(MANIFEST[name]['features'])}   {tell(missing)} | {tell(extra)} | {left or '-'}")
