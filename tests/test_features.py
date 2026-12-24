"""Features stage: the 12 samples against their design truth, the hand-made examples, and parts turned round."""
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
from cncid.features import recognise  # noqa: E402
from OCP.Bnd import Bnd_Box  # noqa: E402
from OCP.BRepBndLib import BRepBndLib  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform  # noqa: E402
from OCP.gp import gp_Trsf  # noqa: E402
from OCP.TopAbs import TopAbs_FACE  # noqa: E402
from OCP.TopoDS import TopoDS  # noqa: E402

MANIFEST = {p["id"]: p for p in json.loads((ROOT / "samples/manifest.json").read_text())["parts"]}
DOWN = (0, 0, -1)
# Faces that must go somewhere but that the manifest, which lists only the design features, does not name.
SUPPORTING = {"face", "flat_face", "od_chamfer", "id_chamfer", "od_fillet", "id_fillet"}
# M02, M03, E01 and E02 have a plain block outside; on M04 it comes on top of the rounded ears.
BLOCK_OUTSIDE = {"M02_bearing_block", "M03_manifold_block", "M04_clevis_bracket", "E01_tslot_sharp_pocket", "E02_freeform_core"}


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
    shape = truth_shape(ident)
    return recognise(make_part(ident, moved(shape, matrix) if matrix is not None else shape, is_round(ident), order))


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
    _, f = turned((20, 0), (20, -10), (15, -10), (15, -40), (20, -40))
    assert [x["type"] for x in f] == ["od_step"] * 3     # 30 mm wide and 5 deep: a neck, turned with an ordinary tool
    _, f = turned((20, 0), (20, -10), (15, -15), (20, -20))
    assert [(x["type"], x["dia"]) for x in f] == [("od_step", 40), ("od_groove", 30)]


def test_milled_cuts_do_not_pass_as_turned():
    disc = cad.turned([(0, 0), (40, 0), (40, -20), (0, -20)])
    ring = cad.cut(cad.drill(60, (0, 0, 0), DOWN, 5), cad.drill(40, (0, 0, 1), DOWN, 9), cad.box(-60, 0, -60, 60, -9, 9))
    r, f = look(cad.cut(disc, ring), True)
    assert [x["type"] for x in f] == ["od_step", "pocket"] and r["turned_profile"]["inner"] == [] and f[1]["corner_r"] == 0
    shaft = cad.turned([(0, 0), (20, 0), (20, -50), (0, -50)])
    _, f = look(cad.cut(shaft, cad.box(15, 30, -4, 4, -30, 1)), True)
    assert (f[1]["type"], f[1]["open"], f[1]["depth"], f[1]["dir"]) == ("pocket", True, 5, [-1, 0, 0])


def test_what_no_rule_explains_is_said_so():
    """A dovetail slot: its tilted walls have no rule, so neither they nor its floor may get a name."""
    tail = cad.prism([(-8, 1), (-8, 0), (-14, -10), (14, -10), (8, 0), (8, 1)], (0, 60, 0), (1, 0, 0), (0, -1, 0), 120)
    r, f = look(block(tail))
    assert not f and len(r["unrecognised"]) == 3 and "fit no rule" in r["warnings"][0]


if __name__ == "__main__":
    print(f"{'part':24} found missing extra unrecognised")
    for name in MANIFEST:
        n, missing, extra, left = compare(name)
        tell = lambda fs: ", ".join(f"{f['type']} {f.get('dia', f.get('size', ''))}" for f in fs) or "-"
        print(f"{name:24} {n}/{len(MANIFEST[name]['features'])}   {tell(missing)} | {tell(extra)} | {left or '-'}")
