"""Geometry stage: reading, orientation, origin and faces, on the 12 samples and on parts made here."""
import json
import math
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
from OCP.gp import gp_Quaternion, gp_Trsf, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.BRep import BRep_Builder

from cncid import contracts as c
from cncid import geometry

ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT / "samples"))
import build  # noqa: E402
from cad import box, clean, cut, drill, fuse, prism, turned  # noqa: E402

PARTS = {p["id"]: p for p in json.loads((ROOT / "samples/manifest.json").read_text())["parts"]}
DOWN = (0, 0, -1)


@cache
def sample(ident):
    return geometry.load(ROOT / "samples" / PARTS[ident]["file"])


def angle(a, b):
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))


def tumbled(seed):
    """A random rotation and shift, as (gp_Trsf, 3x4 matrix)."""
    rng, t = np.random.default_rng(seed), gp_Trsf()
    q = rng.normal(size=4)
    t.SetRotation(gp_Quaternion(*(q / np.linalg.norm(q)).tolist()))
    t.SetTranslationPart(gp_Vec(*rng.uniform(-200, 200, 3).tolist()))
    return t, np.array([[t.Value(r, k) for k in range(1, 5)] for r in range(1, 4)])


def write(shape, path, t=None, unit="MM", schema="AP214IS"):
    build.write_step(BRepBuilderAPI_Transform(shape, t, True).Shape() if t else shape, path, unit, schema)
    return path


def assert_same_geometry(a, b, tol=2e-3):
    """The same faces at the same place in the PART frame, whatever their order."""
    left = list(b["faces"])
    assert len(a["faces"]) == len(left)
    for f in a["faces"]:
        match = [g for g in left if g["surface"] == f["surface"] and abs(g["area"] - f["area"]) < 0.01
                 and np.abs(np.subtract(g["box"], f["box"])).max() < tol]
        assert match, f"no counterpart for {f}"
        left.remove(match[0])


@pytest.mark.parametrize("ident", PARTS)
def test_sample(ident):
    truth, part = PARTS[ident], sample(ident)
    d, t, m = part.data, np.array(truth["file_from_truth"]), np.array(part.data["file_from_part"])
    assert angle(t[:, 2], m[:, 2]) < 0.01, d["orientation"]             # the sign too: the same front end as the truth
    assert np.allclose(t[:, 3], m[:, 3], atol=1e-5)                     # and the same origin
    assert np.allclose(m[:, :3].T @ m[:, :3], np.eye(3), atol=1e-9) and np.linalg.det(m[:, :3]) > 0
    assert d["volume"] == pytest.approx(truth["volume"], rel=1e-6)
    assert len(part.faces) == truth["faces"]
    assert d["source"] == {"file": f"{ident}.stp", "unit": truth["file_unit"], "schema": truth["schema"][:5]}
    low, high, stock = np.array(d["envelope"]["min"]), np.array(d["envelope"]["max"]), truth["stock"]
    if stock["form"] == "round_bar":
        assert d["envelope"]["kind"] == "cylinder"
        assert 2 * d["envelope"]["radius"] == pytest.approx(stock["min_dia"], abs=1e-5)
        assert high[2] - low[2] == pytest.approx(stock["min_len"], abs=1e-5)
    else:
        assert np.allclose(high - low, stock["min_size"], atol=1e-5)
        assert np.allclose((high + low)[:2], 0, atol=1e-5)
    assert high[2] == 0
    assert 0.5 < d["orientation"]["confidence"] <= 1 and d["orientation"]["runner_up"]


@pytest.mark.parametrize("ident", PARTS)
def test_pose_in_the_file_does_not_matter(ident, tmp_path):
    shape = build.read_step(ROOT / "samples" / PARTS[ident]["file"])
    for seed in (1, 2):
        t, m = tumbled(seed)
        d = geometry.load(write(shape, tmp_path / "p.stp", t, unit=("MM", "INCH")[seed % 2])).data
        want = m[:, :3] @ np.array(PARTS[ident]["file_from_truth"])[:, 2]
        assert angle(want, np.array(d["file_from_part"])[:, 2]) < 0.01
        assert_same_geometry(sample(ident).data, d)


@pytest.mark.parametrize("ident", PARTS)
def test_faces_describe_the_shape(ident):
    part, d = sample(ident), sample(ident).data
    solid = [TopoDS.Face(f) for f in build.explore(part.shape, TopAbs_FACE)]
    assert all(f.IsSame(part.faces[f"f{i}"]) for i, f in enumerate(solid, 1))
    assert build.volume(part.shape) == pytest.approx(d["volume"], rel=1e-6)
    boxes = np.array([f["box"] for f in d["faces"]])
    if d["envelope"]["kind"] == "box":
        assert np.allclose([boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)], [d["envelope"]["min"], d["envelope"]["max"]], atol=1e-4)
    for f in d["faces"]:                                                # a step off the face is outside, a step in is inside
        if f["surface"] != "freeform":
            p, n = _point_and_normal(part.faces[f["id"]], f)
            assert not _inside(part.shape, p + 0.01 * n) and _inside(part.shape, p - 0.01 * n), f


def _point_and_normal(face, f):
    """A point inside the face, and the outward normal there by what part.json says."""
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    BRepMesh_IncrementalMesh(face, 0.05, False, 0.1, False)
    loc = TopLoc_Location()
    t = BRep_Tool.Triangulation_s(face, loc)
    tri = [np.array([[*(q := t.Node(k)).Coord()] for k in t.Triangle(i).Get()]) for i in range(1, t.NbTriangles() + 1)]
    q = max(tri, key=lambda v: np.linalg.norm(np.cross(v[1] - v[0], v[2] - v[0]))).mean(axis=0)
    if f["surface"] == "plane":
        return q, np.array(f["normal"])
    o, a, sign = np.array(f["origin"]), np.array(f["axis"]), 1 if f["outward"] else -1
    h = (q - o) @ a
    away = (q - o - h * a) / np.linalg.norm(q - o - h * a)
    if f["surface"] == "torus":
        tube = o + f["radius"] * away
        n = (q - tube) / np.linalg.norm(q - tube)
        return tube + f["minor_radius"] * n, sign * n
    if f["surface"] == "cone":
        s, k = math.sin(math.radians(f["half_angle"])), math.cos(math.radians(f["half_angle"]))
        return o + h * a + (f["radius"] + h * s / k) * away, sign * (k * away - s * a)
    return o + h * a + f["radius"] * away, sign * away


def _inside(shape, p):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN
    return BRepClass3d_SolidClassifier(shape, gp_Pnt(*p.tolist()), 1e-6).State() == TopAbs_IN


@pytest.mark.parametrize("ident", ["T01_motor_shaft", "M01_mounting_plate"])
def test_agrees_with_the_hand_made_example(ident):
    mine, want = sample(ident).data, c.load(ROOT / "examples" / ident / "part.json")
    assert_same_geometry(want, mine)
    assert mine["area"] == pytest.approx(want["area"], abs=0.01)


# Parts that are not samples: the rules must hold for them too. (shape, front direction or None if several are right, envelope)
def _hex(r):
    return [(r * math.cos(math.radians(60 * k)), r * math.sin(math.radians(60 * k))) for k in range(6)]


def _chamfered_plate():
    b = box(-100, 100, -60, 60, -12, 0, r=8)
    m, seen = BRepFilletAPI_MakeChamfer(b), []
    for e in map(TopoDS.Edge, build.explore(b, TopAbs_EDGE)):
        k = BRepAdaptor_Curve(e)
        if all(abs(k.Value(u).Z()) < 1e-6 for u in (k.FirstParameter(), k.LastParameter())) and not any(e.IsSame(s) for s in seen):
            m.Add(1.5, e)
            seen.append(e)
    return cut(m.Shape(), box(-60, 60, -30, 30, -6, 1, r=6), *[drill(5, (x, -60, -6), (0, 1, 0), 15, 118) for x in (-70, -25, 25, 70)])


OTHERS = {
    "plate with chamfers, a pocket and holes in its edge": (_chamfered_plate, (0, 0, 1), "box"),
    "housing": (lambda: cut(box(-50, 50, -40, 40, -60, 0, r=5), box(-42, 42, -32, 32, -52, 1, r=6), drill(20, (50, 0, -30), (-1, 0, 0), 10),
                            *[drill(4.2, (x, y, 0), DOWN, 12, 118) for x in (-46, 46) for y in (-36, 36)]), (0, 0, 1), "box"),
    "square plate with a round boss": (lambda: fuse(box(-50, 50, -50, 50, -15, 0), turned([(0, 20), (30, 20), (30, -5), (0, -5)])),
                                       (0, 0, 1), "box"),
    "D-cut shaft with a flange": (lambda: cut(turned([(0, 0), (15, 0), (15, -32), (30, -32), (30, -40), (0, -40)]),
                                              box(-40, 40, 10, 40, -20, 1)), (0, 0, 1), "cylinder"),
    "round flange with two lugs": (lambda: fuse(turned([(0, 0), (25, 0), (25, -40), (0, -40)]), box(-50, 50, -10, 10, -40, -30)),
                                   (0, 0, 1), "box"),
    "plain bar": (lambda: turned([(0, 0), (20, 0), (20, -50), (0, -50)]), None, "cylinder"),
    "hexagon bar": (lambda: cut(prism(_hex(20), (0, 0, -30), (1, 0, 0), (0, 0, 1), 30), drill(16, (0, 0, 1), DOWN, 40)), None, "box"),
    "cube": (lambda: box(0, 40, 0, 40, 0, 40), None, "box"),
    "lop-sided plate": (lambda: cut(box(-60, 60, -40, 40, -10, 0), drill(6, (-50, -30, 0), DOWN, 12), drill(8, (50, -30, 0), DOWN, 12),
                                    drill(8, (-50, 30, 0), DOWN, 5)), (0, 0, 1), "box"),
}


@pytest.mark.parametrize("name", OTHERS)
def test_other_parts(name, tmp_path):
    make, front, kind = OTHERS[name]
    shape, first = clean(make()), None
    for seed in (4, 5):
        t, m = tumbled(seed)
        d = geometry.load(write(shape, tmp_path / "p.stp", t)).data
        assert d["envelope"]["kind"] == kind
        if front:
            assert angle(m[:, :3] @ front, np.array(d["file_from_part"])[:, 2]) < 0.01, d["orientation"]
        first = first or d
        assert_same_geometry(first, d)


def test_split_faces_do_not_hide_the_round_envelope(tmp_path):
    whole = turned([(6, 0), (15, 0), (15, -40), (25, -40), (25, -50), (6, -50)])
    halves = fuse(cut(whole, box(-60, 0, -60, 60, -60, 10)), cut(whole, box(0, 60, -60, 60, -60, 10)))      # not cleaned
    d = geometry.load(write(halves, tmp_path / "p.stp")).data
    assert len(d["faces"]) > 6 and d["envelope"]["radius"] == 25 and d["file_from_part"][2][2] == 1


def test_axis_override():
    path = ROOT / "samples/parts/M02_bearing_block.stp"
    for text, want in (("X", (1, 0, 0)), ("-Z", (0, 0, -1)), ("0, 1, 1", (0, 1, 1)), ("0.0005,1,0", (0, 1, 0))):
        d = geometry.load(path, axis=text).data                         # the last one is snapped to the face it means
        assert angle(want, np.array(d["file_from_part"])[:, 2]) < 1e-6
        assert d["orientation"]["method"] == "user" and d["envelope"]["max"][2] == 0
    d = geometry.load(ROOT / "samples/parts/T02_bearing_sleeve.stp", axis="-X").data        # the other end of a round part
    assert d["envelope"]["kind"] == "cylinder" and np.allclose(np.array(d["file_from_part"])[:, 2], (-1, 0, 0))
    for bad in ("W", "1,2", "0,0,0", "a,b,c", ""):
        with pytest.raises(geometry.GeometryError, match="axis must be"):
            geometry.load(path, axis=bad)


def test_unit_comes_from_the_file(tmp_path):
    text = (ROOT / "samples/parts/T01_motor_shaft.stp").read_text()
    unit = "SI_UNIT(.MILLI.,.METRE.)"
    assert unit in text
    for new, name, radius in (("SI_UNIT(.CENTI.,.METRE.)", "CM", 200), ("SI_UNIT($,.METRE.)", "M", 20000)):
        (tmp_path / "p.stp").write_text(text.replace(unit, new))
        d = geometry.load(tmp_path / "p.stp").data
        assert d["source"]["unit"] == name and d["envelope"]["radius"] == pytest.approx(radius)
    line = next(row for row in text.splitlines() if unit in row)
    (tmp_path / "p.stp").write_text(text.replace(line, ""))
    d = geometry.load(tmp_path / "p.stp").data
    assert d["source"]["unit"] == "unknown" and "no length unit" in d["warnings"][0]


def test_clear_errors_and_silence(tmp_path, capfd):
    def fails(path, match):
        with pytest.raises(geometry.GeometryError, match=match):
            geometry.load(path)

    fails(tmp_path / "none.stp", "no such file")
    fails(tmp_path, "no such file")
    bad = tmp_path / "bad.stp"
    for text in ("", "solid ascii stl"):
        bad.write_text(text)
        fails(bad, "not a STEP file")
    text = (ROOT / "samples/parts/T01_motor_shaft.stp").read_text()
    bad.write_text("ISO-10303-21;\nHEADER;\nrubbish")
    fails(bad, "damaged|no solid")
    bad.write_text(text[:len(text) // 2])
    fails(bad, "damaged|no solid")
    two, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(two)
    b.Add(two, box(0, 1, 0, 1, 0, 1))
    b.Add(two, box(5, 6, 0, 1, 0, 1))
    fails(write(two, bad), "2 solids")
    fails(write(build.explore(box(0, 1, 0, 1, 0, 1), TopAbs_FACE)[0], bad), "no solid")
    geometry.load(ROOT / "samples/parts/E01_tslot_sharp_pocket.stp")
    out = capfd.readouterr()
    assert out.out == "" and out.err == ""
