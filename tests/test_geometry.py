"""Geometry stage: reading, orientation, origin and faces, on the 12 samples and on parts made here."""
import json
import math
import re
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_NurbsConvert,
                                BRepBuilderAPI_Transform)
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeSphere
from OCP.GeomAbs import GeomAbs_C1
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Quaternion, gp_Trsf, gp_Vec
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_Writer
from OCP.ShapeCustom import ShapeCustom, ShapeCustom_RestrictionParameters
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound

from cncid import contracts as c
from cncid import geometry
from cncid.geometry import canonical, measure, step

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


def assert_same_geometry(a, b, tol=2e-3, area=0.01):
    """The same faces at the same place in the PART frame, whatever their order."""
    left = list(b["faces"])
    assert len(a["faces"]) == len(left)
    for f in a["faces"]:
        match = [g for g in left if g["surface"] == f["surface"] and abs(g["area"] - f["area"]) < area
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
    assert measure.rough_volume(part.shape) == pytest.approx(d["volume"], rel=1e-4)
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
    BRepMesh_IncrementalMesh(face, 0.5, False, 0.5, False)    # coarse will do: the point is put on the exact surface below
    loc = TopLoc_Location()
    t = BRep_Tool.Triangulation_s(face, loc)
    nodes = np.array([t.Node(k).Coord() for k in range(1, t.NbNodes() + 1)])
    tri = nodes[np.array([t.Triangle(i).Get() for i in range(1, t.NbTriangles() + 1)]) - 1]
    q = tri[np.argmax(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1))].mean(axis=0)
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


# Corners that stick out of the largest cylinder: round if most of the material is turned. (shape, radius or None for a box)
def _screw(head, length):
    return lambda: fuse(head(), turned([(0, -9), (8, -9), (8, -10 - length), (0, -10 - length)]))


def _hub(width, thick, radius, high):
    """A square flange with a round hub, bored right through."""
    a = width / 2
    return lambda: cut(fuse(box(-a, a, -a, a, -thick, 0), turned([(0, high), (radius, high), (radius, -1), (0, -1)])),
                       drill(1.2 * radius, (0, 0, high), DOWN, thick + high + 1))


def _low_hub(groove):
    bore = [(0, 11), (26, 11), *([(26, 6), (27.5, 6), (27.5, 3.8), (26, 3.8)] if groove else []), (26, -10), (18, -10), (18, -31), (0, -31)]
    return lambda: cut(_hub(90, 30, 35, 10)(), turned(bore))


def _lugs(length):
    """A ring of diameter 100 with three lugs of thickness 12 at its front end."""
    lugs = [prism([(35, -9), (62, -9, "r", 8.9), (62, 9, "r", 8.9), (35, 9)], (0, 0, -12), (math.cos(a), math.sin(a), 0), (0, 0, 1), 12)
            for a in np.radians((0, 120, 240))]
    return lambda: cut(fuse(turned([(0, 0), (50, 0), (50, -length), (0, -length)]), *lugs), drill(70, (0, 0, 0), DOWN, length + 1))


def _flats(depth):
    return lambda: cut(turned([(0, 0), (15, 0), (15, -80), (0, -80)]), box(-20, 20, depth, 20, -90, 1), box(-20, 20, -20, -depth, -90, 1))


HEXAGON = lambda: prism(_hex(15), (0, 0, -10), (1, 0, 0), (0, 0, 1), 10)
SQUARE = lambda: box(-12, 12, -12, 12, -10, 0)
BOUNDARY = {
    "hexagon screw": (_screw(HEXAGON, 50), 15),
    "hexagon screw, short": (_screw(HEXAGON, 15), 15),
    "square-head screw": (_screw(SQUARE, 60), 12 * math.sqrt(2)),
    "square flange, short hub": (_hub(100, 15, 30, 20), None),
    "square flange, long hub": (_hub(60, 8, 25, 60), 30 * math.sqrt(2)),
    "square plate, low boss": (_hub(100, 20, 45, 8), None),
    "square flange, hub half as wide as the corners": (_hub(80, 12, 30, 14), 40 * math.sqrt(2)),
    "the same beyond the largest bar": (_hub(180, 30, 70, 30), None),
    "oblong flange with a hub": (lambda: fuse(box(-40, 40, -28, 28, -12, 0), turned([(0, 20), (28, 20), (28, -1), (0, -1)])), None),
    "stub axle on a square shank": (lambda: fuse(box(-20, 20, -20, 20, -100, 0), turned([(0, 80), (12, 80), (18, 20), (18, -1), (0, -1)])), 20 * math.sqrt(2)),
    "square shank, short pin": (lambda: fuse(box(-20, 20, -20, 20, -100, 0), turned([(0, 40), (18, 40), (18, -1), (0, -1)])), None),
    "thick square flange, low hub": (_low_hub(False), None),
    "the same with a groove for a circlip": (_low_hub(True), 45 * math.sqrt(2)),
    "square block, big bore": (lambda: cut(box(-40, 40, -39, 39, -60, 0), drill(66, (0, 0, 0), DOWN, 70)), None),
    "ring as thin as its lugs": (_lugs(12), None),
    "long ring with lugs": (_lugs(60), 62),
    "shaft with two flats": (_flats(11), 15),
    "strip with rounded edges": (_flats(6), None),                      # the flats leave more than a third open
    "shaft with a long arm": (lambda: fuse(turned([(0, 0), (10, 0), (10, -100), (0, -100)]), box(0, 100, -8, 8, -10, 0)), None),
    "ball pin": (lambda: fuse(_ball(10), drill(8, (0, 0, 0), DOWN, 40)), 10),
}


def test_partly_turned_parts_say_so(tmp_path):
    d = geometry.load(write(clean(BOUNDARY["stub axle on a square shank"][0]()), tmp_path / "p.stp", tumbled(3)[0])).data
    o, z = d["orientation"], np.array(d["file_from_part"])[:, 2]
    assert o["method"] == "round_envelope" and "turned over 45% of the length" in o["reason"] and 0.5 < o["confidence"] < 0.7
    assert abs(z @ o["runner_up"]["axis_in_file"]) < 1e-6 and "block" in o["runner_up"]["reason"]       # the other choice is to mill it lying down
    d = geometry.load(write(clean(BOUNDARY["the same with a groove for a circlip"][0]()), tmp_path / "q.stp")).data
    assert "groove inside" in d["orientation"]["reason"]


def _ball(r):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    return BRepPrimAPI_MakeSphere(float(r)).Shape()


@pytest.mark.parametrize("name", BOUNDARY)
def test_round_or_not(name, tmp_path):
    make, radius = BOUNDARY[name]
    t, m = tumbled(7)
    d = geometry.load(write(clean(make()), tmp_path / "p.stp", t)).data
    e = d["envelope"]
    assert (e["kind"] == "cylinder") == (radius is not None), d["orientation"]
    if radius:
        off = angle(m[:, 2], np.array(d["file_from_part"])[:, 2])
        assert min(off, 180 - off) < 0.01
        assert e["radius"] == pytest.approx(radius, rel=0.01 if "lugs" in name else 1e-6)
        assert np.abs([f["box"] for f in d["faces"]]).reshape(-1, 3)[:, :2].max() <= e["radius"] + 1e-5


# Parts that are not round and must not stand on their end, or whose undersides hide from the ends. (shape, half the right axis)
def _jaw(length):
    """A long block with a slot along it and two holes in each end."""
    end = length / 2
    return lambda: cut(box(-22.5, 22.5, -end, end, -32, 0), box(-5, 5, -end - 1, end + 1, -8, 1),
                       *[drill(6.8, (x, s * end, -16), (0, -s, 0), 20, 118) for x in (-14, 14) for s in (-1, 1)])


def _ends_only(length):
    """A square bar with holes in its ends and nothing else."""
    return lambda: cut(box(-20, 20, -15, 15, -length, 0), *[drill(5, (x, 0, 0), DOWN, 15, 118) for x in (-12, 0, 12)],
                       drill(8, (0, 0, -length), (0, 0, 1), 20, 118))


def _cleat():
    horns = prism([(-20, -50), (20, -50), (20, -30, "r", 6), (85, -22, "r", 5), (85, -6, "r", 5), (20, 0), (-20, 0), (-85, -6, "r", 5),
                   (-85, -22, "r", 5), (-20, -30, "r", 6)], (0, 24, 0), (1, 0, 0), (0, -1, 0), 48)
    return cut(fuse(horns, box(-50, 50, -24, 24, -62, -50)), *[drill(9, (x, y, -50), DOWN, 13) for x in (-40, 40) for y in (-14, 14)])


LYING = {
    "long jaw": (_jaw(200), (0, 0, 1), False),
    "bar with work at its ends only": (_ends_only(130), (0, 1, 0), False),
    "short bar with work at its ends only": (_ends_only(75), (0, 0, 1), True),                  # low enough to stand
    "tall housing": (lambda: cut(box(-50, 50, -60, 60, -140, 0, r=6), box(-42, 42, -52, 52, -60, 1, r=8)), (0, 0, 1), True),
    "block with a tilted pocket": (lambda: cut(box(-50, 50, -35, 35, -50, 0), box(-51, 51, -6, 6, -12, 1), prism(
        [(-15, -12), (15, -12), (15, 12), (-15, 12)], (50, 0, 0), (0, 1, 0), (math.sin(0.5), 0, math.cos(0.5)), -30)), (0, 0, 1), False),
    # the outline leans in every other direction, though no end sees the neck of the hub
    "plate with a waisted hub": (lambda: cut(fuse(prism([(-50, -30), (50, -30, "r", 12), (35, 30, "r", 12), (-35, 30, "r", 12)], (0, 0, -12),
                                                       (1, 0, 0), (0, 0, 1), 12), turned([(0, 40), (24, 40), (24, 32), (14, 24, "r", 6),
                                                       (24, 8), (24, -1), (0, -1)])), drill(16, (0, 0, 40), DOWN, 60)), (0, 0, 1), False),
    "cleat": (_cleat, (0, 1, 0), False),                                                        # one outline from both ends
}


@pytest.mark.parametrize("name", LYING)
def test_lying_down_and_undercuts(name, tmp_path):
    make, axis, stands = LYING[name]
    t, m = tumbled(9)
    d = geometry.load(write(clean(make()), tmp_path / "p.stp", t)).data
    low, high = d["envelope"]["min"], d["envelope"]["max"]
    assert abs(m[:, :3] @ axis @ np.array(d["file_from_part"])[:, 2]) == pytest.approx(1, abs=1e-6), d["orientation"]
    assert (high[2] - low[2] > high[0] - low[0]) == stands
    second = np.array(d["orientation"]["runner_up"]["axis_in_file"])
    assert abs(second @ np.array(d["file_from_part"])[:, 2]) < 0.999    # another way up, not the other end of the same
    if name.startswith("long"):
        assert abs(second @ m[:, 1]) < 1e-6                             # and lying as well


def test_the_walls_of_a_section_stand_upright(tmp_path):
    """Both ends are cut 10 degrees off: their normals are flat faces, but in that direction every wall would lean."""
    tee = prism([(-25, 0), (25, 0), (25, 10, "r", 4), (6, 10, "r", 4), (6, 40), (-6, 40), (-6, 10, "r", 4), (-25, 10, "r", 4)],
                (0, 0, -50), (1, 0, 0), (0, 0, 1), 100)
    square = [(-60, -60), (60, -60), (60, 60), (-60, 60)]
    for up in (1, -1):
        tee = cut(tee, prism(square, (0, 20, 40 * up), (1, 0, 0), (0, 0.17, up), 40))
    t, m = tumbled(11)
    d = geometry.load(write(clean(tee), tmp_path / "p.stp", t)).data
    z = np.abs(m[:, :3].T @ np.array(d["file_from_part"])[:, 2])
    assert z.max() == pytest.approx(1, abs=1e-6), d["orientation"]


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


def test_axis_override_and_the_envelope(tmp_path):
    kind = lambda shape, axis: geometry.load(write(shape, tmp_path / "p.stp"), axis=axis).data["envelope"]
    screw = clean(BOUNDARY["hexagon screw"][0]())
    assert kind(screw, "Z")["radius"] == pytest.approx(15) and kind(screw, "-Z")["radius"] == pytest.approx(15)
    assert kind(screw, "X")["kind"] == "box"                            # across the turned axis nothing is round
    assert kind(clean(BOUNDARY["square flange, short hub"][0]()), "Z")["kind"] == "box"
    # A cross of two bars, the longer one about Z: each is round about its own axis only as far as the other lets it.
    cross = clean(fuse(turned([(0, 60), (20, 60), (20, -60), (0, -60)]), drill(20, (0, -24.5, 0), (0, 1, 0), 49.5)))
    assert kind(cross, None)["kind"] == "cylinder" and kind(cross, "Z")["radius"] == pytest.approx(math.hypot(25, 10), rel=0.05)
    assert kind(cross, "Y")["kind"] == "box"


# ---- what other CAD systems write

SPLINES = "stored as splines"


@pytest.mark.parametrize("ident", ["T02_bearing_sleeve", "X02_hex_fitting", "E02_freeform_core"])
def test_spline_surfaces_become_real_ones(ident, tmp_path):
    shape = build.read_step(ROOT / "samples" / PARTS[ident]["file"])
    d = geometry.load(write(BRepBuilderAPI_NurbsConvert(shape, True).Shape(), tmp_path / "p.stp")).data
    assert_same_geometry(sample(ident).data, d)
    assert d["volume"] == pytest.approx(PARTS[ident]["volume"], rel=1e-7) and SPLINES in d["warnings"][0]
    assert d["envelope"] == sample(ident).data["envelope"]


def test_approximated_splines(tmp_path):
    p = ShapeCustom_RestrictionParameters()
    p.ConvertCylindricalSurf = p.ConvertConicalSurf = p.ConvertPlane = True
    plain = clean(cut(box(-30, 30, -20, 20, -20, 0, r=5), drill(8, (10, 5, 0), DOWN, 12, tip=118), drill(9, (-12, 0, 0), DOWN, 21)))
    first = geometry.load(write(plain, tmp_path / "p.stp")).data
    shape = BRepBuilderAPI_NurbsConvert(plain, True).Shape()
    shape = ShapeCustom.BSplineRestriction_s(shape, 5e-4, 5e-4, 8, 60, GeomAbs_C1, GeomAbs_C1, True, True, p)
    part = geometry.load(write(shape, tmp_path / "p.stp"))
    assert SPLINES in part.data["warnings"][0]
    assert_same_geometry(first, part.data, area=0.1)
    kinds = {str(BRepAdaptor_Curve(TopoDS.Edge(e)).GetType()).split("_")[-1].split(":")[0] for e in build.explore(part.shape, TopAbs_EDGE)}
    assert kinds == {"Line", "Circle"}                                  # the edges too


def bare(shape, path):
    """A file without 2D curves, as many CAD systems write it: the reader has to draw them itself."""
    STEPControl_Writer()                                            # the setting is not known before
    assert Interface_Static.SetIVal_s("write.surfacecurve.mode", 0)
    try:
        return write(shape, path)
    finally:
        Interface_Static.SetIVal_s("write.surfacecurve.mode", 1)


def ball(tilt, at=(0, 0, 2), r=16.0):
    a = math.radians(tilt)
    return BRepPrimAPI_MakeSphere(gp_Ax2(gp_Pnt(*at), gp_Dir(0.8 * math.sin(a), 0.6 * math.sin(a), math.cos(a))), r).Shape()


def highest(part, surface):
    """Of the triangles on all faces of a kind, as every later stage sees them."""
    BRepMesh_IncrementalMesh(part.shape, 0.004, False, 0.2, True)
    out = []
    for f in part.data["faces"]:
        if f["surface"] == surface:
            t = BRep_Tool.Triangulation_s(part.faces[f["id"]], TopLoc_Location())
            out += [t.Node(i).Z() for i in range(1, t.NbNodes() + 1)]
    return max(out)


@pytest.mark.parametrize("tilt", [0, 30, 60, 75, 80, 82, 85, 90, 120])
def test_ball_shaped_hollow_whose_pole_lies_anywhere(tilt, tmp_path):
    """The reader's 2D curve of the rim was up to 3.7 mm wrong near the pole, or the file was refused as damaged."""
    plain = clean(cut(box(-20, 20, -20, 20, -20, 0), ball(tilt)))
    cap = 2 * math.pi * 16 * 14
    splines = BRepBuilderAPI_NurbsConvert(clean(cut(box(-20, 20, -20, 20, -20, 0), ball(0))), True).Shape()
    for path in (bare(plain, tmp_path / "a.stp"), write(splines, tmp_path / "b.stp", tumbled(tilt)[0]),
                 bare(BRepBuilderAPI_Transform(plain, tumbled(tilt)[0], True).Shape(), tmp_path / "c.stp")):
        part = geometry.load(path)
        assert [f["area"] for f in part.data["faces"] if f["surface"] == "sphere"] == [pytest.approx(cap, abs=0.01)]
        assert part.data["volume"] == pytest.approx(40 * 40 * 20 - math.pi * 14 ** 2 * (48 - 14) / 3, rel=1e-6)
        assert max(map(canonical.astray, part.faces.values())) < 1e-4 and highest(part, "sphere") < 1e-4
        assert not any("damage" in w or "miss" in w for w in part.data.get("warnings", []))


@pytest.mark.parametrize("tilt", [0, 45, 80, 90])
def test_other_faces_near_a_pole_or_a_tip(tilt, tmp_path):
    a, block = math.radians(tilt), box(-20, 20, -20, 20, -20, 0)
    tip = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, -3), gp_Dir(0.8 * math.sin(a), 0.6 * math.sin(a), math.cos(a) + 0.3)), 0.0, 9.0, 9.0).Shape()
    stud = cut(fuse(block, drill(8, (0, 0, 20), DOWN, 30), ball(tilt, (0, 0, 16), 8.0)), box(-20, 20, -20, 20, 21, 40))
    for shape in (cut(block, ball(tilt), drill(5, (3, 2, 0), DOWN, 25)), cut(block, ball(tilt, (18, 17, 2))), cut(block, tip), stud):
        shape = clean(shape)
        part = geometry.load(bare(shape, tmp_path / "p.stp"))
        assert part.data["volume"] == pytest.approx(measure.volume_and_centroid(shape)[0], rel=1e-6)
        assert len(part.faces) == len(build.explore(shape, TopAbs_FACE)) and max(map(canonical.astray, part.faces.values())) < 1e-3


def test_a_solid_whose_edges_run_beside_themselves_is_refused(tmp_path, monkeypatch):
    path = bare(clean(cut(box(-20, 20, -20, 20, -20, 0), ball(85))), tmp_path / "p.stp")
    monkeypatch.setattr(step, "recover", lambda solid: (solid, 0, False))
    with pytest.raises(geometry.GeometryError, match=r"miss each other by [1-9]\.\d+ mm"):
        geometry.load(path)


def test_nearly_a_cylinder_stays_free_form():
    t, h = (v.ravel() for v in np.meshgrid(np.linspace(0, 2, 15), np.linspace(-5, 5, 9)))
    for bulge, name in ((0.0, "Geom_CylindricalSurface"), (5e-4, "Geom_CylindricalSurface"), (0.05, "NoneType")):
        r = 10 + bulge * np.cos(3 * t)                                  # not round, so it is no torus or cone either
        dr = -3 * bulge * np.sin(3 * t)
        p = np.column_stack([r * np.cos(t), r * np.sin(t), h])
        n = np.column_stack([r * np.cos(t) + dr * np.sin(t), r * np.sin(t) - dr * np.cos(t), 0 * t])
        found = canonical.fit(p, n / np.linalg.norm(n, axis=1)[:, None])
        assert type(found and found[0]).__name__ == name


def test_split_faces_are_joined(tmp_path):
    whole = turned([(6, 0), (15, 0), (15, -40), (25, -40), (25, -50), (6, -50)])
    halves = fuse(cut(whole, box(-60, 0, -60, 60, -60, 10)), cut(whole, box(0, 60, -60, 60, -60, 10)))      # not cleaned
    assert len(build.explore(halves, TopAbs_FACE)) > 6
    d = geometry.load(write(halves, tmp_path / "p.stp")).data
    assert len(d["faces"]) == 6 and d["envelope"]["radius"] == 25 and d["file_from_part"][2][2] == 1


def compound(*shapes):
    out, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(out)
    for x in shapes:
        b.Add(out, x)
    return out


def test_assembly_of_one_part_at_an_offset(tmp_path):
    ident = "E01_tslot_sharp_pocket"
    solid = build.explore(build.read_step(ROOT / "samples" / PARTS[ident]["file"]), TopAbs_SOLID)[0]
    t, m = tumbled(8)
    old = Interface_Static.IVal_s("write.step.assembly")
    Interface_Static.SetIVal_s("write.step.assembly", 1)
    try:
        write(compound(compound(solid.Moved(TopLoc_Location(t)))), tmp_path / "p.stp")
    finally:
        Interface_Static.SetIVal_s("write.step.assembly", old)
    assert "NEXT_ASSEMBLY_USAGE" in (tmp_path / "p.stp").read_text()
    d = geometry.load(tmp_path / "p.stp").data
    want = c.frames.compose(m, sample(ident).data["file_from_part"])
    assert np.allclose(d["file_from_part"], want, atol=1e-5)
    assert_same_geometry(sample(ident).data, d)


def _block():
    return cut(box(0, 40, 0, 30, 0, 20), drill(10, (20, 15, 20), DOWN, 30))


def _triangle(z):
    m = BRepBuilderAPI_MakePolygon(*(gp_Pnt(x, y, z) for x, y in ((0, 0), (5, 0), (5, 5))), True)
    return m.Wire()


def test_things_beside_the_solid(tmp_path):
    d = geometry.load(write(compound(_block(), _triangle(50.0)), tmp_path / "p.stp")).data
    assert len(d["faces"]) == 7 and "warnings" not in d
    loose = BRepBuilderAPI_MakeFace(_triangle(60.0)).Face()
    d = geometry.load(write(compound(_block(), loose), tmp_path / "p.stp")).data
    assert len(d["faces"]) == 7 and d["warnings"] == ["1 loose surface(s) beside the solid were ignored"]


def _pushed(face, dx):
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(dx, dx, 0))
    return BRepBuilderAPI_Transform(face, t, True).Shape()


def test_loose_surfaces_are_sewn(tmp_path):
    faces = build.explore(_block(), TopAbs_FACE)
    d = geometry.load(write(compound(*faces), tmp_path / "p.stp")).data
    assert d["volume"] == pytest.approx(build.volume(_block())) and "sewn" in d["warnings"][0]
    d = geometry.load(write(compound(_pushed(faces[0], 0.004), *faces[1:]), tmp_path / "p.stp")).data       # a tiny gap
    assert d["volume"] == pytest.approx(build.volume(_block()), rel=1e-3)
    for bad in (faces[1:], [_pushed(faces[0], 0.1), *faces[1:]]):
        with pytest.raises(geometry.GeometryError, match="do not close up"):
            geometry.load(write(compound(*bad), tmp_path / "p.stp"))
    inside_out = step._sewn([TopoDS.Face(f.Reversed()) for f in faces])
    assert build.volume(inside_out) == pytest.approx(build.volume(_block()))


def test_a_mesh_fault_is_not_a_damaged_solid():
    """A hole that grazes a chamfer left four mesh edges of 0.0001 mm without a partner, and a sound file was refused."""
    mesh = object.__new__(measure.Mesh)

    def opening(points, tris):
        mesh.points, mesh.nodes = np.array(points, float), np.array(tris)
        mesh.corners = mesh.points[mesh.nodes]
        return mesh.opening()

    corners = [(0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10)]
    solid = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
    assert opening(corners, solid) == 0
    split = [*corners, (4, 0, 0)]                                       # a point on an edge that only one of two faces has
    assert opening(split, [(0, 2, 1), (0, 4, 3), (4, 1, 3), (1, 2, 3), (0, 3, 2)]) == 0
    near = [*corners, (4, 0, 0), (4.0002, 0, 0.0001)]                   # points too close together to be told apart safely
    assert opening(near, [(0, 2, 1), (0, 4, 3), (4, 5, 3), (5, 1, 3), (1, 2, 3), (0, 3, 2)]) < 0.01
    assert opening(corners, solid[1:]) == pytest.approx(20 + 200 ** 0.5)                    # a face is missing
    assert opening(corners, [(0, 1, 2), *solid[1:]]) == pytest.approx(2 * (20 + 200 ** 0.5))        # a face is inside out


def test_a_hole_that_grazes_a_chamfer_is_read(tmp_path):
    """The turned pin with a cross hole that ends in its chamfer, in many places; none of them may be refused."""
    for k in range(6):
        pin = turned([(0, 0), (10, 0, "c", 3), (10, -60), (0, -60)])
        pin = cut(pin, drill(5, (0, 20, -5.5 - 1e-4 * k), (0, -1, 0), 40))
        d = geometry.load(write(clean(pin), tmp_path / "p.stp", tumbled(20 + k)[0])).data
        assert d["volume"] == pytest.approx(build.volume(pin), rel=1e-5) and "warnings" not in d


def test_damage_is_not_passed_on(tmp_path):
    """Files spoilt in the text, so that no writer puts them right on the way."""
    text = (ROOT / "samples/parts/T03_belt_pulley.stp").read_text()
    volume = PARTS["T03_belt_pulley"]["volume"]

    def load(pattern, new, k=0):
        m = list(re.finditer(pattern, text))[k]
        (tmp_path / "p.stp").write_text(text[:m.start(1)] + new(m[1]) + text[m.end(1):])
        return geometry.load(tmp_path / "p.stp").data

    flip = lambda v: "F" if v == "T" else "T"
    for entity in ("ADVANCED_FACE", "FACE_BOUND"):                      # faces and borders turned round: the reader repairs that
        assert load(entity + r"\([^;]*\.([TF])\.\)", flip, 3)["volume"] == pytest.approx(volume, rel=1e-6)
    d = load(r"CYLINDRICAL_SURFACE\('',#\d+,([\d.]+)\)", lambda v: str(float(v) + 0.02))          # a gap of 0.02 mm
    assert "miss each other by up to 0.02" in d["warnings"][0]
    with pytest.raises(geometry.GeometryError, match="miss each other by 0.5"):
        load(r"CYLINDRICAL_SURFACE\('',#\d+,([\d.]+)\)", lambda v: str(float(v) + 0.5))
    silent = 0
    for k in range(0, len(re.findall("EDGE_CURVE", text)), 3):          # edges that run the wrong way: never a wrong volume
        try:
            silent += abs(load(r"EDGE_CURVE\([^;]*\.([TF])\.\)", flip, k)["volume"] / volume - 1) > 0.01
        except geometry.GeometryError as e:
            assert "damaged" in str(e) or "miss each other" in str(e) or "no volume" in str(e)
    assert silent == 0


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
    one = box(0, 1, 0, 1, 0, 1)
    fails(write(compound(one, box(5, 7, 0, 1, 0, 1)), bad), "2 solids")
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(5, 0, 0))
    fails(write(compound(one, one.Moved(TopLoc_Location(t)), box(0, 1, 5, 6, 0, 1)), bad), "3 identical solids")
    fails(write(_triangle(0.0), bad), "only wires or points")
    fails(write(build.explore(box(0, 1, 0, 1, 0, 1), TopAbs_FACE)[0], bad), "1 surface.*do not close up")
    geometry.load(ROOT / "samples/parts/E01_tslot_sharp_pocket.stp")
    out = capfd.readouterr()
    assert out.out == "" and out.err == ""


def test_a_cone_placed_at_its_tip(tmp_path):
    """STEP allows a cone whose location is its tip, with radius 0 there; the part file needs a real radius."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    tip = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, 9), gp_Dir(0, 0, -1)), 0.0, 60.0, 60.0).Shape()      # 45 degrees, tip at Z9
    rod = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, -1)), 10.0, 40.0).Shape()
    build.write_step(BRepAlgoAPI_Common(rod, tip).Shape(), tmp_path / "rod.stp", "MM", "AP214IS")         # a 1 mm chamfer
    data = geometry.load(tmp_path / "rod.stp").data
    (cone,) = [f for f in data["faces"] if f["surface"] == "cone"]
    where = abs(cone["origin"][2] - min((f["origin"][2] for f in data["faces"] if f["surface"] == "plane"), key=lambda z: abs(z - cone["origin"][2])))
    assert cone["half_angle"] == pytest.approx(45) and cone["radius"] == pytest.approx(9 + where, abs=1e-6)
