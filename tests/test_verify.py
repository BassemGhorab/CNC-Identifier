"""The verifier: complete, correct toolpaths pass, and every deliberate fault is caught with the right kind and size.

The toolpaths are written here, from the design dimensions, so that they are independent of the toolpath stages."""
import copy
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import shapely

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "samples"))

import build  # noqa: E402
import cad  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform  # noqa: E402
from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere  # noqa: E402
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf  # noqa: E402
from OCP.Interface import Interface_Static  # noqa: E402
from OCP.STEPControl import STEPControl_Writer  # noqa: E402
from OCP.TopAbs import TopAbs_FACE  # noqa: E402
from OCP.TopoDS import TopoDS  # noqa: E402

from cncid import contracts as c  # noqa: E402
from cncid import verify  # noqa: E402
from cncid.verify import milling, openings, simulate, surface  # noqa: E402

B0 = {"B": 0, "C": 0}



@pytest.fixture(autouse=True)
def fewer_points(request, monkeypatch):
    """A third of the points is enough for faults as big as these, and three times as fast."""
    if request.node.name not in ("test_correct_pin_passes", "test_correct_plate_passes", "test_small_local_dig", "test_a_dig_smaller_than_the_point_spacing"):
        monkeypatch.setattr(surface, "TARGET", 40000)


# -- parts ----------------------------------------------------------------------------------------------------------


def as_part(ident, shape):
    return c.Part({"id": ident}, shape, {f"f{i}": TopoDS.Face(f) for i, f in enumerate(build.explore(shape, TopAbs_FACE), 1)})


def solid_of(ident):
    m = next(p for p in json.loads((ROOT / "samples/manifest.json").read_text())["parts"] if p["id"] == ident)
    t = gp_Trsf()
    t.SetValues(*[v for row in m["file_from_truth"] for v in row])
    return BRepBuilderAPI_Transform(build.read_step(ROOT / "samples" / m["file"]), t.Inverted(), True).Shape()


@lru_cache
def sample(ident):
    return as_part(ident, solid_of(ident)), c.load(ROOT / "examples" / ident / "features.json")


def features(part, **rules):
    """Hand-made features.json: name -> rule(points of a face); a face goes to the first rule that holds for all its points."""
    s = surface.sample(part.shape, part.faces, target=2000, least=40)
    got = {k: [] for k in rules}
    for k, i in enumerate(s.ids):
        got[next(n for n, rule in rules.items() if rule(s.pts[s.face == k]).all())].append(i)
    return {"features": [{"id": k, "type": "pocket", "faces": v} for k, v in got.items()], "unrecognised": []}


# -- records --------------------------------------------------------------------------------------------------------


def rapid(*p):
    return {"rec": "rapid", "p": list(p)}


def line(*p):
    return {"rec": "line", "p": list(p), "f": 1}


def arc(p, centre, ccw, axis="z"):
    return {"rec": "arc", "p": list(p), "f": 1, "centre": list(centre), "axis": axis, "ccw": ccw}


def cycle(at, bottom, clear=2.0):
    return {"rec": "cycle", "kind": "drill", "clear": clear, "bottom": bottom, "f": 1, "at": [list(q) for q in at]}


def program(stock, setups, tools, ops):
    """ops: (number, setup, tool, mode, type, features, moves[, plane])"""
    out = [{"rec": "program", "contract": "cnci/1", "part": "test", "units": "mm", "stock": stock}]
    out += [{"rec": "setup", "id": i, "setup_from_part": m, "spindle": "main", "holding_z": [-900, -901]} for i, m in setups.items()]
    slim = lambda t: {"stickout": 60, "holder_dia": 12} if "dia" in t else {}
    out += [{"rec": "tool", "catalogue": "TEST", "name": t["kind"], "t": i, **slim(t), **t} for i, t in tools.items()]
    for n, setup, t, mode, kind, feats, moves, *plane in ops:
        out += [{"rec": "op", "n": n, "name": kind.upper(), "type": kind, "mode": mode, "setup": setup, "features": feats, "t": t,
                 "plane": plane[0] if plane else B0, "feed_unit": "mm/min", "rpm": 1000}, *moves, {"rec": "end_op"}]
    return c.check_records(out)


def change(records, n, edit):
    """A copy with the moves of operation n replaced by edit(moves); None drops the operation."""
    out = copy.deepcopy(records)
    i = next(k for k, r in enumerate(out) if r["rec"] == "op" and r["n"] == n)
    j = next(k for k in range(i, len(out)) if out[k]["rec"] == "end_op")
    out[i:j + 1] = [out[i], *edit(out[i + 1:j]), out[j]] if edit else []
    return out


def retool(records, t, **fields):
    return [{**r, **fields} if r["rec"] == "tool" and r["t"] == t else r for r in records]


def feature(v, name):
    return next(f for f in v["features"] if f["id"] == name)


def kinds(v):
    return {h["kind"] for h in v["collisions"]}


# -- turning --------------------------------------------------------------------------------------------------------

CNMG = {"kind": "turn_od", "tip": [-1, -1], "nose_r": 0.8, "insert_angle": 80, "lead_angle": 95, "edge_len": 12}
DNMG = {"kind": "turn_od", "tip": [-1, -1], "nose_r": 0.4, "insert_angle": 55, "lead_angle": 93, "edge_len": 11}


def groover(width, nose=0.02):
    return {"kind": "groove_od", "tip": [-1, -1], "nose_r": nose, "width": width, "max_depth": 3}


def rough(profile, x0, z_end, leave=0.4, step=2.0):
    """Straight passes over a profile (radius, z) that only grows towards -Z."""
    moves, x = [rapid(x0 + 3, 0, 5)], x0 - step
    while x > 0.5:
        hit = next((z for q, z in profile if q + leave > x + 1e-9), None)
        stop = max(z_end, hit + 0.2) if hit is not None else z_end
        if stop < 0:
            moves += [rapid(x, 0, 2), line(x, 0, stop), line(x + 1, 0, stop + 1), rapid(x + 1, 0, 2)]
        x -= step
    return moves + [rapid(x0 + 3, 0, 5)]


def finish(profile, x0, r=0.4):
    """One pass along a profile, with nose radius compensation worked out by offsetting it."""
    solid = shapely.Polygon([(-9, profile[0][1]), *profile, (99, profile[-1][1]), (99, -999), (-9, -999)])
    ring = np.array(solid.buffer(r, quad_segs=90).exterior.coords)
    ring = ring if shapely.LinearRing(ring).is_ccw else ring[::-1]
    path = shapely.LineString(np.vstack([ring, ring])).intersection(
        shapely.box(min(x for x, _ in profile) - 2, profile[-1][1], x0 + 2, profile[0][1] + r + 1e-6))
    path = shapely.line_merge(path)
    best = max(getattr(path, "geoms", [path]), key=lambda g: g.length)
    pts = np.array(best.coords)
    pts = pts[::-1] if pts[0][1] < pts[-1][1] else pts
    pts = pts - r                                                   # nose centre -> imaginary tip, tip [-1, -1]
    return [rapid(x0 + 3, 0, 5), rapid(pts[0][0], 0, 2), *[line(x, 0, z) for x, z in pts.tolist()], line(x0 + 1, 0, pts[-1][1]),
            rapid(x0 + 3, 0, 5)]


def facing(x0):
    return [rapid(x0 + 3, 0, 5), rapid(x0 + 3, 0, 0), line(-0.8, 0, 0), line(-0.8, 0, 2), rapid(x0 + 3, 0, 5)]


def groove(x0, z, r):
    return [rapid(x0 + 3, 0, 5), rapid(x0 + 3, 0, z), line(r, 0, z), rapid(x0 + 3, 0, z), rapid(x0 + 3, 0, 5)]


def bend(cx, cz, r, a0, a1, n=60):
    return [(cx + r * math.cos(math.radians(a)), cz + r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n + 1)]


K = 0.4 * (1 - math.tan(math.radians(22.5)))                        # how far a 0.4 nose shifts the tip on a 45 degree chamfer
PIN = [(9, 0), (10, -1), (10, -19), *bend(11, -19, 1, 180, 270), (15, -20), (15, -40)]


@lru_cache
def pin():
    """Diameter 20 and 30, chamfer, 1 mm fillet, a 2 x 1 mm groove; front and back faced."""
    shape = cad.clean(cad.turned([(0, 0), (10, 0, "c", 1), (10, -20, "r", 1), (15, -20), (15, -28), (14, -28), (14, -30), (15, -30),
                                  (15, -40), (0, -40)]))
    part = as_part("pin", shape)
    feats = features(part, F1=lambda p: p[:, 2] > -1e-6, F2=lambda p: p[:, 2] > -20.001,
                     F3=lambda p: (p[:, 2] < -27.999) & (p[:, 2] > -30.001), F5=lambda p: p[:, 2] < -39.999, F4=lambda p: p[:, 2] < -19)
    stock = {"form": "round_bar", "dia": 34, "z": [2, -60]}
    rec = program(stock, {1: c.frames.IDENTITY}, {1: CNMG, 2: DNMG, 3: groover(2), 4: {**groover(3), "kind": "cutoff", "max_depth": 18}}, [
        (1, 1, 1, "turn", "face_turn", ["F1"], facing(17)),
        (2, 1, 1, "turn", "od_rough", ["F2", "F4"], rough(PIN, 17, -45, step=1.3)),
        (3, 1, 2, "turn", "od_finish", ["F2", "F4"], [
            rapid(20, 0, 5), rapid(7 - K, 0, 2), line(9 - K, 0, 0), line(10, 0, -1 - K), line(10, 0, -19.4),
            arc((10.6, 0, -20), (10.6, 0, -19.4), False, "y"), line(15, 0, -20), line(15, 0, -45), line(18, 0, -45), rapid(20, 0, 5)]),
        (4, 1, 3, "turn", "od_groove", ["F3"], groove(17, -30, 14)),
        (5, 1, 4, "turn", "cutoff", ["F5"], groove(17, -43, -0.1))])
    return part, feats, rec


@lru_cache
def shaft():
    """T01, turned over for the second side. Its sharp corners keep the nose radius of the tool."""
    part, feats = sample("T01_motor_shaft")
    front = [(9, 0), (10, -1), (10, -30), (14, -30), (15, -31), *bend(16, -69, 1, 180, 270), (19, -70), (20, -71), (20, -112)]
    back = [(14, 0), (15, -1), *bend(16, -49, 1, 180, 270), (19, -50), (20, -51), (20, -52)]
    fronts, backs = ["F2", "F3", "F4", "F8", "F9", "F10", "F13"], ["F5", "F11", "F12", "F14"]
    rec = program({"form": "round_bar", "dia": 45, "z": [2, -162]}, {1: c.frames.IDENTITY, 2: c.frames.flip(160)},
                  {1: CNMG, 2: DNMG, 3: groover(1.6)}, [
        (1, 1, 1, "turn", "face_turn", ["F1"], facing(22.5)), (2, 1, 1, "turn", "od_rough", fronts, rough(front, 22.5, -112)),
        (3, 1, 2, "turn", "od_finish", fronts, finish(front, 22.5)), (4, 1, 3, "turn", "od_groove", ["F6"], groove(22.5, -61.6, 14.3)),
        (5, 2, 1, "turn", "face_turn", ["F7"], facing(22.5)), (6, 2, 1, "turn", "od_rough", backs, rough(back, 22.5, -52)),
        (7, 2, 2, "turn", "od_finish", backs, finish(back, 22.5))])
    return part, feats, rec


# -- milling --------------------------------------------------------------------------------------------------------

def ring(x, y, r, z, ccw=True):
    """Closed path round a 2x by 2y rectangle with corner radius r, from the middle of its lower side."""
    a, b = x - r, y - r
    turns = [((a, -y), (x, -b), (a, -b)), ((x, b), (a, y), (a, b)), ((-a, y), (-x, b), (-a, b)), ((-x, -b), (-a, -y), (-a, -b))]
    if not ccw:
        turns = [(q, p, m) for p, q, m in reversed(turns)]
    out = []
    for p, q, m in turns:
        out += [line(*p, z), arc((*q, z), (*m, z), ccw)]
    return out + [line(0, -y, z)]


def face_passes(z):
    return [m for y in (34, 0, -34) for m in (rapid(-110, y, 20), rapid(-110, y, z), line(110, y, z), rapid(110, y, 20))]


def contour():
    out = [rapid(0, -80, 20)]
    for z in (-7, -14, -20.5):
        out += [rapid(0, -80, z), line(0, -58, z), *ring(83, 58, 18, z, ccw=False), rapid(0, -80, z)]
    return out + [rapid(0, -80, 20)]


def pocket(floor=-10.0, wall=0.0, levels=(-3.5, -7)):
    out, z0 = [rapid(-14, 0, 20), rapid(-14, 0, 1)], 0
    out.append(line(-14, 0, 0))
    for z in (*levels, floor):
        out += [line(14, 0, z), line(-14, 0, z), line(18, 0, z), line(-18, 0, z)]
        for x, y, r in ((18, 3, .5), (22, 7, .5), (26, 11, .5), (30 + wall, 15 + wall, 1)):
            out += [line(0, -y, z), *ring(x, y, r, z)]
        out += [line(0, 0, z), line(-14, 0, z)]
    return out + [rapid(-14, 0, 20)]


HOLES = [(x, y) for x in (-60, 60) for y in (-37, 37)]


def counterbores(depth=8.6):
    out = []
    for x, y in HOLES:
        out += [rapid(x + 2.5, y, 20), rapid(x + 2.5, y, 0.5), arc((x + 2.5, y, -depth / 2), (x, y, 0.5), True),
                arc((x + 2.5, y, -depth), (x, y, 0), True), arc((x + 2.5, y, -depth), (x, y, 0), True), line(x, y, -depth), rapid(x, y, 20)]
    return out


def drilling(at, bottom):
    return [rapid(*at[0], 20), cycle(at, bottom), rapid(*at[-1], 20)]


PLATE_TOOLS = {1: {"kind": "face_mill", "dia": 50, "corner_r": 0.8, "flute_len": 8}, 2: {"kind": "end_mill", "dia": 16, "corner_r": 0, "flute_len": 32, "stickout": 45},
               3: {"kind": "end_mill", "dia": 10, "corner_r": 0, "flute_len": 22, "stickout": 35}, 4: {"kind": "drill", "dia": 9, "point_angle": 118, "flute_len": 81},
               5: {"kind": "drill", "dia": 8, "point_angle": 118, "flute_len": 75}}
TIP8 = 4 / math.tan(math.radians(59))


@lru_cache
def plate():
    part, feats = sample("M01_mounting_plate")
    stock = c.load(ROOT / "examples/M01_mounting_plate/plan.json")["stock"]
    over = [m for z in (11, 9, 7, 5, 3, 1, 0) for m in face_passes(z)]
    return part, feats, program({**stock, "min": [-80, -55, -33]}, {1: c.frames.IDENTITY, 2: c.frames.flip(20)}, PLATE_TOOLS, [
        (1, 1, 1, "mill", "face_mill", ["F1"], face_passes(0)), (2, 1, 2, "mill", "contour_finish", ["F2"], contour()),
        (4, 1, 3, "mill", "pocket_rough", ["F3"], pocket()), (6, 1, 4, "mill", "drill", ["F4"], drilling(HOLES, -23.5)),
        (7, 1, 3, "mill", "bore_mill", ["F4"], counterbores()), (8, 1, 5, "mill", "drill", ["F5"], drilling([(-60, 0), (60, 0)], -15 - TIP8)),
        (9, 2, 1, "mill", "face_mill", ["F6"], over)])


# -- correct paths ----------------------------------------------------------------------------------------------------


def test_correct_pin_passes():
    v = verify.run(*pin())
    assert v["passed"], v
    assert v["tolerance"] == 0.02 and v["uncut"]["max"] < 0.012 and v["gouge"]["max"] < 0.002


def test_correct_plate_passes():
    v = verify.run(*plate())
    assert v["passed"], v
    assert v["uncut"]["max"] < 0.002 and v["gouge"]["max"] < 0.005 and v["uncut"]["volume"] < 1


def test_shaft_passes_and_lists_its_sharp_corners():
    part, feats, rec = shaft()
    v = verify.run(part, feats, rec)
    assert v["passed"], v
    assert v["gouge"]["max"] < 0.002 and v["uncut"]["max"] < 0.012
    (corner,) = v["corners"]                                        # the 0.02 mm corners of the groove are within the tolerance
    assert corner["feature"] == "F2" and corner["radius"] == pytest.approx(0.4, abs=0.003)
    assert corner["at"] == pytest.approx([10, 0, -30], abs=1e-3)
    assert v["info"]["corner_uncut_volume"] == pytest.approx(0.16 * (1 - math.pi / 4) * 2 * math.pi * 10, rel=0.03)
    v = verify.run(part, feats, retool(rec, 3, nose_r=0.1))         # as the catalogue's insert
    assert v["passed"] and sorted(k["feature"] for k in v["corners"]) == ["F2", "F6", "F6"]


def test_bigger_fillets_and_thin_layers_fail_at_a_sharp_corner():
    part, feats, rec = shaft()
    front = [(9, 0), (10, -1), (10, -30), (14, -30), (15, -31), *bend(16, -69, 1, 180, 270), (19, -70), (20, -71), (20, -112)]
    back = [(14, 0), (15, -1), *bend(16, -49, 1, 180, 270), (19, -50), (20, -51), (20, -52)]
    passes = lambda nose, prof: retool(change(change(rec, 3, lambda ms: finish(prof, 22.5, r=nose)), 7, lambda ms: finish(back, 22.5, r=nose)), 2, nose_r=nose)
    v = verify.run(part, feats, passes(0.8, front))
    assert not v["passed"] and [f["id"] for f in v["features"] if not f["passed"]] == ["F2"] and not v["corners"]
    assert feature(v, "F2")["uncut"] == pytest.approx(0.8 * (math.sqrt(2) - 1), abs=0.005)
    v = verify.run(part, feats, passes(0.45, front))
    assert not v["passed"] and not v["corners"]
    for corner in ((10.17, -30), (10, -29.83)):                     # 0.17 mm on the cylinder; on the shoulder
        prof = [(9, 0), (10, -1), (corner[0], -1 - corner[0] + 10), corner, (14, corner[1]), *front[4:]]
        v = verify.run(part, feats, passes(0.4, prof))
        assert not v["passed"] and not feature(v, "F2")["passed"] and feature(v, "F2")["uncut"] == pytest.approx(0.25, abs=0.1), corner


def v_groove(opening, bends):
    """(solid, half-section, one wall) of a V turned into a 24 mm bar down to radius 10 at Z-20. A wall is flat (0) or an arc:
    bends > 0 hollow, < 0 round, with that radius."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt
    walls = []
    for side, bend in zip((1, -1), bends):                          # from the corner outwards
        h = math.radians(opening / 2)
        out, air = np.array([math.cos(h), side * math.sin(h)]), np.array([math.sin(h), -side * math.cos(h)])
        t = np.linspace(0, 1, 400)
        if bend:
            pts = [np.array([10, -20]) + abs(bend) * (math.sin(a) * out + math.copysign(1 - math.cos(a), bend) * air) for a in t]
        else:
            pts = [np.array([10, -20]) + 12 * a * out for a in t]
        n = next(k for k, q in enumerate(pts) if q[0] >= 12)
        lo, hi = t[n - 1], t[n]
        f = lambda a: (np.array([10, -20]) + (abs(bend) * (math.sin(a) * out + math.copysign(1 - math.cos(a), bend) * air) if bend else 12 * a * out))
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if f(mid)[0] >= 12 else (mid, hi)
        walls.append([f(a) for a in np.linspace(0, hi, 200)])
    up, down = walls
    pnt = lambda q: gp_Pnt(float(q[0]), 0, float(q[1]))
    wire, seg = BRepBuilderAPI_MakeWire(), lambda a, b: BRepBuilderAPI_MakeEdge(pnt(a), pnt(b)).Edge()
    curve = lambda w, bend: (BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(pnt(w[0]), pnt(w[100]), pnt(w[-1])).Value()).Edge() if bend else seg(w[0], w[-1]))
    for e in (seg((0, 0), (12, 0)), seg((12, 0), up[-1]), curve(up[::-1] if not bends[0] else up, bends[0]), curve(down, bends[1]),
              seg(down[-1], (12, -40)), seg((12, -40), (0, -40)), seg((0, -40), (0, 0))):
        wire.Add(e)
    solid = BRepPrimAPI_MakeRevol(BRepBuilderAPI_MakeFace(wire.Wire()).Face(), gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))).Shape()
    return solid, shapely.Polygon([(-9, 5), (12, 5), *up[::-1], *down[1:], (12, -45), (-9, -45)]), shapely.LineString(up)


@pytest.mark.parametrize("bends", [(0, 0), (16, 0), (-20, 16)])
@pytest.mark.parametrize("opening", [40, 53, 90, 120])
def test_corner_fillet_between_real_faces(opening, bends):
    solid, section, wall = v_groove(opening, bends)
    part = as_part("vee", solid)
    feats = features(part, F1=lambda p: p[:, 2] < 9)

    def run(nose, shape=section):
        ring = np.array(shape.buffer(nose, quad_segs=90).exterior.coords)
        path = shapely.line_merge(shapely.LineString(np.vstack([ring[:-1], ring])).intersection(shapely.box(9, -30, 14, -10)))
        pts = np.array(max(getattr(path, "geoms", [path]), key=lambda g: g.length).coords) - nose
        pts = pts[::-1] if pts[0][1] < pts[-1][1] else pts
        tool = {**DNMG, "nose_r": nose, "insert_angle": 20, "lead_angle": 80, "edge_len": 9}
        return verify.run(part, feats, program({"form": "round_bar", "dia": 24, "z": [0, -40]}, {1: c.frames.IDENTITY}, {1: tool}, [
            (1, 1, 1, "turn", "od_finish", ["F1"], [rapid(20, 0, 5), rapid(20, 0, pts[0][1]), *[line(x, 0, z) for x, z in pts.tolist()], rapid(20, 0, pts[-1][1]),
                                                  rapid(20, 0, 5)])]))
    v = run(0.4)
    assert v["passed"], v
    assert [k["radius"] for k in v["corners"]] == [pytest.approx(0.4, abs=0.004)] and v["uncut"]["max"] < 0.005
    assert run(0.2)["passed"]
    for nose in (0.5, 0.8):
        v = run(nose)
        assert v["safe"] and not v["passed"] and not v["corners"], nose
    v = run(0.4, section.union(wall.buffer(0.15)))                  # a layer left on one wall
    assert v["safe"] and not v["passed"] and v["uncut"]["max"] > 0.14


def test_corner_cut_short_by_a_hexagon():
    """Only slivers of the turned corner are left between the flats: the same 0.4 fillet, though the edge itself shows less of it."""
    ways = [(math.cos(math.radians(60 * k)), math.sin(math.radians(60 * k)), 0.0) for k in range(6)]
    solid = cad.cut(cad.turned([(0, 0), (8, 0), (8, -20), (12, -20), (12, -40), (0, -40)]),
                    *[cad.prism([(-11, -20), (10, -20), (10, 20), (-11, 20)], tuple(7 * v for v in w[:2]) + (-10,), (0, 0, -1), w, 9) for w in ways])
    part = as_part("hex", cad.clean(solid))
    feats = features(part, F1=lambda p: p[:, 2] < 9)

    def run(nose):
        tools = {1: {**DNMG, "nose_r": nose}, 2: {"kind": "end_mill", "dia": 10, "corner_r": 0, "flute_len": 22}}
        ops = [(1, 1, 1, "turn", "od_finish", ["F1"], finish([(8, 0), (8, -20), (12, -20), (12, -45)], 12, r=nose))]
        for n, w in enumerate(ways, 2):
            plane = c.frames.plane_for([-v for v in w])
            to = lambda along, z: c.frames.point(c.frames.plane_from_setup(plane), np.array(w) * 7 + along * np.array([-w[1], w[0], 0]) + [0, 0, z]).tolist()
            moves = []
            for z in (-3, -9, -15):
                a, b = to(-20, z), to(20, z)
                moves += [rapid(*a[:2], 40), rapid(*a), line(*b), rapid(*b[:2], 40)]
            ops.append((n, 1, 2, "mill", "contour_finish", ["F1"], moves, plane))
        return verify.run(part, feats, program({"form": "round_bar", "dia": 24, "z": [0, -40]}, {1: c.frames.IDENTITY}, tools, ops))
    v = run(0.4)
    assert v["passed"] and len(v["corners"]) == 6 and all(k["radius"] == pytest.approx(0.4, abs=0.01) for k in v["corners"]), v
    v = run(0.6)
    assert v["safe"] and not v["passed"]


def test_a_radius_in_the_design_gets_no_allowance():
    part, feats, rec = pin()
    sharp = [rapid(20, 0, 5), rapid(7 - K, 0, 2), line(9 - K, 0, 0), line(10, 0, -1 - K), line(10, 0, -19.1), line(10.9, 0, -20),
             line(15, 0, -20), line(15, 0, -45), line(18, 0, -45), rapid(20, 0, 5)]
    v = verify.run(part, feats, change(rec, 3, lambda ms: sharp))   # a 45 degree cut across the 1 mm fillet
    assert not v["passed"] and not v["corners"] and 0.02 < feature(v, "F2")["uncut"] < 0.5


def test_the_hand_made_examples_are_incomplete_and_say_so():
    for ident in ("T01_motor_shaft", "M01_mounting_plate"):
        v = verify.run(*sample(ident), c.load(ROOT / "examples" / ident / f"{ident}.cnci"))
        assert not v["passed"] and v["gouge"]["max"] < 0.002


# -- faults in turning --------------------------------------------------------------------------------------------------


def test_wrong_nose_radius_in_the_compensation():
    part, feats, rec = pin()
    v = verify.run(part, feats, retool(rec, 2, nose_r=0.8))
    assert not v["passed"]                                          # on a 45 degree line the nose sits (sqrt 2 - 1) x dr too far out
    assert feature(v, "F2")["uncut"] == pytest.approx(0.4 * (math.sqrt(2) - 1), abs=0.01)
    v = verify.run(part, feats, retool(rec, 2, nose_r=0.2))
    assert feature(v, "F2")["gouge"] == pytest.approx(0.2 * (math.sqrt(2) - 1), abs=0.01)


def test_turned_too_deep_and_too_shallow():
    part, feats, rec = pin()
    shift = lambda dx: change(rec, 4, lambda ms: [{**m, "p": [14 + dx if m["rec"] == "line" else m["p"][0], *m["p"][1:]]} for m in ms])
    v = verify.run(part, feats, shift(-0.1))
    assert not v["passed"] and feature(v, "F3")["gouge"] == pytest.approx(0.1, abs=0.002) and "operation 4" in feature(v, "F3")["note"]
    assert v["gouge"]["volume"] == pytest.approx(0.1 * 2 * math.pi * 14 * 2, rel=0.1)
    assert feature(verify.run(part, feats, shift(0.05)), "F3")["uncut"] == pytest.approx(0.05, abs=0.005)
    assert verify.run(part, feats, shift(0.004))["passed"]


def test_skipped_groove():
    part, feats, rec = pin()
    v = verify.run(part, feats, change(rec, 4, None))
    assert [f["id"] for f in v["features"] if not f["passed"]] == ["F3"]
    assert feature(v, "F3")["uncut"] == pytest.approx(1, abs=0.01) and "no operation" in feature(v, "F3")["note"]
    assert v["uncut"]["volume"] == pytest.approx(math.pi * (15 ** 2 - 14 ** 2) * 2, rel=0.35)


def test_wrong_arc_direction_in_turning():
    part, feats, rec = pin()
    v = verify.run(part, feats, change(rec, 3, lambda ms: [{**m, "ccw": True} if m["rec"] == "arc" else m for m in ms]))
    assert not v["passed"]                                          # 270 degrees through the air: the fillet is left
    assert feature(v, "F2")["uncut"] == pytest.approx(math.hypot(.707 - .6, .707) - .4, abs=0.02)


def test_turning_rapid_through_stock():
    part, feats, rec = pin()
    v = verify.run(part, feats, change(rec, 2, lambda ms: [ms[0], rapid(16, 0, 2), rapid(16, 0, -30), *ms]))
    assert not v["passed"] and [(h["op"], h["kind"]) for h in v["collisions"]] == [(2, "rapid_in_material"), (2, "dogleg_in_material")]
    assert v["collisions"][0]["info"]["depth"] == pytest.approx(1, abs=0.1)


def test_groove_deeper_than_its_insert_and_cut_too_wide():
    part, feats, rec = pin()
    assert "beyond_insert" in kinds(verify.run(part, feats, retool(rec, 4, max_depth=10)))
    assert feature(verify.run(part, feats, retool(rec, 3, width=2.2)), "F3")["gouge"] == pytest.approx(0.2, abs=0.01)


def test_back_edge_of_the_insert_gouges():
    slope = 3 / math.tan(math.radians(20))                          # goes down at 20 degrees: more than 5, less than 32
    profile = [(15, 0), (15, -8), (12, -8 - slope), (12, -22), (15, -25), (15, -40)]
    part = as_part("waist", cad.clean(cad.turned([(0, 0), *profile, (0, -40)])))
    feats = features(part, F1=lambda p: p[:, 2] < 9)
    stock = {"form": "round_bar", "dia": 32, "z": [0, -40]}
    run = lambda tool: verify.run(part, feats, program(stock, {1: c.frames.IDENTITY}, {1: tool}, [
        (1, 1, 1, "turn", "od_finish", ["F1"], finish(profile[:-1] + [(15, -45)], 16))]))
    good, bad = run(DNMG), run({**CNMG, "nose_r": 0.4})
    assert good["passed"], good
    assert not bad["passed"] and bad["gouge"]["max"] > 1 and "back edge" in feature(bad, "F1")["note"]


def test_boring_and_a_bar_too_big_for_the_hole():
    part = as_part("ring", cad.clean(cad.turned([(8, 0), (20, 0), (20, -20), (8, -20)])))
    feats = features(part, F1=lambda p: p[:, 2] < 9)
    bar = {"kind": "turn_id", "tip": [1, -1], "nose_r": 0.4, "insert_angle": 55, "lead_angle": 93, "edge_len": 7, "min_bore": 13, "shank_dia": 10, "stickout": 40}
    rec = program({"form": "round_bar", "dia": 40, "z": [0, -20]}, {1: c.frames.IDENTITY},
                  {1: {"kind": "drill", "dia": 14, "point_angle": 118, "flute_len": 60}, 2: bar}, [
        (1, 1, 1, "turn", "drill", ["F1"], drilling([(0, 0)], -25)),
        (2, 1, 2, "turn", "id_finish", ["F1"], [rapid(6, 0, 5), rapid(8, 0, 2), line(8, 0, -21), line(7.5, 0, -21), rapid(7.5, 0, 5)])])
    v = verify.run(part, feats, rec)
    assert v["passed"], v
    assert kinds(verify.run(part, feats, retool(rec, 2, min_bore=16.5))) == {"bore_too_small"}
    assert "beyond_insert" in kinds(verify.run(part, feats, change(rec, 1, None)))


# -- faults in milling --------------------------------------------------------------------------------------------------


def test_pocket_too_deep_and_wall_gouged():
    part, feats, rec = plate()
    v = verify.run(part, feats, change(rec, 4, lambda ms: pocket(floor=-10.1)))
    assert not v["passed"] and [f["id"] for f in v["features"] if not f["passed"]] == ["F3"]
    assert feature(v, "F3")["gouge"] == pytest.approx(0.1, abs=0.003) and "operation 4" in feature(v, "F3")["note"]
    assert v["gouge"]["volume"] == pytest.approx(0.1 * 2769, rel=0.05)
    v = verify.run(part, feats, change(rec, 4, lambda ms: pocket(wall=0.1)))
    assert [f["id"] for f in v["features"] if not f["passed"]] == ["F3"]
    assert feature(v, "F3")["gouge"] == pytest.approx(0.1414, abs=0.003)      # 0.1 on the walls, 0.14 in the shifted corners
    v = verify.run(part, feats, change(rec, 4, lambda ms: pocket(wall=-0.1)))
    assert feature(v, "F3")["uncut"] == pytest.approx(0.1, abs=0.05) and not v["passed"]


def test_small_local_dig():
    """The cutter leans 0.1 mm into a wall over 2 x 0.5 mm; and clips the top edge of the plate."""
    part, feats, rec = plate()
    for x in (-13.3, 0.4, 7.9):
        v = verify.run(part, feats, change(rec, 4, lambda ms: [*ms[:-1], line(x, 0, -10), line(x, 0, -9.5), line(x, 14, -9.5), line(x, 15.1, -9.5), line(x, 0, -9.5), ms[-1]]))
        assert not feature(v, "F3")["passed"] and feature(v, "F3")["gouge"] == pytest.approx(0.1, abs=0.01)
    v = verify.run(part, feats, change(rec, 2, lambda ms: [*ms, line(0, -57.9, -.1), line(40, -57.9, -.1), rapid(0, -80, 20)]))
    assert not v["passed"] and v["gouge"]["max"] == pytest.approx(0.1, abs=0.01)


def test_tap():
    part, feats, rec = plate()
    tools = [*rec[:8], {"rec": "tool", "t": 6, "catalogue": "M9", "name": "M9", "kind": "tap", "dia": 9, "pitch": 1.25, "flute_len": 30, "stickout": 60, "holder_dia": 12}, *rec[8:]]
    tap = lambda z: [*tools, *program(rec[0]["stock"], {1: c.frames.IDENTITY}, {6: tools[8]}, [
        (10, 1, 6, "mill", "tap", ["F5"], [rapid(60, 0, 20), {**cycle([(60, 0)], z), "kind": "tap", "pitch": 1.25}, rapid(60, 0, 20)])])[3:]]
    v = verify.run(part, feats, tap(-13))
    assert v["passed"] and any("thread itself" in w for w in v["warnings"])
    assert kinds(verify.run(part, feats, tap(-18))) == {"tap_in_material"}


def test_missing_pass_and_skipped_feature():
    part, feats, rec = plate()
    v = verify.run(part, feats, change(rec, 1, lambda ms: ms[:4] + ms[8:]))
    assert not v["passed"] and feature(v, "F1")["uncut"] == pytest.approx(2, abs=0.05)
    v = verify.run(part, feats, change(rec, 8, None))
    assert [f["id"] for f in v["features"] if not f["passed"]] == ["F5"]
    assert v["uncut"]["volume"] == pytest.approx(2 * math.pi * 16 * (15 + TIP8 / 3), rel=0.3)


def test_hole_misplaced_and_too_shallow():
    part, feats, rec = plate()
    v = verify.run(part, feats, change(rec, 8, lambda ms: drilling([(-58, 0), (60, 0)], -15 - TIP8)))
    assert feature(v, "F5")["gouge"] == pytest.approx(2, abs=0.05) and feature(v, "F5")["uncut"] == pytest.approx(2, abs=0.1)
    v = verify.run(part, feats, change(rec, 8, lambda ms: drilling([(-60, 0), (60, 0)], -14 - TIP8)))
    assert not v["passed"] and feature(v, "F5")["uncut"] == pytest.approx(math.sin(math.radians(59)), abs=0.15)
    v = verify.run(part, feats, change(rec, 6, lambda ms: drilling(HOLES, -20)))      # the tip is out, the full diameter is not
    assert not v["passed"] and [f["id"] for f in v["features"] if not f["passed"]] == ["F4"]


def test_milling_rapids_through_stock():
    part, feats, rec = plate()
    v = verify.run(part, feats, change(rec, 4, lambda ms: [*ms[:-1], rapid(-50, 0, -5), ms[-1]]))
    assert [(h["op"], h["kind"]) for h in v["collisions"]] == [(4, "rapid_in_material"), (4, "dogleg_in_material")] and not v["passed"]
    assert v["collisions"][0]["info"]["depth"] > 2 and rec_at(rec, v)["name"] == "POCKET_ROUGH"
    v = verify.run(part, feats, change(rec, 1, lambda ms: [ms[0], rapid(-60, 0, 20), rapid(-60, 0, 1.9), rapid(-60, 0, 20), *ms]))
    assert v["collisions"][0]["info"]["depth"] == pytest.approx(0.1, abs=0.005)
    # the same height is free once the face is milled
    assert verify.run(part, feats, change(rec, 2, lambda ms: [ms[0], rapid(0, 0, 0), rapid(0, 0, 20), *ms]))["passed"]


def rec_at(rec, v):
    return next(r for r in rec if r["rec"] == "op" and r["n"] == v["collisions"][0]["op"])


def test_wrong_arcs_in_milling():
    part, feats, rec = plate()
    v = verify.run(part, feats, change(rec, 2, lambda ms: [{**m, "ccw": True} if m["rec"] == "arc" else m for m in ms]))
    assert not v["passed"] and feature(v, "F2")["gouge"] > 5        # three quarters of a circle through the plate
    v = verify.run(part, feats, change(rec, 4, lambda ms: [{**m, "ccw": False} if m["rec"] == "arc" else m for m in ms]))
    assert not v["passed"] and feature(v, "F3")["uncut"] == pytest.approx(math.hypot(4.243 - 1, 4.243) - 5, abs=0.05)
    off = change(rec, 4, lambda ms: [{**m, "centre": [m["centre"][0] + .2, *m["centre"][1:]]} if m["rec"] == "arc" else m for m in ms])
    assert "bad_arc" in kinds(verify.run(part, feats, off))


def test_tool_longer_than_its_flutes_and_holder_contact():
    part, feats, rec = plate()
    v = verify.run(part, feats, retool(rec, 3, flute_len=8))
    assert not v["passed"] and {(h["op"], h["kind"]) for h in v["collisions"]} == {(4, "shank_in_material"), (7, "shank_in_material")}
    assert verify.run(part, feats, retool(rec, 3, flute_len=8, neck_dia=9.5, info={"reach": 25}))["passed"]
    v = verify.run(part, feats, retool(rec, 3, flute_len=5, neck_dia=9.5, stickout=8, holder_dia=30, info={"reach": 8}))
    assert "holder_in_material" in kinds(v)


def test_second_setup_flipped_wrongly():
    part, feats, rec = plate()
    turn = lambda m: [{**r, "setup_from_part": m} if r["rec"] == "setup" and r["id"] == 2 else r for r in rec]
    v = verify.run(part, feats, turn(c.frames.flip(18)))
    assert not v["passed"] and feature(v, "F6")["gouge"] == pytest.approx(2, abs=0.05)
    v = verify.run(part, feats, turn(c.frames.IDENTITY))
    assert not v["passed"] and feature(v, "F6")["uncut"] > 10
    mirrored = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -20]]
    assert "rotation" in verify.run(part, feats, turn(mirrored))["warnings"][0]


def test_holding_zone_is_checked_when_the_records_have_it():
    part, feats, rec = plate()
    held = lambda z: [{**r, "holding_z": z} if r["rec"] == "setup" and r["id"] == 1 else r for r in rec]
    assert verify.run(part, feats, held([-24, -33]))["passed"]
    v = verify.run(part, feats, held([-23, -33]))                   # the 9 mm drill goes to -23.5
    assert kinds(v) == {"tool_in_holding"} and v["collisions"][0]["op"] == 6 and v["collisions"][0]["info"]["depth"] == pytest.approx(0.5)
    part, feats, rec = pin()
    held = [{**r, "holding_z": [-44, -60]} if r["rec"] == "setup" else r for r in rec]
    assert ("tool_in_holding", 3) in {(h["kind"], h["op"]) for h in verify.run(part, feats, held)["collisions"]}


def test_plunge_and_sideways_drill():
    part, feats, rec = plate()
    v = verify.run(part, feats, change(rec, 4, lambda ms: [ms[0], ms[1], line(-14, 0, -3), line(-14, 0, 1), *ms[1:]]))
    assert v["passed"] and any("plunges" in w for w in v["warnings"])
    v = verify.run(part, feats, change(rec, 8, lambda ms: [ms[0], line(-60, 1, 20), *ms]))
    assert kinds(v) == {"drill_moved_sideways"}


def test_tilted_and_radial_holes_and_a_t_slot():
    tilt, out = (-0.5, 0, -math.sqrt(.75)), (0, 1, 0)               # directions into the material
    at, side, tip = (10, 0, 0), (-10, -20, -15), 2.5 / math.tan(math.radians(59))
    shape = cad.cut(cad.box(-40, 40, -20, 20, -30, 0), cad.drill(5, (12.5, 0, 5 * math.sqrt(.75)), tilt, 17, tip=118), cad.drill(5, side, out, 8, tip=118),
                    cad.box(-33, -22, -21, 21, -10, 1), cad.box(-37, -18, -21, 21, -18, -10))
    part = as_part("block", cad.clean(shape))
    feats = features(part, F2=lambda p: (np.linalg.norm(np.cross(p - at, tilt), axis=1) < 2.6) & (p[:, 2] < -1e-6),
                     F3=lambda p: np.linalg.norm(np.cross(p - side, out), axis=1) < 2.6, F4=lambda p: (p[:, 0] < -17) & (p[:, 0] > -38) & (p[:, 2] > -18.001) & (p[:, 2] < -1e-6),
                     F1=lambda p: p[:, 2] < 9)

    def hole(p, d, depth):
        plane = c.frames.plane_for(d)
        x, y, z = c.frames.point(c.frames.plane_from_setup(plane), p)
        return [rapid(x, y, z + 60), cycle([(x, y)], z - depth - tip, z + 5), rapid(x, y, z + 60)], plane
    stock = {"form": "block", "min": [-40, -20, -30], "max": [40, 20, 0]}
    slot = [m for x, z in ((-27.5, -5), (-27.5, -10), (-27, -10), (-28, -10), (-27.5, -18)) for m in (rapid(x, -40, 5), rapid(x, -40, z), line(x, 40, z), rapid(x, 40, 5))]
    tee = [rapid(-27.5, -40, 5), rapid(-27.5, -40, -18), line(-27.5, 40, -18), rapid(-27.5, 40, 5)]
    tools = {1: {"kind": "drill", "dia": 5, "point_angle": 118, "flute_len": 40}, 2: {"kind": "end_mill", "dia": 10, "corner_r": 0, "flute_len": 25},
             3: {"kind": "t_slot_cutter", "dia": 19, "width": 8, "neck_dia": 8, "corner_r": 0, "stickout": 40}}
    ops = [(1, 1, 1, "mill", "drill", ["F2"], *hole(at, tilt, 12)), (2, 1, 1, "mill", "drill", ["F3"], *hole(side, out, 8)),
           (3, 1, 2, "mill", "slot_mill", ["F4"], slot), (4, 1, 3, "mill", "slot_mill", ["F4"], tee)]
    rec = program(stock, {1: c.frames.IDENTITY}, tools, ops)
    v = verify.run(part, feats, rec)
    assert v["passed"], v
    assert feature(verify.run(part, feats, change(rec, 1, None)), "F2")["uncut"] > 2
    v = verify.run(part, feats, [{**r, "plane": {"B": 31, "C": r["plane"]["C"]}} if r.get("n") == 1 else r for r in rec])
    assert not feature(v, "F2")["passed"]
    assert "shank_in_material" in kinds(verify.run(part, feats, retool(rec, 3, neck_dia=12)))


def dovetail(angle=45, tip=0.2, dia=16.0, height=6.2, foot=12.0, **tool):
    """A groove 6 deep and 24 wide at the floor, cut along both feet with a tool that touches floor and walls."""
    a = math.radians(angle)
    lean = 6 / math.tan(math.radians(tool.pop("wall", angle)))
    mouth = 12 - lean
    groove = cad.prism([(-12, -6), (12, -6), (mouth, 0), (mouth, 1), (-mouth, 1), (-mouth, 0)], (0, 30, 0), (1, 0, 0), (0, -1, 0), 60)
    part = as_part("dovetail", cad.clean(cad.cut(cad.box(-30, 30, -20, 20, -20, 0), groove)))
    feats = features(part, F2=lambda p: (abs(p[:, 0]) < 12.01) & (p[:, 2] > -6.01), F1=lambda p: p[:, 2] < 9)
    neck = dia - 2 * height / math.tan(a)
    x = foot - dia / 2                                              # dia is that of the sharp corner, whatever the tip
    pre = [m for k in (-mouth + 4, 0, mouth - 4) for m in (rapid(k, -40, 5), rapid(k, -40, -6), line(k, 40, -6), rapid(k, 40, 5))]
    feet = [m for k in (-x, x) for m in (rapid(k, -40, 5), rapid(k, -40, -6), line(k, 40, -6), rapid(k, 40, 5))]
    tools = {1: {"kind": "end_mill", "dia": 8, "corner_r": 0, "flute_len": 20},
             2: {"kind": "dovetail_cutter", "dia": dia, "angle": angle, "flute_len": height, "corner_r": tip, "neck_dia": round(neck - .1, 3),
                 "shank_dia": 12, "info": {"reach": 9}, **tool}}
    rec = program({"form": "block", "min": [-30, -20, -20], "max": [30, 20, 0]}, {1: c.frames.IDENTITY}, tools,
                  [(1, 1, 1, "mill", "slot_mill", ["F2"], pre), (2, 1, 2, "mill", "dovetail_mill", ["F2"], feet)])
    return part, feats, rec


@pytest.mark.parametrize("angle, tip", [(45, 0.2), (45, 0.4), (55, 0.4), (60, 0.3), (45, 0)])
def test_dovetail_groove_passes(angle, tip):
    v = verify.run(*dovetail(angle, tip))
    assert v["passed"] and not v["warnings"], v
    assert [k["radius"] for k in v["corners"]] == ([pytest.approx(tip, abs=0.01)] * 2 if tip else [])
    assert v["gouge"]["max"] < 0.002 and v["uncut"]["max"] < 0.003


def test_dovetail_faults():
    v = verify.run(*dovetail(tip=0.45))                             # touches floor and wall, but is rounder than 0.4
    assert v["safe"] and not v["passed"] and v["uncut"]["max"] == pytest.approx(0.45 * (1 / math.sin(math.pi / 8) - 1), abs=0.005)
    assert "corner left with R0.5" in feature(v, "F2")["note"] or "corner left with R0.4" in feature(v, "F2")["note"]
    v = verify.run(*dovetail(angle=44, wall=45))
    assert v["safe"] and not v["passed"] and v["uncut"]["max"] == pytest.approx(6 * (1 / math.tan(math.radians(44)) - 1) * math.sin(math.pi / 4), abs=0.02)
    v = verify.run(*dovetail(angle=46, wall=45))
    assert not v["safe"] and feature(v, "F2")["gouge"] == pytest.approx(6 * (1 - 1 / math.tan(math.radians(46))) * math.sin(math.pi / 4), abs=0.02)
    v = verify.run(*dovetail(height=5, neck_dia=4))                 # a wedge of 1 x 1 mm stays under the upper edge
    assert v["safe"] and not v["passed"] and v["uncut"]["max"] == pytest.approx(0.5, abs=0.02)
    v = verify.run(*dovetail(height=5))                             # and a neck as thick as the end of the cone runs into it
    assert "shank_in_material" in kinds(v) and not v["safe"]
    v = verify.run(*dovetail(height=5.5, neck_dia=4, info={"reach": 5.6}))   # the shank does not fit through the mouth
    assert "shank_in_material" in kinds(v) and not v["safe"]
    v = verify.run(*dovetail(foot=12.1))
    assert not v["safe"] and feature(v, "F2")["gouge"] == pytest.approx(0.1 * math.sin(math.pi / 4), abs=0.01)


def test_dovetail_cutter_only_moves_up_and_down_in_the_open():
    part, feats, rec = dovetail()
    x = rec[-2]["p"][0]
    halves = {"rapid out": [line(x, 0, -6), rapid(x, 0, 5)], "fed out": [line(x, 0, -6), line(x, 0, 5)], "ramped out": [line(x, 0, -6), line(x, 15, 1)],
              "stairs": [line(x, 0, -6), *(line(x, 0, -6 + k / 50) for k in range(1, 400))]}
    for name, moves in halves.items():
        v = verify.run(part, feats, change(rec, 2, lambda ms: [*ms, rapid(x, -40, 5), rapid(x, -40, -6), *moves, rapid(x, 0, 20)]))
        assert not v["safe"] and kinds(v) & {"rapid_in_material", "plunge_in_material"}, name
        assert feature(v, "F2")["gouge"] > 0.5 or feature(v, "F1")["gouge"] > 0.5 or name == "rapid out", name
    v = verify.run(part, feats, change(rec, 2, lambda ms: [rapid(x, 0, 5), line(x, 0, -6), *ms]))
    assert "plunge_in_material" in kinds(v) and "open end" in next(k["info"]["note"] for k in v["collisions"] if k["kind"] == "plunge_in_material")
    # down through stock that has to go anyway: no gouge, but still not allowed
    solid = as_part("slab", cad.clean(cad.box(-30, 30, -20, 20, -20, -6)))
    feats = features(solid, F2=lambda p: p[:, 2] < 9)
    v = verify.run(solid, feats, change(rec, 2, lambda ms: [rapid(20, 0, 5), line(20, 0, -6), line(25, 0, -6), line(25, 0, 5), rapid(25, 0, 6)]))
    assert kinds(v) == {"plunge_in_material"} and v["gouge"]["max"] < 0.002


def test_dovetail_cutter_that_cannot_be_judged():
    part, feats, rec = dovetail()
    for key in ("angle", "flute_len", "corner_r", "neck_dia"):
        v = verify.run(part, feats, [{k: x for k, x in r.items() if r["rec"] != "tool" or r["t"] != 2 or k != key} for r in rec])
        assert not v["safe"] and f"has no {key}" in v["warnings"][0]
    assert "do not fit" in verify.run(part, feats, retool(rec, 2, dia=10))["warnings"][0]


@pytest.mark.parametrize("angle, tip", [(45, 0.4), (55, 0), (60, 1.5)])
def test_dovetail_cutter_shape_and_skin(angle, tip):
    cut, _ = milling.cutter({"t": 1, "kind": "dovetail_cutter", "dia": 20, "angle": angle, "flute_len": 7, "corner_r": tip, "neck_dia": 5})
    tan, far = math.tan(math.radians(angle)), 10
    whole = shapely.Polygon([(-far, 0), (far, 0), (far - 9 / tan, 9), (9 / tan - far, 9)])
    whole = (whole.buffer(-tip).buffer(tip, quad_segs=400) if tip else whole).intersection(shapely.box(-99, -99, 99, 7))
    assert whole.bounds[2] == pytest.approx(10 - tip * (1 / math.tan(math.radians(angle / 2)) - 1), abs=1e-3) == pytest.approx(cut.radius, abs=1e-3)
    q = np.random.default_rng(0).uniform([0, -6], [18, 16], (4000, 2))
    for longer in (0.0, 2.5):
        body = shapely.union_all([whole, shapely.affinity.translate(whole, 0, longer)]).convex_hull
        points = shapely.points(q)
        real = np.where(shapely.contains(body, points), -1, 1) * shapely.distance(body.exterior, points)
        assert abs(milling.body_distance(cut, q[:, 0], q[:, 1], longer) - real).max() < 1e-3
    for inset in (0.0, 0.03, 0.6):
        skin = np.array(milling.dovetail_skin(cut, inset))
        assert milling.body_distance(cut, *skin.T) == pytest.approx(-inset, abs=1e-6)


def test_dogleg_rapid():
    part, feats, rec = plate()
    away = [rapid(0, 0, 30), rapid(0, -160, -10), rapid(0, -160, 30)]       # straight: 10 above the edge of the stock; bent: into it
    v = verify.run(part, feats, change(rec, 1, lambda ms: [*away, *ms]))
    assert "dogleg_in_material" in kinds(v) and "rapid_in_material" not in kinds(v) and not v["safe"]
    back = [rapid(0, -160, 30), rapid(0, -160, -10), rapid(0, 0, 30)]       # the other way round the bend is on the far side
    assert verify.run(part, feats, change(rec, 1, lambda ms: [*back, *ms]))["passed"]
    part, feats, rec = pin()
    assert kinds(verify.run(part, feats, change(rec, 2, lambda ms: [rapid(12, 0, 15), rapid(22, 0, -30), rapid(20, 0, 5), *ms]))) == {
        "rapid_in_material"}
    assert kinds(verify.run(part, feats, change(rec, 2, lambda ms: [rapid(10, 0, 5), rapid(60, 0, -16), rapid(60, 0, 5), *ms]))) == {"dogleg_in_material"}


def test_safe_but_not_passed_and_not_checked():
    part, feats, rec = plate()
    v = verify.run(part, feats, change(rec, 8, None))
    assert v["safe"] and not v["passed"]
    assert not verify.run(part, feats, change(rec, 4, lambda ms: pocket(floor=-10.1)))["safe"]
    for bare in ([{k: x for k, x in r.items() if k != "holding_z"} for r in rec], [{k: x for k, x in r.items() if k != "holder_dia"} for r in rec],
                 [{k: x for k, x in r.items() if k != "flute_len" or r["t"] != 3} for r in rec]):
        v = verify.run(part, feats, bare)
        assert not v["safe"] and not v["passed"] and any(w.startswith("NOT CHECKED") for w in v["warnings"]), v["warnings"]


def test_holder_against_part_and_grip():
    side, deep = (0, 1, 0), 10
    shape = cad.cut(cad.fuse(cad.box(-30, 30, -20, 20, -40, 0), cad.box(-30, 30, -40, -19, -40, -30)), cad.drill(5, (0, -20, -15), side, deep, tip=118))
    part = as_part("step", cad.clean(shape))
    feats = features(part, F1=lambda p: p[:, 2] < 9)
    tip = 2.5 / math.tan(math.radians(59))

    def run(plane=None, **tool):
        plane = c.frames.plane_for(side)
        x, y, z = c.frames.point(c.frames.plane_from_setup(plane), (0, -20, -15))
        drill = {"kind": "drill", "dia": 5, "point_angle": 118, "flute_len": 40, "stickout": 40, "holder_dia": 20, **tool}
        rec = program({"form": "block", "min": [-30, -40, -40], "max": [30, 20, 0]}, {1: c.frames.IDENTITY},
                      {1: {"kind": "end_mill", "dia": 20, "corner_r": 0, "flute_len": 60, "stickout": 70}, 2: drill}, [
            (1, 1, 1, "mill", "slot_mill", ["F1"], [rapid(-60, y0, 20) if k == 0 else rapid(-60, y0, zz) if k == 1 else line(60, y0, zz) if k == 2 else rapid(60, y0, 20)
                                                   for zz in (-15, -30) for y0 in (-38, -30) for k in range(4)]),
            (2, 1, 2, "mill", "drill", ["F1"], [rapid(x, y, z + 60), cycle([(x, y)], z - deep - tip, z + 3), rapid(x, y, z + 60)], plane)])
        return verify.run(part, feats, rec if "grip" not in tool else [{**r, "holding_z": tool["grip"]} if r["rec"] == "setup" else r for r in rec])
    assert run()["passed"], run()
    assert kinds(run(stickout=20, holder_dia=40)) == {"holder_in_material"}        # 20 mm below the axis, the foot is 15 below
    real = verify.run
    try:
        verify.run = lambda p, f, r: real(p, f, [{**x, "holding_z": [-24, -40]} if x["rec"] == "setup" else x for x in r])
        v = run()                                                                  # slot at -30 and the holder's radius of 10 at -15
        assert ("tool_in_holding", 2) in {(h["kind"], h["op"]) for h in v["collisions"]}
        assert next(h for h in v["collisions"] if h["op"] == 2)["info"]["depth"] == pytest.approx(1, abs=0.01)
    finally:
        verify.run = real


def test_countersink_crown_and_a_ball_mill():
    """A crowned top (radius 60) milled with a ball, one hole countersunk with a spot drill, another with a chamfer mill."""
    rise = lambda x: math.sqrt(3600 - x * x) - 60
    top = [(15, rise(15)), *((x, rise(x)) for x in np.arange(14, -15, -1.0).tolist()), (-15, rise(15))]
    crown = cad.cut(cad.box(-15, 15, -20, 20, -20, 1), cad.cut(cad.box(-16, 16, -21, 21, -10, 2), cad.drill(120, (0, -30, -60), (0, 1, 0), 60)))
    cone = lambda x: cad.turned([(0, 1), (5, 1), (0, -4)])
    from OCP.gp import gp_Vec
    move = gp_Trsf()
    move.SetTranslation(gp_Vec(0, 10, 0))
    csink = BRepBuilderAPI_Transform(cone(0), move, True).Shape()
    move.SetTranslation(gp_Vec(0, -10, 0))
    csink2 = BRepBuilderAPI_Transform(cone(0), move, True).Shape()
    part = as_part("crown", cad.clean(cad.cut(crown, cad.drill(4, (0, 10, 0), (0, 0, -1), 21), cad.drill(4, (0, -10, 0), (0, 0, -1), 21), csink, csink2)))
    feats = features(part, F1=lambda p: p[:, 2] < 9)
    ball, r = [rapid(-22, -30, 20)], 5
    for k, x in enumerate(np.arange(-15.6, 15.61, 0.6)):
        a = math.asin(x / 60)
        px, pz, y = 65 * math.sin(a), 65 * math.cos(a) - 60 - r, (-26, 26)[k % 2]
        ball += [line(px, y, pz), line(px, -y, pz)]
    ball += [rapid(22, -30, 20)]
    tools = {1: {"kind": "ball_mill", "dia": 10, "flute_len": 22}, 2: {"kind": "drill", "dia": 4, "point_angle": 118, "flute_len": 43},
             3: {"kind": "spot_drill", "dia": 12, "point_angle": 90, "tip_dia": 0, "flute_len": 30}, 4: {"kind": "chamfer_mill", "dia": 10, "point_angle": 90, "tip_dia": 3, "flute_len": 3.5}}
    ops = [(1, 1, 1, "mill", "surface_finish", ["F1"], ball), (2, 1, 2, "mill", "drill", ["F1"], drilling([(0, 10), (0, -10)], -22)),
           (3, 1, 3, "mill", "chamfer_mill", ["F1"], drilling([(0, 10)], -4)),
           (4, 1, 4, "mill", "chamfer_mill", ["F1"], [rapid(1, -10, 20), rapid(1, -10, 3), line(.5, -10, -2), arc((.5, -10, -2), (0, -10, -2), True), rapid(1, -10, 20)])]
    rec = program({"form": "block", "min": [-15, -20, -20], "max": [15, 20, 1]}, {1: c.frames.IDENTITY}, tools, ops)
    v = verify.run(part, feats, rec)
    assert v["passed"], v
    assert 0.001 < v["uncut"]["max"] < 0.03                         # the scallops of the ball
    v = verify.run(part, feats, retool(rec, 1, dia=20))
    assert not v["safe"] and v["gouge"]["max"] == pytest.approx(5 * (1 / math.cos(math.asin(.25)) - 1), abs=0.03)
    v = verify.run(part, feats, change(rec, 3, lambda ms: drilling([(0, 10)], -4.2)))
    assert v["gouge"]["max"] == pytest.approx(0.2 / math.sqrt(2), abs=0.01) and not v["safe"]


def test_a_ball_mill_cuts_only_as_high_as_its_flutes():
    part = as_part("groove", cad.clean(cad.cut(cad.box(-20, 20, -10, 10, -30, 0), cad.drill(8, (-21, 0, -11), (1, 0, 0), 42), cad.box(-21, 21, -4, 4, -11, 1))))
    feats = features(part, F1=lambda p: p[:, 2] < 9)
    for slope in (0.0, 1e-3):                                       # level, and as good as level
        moves = [rapid(-30, 0, 5), rapid(-30, 0, -15), line(30, 0, -15 - slope), rapid(30, 0, 5)]
        run = lambda flutes: verify.run(part, feats, program({"form": "block", "min": [-20, -10, -30], "max": [20, 10, 0]}, {1: c.frames.IDENTITY},
                                                             {1: {"kind": "ball_mill", "dia": 8, "flute_len": flutes}}, [(1, 1, 1, "mill", "surface_finish", ["F1"], moves)]))
        assert run(20)["passed"], run(20)
        v = run(9)
        assert "shank_in_material" in kinds(v) and v["uncut"]["max"] == pytest.approx(3, abs=0.1)


def test_boring_bar_hits_the_shoulder():
    """An undercut behind a smaller bore: the insert gets there, a thick bar does not."""
    part = as_part("under", cad.clean(cad.turned([(10, 0), (20, 0), (20, -30), (13, -30), (13, -12), (10, -9)])))
    feats = features(part, F1=lambda p: p[:, 2] < 9)
    bar = {"kind": "turn_id", "tip": [1, -1], "nose_r": 0.4, "insert_angle": 35, "lead_angle": 93, "edge_len": 11, "min_bore": 17, "shank_dia": 10, "stickout": 45}
    rec = program({"form": "tube", "dia": 40, "bore": 20, "z": [0, -30]}, {1: c.frames.IDENTITY}, {1: bar}, [
        (1, 1, 1, "turn", "id_finish", ["F1"], [rapid(8, 0, 5), rapid(9.5, 0, 2), rapid(9.5, 0, -8), line(10 - .4 * (1 - .4142) + .001, 0, -9),
                                                line(13, 0, -12 - .4 * .5858), line(13, 0, -31), line(9.5, 0, -31), rapid(9.5, 0, 5), rapid(8, 0, 5)])])
    v = verify.run(part, feats, rec)
    assert "boring_bar_in_material" not in kinds(v), v
    v = verify.run(part, feats, retool(rec, 1, shank_dia=15.5))
    assert "boring_bar_in_material" in kinds(v) and not v["safe"]
    assert "boring_bar_in_material" in kinds(verify.run(part, feats, retool(rec, 1, stickout=20)))


def milled_bore(mill, first=(0, 0), tool=None):
    """A blind 30 mm bore opened with an end mill, then its chamfer turned by a bar that goes in at a rapid."""
    part = as_part("blind", cad.clean(cad.turned([(0, -12), (15, -12), (15, 0, "c", 1), (25, 0), (25, -30), (0, -30)])))
    feats = features(part, F1=lambda p: p[:, 2] < 9)
    k = 0.4 * (1 - math.sqrt(.5))
    bar = {"kind": "turn_id", "tip": [1, -1], "nose_r": 0.4, "insert_angle": 55, "lead_angle": 93, "edge_len": 7, "min_bore": 22, "shank_dia": 16, "stickout": 40}
    chamfer = [rapid(13, 0, 5), rapid(14.5, 0, 5), rapid(14.5, 0, -8), rapid(14.5, 0, 5), rapid(17 + k, 0, 5), rapid(17 + k, 0, 1.2), line(17 + k, 0, 1 - k),
               line(14.8 + k, 0, -1.2 - k), line(13, 0, -1.2 - k), rapid(13, 0, 5)]
    rec = program({"form": "round_bar", "dia": 50, "z": [0, -30]}, {1: c.frames.IDENTITY},
                  {1: {"kind": "end_mill", "dia": 16, "corner_r": 0, "flute_len": 32, **(tool or {})}, 2: bar}, [
        (1, 1, 1, "mill", "bore_mill", ["F1"], mill), (2, 1, 2, "turn", "id_finish", ["F1"], chamfer)])
    return verify.run(part, feats, rec)


def circles(r, x=0, y=0, depth=12.0, full=True):
    out = [rapid(x + r, y, 20), rapid(x + r, y, 1), arc((x + r, y, -depth / 2), (x, y, 1), True), arc((x + r, y, -depth), (x, y, 0), True)]
    out += [arc((x - r, y, -depth), (x, y, -depth), True)] + ([arc((x + r, y, -depth), (x, y, -depth), True)] if full else [])
    return out + [line(x, y, -depth), rapid(x, y, 20)]


def test_a_bar_in_a_milled_bore():
    v = milled_bore(circles(7))
    assert v["passed"], v
    hits = lambda v: kinds(v) & {"rapid_in_material", "boring_bar_in_material", "bore_too_small"}
    assert "rapid_in_material" in hits(milled_bore(circles(6)))                     # 1 mm too small all round
    assert "rapid_in_material" in hits(milled_bore(circles(7, x=2)))                # right size, wrong place
    assert "rapid_in_material" in hits(milled_bore(circles(7, depth=7)))            # not deep enough for the bar
    half = [rapid(7, 0, 20), rapid(7, 0, 1), line(7, 0, -12), arc((-7, 0, -12), (0, 0, -12), True), line(0, 0, -12), rapid(0, 0, 20)]
    assert "rapid_in_material" in hits(milled_bore(half))                           # only half way round
    slot = [m for y in (-7, 0, 7) for m in (rapid(-40, y, 20), rapid(-40, y, -12), line(40, y, -12), rapid(40, y, 20))]
    assert "bore_too_small" not in hits(milled_bore(slot))                          # 30 wide and right across: the circle of 15 is open
    narrow = [m for y in (0,) for m in (rapid(-40, y, 20), rapid(-40, y, -12), line(40, y, -12), rapid(40, y, 20))]
    assert {"rapid_in_material", "bore_too_small"} <= hits(milled_bore(narrow))


def test_what_milling_opens_in_the_turning_section():
    def radius(moves, tool, z, plane=B0, setup=c.frames.IDENTITY):
        rec = program({"form": "round_bar", "dia": 50, "z": [0, -30]}, {1: setup}, {1: tool}, [(1, 1, 1, "mill", "bore_mill", ["F1"], moves, plane)])
        sim = simulate.Simulation(rec)
        got = openings.opened(sim.sweeps, sim.frames, sim.stock, sim.stock.section)
        cut = got.intersection(shapely.LineString([(0, z), (99, z)]))
        return cut.bounds[2] if not cut.is_empty else 0.0
    flat = {"kind": "end_mill", "dia": 16, "corner_r": 0, "flute_len": 32}
    bull, cone = {"kind": "bull_mill", "dia": 16, "corner_r": 2, "flute_len": 32}, {"kind": "chamfer_mill", "dia": 16, "point_angle": 90, "tip_dia": 0, "flute_len": 8}
    assert radius(circles(7), flat, -11.9) == pytest.approx(15, abs=0.01)
    assert radius(circles(7), flat, -12.1) == 0
    assert 13.8 < radius(circles(7), bull, -11.7) <= 7 + 6 + math.sqrt(4 - 1.7 ** 2)            # inside the rounded foot, never beyond
    ring = [rapid(3, 0, 20), rapid(3, 0, 1), line(3, 0, -12), *circles(3)[-4:-2], rapid(3, 0, 20)]
    assert 6.4 < radius(ring, cone, -8.0) <= 7.0                    # 3 + 4: the cone 4 above its tip
    assert radius(ring, cone, -10.0) == 0                           # 2 above the tip it leaves a core
    assert radius([*circles(9)[:-2], rapid(9, 0, 20)], flat, -11) == 0                                                   # a core is left standing
    face = [m for y in (-24, -10, 4, 18) for m in (rapid(-60, y, 20), rapid(-60, y, -2), line(60, y, -2), rapid(60, y, 20))]
    assert radius(face, flat, -1) >= 25 and radius(face, flat, -2.1) == 0
    assert radius(circles(7), flat, -28, setup=c.frames.flip(30)) == pytest.approx(15, abs=0.01)
    assert radius([rapid(0, 0, 40), rapid(0, 0, 26), line(0, 0, -26), rapid(0, 0, 40)], flat, -15, plane={"B": 90, "C": 0}) == 0
    assert radius([rapid(9, 0, 20), rapid(9, 0, 1), line(9, 0, -12), rapid(9, 0, 20)], flat, -5) == 0


def test_sharp_pocket_corner_is_named():
    part = as_part("sharp", cad.clean(cad.cut(cad.box(-30, 30, -30, 30, -20, 0), cad.box(-15, 15, -10, 10, -6, 1))))
    feats = features(part, F2=lambda p: (abs(p[:, 0]) < 15.01) & (abs(p[:, 1]) < 10.01) & (p[:, 2] > -6.01), F1=lambda p: p[:, 2] < 9)
    moves = [rapid(-8, 0, 5), rapid(-8, 0, 1), line(-8, 0, 0), line(8, 0, -6), line(-8, 0, -6), line(0, 0, -6),
             *[m for x, y in ((8, 3), (12, 7)) for m in (line(0, -y, -6), line(x, -y, -6), line(x, y, -6), line(-x, y, -6), line(-x, -y, -6), line(0, -y, -6), line(0, 0, -6))],
             rapid(0, 0, 5)]
    rec = program({"form": "block", "min": [-30, -30, -20], "max": [30, 30, 0]}, {1: c.frames.IDENTITY}, {1: {"kind": "end_mill", "dia": 6, "corner_r": 0, "flute_len": 13}},
                  [(1, 1, 1, "mill", "pocket_finish", ["F2"], moves)])
    v = verify.run(part, feats, rec)
    assert v["safe"] and not v["passed"] and v["uncut"]["max"] == pytest.approx(3 * (math.sqrt(2) - 1), abs=0.01)
    assert "corner left with R3.0" in feature(v, "F2")["note"] and "needs erosion" in feature(v, "F2")["note"]
    v = verify.run(part, feats, change(rec, 1, lambda ms: ms[:-8] + ms[-1:]))
    assert "corner left" not in feature(v, "F2")["note"]


def test_a_dig_smaller_than_the_point_spacing():
    part, feats, rec = plate()
    tools = [*rec[:8], {**rec[5], "t": 6, "dia": 3}, *rec[8:]]
    for x in (-13.3, 0.4, 7.9, 21.25):                              # 0.08 deep, 1 mm wide, 0.2 mm high
        dig = program(rec[0]["stock"], {1: c.frames.IDENTITY}, {6: {**PLATE_TOOLS[3], "dia": 3}}, [
            (10, 1, 6, "mill", "slot_mill", ["F3"], [rapid(x, 0, 20), rapid(x, 0, 1), line(x, 0, -9.8), line(x, 18.58, -9.8), line(x, 0, -9.8), line(x, 0, -9), rapid(x, 0, 20)])])
        v = verify.run(part, feats, [*tools, *dig[3:]])
        assert not v["safe"] and feature(v, "F3")["gouge"] == pytest.approx(0.08, abs=0.01), x


# -- never by accident --------------------------------------------------------------------------------------------------


def test_nothing_passes_by_accident():
    part, feats, rec = plate()
    head = [r for r in rec if r["rec"] in ("program", "setup", "tool")]
    empty = verify.run(part, feats, head)
    assert not empty["passed"] and "cuts nothing" in empty["warnings"][0] and not any(f["passed"] for f in empty["features"])
    air = [r if r["rec"] != "op" or r["n"] != 1 else r for r in change(rec, 1, lambda ms: [rapid(500, 0, 20), line(600, 0, 20), rapid(500, 0, 20)])]
    assert not verify.run(part, feats, air)["passed"]
    for bad in (retool(rec, 5, kind="thread_od"), retool(rec, 5, kind="turn_od"), rec[:-1], [{**r, "rec": "helix"} if r["rec"] == "arc" else r for r in rec],
                change(rec, 4, lambda ms: [{**m, "axis": "y"} if m["rec"] == "arc" else m for m in ms]),
                change(rec, 4, lambda ms: [{**m, "p": [float("nan"), 0, 0]} if m["rec"] == "line" else m for m in ms])):
        v = verify.run(part, feats, bad)
        assert not v["passed"] and v["warnings"][0].startswith("NOT CHECKED") and not v["safe"]
    small = [{**r, "stock": {"form": "plate", "min": [-80, -55, -33], "max": [80, 49.5, 2]}} if r["rec"] == "program" else r for r in rec]
    v = verify.run(part, feats, small)
    assert not v["passed"] and v["gouge"]["max"] == pytest.approx(0.5, abs=0.01) and "stock does not cover" in feature(v, "F2")["note"]


def test_a_face_that_ends_in_the_wrong_place_is_not_judged(tmp_path):
    """The reader draws the rim of a ball-shaped hollow 1 mm beside itself when its pole lies near by."""
    way = gp_Dir(0.8 * math.sin(1.5), 0.6 * math.sin(1.5), math.cos(1.5))
    hollow = cad.clean(cad.cut(cad.box(-20, 20, -20, 20, -20, 0), BRepPrimAPI_MakeSphere(gp_Ax2(gp_Pnt(0, 0, 2), way), 16.0).Shape()))
    STEPControl_Writer()                                            # the setting is not known before
    assert Interface_Static.SetIVal_s("write.surfacecurve.mode", 0)
    build.write_step(hollow, tmp_path / "p.stp", "MM", "AP214IS")
    Interface_Static.SetIVal_s("write.surfacecurve.mode", 1)
    part = as_part("hollow", build.read_step(tmp_path / "p.stp"))
    feats = {"features": [{"id": "F1", "type": "pocket", "faces": list(part.faces)}], "unrecognised": []}
    rec = program({"form": "block", "min": [-20, -20, -20], "max": [20, 20, 1]}, {1: c.frames.IDENTITY}, {1: {"kind": "end_mill", "dia": 50, "corner_r": 0, "flute_len": 20}},
                  [(1, 1, 1, "mill", "face_mill", ["F1"], [rapid(-60, 0, 5), rapid(-60, 0, 0), line(60, 0, 0), rapid(60, 0, 5)])])
    v = verify.run(part, feats, rec)
    assert not v["safe"] and "beside that face" in v["warnings"][0]
    assert verify.run(as_part("hollow", hollow), feats, rec)["safe"]


def test_unrecognised_faces_are_checked():
    part, feats, rec = plate()
    lost = {**feats, "features": [f for f in feats["features"] if f["id"] != "F5"],
            "unrecognised": next(f["faces"] for f in feats["features"] if f["id"] == "F5")}
    v = verify.run(part, lost, rec)
    assert v["passed"] and any("belongs to no feature: checked" in w for w in v["warnings"])
    v = verify.run(part, lost, change(rec, 8, None))
    assert not v["passed"] and all(f["passed"] for f in v["features"]) and any("material is left" in w for w in v["warnings"])


# -- accuracy ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("ident", ["E02_freeform_core", "T02_bearing_sleeve", "X03_nozzle_flange"])
def test_the_solid_knows_its_inside_close_to_the_surface(ident):
    """Free-form, torus, cone, cylinder, plane and sharp edges, 0.02 to 0.1 mm on either side."""
    part = as_part(ident, solid_of(ident))
    s, solid, rng = surface.sample(part.shape, part.faces, target=20000), surface.Solid(part.shape), np.random.default_rng(1)
    for k in rng.choice(np.flatnonzero(s.weight > 0), 120):
        if (((s.pts - s.pts[k]) ** 2).sum(1)[s.face != s.face[k]]).min() < 0.25:
            continue                                                # 0.1 mm away may already be beyond the next face
        for off in (.02, .05, .1, -.02, -.05, -.1):
            for careful in (False, True):
                d = solid.depth(s.pts[k] + off * s.normal[k], careful)
                assert (d > 0) == (off < 0) and d <= max(0, -off) + 1e-6, (s.pts[k], off)
    edges = np.flatnonzero(s.weight == 0)
    for k in rng.choice(edges, min(len(edges), 60)):
        two = edges[((s.pts[edges] - s.pts[k]) ** 2).sum(1) < 1e-12]
        n = s.normal[two].sum(0)
        for off in (.03, -.03):
            assert (solid.depth(s.pts[k] + off * n / np.linalg.norm(n), True) > 0) == (off < 0)
    if ident[0] == "E":                                             # OpenCASCADE's own classifier calls this one inside; it is 0.038 outside
        assert solid.depth((-35.0339, 11.6013, -23.4977)) == 0


@pytest.mark.parametrize("tool", [{"kind": "end_mill", "corner_r": 0}, {"kind": "bull_mill", "corner_r": 1}, {"kind": "ball_mill"}, {"kind": "drill", "point_angle": 118},
                                  {"kind": "dovetail_cutter", "dia": 12, "angle": 60, "flute_len": 5, "corner_r": 0.4, "neck_dia": 5}])
def test_distance_to_a_sweep_against_brute_force(tool):
    cut, _ = milling.cutter({"t": 1, "dia": 8, "flute_len": 20, **tool})
    a, rng, m = np.array([3., 0, 0]), np.random.default_rng(0), np.array(c.frames.IDENTITY)
    q = rng.uniform([-12, -12, -8], [12, 12, 12], (300, 3))
    for b, centre, turn in ([[9, 4, 0], None, 0], [[9, 4, -3], None, 0], [[3, 0, -5], None, 0], [[-3, 0, 0], [0, 0, 0], math.pi],
                            [[3, 0, -4], [0, 0, 0], -2 * math.pi], [[0, 3, -5], [0, 0, 0], 4.5 * math.pi]):
        s = milling.Sweep(cut, a, np.array(b, float), 0, 1, None if centre is None else np.array(centre, float), turn)
        brute = np.min([s.at(q, np.full(len(q), u)) for u in np.linspace(0, 1, 4001)], 0)
        near = np.abs(brute) < 5
        d, _ = milling.field(q, [s], [m], 50.0)
        if cut.lean and centre is None and math.dist(a[:2], b[:2]) == 0:               # what a cone clears on its way down is deeper than any one place of it
            assert (d <= brute + 1e-9).all() and ((d > 0) == (brute > 0)).all()
            near &= brute > 0
        assert np.abs(d - brute)[near].max() < 0.006 and (d - brute).max() < 0.001       # brute force itself steps 0.01 mm
