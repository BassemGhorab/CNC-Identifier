"""Milling guided by the finished solid: areas, stock that is already cut, T-slots, chamfers and free-form surfaces."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cad
import numpy as np
import pytest
import shapely
from shapely.geometry import box
from test_milling import EM10, Sim, circle, cloud, job_for, milled, records_of, rect, round_contour, rounded_rect

from cncid import contracts as c
from cncid import features, geometry, pipeline, planning, tooling, verify
from cncid.toolpath import milling
from cncid.toolpath.milling import curves, solid, stock, surface

SAMPLES = Path(__file__).parent.parent / "samples/parts"
DRILL = {"t": 2, "catalogue": "d", "kind": "drill", "name": "D8", "dia": 8, "point_angle": 118}


def with_solid(shape, job):
    job["solid"] = SimpleNamespace(shape=shape)
    return job


def moves(records, op=None):
    on = op is None
    for r in records:
        on = r["n"] == op or op is None if r["rec"] == "op" else on
        if on and r["rec"] in ("rapid", "line", "arc", "cycle"):
            yield r


# ---- areas

def stepped():
    """Block 90 x 60 with its base at -12: a round boss to -2, a square one to -5, an open slot to -18 and a pocket to -16."""
    s = cad.fuse(cad.box(-45, 45, -30, 30, -40, -12), cad.drill(20, (-25, 0, -2.5), (0, 0, -1), 20), cad.box(16, 45, 8, 30, -20, -5))
    s = cad.cut(s, cad.box(-8, 8, -31, 31, -18, 1), cad.box(14, 38, -24, -2, -16, 1, r=6))
    walls = {-2: lambda p: circle(p, 20, (-25, 0)), -5: lambda p: rounded_rect(p, 29, 22, 0, at=(30.5, 19)),
             -18: lambda p: rounded_rect(p, 16, 62, 0), -16: lambda p: rounded_rect(p, 24, 22, 6, at=(26, -13)),
             -12: lambda p: rounded_rect(p, 90, 60, 0)}
    return s, walls


@pytest.mark.parametrize("plane", [(0, 0), (90, 0), (90, 270)])
def test_steps_bosses_slot_and_pocket_in_one_area(plane):
    s, walls = stepped()
    back = c.frames.invert(c.frames.plane_from_setup({"B": plane[0], "C": plane[1]}))
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf
    turn = gp_Trsf()
    turn.SetValues(*map(float, np.reshape(back, -1)))
    ends = np.array([c.frames.point(back, p) for p in ((-51, -36, -60), (51, 36, 2))])
    job = job_for(["area_rough", "area_finish"], {"type": "step"}, (ends.min(0).tolist(), ends.max(0).tolist()), plane=plane, top=2,
                  bottom=-18, holding=(-190, -199))
    sim = Sim(cloud((-51, -36, 51, 36), list(walls.values())), 2)
    sim.run(records_of(with_solid(BRepBuilderAPI_Transform(s, turn, True).Shape(), job)))
    p = sim.pts
    d = {k: w(p) for k, w in walls.items()}
    want = np.where(d[-12] < 0, -12.0, -18.0)
    for z in (-2, -5, -18, -16):
        want[d[z] < 0] = z
    near = np.min([np.abs(v) for v in d.values()], axis=0) < 0.05
    assert (sim.h[~near] >= want[~near] - 1e-6).all()                           # no gouge
    part_z = np.array([c.frames.point(back, (*q, 0))[2] for q in p])
    left = (sim.h > want + 0.05) & ~near & ((plane[0] == 0) | (part_z > ends.min(0)[2] + 11.6))    # the holding side stays
    assert not left.any(), p[left][:5]


def test_limit_is_a_wall():
    s = cad.box(-40, 40, -30, 30, -40, -10)
    job = job_for(["area_finish"], {"type": "step"}, ([-40, -30, -40], [40, 30, 0]), bottom=-10)
    job["plan"]["operations"][0]["info"] = {"limit": [-41, -31, 5, 31]}
    sim = Sim(cloud((-40, -30, 40, 30)), 0)
    sim.run(records_of(with_solid(s, job)))
    assert np.allclose(sim.h[sim.pts[:, 0] < 4.95], -10) and np.allclose(sim.h[sim.pts[:, 0] > 5.05], 0)


@pytest.mark.parametrize("past", [None, 6.0])
def test_slot_that_runs_out_at_the_end_towards_the_grip(past):
    """Without a limit a tilted tool goes 0.5 mm past the end of the part; a limit of the plan decides instead."""
    part = cad.cut(cad.box(-20, 20, -20, 20, -30, 0), cad.box(15, 21, -6, 6, -31, -10))
    job = job_for(["area_finish"], {"type": "slot"}, ([-20, -20, -60], [20, 20, 0]), plane=(90, 0), top=20, bottom=15, holding=(-50, -60))
    if past:
        job["plan"]["operations"][0]["info"] = {"limit": [9, -7, 30 + past, 7]}
    sim = Sim(cloud((0, -20, 60, 20), [lambda p: rounded_rect(p, 40, 12, 0, at=(30, 0))]), 20)
    sim.run(records_of(with_solid(part, job)))
    x, y = sim.pts.T                                                            # local x = -z of the part
    assert (sim.h[(x < 30) & ((np.abs(y) > 6.05) | (x < 9.95))] >= 20 - 1e-6).all()
    assert (sim.h[x > 30 + (past or 0.5) + 0.05] >= 20 - 1e-6).all()            # nothing is cut further down
    corner = (x > 25) & (x < 29.95) & (np.abs(y) < 5.95)
    assert bool(sim.h[corner].max() < 15.05) is bool(past)


def test_free_form_sides_are_roughed_in_small_stairs():
    job, dome = dome_job(["area_rough"], [EM10])
    job["tools"]["assignments"][0]["depth_of_cut"] = 6
    sim = Sim(cloud((-24, -24, 24, 24)), 0)
    sim.run(records_of(job))
    rho = np.hypot(*sim.pts.T)
    away = np.hypot(rho, sim.h - dome["centre"]) - dome["r"]                    # distance from the sphere
    ring = (rho > 4) & (rho < 16)
    assert away[ring].min() > 0.05 and away[ring].max() < 1.8


# ---- the stock as the operations before have left it

def test_holes_in_a_flange_are_drilled_from_close_above_it():
    chain = planned("X01_flanged_shaft")
    cycle = next(r for n in chain["plan"]["operations"] if n["features"] == ["F5"] for r in moves(chain["records"], n["id"]) if r["rec"] == "cycle")
    assert cycle["clear"] <= 2.5 or cycle["clear"] - cycle["bottom"] < 25


def test_drill_point_may_not_enter_a_flat_floor():
    part = cad.cut(cad.box(-20, 20, -20, 20, -30, 0), cad.drill(8, (0, 0, 0), (0, 0, -1), 12))
    job = job_for(["drill"], {"type": "hole"}, ([-20, -20, -30], [20, 20, 0]), tools=[DRILL], bottom=-12)
    with pytest.raises(ValueError, match="flat floor"):
        records_of(with_solid(part, job))


# ---- real chain and Verifier

def planned(ident):
    part = geometry.load(SAMPLES / f"{ident}.stp")
    found = features.recognise(part)
    plan = planning.make_plan(part.data, found)
    records = pipeline.toolpath(part.data, found, plan, tooling.select(part.data, found, plan), part)
    return {"part": part, "features": found, "plan": plan, "records": records}


@pytest.mark.parametrize("ident", ["M03_manifold_block", "X02_hex_fitting"])
def test_samples_pass_the_verifier(ident):
    d = planned(ident)
    v = verify.run(d["part"], d["features"], d["records"])
    assert v["passed"], v


# ---- T-slot, chamfer, countersink

def t_slot_job(**tool):
    s = cad.cut(cad.box(-30, 30, -20, 20, -25, 0), cad.box(-5.5, 5.5, -21, 21, -10, 1), cad.box(-10, 10, -21, 21, -18, -10))
    f = {"type": "t_slot", "open": True, "neck_width": 11, "head_width": 20, "info": {"head_height": 8}, **{k: v for k, v in milled(
        rect(11, 40, 0)).items() if k == "contour"}}
    cutter = {"t": 1, "catalogue": "t", "kind": "t_slot_cutter", "name": "T", "dia": 18, "width": 8, "neck_dia": 8, **tool}
    return with_solid(s, job_for(["t_slot_mill"], f, ([-32, -22, -40], [32, 22, 0]), tools=[cutter], top=-10, bottom=-18))


def test_t_slot_goes_through_the_head_and_never_up_inside():
    m = list(moves(records_of(t_slot_job())))
    cuts = [r["p"] for r in m if r["rec"] == "line"]
    assert {p[2] for p in cuts} == {-18.0} and {p[0] for p in cuts} == {0.0, 1.0, -1.0}
    assert all(abs(r["p"][1]) >= 22 + 9 for r in m if r["rec"] == "rapid")      # up and down only outside
    with pytest.raises(ValueError, match="neck"):
        records_of(t_slot_job(neck_dia=10))


V90 = {"t": 1, "catalogue": "c", "kind": "chamfer_mill", "name": "V", "dia": 10, "tip_dia": 1, "point_angle": 90}


@pytest.mark.parametrize("side", ["left", "right"])
def test_chamfer_along_a_sharp_edge(side):
    """The cone lies on the line from the wall, 1.5 below the top, to the top face, 1.5 from the edge."""
    f = {"type": "chamfer", "width": 1.5, "depth": 1.5, "info": {"material": side}, "contour": milled(rect(60, 40, 8))["contour"]}
    job = job_for(["chamfer_mill"], f, ([-32, -22, -30], [32, 22, 0]), tools=[V90], bottom=-1.5)
    cuts = [r for r in moves(records_of(job)) if r["rec"] in ("line", "arc")]
    z = {r["p"][2] for r in cuts}
    assert z == {-1.8}
    away = rounded_rect(np.array([r["p"][:2] for r in cuts[1:-2]]), 60, 40, 8) * (1 if side == "left" else -1)
    assert np.allclose(away, 0.5 + 0.3, atol=1e-3)                              # radius of the cone 1.5 below the top
    corners = [r for r in cuts if r["rec"] == "arc" and abs(r["centre"][0]) == 22]
    assert corners and all(r["ccw"] is (side == "right") for r in corners)      # climb milling


@pytest.mark.parametrize("dia", [9, 14])
def test_countersink(dia):
    job = job_for(["chamfer_mill"], {"type": "hole", "csink_angle": 90}, ([-20, -20, -20], [20, 20, 0]), tools=[V90], bottom=-3)
    job["plan"]["operations"][0]["dia"] = dia
    cuts = [r for r in moves(records_of(job)) if r["rec"] in ("line", "arc")]
    low = min(r["p"][2] for r in cuts)
    reach = max(math.hypot(*r["p"][:2]) for r in cuts if r["p"][2] == low)
    assert reach + 0.5 - low == pytest.approx(dia / 2, abs=1e-3)                # the rim is where the cone meets the top
    assert all(r["p"][2] > 0 for r in moves(records_of(job)) if r["rec"] == "rapid")


# ---- free form

def dome_job(kinds, tools):
    """A cap of a sphere, 9 high and 32 wide, on a flat block."""
    r, centre = (16 ** 2 + 9 ** 2) / 18, -(16 ** 2 + 9 ** 2) / 18
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Pnt
    ball = cad.cut(BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, centre), r).Shape(), cad.box(-99, 99, -99, 99, -99, -10))
    s = cad.fuse(cad.box(-24, 24, -24, 24, -30, -9), ball)
    tris, face = solid.triangles(s)
    top = int(face[tris[:, :, 2].max(1).argmax()])
    f = {"type": "freeform_surface", "faces": [f"f{top}"]}
    return with_solid(s, job_for(kinds, f, ([-24, -24, -30], [24, 24, 0]), tools=tools, bottom=-9)), {"r": r, "centre": centre}


def test_drop_cutter_on_a_sphere():
    job, dome = dome_job(["surface_finish"], [EM10])
    view = solid.View(solid.triangles(job["solid"].shape), np.array(c.frames.IDENTITY))
    p = np.linspace(-14, 14, 57) + 0.3j
    z = surface.DropCutter(view.tris, view.normal, 4.0)(p)
    want = np.sqrt((dome["r"] + 4) ** 2 - np.abs(p) ** 2) + dome["centre"] - 4
    assert np.abs(z - want).max() < 0.005


def test_ball_and_end_mill_finish_a_dome():
    ball = {**EM10, "t": 1, "kind": "ball_mill", "dia": 8, "name": "B8"}
    job, dome = dome_job(["surface_finish", "waterline_finish"], [ball, {**EM10, "t": 2, "dia": 8}])
    job["plan"]["operations"][1]["top"] = -7
    job["tools"]["assignments"][1]["depth_of_cut"] = 0.1
    records = records_of(job)
    n = 700
    k = np.arange(n) + 0.5                                                      # points spread evenly over the cap
    up = 1 - (1 + (dome["centre"] + 9.0) / -dome["r"] * -1) * k / n * 0.999
    a = k * math.pi * (3 - math.sqrt(5))
    q = np.stack([np.sqrt(1 - up ** 2) * np.cos(a), np.sqrt(1 - up ** 2) * np.sin(a), up], 1) * dome["r"] + [0, 0, dome["centre"]]
    left, last, flat = np.full(n, 9.0), None, False
    for r in records:
        if r["rec"] == "op":
            flat, last = r["type"] == "waterline_finish", None
        if "p" not in r:
            continue
        p = np.array(r["p"])
        if last is not None and r["rec"] != "rapid":
            way = [last, p]
            if r["rec"] == "arc":
                g = curves.Seg(complex(*last[:2]), complex(*p[:2]), complex(*r["centre"][:2]), r["ccw"]).samples(0.3)
                way = np.stack([g.real, g.imag, np.linspace(last[2], p[2], len(g))], 1)
            for u, v in zip(way, way[1:]):
                d, m = v - u, 2 if flat else 3
                w = q - u - ([0, 0, 0] if flat else [0, 0, 4])
                t = np.clip(w[:, :m] @ d[:m] / max(d[:m] @ d[:m], 1e-12), 0, 1)
                off = np.linalg.norm(w[:, :m] - t[:, None] * d[:m], axis=1) - 4
                under = u[2] - q[:, 2]
                left = np.minimum(left, np.where((off > 0) & (under > 0), np.hypot(off, under), np.maximum(off, under)) if flat else off)
        last = p
    assert left.min() > -0.01 and left.max() < 0.05


def test_ball_follows_a_rounded_edge():
    """Every pass keeps the ball at its own radius from the rounding, and moves between passes stay outside it."""
    part = cad.prism([(-20, -30), (20, -30), (20, 0, "r", 2), (-20, 0, "r", 2)], (0, 15, 0), (1, 0, 0), (0, -1, 0), 30)
    edges = [{"closed": False, "segments": [{"kind": "line", "from": [x, -y, 0], "to": [x, y, 0]}]} for x, y in ((20, 15), (-20, -15))]
    f = {"type": "fillet", "corner_r": 2, "at": [[20, 0, 0], [-20, 0, 0]], "contour": edges[0],
         "info": {"material": "left", "contours": edges}}
    ball = {**EM10, "kind": "ball_mill", "dia": 6}
    job = job_for(["surface_finish"], f, ([-20, -15, -30], [20, 15, 0]), tools=[ball], bottom=-8)
    cuts = np.array([r["p"] for r in moves(records_of(with_solid(part, job))) if r["rec"] == "line"])
    off = np.hypot(np.abs(cuts[:, 0]) - 18, cuts[:, 2] + 3 + 2) - 5
    assert off.min() > -1e-3 and {-5.0, 0.0} <= set(cuts[:, 2]) and len(set(cuts[:, 2])) > 8


def knuckles():
    """Two lying half cylinders, R10, on a block, with a gap between them: x -30..-10 and 10..30."""
    s = cad.box(-40, 40, -25, 25, -30, -10)
    for x in (-30, 10):
        s = cad.fuse(s, cad.cut(cad.drill(20, (x + 0.5, 0, -10), (1, 0, 0), 19.5), cad.box(-99, 99, -99, 99, -99, -10.5)))
    return s


def ball_gouge(records, tool, inside):
    """How deep the ball goes into the solid: the distance of points `inside` it from every feed move."""
    deep, last = 0.0, None
    for r in moves(records):
        p = np.array(r["p"])
        if last is not None and r["rec"] == "line":
            u, d = last + [0, 0, tool["dia"] / 2], p - last
            t = np.clip((inside - u) @ d / (d @ d), 0, 1)
            deep = max(deep, tool["dia"] / 2 - np.linalg.norm(inside - u - t[:, None] * d, axis=1).min())
        last = p
    return deep


def test_ball_drops_over_a_sharp_edge_without_cutting_it():
    s = knuckles()
    tris, face = solid.triangles(s)
    round_ = {int(f) for f, t in zip(face, tris) if t[:, 2].max() > -9 and np.ptp(t[:, 0]) > 1}
    job = job_for(["surface_finish"], {"type": "freeform_surface", "faces": [f"f{i}" for i in round_]}, ([-40, -25, -30], [40, 25, 0]),
                  tools=[{**EM10, "kind": "ball_mill", "dia": 8}], bottom=-10)
    records = records_of(with_solid(s, job))
    a = np.radians(np.arange(5, 176, 2.5))
    rim = np.concatenate([np.stack([np.full(len(a), x), 10 * np.cos(a), 10 * np.sin(a) - 10], 1) for x in (-30, -20, -10, 10, 20, 30)])
    assert ball_gouge(records, {"dia": 8}, rim) < 0.008


def test_waterline_keeps_to_the_surface():
    """The block under the knuckles is steep all round, but only the two foot lines of each knuckle are gone along."""
    s = knuckles()
    tris, face = solid.triangles(s)
    round_ = {int(f) for f, t in zip(face, tris) if t[:, 2].max() > -9 and np.ptp(t[:, 0]) > 1}
    job = job_for(["waterline_finish"], {"type": "freeform_surface", "faces": [f"f{i}" for i in round_]}, ([-40, -25, -30], [40, 25, 0]),
                  tools=[{**EM10, "dia": 8}], top=-8, bottom=-10)
    job["tools"]["assignments"][0]["depth_of_cut"] = 0.5
    cuts = [r["p"] for r in moves(records_of(with_solid(s, job))) if r["rec"] != "rapid"]
    assert len({p[2] for p in cuts if p[2] < -8}) >= 4 and min(p[2] for p in cuts) == -10
    along = [p for p in cuts if abs(abs(p[1]) - 14) < 0.2]
    assert along and not [p for p in cuts if abs(p[0]) < 5 and p[2] < -6]       # not round the ends or through the gap
    assert min(math.hypot(max(abs(p[1]) - 4, 0), p[2] + 10) for p in cuts if 10 <= abs(p[0]) <= 30) > 10 - 0.01


# ---- geometry

def test_shadow_outline_has_the_true_arcs():
    s, _ = stepped()
    view = solid.View(solid.triangles(s), np.array(c.frames.IDENTITY))
    assert view.floors() == [-2, -5, -12, -16, -18]
    (loop,) = solid.outlines(view.shadow(-4))
    assert len(loop) <= 4 and all(abs(g.radius - 10) < 1e-3 and abs(g.c + 25) < 1e-3 for g in loop)


def test_touching_curves_do_not_turn_into_circles():
    """A corner of a millionth of a degree once became a full turn around it, right through the part."""
    a = 1e-6
    loop = [(0, 0), (30, 0), (60, -30 * a), (60, 40), (0, 40)]
    loop = [curves.Seg(complex(*p), complex(*q)) for p, q in zip(loop, loop[1:] + loop[:1])]
    out = curves.Boundary([[g.reversed() for g in reversed(loop)]]).offset(5)
    assert len(out) == 1 and curves.length(out[0]) == pytest.approx(200 + 10 * math.pi, abs=1e-2)


@pytest.mark.parametrize("start, end, want", [(0, -45, {-5: 10, -20: 20, -35: 20, -46: 25}), (-60, -25, {-50: 15, -35: 15, -27: 20, -24: 25, -5: 25})])
def test_turning_leaves_what_lies_behind_a_larger_diameter(start, end, want):
    from cncid.toolpath.milling.stock import turned_outline
    line = [(10, 0), (10, -15), (20, -15), (20, -30), (15, -30), (15, -60)]
    found = {"features": [], "turned_profile": {"outer": [{"kind": "line", "from": a, "to": b} for a, b in zip(line, line[1:])]}}
    job = {"plan": {"stock": {"form": "round_bar", "dia": 50, "z": [2, -80]}}, "features": found}
    pieces = turned_outline(job, [{"mode": "turn", "type": "od_finish", "z_range": [start, end]}])
    for z, r in want.items():
        a, r0, b, r1 = next(p for p in pieces if p[0] <= z <= p[2])
        assert r0 + (r1 - r0) * (z - a) / (b - a) == pytest.approx(r, abs=1e-4)


def test_section_of_stock_cut_from_another_side():
    from cncid.toolpath.milling.stock import Material
    side = c.frames.plane_from_setup({"B": 90, "C": 0})                         # local x = -z, local z = x
    raw = {"min": [-20, -20, -20], "max": [20, 20, 0]}
    m = Material(side, raw, None, [(np.array(c.frames.IDENTITY), [(-8, box(0, -30, 30, 5))])])
    g = m.section(10)                                                           # at x = 10 the part y < 5, z > -8 is gone
    assert g.area == pytest.approx(40 * 20 - 25 * 8) and not g.contains(shapely.Point(4, 0)) and g.contains(shapely.Point(4, 10))
    assert m.height(box(1, -10, 7, 0)) == pytest.approx(0, abs=1.01) and m.height(box(1, 6, 7, 10)) == pytest.approx(20, abs=1e-3)


# ---- what must never happen in silence

def wheel():
    """A disc with a ring cut out between its rim and a hub, 18 deep; the first 2 mm are wider open as a turned bore."""
    return cad.fuse(cad.cut(cad.drill(100, (0, 0, -0.5), (0, 0, -1), 29.5), cad.drill(80, (0, 0, 0), (0, 0, -1), 18)),
                    cad.drill(30, (0, 0, -2.5), (0, 0, -1), 20))


@pytest.mark.parametrize("deep", [-2, -18])
def test_a_ring_is_not_taken_for_a_hole_of_another_operation(deep):
    job = job_for(["area_finish", "bore_mill"], {"type": "boss"}, ([-50, -50, -30], [50, 50, 0]), bottom=-18)
    job["features"]["features"].append({"id": "F2", "type": "bore", "dia": 80, "z": [0, deep]})
    job["plan"]["operations"][1].update(features=["F2"], dia=80, info={"at": [[0, 0, 0]]})
    del job["tools"]["assignments"][1]                              # the second one is only planned here
    sim = Sim(cloud((-50, -50, 50, 50)), 0)
    sim.run(records_of(with_solid(wheel(), job)))
    rho = np.hypot(*sim.pts.T)
    assert np.allclose(sim.h[(rho > 15.1) & (rho < 39.9)], -18, atol=1e-6)


def test_a_place_too_tight_for_the_cutter_is_named():
    part = cad.cut(cad.box(-30, 30, -20, 20, -20, 0), cad.box(-25, -5, -10, 10, -8, 1, r=6), cad.box(8, 18.5, -5.25, 5.25, -8, 1, r=5.2))
    job = job_for(["area_finish"], {"type": "step"}, ([-30, -20, -20], [30, 20, 0]), bottom=-8)
    job = with_solid(part, job)
    milling.make(job["plan"]["operations"][0], job["tools"]["assignments"][0], EM10, job)
    assert len(job["warnings"]) == 1 and "near X1" in job["warnings"][0] and "too little room" in job["warnings"][0]


def test_holder_and_shank_are_kept_out_of_the_stock_beside_the_cut():
    part = cad.cut(cad.box(-40, 40, -30, 30, -50, 0), cad.box(-10, 10, -31, 31, -30, 1))
    for more, trouble in (({}, None), ({"stickout": 25, "holder_dia": 40}, "holder"), ({"flute_len": 20, "shank_dia": 14, "stickout": 60}, "shank"),
                          ({"stickout": 35, "holder_dia": 40}, None)):
        job = with_solid(part, job_for(["slot_mill"], {**milled(rect(20, 60, 0)), "type": "slot", "open": True},
                                       ([-40, -30, -50], [40, 30, 0]), tools=[{**EM10, **more}], bottom=-30))
        if trouble:
            with pytest.raises(ValueError, match=trouble):
                records_of(job)
        else:
            records_of(job)


def test_an_edge_that_cannot_be_followed_and_an_empty_operation_are_refused():
    corner = {"closed": False, "segments": [{"kind": "arc", "from": [3, 0, 0], "to": [0, 3, 0], "centre": [0, 0, 0], "ccw": True}]}
    f = {"type": "fillet", "corner_r": 1, "contour": corner, "info": {"material": "right"}}
    ball = {**EM10, "kind": "ball_mill", "dia": 12}
    with pytest.raises(ValueError, match="too small for the cutter"):
        records_of(with_solid(cad.box(-20, 20, -20, 20, -40, -20), job_for(["surface_finish"], f, ([-20, -20, -40], [20, 20, 0]), tools=[ball], bottom=-15)))
    s, _ = stepped()
    job = job_for(["waterline_finish"], {"type": "freeform_surface", "faces": ["f1"]}, ([-45, -30, -40], [45, 30, 0]), top=-1, bottom=-1.5)
    with pytest.raises(ValueError):
        records_of(with_solid(s, job))


def test_countersink_wider_than_the_pocket_around_it_is_refused():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    part = cad.cut(cad.box(-30, 30, -30, 30, -30, 0), cad.box(-6, 6, -6, 6, -10, 1, r=2), cad.drill(5, (0, 0, -10), (0, 0, -1), 21),
                   cad.box(12, 28, -8, 8, -10, 1, r=2), cad.drill(5, (20, 0, -10), (0, 0, -1), 21),
                   *[BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(x, 0, -11), gp_Dir(0, 0, 1)), 2.5, 3.5, 1).Shape() for x in (0, 20)])
    big = {**V90, "dia": 14}
    for x, fits in ((20, True), (0, False)):
        job = job_for(["chamfer_mill"], {"type": "hole", "at": [[x, 0, -10]]}, ([-30, -30, -30], [30, 30, 0]), tools=[big], top=-10, bottom=-11)
        job["plan"]["operations"][0].update(dia=7, info={"angle": 90, "hole_dia": 5})
        if fits:
            assert all(r["p"][2] > 0 for r in moves(records_of(with_solid(part, job))) if r["rec"] == "rapid")
        else:
            with pytest.raises(ValueError, match="does not fit"):
                records_of(with_solid(part, job))


@pytest.mark.parametrize("corner_r, left", [(0, 0.7), (1.0, 0.0)])
def test_pocket_around_a_hub_with_a_rounded_foot(corner_r, left):
    """The hub has R1 at its foot, the outer wall none. A square cutter stays off the rounding, a rounded one follows it."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    ring = BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, -9), gp_Dir(0, 0, 1)), 11, 1).Shape()
    hub = cad.cut(cad.turned([(0, 0), (10, 0), (10, -9), (11, -9), (11, -12), (0, -12)]), ring)
    hub = cad.fuse(hub, cad.turned([(0, 0), (10, 0), (10, -9), (0, -9)]))
    part = cad.fuse(cad.cut(cad.box(-40, 40, -40, 40, -30, 0), cad.drill(60, (0, 0, 0), (0, 0, -1), 10)), hub)
    f = milled(round_contour(60, (0, 0)), [round_contour(20, (0, 0))])
    job = with_solid(part, job_for(["pocket_finish"], f, ([-40, -40, -30], [40, 40, 0]), tools=[{**EM10, "corner_r": corner_r}], bottom=-10))
    sim = Sim(cloud((-40, -40, 40, 40), [lambda p: circle(p, 20, (0, 0)), lambda p: circle(p, 60, (0, 0))]), 0)
    sim.run(records_of(job))
    rho = np.hypot(*sim.pts.T)
    want = np.where(rho < 10, 0, np.where(rho > 30, 0, np.where(rho < 11, -9 - np.sqrt(np.maximum(1 - (11 - rho) ** 2, 0)), -10)))
    near = (np.abs(rho - 10) < 0.05) | (np.abs(rho - 30) < 0.05)
    assert (sim.h - want)[~near].min() > -0.02                                  # neither goes into the rounding
    foot = (rho > 10.05) & (rho < 10.95)
    over = (sim.h - want)[foot].max()
    assert (over < 0.05) if corner_r else (over > left)
    assert (sim.h - want)[(rho > 11.05) & (rho < 28.9) & ~near].max() < 0.05


def test_step_with_a_fillet_at_its_foot():
    """A square cutter cuts the wall down to the fillet on its own line and stays off the fillet. A ball then follows only the
    face named in info.faces, tilted half way between wall and floor."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    corner = cad.cut(cad.box(4, 10, -20, 20, -30, -24), BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(4, -21, -24), gp_Dir(0, 1, 0)), 6, 42).Shape())
    part = cad.clean(cad.fuse(cad.box(-25, 25, -20, 20, -40, -30), cad.box(10, 25, -20, 20, -40, 0), corner))
    tris, face = solid.triangles(part)
    fillet = next(int(f) for f in np.unique(face) if np.ptp(tris[face == f][:, :, 0]) == pytest.approx(6, abs=1e-3)
                  and np.ptp(tris[face == f][:, :, 2]) == pytest.approx(6, abs=1e-3) and tris[face == f][:, :, 2].max() < -23)
    job = with_solid(part, job_for(["area_finish"], {"type": "step", "faces": ["f1"]}, ([-25, -20, -60], [25, 20, 0]), bottom=-30))
    sim = Sim(cloud((-25, -20, 25, 20), [lambda p: p[:, 0] - 10]), 0)
    sim.run(records_of(job))
    x = sim.pts[:, 0]
    want = np.where(x > 10, 0, np.where(x > 4, -24 - np.sqrt(np.maximum(36 - (x - 4) ** 2, 0)), -30))
    near = np.abs(x - 10) < 0.05
    assert (sim.h - want)[~near].min() > -0.01 and np.allclose(sim.h[x < 3.9], -30, atol=1e-6)
    assert sim.h[(x > 5) & (x < 9.9)].max() == pytest.approx(-24, abs=1e-2)     # not a skin all the way up the wall
    view = c.frames.plane_from_setup({"B": 45, "C": 180})
    top, low = (c.frames.point(view, p)[2] for p in ((10, 0, -24), (4 + 18 ** 0.5, 0, -24 - 18 ** 0.5)))
    job = with_solid(part, job_for(["surface_finish"], {"type": "step", "faces": ["f1"]}, ([-25, -20, -60], [25, 20, 0]), plane=(45, 180),
                                   tools=[{**EM10, "kind": "ball_mill"}], top=float(top), bottom=float(low) - 0.01))
    job["plan"]["operations"][0]["info"] = {"faces": [f"f{fillet}"]}
    axis = c.frames.point(view, (4, 0, -24))
    cuts = np.array([r["p"] for r in moves(records_of(job)) if r["rec"] == "line"])
    off = np.hypot(cuts[:, 0] - axis[0], cuts[:, 2] + 5 - axis[2])               # the middle of the ball stays 1 from the axis
    assert off.max() < 1.05 and (off > 0.98).mean() > 0.5


@pytest.mark.parametrize("foot, corner_r, fits", [(0.5, 0.5, True), (0.5, 0, False), (1.0, 0.5, False), (0, 0, True), (0.3, 0.3, True), (0.5, 1.0, True)])
def test_bore_with_a_rounded_foot(foot, corner_r, fits):
    """A cutter with the same corner radius as the foot makes it; a sharper one would cut into it."""
    r = [(6, 0), (6, -5, "r", foot), (0, -5), (0, 0)] if foot else [(6, 0), (6, -5), (0, -5), (0, 0)]
    part = cad.cut(cad.box(-20, 20, -20, 20, -20, 0), cad.turned(r))
    job = with_solid(part, job_for(["bore_mill"], {"type": "bore"}, ([-20, -20, -20], [20, 20, 0]), tools=[{**EM10, "corner_r": corner_r}], bottom=-5))
    job["plan"]["operations"][0].update(dia=12, info={"at": [[0, 0, 0]]})
    if fits:
        records_of(job)
    else:
        with pytest.raises(ValueError, match="foot of the bore"):
            records_of(job)


def test_no_arc_is_too_small_for_three_decimals():
    s = SimpleNamespace(a={"feed": 100}, safe=10, air=2)
    from cncid.toolpath.milling.scene import Path as Moves
    path = Moves(s)
    path.rapid(10 + 0j, 0)
    for r, turn in ((0.001, 0.5), (0.015, 0.25), (5.0, 1e-5), (0.5, 0.25)):
        a, c = path.p, path.p - r
        path.seg(curves.Seg(a, c + r * np.exp(2j * math.pi * turn), complex(c), True))
    arcs = [m for m in path.moves if m["rec"] == "arc"]
    assert len(arcs) == 1 and abs(arcs[0]["p"][0] - arcs[0]["centre"][0]) < 1e-3
    ends = [m["p"] for m in path.moves]
    assert all(math.dist(p, q) > 5e-5 for p, q in zip(ends, ends[1:]))


@pytest.mark.parametrize("corner_r", [0, 1.0])
def test_a_foot_larger_than_the_corner_of_the_cutter_is_made_in_steps(corner_r):
    part = cad.cut(cad.box(-30, 30, -30, 30, -20, 0), cad.turned([(0, 0), (20, 0), (20, -8, "r", 2), (0, -8)]))
    tris, face = solid.triangles(part)
    foot = next(int(f) for f in np.unique(face) if tris[face == f][:, :, 2].max() < -5.9 and 1.9 < np.ptp(tris[face == f][:, :, 2]) < 2.1)
    job = job_for(["pocket_finish", "waterline_finish"], {**milled(round_contour(40, (0, 0))), "faces": [f"f{foot}"]}, ([-30, -30, -20], [30, 30, 0]),
                  tools=[{**EM10, "corner_r": corner_r}], bottom=-8)
    job["plan"]["operations"][1].update(top=-6, info={"faces": [f"f{foot}"]})
    job["tools"]["assignments"][1]["depth_of_cut"] = 0.2
    sim = Sim(cloud((-30, -30, 30, 30), [lambda p: circle(p, 40, (0, 0))], step=0.25), 0)
    sim.run(records_of(with_solid(part, job)))
    rho = np.hypot(*sim.pts.T)
    at = (rho > 18.02) & (rho < 19.9)
    deep = np.hypot(rho[at] - 18, sim.h[at] + 6) - 2                             # square to the rounding: < 0 is left, > 0 is cut into it
    assert deep.max() < 0.02 and deep.min() > -0.04


@pytest.mark.parametrize("radius, foot", [(55, 0.5), (75, 5), (10, 1)])
def test_mesh_lies_on_long_thin_roundings(radius, foot):
    """The mesher alone goes up to ten times further off there than it is asked to."""
    part = cad.turned([(0, 0), (radius + 10, 0), (radius + 10, -30), (radius, -30), (radius, -10, "r", foot), (0, -10)])
    tris, face = solid.triangles(part)
    ring = next(f for f in np.unique(face) if np.ptp(tris[face == f][:, :, 2]) == pytest.approx(foot, abs=1e-6))
    t = tris[face == ring]
    p = np.vstack([t.mean(1), ((t + np.roll(t, 1, axis=1)) / 2).reshape(-1, 3)])
    off = np.hypot(np.hypot(p[:, 0], p[:, 1]) - (radius - foot), p[:, 2] + 10 + foot) - foot
    assert np.abs(off).max() < 0.006
    size = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    assert size.sum() / 2 == pytest.approx(math.pi ** 2 * foot * (radius - foot) + 2 * math.pi * foot ** 2, rel=1e-3)      # no gap, no overlap


def test_flutes_reach_the_top_of_what_they_cut():
    """The plan says 0 for the top, but 8 mm of raw stock stand above it. Areas begin at the real top; a closed pocket is refused."""
    part = cad.cut(cad.box(-30, 30, -20, 20, -30, 0), cad.box(-15, 15, -10, 10, -6, 1, r=6))
    short = {**EM10, "flute_len": 4, "neck_dia": 9.6, "shank_dia": 10, "stickout": 40, "info": {"reach": 30}}

    def job(kinds, f):
        j = with_solid(part, job_for(kinds, f, ([-30, -20, -30], [30, 20, 8]), tools=[{**EM10, "dia": 12, "flute_len": 30}, short], bottom=-6))
        j["plan"]["operations"][0].update(bottom=7, top=8)
        return j
    j = job(["face_mill", "area_finish"], {"type": "step"})
    j["plan"]["operations"][0]["info"] = {"limit": [20, -20, 30, 20]}           # so that the later operation is not the first
    records = records_of(j)
    levels = sorted({r["p"][2] for r in moves(records, 2) if r["rec"] in ("line", "arc")}, reverse=True)
    assert levels[0] >= 4 and all(a - b <= 4 for a, b in zip(levels, levels[1:])) and levels[-1] == -6
    j = job(["face_mill", "pocket_finish"], milled(rect(30, 20, 6)))
    j["plan"]["operations"][0]["info"] = {"limit": [20, -20, 30, 20]}
    with pytest.raises(ValueError, match="mm of flutes"):
        records_of(j)


def test_a_cutter_that_does_not_fit_says_so():
    part = cad.cut(cad.box(-30, 30, -20, 20, -20, 0), cad.box(-31, 31, -4.5, 4.5, -8, 1))
    job = with_solid(part, job_for(["area_finish"], {"type": "slot"}, ([-30, -20, -20], [30, 20, 0]), bottom=-8))
    make = (job["plan"]["operations"][0], job["tools"]["assignments"][0], EM10, job)
    milling.make(*make)                                                         # it cuts a little at both mouths of the slot
    assert len(job["warnings"]) == 1 and "does not fit where the material is" in job["warnings"][0] and "at most 9.0 mm" in job["warnings"][0]
    make[0]["info"] = {"limit": [-20, -20, 20, 20]}
    with pytest.raises(ValueError, match="does not fit where the material is"):
        milling.make(*make)


def test_the_foot_pass_does_not_go_down_into_what_the_square_cutter_left():
    ring = [(9, -10), (13, -10), (13, -6), (9, -6)]
    foot = cad.cut(cad.turned(ring), cad.cut(cad.turned([(10, -10), (13, -10), (13, -6), (10, -6)]),
                                             cad.turned([(10, -10), (13, -10), (10.878, -9.1213), (10, -7)])))
    part = cad.fuse(cad.cut(cad.box(-40, 40, -40, 40, -30, 0), cad.drill(60, (0, 0, 0), (0, 0, -1), 10)), cad.drill(20, (0, 0, -0.5), (0, 0, -1), 20), foot)
    f = milled(round_contour(60, (0, 0)), [round_contour(20, (0, 0))])
    job = with_solid(part, job_for(["pocket_finish", "pocket_finish"], f, ([-40, -40, -30], [40, 40, 0]),
                                   tools=[EM10, {**EM10, "t": 2, "corner_r": 3.0}], bottom=-10))
    sim = Sim(cloud((-40, -40, 40, 40)), 0)
    sim.run(records_of(job))                                                    # checks every rapid against what is really there


@pytest.mark.parametrize("hub, fits", [(0, True), (20, True), (36, False)])
def test_large_countersink_in_a_shallow_recess(hub, fits):
    """The edge of a recess 40 wide and only 2 deep: the cone has to run high up, and stay near the wall if a hub is there."""
    part = cad.cut(cad.box(-30, 30, -30, 30, -20, 0), cad.drill(40, (0, 0, 0), (0, 0, -1), 2), cad.turned([(0, 0), (20.5, 0), (20, -0.5), (0, -0.5)]))
    if hub:
        part = cad.fuse(part, cad.drill(hub, (0, 0, 0.5 - 0.5 - 0.5), (0, 0, -1), 5))
    job = with_solid(part, job_for(["chamfer_mill"], {"type": "hole"}, ([-30, -30, -20], [30, 30, 0]), tools=[{**V90, "dia": 6, "tip_dia": 0.5}], bottom=-0.5))
    job["plan"]["operations"][0].update(dia=41, info={"angle": 90, "hole_dia": 40})
    if not fits:
        with pytest.raises(ValueError, match="does not fit"):
            records_of(job)
        return
    cuts = [r["p"] for r in moves(records_of(job)) if r["rec"] == "arc"]
    low = min(p[2] for p in cuts)
    assert low > -2 and max(math.hypot(*p[:2]) for p in cuts) + 0.25 - low == pytest.approx(20.5, abs=1e-3)


@pytest.mark.parametrize("bore", [14, 13.2])
def test_countersink_at_the_step_inside_a_bore(bore):
    """Low on the cone there is room at the step, but further up the full width of the cutter must clear the bore above."""
    part = cad.cut(cad.box(-20, 20, -20, 20, -20, 0), cad.drill(bore, (0, 0, 0), (0, 0, -1), 4), cad.drill(12, (0, 0, 0), (0, 0, -1), 21),
                   cad.turned([(0, -4), (6.5, -4), (6, -4.5), (0, -4.5)]))
    job = with_solid(part, job_for(["chamfer_mill"], {"type": "hole", "at": [[0, 0, -4]]}, ([-20, -20, -20], [20, 20, 0]),
                                   tools=[{**V90, "dia": 12, "tip_dia": 0.1}], top=-4, bottom=-4.5))
    job["plan"]["operations"][0].update(dia=13, info={"angle": 90, "hole_dia": 12})
    cuts = [r["p"] for r in moves(records_of(job)) if r["rec"] != "rapid"]
    assert max(math.hypot(*p[:2]) for p in cuts) + 6 < bore / 2


def test_union_survives_shapes_that_a_grid_breaks(monkeypatch):
    real, calls = shapely.union_all, []

    def picky(g, grid_size=None, **more):
        calls.append(grid_size)
        if len(calls) < 3:
            raise shapely.GEOSException("TopologyException: unable to assign free hole to a shell")
        return real(g, **more)
    monkeypatch.setattr(solid.shapely, "union_all", picky)
    assert solid.union([box(0, 0, 2, 1), box(1, 0, 3, 1)]).area == pytest.approx(3, abs=1e-3) and len(calls) == 3


@pytest.mark.parametrize("stickout, together", [(14, False), (40, True)])
def test_holder_stays_clear_of_a_hub_between_two_holes(stickout, together):
    """At every hole the holder has room, but the straight way to the next hole, low over the floor, leads it into the hub."""
    part = cad.fuse(cad.cut(cad.box(-60, 60, -60, 60, -50, 0), cad.drill(110, (0, 0, 0), (0, 0, -1), 33)), cad.drill(45, (0, 0, -0.5), (0, 0, -1), 40))
    at = [[38.5 * math.cos(k * math.pi / 2), 38.5 * math.sin(k * math.pi / 2), -33] for k in range(4)]
    part = cad.cut(part, *[cad.drill(2.5, p, (0, 0, -1), 8, tip=118) for p in at])
    drill = {**DRILL, "dia": 2.5, "flute_len": 14, "shank_dia": 2.5, "holder_dia": 28, "stickout": stickout}
    clear = {**EM10, "t": 1, "flute_len": 60}
    f = {"type": "hole", "at": at, **{k: v for k, v in milled(round_contour(110, (0, 0)), [round_contour(45, (0, 0))]).items() if k == "contour"}}
    job = with_solid(part, job_for(["pocket_finish", "drill"], f, ([-60, -60, -50], [60, 60, 0]), tools=[clear, drill], bottom=-33))
    job["plan"]["operations"][1].update(top=-33, bottom=-41)
    cycles = [r for r in moves(records_of(job), 2) if r["rec"] == "cycle"]
    assert sum(len(r["at"]) for r in cycles) == 4 and len(cycles) == (1 if together else 4)
    assert all(r["clear"] < -30 for r in cycles)


def test_paths_are_kept_for_a_new_plan_but_only_when_nothing_they_depend_on_has_changed(monkeypatch):
    part = cad.cut(cad.box(-30, 30, -20, 20, -30, 0), cad.box(-31, 31, -10, 10, -9, 1))
    job = with_solid(part, job_for(["area_rough", "area_finish"], {"type": "slot"}, ([-30, -20, -30], [30, 20, 0]), bottom=-9))
    job["plan"]["operations"][0]["leave"] = {"wall": 0.3, "floor": 0.2}
    made, real = [], milling._make
    monkeypatch.setattr(milling, "_make", lambda op, *more: made.append(op["id"]) or real(op, *more))

    def again(change=lambda first, second, tools: None):
        """A new plan and new tools, as in a new round of the pipeline."""
        made.clear()
        new = {**job, "plan": json.loads(json.dumps(job["plan"])), "tools": json.loads(json.dumps(job["tools"]))}
        change(*new["plan"]["operations"], new["tools"])
        by = {t["t"]: t for t in new["tools"]["tools"]}
        return [milling.make(o, a, by[a["t"]], new) for o, a in zip(new["plan"]["operations"], new["tools"]["assignments"])], list(made)
    first, ids = again()
    assert ids == [1, 2]
    first[1][0]["p"][0] += 5                                                    # what is handed out is the caller's own
    second, ids = again()
    assert ids == [] and second[0] == first[0] and second[1] != first[1]
    assert again(lambda a, b, t: b.update(info={"long": True}))[1] == [2]       # the first does not depend on this
    assert again(lambda a, b, t: a["leave"].update(wall=0.5))[1] == [1, 2]      # the second finds other stock
    assert again(lambda a, b, t: b.update(bottom=-8))[1] == [1, 2]
    assert again(lambda a, b, t: [x.update(flute_len=12) for x in t["tools"]])[1] == [1, 2]


def test_shadow_does_not_depend_on_what_was_asked_before():
    """Every shadow is built on the next higher one: a flat face exactly at that height belongs to the lower one."""
    part = cad.fuse(cad.box(-30, 30, -20, 20, -30, -8), cad.drill(10, (15, 0, -0.5), (0, 0, -1), 10), cad.box(-25, -5, -10, 10, -12, -3))
    mesh = solid.triangles(part)

    def view():
        return solid.View(mesh, np.array(c.frames.IDENTITY)[:3])
    heights = [0.0, -1.0, -3.0, -5.0, -8.0, -9.0]
    alone = {z: view().shadow(z) for z in heights}
    assert [round(alone[z].area) for z in heights[1:]] == [79, 79, 479, 479, 2400]
    for order in (heights, heights[::-1], [-3.0, -8.0, 0.0, -9.0, -1.0, -5.0]):
        v = view()
        for z in order:
            assert v.shadow(z).symmetric_difference(alone[z]).area < 0.01, (order, z)


def test_a_boss_as_high_as_the_first_level_is_left_standing():
    part = cad.fuse(cad.box(-30, 30, -20, 20, -30, -8), cad.drill(10, (15, 0, -0.5), (0, 0, -1), 10))
    job = with_solid(part, job_for(["area_finish"], {"type": "step"}, ([-30, -20, -30], [30, 20, 2]), tools=[{**EM10, "dia": 6, "flute_len": 60}], bottom=-8))
    job["plan"]["operations"][0]["top"] = 2
    sim = Sim(cloud((11, -3, 19, 3)), 2)
    sim.run(records_of(job))
    boss = np.hypot(sim.pts[:, 0] - 15, sim.pts[:, 1]) < 4.9
    assert boss.any() and sim.h[boss].min() == pytest.approx(0, abs=1e-6)


def test_surface_that_neither_ball_nor_end_mill_reaches():
    """The end of a 3 mm hole that lies on its side in the floor of a slot. The ball leaves it to the waterline below its top;
    that one has to say that it does not fit, not that nothing was left to do."""
    part = cad.cut(cad.box(-20, 20, -20, 20, -20, 0), cad.box(-9, 9, -21, 21, -10, 1), cad.drill(3, (0, 0, -10), (1, 0, 0), 9, tip=118))
    tris, face = solid.triangles(part)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    cone = [int(f) for f in np.unique(face) if 0.8 < abs(n[face == f][0, 0]) / np.linalg.norm(n[face == f][0]) < 0.9]
    assert len(cone) == 1
    ball = {**EM10, "kind": "ball_mill", "dia": 12, "corner_r": 6}
    job = with_solid(part, job_for(["surface_finish", "waterline_finish"], {"type": "freeform_surface", "faces": [f"f{cone[0]}"]},
                                   ([-20, -20, -20], [20, 20, 0]), tools=[ball, {**EM10, "t": 2, "dia": 12}], top=-8.5, bottom=-11.5))
    reasons = [s["reason"] for s in pipeline.toolpath(job["part"], job["features"], job["plan"], job["tools"], job["solid"])[0]["info"]["skipped"]]
    assert len(reasons) == 2 and "finds nothing it can remove" in reasons[0] and "12 mm cutter does not fit" in reasons[1]


@pytest.mark.parametrize("flutes, sound", [(5, False), (30, True)])
def test_neck_of_a_ball_mill_stays_out_of_standing_stock(flutes, sound):
    """No operation has roughed this dome: raw stock stands 9 above its foot. The neck is slimmer than the ball, but higher up than
    the flutes reach nothing clears its way."""
    ball = {**EM10, "kind": "ball_mill", "dia": 8, "corner_r": 4, "flute_len": flutes, "neck_dia": 7.6, "shank_dia": 8, "stickout": 50, "info": {"reach": 40}}
    job, _ = dome_job(["surface_finish"], [ball])
    if sound:
        records_of(job)
    else:
        with pytest.raises(ValueError, match="shank .7.6 mm wide, 5 mm above the tip. would run into material"):
            records_of(job)


@pytest.mark.parametrize("shape", [box(0, 0, 30, 0.3), box(0, 0, 20, 20), shapely.Polygon([(0, 0), (20, 0.5), (0, 1)]), shapely.Point(0, 0).buffer(0.2)])
def test_shrunk_walls_lose_neither_crests_nor_corners(shape):
    """A cutter of radius r that is d narrower at some height has to stay r - d from the shape there, whatever its form."""
    d, r = 0.5, 6.0
    out, need = solid._shrunk(shape, d, r), shape.buffer(r - d, 64)
    assert need.difference(out.buffer(r, 64).buffer(0.004)).area < 1e-3
    assert out.buffer(r, 64).difference(shape.buffer(r, 64).buffer(0.004)).area < 1e-3        # never further off than a square cutter
    if shape.area > 100:                                                        # along straight sides it is exact
        side = out.buffer(r, 64).intersection(box(5, -9, 15, 9)).bounds
        assert side[1] == pytest.approx(d - r, abs=2e-3)


@pytest.mark.parametrize("corner", [0.5, 2.0])
def test_rounded_cutter_beside_a_crest_that_ends_just_above_its_tip(corner):
    """A roof whose ridge stands only 0.12 above a level: there it is far narrower than the rounded corner of the cutter."""
    roof = cad.prism([(-3, -8), (3, -8), (0.05, -1.88), (-0.05, -1.88)], (0, 25, 0), (1, 0, 0), (0, -1, 0), 50)
    part = cad.fuse(cad.box(-30, 30, -25, 25, -20, -8), roof, cad.box(20, 29, -9, 9, -9, -2))      # its top makes that level
    tool = {**EM10, "kind": "bull_mill", "corner_r": corner, "flute_len": 30}
    job = with_solid(part, job_for(["area_finish"], {"type": "step"}, ([-30, -25, -20], [30, 25, 0]), tools=[tool], bottom=-8, top=0))
    job["tools"]["assignments"][0]["depth_of_cut"] = 2.0
    sim = Sim(cloud((-4, -4, 4, 4), step=0.05), 0)
    sim.run(records_of(job))
    x = np.abs(sim.pts[:, 0])
    true = np.where(x < 0.05, -1.88, np.where(x < 3, -1.88 - (x - 0.05) * (6.12 / 2.95), -8))
    assert (sim.h - true).min() > -0.04                                         # at a slope of 64 degrees 0.012 square to it is 0.028


BALL = {**EM10, "kind": "ball_mill"}


def _face(shape, kind):
    """Number of the only face of this kind (as the Geometry stage names it by its surface)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    e, out, k = TopExp_Explorer(shape, TopAbs_FACE), [], 0
    while e.More():
        k += 1
        out += [f"f{k}"] if kind in str(BRepAdaptor_Surface(TopoDS.Face(e.Current())).GetType()) else []
        e.Next()
    assert len(out) == 1
    return out[0]


def test_ball_in_a_half_round_seat_touches_the_upright_wall_at_the_mouth():
    """Radius 12.5 and a ball of 12: only the row 6.5 beside the middle touches the wall up at the mouth."""
    part = cad.cut(cad.box(-30, 30, -12, 12, -30, 0), cad.drill(25, (0, -12, 0), (0, 1, 0), 24.5))
    job = with_solid(part, job_for(["surface_finish"], {"type": "freeform_surface", "faces": [_face(part, "Cylinder")]},
                                   ([-30, -12, -30], [30, 12, 0]), tools=[{**BALL, "dia": 12, "corner_r": 6}], bottom=-12.5))
    x = [r["p"][0] for r in moves(records_of(job)) if r["rec"] == "line"]
    assert all(min(abs(v - side) for v in x) < 0.003 for side in (6.495, -6.495))


def waist_job(dia, bottom=-1.0):
    """A neck of 24, waisted by 2, between two shoulders of 44, from the side: the axis lies at height 0."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    bar = cad.drill(44, (-30, 0, 0), (1, 0, 0), 60)
    ring = cad.cut(cad.drill(60, (-19.5, 0, 0), (1, 0, 0), 39.5), cad.drill(24, (-22, 0, 0), (1, 0, 0), 44))
    hollow = cad.cut(BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), 60, 50).Shape(),
                     cad.box(14, 99, -120, 120, -120, 120), cad.box(-99, -14, -120, 120, -120, 120))
    part = cad.cut(bar, ring, hollow)
    f = {"type": "freeform_surface", "faces": [_face(part, "Torus")]}
    job = with_solid(part, job_for(["area_rough", "waterline_finish"], f, ([-30.5, -22, -22], [30, 22, 22]),
                                   tools=[{**EM10, "dia": 10, "flute_len": 60}, {**EM10, "t": 2, "dia": dia, "flute_len": 60}],
                                   top=22, bottom=bottom, holding=(-60, -90), leave={"wall": 0.3, "floor": 0.1}))
    job["plan"]["operations"][1]["top"] = 2
    return job


def test_end_mill_goes_on_past_the_axis_of_a_waisted_neck():
    """The neck faces away from the tool below its axis; the plan goes 1 further, so that nothing is left between two sides."""
    records = records_of(waist_job(8))
    for side in (1, -1):
        low = [r["p"] for r in moves(records, 2) if r["rec"] in ("line", "arc") and side * r["p"][1] > 0]
        assert min(p[2] for p in low) == -1 and max(p[0] for p in low if p[2] < 0) > 12 and min(p[0] for p in low if p[2] < 0) < -12


@pytest.mark.parametrize("dia, told", [(8, False), (26, True)])
def test_waterline_tells_what_its_cutter_is_too_wide_for(dia, told):
    records = records_of(waist_job(dia))
    assert any("does not fit where the material is" in w and "misses" in w for w in records[0]["info"]["warnings"]) == told


def test_ball_tells_when_the_plan_keeps_it_from_going_down_far_enough():
    part = cad.cut(cad.box(-20, 20, -20, 20, -20, 0), cad.turned([(0, 0), (9, 0), (9, -21), (0, -21)]),
                   cad.cut(cad.turned([(8, 0), (10, 0), (9, -1), (8, -1)]), cad.drill(0.1, (0, 0, 0), (0, 0, -1), 1)))
    cone = {"type": "freeform_surface", "faces": [_face(part, "Cone")]}
    for bottom, told in ((-1, True), (-9, False)):
        job = with_solid(part, job_for(["surface_finish"], cone, ([-20, -20, -20], [20, 20, 0]), tools=[{**BALL, "dia": 12, "corner_r": 6}], bottom=bottom))
        assert any("the plan allows only" in w for w in records_of(job)[0]["info"]["warnings"]) == told


def test_countersink_runs_high_enough_to_stay_out_of_the_holding_zone():
    part = cad.cut(cad.box(-20, 20, -20, 20, -20, 0), cad.drill(12, (0, 0, 0), (0, 0, -1), 21), cad.turned([(0, 0), (6.5, 0), (6, -0.5), (0, -0.5)]))
    low = {}
    for zone in (-15, -3):
        job = with_solid(part, job_for(["chamfer_mill"], {"type": "hole"}, ([-20, -20, -20], [20, 20, 0]), tools=[{**V90, "dia": 12}], bottom=-0.5, holding=(zone, -20)))
        job["plan"]["operations"][0].update(dia=13, info={"angle": 90, "hole_dia": 12})
        low[zone] = min(r["p"][2] for r in moves(records_of(job)))
    assert low[-15] < -4 and -3 <= low[-3] < -0.5


@pytest.mark.parametrize("stickout, sound", [(9.05, True), (8.9, False)])
def test_holder_may_not_go_even_a_tenth_into_material(stickout, sound):
    """A slot 9 deep; the holder passes just above the top, or 0.1 into it."""
    part = cad.cut(cad.box(-30, 30, -20, 20, -20, 0), cad.box(-31, 31, -8, 8, -9, 1))
    tool = {**EM10, "flute_len": 8.8, "shank_dia": 9, "stickout": stickout, "holder_dia": 30}
    job = with_solid(part, job_for(["area_finish"], {"type": "slot"}, ([-30, -20, -20], [30, 20, 0]), tools=[tool], bottom=-9))
    job["tools"]["assignments"][0]["depth_of_cut"] = 3.0
    if sound:
        records_of(job)
    else:
        with pytest.raises(ValueError, match="holder .30 mm wide, 8.9 mm above the tip. would run into material"):
            records_of(job)


def test_ball_is_lifted_where_its_holder_would_touch():
    """Beside a wall 30 high the short holder cannot follow the dome down to its foot: that place is left and named, not all of it."""
    job, dome = dome_job(["surface_finish"], [{**BALL, "dia": 8, "corner_r": 4, "flute_len": 12, "shank_dia": 6, "stickout": 14, "holder_dia": 24}])
    part = cad.fuse(job["solid"].shape, cad.box(23, 28, -24, 24, -30, 20))
    top = _face(part, "Sphere")
    job = with_solid(part, job_for(["surface_finish"], {"type": "freeform_surface", "faces": [top]}, ([-24, -24, -30], [28, 24, 20]),
                                   tools=[job["tools"]["tools"][0]], bottom=-9, top=0))
    job["plan"]["operations"].insert(0, {**job["plan"]["operations"][0], "id": 7, "type": "area_finish", "name": "CLEAR", "top": 20, "bottom": -9})
    job["tools"]["tools"].append({**EM10, "t": 9, "dia": 10, "flute_len": 40})
    job["tools"]["assignments"].insert(0, {**job["tools"]["assignments"][0], "op": 7, "t": 9, "depth_of_cut": 5})
    records = pipeline.toolpath(job["part"], job["features"], job["plan"], job["tools"], job["solid"])
    skipped = records[0]["info"]["skipped"]
    assert len(skipped) == 1 and skipped[0]["partly"] and "holder" in skipped[0]["reason"]
    points = [r["p"] for r in moves(records, 1) if r["rec"] == "line"]
    assert points and all(p[2] + 14 >= 20 for p in points if p[0] + 12 > 23.03)          # the holder stays above the wall beside it
    assert min(p[2] for p in points if p[0] < -5) < -8                          # and the far side is cut down to its foot


@pytest.mark.parametrize("plane, feed", [((60, 0), True), ((0, 0), False)])
def test_last_bit_beside_sloping_stock_goes_at_feed(plane, feed):
    """A rapid straight to the level brushed a ridge 0.02 high, too flat to count as material there (gen/v2/0041)."""
    part = cad.box(-20, 20, -15, 15, -60, -12)
    job = with_solid(part, job_for(["area_rough"], {"type": "step"}, ([-20, -15, -60], [20, 15, 0]), plane=plane,
                                   tools=[{**EM10, "flute_len": 40}], bottom=-4 if feed else -12, top=2, holding=(-50, -60)))
    job["tools"]["assignments"][0]["depth_of_cut"] = 4
    m = list(moves(records_of(job)))
    downs = [(q["p"][2], n["p"][2], n["rec"]) for p, q, n in zip(m, m[1:], m[2:]) if q["rec"] == "rapid" and q["p"][2] < p["p"][2] - 1e-6]
    assert downs and all((rec == "line" and z == pytest.approx(to + 0.5, abs=1e-3)) if feed else z == pytest.approx(to, abs=2e-3) for z, to, rec in downs)


@pytest.mark.parametrize("drilled", [True, False])
def test_flat_floor_of_a_drilled_bore_begins_just_above_the_cone(drilled):
    """Hole of 11, 49 deep: only the cone of the drill is left. If the drill was refused, the whole bore has to be milled."""
    part = cad.cut(cad.box(-20, 20, -20, 20, -60, 0), cad.drill(11, (0, 0, 0), (0, 0, -1), 49))
    drill = {**DRILL, "t": 1, "dia": 11, "flute_len": 70, "stickout": 80, "shank_dia": 11}
    mill = {**EM10, "t": 2, "flute_len": 50, "shank_dia": 10, "stickout": 60, "holder_dia": 28}
    job = with_solid(part, job_for(["drill", "bore_mill"], {"type": "hole", "at": [[0, 0, 0]], "dir": [0, 0, -1]}, ([-20, -20, -60], [20, 20, 0]), tools=[drill, mill], bottom=-49))
    a, b = job["plan"]["operations"]
    a.update(bottom=-45.7)
    b.update(top=-45.7, dia=11, info={"drilled": 11, "mouth": 0})
    if not drilled:
        job["plan"]["operations"].pop(0)
        job["tools"]["assignments"].pop(0)
    m = list(moves(records_of(job), 2))
    low = min(r["p"][2] for r in m if r["rec"] == "rapid")
    assert low == pytest.approx(-44.7 if drilled else 0.5, abs=1e-3) and min(r["p"][2] for r in m) == -49
    assert all(math.hypot(*r["p"][:2]) < 1e-6 for r in m if r["rec"] == "rapid")            # down and up along the middle
    assert (len(m) < 60) == drilled


@pytest.mark.parametrize("steep", [(-0.0, -3.6), None])
def test_waterline_around_the_steep_rim_of_a_socket_leaves_the_rest_to_the_ball(steep):
    """Half a ball of radius 9, open upwards. The end mill goes round inside it, with no floor below; the ball cuts what is lower."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    from OCP.gp import gp_Pnt
    part = cad.cut(cad.box(-20, 20, -20, 20, -30, 0), BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 9).Shape())
    face = _face(part, "Sphere")
    ball, mill = {**BALL, "dia": 12, "corner_r": 6}, {**EM10, "t": 2, "dia": 12}
    job = with_solid(part, job_for(["surface_finish"] + ["waterline_finish"] * bool(steep), {"type": "freeform_surface", "faces": [face]},
                                   ([-20, -20, -30], [20, 20, 0]), tools=[ball, mill][:2 if steep else 1], bottom=-9))
    if steep:
        job["plan"]["operations"][1].update(top=steep[0], bottom=steep[1], info={"faces": [face]})
    records = records_of(job)
    assert min(r["p"][2] for r in moves(records, 1)) == pytest.approx(-9, abs=0.02)
    if steep:
        z = [r["p"][2] for r in moves(records, 2) if r["rec"] in ("line", "arc")]
        assert min(z) == -3.6 and max(z) > -0.5
        for a, r in zip(moves(records, 2), list(moves(records, 2))[1:]):        # inside the socket: the rim of the tip on the sphere
            assert math.hypot(*r["p"][:2]) < 3.01
            if r["rec"] == "arc" and math.hypot(*r["centre"]) < 0.01:
                assert math.hypot(*r["p"][:2]) + 6 == pytest.approx(math.sqrt(81 - r["p"][2] ** 2), abs=0.06)


def test_waterline_on_other_faces_takes_nothing_from_the_ball():
    job, _ = dome_job(["surface_finish", "waterline_finish"], [{**BALL, "dia": 8, "corner_r": 4}, {**EM10, "t": 2, "dia": 8}])
    last = job["plan"]["operations"][1]
    last.update(top=0.5)
    first = pipeline.toolpath(job["part"], job["features"], job["plan"], job["tools"], job["solid"])[0]["info"]["skipped"]
    assert first and "between the bottom and the top of a waterline operation" in first[0]["reason"]
    last["info"] = {"faces": ["f99"]}                                           # and the path kept for the first plan does not count
    ball = [r for r in moves(pipeline.toolpath(job["part"], job["features"], job["plan"], job["tools"], job["solid"]), 1)]
    assert len(ball) > 100


@pytest.mark.parametrize("flutes, neck, drilled, refused", [(13, {}, True, None), (8, {"neck_dia": 2.8, "info": {"reach": 14}}, True, None), (8, {}, True, "shank"),
                                                            (13, {}, False, "cannot mill")])
def test_end_mill_of_the_size_of_the_hole_squares_its_floor(flutes, neck, drilled, refused):
    """Hole of 3, 12 deep: down the middle and up again at feed. A shank as wide would rub in it, and without the hole there is no way."""
    part = cad.cut(cad.box(-10, 10, -10, 10, -20, 0), cad.drill(3, (0, 0, 0), (0, 0, -1), 12))
    drill = {**DRILL, "t": 1, "dia": 3, "flute_len": 20, "stickout": 30, "shank_dia": 3}
    mill = {**EM10, "t": 2, "dia": 3, "flute_len": flutes, "shank_dia": 3, "stickout": 30, "holder_dia": 20, **neck}
    job = with_solid(part, job_for(["drill", "bore_mill"], {"type": "hole", "at": [[0, 0, 0]], "dir": [0, 0, -1]}, ([-10, -10, -20], [10, 10, 0]), tools=[drill, mill], bottom=-12))
    a, b = job["plan"]["operations"]
    a.update(bottom=-11.0986)
    b.update(top=-11.0986, dia=3, info={"drilled": 3, "mouth": 0})
    if not drilled:
        job["plan"]["operations"].pop(0)
        job["tools"]["assignments"].pop(0)
    if refused:
        with pytest.raises(ValueError, match=refused):
            records_of(job)
        return
    m = list(moves(records_of(job), 2))
    assert all(math.hypot(*r["p"][:2]) < 1e-6 for r in m) and min(r["p"][2] for r in m) == -12
    assert min(r["p"][2] for r in m if r["rec"] == "rapid") == pytest.approx(0.5, abs=1e-3)


def test_known_outlines_of_the_stock_stay_true_while_an_operation_cuts():
    """`above` carries its answers on from cut to cut; it has to say the same as a model that starts afresh every time."""
    raw = {"min": [-40, -30, -30], "max": [40, 30, 0]}
    side = np.array(c.frames.plane_from_setup({"B": 90, "C": 0}))[:3]
    rng = np.random.default_rng(3)
    earlier = [(side, [(z, box(*rng.uniform(-30, -5, 2), *rng.uniform(5, 30, 2))) for z in (30.0, 22.0, 13.0)])]
    top = np.array(c.frames.IDENTITY)[:3]
    kept, cuts = stock.Material(top, raw, None, earlier), []
    for z in (-2.0, -5.0, -4.0, -9.0, -9.0, -15.0, -12.0, -20.0):
        cuts.append((z, shapely.Point(*rng.uniform(-25, 25, 2)).buffer(rng.uniform(6, 18))))
        kept.own.add(*cuts[-1])
        for h in (z + 6, z + 0.5, z, z - 3, z + 1.5):
            fresh = stock.Material(top, raw, None, earlier)
            fresh.own = stock.Levels(cuts)
            assert kept.above(h).symmetric_difference(fresh.above(h)).area < 0.05, (z, h)


@pytest.mark.parametrize("floor", [-9.0, -8.6, -8.3, -7.45])
def test_rounded_cutter_sees_the_edge_of_a_floor_beside_its_corner(floor):
    """A pocket with a shelf round it, anywhere beside the rounded corner of 3 when the tip is at -10."""
    part = cad.cut(cad.box(-40, 40, -40, 40, -20, 0), cad.box(-32, 32, -32, 32, floor, 1, r=10.5), cad.box(-25, 25, -25, 25, -10, 1, r=10.5))
    job = with_solid(part, job_for(["area_finish"], {"type": "slot"}, ([-40, -40, -20], [40, 40, 0]),
                                   tools=[{**EM10, "kind": "bull_mill", "dia": 20, "corner_r": 3, "flute_len": 40}], bottom=-10))
    job["tools"]["assignments"][0]["depth_of_cut"] = 20
    worst = -1
    for r in moves(records_of(job)):
        h = floor - r["p"][2]
        if r["rec"] != "rapid" and h > 0:
            wide = 10 - (3 - math.sqrt(9 - (3 - h) ** 2) if h < 3 else 0)                # half the cutter at the height of the shelf
            worst = max(worst, max(abs(r["p"][0]), abs(r["p"][1])) + wide - 25)
    assert -0.1 < worst < 0.03


def test_rounded_cutter_leaves_a_bore_to_its_own_operation():
    part = cad.cut(cad.box(-40, 40, -40, 40, -40, 0), cad.drill(50, (0, 0, 0), (0, 0, -1), 41), cad.drill(62, (0, 0, 0), (0, 0, -1), 22))
    job = with_solid(part, job_for(["area_finish", "bore_mill"], {"type": "boss"}, ([-50, -50, -40], [50, 50, 0]),
                                   tools=[{**EM10, "kind": "bull_mill", "dia": 20, "corner_r": 3, "flute_len": 40}, {**EM10, "t": 2}], bottom=-23))
    job["features"]["features"].append({"id": "F2", "type": "hole", "dia": 50, "through": True, "cbore_dia": 62, "cbore_depth": 22,
                                        "at": [[0, 0, 0]], "dir": [0, 0, -1], "faces": ["f1"]})
    job["plan"]["operations"][1].update(features=["F2"], dia=50)
    job["tools"]["assignments"][0]["depth_of_cut"] = 26
    assert all(math.hypot(*r["p"][:2]) > 40 for r in moves(records_of(job), 1))


def test_stock_far_above_the_planned_top_is_not_cut_in_the_small_steps_of_a_shallow_operation():
    part = cad.box(-30, 30, -20, 20, -90, -60)
    tool = {**EM10, "dia": 20, "flute_len": 25, "stickout": 80}
    job = with_solid(part, job_for(["face_mill", "area_rough"], {"type": "step"}, ([-30, -20, -90], [30, 20, 0]),
                                   tools=[tool, {**tool, "t": 2}], bottom=-60, top=-59.5))
    job["plan"]["operations"][0].update(top=0, bottom=-0.5, info={"limit": [25, -20, 30, 20]})
    job["tools"]["assignments"][1]["depth_of_cut"] = 0.5
    z = sorted({r["p"][2] for r in moves(records_of(job), 2) if r["rec"] != "rapid"}, reverse=True)
    assert z[-1] == pytest.approx(-59.9) and 12 < len(z) < 22 and max(a - b for a, b in zip(z, z[1:])) <= 4.001


@pytest.mark.parametrize("width, dia, neck, refused", [(2, 20, 10, None), (1.2, 20, 10, None), (3, 20, 10, "too wide"), (2, 29.9, 10, "freely"),
                                                       (2, 12, 11.9, "shank"), (2, 20, None, "shank")])
def test_ring_groove_in_a_hole(width, dia, neck, refused):
    """Groove of 34, 2 wide, in a hole of 30: round it at the wall, between its two walls, down and up along the middle. Without
    a neck in the catalogue the shank counts."""
    ring = cad.cut(cad.drill(34, (0, 0, -6.5), (0, 0, -1), 1.5), cad.drill(29, (0, 0, -6.5), (0, 0, -1), 1.5))
    part = cad.cut(cad.box(-30, 30, -30, 30, -30, 0), cad.drill(30, (0, 0, 0), (0, 0, -1), 31), ring)
    cutter = {**EM10, "t": 2, "kind": "t_slot_cutter", "dia": dia, "width": width, "shank_dia": 18, "stickout": 40, "holder_dia": 28, "info": {"reach": 20}}
    cutter.update({"neck_dia": neck} if neck else {})
    job = with_solid(part, job_for(["bore_mill", "t_slot_mill"], {"type": "id_groove", "at": [[0, 0, 0]], "dir": [0, 0, -1]},
                                   ([-30, -30, -30], [30, 30, 0]), tools=[EM10, cutter], bottom=-30))
    hole, groove = job["plan"]["operations"]
    hole.update(dia=30)
    groove.update(dia=34, top=-6, bottom=-8, info={"groove": True, "hole_dia": 30})
    if refused:
        with pytest.raises(ValueError, match=refused):
            records_of(job)
        return
    m = list(moves(records_of(job), 2))
    cuts = [r["p"] for r in m if r["rec"] == "arc"]
    assert max(math.hypot(*p[:2]) for p in cuts) + dia / 2 == pytest.approx(17, abs=1e-3)
    assert min(p[2] for p in cuts) == -8 and max(p[2] for p in cuts) + width == pytest.approx(-6)
    assert all(math.hypot(*r["p"][:2]) < 1e-6 for r in m if r["rec"] == "rapid")


def test_quick_height_of_the_stock_is_that_of_the_slices():
    rng = np.random.default_rng(5)
    tilted = np.array(c.frames.plane_from_setup({"B": 60, "C": 20}))[:3]
    top = np.array(c.frames.IDENTITY)[:3]
    for m in (top, tilted):
        s = stock.Material(m, {"min": [-40, -30, -30], "max": [40, 30, 0]}, None, [(top, [(-4.0, box(-20, -20, 5, 30)), (-11.0, box(0, -9, 40, 9))])])
        for z in (s.top - 3, s.top - 8, s.top - 20):
            s.own.add(z, shapely.Point(*rng.uniform(-20, 20, 2)).buffer(12))
            for _ in range(12):
                shape, floor, want, last = shapely.Point(*rng.uniform(-45, 45, 2)).buffer(rng.uniform(1, 8)), s.top - rng.uniform(1, 30), None, None
                for h in s.heights(max(floor, s.low), s.top):
                    if s.section(h).intersection(shape).area > 1e-3:
                        want = (last if last is not None and s.graded else h) + stock.EPS
                        break
                    last = h
                assert s.height(shape, floor) == (want if want is not None else floor)


# ---- dovetails

def dovetail_job(shape, angle=45, dia=25, corner_r=0.0, closed=False):
    """Along X, 6 deep. groove: mouth 30 wide; slide: 30 wide at the top of the leaning walls; wall: only the one at +Y."""
    lean = 6 / math.tan(math.radians(angle))
    # signed distance from the leaning walls, along Y at the height z: positive in the material
    wall = {"groove": lambda y, z: np.abs(y) - 15 + z / 6 * lean, "slide": lambda y, z: 15 + z / 6 * lean - np.abs(y),
            "wall": lambda y, z: y - 15 + z / 6 * lean}[shape]
    side = {"groove": [(-15, 0), (15, 0), (15 + lean, -6), (-15 - lean, -6)], "wall": [(-41, 0), (15, 0), (15 + lean, -6), (-41, -6)],
            "slide": [(-15, 0), (-41, 0), (-41, -6), (-15 + lean, -6)]}[shape]
    ways = [1, -1] if shape == "slide" else [1]
    start = 0 if closed is True else -41
    waste = [cad.prism([(y * k, z) for y, z in side], (start, 0, 0), (0, 1, 0), (1, 0, 0), 41 - start) for k in ways]
    part = cad.cut(cad.box(-40, 40, -40, 40, -20, 0), *waste)
    feet = {"groove": [(1, 15 + lean), (-1, 15 + lean)], "wall": [(1, 15 + lean)], "slide": [(-1, 15 - lean), (1, 15 - lean)]}[shape]
    walls = [{"foot": [[max(start, -40), k * abs(y), -6], [40, k * abs(y), -6]], "into": [0, -k if shape == "slide" else k, 0]} for k, y in feet]
    cutter = {"t": 2, "catalogue": "d", "kind": "dovetail_cutter", "name": "D", "dia": dia, "angle": angle, "flute_len": 6.5, "corner_r": corner_r,
              "neck_dia": 4, "shank_dia": 12, "stickout": 30, "holder_dia": 30, "info": {"reach": 15}}
    job = with_solid(part, job_for(["area_finish", "dovetail_mill"], {"type": "dovetail", "angle": angle, "depth": 6, "info": {"walls": walls}},
                                   ([-90 if closed else -42, -40, -40], [42, 40, 0]), tools=[EM10, cutter]))
    job["tools"]["assignments"][1]["stepover"] = 2.5
    if closed == "stock":                                           # it goes on past the end, and is cleared only as far as needed
        job["plan"]["operations"][0]["info"] = {"limit": [-41 - dia / 2, -41, 43, 41]}
    return job, cutter, lambda x, y, z: np.where((x > start) & (z > -6), wall(y, z) * math.sin(math.radians(angle)), 9)


def gone(records, tools, p):
    """Which points are cut, and which a tool passes at rapid or going straight down with its cone inside."""
    out, hit, t, last = np.zeros(len(p), bool), np.zeros(len(p), bool), None, None
    for r in records:
        if r["rec"] == "op":
            t, last = tools[r["t"]], None
        if r["rec"] not in ("rapid", "line", "arc"):
            continue
        a, b = last or r["p"], r["p"]
        if r["rec"] == "arc":                                       # only the end mill makes any here
            c0, turn = complex(*r["centre"][:2]), 1 if r["ccw"] else -1
            q0, q1 = complex(*a[:2]) - c0, complex(*b[:2]) - c0
            sweep = (np.angle(q1 / q0) * turn) % (2 * math.pi) * turn
            way = [q0 * np.exp(1j * sweep * k / 40) + c0 for k in range(41)]
            way = [([u.real, u.imag, b[2]], [v.real, v.imag, b[2]]) for u, v in zip(way, way[1:])]
        else:
            way = [(a, b)]
        for a, b in way:
            a, b = np.array(a, float), np.array(b, float)
            d = (b - a)[:2]
            k = np.clip((p[:, :2] - a[:2]) @ d / max(d @ d, 1e-12), 0, 1)
            rho = np.linalg.norm(p[:, :2] - a[:2] - k[:, None] * d, axis=1)
            for z in {a[2], b[2]}:
                h, radius = p[:, 2] - z, t["dia"] / 2
                if t["kind"] == "dovetail_cutter":
                    lean, cr = math.radians(t["angle"]), t["corner_r"]
                    radius = radius - h / math.tan(lean)
                    tip = t["dia"] / 2 - cr / math.tan(lean / 2) + np.sqrt(np.maximum(0, cr ** 2 - (cr - h) ** 2))
                    radius = np.where(h < cr * (1 + math.cos(lean)), np.minimum(radius, tip), radius)
                    radius = np.where(h > t["flute_len"], t["neck_dia"] / 2, radius)
                now = (h > 0) & (rho < radius)
                hit |= now & ~out if r["rec"] == "rapid" else False
                out |= now if r["rec"] != "rapid" else False
        last = r["p"]
    return out, hit


@pytest.mark.parametrize("shape, angle, dia, corner_r, closed", [
    ("groove", 45, 25, 0.0, False), ("groove", 60, 20, 0.4, False), ("groove", 45, 40, 0.2, False), ("groove", 55, 16, 0.4, True),
    ("slide", 45, 25, 0.4, False), ("slide", 60, 16, 0.0, True), ("wall", 45, 25, 0.4, False), ("wall", 55, 20, 0.2, True), ("groove", 45, 25, 0.2, "stock")])
def test_dovetail_walls_and_floor_are_exact(shape, angle, dia, corner_r, closed):
    job, cutter, deep = dovetail_job(shape, angle, dia, corner_r, closed)
    records = records_of(job)
    rng = np.random.default_rng(3)
    p = np.vstack([rng.uniform((-40, -40, -6.3), (40, 40, 0), (6000, 3)), rng.uniform((-40, -40, -6.03), (40, 40, -5.8), (6000, 3))])
    cut, hit = gone(records, {1: EM10, 2: cutter}, p)
    d = deep(*p.T)
    assert not hit.any() and not (cut & (d > 0.002)).any(), p[cut & (d > 0.002)][:5]
    wall = d + corner_r * (1 / math.tan(math.radians(angle / 2)) + 1)
    left = ~cut & (d < -0.002) & ((p[:, 2] > -6 + 2 * corner_r) | (wall < 0)) & ((p[:, 0] > dia) | (closed is not True))
    assert not left.any(), p[left][:5]
    m = list(moves(records, 2))
    down = [(a["p"], b["p"]) for a, b in zip(m, m[1:]) if a["p"][2] != b["p"][2]]
    assert len(down) >= 4 and all(math.hypot(abs(a[0]) - 40, abs(a[1]) - 15) > dia / 2 + 1.9 and abs(a[0]) > 40 for a, _ in down)     # only in the air
    assert bool(records[0]["info"]["warnings"]) is (closed is True)


@pytest.mark.parametrize("tool, reason", [({"dia": 44}, "does not fit between"), ({"neck_dia": 14, "dia": 28}, "has to clear"),
                                          ({"flute_len": 5}, "too low"), ({"angle": 50}, "lean by 45")])
def test_dovetail_cutters_that_do_not_suit_are_refused(tool, reason):
    job, cutter, _ = dovetail_job("groove")
    cutter.update(tool)
    if "neck_dia" in tool:
        job["plan"]["operations"][1].update(id=1)
        job["plan"]["operations"].pop(0)                            # the way for the neck has not been cleared
        job["tools"]["assignments"] = [{**job["tools"]["assignments"][1], "op": 1}]
    with pytest.raises(ValueError, match=reason):
        records_of(job)
