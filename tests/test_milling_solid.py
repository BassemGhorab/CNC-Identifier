"""Milling guided by the finished solid: areas, stock that is already cut, T-slots, chamfers and free-form surfaces."""
import math
from pathlib import Path
from types import SimpleNamespace

import cad
import numpy as np
import pytest
import shapely
from shapely.geometry import box
from test_milling import EM10, Sim, circle, cloud, job_for, milled, records_of, rect, rounded_rect

from cncid import contracts as c
from cncid import features, geometry, pipeline, planning, tooling, verify
from cncid.toolpath.milling import curves, solid, surface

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
