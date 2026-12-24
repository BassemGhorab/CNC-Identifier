"""Turning: every toolpath is cut in a small simulation of its own, which knows the contract and not the toolpath code."""
import copy
import math
from pathlib import Path

import pytest
import shapely
from shapely import affinity

from cncid import contracts as c
from cncid import planning
from cncid.pipeline import toolpath
from cncid.toolpath import turning

T01 = Path(__file__).parent.parent / "examples" / "T01_motor_shaft"
FLIP = [[1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, -1.0, 0]]
GOUGE, UNCUT = 0.005, 0.02


# ---- parts

def line(*pts):
    return [{"kind": "line", "from": list(a), "to": list(b)} for a, b in zip(pts, pts[1:])]


def arc(a, b, centre, ccw):
    return [{"kind": "arc", "from": list(a), "to": list(b), "centre": list(centre), "ccw": ccw}]


def t01():
    return {k: c.load(T01 / f"{k}.json") for k in ("part", "features", "plan", "tools")}


CNMG = {"catalogue": "R", "name": "R", "kind": "turn_od", "tip": [-1, -1], "nose_r": 0.8, "insert_angle": 80, "lead_angle": 95, "edge_len": 12}
DNMG = {"catalogue": "F", "name": "F", "kind": "turn_od", "tip": [-1, -1], "nose_r": 0.4, "insert_angle": 55, "lead_angle": 93, "edge_len": 11}
GROOVE = {"catalogue": "G", "name": "G", "kind": "groove_od", "tip": [-1, -1], "nose_r": 0.2, "width": 3, "max_depth": 15}


def make_job(outer, dia, length, ops, inner=(), features=(), stock=None):
    """ops: (setup, type, z_range, tool), roughing with an allowance; setup 2 is the back side."""
    tools, plan_ops, assignments = [], [], []
    for n, (setup, kind, z, tool) in enumerate(ops, 1):
        if tool not in tools:
            tools.append(tool)
        ids = ["F2"] if "groove" in kind else ["F1"]
        plan_ops.append({"id": n, "setup": setup, "type": kind, "mode": "turn", "name": kind.upper(), "features": ids,
                         "plane": {"B": 0, "C": 0}, "z_range": list(z), **({"leave": {"x": 0.4, "z": 0.1}} if "rough" in kind else {})})
        assignments.append({"op": n, "t": tools.index(tool) + 1, "css": 200, "feed": 0.1, "feed_unit": "mm/rev", "depth_of_cut": 2, "reason": "test"})
    flip = copy.deepcopy(FLIP)
    flip[2][3] = -float(length)
    return {
        "part": {"id": "test"},
        "features": {"features": [{"id": "F1", "type": "od_step", "faces": ["f1"]}, *features],
                     "turned_profile": {"outer": list(outer), "inner": list(inner)}},
        "plan": {"stock": stock or {"form": "round_bar", "dia": dia, "z": [2, -length - 2]}, "operations": plan_ops,
                 "setups": [{"id": 1, "setup_from_part": c.frames.IDENTITY, "holding": {"kind": "chuck", "z": [-length - 40, -length - 50]}},
                            {"id": 2, "setup_from_part": flip, "holding": {"kind": "chuck", "z": [40, 50]}}]},
        "tools": {"tools": [{"t": i, **t} for i, t in enumerate(tools, 1)], "assignments": assignments}}


def swapped(job):
    """The same work on the part seen from the other end: the frames are turned over, nothing else."""
    job, length = copy.deepcopy(job), 160.0

    def z(v):
        return round(-length - v, 6) + 0.0
    for side in job["features"]["turned_profile"].values():
        for s in side:
            for key in {"from", "to", "centre"} & set(s):
                s[key] = [s[key][0], z(s[key][1])]
            s["from"], s["to"] = s["to"], s["from"]             # flipped and walked backwards: ccw stays
        side.reverse()
    for x in [*job["features"]["features"], job["plan"]["stock"], *(s["holding"] for s in job["plan"]["setups"])]:
        x["z"] = [z(v) for v in x["z"]]
    for f in job["features"]["features"]:
        f["z"].reverse()
    for op in job["plan"]["operations"]:
        op["z_range"] = [z(v) for v in op["z_range"]]
    for s in job["plan"]["setups"]:
        s["setup_from_part"] = c.frames.compose(s["setup_from_part"], c.frames.flip(length)).tolist()
    return job


# ---- the simulation, in (radius, z) of the part

def drawn(start, r, step=0.5):
    """Points of a profile segment or of an arc record; Y looks at the reader's back, so ccw turns from Z towards X."""
    if r.get("centre") is None:
        return [start, r["to"]]
    cx, cz = r["centre"]
    a, b = (math.atan2(p[0] - cx, p[1] - cz) for p in (start, r["to"]))
    size, other = (math.hypot(p[0] - cx, p[1] - cz) for p in (start, r["to"]))
    assert abs(size - other) < 1e-3
    turn = (b - a) % math.tau if r["ccw"] else -((a - b) % math.tau)
    n = max(2, math.ceil(abs(math.degrees(turn)) / step))
    return [start] + [(cx + size * math.sin(a + turn * i / n), cz + size * math.cos(a + turn * i / n)) for i in range(1, n)] + [r["to"]]


def section(profile):
    pts = [p for s in profile["outer"] for p in drawn(s["from"], s)]
    solid = shapely.Polygon(pts)
    if profile["inner"]:
        pts = [p for s in profile["inner"] for p in drawn(s["from"], s)]
        solid = shapely.Polygon([p for s in profile["outer"] for p in drawn(s["from"], s)] + pts[::-1])
    assert solid.is_valid
    return solid


def insert(tool):
    n, (tx, tz) = tool["nose_r"], tool["tip"]
    assert tz == -1
    if "width" in tool:
        body = shapely.box(n, n, 60, tool["width"] - n)
    else:
        a, b, size = math.radians(tool["lead_angle"]), math.radians(tool["lead_angle"] + tool["insert_angle"]), tool["edge_len"]
        u, v = ((size * math.sin(w), -size * math.cos(w)) for w in (a, b))
        body = shapely.Polygon([(n, n), (n + u[0], n + u[1]), (n + u[0] + v[0], n + u[1] + v[1]), (n + v[0], n + v[1])])
    body = body.buffer(n / math.cos(math.pi / 128), quad_segs=32)       # circles from outside, so that gouges are seen
    return affinity.scale(body, -tx, 1, origin=(0, 0))


def simulate(records):
    """Cuts all records; returns the stock left and checks the rapids and the holding zone on the way."""
    stock = records[0]["stock"]
    left = shapely.box(stock.get("bore", 0) / 2, min(stock["z"]), stock["dia"] / 2, max(stock["z"]))
    setups = {r["id"]: r for r in records if r["rec"] == "setup"}
    tools = {r["t"]: r for r in records if r["rec"] == "tool"}
    ops = {}
    for r in records:
        if r["rec"] == "op":
            op, body, pos = r, insert(tools[r["t"]]), None
            m = setups[r["setup"]]["setup_from_part"]
            k, z0 = m[2][2], m[2][3]
            here = affinity.affine_transform(left, [1, 0, 0, k, 0, z0])
            front, count = here.bounds[3], 0
        elif r["rec"] in ("rapid", "line", "arc"):
            p = (r["p"][0], r["p"][2])
            assert r["p"][1] == 0 and [round(v, 4) for v in r["p"]] == r["p"]
            if pos is None:
                assert p[0] > stock["dia"] / 2 and p[1] > front
                pos = p
            assert p != pos or not count, "a move of no length"
            way = [pos, p] if r["rec"] != "arc" else drawn(pos, {"to": p, "centre": r["centre"][::2], "ccw": r["ccw"]}, 2)
            placed = [affinity.translate(body, *q) for q in way]
            swept = shapely.union_all([shapely.union(a, b).convex_hull for a, b in zip(placed, placed[1:])])
            if r["rec"] == "rapid":
                hit = swept.buffer(-0.002).intersection(here)
                assert hit.area < 1e-4, f"op {op['n']} {op['type']}: rapid through stock to {p}, {hit.bounds}"
            else:
                here = here.difference(swept)
            pos, count = p, count + 1
        elif r["rec"] == "end_op":
            assert pos[0] > stock["dia"] / 2 and pos[1] > front
            left = affinity.affine_transform(here, [1, 0, 0, k, 0, -z0 * k])
            ops[op["n"]] = left
    return left, ops


def run(job):
    """Records the way the pipeline assembles them, but for the parts of a job that these tests leave out."""
    records = toolpath(job["part"], job["features"], job["plan"], job["tools"])
    c.check_records(records)
    left, ops = simulate(records)
    return records, left, ops


def errors(left, wanted, corners=(), zone=None):
    """(gouge, uncut) in mm. corners: (radius, z, nose radius) of sharp inside corners that no nose can empty."""
    if zone:
        box = shapely.box(-1, min(zone), 1e3, max(zone))
        left, wanted = left.intersection(box), wanted.intersection(box)
    allowed = shapely.union_all([shapely.Point(r, z).buffer(1.01 * n) for r, z, n in corners])

    def worst(bad, other):
        parts = [g for g in shapely.get_parts(bad) if g.area > 1e-9]
        return max((shapely.distance(shapely.Point(q), other) for g in parts for q in shapely.get_coordinates(g)), default=0)
    return worst(wanted.difference(left), left), worst(left.difference(wanted).difference(allowed), wanted)


def assert_clean(left, job, corners=(), zone=None):
    gouge, uncut = errors(left, section(job["features"]["turned_profile"]), corners, zone)
    print(f"gouge {gouge:.4f} uncut {uncut:.4f}")
    assert gouge < GOUGE and uncut < UNCUT


def t01_corners(nose, z=lambda v: v):
    return [(10, z(-30), nose), (14.3, z(-60), 0.1), (14.3, z(-61.6), 0.1)]


# ---- T01

@pytest.mark.parametrize("rough,finish", [(0.8, 0.4), (1.2, 0.8), (0.4, 0.2)])
def test_t01_is_finished(rough, finish):
    job = t01()
    job["tools"]["tools"][0]["nose_r"], job["tools"]["tools"][1]["nose_r"] = rough, finish
    _, left, ops = run(job)
    assert_clean(left, job, t01_corners(finish))
    # roughing leaves an even allowance, and never less than the smaller of the two values
    wanted = section(job["features"]["turned_profile"])
    for n, zone in ((2, (-0.1, -108.9)), (6, (-109.1, -159.9))):
        gouge, uncut = errors(ops[n], wanted, t01_corners(rough) + [(15, -70, rough), (15, -110, rough)], zone)
        assert gouge < GOUGE and uncut < (0.8 if n == 2 else 0.42)      # the 0.7 deep groove is still full in op 2
        assert errors(ops[n], wanted.buffer(0.09).intersection(shapely.box(0, -160, 30, 0)), (), (zone[0] - 0.4, zone[1]))[0] < GOUGE


def test_t01_turned_over():
    job = swapped(t01())
    assert job["plan"]["setups"][0]["setup_from_part"][2][2] == -1
    _, left, _ = run(job)
    assert_clean(left, job, t01_corners(0.4, lambda v: -160 - v))


@pytest.mark.parametrize("over", [False, True])
def test_t01_with_the_real_plan(over):
    job = t01()
    ids = {"face_turn": 1, "od_rough": 1, "od_finish": 2, "od_groove": 3}
    job["plan"] = planning.make_plan(job["part"], job["features"])
    like = {a["t"]: a for a in job["tools"]["assignments"]}
    job["tools"]["assignments"] = [{**like[ids[o["type"]]], "op": o["id"]} for o in job["plan"]["operations"]]
    job = swapped(job) if over else job
    _, left, _ = run(job)
    assert_clean(left, job, t01_corners(0.4, (lambda v: -160 - v) if over else lambda v: v))


def test_t01_moves_are_the_expected_ones():
    job = t01()
    records, _, _ = run(job)
    at = next(i for i, r in enumerate(records) if r["rec"] == "op" and r["n"] == 3)
    finish = records[at + 1:next(i for i, r in enumerate(records) if i > at and r["rec"] == "end_op")]
    assert {"rec": "arc", "p": [15.6, 0, -70.0], "f": 0.1, "centre": [15.6, 0, -69.4], "axis": "y", "ccw": False} in finish
    assert max(r["p"][0] for r in finish if r["rec"] != "rapid") == 21                       # straight on past the 40 mm step
    assert min(r["p"][2] for r in finish) == -112.9
    assert len(finish) < 25


# ---- other shapes

SHAFT = [(1, "face_turn", (2, 0), CNMG), (1, "od_rough", (0, -60), CNMG), (1, "od_finish", (0, -60), DNMG),
         (2, "face_turn", (-82, -80), CNMG), (2, "od_rough", (-80, -60), CNMG), (2, "od_finish", (-80, -60), DNMG)]


@pytest.mark.parametrize("nose", [0.2, 0.4, 0.8, 1.2])
def test_taper_fillet_and_radius(nose):
    outer = (line((0, 0), (8, 0)) + arc((8, 0), (10, -2), (8, -2), True) + line((10, -2), (10, -12), (16, -30), (16, -42))
             + arc((16, -42), (19, -45), (19, -42), False) + line((19, -45), (24, -45), (24, -65), (18, -72))
             + line((18, -72), (18, -80), (0, -80)))
    job = make_job(outer, 52, 80, [(*o[:3], {**o[3], "nose_r": nose}) if o[1] == "od_finish" else o for o in SHAFT])
    _, left, _ = run(job)
    assert_clean(left, job, [(10, -12, nose), (18, -72, nose)])


def test_fillet_smaller_than_the_nose_leaves_material_only():
    outer = line((0, 0), (10, 0), (10, -29.5)) + arc((10, -29.5), (10.5, -30), (10.5, -29.5), False) + line((10.5, -30), (20, -30), (20, -80), (0, -80))
    job = make_job(outer, 45, 80, [(*o[:3], {**o[3], "nose_r": 1.2}) if o[1] == "od_finish" else o for o in SHAFT])
    _, left, _ = run(job)
    assert_clean(left, job, [(10, -30, 1.2)])
    assert errors(left, section(job["features"]["turned_profile"]))[1] > 0.2


def test_free_angle_decides_what_is_reached_in_a_recess():
    """A 25 degree fall is for the 55 degree insert only; behind a square shoulder it leaves a slope of its free angle."""
    fall = 4 / math.tan(math.radians(25))
    outer = line((0, 0), (16, 0), (16, -10), (12, -10 - fall), (12, -30), (16, -30), (16, -40), (12, -40), (12, -55), (22, -55), (22, -80), (0, -80))
    job = make_job(outer, 45, 80, SHAFT)
    _, left, ops = run(job)
    wanted = section(job["features"]["turned_profile"])
    assert_clean(left, job, [(12, -30, 0.4)], (0, -39.9))
    assert errors(ops[2], wanted, (), (0, -39))[1] > 0.8                                    # 80 degree insert: 5 degrees
    assert errors(left, wanted)[0] < GOUGE and errors(left, wanted, (), (-40, -42))[1] > 1
    assert_clean(left, job, [(12, -55, 0.4)], (-48, -80))


def test_two_setups_meet_inside_a_cylinder_and_work_starts_in_the_middle():
    outer = line((0, 0), (10, 0), (10, -30), (20, -30), (20, -80), (0, -80))
    ops = [SHAFT[0], (1, "od_rough", (0, -30), CNMG), (1, "od_finish", (0, -30), DNMG), (1, "od_rough", (-30, -50), CNMG),
           (1, "od_finish", (-30, -50), DNMG), SHAFT[3], (2, "od_rough", (-80, -50), CNMG), (2, "od_finish", (-80, -50), DNMG)]
    job = make_job(outer, 45, 80, ops)
    _, left, _ = run(job)
    assert_clean(left, job, [(10, -30, 0.4)])
    # only the rear diameter, so the bar in front of it is still raw: slope down into it, and gouge nothing
    job = make_job(outer, 45, 80, ops[3:5])
    _, left, _ = run(job)
    assert_clean(left, job, (), (-50, -45))


def test_nothing_enters_the_jaws():
    job = t01()
    job["plan"]["setups"][0]["holding"]["z"] = [-112.5, -162]
    records, left, _ = run(job)
    first = records[:next(i for i, r in enumerate(records) if r["rec"] == "op" and r["setup"] == 2)]
    assert min(r["p"][2] for r in first if "p" in r) >= -112.5
    assert_clean(left, job, t01_corners(0.4))


@pytest.mark.parametrize("setup", [1, 2])
def test_wide_and_sloped_grooves(setup):
    ops = SHAFT[:3] + SHAFT[3:] + [(setup, "od_groove", (-20, -30), GROOVE)]
    for a in (0, 1.5):                                                                      # square, then a V-belt shape
        shape = ((20, -20), (14, -20 - a), (14, -30 + a), (20, -30))
        tagged = [{**s, "feature": "F2"} for s in line(*shape)]
        outer = line((0, 0), (20, 0), (20, -20)) + tagged + line((20, -30), (20, -80), (0, -80))
        groove = {"id": "F2", "type": "od_groove", "faces": ["f2"], "z": [-20, -30], "width": 10, "dia": 28}
        job = make_job(outer, 45, 80, ops, features=[groove])
        _, left, before = run(job)
        assert errors(before[6], section(job["features"]["turned_profile"]))[0] < GOUGE     # the finish bridged it
        assert_clean(left, job, [(14, -20 - a, 0.2), (14, -30 + a, 0.2)])


@pytest.mark.parametrize("setup", [1, 2])
def test_boring_is_outside_turning_in_a_mirror(setup):
    bar = {"tip": [1, -1], "kind": "turn_id"}
    outer = line((8, 0), (30, 0), (30, -40), (8, -40)) if setup == 2 else line((16, 0), (30, 0), (30, -40), (8, -40))
    inner = line((15, 0), (14, -1), (14, -20), (8, -20), (8, -40))
    front, back = line((15, 0), (30, 0), (30, -40), (8, -40)), line((8, 0), (30, 0), (30, -40), (15, -40))
    groove = {"id": "F2", "type": "id_groove", "faces": ["f2"], "z": [-10, -14], "width": 4, "dia": 32}
    inner = (line((15, 0), (14, -1), (14, -10)) + [{**s, "feature": "F2"} for s in line((14, -10), (16, -10), (16, -14), (14, -14))]
             + line((14, -14), (14, -20), (8, -20), (8, -40)))
    outer, z = front, lambda v: v
    if setup == 2:
        outer, groove["z"], z = back, [-26, -30], lambda v: -40 - v
        inner = [{**s, "from": [s["to"][0], z(s["to"][1])], "to": [s["from"][0], z(s["from"][1])]} for s in inner[::-1]]
    ops = [(setup, "id_rough", (z(0), z(-40)), {**CNMG, **bar, "edge_len": 6}), (setup, "id_finish", (z(0), z(-40)), {**DNMG, **bar, "edge_len": 6}),
           (setup, "id_groove", groove["z"], {**GROOVE, "tip": [1, -1], "kind": "groove_id"})]
    job = make_job(outer, 60, 40, ops, inner, [groove], {"form": "tube", "dia": 60, "bore": 12, "z": [0, -40]})
    _, left, _ = run(job)
    assert_clean(left, job, [(14, z(-20), 0.4), (16, z(-10), 0.2), (16, z(-14), 0.2)])


def test_boring_starts_from_the_hole_drilled_before():
    bar = {**CNMG, "tip": [1, -1], "kind": "turn_id", "edge_len": 6}
    outer, inner = line((15, 0), (30, 0), (30, -40), (15, -40)), line((15, 0), (15, -40))
    job = make_job(outer, 60, 40, [(1, "drill", (0, -40), {**CNMG, "kind": "drill", "dia": 20, "point_angle": 118}), (1, "id_rough", (0, -40), bar)], inner)
    drill, bore = job["plan"]["operations"]
    del drill["z_range"]
    drill.update(mode="mill", dia=20, top=2, bottom=-50)
    job["features"]["features"][0].update(type="hole", on_axis=True, at=[[0, 0, 0]])
    a, tool = job["tools"]["assignments"][1], job["tools"]["tools"][1]
    moves = turning.make(bore, a, tool, job)
    assert min(r["p"][0] for r in moves if r["rec"] == "line") > 9 and max(r["p"][0] for r in moves if r["rec"] == "line") == 14.6
    del job["plan"]["operations"][0]
    with pytest.raises(ValueError, match="needs a hole"):
        turning.make(bore, a, tool, job)


def test_unsupported_work_is_refused_clearly():
    job = t01()
    op, a, tool = job["plan"]["operations"][3], job["tools"]["assignments"][3], job["tools"]["tools"][2]
    for kind in ("od_thread", "id_thread", "cutoff"):
        with pytest.raises(NotImplementedError, match=kind):
            turning.make({**op, "type": kind}, a, tool, job)
    with pytest.raises(ValueError, match="wider than groove F6"):
        turning.make(op, a, {**tool, "width": 2}, job)
