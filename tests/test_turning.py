"""Turning: every toolpath is cut in a small simulation of its own, which knows the contract and not the toolpath code."""
import copy
import math
import random
from pathlib import Path

import pytest
import shapely
from shapely import affinity

from cncid import contracts as c
from cncid import geometry, planning, tooling, verify
from cncid.features import recognise
from cncid.pipeline import toolpath
from cncid.toolpath import turning
from cncid.toolpath.turning import geometry as geometry_of_paths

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


def swapped(job, length=160.0):
    """The same work on the part seen from the other end: the frames are turned over, nothing else."""
    job = copy.deepcopy(job)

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
    for op in (o for o in job["plan"]["operations"] if "z_range" in o):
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
    n = max(2, math.ceil(abs(math.degrees(turn)) / min(step, math.degrees(2 * math.acos(1 - 3e-4 / max(size, 0.01))))))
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
    if "width" in tool:
        body = shapely.box(n, n, 60, tool["width"] - n)
    else:
        a, b, size = math.radians(tool["lead_angle"]), math.radians(tool["lead_angle"] + tool["insert_angle"]), tool["edge_len"]
        u, v = ((size * math.sin(w), -size * math.cos(w)) for w in (a, b))
        body = shapely.Polygon([(n, n), (n + u[0], n + u[1]), (n + u[0] + v[0], n + u[1] + v[1]), (n + v[0], n + v[1])])
    body = body.buffer(n / math.cos(math.pi / 128), quad_segs=32)       # circles from outside, so that gouges are seen
    return affinity.scale(body, -tx, -tz, origin=(0, 0))


def simulate(records):
    """Cuts all records; returns the stock left and checks the rapids and the holding zone on the way."""
    stock = records[0]["stock"]
    left = shapely.box(stock.get("bore", 0) / 2, min(stock["z"]), stock["dia"] / 2, max(stock["z"]))
    setups = {r["id"]: r for r in records if r["rec"] == "setup"}
    tools = {r["t"]: r for r in records if r["rec"] == "tool"}
    ops = {}
    for r in records:
        if r["rec"] == "op":
            op, pos = r, None
            body = insert(tools[r["t"]]) if r["mode"] == "turn" else shapely.Point(0, 0)
            m = setups[r["setup"]]["setup_from_part"]
            k, z0 = m[2][2], m[2][3]
            here = affinity.affine_transform(left, [1, 0, 0, k, 0, z0])
            front, count = here.bounds[3], 0
        elif r["rec"] in ("rapid", "line", "arc"):
            p = (r["p"][0], r["p"][2])
            assert r["p"][1] == 0 and [round(v, 4) for v in r["p"]] == r["p"]
            if op["mode"] == "mill":
                pos = p
                continue
            if pos is None:
                assert p[0] > stock["dia"] / 2 and p[1] > front
                pos = p
            assert p != pos or not count, "a move of no length"
            way = [pos, p] if r["rec"] != "arc" else drawn(pos, {"to": p, "centre": r["centre"][::2], "ccw": r["ccw"]}, 2)
            placed = [affinity.translate(body, *q) for q in way]
            swept = shapely.union_all([shapely.union(a, b).convex_hull for a, b in zip(placed, placed[1:])])
            if r["rec"] == "rapid":
                assert p[0] == way[0][0] or p[1] == way[0][1], "a rapid along both axes: a dogleg may hit something"
                hit = swept.buffer(-0.002).intersection(here)
                assert hit.area < 1e-4, f"op {op['n']} {op['type']}: rapid through stock to {p}, {hit.bounds}"
            else:
                here = here.difference(swept)
            if op["type"].startswith("id") and "min_bore" in tools[op["t"]]:                    # the bar behind the insert
                t, both = tools[op["t"]], shapely.union(here, affinity.scale(here, -1, 1, origin=(0, 0)))
                side = max((t["min_bore"] - t["shank_dia"]) / 2, t.get("max_depth", 0))
                bar = shapely.box(-(t["min_bore"] + t["shank_dia"]) / 2, 1, -side, 200)
                run = shapely.union_all([affinity.translate(bar, *q) for q in way]).convex_hull
                assert run.buffer(-0.01).intersection(both).area < 1e-3, f"op {op['n']} {op['type']}: the bar hits on the way to {p}"
            pos, count = p, count + 1
        elif r["rec"] == "cycle":                               # a drill on the axis
            assert r["at"] == [[0, 0]] and tools[op["t"]]["kind"] == "drill"
            d, z = tools[op["t"]]["dia"] / 2, r["bottom"]
            tip = d / math.tan(math.radians(tools[op["t"]]["point_angle"] / 2))
            here = here.difference(shapely.Polygon([(0, z), (d, z + tip), (d, 999), (0, 999)]))
        elif r["rec"] == "end_op":
            assert op["mode"] == "mill" or pos[0] > stock["dia"] / 2 and pos[1] > front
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
        return max((shapely.distance(shapely.Point(q), other) for g in parts for q in shapely.get_coordinates(g.segmentize(0.3))), default=0)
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
        assert gouge < GOUGE and uncut < (0.9 if n == 2 else 0.42)      # the groove is still full in op 2: 0.89 from its rim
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


def test_a_neck_is_followed_only_if_the_operation_lists_it():
    neutral = {**CNMG, "catalogue": "V", "insert_angle": 35, "lead_angle": 72.5, "edge_len": 16, "nose_r": 0.4}
    outer = [{**s, "feature": t} for s, t in zip(line((0, 0), (20, 0), (20, -10), (15, -15), (20, -20), (20, -80), (0, -80)), ("F1", "F1", "F9", "F9", "F1", "F1"))]
    for listed in (True, False):
        job = make_job(outer, 45, 80, [(*o[:3], neutral) if o[1] == "od_finish" or o[1] == "od_rough" else o for o in SHAFT])
        for op in job["plan"]["operations"]:
            op["features"] = ["F1", "F9"] if listed else ["F1"]
        _, left, _ = run(job)
        gouge, uncut = errors(left, section(job["features"]["turned_profile"]), [(15, -15, 0.4)])
        assert gouge < GOUGE and (uncut < UNCUT if listed else uncut > 3)


@pytest.mark.parametrize("over", [False, True])
def test_a_waist_behind_the_largest_diameter_has_its_own_pair(over):
    """A sloped groove is turned: roughed and finished in its z_range only, which starts in the middle of the part."""
    neutral = {**CNMG, "catalogue": "V", "insert_angle": 35, "lead_angle": 72.5, "edge_len": 16, "nose_r": 0.4}
    waist = line((18, -22), (13, -29), (13, -34), (18, -41))
    outer = [{**s, "feature": "F1"} for s in line((0, 0), (20, 0), (20, -15), (18, -15), (18, -22))] + [{**s, "feature": "F2"} for s in waist]
    outer += [{**s, "feature": "F1"} for s in line((18, -41), (18, -80), (0, -80))]
    ops = [*SHAFT[:3], (2, "face_turn", (-82, -80), CNMG), (2, "od_rough", (-80, -14), CNMG), (2, "od_finish", (-80, -14), DNMG),
           (1, "od_rough", (-22, -41), neutral), (1, "od_finish", (-22, -41), neutral)]
    job = make_job(outer, 45, 80, ops, features=[{"id": "F2", "type": "od_groove", "faces": ["f2"], "z": [-22, -41], "parent": "F1"}])
    job["features"]["features"][0]["z"] = [0, -80]
    for op in job["plan"]["operations"][-2:]:
        op["features"] = ["F2"]
    corners = [(18, -15, 0.4), (13, -29, 0.4), (13, -34, 0.4)]
    job, corners = (swapped(job, 80.0), [(r, -80 - z, n) for r, z, n in corners]) if over else (job, corners)
    _, left, ops = run(job)
    assert_clean(left, job, corners)
    assert errors(ops[6], section(job["features"]["turned_profile"]), corners)[1] > 3               # nothing of it before its own pair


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


@pytest.mark.parametrize("over", [False, True])
def test_groove_with_broken_rims_is_one_operation(over):
    """The chamfers belong to the groove's operation; the finishing pass goes straight over all of it."""
    shape = [("F3", (20, -20), (19.5, -20.5)), ("F2", (19.5, -20.5), (17, -20.5)), ("F2", (17, -20.5), (17, -26)), ("F2", (17, -26), (19, -26)),
             ("F4", (19, -26), (20, -27))]
    outer = [{**s, "feature": "F1"} for s in line((0, 0), (20, 0), (20, -20))] + [{**line(a, b)[0], "feature": t} for t, a, b in shape]
    outer += [{**s, "feature": "F1"} for s in line((20, -27), (20, -80), (0, -80))]
    feats = [{"id": "F2", "type": "od_groove", "faces": ["f2"], "z": [-20.5, -26], "parent": "F1"}, *({"id": i, "type": "od_chamfer", "faces": ["f3"], "z": z}
             for i, z in (("F3", [-20, -20.5]), ("F4", [-26, -27])))]
    job = make_job(outer, 45, 80, [*SHAFT, (1, "od_groove", (-20, -27), GROOVE)], features=feats)
    job["features"]["features"][0]["z"] = [0, -80]
    job["plan"]["operations"][-1]["features"] = ["F3", "F2", "F4"]
    job, corners = (swapped(job, 80.0), [(17, -59.5, 0.2), (17, -54, 0.2)]) if over else (job, [(17, -20.5, 0.2), (17, -26, 0.2)])
    records, left, ops = run(job)
    assert_clean(left, job, corners)
    assert not ops[3].intersection(shapely.box(19.9, -60, 19.99, -20)).is_empty
    assert ops[3].intersection(shapely.box(19, -27 if not over else -60, 19.99, -20 if not over else -53)).area > 0.99 * 0.99 * 7


@pytest.mark.parametrize("over", [False, True])
@pytest.mark.parametrize("nose", [1.5, 1.45, 0.4])
def test_half_round_groove(nose, over):
    """With a full-radius insert (width = 2 x nose) both corners run on the same path, straight down at the rims."""
    outer = line((0, 0), (20, 0), (20, -20)) + arc((20, -20), (15, -25), (20, -25), False) + arc((15, -25), (20, -30), (20, -25), False)
    outer = [{**s, "feature": "F2" if s["kind"] == "arc" else "F1"} for s in outer + line((20, -30), (20, -80), (0, -80))]
    feats = [{"id": "F2", "type": "od_groove", "faces": ["f2"], "z": [-20, -30], "parent": "F1"}]
    job = make_job(outer, 45, 80, [*SHAFT, (1, "od_groove", (-20, -30), {**GROOVE, "nose_r": nose})], features=feats)
    job["features"]["features"][0]["z"] = [0, -80]
    job = swapped(job, 80.0) if over else job
    if nose > 1:
        _, left, _ = run(job)
        return assert_clean(left, job)
    # a flat 2.2 wide cannot get to the bottom of R5: the operation says so, and carries the moves it can do
    op, a, tool = job["plan"]["operations"][-1], job["tools"]["assignments"][-1], job["tools"]["tools"][-1]
    with pytest.raises(turning.Incomplete, match=r"operation 7: up to 0\.13 mm stays in groove F2") as found:
        turning.make(op, a, tool, job)
    assert len(found.value.moves) > 20 and found.value.moves[-1]["rec"] == "rapid"


@pytest.mark.parametrize("over", [False, True])
def test_recess_with_a_land_between_two_hollows(over):
    """Each hollow is finished down both of its walls; the slope up to the land needs the corner on the other side."""
    shape = ((20, -15), (12, -15), (12, -22), (14, -23.2), (14, -32), (11, -32), (11, -41), (13, -41), (13, -46), (20, -46))
    outer = [{**s, "feature": "F1"} for s in line((0, 0), (20, 0), (20, -15))] + [{**s, "feature": "F2"} for s in line(*shape)]
    outer += [{**s, "feature": "F1"} for s in line((20, -46), (20, -80), (0, -80))]
    feats = [{"id": "F2", "type": "od_groove", "faces": ["f2"], "z": [-15, -46], "parent": "F1"}]
    job = make_job(outer, 45, 80, [*SHAFT, (1, "od_groove", (-15, -46), GROOVE)], features=feats)
    job["features"]["features"][0]["z"] = [0, -80]
    corners = [(r, z, 0.2) for r, z in ((12, -15), (12, -22), (14, -32), (11, -32), (11, -41), (13, -46))]
    job, corners = (swapped(job, 80.0), [(r, -80 - z, n) for r, z, n in corners]) if over else (job, corners)
    _, left, _ = run(job)
    assert_clean(left, job, corners)


def test_nothing_runs_into_stock_that_was_not_roughed():
    job = t01()
    for gone, op in ((2, 3), (2, 4)):
        some = copy.deepcopy(job)
        some["plan"]["operations"] = [o for o in some["plan"]["operations"] if o["id"] != gone and not (gone == 2 and op == 4 and o["id"] == 3)]
        with pytest.raises(ValueError, match="has to be roughed first"):
            turning.make(job["plan"]["operations"][op - 1], job["tools"]["assignments"][op - 1], job["tools"]["tools"][op - 2], some)
    skipped = toolpath(some["part"], some["features"], some["plan"], some["tools"])[0]["info"]["skipped"]
    assert [k["op"] for k in skipped] == [4]


@pytest.mark.parametrize("over", [False, True])
def test_groove_inside_a_wider_groove(over):
    """Two operations: the wide one goes over the narrow one, which is found afterwards inside it."""
    shape = [("F1", (0, 0), (20, 0)), ("F1", (20, 0), (20, -10)), ("F2", (20, -10), (15, -10)), ("F2", (15, -10), (15, -25)),
             ("F3", (15, -25), (14.3, -25)), ("F3", (14.3, -25), (14.3, -26.6)), ("F3", (14.3, -26.6), (15, -26.6)),
             ("F2", (15, -26.6), (15, -40)), ("F2", (15, -40), (20, -40)), ("F1", (20, -40), (20, -80)), ("F1", (20, -80), (0, -80))]
    outer = [{**line(a, b)[0], "feature": t} for t, a, b in shape]
    feats = [{"id": i, "type": "od_groove", "faces": ["f2"], "z": z, "parent": p} for i, z, p in (("F2", [-10, -40], "F1"), ("F3", [-25, -26.6], "F2"))]
    narrow = {**GROOVE, "catalogue": "N", "nose_r": 0.1, "width": 1.6}
    job = make_job(outer, 45, 80, [*SHAFT, (1, "od_groove", (-10, -40), GROOVE), (1, "od_groove", (-25, -26.6), narrow)], features=feats)
    job["features"]["features"][0]["z"], job["plan"]["operations"][-1]["features"] = [0, -80], ["F3"]
    corners = [(15, -10, 0.2), (15, -40, 0.2), (14.3, -25, 0.1), (14.3, -26.6, 0.1)]
    job, corners = (swapped(job, 80.0), [(r, -80 - z, n) for r, z, n in corners]) if over else (job, corners)
    _, left, ops = run(job)
    assert_clean(left, job, corners)
    assert ops[7].intersection(shapely.box(14.3, -40, 15, -10)).area > 0.7 * 30 - 0.05                  # nothing of the narrow one yet


@pytest.mark.parametrize("over", [False, True])
def test_sloped_hollow_in_the_floor_of_a_groove_with_uneven_rims(over):
    """The wide groove is bridged over the hollow without cutting into the slope that leads down to it."""
    shape = [("F1", (0, 0), (20, 0)), ("F1", (20, 0), (20, -15)), ("F2", (20, -15), (11, -15)), ("F2", (11, -15), (11, -27)),
             ("F3", (11, -27), (10.2, -28.386)), ("F3", (10.2, -28.386), (10.2, -30.9)), ("F3", (10.2, -30.9), (10.8, -30.9)),
             ("F2", (10.8, -30.9), (15, -30.9)), ("F2", (15, -30.9), (15, -45)), ("F2", (15, -45), (20, -45)), ("F1", (20, -45), (20, -80)), ("F1", (20, -80), (0, -80))]
    outer = [{**line(a, b)[0], "feature": t} for t, a, b in shape]
    feats = [{"id": i, "type": "od_groove", "faces": ["f2"], "z": z, "parent": p} for i, z, p in (("F2", [-15, -45], "F1"), ("F3", [-27, -30.9], "F2"))]
    small = {**GROOVE, "catalogue": "N", "nose_r": 0.3, "width": 2}
    job = make_job(outer, 45, 80, [*SHAFT, (1, "od_groove", (-15, -45), small), (1, "od_groove", (-27, -30.9), small)], features=feats)
    job["features"]["features"][0]["z"], job["plan"]["operations"][-1]["features"] = [0, -80], ["F3"]
    corners = [(r, z, 0.3) for r, z in ((11, -15), (10.2, -28.386), (10.2, -30.9), (15, -45))]
    job, corners = (swapped(job, 80.0), [(r, -80 - z, n) for r, z, n in corners]) if over else (job, corners)
    _, left, ops = run(job)
    assert len(ops) == 8
    assert_clean(left, job, corners)


def test_a_path_that_would_cut_into_the_part_is_refused(monkeypatch):
    job = t01()
    good = turning.Cut.contour
    monkeypatch.setattr(turning.Cut, "contour", lambda self, leave, beyond: [s._replace(a=s.a - 0.05, b=s.b - 0.05, c=s.c - 0.05 if s.turn else None)
                                                                            for s in good(self, leave, beyond)])
    with pytest.raises(ValueError, match="would cut into the finished part"):
        turning.make(job["plan"]["operations"][2], job["tools"]["assignments"][2], job["tools"]["tools"][1], job)


@pytest.mark.parametrize("over", [False, True])
@pytest.mark.parametrize("kind", ["od_step", "od_groove"])
def test_a_hollow_that_swells_at_its_rims_is_bridged_outside(kind, over):
    """The arc rises above both rims before it falls: what is not listed must not be cut, and stays with an even allowance."""
    neutral = {**CNMG, "catalogue": "V", "insert_angle": 35, "lead_angle": 72.5, "edge_len": 16, "nose_r": 0.4}
    dx = 6 - math.sqrt(6 ** 2 - 2 ** 2)                                      # R6 arcs that start 2 mm before their highest point
    top, low, fall = 16 + dx, 16 + dx - 6 + math.sqrt(36 - 25), 5           # and end 5 mm after it
    outer = [{**s, "feature": "F1"} for s in line((0, 0), (16, 0), (16, -20))]
    hollow = arc((16, -20), (low, -22 - fall), (top - 6, -22), True) + line((low, -22 - fall), (low, -37)) + arc((low, -37), (16, -44), (top - 6, -42), True)
    outer += [{**s, "feature": "F2"} for s in hollow] + [{**s, "feature": "F1"} for s in line((16, -44), (16, -50), (20, -50), (20, -80), (0, -80))]
    ops = [*SHAFT, (1, "od_rough", (-20, -44), neutral), (1, "od_finish", (-20, -44), neutral)]
    job = make_job(outer, 45, 80, ops, features=[{"id": "F2", "type": kind, "faces": ["f2"], "z": [-20, -44], "parent": "F1"}])
    job["features"]["features"][0]["z"] = [0, -80]
    for op in job["plan"]["operations"][-2:]:
        op["features"] = ["F2"]
    corners = [(low, -27, 0.4), (low, -37, 0.4), (16, -50, 0.4)]
    job, corners = (swapped(job, 80.0), [(r, -80 - z, n) for r, z, n in corners]) if over else (job, corners)
    records, left, states = run(job)
    assert not records[0].get("info", {}).get("skipped")
    assert_clean(left, job, corners)
    assert errors(states[6], section(job["features"]["turned_profile"]), corners)[1] > 2           # the pair does the hollow


def test_a_belly_with_a_shallow_fall_behind_it():
    """Roughing goes down behind the highest point of an arc along the arc itself."""
    outer = line((0, 0), (18, 0)) + arc((18, 0), (18, -22), (18 + 2.24 - 28.13, -11), True) + line((18, -22), (18, -40), (24, -40), (24, -80), (0, -80))
    middle = 18 - math.sqrt(28 ** 2 - 11 ** 2)
    outer[1]["centre"] = [middle, -11]
    job = make_job(outer, 55, 80, [(*o[:3], DNMG) if o[1] == "od_rough" else o for o in SHAFT])
    records, left, _ = run(job)
    assert not records[0].get("info", {}).get("skipped")
    assert_clean(left, job, [(18, -22, 0.6), (18, -40, 0.4)])


def test_a_slim_insert_leaves_a_steep_slope_without_touching_it():
    """At 45 degrees back the rear edge of a neutral insert would cut into a wall of 65 degrees."""
    neutral = {**CNMG, "catalogue": "V", "insert_angle": 35, "lead_angle": 72.5, "edge_len": 16, "nose_r": 0.4}
    fall = 7 / math.tan(math.radians(65))
    outer = line((0, 0), (20, 0), (20, -10), (13, -10 - fall), (13, -30), (20, -30 - fall), (20, -80), (0, -80))
    outer = [{**s, "feature": t} for s, t in zip(outer, ("F1", "F1", "F2", "F2", "F2", "F1", "F1"))]
    job = make_job(outer, 45, 80, [*SHAFT, (1, "od_rough", (-10, -30 - fall), neutral), (1, "od_finish", (-10, -30 - fall), neutral)],
                   features=[{"id": "F2", "type": "od_groove", "faces": ["f2"], "z": [-10, -30 - fall], "parent": "F1"}])
    job["features"]["features"][0]["z"] = [0, -80]
    for op in job["plan"]["operations"][-2:]:
        op["features"] = ["F2"]
    records, left, _ = run(job)
    assert not records[0].get("info", {}).get("skipped")
    assert_clean(left, job, [(13, -10 - fall, 0.4), (13, -30, 0.4)])
    # it leans 12 mm ahead of its tip, 38 mm farther out: no part of it may get into the grip
    job["plan"]["setups"][0]["holding"]["z"] = [-40, -60]
    with pytest.raises(turning.Incomplete, match="before the end of its range, where the insert would enter the grip"):
        turning.make(job["plan"]["operations"][-1], job["tools"]["assignments"][-1], job["tools"]["tools"][-1], job)


@pytest.mark.parametrize("over", [False, True])
@pytest.mark.parametrize("bulge", [0.01, 0.5])
def test_groove_with_round_walls_that_undercut_the_rims(bulge, over):
    """The walls start a little beyond square: the insert goes straight down there, and spares the diameters beside it."""
    r = 12.0
    down = math.sqrt(r ** 2 - (r - bulge) ** 2)                             # the arcs are widest this far below the rims
    foot = 20 - down - math.sqrt(r ** 2 - (r - 7) ** 2)
    outer = [{**s, "feature": "F1"} for s in line((0, 0), (20, 0), (20, -15))]
    walls = arc((20, -15), (foot, -22 + bulge), (20 - down, -15 + bulge - r), False), arc((foot, -30), (20, -37 + bulge), (20 - down, -37 + r), False)
    outer += [{**s, "feature": "F2"} for s in walls[0] + line((foot, -22 + bulge), (foot, -30)) + walls[1]]
    outer += [{**s, "feature": "F1"} for s in line((20, -37 + bulge), (20, -80), (0, -80))]
    job = make_job(outer, 45, 80, [*SHAFT, (1, "od_groove", (-15, -37 + bulge), GROOVE)],
                   features=[{"id": "F2", "type": "od_groove", "faces": ["f2"], "z": [-15, -37 + bulge], "parent": "F1"}])
    job["features"]["features"][0]["z"] = [0, -80]
    corners = [(foot, -22 + bulge, 0.3), (foot, -30, 0.3)]
    job, corners = (swapped(job, 80.0), [(x, -80 - z, n) for x, z, n in corners]) if over else (job, corners)
    records, left, _ = run(job)
    told = [k["reason"] for k in records[0].get("info", {}).get("skipped", [])]
    gouge, uncut = errors(left, section(job["features"]["turned_profile"]), corners)
    print(f"gouge {gouge:.4f} uncut {uncut:.4f} {told}")
    assert gouge < GOUGE
    assert uncut < UNCUT and not told if bulge < 0.02 else 0.3 < uncut < 0.51 and "stays in groove F2" in told[0]


def test_rounded_rims_that_end_a_hair_past_their_groove():
    """Rounded coordinates leave a piece of rim less than 0.001 mm long beside the bridge over the groove."""
    a, wall = math.radians(79), math.radians(11)
    for hair in (0.0002, 0.0008, 0.0015, 0.003, 0.02):
        dip = 1 - math.sqrt(1 - hair ** 2)                                  # the arc's highest point lies `hair` before its end
        end = (19 + math.cos(a), -10 - math.sin(a))
        foot = (12, end[1] - (end[0] - 12) * math.tan(wall))
        far = (19 + math.cos(a), -31 + math.sin(a))
        rim, back = arc((20, -10), end, (19, -10), True), arc(far, (20 - dip, -31 - hair), (19, -31), True)
        groove = rim + line(end, foot, (12, far[1] + (far[0] - 12) * math.tan(wall)), far) + back
        outer = [{**s, "feature": "F1"} for s in line((0, 0), (20, 0), (20, -10))] + [{**s, "feature": "F2"} for s in groove]
        outer += [{**s, "feature": "F1"} for s in line((20 - dip, -31 - hair), (20 - dip, -80), (0, -80))]
        for nose in (0.2, 0.8, 1.2):
            job = make_job(outer, 45, 80, [(*o[:3], {**o[3], "nose_r": nose}) for o in SHAFT],
                           features=[{"id": "F2", "type": "od_groove", "faces": ["f2"], "z": [-10, -31 - hair], "parent": "F1"}])
            job["features"]["features"][0]["z"] = [0, -80]
            records, left, _ = run(job)
            assert not records[0].get("info", {}).get("skipped"), (hair, nose)
            wanted = shapely.box(0, -80, 20 - dip, 0)
            gouge, uncut = errors(left, wanted)
            assert gouge < GOUGE and uncut < UNCUT


@pytest.mark.parametrize("fault", ["crossing", "piece", "both ways"])
def test_a_spot_that_cannot_be_offset_costs_only_that_spot(monkeypatch, fault):
    """A crossing or a piece of the offset is missed at the shoulder: it is found another way, or passed outside and reported."""
    job = make_job(line((0, 0), (10, 0), (10, -30), (16, -30), (16, -45), (20, -45), (20, -80), (0, -80)), 45, 80, SHAFT)
    exact = geometry_of_paths.offset

    def broken(chain, d, lost=None):
        with monkeypatch.context() as m:
            meet, distance = geometry_of_paths.meet, geometry_of_paths.distance
            if fault == "crossing":
                m.setattr(geometry_of_paths, "meet", lambda s, t: [p for p in meet(s, t) if abs(p.imag + 30) > 2])
            else:
                m.setattr(geometry_of_paths, "distance", lambda s, p: 0 if 11 < p.real < 15.9 and -30 < p.imag < -29 else distance(s, p))
            if fault == "both ways":
                m.setattr(geometry_of_paths, "_bridge", lambda *_: None)
            return exact(chain, d, lost)
    monkeypatch.setattr("cncid.toolpath.turning.cutting.offset", broken)
    records, left, ops = run(job)
    assert len(ops) == 6
    told = records[0].get("info", {}).get("skipped", [])
    if fault != "both ways":
        assert not told
        return assert_clean(left, job, [(10, -30, 0.4), (16, -45, 0.4)])
    assert [k["op"] for k in told] == [2, 3] and all("left standing" in k["reason"] and "z -" in k["reason"] for k in told)
    wanted = section(job["features"]["turned_profile"])
    assert errors(left, wanted)[0] < GOUGE
    assert errors(left, wanted, [(16, -45, 0.4)], (-32, -80))[1] < UNCUT                          # all the rest is cut


LEFT = {**DNMG, "catalogue": "L", "tip": [-1, 1]}


@pytest.mark.parametrize("over", [False, True])
def test_barbs_are_cut_with_a_left_hand_tool(over):
    """Square shoulders that face the chuck with a slope behind each: fed towards the free end, in from the side."""
    outer = [("F1", (0, 0)), ("F1", (11, 0)), ("F1", (11, -10)), ("F2", (14, -20)), ("F2", (11, -20)), ("F2", (14, -30)), ("F2", (11, -30)), ("F2", (11, -38)),
             ("F1", (18, -38)), ("F1", (18, -80)), ("F1", (0, -80))]
    outer = [{**line(a, b)[0], "feature": t} for (_, a), (t, b) in zip(outer, outer[1:])]
    ops = [(1, "face_turn", (2, 0), CNMG), (1, "od_rough", (0, -82), CNMG), (1, "od_finish", (0, -82), DNMG),
           (1, "od_groove", (-30, -38), GROOVE), (1, "od_rough", (-31, -10), {**LEFT, "nose_r": 0.8}), (1, "od_finish", (-31, -10), LEFT), (2, "face_turn", (-82, -80), CNMG)]
    job = make_job(outer, 40, 80, ops, features=[{"id": "F2", "type": "od_step", "faces": ["f2"], "z": [-10, -38]}, {"id": "F3", "type": "od_groove", "faces": ["f3"], "z": [-30, -38], "parent": "F1"}])
    for s in job["features"]["turned_profile"]["outer"][6:7]:
        s["feature"] = "F3"
    job["features"]["features"][0]["z"] = [0, -80]
    for op, ids in zip(job["plan"]["operations"], (["F1"], ["F1"], ["F1"], ["F3"], ["F2"], ["F2"], ["F1"])):
        op["features"] = ids
    corners = [(11, -20, 0.6), (11, -30, 0.4), (11, -38, 0.4), (11, -10, 0.4)]
    job, corners = (swapped(job, 80.0), [(r, -80 - z, n) for r, z, n in corners]) if over else (job, corners)
    records, left, _ = run(job)
    assert not records[0].get("info", {}).get("skipped")
    assert_clean(left, job, corners)
    fed = [r["p"] for r in records[-60:] if r["rec"] == "arc"]
    assert fed
    # with the chuck close behind, the holder must stay out of it and the operation says what that costs
    job["plan"]["setups"][0]["holding"]["z"] = [-50, -70] if not over else [-30, -10]
    n = 5
    with pytest.raises(turning.Incomplete, match="after the start of its range, where the holder would enter the grip") as found:
        turning.make(job["plan"]["operations"][n], job["tools"]["assignments"][n], job["tools"]["tools"][job["tools"]["assignments"][n]["t"] - 1], job)
    assert min(r["p"][2] for r in found.value.moves) > -50 + 15


def test_long_flat_arc():
    """R300: chords that are too long would look like a cut into the part."""
    rise = 300 - math.sqrt(300 ** 2 - 40 ** 2)
    outer = line((0, 0), (12, 0)) + arc((12, 0), (12 + rise, -40), (312, 0), False) + line((12 + rise, -40), (18, -40), (18, -80), (0, -80))
    job = make_job(outer, 45, 80, SHAFT)
    _, left, ops = run(job)
    assert len(ops) == 6
    assert_clean(left, job, [(12 + rise, -40, 0.5)])


# ---- whole parts with bores, planned here so that these tests need no Planner

BAR = {"catalogue": "B", "name": "B", "kind": "turn_id", "tip": [1, -1], "nose_r": 0.4, "insert_angle": 80, "lead_angle": 95,
       "edge_len": 6, "min_bore": 10, "shank_dia": 8, "info": {"reach": 200}}
BAR_GROOVE = {"catalogue": "BG", "name": "BG", "kind": "groove_id", "tip": [1, -1], "nose_r": 0.1, "width": 1.85, "max_depth": 2,
              "min_bore": 12, "shank_dia": 10, "info": {"reach": 200}}
OWN = {"face_turn": CNMG, "od_rough": CNMG, "od_finish": DNMG, "od_groove": {**GROOVE, "nose_r": 0.3, "max_depth": 20},
       "id_rough": BAR, "id_finish": BAR, "id_groove": BAR_GROOVE}


def by_hand(features, dia, drill, to_size=False):
    """A plan for both sides that meet on the largest outside and the smallest inside radius."""
    outer, inner = (features["turned_profile"][k] for k in ("outer", "inner"))
    kind = {f["id"]: f["type"] for f in features["features"]}
    length, ops, recess = -outer[-1]["to"][1], [], {1: [], 2: []}
    spare = 5 + 0.61 * drill

    def halves(chain, best):
        peak = best(p[0] for s in chain for p in (s["from"], s["to"]))
        i = max(i for i, s in enumerate(chain) if abs(s["to"][0] - peak) < 1e-6)
        return chain[i]["to"][1], {1: chain[:i + 1], 2: chain[i + 1:]}

    def ids(chain, but=()):
        return list(dict.fromkeys(s["feature"] for s in chain if kind[s["feature"]] not in ("face", "od_groove", "id_groove") and s["feature"] not in but))

    def op(setup, what, feats, z, **more):
        if feats:
            ops.append({"id": len(ops) + 1, "setup": setup, "type": what, "mode": "turn", "name": what.upper(), "features": feats,
                        "plane": {"B": 0, "C": 0}, "z_range": z, **({"leave": {"x": 0.4, "z": 0.1}} if "rough" in what else {}), **more})
    (meet, outside), (deep, inside) = halves(outer, max), halves(inner, min)
    for n in (1, 2):                                            # what lies lower than something in front of it
        top, a, b = 0, *(("from", "to") if n == 1 else ("to", "from"))
        for s in outside[n][::3 - 2 * n]:
            if s[b][0] < top - 1e-6 and kind[s["feature"]] == "od_step":
                recess[n].append(s["feature"])
            top = max(top, s[a][0], s[b][0])
    for n, face, far in ((1, 0.0, meet - 1), (2, -length, meet + 1)):
        ends = [s["feature"] for s in outer if kind[s["feature"]] == "face" and abs(s["from"][1] - face) < 1e-6][:1]
        op(n, "face_turn", ends, [2.0, 0.0] if n == 1 else [-length - spare, -length])
        op(n, "od_rough", ids(outside[n], recess[n]), [face, far])
        if n == 1:
            op(1, "drill", ids(inside[1])[-1:], [], mode="mill", dia=drill, top=0.0, bottom=-length - 1.5)
            del ops[-1]["z_range"]
        end = -length - 1 if n == 1 else max(deep, -length + 0.5)
        feats = ids(inside[n])
        if to_size:
            feats = [i for i in feats if kind[i] == "id_chamfer"]
            end = min((s["to"][1] for s in inside[1] if s["feature"] in feats), default=0) if n == 1 else end
        if not to_size and (n == 1 or deep > 1.5 - length):
            op(n, "id_rough", feats, [face, end])
        op(n, "id_finish", feats, [face, end])
        op(n, "od_finish", ids(outside[n], recess[n]), [face, far])
        for what, chain in (("od_groove", outside[n]), ("id_groove", inside[n])):
            for i in dict.fromkeys(s["feature"] for s in chain if kind[s["feature"]] == what or what == "od_groove" and s["feature"] in recess[n]):
                z = [p[1] for s in chain if s["feature"] == i for p in (s["from"], s["to"])]
                op(n, what, [i], [max(z), min(z)][::3 - 2 * n])
    flip = c.frames.flip(length)
    return {"contract": "plan/1", "part": "test", "process": "turning", "reason": "test", "material": "aluminium", "not_planned": [],
            "assumptions": [], "stock": {"form": "round_bar", "dia": dia, "z": [2, -length - spare]}, "operations": ops,
            "setups": [{"id": 1, "setup_from_part": c.frames.IDENTITY, "holding": {"kind": "chuck", "z": [-length - spare, -length - spare - 20]}},
                       {"id": 2, "setup_from_part": flip, "holding": {"kind": "chuck", "z": [-0.5, -1]}}]}


def cut_by_hand(features, plan, tools):
    """Records of all operations; the drill's cycle is written here as Milling does."""
    job, by = {"features": features, "plan": plan, "tools": tools}, {t["t"]: t for t in tools["tools"]}
    records = [{"rec": "program", "contract": "cnci/1", "part": "test", "units": "mm", "stock": plan["stock"]}]
    records += [{"rec": "setup", "id": s["id"], "setup_from_part": s["setup_from_part"], "spindle": "main", "holding_z": s["holding"]["z"]} for s in plan["setups"]]
    records += [{"rec": "tool", **t} for t in tools["tools"]]
    for o, a in zip(plan["operations"], tools["assignments"], strict=True):
        if o["type"] == "drill":
            tip = o["dia"] / 2 / math.tan(math.radians(by[a["t"]]["point_angle"] / 2))
            moves = [{"rec": "rapid", "p": [0, 0, 60]}, {"rec": "cycle", "kind": "drill", "clear": 3, "bottom": o["bottom"] - tip, "f": 0.1, "at": [[0, 0]]},
                     {"rec": "rapid", "p": [0, 0, 60]}]
        else:
            moves = turning.make(o, a, by[a["t"]], job)
        records += [{"rec": "op", "n": o["id"], "t": a["t"], "feed_unit": a["feed_unit"], "css": 200,
                     **{k: o[k] for k in ("name", "type", "mode", "setup", "features", "plane")}}, *moves, {"rec": "end_op"}]
    return c.check_records(records)


@pytest.mark.parametrize("ident,dia,drill", [("T02_bearing_sleeve", 85, 32), ("T03_belt_pulley", 160, 23), ("X02_hex_fitting", 35, 12), ("X03_nozzle_flange", 190, 40)])
def test_sample_parts_with_the_real_tools_and_the_verifier(ident, dia, drill):
    part = geometry.load(T01.parent.parent / "samples" / "parts" / f"{ident}.stp")
    feats = recognise(part)
    plan = by_hand(feats, dia, drill, to_size=ident.startswith("X02"))
    tools = tooling.select(part, feats, plan)
    assert not tools["refused"]
    records = cut_by_hand(feats, plan, tools)
    left, _ = simulate(records)
    assert errors(left, section(feats["turned_profile"]))[0] < GOUGE
    found, turned = verify.run(part, feats, records), {i for o in plan["operations"] for i in o["features"]}
    assert found["safe"] and found["gouge"]["max"] < GOUGE and not found["collisions"]
    if ident != "X02_hex_fitting":                                                              # its hexagon is milled later
        assert all(f["passed"] and f["uncut"] < 0.002 for f in found["features"] if f["id"] in turned), found["features"]


def bored_part(seed):
    """Random steps outside and inside that widen from the front and from the back, circlip grooves, recesses, fillets."""
    g, corners, feats = random.Random(seed), [], {"F1": "face", "F99": "face"}

    def steps(count, start, lo, hi):
        """Radii that rise to a peak and fall again."""
        peak = g.randrange(count)
        r = [start] * count
        for i in [*range(peak - 1, -1, -1), *range(peak + 1, count)]:
            r[i] = r[i + 1 if i < peak else i - 1] + g.uniform(lo, hi)
        return r

    def walk(radii, lengths, base, side, nose, wide):
        """side +1 outside, -1 inside; wide: (chance, depth, width, tag, type, nose of its tool) of a groove."""
        pts, z, last = [(radii[0] - side * 0.5, 0.0, "F1" if side > 0 else f"F{base}")], 0.0, None
        for i, (r, l) in enumerate(zip(radii, lengths)):
            tag, end = f"F{base + i}", i == len(radii) - 1
            feats[tag] = "od_step" if side > 0 else "bore"
            if i:
                corners.append((r if side * r < side * last else last, z, nose))
                pts.append((r, z, tag if side * r < side * last else f"F{base + i - 1}"))      # the shoulder is of the smaller step
            else:
                pts.append((r, -0.5, tag))
            chance, d, w, first, kind, small = wide
            if l > w + 8 and g.random() < chance:
                a, b, own, floor = z - 4, z - 4 - g.uniform(w, l - 8), f"F{first + i}", r - side * g.uniform(0.6, d)
                feats[own] = g.choice(kind)
                pts += [(r, a, tag), (floor, a, own), (floor, b, own), (r, b, own)]
                corners.extend([(floor, a, small), (floor, b, small)])
            z, last = z - l, r
            pts.append((r, z + 0.5 * end, tag))
        pts.append((radii[-1] - side * 0.5, z, f"F{base + len(radii) - 1}"))
        return [{**line(p[:2], q[:2])[0], "feature": q[2]} for p, q in zip(pts, pts[1:])]
    bore = steps(g.randint(1, 3), g.uniform(6.5, 14), 1, 5)
    outside = [-r for r in steps(g.randint(1, 4), 0, 1.5, 8)]
    outside = [r - min(outside) + max(bore) + g.uniform(4, 8) for r in outside]
    lengths = [g.uniform(9, 30) for _ in outside]
    cuts = [g.uniform(0.5, 1) for _ in bore]
    outer = walk(outside, lengths, 10, 1, 0.4, (0.5, 3.5, 6, 30, ("od_groove", "od_step"), 0.3))
    inner = walk(bore, [x * sum(lengths) / sum(cuts) for x in cuts], 50, -1, 0.4, (0.5, 1.4, 1.85, 70, ("id_groove",), 0.1))
    first, end = [bore[0] + 0.5, 0.0], [bore[-1] + 0.5, -sum(lengths)]
    outer = [{"kind": "line", "from": first, "to": outer[0]["from"], "feature": "F1"}, *outer, {"kind": "line", "from": outer[-1]["to"], "to": end, "feature": "F99"}]
    inner[-1]["to"], outer[-1]["to"] = end, end
    z = {i: [p[1] for s in outer + inner if s["feature"] == i for p in (s["from"], s["to"])] for i in feats}
    features = {"features": [{"id": i, "type": t, "faces": ["f1"], "z": [max(z[i]), min(z[i])]} for i, t in feats.items()],
                "turned_profile": {"outer": outer, "inner": inner}}
    return features, corners, 2 * max(outside) + 4, 2 * max(5.1, min(bore) - g.uniform(0.3, 2.5)), sum(lengths)


@pytest.mark.parametrize("seed", range(16))
def test_random_bored_parts(seed):
    features, corners, dia, drill, length = bored_part(seed)
    plan = by_hand(features, dia, drill)
    kinds = {**OWN, "drill": {"catalogue": "D", "name": "D", "kind": "drill", "dia": drill, "point_angle": 118}}
    tools = {"tools": [{"t": i, **t} for i, t in enumerate(kinds.values(), 1)],
             "assignments": [{"op": o["id"], "t": list(kinds).index(o["type"]) + 1, "css": 200, "feed": 0.1, "feed_unit": "mm/rev", "depth_of_cut": 2,
                              "reason": "test"} for o in plan["operations"]]}
    job = {"features": features, "plan": plan, "tools": tools}
    if seed % 2:
        job, corners = swapped(job, length), [(r, -length - z, n) for r, z, n in corners]
    left, _ = simulate(cut_by_hand(job["features"], job["plan"], job["tools"]))
    assert_clean(left, job, corners)


def test_a_bore_milled_before_is_known_with_its_fillet():
    bar = {**CNMG, "tip": [1, -1], "kind": "turn_id", "edge_len": 6, "min_bore": 20, "shank_dia": 16}
    mill = {**CNMG, "kind": "bull_mill", "dia": 10, "corner_r": 1}
    outer = line((15, 0), (30, 0), (30, -40), (0, -40))
    inner = line((15, 0), (15, -10), (12, -10), (12, -19)) + arc((12, -19), (11, -20), (11, -19), True) + line((11, -20), (0, -20))
    job = make_job(outer, 60, 40, [(1, "bore_mill", (0, -20), mill), (1, "id_finish", (0, -10), bar)], inner, [{"id": "F3", "type": "id_fillet", "faces": ["f3"]}])
    milled, bore = job["plan"]["operations"]
    del milled["z_range"]
    milled.update(mode="mill", dia=24, top=0, bottom=-20, features=["F1", "F3"])
    job["features"]["features"][0]["type"] = "bore"
    moves = turning.make(bore, job["tools"]["assignments"][1], job["tools"]["tools"][1], job)
    assert max(r["p"][0] for r in moves if r["rec"] == "line") == 15


@pytest.mark.parametrize("over", [False, True])
def test_rounding_at_the_mouth_of_a_hole_in_the_floor_of_a_bore(over):
    """The profile closes the hole at its mouth; the path must go down the wall of the hole and not across to the axis."""
    bar = {**CNMG, "tip": [1, -1], "kind": "turn_id", "edge_len": 6, "min_bore": 14, "shank_dia": 12, "info": {"reach": 48}}
    drill = {**CNMG, "kind": "drill", "dia": 14, "point_angle": 118}
    outer = line((9, 0), (30, 0), (30, -40), (0, -40))
    inner = line((9, 0), (9, -20), (7.5, -20)) + arc((7.5, -20), (7, -20.5), (7.5, -20.5), False) + line((7, -20.5), (0, -20.5))
    job = make_job(outer, 60, 40, [(1, "drill", (0, -45), drill), (1, "bore_mill", (0, -20), {**CNMG, "kind": "end_mill", "dia": 10}),
                                   (1, "id_finish", (-20, -20.5), bar)], inner)
    for op, more in zip(job["plan"]["operations"], ({"dia": 14, "top": 0, "bottom": -41}, {"dia": 18, "top": 0, "bottom": -20})):
        del op["z_range"]
        op.update(mode="mill", **more)
    job["features"]["features"][0].update(type="bore", z=[0, -20])
    job, op = swapped(job, 40.0) if over else job, 2
    entries = job["plan"]["operations"][op], job["tools"]["assignments"][op], job["tools"]["tools"][op]
    moves = turning.make(*entries, job)
    assert [(r["p"][0], round(r["p"][2], 4)) for r in moves if r["rec"] == "arc"] == [(7, -21.3)]
    assert min(r["p"][0] for r in moves) == 6.6 and min(r["p"][2] for r in moves) == -21.8
    del job["plan"]["operations"][0]                                        # without the hole there is no room for the bar
    with pytest.raises(ValueError, match="boring needs a hole of 14.0 mm"):
        turning.make(*entries, job)


@pytest.mark.parametrize("setup", [1, 2])
def test_two_bores_with_a_web_between(setup):
    """The profile goes from one bore to the other along the axis; each is bored from its own end."""
    bar = {**CNMG, "tip": [1, -1], "kind": "turn_id", "edge_len": 6, "min_bore": 14, "shank_dia": 12, "info": {"reach": 48}}
    ends = [15, 12]
    outer = line((ends[0], 0), (30, 0), (30, -60), (ends[1], -60))
    inner = line((15, 0), (15, -10), (9, -10), (9, -20), (0, -20)) + line((0, -40), (8, -40), (8, -48), (12, -48), (12, -60))
    z, dia, floor = ((0, -10), 18, -20) if setup == 1 else ((-60, -48), 16, -20)
    job = make_job(outer, 60, 60, [(setup, "bore_mill", (0, -20), {**CNMG, "kind": "end_mill", "dia": 10}), (setup, "id_rough", z, bar), (setup, "id_finish", z, bar)], inner)
    mill = job["plan"]["operations"][0]
    del mill["z_range"]
    mill.update(mode="mill", dia=dia, top=0, bottom=floor)
    job["features"]["features"][0]["type"] = "bore"
    for k in (1, 2):
        moves = turning.make(job["plan"]["operations"][k], job["tools"]["assignments"][k], job["tools"]["tools"][1], job)
        lines = [r["p"] for r in moves if r["rec"] != "rapid"]
        deep = 10 if setup == 1 else 12
        assert max(p[0] for p in lines if p[2] < -1) == (ends[setup - 1] - (0.4 if k == 1 else 0))
        assert min(p[2] for p in lines) >= -deep - 2 and min(p[0] for p in lines) > dia / 2 - 1


def bored_through(stick, z_end=-38.5):
    """A 14 mm bore through 38 mm, opened from a 12 mm hole with a bar that sticks out `stick`."""
    bar = {**CNMG, "tip": [1, -1], "kind": "turn_id", "edge_len": 6, "min_bore": 12, "shank_dia": 10, "stickout": stick, "info": {"reach": stick}}
    outer, inner = line((7, 0), (17, 0), (17, -38), (7, -38)), line((7, 0), (7, -38))
    job = make_job(outer, 38, 38, [(1, "drill", (0, -40), {**CNMG, "kind": "drill", "dia": 12, "point_angle": 118}), (1, "id_rough", (0, z_end), bar)],
                   inner, stock={"form": "round_bar", "dia": 38, "z": [0, -60]})
    del job["plan"]["operations"][0]["z_range"]
    job["plan"]["operations"][0].update(mode="mill", dia=12, top=0, bottom=-45)
    job["features"]["features"][0]["type"] = "bore"
    return turning.make(job["plan"]["operations"][1], job["tools"]["assignments"][1], job["tools"]["tools"][1], job)


def test_the_holder_of_a_boring_bar_stays_in_front_of_the_part():
    assert min(r["p"][2] for r in bored_through(60)) == -40.5
    assert min(r["p"][2] for r in bored_through(40)) == -39.8                   # less run-out, so that the holder stops 0.2 mm in front
    with pytest.raises(ValueError, match="its holder would run into the part; it sticks out 30 mm"):
        bored_through(30)


def test_a_mouth_below_the_end_face_was_milled_free_before():
    """A rounding at a hole in a pocket: known as free only when a milling operation has been there."""
    bar = {**CNMG, "tip": [1, -1], "kind": "turn_id", "edge_len": 4, "nose_r": 0.2, "min_bore": 8, "shank_dia": 7, "info": {"reach": 28}}
    outer = line((0, 0), (20, 0), (20, -40), (0, -40))
    inner = arc((5.25, -6), (4.25, -7), (5.25, -7), False) + line((4.25, -7), (4.25, -40))
    job = make_job(outer, 45, 40, [(1, "area_finish", (0, -6), {**CNMG, "kind": "end_mill", "dia": 20}), (1, "drill", (0, -45), {**CNMG, "kind": "drill", "dia": 8.5, "point_angle": 118}),
                                   (1, "id_finish", (-6, -7), bar)], inner)
    for op, more in zip(job["plan"]["operations"], ({"bottom": -6}, {"dia": 8.5, "bottom": -45})):
        del op["z_range"]
        op.update(mode="mill", top=0, **more)
    job["features"]["features"][0]["type"] = "bore"
    entries = job["plan"]["operations"][2], job["tools"]["assignments"][2], job["tools"]["tools"][2]
    moves = turning.make(*entries, job)
    assert [r["p"] for r in moves if r["rec"] == "arc"] == [[4.25, 0, -7.2]]
    del job["plan"]["operations"][0]
    with pytest.raises(ValueError):
        turning.make(*entries, job)


@pytest.mark.parametrize("width", [3, 5])
def test_run_out_at_the_floor_of_a_blind_bore(width):
    """The groove ends at the floor of the bore: the holder stands off it a little; without room for that the groove is refused."""
    tool = {**GROOVE, "tip": [1, -1], "kind": "groove_id", "width": 3, "nose_r": 0.2, "max_depth": 4, "min_bore": 20, "shank_dia": 16, "info": {"reach": 60}}
    outer = line((18, 0), (30, 0), (30, -40), (0, -40))
    inner = [{**s, "feature": t} for s, t in zip(line((18, 0), (18, width - 20), (19.5, width - 20), (19.5, -20), (0, -20)), ("F1", "F2", "F2", "F1"))]
    job = make_job(outer, 60, 40, [(1, "bore_mill", (0, -20), {**CNMG, "kind": "end_mill", "dia": 20}), (1, "id_groove", (width - 20, -20), tool)], inner,
                   [{"id": "F2", "type": "id_groove", "faces": ["f2"], "z": [width - 20, -20], "parent": "F1"}])
    mill = job["plan"]["operations"][0]
    del mill["z_range"]
    mill.update(mode="mill", dia=36, top=0, bottom=-20)
    job["features"]["features"][0].update(type="bore", z=[0, -20])
    entries = job["plan"]["operations"][1], job["tools"]["assignments"][1], job["tools"]["tools"][1], job
    if width == 3:
        with pytest.raises(ValueError, match="its holder"):                             # it would rub on the floor
            turning.make(*entries)
        return
    lines = [r["p"] for r in turning.make(*entries) if r["rec"] != "rapid"]
    assert max(p[0] for p in lines) == 19.5 and min(p[2] for p in lines) == -19.97


@pytest.mark.parametrize("bare", [True, False])
def test_a_blind_taper_ends_at_a_floor_that_was_milled_before(bare):
    """The bar is too thick for the axis: it stops at the foot of the wall if the floor is bare, and is refused if not."""
    bar = {**CNMG, "tip": [1, -1], "kind": "turn_id", "edge_len": 9, "min_bore": 22, "shank_dia": 20, "stickout": 80}
    outer = line((16, 0), (30, 0), (30, -45), (0, -45))
    inner = [{**s, "feature": t} for s, t in zip(line((16, 0), (13, -30), (0, -30)), ("F1", "F2"))]
    mill = {**CNMG, "kind": "end_mill", "dia": 16}
    job = make_job(outer, 60, 45, [(1, "bore_mill", (0, -30), mill), (1, "id_rough", (0, -30), bar), (1, "id_finish", (0, -30), bar)],
                   inner, [{"id": "F2", "type": "bore", "faces": ["f2"], "z": [-30, -30]}])
    first, *turned = job["plan"]["operations"]
    del first["z_range"]
    first.update(mode="mill", dia=25.2 if bare else 22, top=0, bottom=-30, features=["F2"])
    job["features"]["features"][0].update(type="bore", z=[0, -30])
    for i, (op, low) in enumerate(zip(turned, (-29.9, -30)), 1):
        entries = op, job["tools"]["assignments"][i], job["tools"]["tools"][1], job
        if not bare:
            with pytest.raises(ValueError, match="would run into the part"):
                turning.make(*entries)
            continue
        cut = [r["p"] for r in turning.make(*entries) if r["rec"] == "line"]
        assert min(p[2] for p in cut) == pytest.approx(low, abs=1e-3)
        assert min(p[0] for p in cut) > 12
    if bare:                                                # the nose touches the taper all the way down
        off = bar["nose_r"] * (math.hypot(1, 0.1) - 1.1)    # from the sharp tip to the wall
        assert [16 + 0.1 * p[2] - p[0] for p in cut[:-1]] == pytest.approx([off] * len(cut[:-1]), abs=2e-3)


def test_a_middle_range_starts_at_the_rim_and_not_in_a_hollow_beside_the_hub():
    """The profile passes the height of the range twice: on the hub, and on the rim where the work is."""
    outer = [("F1", (0, 0)), ("F1", (10, 0)), ("F1", (10, -15)), ("F1", (22, -15)), ("F1", (23, -4)), ("F1", (26, -4)), ("F1", (26, -8)), ("F2", (25, -9)), ("F2", (25, -25)),
             ("F2", (26, -26)), ("F1", (26, -40)), ("F1", (0, -40))]
    outer = [{**line(a, b)[0], "feature": t} for (_, a), (t, b) in zip(outer, outer[1:])]
    neutral = {**CNMG, "catalogue": "V", "insert_angle": 35, "lead_angle": 72.5, "edge_len": 16, "nose_r": 0.4}
    job = make_job(outer, 56, 40, [(1, "face_turn", (2, 0), CNMG), (1, "od_rough", (0, -42), CNMG), (1, "od_finish", (0, -42), DNMG),
                                   (1, "od_rough", (-8, -26), neutral), (1, "od_finish", (-8, -26), neutral)], features=[{"id": "F2", "type": "od_step", "faces": ["f2"]}])
    for op in job["plan"]["operations"][-2:]:
        op["features"] = ["F2"]
    records, left, _ = run(job)
    assert not records[0].get("info", {}).get("skipped")
    last = [r["p"] for r in records[-25:] if r["rec"] in ("line", "arc")]
    assert min(p[0] for p in last) == 25


def test_unsupported_work_is_refused_clearly():
    job = t01()
    op, a, tool = job["plan"]["operations"][3], job["tools"]["assignments"][3], job["tools"]["tools"][2]
    for kind in ("od_thread", "id_thread", "cutoff"):
        with pytest.raises(NotImplementedError, match=kind):
            turning.make({**op, "type": kind}, a, tool, job)
    with pytest.raises(ValueError, match="wider than groove F6"):
        turning.make(op, a, {**tool, "width": 2}, job)
