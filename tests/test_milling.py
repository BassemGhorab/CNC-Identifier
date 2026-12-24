"""Milling: the moves are played back on a cloud of sample points, each holding the height of the material above it."""
import cmath
import math
from pathlib import Path

import numpy as np
import pytest

from cncid import contracts as c
from cncid import pipeline
from cncid.toolpath.milling import curves
from cncid.toolpath.milling.curves import Seg

M01 = Path(__file__).parent.parent / "examples/M01_mounting_plate"
TOL = 0.05


# ---- a small simulation, independent of the milling code

def rounded_rect(p, w, h, r, at=(0, 0)):
    """Signed distance from a rounded rectangle, negative inside."""
    q = np.abs(p - at) - (np.array([w, h]) / 2 - r)
    return np.hypot(*np.maximum(q, 0).T) + np.minimum(q.max(axis=1), 0) - r


def circle(p, d, at):
    return np.hypot(*(p - at).T) - d / 2


def cloud(box, walls=(), step=0.5):
    """A grid, plus points just beside both sides of every wall (given as signed distances)."""
    def grid(s):
        x, y = np.arange(box[0] + 0.013, box[2], s), np.arange(box[1] + 0.017, box[3], s)
        return np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    pts, fine = [grid(step)], grid(0.1) if walls else None
    for wall in walls:
        d = wall(fine)
        pts.append(fine[(np.abs(d) > TOL) & (np.abs(d) < TOL + 0.08)][::3])
    return np.vstack(pts)


def slices(a, b, at):
    """A sloping move in steps of at most 0.05 mm of height; others whole."""
    if a[2] == b[2] or a[:2] == b[:2]:
        return [(a, b)]
    n = math.ceil(abs(a[2] - b[2]) / 0.05)
    p = [at(k / n) for k in range(n + 1)]
    return list(zip(p, p[1:]))


class Sim:
    def __init__(self, pts, top):
        self.pts, self.h = pts, np.full(len(pts), float(top)) if np.isscalar(top) else np.array(top, float)

    def sweep(self, tool, a, b, centre=None, ccw=True):
        """(points under the cutter, its height above each) for a move at the height min(a[2], b[2])."""
        r, a, b = tool["dia"] / 2, np.asarray(a, float), np.asarray(b, float)
        if centre is None:
            lo, hi = np.minimum(a, b)[:2] - r, np.maximum(a, b)[:2] + r
        else:
            centre = np.asarray(centre, float)
            big = math.dist(a[:2], centre)
            lo, hi = centre - big - r, centre + big + r
        x, y = self.pts.T
        i = np.flatnonzero((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]))
        p = self.pts[i]
        if centre is None:
            d = b[:2] - a[:2]
            t = np.clip((p - a[:2]) @ d / max(d @ d, 1e-12), 0, 1)
            rho = np.hypot(*(p - a[:2] - t[:, None] * d).T)
        else:
            def turn(q):
                angle = np.arctan2(q[..., 1] - centre[1], q[..., 0] - centre[0]) - math.atan2(*(a[:2] - centre)[::-1])
                return (angle if ccw else -angle) % (2 * math.pi)
            ends = np.minimum(np.hypot(*(p - a[:2]).T), np.hypot(*(p - b[:2]).T))
            rho = np.where(turn(p) <= turn(b), np.abs(np.hypot(*(p - centre).T) - big), ends)
        i, rho = i[rho <= r], rho[rho <= r]
        z, cr = np.full(len(i), min(a[2], b[2])), tool.get("corner_r", 0)
        if tool["kind"] == "drill":
            z += rho / math.tan(math.radians(tool["point_angle"] / 2))
        elif cr:
            z += cr - np.sqrt(np.maximum(cr ** 2 - np.maximum(rho - (r - cr), 0) ** 2, 0))
        return i, z

    def cut(self, tool, a, b, **arc):
        i, z = self.sweep(tool, a, b, **arc)
        self.h[i] = np.minimum(self.h[i], z)

    def rapid(self, tool, a, b, where):
        i, z = self.sweep(tool, a, b)
        assert (self.h[i] <= z + 1e-6).all(), f"rapid through material in record {where}: {a} -> {b}"

    def run(self, records, ops=None):
        tools, on, last = {r["t"]: r for r in records if r["rec"] == "tool"}, False, None
        for n, r in enumerate(records):
            kind = r["rec"]
            if kind == "op":
                on, tool, last = ops is None or r["n"] in ops, tools[r["t"]], None
            if not on or kind not in ("rapid", "line", "arc", "cycle"):
                continue
            if kind == "cycle":
                for at in r["at"]:
                    high = [*at, r["clear"]]
                    self.rapid(tool, last, high, n)
                    self.cut(tool, high, [*at, r["bottom"]])
                    last = high
                continue
            p = r["p"]
            assert p != last, f"record {n} has no length"
            if kind == "rapid":
                if last:
                    self.rapid(tool, last, p, n)
            elif kind == "line":
                for a, b in slices(last, p, lambda t: [last[i] + (p[i] - last[i]) * t for i in range(3)]):
                    self.cut(tool, a, b)
            else:
                centre, sign = r["centre"][:2], 1 if r["ccw"] else -1
                big = math.dist(last[:2], centre)
                assert abs(big - math.dist(p[:2], centre)) < 1e-3, f"arc {n} is not round"
                assert math.dist(last[:2], p[:2]) > 0, f"arc {n} is a full circle"
                a0 = math.atan2(last[1] - centre[1], last[0] - centre[0])
                full = sign * (math.atan2(p[1] - centre[1], p[0] - centre[0]) - a0) % (2 * math.pi)

                def at(t):
                    v = a0 + sign * full * t
                    return [centre[0] + big * math.cos(v), centre[1] + big * math.sin(v), last[2] + (p[2] - last[2]) * t]
                for a, b in slices(last, p, at):
                    self.cut(tool, a, b, centre=centre, ccw=r["ccw"])
            last = p


# ---- jobs

EM10 = {"t": 1, "catalogue": "x", "kind": "end_mill", "name": "D10", "dia": 10}


def records_of(job):
    """With the headers and every contract check."""
    records = pipeline.toolpath(job["part"], job["features"], job["plan"], job["tools"], job.get("solid"))
    for s in records[0].get("info", {}).get("skipped", []):
        raise ValueError(s["reason"])
    return records


def m01():
    return {k: c.load(M01 / f"{k}.json") for k in ("part", "features", "plan", "tools")}


def rect(w, h, r, at=(0, 0), z=0.0):
    """Counter-clockwise rounded rectangle as contour segments."""
    a, b, ring = w / 2 - r, h / 2 - r, []
    for cx, cy, start in ((a, -b, -90), (a, b, 0), (-a, b, 90), (-a, -b, 180)):
        centre = [at[0] + cx, at[1] + cy, z]
        ring.append((centre, *([centre[0] + r * math.cos(math.radians(t)), centre[1] + r * math.sin(math.radians(t)), z]
                               for t in (start, start + 90))))
    segs = []
    for (_, _, last), (centre, p, q) in zip(ring[-1:] + ring[:-1], ring):
        segs.append({"kind": "line", "from": last, "to": p})
        if r:
            segs.append({"kind": "arc", "from": p, "to": q, "centre": centre, "ccw": True})
    return segs


def round_contour(d, at):
    p = [at[0] + d / 2, at[1], 0.0]
    return [{"kind": "arc", "from": p, "to": p, "centre": [*at, 0.0], "ccw": True}]


def job_for(kinds, feature, stock, tools=(EM10,), plane=(0, 0), top=0, bottom=-6, setup=c.frames.IDENTITY, holding=(-90, -99),
            leave=None):
    """A plan of the given operation types, all on one feature; operation n uses tool n, or the last one."""
    ops, assignments = [], []
    for n, kind in enumerate(kinds, 1):
        t = tools[min(n, len(tools)) - 1]
        ops.append({"id": n, "setup": 1, "type": kind, "mode": "mill", "name": kind.upper(), "features": ["F1"],
                    "plane": {"B": plane[0], "C": plane[1]}, "top": top, "bottom": bottom})
        if kind.endswith("rough"):
            ops[-1]["leave"] = leave or {"wall": 0.3, "floor": 0.1}
        assignments.append({"op": n, "t": t["t"], "rpm": 6000, "feed": 1000, "feed_unit": "mm/min", "reason": "test",
                            "depth_of_cut": 3, "stepover": 0.4 * t["dia"], "plunge_feed": 300})
    plan = {"stock": {"form": "block", "min": stock[0], "max": stock[1]}, "operations": ops,
            "setups": [{"id": 1, "setup_from_part": setup, "holding": {"kind": "vice", "z": list(holding)}}]}
    return {"part": {"id": "test", "faces": []}, "plan": plan,
            "features": {"features": [{"id": "F1", "dir": [0, 0, -1], "at": [[0, 0, 0]], **feature}]},
            "tools": {"tools": list(tools), "assignments": assignments, "refused": []}}


def milled(segments, islands=()):
    return {"type": "pocket", "contour": {"closed": True, "segments": segments, "islands": list(islands)}}


def play(job, box, sd):
    sim = Sim(cloud(box, [sd]), 0)
    sim.run(records_of(job))
    return sim


def check(sim, sd, floor, radius=None):
    """Material where the signed distance `sd` is negative is gone down to the floor, and nowhere else.
    With `radius` the uncut points are returned instead of being an error."""
    d = sd(sim.pts)
    inside, outside = d < -TOL, d > TOL
    assert (sim.h[outside] >= -1e-6).all(), "gouge in a wall"
    assert sim.h[inside].min() >= floor - 1e-6, "gouge in the floor"
    left = inside & (sim.h > floor + TOL)
    if radius:
        return sim.pts[left]
    assert not left.any(), f"{left.sum()} points uncut, such as {sim.pts[left][:3]} at {sim.h[left][:3]}"


# ---- M01

HOLES, BLIND = [(x, y) for x in (-60, 60) for y in (-37, 37)], [(-60, 0), (60, 0)]


def test_m01_whole_plan():
    records = records_of(m01())

    def outline(p):
        return rounded_rect(p, 150, 100, 10)

    def pocket(p):
        return rounded_rect(p, 70, 40, 6)
    round_walls = [(15, a) for a in HOLES] + [(9, a) for a in HOLES] + [(8, a) for a in BLIND]
    walls = [outline, pocket] + [lambda p, d=d, a=a: circle(p, d, a) for d, a in round_walls]
    pts = cloud((-80, -55, 80, 55), walls)
    want, near = np.zeros(len(pts)), np.min([np.abs(wall(pts)) for wall in walls], axis=0)
    want[pocket(pts) < 0] = -10
    for a in HOLES:
        want[circle(pts, 15, a) < 0] = -8.6
        want[circle(pts, 9, a) < 0] = -20
    for a in BLIND:
        rho = np.hypot(*(pts - a).T)
        want = np.where(rho < 4, -15 - (4 - rho) / math.tan(math.radians(59)), want)
    want[outline(pts) > 0] = -20

    sim = Sim(pts, 2)
    sim.run(records, ops=range(1, 9))
    error = (np.maximum(sim.h, -20) - want)[near > TOL]
    assert error.max() < TOL and error.min() > -TOL
    assert np.allclose(sim.h[outline(pts) > TOL], -20.5, atol=1e-6)             # the whole margin, and no deeper

    back = Sim(pts * [1, -1], 13)                                               # turned over about X
    back.run(records, ops=[9])
    assert np.allclose(back.h, 0, atol=1e-6)


def test_m01_finishing_uses_true_arcs_and_climbs():
    records = records_of(m01())
    for n, ccw, x, y in ((3, False, 65, 40), (5, True, 29, 14)):
        start = next(i for i, r in enumerate(records) if r["rec"] == "op" and r["n"] == n)
        end = next(i for i in range(start, len(records)) if records[i]["rec"] == "end_op")
        corners = [r for r in records[start:end] if r["rec"] == "arc" and np.allclose(np.abs(r["centre"][:2]), (x, y))]
        assert len({tuple(r["centre"][:2]) for r in corners}) == 4
        assert all(r["ccw"] is ccw for r in corners)
        assert end - start < 200


def test_contour_from_the_flipped_side():
    """The setup sees the contour mirrored: clockwise around the part all the same, and in the right place."""
    segs = rect(40, 30, 5, at=(8, 6))
    job = job_for(["contour_rough", "contour_finish"], milled(segs), ([-20, -20, -20], [35, 30, 0]), setup=c.frames.flip(20),
                  holding=(-2, -9), leave={"wall": 0.3, "floor": 0})

    def part(p):
        return rounded_rect(p, 40, 30, 5, at=(8, -6))
    sim = play(job, (-20, -30, 35, 20), part)
    check(sim, lambda p: -part(p), -6)
    corners = [r for r in records_of(job) if r["rec"] == "arc" and r["centre"][0] in (23, -7)]
    assert corners and not any(r["ccw"] for r in corners)


# ---- pockets

CASES = {
    "island": (rect(80, 60, 8), [rect(20, 14, 3, at=(5, 4))],
               lambda p: np.maximum(rounded_rect(p, 80, 60, 8), -rounded_rect(p, 20, 14, 3, at=(5, 4)))),
    "two islands": (rect(90, 60, 6), [rect(14, 14, 7, at=(-20, 0)), rect(12, 20, 2, at=(18, 8))],
                    lambda p: np.maximum.reduce([rounded_rect(p, 90, 60, 6), -rounded_rect(p, 14, 14, 7, at=(-20, 0)),
                                                 -rounded_rect(p, 12, 20, 2, at=(18, 8))])),
    "large": (rect(150, 110, 6), [], lambda p: rounded_rect(p, 150, 110, 6)),
    "round": (round_contour(34, (3, 2)), [], lambda p: circle(p, 34, (3, 2))),
    "narrow": (rect(60, 11, 5.4), [], lambda p: rounded_rect(p, 60, 11, 5.4)),
}


@pytest.mark.parametrize("name", CASES)
def test_pockets(name):
    outer, islands, sd = CASES[name]
    job = job_for(["pocket_rough", "pocket_finish"], milled(outer, islands), ([-90, -70, -30], [90, 70, 0]))
    check(play(job, (-80, -60, 80, 60), sd), sd, -6)


@pytest.mark.parametrize("dia", [2, 8, 10])
def test_closed_slot(dia):
    """Also with a cutter exactly as wide as the slot."""
    def sd(p):
        return rounded_rect(p, 40, 10, 5)
    job = job_for(["slot_mill"], milled(rect(40, 10, 5)), ([-30, -20, -30], [30, 20, 0]), tools=[{**EM10, "dia": dia}])
    check(play(job, (-30, -20, 30, 20), sd), sd, -6)


def test_roughing_leaves_what_the_plan_says():
    job = job_for(["pocket_rough"], milled(rect(60, 40, 6)), ([-40, -30, -30], [40, 30, 0]))

    def sd(p):
        return rounded_rect(p, 60, 40, 6) + 0.3
    check(play(job, (-40, -30, 40, 30), sd), sd, -5.9)


def test_tight_corner_is_left_and_not_gouged():
    job = job_for(["pocket_rough", "pocket_finish"], milled(rect(50, 40, 2)), ([-40, -30, -30], [40, 30, 0]))

    def sd(p):
        return rounded_rect(p, 50, 40, 2)
    left = check(play(job, (-40, -30, 40, 30), sd), sd, -6, radius=5)
    assert len(left) and (rounded_rect(left, 50, 40, 5) > -TOL).all()           # only what a radius of 5 cannot reach


@pytest.mark.parametrize("kinds", [["pocket_finish"], ["pocket_rough", "pocket_finish"]])
def test_finishing_clears_what_roughing_did_not(kinds):
    """No roughing at all, and a roughing cutter that is too big for the gap beside the island."""
    small, big = {**EM10, "t": 2, "dia": 6}, {**EM10, "dia": 16}
    job = job_for(kinds, milled(rect(60, 50, 3), [rect(20, 26, 3)]), ([-40, -30, -30], [40, 30, 0]), tools=[big, small][-len(kinds):])

    def sd(p):
        return np.maximum(rounded_rect(p, 60, 50, 3), -rounded_rect(p, 20, 26, 3))
    check(play(job, (-40, -30, 40, 30), sd), sd, -6)


def test_concave_outside_contour():
    """A U-shaped part: its bay can only be reached through its mouth."""
    xy = [(-30, -25), (30, -25), (30, 25), (9, 25), (9, -8), (-9, -8), (-9, 25), (-30, 25)]
    segs = [{"kind": "line", "from": [*a, 0], "to": [*b, 0]} for a, b in zip(xy, xy[1:] + xy[:1])]
    job = job_for(["contour_rough", "contour_finish"], milled(segs), ([-50, -45, -30], [50, 45, 0]), leave={"wall": 0.3, "floor": 0})

    def air(p):
        return -np.maximum(rounded_rect(p, 60, 50, 0), -rounded_rect(p, 18, 66, 0, at=(0, 25)))
    left = check(play(job, (-50, -45, 50, 45), air), air, -6, radius=5)
    assert (np.abs(np.abs(left[:, 0]) - 9) < 5).all() and (np.abs(left[:, 1] + 8) < 5).all()    # the two inner corners


# ---- tilted plane

def test_tilted_plane_b45():
    """Face the edge of a block at 45 degrees, mill a pocket and drill into the new face."""
    s = math.sqrt(0.5)
    back, centre, height = c.frames.invert(c.frames.plane_from_setup({"B": 45, "C": 0})), 40 * s, 40 * s - 10

    def part(q):                                                    # the edge X40 Z0 lies at height 40 sin 45
        return [float(v) for v in c.frames.point(back, [*q[:2], height])]
    direction = [-s, 0, -s]
    segs = [{**g, **{k: part(g[k]) for k in ("from", "to", "centre") if k in g}} for g in rect(12, 30, 5.5, at=(centre, 0))]
    job = job_for(["face_mill", "pocket_rough", "pocket_finish", "drill"], {**milled(segs), "dir": direction, "at": [part((centre, 0))]},
                  ([-40, -30, -60], [40, 30, 0]), plane=(45, 0), top=height, bottom=height - 5)
    ops, drill = job["plan"]["operations"], {"t": 2, "catalogue": "d", "kind": "drill", "name": "D5", "dia": 5, "point_angle": 118}
    ops[0].update(top=height + 10, bottom=height)
    ops[3].update(bottom=height - 9, features=["F3"])
    job["features"]["features"].append({"id": "F3", "dir": direction, "at": [part((centre, -22)), part((centre, 22))]})
    job["tools"]["tools"].append(drill)
    job["tools"]["assignments"][3]["t"] = 2
    records = records_of(job)

    def sd(p):
        return rounded_rect(p, 12, 30, 5.5, at=(centre, 0))
    pts = cloud((centre - 45, -30, centre + 45, 30), [sd])
    start = np.minimum(pts[:, 0], 2 * centre - pts[:, 0])           # the two faces of the block that meet at the edge
    sim = Sim(pts, start)
    sim.run(records)
    holes = np.minimum(circle(pts, 5, (centre, 22)), circle(pts, 5, (centre, -22)))
    assert np.allclose(sim.h[(start > height + TOL) & (sd(pts) > TOL) & (holes > TOL)], height, atol=1e-6)
    assert np.allclose(sim.h[start < height], start[start < height])
    assert np.allclose(sim.h[sd(pts) < -TOL], height - 5, atol=TOL)
    assert sim.h[holes < -TOL].max() < height - 9 + TOL
    cycle = next(r for r in records if r["rec"] == "cycle")
    assert cycle["bottom"] == pytest.approx(height - 9 - 2.5 / math.tan(math.radians(59)), abs=1e-4)


# ---- holes and refusals

def test_large_bore_has_no_core():
    job = job_for(["bore_mill"], {}, ([-30, -30, -30], [30, 30, 0]), bottom=-8)
    job["plan"]["operations"][0]["dia"] = 34

    def sd(p):
        return circle(p, 34, (0, 0))
    check(play(job, (-30, -30, 30, 30), sd), sd, -8)


@pytest.mark.parametrize("kind, cycle, feed", [("ream", "ream", 1000), ("tap", "tap", 6000), ("spot_drill", "drill", 1000)])
def test_other_cycles(kind, cycle, feed):
    tool = {**EM10, "kind": "tap", "dia": 6, "pitch": 1.0}
    job = job_for([kind], {"at": [[5, 0, 0], [-5, 0, 0]]}, ([-30, -30, -30], [30, 30, 0]), tools=[tool])
    r = next(r for r in records_of(job) if r["rec"] == "cycle")
    assert (r["kind"], r["f"], r["bottom"]) == (cycle, feed, -6)


@pytest.mark.parametrize("setup, y, holding", [(c.frames.IDENTITY, 7, (-24, -33)), (c.frames.flip(20), -7, (4, 13))])
def test_through_hole_whose_feature_points_the_other_way(setup, y, holding):
    """The plan may drill it from either side: heights come from the operation, x and y from its setup."""
    tool = {"t": 1, "catalogue": "d", "kind": "drill", "name": "D8", "dia": 8, "point_angle": 118}
    for z, direction in ((-20, 1), (0, -1)):
        job = job_for(["drill"], {"at": [[4, 7, z]], "dir": [0, 0, direction]}, ([-30, -30, -20], [30, 30, 0]), tools=[tool],
                      bottom=-20.5, setup=setup, holding=holding)
        r = next(r for r in records_of(job) if r["rec"] == "cycle")
        assert r["at"] == [[4, y]] and r["clear"] == 2 and r["bottom"] == pytest.approx(-20.5 - 2.4034, abs=1e-4)


def test_refusals():
    block = ([-30, -30, -30], [30, 30, 0])
    job = m01()
    job["plan"]["setups"][0]["holding"]["z"] = [-21.5, -33]                     # the tips of the 9 mm drill reach -23.2
    with pytest.raises(ValueError, match="holding zone"):
        records_of(job)
    with pytest.raises(ValueError, match="does not fit"):
        records_of(job_for(["pocket_rough"], milled(rect(9, 30, 4)), block))
    job = m01()
    job["plan"]["operations"][0]["bottom"] = -3                                 # would face away the top of the part
    with pytest.raises(ValueError, match="stands above"):
        records_of(job)


def test_merging_pieces_that_go_a_hair_forth_and_back():
    """Walls that overlap by a hair give such pieces: nothing without a length may come of them, and no full circle."""
    a, b, far = 0j, 0.0002 + 0j, 5 + 0j
    out = curves.merge([Seg(-3 - 3j, a), Seg(a, b), Seg(a - 0.0002, a), Seg(a, far)])
    assert all(s.length > 1e-5 for s in out) and out[-1].b == far and curves.length(out) < 9.3
    c, r = 0j, 1000.0                                                           # only on so large an arc are they merged at all

    def arc(t0, t1):
        return Seg(r * cmath.exp(1j * t0), r * cmath.exp(1j * t1), c, True)
    out = curves.merge([Seg(r + 10 + 0j, r + 0j), arc(0, 3e-7), arc(-5e-7, -2e-7), arc(-2e-7, 0.1)])
    assert curves.length(out) == pytest.approx(110, abs=0.01)
