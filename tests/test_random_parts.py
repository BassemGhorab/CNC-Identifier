"""The generator of random parts itself: repeatable, and every part one valid solid. It does not run the program."""
import math
import random

import pytest
import random_parts as rp
from build import explore, read_step, volume
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID


@pytest.mark.parametrize("seed", range(1, 15))
def test_a_seed_gives_one_valid_solid_and_the_same_every_time(seed, tmp_path):
    shape, about = rp.make(seed)
    assert len(explore(shape, TopAbs_SOLID)) == 1 and BRepCheck_Analyzer(shape).IsValid()
    assert math.isfinite(about["volume"]) and about["volume"] > 0 and about["family"] == rp.family_of(seed)
    path, again = rp.write(seed, tmp_path)
    assert {k: again[k] for k in about} == about
    back = read_step(path)                                  # another position, unit and schema, but the same part
    assert volume(back) == pytest.approx(about["volume"], rel=1e-4)
    assert len(explore(back, TopAbs_FACE)) == about["faces"]


def test_a_sharp_pocket_corner_is_refused():
    block = rp.box(-20, 20, -20, 20, -20, 0)
    with pytest.raises(rp.Reject, match="no tool reaches"):
        rp.inspect(rp.cut(block, rp.box(-10, 10, -10, 10, -8, 1)), None)
    rp.inspect(rp.cut(block, rp.box(-10, 10, -10, 10, -8, 1, r=3)), None)
    with pytest.raises(rp.Reject, match="wall under 2 mm"):
        rp.inspect(rp.cut(block, rp.box(-19, 10, -10, 10, -8, 1, r=3)), None)


def test_reasons_that_differ_in_numbers_only_are_one_group():
    a = rp.normalised("D6.8 drill works 69 mm deep and 71.5 mm is needed")
    assert a == rp.normalised("D5 drill works 52 mm deep and 60 mm is needed") and "drill works" in a


def test_a_radial_hole_keeps_clear_of_the_floor_of_its_bore():
    """A hole that met the floor would end on a flat in solid material, which no drill makes."""
    c = rp.Contour([(20, 0), (20, -40), (0, -40), (0, -20), (10, -20), (10, 0)])
    solid, made = rp.turned(c.points), 0
    for i in range(12):
        body = rp.Body(solid)
        if rp.milled_on_turned(body, random.Random(i), c, 40, "radial holes into the bore"):
            made += 1
            faces = [rp._surface(rp.as_face(f)) for f in explore(body.solid.shape, TopAbs_FACE)]
            assert not [f for f in faces if f[0] == "plane" and abs(f[1][2]) < 0.5]
            assert all(f[2][2] - f[3] >= -19.01 for f in faces if f[0] == "cylinder" and abs(f[1][2]) < 0.5)
    assert made >= 6


def test_the_sight_test_uses_a_tool_of_real_width():
    """A slit of 3 mm under a ledge is open to a line, but not to a cutter."""
    block = rp.cut(rp.box(-20, 20, -20, 20, -30, 0), rp.box(-1.5, 1.5, -21, 21, -25, 1))
    s, dirs = rp.Solid(block), [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)]
    floor = ((None, "plane", (0.0, 0.0, 1.0), None, None), (0.0, 5.0, -25.0), (0.0, 0.0, 1.0))
    assert s.free((0.0, 5.0, -24.9), (0.0, 0.0, 1.0)) and not rp.reach(s, floor[1], floor[2], floor[0], dirs)
    wide = rp.Solid(rp.cut(rp.box(-20, 20, -20, 20, -30, 0), rp.box(-4, 4, -21, 21, -25, 1)))
    assert rp.reach(wide, floor[1], floor[2], floor[0], dirs)
    deep = rp.Solid(rp.cut(rp.box(-40, 40, -40, 40, -60, 0), rp.box(-2.6, 2.6, -39, 39, -50, 1)))
    assert not rp.reach(deep, (0.0, 0.0, -50.0), floor[2], floor[0], dirs)     # wide enough, but the holder meets the top


def test_turned_hollows_need_room_for_an_insert():
    from random_shapes import turnable
    groove = lambda w: rp.Contour([(20, 0), (20, -10), (15, -10), (15, -10 - w), (20, -10 - w), (20, -30), (0, -30), (0, 0)])
    turnable(groove(3), 6)
    with pytest.raises(rp.Miss):
        turnable(groove(1.5), 6)


def test_about_every_fifth_part_is_a_mixture():
    share = rp.ORDER.count("i") / len(rp.ORDER)
    assert 0.2 <= share <= 0.25 and set(rp.ORDER) == set(rp.FAMILIES) == set(rp.OPTIONS) == set(rp.BUILDERS)
