"""The generator of random parts itself: repeatable, and every part one valid solid. It does not run the program."""
import math

import pytest
import random_parts as rp
from build import explore, read_step, volume
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID


@pytest.mark.parametrize("seed", range(1, 11))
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
        rp.inspect(rp.cut(block, rp.box(-10, 10, -10, 10, -8, 1)), False)
    rp.inspect(rp.cut(block, rp.box(-10, 10, -10, 10, -8, 1, r=3)), False)
    with pytest.raises(rp.Reject, match="wall under 2 mm"):
        rp.inspect(rp.cut(block, rp.box(-19, 10, -10, 10, -8, 1, r=3)), False)


def test_reasons_that_differ_in_numbers_only_are_one_group():
    a = rp.normalised("D6.8 drill works 69 mm deep and 71.5 mm is needed")
    assert a == rp.normalised("D5 drill works 52 mm deep and 60 mm is needed") and "drill works" in a
