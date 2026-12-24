"""What the pipeline does between the stages."""
import math

import pytest

from cncid.pipeline import tidy


def rapid(*p):
    return {"rec": "rapid", "p": list(p)}


def arc(p, centre, ccw=True, axis="z"):
    return {"rec": "arc", "p": list(p), "f": 100, "centre": list(centre), "axis": axis, "ccw": ccw}


def test_an_arc_of_a_thousandth_becomes_a_line():
    out = tidy([rapid(10, 10, -5), arc((10.0009, 10, -5), (10.0013, 10, -5)), rapid(10.0009, 10, 5)])
    assert [m["rec"] for m in out] == ["rapid", "line", "rapid"] and out[1]["p"] == [10.0009, 10, -5]


@pytest.mark.parametrize("ccw", [True, False])
@pytest.mark.parametrize("axis, u, v", [("z", 0, 1), ("y", 2, 0)])
def test_a_nearly_straight_arc_becomes_lines_that_follow_it(axis, u, v, ccw):
    r, angle = 5000.0, 0.02 if ccw else -0.02                       # 100 mm long, 0.25 mm of bow
    place = lambda a: [r * (math.cos(a) - 1) if i == u else r * math.sin(a) if i == v else -3.0 for i in range(3)]
    centre = [-r if i == u else 0.0 if i == v else -3.0 for i in range(3)]
    out = tidy([rapid(*place(0)), arc(place(angle), centre, ccw, axis), rapid(0, 0, 9)])
    points = [m["p"] for m in out[:-1]]
    assert len(points) > 5 and all(m["rec"] == "line" for m in out[1:-1])
    for a, b in zip(points, points[1:]):
        middle = [(x + y) / 2 for x, y in zip(a, b)]
        assert abs(math.dist(a, centre) - r) < 2e-4 and 0 <= r - math.dist(middle, centre) < 0.0023
    assert points[-1] == pytest.approx(place(angle), abs=1e-4)


def test_ordinary_arcs_and_cycles_are_left_alone():
    moves = [rapid(5, 0, 1), arc((0, 5, 0), (0, 0, 1)), {"rec": "cycle", "kind": "drill", "clear": 2, "bottom": -5, "f": 50, "at": [[0, 0]]}, rapid(0, 0, 9)]
    assert tidy(moves) == moves
