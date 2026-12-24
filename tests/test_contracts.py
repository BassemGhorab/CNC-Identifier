"""The contracts, the frames and the hand-made examples."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from cncid import contracts as c

EXAMPLES = Path(__file__).parent.parent / "examples"
IDS = ["T01_motor_shaft", "M01_mounting_plate"]


@pytest.mark.parametrize("ident", IDS)
def test_examples_are_valid(ident):
    d = {k: c.check(k, c.load(EXAMPLES / ident / f"{k}.json")) for k in ("part", "features", "plan", "tools", "verify")}
    c.check_chain(d["part"], d["features"], d["plan"], d["tools"])
    c.check_records(c.load(EXAMPLES / ident / f"{ident}.cnci"))


def test_lost_face_and_lost_feature_are_errors():
    d = {k: c.load(EXAMPLES / IDS[0] / f"{k}.json") for k in ("part", "features", "plan", "tools")}
    f = copy.deepcopy(d["features"])
    f["features"][1]["faces"].remove("f4")
    with pytest.raises(c.ContractError, match="f4 is in no feature"):
        c.check_chain(d["part"], f)
    p = copy.deepcopy(d["plan"])
    del p["operations"][3]
    with pytest.raises(c.ContractError, match="F6 is neither"):
        c.check_chain(d["part"], d["features"], p)


def test_record_order_is_checked():
    r = c.load(EXAMPLES / IDS[1] / f"{IDS[1]}.cnci")
    first = next(i for i, x in enumerate(r) if x["rec"] == "op")
    with pytest.raises(c.ContractError, match="must start with a rapid"):
        c.check_records(r[:first + 1] + r[first + 3:])


def test_plane_matches_the_reference_programs():
    # 11-1.NC operation 28: X100.79 Z-15.937 becomes X82.538 Z60 in the B45 plane
    p = c.frames.point(c.frames.plane_from_setup({"B": 45, "C": 0}), [100.79, 6, -15.937])
    assert np.allclose(p, [82.538, 6, 60.0], atol=2e-3)
    # operation 3 and 6: C340 at X65 is the hole at X61.08 Y-22.231
    p = c.frames.point(c.frames.plane_from_setup({"B": 0, "C": 340}), [61.08, -22.231, 0])
    assert np.allclose(p, [65, 0, 0], atol=2e-3)


def test_plane_for_points_the_tool_along_the_direction():
    for d in ([0, 0, -1], [-1, 0, 0], [0, -1, 0], [-math.sqrt(.5), 0, -math.sqrt(.5)], [0.6, 0, -0.8], [0, 0, 1]):
        m = c.frames.plane_from_setup(c.frames.plane_for(d))
        assert np.allclose(c.frames.vector(m, d), [0, 0, -1], atol=1e-6)
        assert np.linalg.det(m[:, :3]) == pytest.approx(1)


def test_flip_and_inverse():
    f = c.frames.flip(160)
    assert np.allclose(c.frames.point(f, [3, 4, -160]), [3, -4, 0])
    assert np.allclose(c.frames.compose(c.frames.invert(f), f), c.frames.IDENTITY)


def test_samples_manifest_uses_the_feature_vocabulary():
    m = json.loads((EXAMPLES.parent / "samples/manifest.json").read_text())
    types = {f["type"] for p in m["parts"] for f in p["features"]}
    assert types <= {*c.schemas.TURNED, *c.schemas.MILLED, "hole"}
