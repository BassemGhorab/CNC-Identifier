"""Turning stage. Entry point: make(op, assignment, tool, job) -> move records"""
import json
import math
from functools import lru_cache

import shapely
from shapely import affinity

from .cutting import Cut, gouge, raw_stock, z_map

WORK = {"face_turn": Cut.face_turn, "od_rough": Cut.rough, "id_rough": Cut.rough, "od_finish": Cut.finish,
        "id_finish": Cut.finish, "od_groove": Cut.groove, "id_groove": Cut.groove}


class Incomplete(ValueError):
    """The operation leaves material that it should cut. `moves` holds what it can do, free of collisions."""

    def __init__(self, reason, work):
        super().__init__(reason)
        self.work, self.moves = work, work.moves


def make(op, assignment, tool, job):
    """The moves of one operation, in the setup frame; raises NotImplementedError or ValueError with the reason."""
    if op["type"] not in WORK:
        raise NotImplementedError(f"operation {op['id']}: turning does not make {op['type']} yet")
    known = json.dumps({k: job[k] for k in ("features", "plan", "tools")}, sort_keys=True)
    order = [o["id"] for o in job["plan"]["operations"]]
    return _run(op, assignment, tool, job, _stock_before(known, order.index(op["id"]))).moves


def _run(op, assignment, tool, job, stock):
    work = Cut(op, assignment, tool, job, stock)
    before = work.stock
    WORK[op["type"]](work)
    work.go(work.home)
    if job["features"].get("turned_profile", {}).get("inner" if work.inside else "outer"):
        at = gouge(before, work.stock, work.profile())
        if at:
            raise ValueError(f"operation {op['id']}: the path would cut into the finished part at {work.place(complex(at.x, at.y))}")
    if work.left:
        raise Incomplete(f"operation {op['id']}: {'; '.join(work.left)}", work)
    return work


@lru_cache(maxsize=64)
def _stock_before(known, index):
    """Half-section (radius, z in the part) of what is left before the operation with this index.

    Whatever is not known to be removed counts as still there, which is the safe side for the rapids."""
    job = json.loads(known)
    if index == 0:
        return raw_stock(job["plan"]["stock"])
    op, stock = job["plan"]["operations"][index - 1], _stock_before(known, index - 1)
    a = next((a for a in job["tools"]["assignments"] if a["op"] == op["id"]), None)
    if a is None:
        return stock
    tool = next(t for t in job["tools"]["tools"] if t["t"] == a["t"])
    if op["type"] in WORK:
        try:
            work = _run(op, a, tool, job, stock)
        except Incomplete as e:                             # it is in the plan, so its moves were kept
            work = e.work
        except ValueError:                                  # reported when that operation itself is made
            return stock
        return affinity.affine_transform(work.stock, [work.sign, 0, 0, work.k, 0, -work.z0 * work.k])
    if op["type"] in ("drill", "ream", "bore_mill") and op["plane"]["B"] == 0 and "bottom" in op and _on_axis(op, job):
        k, z0 = z_map(next(s for s in job["plan"]["setups"] if s["id"] == op["setup"]))
        leave = op.get("leave", {})
        r, low = op.get("dia", tool.get("dia", 0)) / 2 - leave.get("wall", 0), op["bottom"] + leave.get("floor", 0)
        # `bottom` is where the full diameter ends; a drill's tip goes deeper, a round mill leaves a fillet
        tip = r / math.tan(math.radians(tool.get("point_angle", 118) / 2)) if op["type"] == "drill" else 0
        c = min(r, tool.get("corner_r", 0)) if op["type"] == "bore_mill" else 0
        hole = [(0, 1e4), (r, 1e4), (r, low + c), (r - c, low), (0, low - tip)]
        return stock.difference(shapely.Polygon([(x, k * (z - z0)) for x, z in hole]))
    return stock


def _on_axis(op, job):
    """Turned bores and all that belongs to them are on the axis; for anything else its position tells."""
    if op.get("info", {}).get("at"):
        return all(math.hypot(*p[:2]) < 1e-6 for p in op["info"]["at"])
    features = [f for f in job["features"]["features"] if f["id"] in op["features"]]
    return all(f.get("on_axis") or f["type"] == "bore" or f["type"].startswith("id_")
               or all(math.hypot(*p[:2]) < 1e-6 for p in f.get("at", [[1, 0]])) for f in features)
