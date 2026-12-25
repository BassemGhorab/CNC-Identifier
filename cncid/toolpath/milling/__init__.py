"""Milling stage. Entry point: make(op, assignment, tool, job) -> move records

scene.py   the operation in its plane: stock, holding, earlier work, features, and the recorder of the moves
curves.py  exact offsets of line/arc contours
regions.py clearing and finishing of pockets and outside contours
area.py    everything else that is cut in levels: open shapes, steps, bosses, guided by the finished solid
solid.py   the solid: its mesh, shadows, flat floors, outlines with true arcs
stock.py   the material that earlier operations have left
holes.py   drilling cycles and helical boring; facing is here
edges.py   T-slots, chamfers, countersinks
dovetail.py walls that lean over a floor
surface.py free-form surfaces
"""
import copy
import math

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

from ...contracts import frames
from . import curves, stock
from .area import clear_area
from .dovetail import dovetail
from .edges import chamfer, t_slot
from .holes import bore_mill, drill
from .regions import contour, pocket
from .scene import AIR, Path, Scene, body_in_material, body_lift, key, remember
from .solid import bites
from .surface import raster, waterline


def make(op, assignment, tool, job):
    """The moves of one milling operation, in its PLANE frame. Raises when it cannot be cut safely.

    The Planner may plan a part several times, and most operations stay the same: their paths are kept."""
    if op["type"] not in MAKERS:
        raise NotImplementedError(f"operation {op['id']}: {op['type']} is not supported by the milling stage yet")
    name, memory = key(op, assignment, tool, job), remember(job)
    if name not in memory["paths"]:
        told, job = job, {**job, "warnings": []}
        try:
            moves, trouble = _make(op, assignment, tool, job), None
        except (ValueError, NotImplementedError) as e:
            moves, trouble = None, e
        memory["paths"][name] = moves, trouble, memory["gone"].get(op["id"]), job["warnings"]
        job = told
    moves, trouble, gone, warnings = memory["paths"][name]
    if gone:
        memory["gone"][op["id"]] = gone
    if warnings:
        job.setdefault("warnings", []).extend(warnings)
    if trouble:
        new = type(trouble)(*trouble.args)                          # its own for every caller, moves included
        new.moves = copy.deepcopy(getattr(trouble, "moves", None))
        raise new
    return copy.deepcopy(moves)


def _make(op, assignment, tool, job):
    scene = Scene(op, assignment, tool, job)
    path = Path(scene)
    maker = MAKERS[op["type"]]
    if maker in (contour, pocket) and (_open(scene) or maker is pocket and _foot(scene)):
        maker = clear_area
    maker(scene, path)
    if all(m["rec"] == "rapid" for m in path.moves):
        raise ValueError(f"operation {op['id']}: a {tool['dia']} mm {tool['kind'].replace('_', ' ')} finds nothing it can remove")
    moves = path.end()
    scene.check_holding(moves)
    trouble = body_in_material(scene, moves)
    if trouble:
        e = ValueError(f"operation {op['id']}: {trouble}")
        if maker is raster:
            e.moves = _lifted(op, assignment, tool, job)
        raise e
    return moves


def _lifted(op, assignment, tool, job):
    """The passes over a surface once more, but higher wherever shank or holder would touch. What stays there is for a longer
    tool; None if this does not work either."""
    scene = Scene(op, assignment, tool, {**job, "warnings": []})
    scene.lift = body_lift(scene)
    path = Path(scene)
    try:
        raster(scene, path)
        moves = path.end()
        scene.check_holding(moves)
    except ValueError:
        return None
    cuts = any(m["rec"] != "rapid" for m in moves)
    return moves if cuts and not body_in_material(scene, moves) else None


def _open(s):
    """True when the shape is not bounded by its own contour alone, so that the solid itself has to be the guide."""
    if s.view is None:
        return False
    fs = [s.features[i] for i in s.op["features"]]
    closed = all("contour" in f and f["contour"]["closed"] and not f.get("open") for f in fs)
    if closed and s.op["type"].startswith("contour"):
        shapes = [curves.polygon(w.loops[0]).buffer(0.02) for _, w in s.contours(outside=True)]
        return not s.view.shadow(s.bottom + 0.01).difference(unary_union(shapes)).is_empty
    if not closed and s.op["type"] == "slot_mill" and not s.limit:
        s.limit = _bounds(s, fs)
    return not closed


def _foot(s):
    """True when the pocket is not as wide at its foot as its contour says. Then the solid is the guide, within the contour."""
    if s.view is None:
        return False
    leave, shapes, bitten = s.op.get("leave", {}), [], False
    for _, walls in s.contours(outside=False):
        outer, *islands = [curves.polygon(w) for w in walls.loops]
        shapes.append(outer.difference(unary_union(islands)))
        centres = shapes[-1].buffer(-s.r - leave.get("wall", 0), 32)
        bitten = bitten or any(bites(s, centres, z) for z in s.levels(s.bottom + leave.get("floor", 0)))
    if bitten:
        s.limit = unary_union(shapes).buffer(0.02)
    return bitten


def _bounds(s, fs):
    """The box around open slots, reaching through the margin of the stock where the slot does."""
    pts = np.array([frames.point(s.m, g[k]) for f in fs for g in f["contour"]["segments"] for k in ("from", "to")])
    part = s.view.tris[:, :, :2].reshape(-1, 2)
    lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
    lo = np.where(lo < part.min(0) + 0.01, s.corners[:, :2].min(0) - 1, lo)
    hi = np.where(hi > part.max(0) - 0.01, s.corners[:, :2].max(0) + 1, hi)
    return [*map(float, lo), *map(float, hi)]


def face_mill(s, path):
    """Parallel strokes over all the stock above the face, always in +X and stepping to -Y: climb milling."""
    bottom = s.bottom + s.op.get("leave", {}).get("floor", 0)
    if s.view and (s.limit or not s.view.shadow(bottom + 0.01).is_empty):
        return clear_area(s, path)                                # something of the part stands above this face
    s.check_nothing_stands_above(bottom)
    flat = s.r - s.tool.get("corner_r", 0)
    step = min(s.a.get("stepover", flat), 1.9 * flat)
    for z in s.levels(bottom):
        area = s.section(z)
        if area is None:
            continue
        _, y0, _, y1 = area.bounds
        edge = min(1.0, 0.1 * flat)                         # how far the first and last strokes reach past the edges
        spare = max(0.0, y1 - y0 + 2 * edge - 2 * flat)
        n = math.ceil(spare / step - 1e-9)
        for k in range(n + 1):
            y = (y0 + y1) / 2 + (spare / 2 - spare * k / n if n else 0)
            x0, _, x1, _ = area.intersection(_strip(area, y - s.r, y + s.r)).bounds
            path.down(complex(x0 - s.r - AIR, y), z, z)
            path.line(complex(x1 + s.r + AIR, y))
        s.cut(z, stock.everywhere())
    s.removed(bottom, stock.everywhere())


def _strip(area, y0, y1):
    x0, _, x1, _ = area.bounds
    return box(x0 - 1, y0, x1 + 1, y1)


MAKERS = {"face_mill": face_mill, "area_rough": clear_area, "area_finish": clear_area, "contour_rough": contour, "contour_finish": contour, "pocket_rough": pocket,
          "pocket_finish": pocket, "slot_mill": pocket, "bore_mill": bore_mill, "drill": drill, "spot_drill": drill,
          "ream": drill, "tap": drill,
          "t_slot_mill": t_slot, "dovetail_mill": dovetail, "chamfer_mill": chamfer, "surface_finish": raster, "waterline_finish": waterline}
