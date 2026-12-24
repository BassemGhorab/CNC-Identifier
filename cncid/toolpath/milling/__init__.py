"""Milling stage. Entry point: make(op, assignment, tool, job) -> move records

scene.py   the operation in its plane: stock, holding, earlier work, features, and the recorder of the moves
curves.py  exact offsets of line/arc contours
regions.py clearing and finishing of pockets and outside contours
holes.py   drilling cycles and helical boring; facing is here
"""
import math

from shapely.geometry import box

from .holes import bore_mill, drill
from .regions import contour, pocket
from .scene import AIR, Path, Scene


def make(op, assignment, tool, job):
    """The moves of one milling operation, in its PLANE frame. Raises when it cannot be cut safely."""
    if op["type"] not in MAKERS:
        raise NotImplementedError(f"operation {op['id']}: {op['type']} is not supported by the milling stage yet")
    scene = Scene(op, assignment, tool, job)
    path = Path(scene)
    MAKERS[op["type"]](scene, path)
    moves = path.end()
    scene.check_holding(moves)
    return moves


def face_mill(s, path):
    """Parallel strokes over all the stock above the face, always in +X and stepping to -Y: climb milling."""
    bottom = s.bottom + s.op.get("leave", {}).get("floor", 0)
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


def _strip(area, y0, y1):
    x0, _, x1, _ = area.bounds
    return box(x0 - 1, y0, x1 + 1, y1)


MAKERS = {"face_mill": face_mill, "contour_rough": contour, "contour_finish": contour, "pocket_rough": pocket,
          "pocket_finish": pocket, "slot_mill": pocket, "bore_mill": bore_mill, "drill": drill, "spot_drill": drill,
          "ream": drill, "tap": drill}
