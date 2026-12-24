"""Drilling, spot drilling, reaming and tapping cycles, and helical bore milling."""
import math

from .curves import Seg


def drill(s, path):
    kind, tool, bottom, feed, more = s.op["type"], s.tool, s.bottom, s.a["feed"], {}
    if kind == "drill":
        bottom -= s.r / math.tan(math.radians(tool.get("point_angle", 118) / 2))    # the plan gives the full diameter
    if kind == "tap":
        pitch = tool["pitch"]
        feed = pitch if s.a["feed_unit"] == "mm/rev" else round(pitch * s.a["rpm"], 4)
        more = {"pitch": pitch}
    if kind == "drill" and "peck" in s.a:
        more = {"peck": s.a["peck"]}
    holes = s.holes()
    path.over(holes[0])
    path.moves.append({"rec": "cycle", "kind": {"spot_drill": "drill"}.get(kind, "peck" if "peck" in more else kind),
                       "clear": round(s.air, 4), "bottom": round(bottom, 4), "f": feed,
                       "at": [[round(h.real, 4) + 0.0, round(h.imag, 4) + 0.0] for h in holes], **more})
    path.at(holes[-1], s.air)


def helix(path, centre, start, z, pitch):
    """Counter-clockwise turns about `centre` from the current height down to z, then one flat turn."""
    half = math.ceil(2 * (path.z - z) / pitch)
    z0, a, b = path.z, start, 2 * centre - start
    for k in range(half):
        path.seg(Seg(a, b, centre), z0 + (z - z0) * (k + 1) / half, path.plunge)
        a, b = b, a
    path.seg(Seg(a, b, centre))
    path.seg(Seg(b, a, centre))
    return a


def bore_mill(s, path):
    leave, flat = s.op.get("leave", {}), s.r - s.tool.get("corner_r", 0)
    r = s.op["dia"] / 2 - s.r - leave.get("wall", 0)
    if r < 0.01:
        raise ValueError(f"operation {s.op['id']}: a {s.tool['dia']} mm cutter cannot mill a {s.op['dia']} mm bore")
    bottom = s.bottom + leave.get("floor", 0)
    step = min(s.a.get("stepover", flat), 0.95 * flat)
    turns = 1 + max(0, math.ceil((r - 0.95 * flat) / step - 1e-9))
    for c in s.holes():
        for k in range(turns):                              # from the inside out, so that no core is left
            rk = r - (turns - 1 - k) * step
            path.down(c, s.top + 0.5, s.solid_top + 0.5)
            path.line(c + rk)
            pitch = min(s.a.get("depth_of_cut", s.r), max(0.2, 2 * math.pi * rk * math.tan(math.radians(5))))
            end = helix(path, c, c + rk, bottom, pitch)
            path.seg(Seg(end, c, (end + c) / 2))            # away from the wall on a half circle, to the centre
