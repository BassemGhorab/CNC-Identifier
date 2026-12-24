"""Milling plan for a part cut from plate in two setups: everything from one side, then the other side to thickness."""
import math

from .common import EPS, SIZES, Operations, Side, at_least, end_of, num, standard

RULE = SIZES["milling"]


def _tip(dia, angle=118):
    return dia / 2 / math.tan(math.radians(angle / 2))


def _opens(f):
    """The end a feature is cut from: 'front', 'back', or None for any other direction."""
    z = f.get("dir", [0, 0, 0])[2]
    return "front" if z < -0.999 else "back" if z > 0.999 else None


def _box(contour):
    points = [p for s in contour["segments"] for p in (s["from"], s["to"])]
    return [(min(p[i] for p in points), max(p[i] for p in points)) for i in (0, 1)]


def _jaw_width(contour):
    """Distance between the longest pair of straight parallel sides, or None."""
    best = (0, None)
    lines = [(s["from"], s["to"]) for s in contour["segments"] if s["kind"] == "line"]
    sides = [(math.dist(a[:2], b[:2]), a, b) for a, b in lines if math.dist(a[:2], b[:2]) > EPS]
    for i, (n, a, b) in enumerate(sides):
        ux, uy = (b[0] - a[0]) / n, (b[1] - a[1]) / n
        for m, p, q in sides[i + 1:]:
            if ux * (q[0] - p[0]) + uy * (q[1] - p[1]) < -0.9999 * m:
                best = max(best, (min(n, m), abs(ux * (p[1] - a[1]) - uy * (p[0] - a[0]))))
    return best[1]


def _refusal(f, length):
    """Why a feature cannot be planned, or None."""
    kind = f["type"].replace("_", " ")
    if f["type"] == "flat_face":
        return None if end_of(f, length) else "Only the two end faces are planned; this face needs another setup or a step."
    if f["type"] not in ("outer_profile", "pocket", "hole"):
        return f"Milling a {kind} is not planned yet."
    if not _opens(f):
        return f"This {kind} is cut from the side of the part, which needs a further setup; not planned yet."
    if any(k not in f for k in ("at", "depth")) or f["type"] == "hole" and "dia" not in f:
        return f"The size or position of this {kind} is missing."
    if max(p[2] for p in f["at"]) - min(p[2] for p in f["at"]) > EPS:
        return "Its copies start at different heights; not planned yet."
    if f["type"] != "hole" and not (f.get("closed", True) and f.get("contour", {}).get("closed")):
        return f"This {kind} has no closed contour; not planned yet."
    return None


def _span(f, side):
    """(start, end) of a feature as depths below the finished face that is up in setup 1."""
    a = -side.z(f["at"][0][2])
    return (a, a + f["depth"]) if _opens(f) == side.first else (a - f["depth"], a)


def _seen_from(f, side):
    """(start, end) of a feature as depths below the finished face it opens to."""
    start, stop = _span(f, side)
    return (start, stop) if _opens(f) == side.first else (side.length - stop, side.length - start)


def _own_depth(fs, end, length):
    """How deep the features go that can only be cut from this end."""
    side, deepest = Side(length, end == "front"), 0.0
    for f in fs:
        if _opens(f) == end:
            start, stop = _span(f, side)
            if f["type"] == "pocket" and stop < length - EPS:
                deepest = max(deepest, stop)
            if f["type"] == "hole":
                blind = 0 if f.get("through") else stop + (_tip(f["dia"], f["tip"]) if "tip" in f else 0)
                deepest = max(deepest, blind, start + f.get("cbore_depth", 0))
    return deepest


def plan(part, features):
    lo, hi = part["envelope"]["min"], part["envelope"]["max"]
    length, notes, not_planned, fs = -lo[2], [], [], []
    for f in features["features"]:
        why = _refusal(f, length)
        if why:
            not_planned.append({"feature": f["id"], "reason": why})
        else:
            fs.append(f)
    # the end with the deeper features goes first, while the part is held by stock that is removed later
    side = Side(length, _own_depth(fs, "front", length) >= _own_depth(fs, "back", length))
    ends = {1: [f["id"] for f in fs if end_of(f, length) == side.first],
            2: [f["id"] for f in fs if end_of(f, length) == side.second]}
    keep = at_least(RULE["min_grip_finished"], length)          # of the finished sides, for setup 2
    top, over = RULE["face_allowance"], RULE["overcut"]

    # cuts: (setup, rank, order, type, name, feature, depths below the finished face of that setup, more)
    cuts, pockets, reach = [], [], {1: [length], 2: [0.0]}     # reach: the deepest point of every tool, tips included

    def begin(n, depth, f):
        """Depth at which material starts: the floor of a pocket cut before, else the top (None)."""
        for m, floor, ((x0, x1), (y0, y1)) in pockets:
            if m == n and abs(floor - depth) < EPS and all(x0 < p[0] < x1 and y0 < p[1] < y1 for p in f["at"]):
                return depth
        return None

    for f in sorted((f for f in fs if f["type"] != "flat_face"), key=lambda f: (f["type"] == "hole", _seen_from(f, side)[0], -f.get("dia", 0))):
        fid, (start, stop), own = f["id"], _span(f, side), _seen_from(f, side)
        n = 1 if _opens(f) == side.first else 2
        through = stop > length - EPS if n == 1 else start < EPS
        if f["type"] == "outer_profile":
            if n == 2 and not (through and own[0] < EPS):
                not_planned.append({"feature": fid, "reason": "An outline cut only from the second side is not planned yet."})
                continue
            bottom = stop + over if through or n == 2 else stop
            for kind, more in (("rough", {"leave": {**RULE["leave"], "floor": 0}}), ("finish", {})):
                cuts.append((1, 1, 0, f"contour_{kind}", f"CONTOUR_{kind.upper()}", fid, (None, bottom), more))
        elif f["type"] == "pocket":
            if through:
                n, own = 1, (start, stop + over if stop > length - EPS else stop)
            if n == 2 and own[1] > length - keep - RULE["cutter_clearance"]:
                not_planned.append({"feature": fid, "reason": "It is too deep to cut from the second side above the vice jaws."})
                continue
            first = begin(n, own[0], f)
            leave = {**RULE["leave"], **({"floor": 0} if through else {})}
            for kind, more in (("rough", {"leave": leave}), ("finish", {})):
                cuts.append((n, 2, own[0], f"pocket_{kind}", f"POCKET_{kind.upper()}", fid, (first, own[1]), more))
            pockets.append((n, own[1], _box(f["contour"])))
        else:
            dia, bore, bored = f["dia"], f.get("cbore_dia"), f.get("cbore_depth", 0)
            milled = dia > RULE["max_drill"] and "tip" not in f
            tip = 0 if milled else _tip(dia, f.get("tip", 118))
            blind = 0 if f.get("through") else own[1] + tip     # through holes are drilled in setup 1, whichever way they open
            if n == 2 and max(blind, own[0] + bored) > length - keep - RULE["cutter_clearance"]:
                not_planned.append({"feature": fid, "reason": "It is too deep to cut from the second side above the vice jaws."})
                continue
            m, (a, b) = (1, (start, stop + over)) if f.get("through") else (n, own)
            reach[m].append(b + tip + (0 if milled else RULE["drill_clearance"] - RULE["cutter_clearance"]))
            kind, name = ("bore_mill", "BORE_MILL") if milled else ("drill", "AXIAL_DRILLING")
            cuts.append((m, 3, len(cuts), kind, name, fid, (begin(m, a, f), b), {"dia": dia}))
            if bore and bored:
                cuts.append((n, 3, len(cuts), "bore_mill", "COUNTERBORE", fid, (begin(n, own[0], f), own[0] + bored), {"dia": bore}))
            if f.get("csink_dia"):
                not_planned.append({"feature": fid, "reason": "The hole is drilled, but its countersink is not planned yet."})

    # stock: the jaws of setup 1 stay below the deepest cutter and the tip of the deepest drill
    for c in cuts:
        reach[c[0]].append(c[6][1])
    low_point = {n: max(depths) + RULE["cutter_clearance"] for n, depths in reach.items()}
    jaws = math.ceil(num(2 * low_point[1])) / 2
    thick = standard("plate", top + jaws + at_least(RULE["min_grip"], length), notes)
    rest = num(thick - top - length)
    step = SIZES["sawn_step"]
    size = [math.ceil(num(hi[i] - lo[i] + 2 * RULE["side_allowance"]) / step) * step for i in (0, 1)]
    low = [(lo[i] + hi[i] - size[i]) / 2 for i in (0, 1)]
    form = "plate" if 3 * length <= min(hi[i] - lo[i] for i in (0, 1)) else "block"
    z = sorted((side.z(top), side.z(-length - rest)))
    stock = {"form": form, "min": [num(low[0]), num(low[1]), z[0]], "max": [num(low[0] + size[0]), num(low[1] + size[1]), z[1]]}

    ops = Operations("mill")
    surface = {1: 0.0 if ends[1] else top, 2: 0.0 if ends[2] else rest}
    for n, raw in ((1, top), (2, rest)):
        if ends[n]:
            ops.add(n, "face_mill", "FACE_MILL", ends[n], top=num(raw), bottom=0.0)
        for _, _, _, kind, name, fid, (a, b), more in sorted((c for c in cuts if c[0] == n), key=lambda c: c[1:3]):
            ops.add(n, kind, name, [fid], top=num(surface[n] if a is None else -a), bottom=num(-b), **more)

    outline = next((f for f in fs if any(c[5] == f["id"] and c[1] == 1 for c in cuts)), None)
    width = _jaw_width(outline["contour"]) if outline else None
    grip = min(RULE["max_grip_finished"] * length, length - low_point[2])
    sides = "raw sides" if not outline else f"finished sides, {num(width):g} mm apart" if width else "finished outline, in soft jaws"
    setups = [side.setup(1, "vice", [-jaws, -length - rest], f"raw sides of the {rest:g} mm of stock below the part"),
              side.setup(2, "vice", [0, -grip], sides)]
    used = {o["setup"] for o in ops}
    setups = [s for s in setups if s["id"] in used]

    notes.append(f"Stock is a {form} {thick} mm thick, sawn to {size[0]} x {size[1]} mm: {top} mm to face at the {side.first}, "
                 f"{rest:g} mm at the {side.second} to hold it by, {num((size[0] - hi[0] + lo[0]) / 2):g} and "
                 f"{num((size[1] - hi[1] + lo[1]) / 2):g} mm on the sides.")
    notes.append(f"Setup 1 holds the lowest {num(length + rest - jaws):g} mm of the raw stock in a vice, below the deepest tool point.")
    if 2 in used:
        notes.append(f"For setup 2 the part is turned over by hand and held in a vice on its {sides}.")
    return {"stock": stock, "setups": setups, "operations": list(ops), "not_planned": not_planned, "notes": notes}
