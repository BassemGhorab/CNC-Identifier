"""Turning plan: two setups that meet on the largest diameter, worked out on the finished half-section."""
import math

from .common import EPS, SIZES, Operations, Side, at_least, end_of, num, standard

RULE = SIZES["turning"]
OUTSIDE = ("face", "flat_face", "od_step", "od_taper", "od_chamfer", "od_fillet")


def _points(seg):
    """A profile segment as (radius, z) points."""
    a, b = seg["from"], seg["to"]
    if seg["kind"] == "line":
        return [tuple(a), tuple(b)]
    r0, z0 = seg["centre"]
    start, end = (math.atan2(p[0] - r0, p[1] - z0) for p in (a, b))     # Z towards X is counter-clockwise about Y
    sweep = (end - start) % math.tau if seg["ccw"] else -((start - end) % math.tau)
    size = math.hypot(a[0] - r0, a[1] - z0)
    inner = [(r0 + size * math.sin(t), z0 + size * math.cos(t)) for t in (start + sweep * i / 16 for i in range(1, 16))]
    return [tuple(a), *inner, tuple(b)]


def _hidden(walk):
    """Features that a tool feeding along `walk` cannot follow, because the radius falls again."""
    found, top = set(), 0.0
    for fid, points in walk:
        for r, _ in points:
            if r < top - EPS:
                found.add(fid)
            top = max(top, r)
    return found


def _grip(steps, cut_end, stock_end):
    """The finished cylinder for setup 2: the stiffest that is long enough, else the longest. -> (long enough, r, [z, z])"""
    found = []
    for r, front, back in steps:
        a, b = front - RULE["jaw_margin"], max(back + RULE["jaw_margin"], cut_end + RULE["jaw_clearance"])
        free = b - stock_end
        if a - b >= RULE["least_grip"]:
            enough = a - b >= at_least(RULE["min_grip_finished"], free)
            found.append(((enough, -free / r if enough else a - b), enough, r, [a, b]))
    return max(found)[1:] if found else None


def _attempt(features, length, radius, front_first):
    """The plan for one order of the ends, and how good the grip of setup 2 is: (long enough, length)."""
    side = Side(length, front_first)
    fs = {f["id"]: f for f in features["features"]}
    walk = [(s.get("feature"), [(r, side.z(z)) for r, z in _points(s)]) for s in features["turned_profile"]["outer"]]
    if not front_first:
        walk = [(fid, points[::-1]) for fid, points in walk[::-1]]
    groove = {i for i, f in fs.items() if f["type"] == "od_groove"}

    # the setups meet where the largest diameter ends
    largest = max(r for _, points in walk for r, _ in points)
    split = max(i for i, (_, points) in enumerate(walk) if any(r > largest - EPS for r, _ in points[1:]))
    meet = walk[split][1][-1][1]
    parts = {1: walk[:split + 1], 2: walk[split + 1:]}
    hidden = _hidden([w for w in parts[1] if w[0] not in groove])
    hidden |= _hidden([(fid, points[::-1]) for fid, points in parts[2][::-1] if fid not in groove])
    ends = {end: [i for i, f in fs.items() if end_of(f, length) == end] for end in ("front", "back")}
    outside = {n: [i for i, f in fs.items() if f["type"] in OUTSIDE and not end_of(f, length) and i not in hidden
                   and i in {fid for fid, _ in parts[n]}] for n in (1, 2)}
    grooves = {n: [i for i in fs if i in groove and i in {fid for fid, _ in parts[n]}] for n in (1, 2)}
    grooves[2] = [i for i in grooves[2] if i not in grooves[1]]

    # stock and holding
    notes, allowance = [], RULE["face_allowance"]
    dia = standard("round_bar", 2 * radius * (1 + RULE["dia_allowance_part"]) + RULE["dia_allowance"], notes)
    cut_end = {1: meet - RULE["overlap"], 2: meet if outside[2] or grooves[2] else -length}
    raw = cut_end[1] - RULE["jaw_clearance"]
    stock_end = num(min(-length - allowance, raw - math.ceil(at_least(RULE["min_grip"], -raw))))
    steps, reach = [], 0.0
    for fid, points in parts[1]:
        (r0, z0), (r1, z1) = points[0], points[-1]
        if fid in outside[1] and fs[fid]["type"] == "od_step" and len(points) == 2 and abs(r0 - r1) < EPS \
                and r0 > reach - EPS and not fs[fid].get("interrupted"):
            steps.append((r0, z0, z1))
        reach = max(reach, *(r for r, _ in points))
    grip = _grip(steps, cut_end[2], stock_end)

    spare = num(-length - stock_end)
    notes.append(f"Stock is a {dia:g} mm round bar, {num(allowance - stock_end):g} mm long: {allowance} mm to face at the {side.first}, "
                 f"{spare:g} mm at the {side.second}, {num(dia / 2 - radius):g} mm per side on the largest diameter.")
    if spare > 2 * allowance:
        notes.append(f"The {spare:g} mm at the {side.second} are there to hold the bar; saw most of it off before setup 2.")
    setups = [side.setup(1, "3_jaw_chuck", [raw, stock_end], "raw bar")]
    notes.append(f"Setup 1 holds the raw bar in a three-jaw chuck and machines the {side.first} end past the largest diameter.")
    if -raw > RULE["max_overhang"] * dia:
        notes.append("The bar sticks far out of the chuck in setup 1; support it with a tailstock.")
    if grip:
        enough, r, zone = grip
        setups.append(side.setup(2, "3_jaw_chuck", zone, f"finished {num(2 * r):g} mm diameter"))
        notes.append(f"For setup 2 the part is turned over by hand and held on the finished {num(2 * r):g} mm diameter, "
                     f"over {num(zone[0] - zone[1]):g} mm of length; use soft jaws.")
        if not enough:
            notes.append("That grip in setup 2 is short for the length that sticks out; check it, or use special jaws or a mandrel.")
        if zone[1] - stock_end > RULE["max_overhang"] * 2 * r:
            notes.append("The part sticks far out of the chuck in setup 2; support it with a tailstock.")

    # operations
    ops, start = Operations("turn"), {1: allowance, 2: stock_end}
    for n, end in ((1, side.first), (2, side.second))[:len(setups)]:
        top = {1: 0.0, 2: -length}[n]
        if ends[end]:
            ops.add(n, "face_turn", "FACE_TURN", ends[end], z_range=[side.z(start[n]), side.z(top)])
        if outside[n]:
            zone = [side.z(top if ends[end] else start[n]), side.z(cut_end[n])]
            ops.add(n, "od_rough", "OD_ROUGH", outside[n], z_range=zone, leave=dict(RULE["leave"]))
            ops.add(n, "od_finish", "OD_FINISH", outside[n], z_range=list(zone))
        for i in grooves[n]:
            zone = sorted((num(z) for z in fs[i]["z"]), reverse=(n == 1) == front_first)
            ops.add(n, "od_groove", "OD_GROOVE", [i], z_range=zone)

    done = {i for o in ops for i in o["features"]}
    unreachable = set() if grip else {*outside[2], *grooves[2], *ends[side.second]}
    not_planned = [{"feature": i, "reason": _why(f, i in hidden, i in unreachable)} for i, f in fs.items() if i not in done]
    quality = (grip[0], grip[2][0] - grip[2][1]) if grip else (False, 0)
    return {"stock": {"form": "round_bar", "dia": dia, "z": sorted((side.z(allowance), side.z(stock_end)), reverse=True)},
            "setups": setups, "operations": list(ops), "not_planned": not_planned, "notes": notes}, quality


def _why(f, hidden, unreachable):
    if unreachable:
        return "There is no finished cylinder to hold the part by for the second side."
    if hidden:
        return "It lies in a recess between larger diameters, which needs a wide grooving or profiling tool; not planned yet."
    if f["type"].startswith("id_") or f["type"] == "bore":
        return "Boring is not planned yet."
    if f["type"] == "hole" and f.get("on_axis"):
        return "Drilling on the turning axis is not planned yet."
    if f["type"] in (*OUTSIDE, "od_groove"):
        return "It is not part of the turned outside profile."
    return "Milling and drilling on a turned part are not planned yet."


def plan(part, features):
    """Front end first; back end first only if setup 2 can then be held long enough, or at least longer."""
    if not features.get("turned_profile", {}).get("outer"):
        raise ValueError(f"{part['id']} is a turned part, but its features have no turned_profile")
    box = part["envelope"]
    radius = box["radius"] if box["kind"] == "cylinder" and "radius" in box else math.hypot(
        *(max(abs(box["min"][i]), abs(box["max"][i])) for i in (0, 1)))
    (front, grip), (back, other) = (_attempt(features, -box["min"][2], radius, first) for first in (True, False))
    return front if grip[0] or grip >= other else back
