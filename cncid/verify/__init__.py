"""Verifier: play the neutral toolpath against the stock and compare what is left with the finished solid.

Works from the records, features.json and the solid only, never from another stage's code. Nothing passes by default:
what cannot be simulated fails, with the reason in `warnings`.
"""
import time

import numpy as np

from .. import contracts as c
from . import surface
from .simulate import Simulation, Unsupported

TURN_TOL, MILL_TOL = 0.02, 0.05
FILLET = 0.4                # mm: largest radius that a tool may leave in an inner corner which is drawn sharp
ACCURACY = {"turned": 0.001, "milled": 0.004}       # mm, measured in tests/test_verify.py against known distances

DIG_TIME = 6.0              # s: at most this long for the exact answer on doubtful cutter points

SAID = {"rapid_in_material": "a rapid move runs {d} mm into material",
        "dogleg_in_material": "a rapid in which the axes first run at the same rate (a dogleg) goes {d} mm into material",
        "boring_bar_in_material": "the boring bar or its holder runs {d} mm into material",
        "beyond_insert": "material reaches {d} mm past the insert, into its holder",
        "bore_too_small": "the bore is smaller than the boring tool needs",
        "tool_in_holding": "the tool enters the holding zone by {d} mm",
        "bad_arc": "start and end of an arc lie on different radii, {d} mm apart",
        "drill_moved_sideways": "a drill, reamer or tap is fed sideways",
        "plunge_in_material": "the dovetail cutter goes {d} mm into material while it moves up or down: it must come in level, from an open end",
        "tap_in_material": "the tap's core is {d} mm larger than, or runs past, the hole drilled for it",
        "shank_in_material": "cut deeper than the flutes: the shank touches material",
        "holder_in_material": "the tool holder runs {d} mm into material"}


def run(part, features, records):
    """The verify dict of docs/CONTRACTS.md section 8."""
    try:
        c.check_records(records)
        sim = Simulation(records)
        if not sim.cuts():
            raise Unsupported("the toolpath cuts nothing")
        known = {i for f in features["features"] for i in f["faces"]} | set(features["unrecognised"])
        if known - set(part.faces):
            raise Unsupported(f"features.json names faces the part does not have: {', '.join(sorted(known - set(part.faces)))}")
        surf = surface.sample(part.shape, part.faces)
        sim.against(surf.pts[::max(1, len(surf.pts) // 60000)])
    except (ValueError, KeyError) as e:                 # ContractError and Unsupported are ValueErrors
        return _refused(part, features, f"NOT CHECKED: {e}")
    return c.check("verify", _compare(part, features, sim, surf))


def _refused(part, features, why):
    none = {"volume": 0, "max": 0}
    return c.check("verify", {
        "contract": "verify/1", "part": part.data["id"], "passed": False, "safe": False, "tolerance": MILL_TOL, "uncut": none, "gouge": none,
        "collisions": [], "warnings": [why], "info": {"simulated": False},
        "features": [{"id": f["id"], "passed": False, "uncut": 0, "gouge": 0, "note": "not checked, see warnings"}
                     for f in features["features"]]})


def _depths(sim, surf):
    """How deep each surface point lies in what is left (+: uncut, -: gouged), and the record that cut deepest there."""
    cap = 0.25
    depth, record = sim.material(surf.pts, cap)
    for wider in (4.0, 60.0, 400.0):                    # measure thick remains with a wider search, on enough points
        deep = np.flatnonzero(depth >= cap)
        if not len(deep):
            break
        deep = deep[np.linspace(0, len(deep) - 1, min(len(deep), 20000 if wider < 5 else 4000)).astype(int)]
        depth[deep], cap = sim.material(surf.pts[deep], wider)[0], wider
    return depth, record


def _digs(sim, surf, part, depth, record):
    """Add the gouges that only the cutter's own surface shows; returns how many doubtful points were left unanswered."""
    solid, doubt, end = surface.Solid(part.shape), sim.digs(surf, 0.03), time.monotonic() + DIG_TIME
    rough = [surface.freeform(part.faces[i]) for i in surf.ids]
    for n, (p, seq, k, guess) in enumerate(doubt):
        if -depth[k] > guess + 0.02:                    # the surface point shows it already
            continue
        d = solid.depth(p, careful=rough[surf.face[k]])
        if d and -(d + 0.03) < depth[k]:
            depth[k], record[k] = -(d + 0.03), seq
        if time.monotonic() > end:
            return len(doubt) - n - 1
    return 0


def _volumes(sim, shape, surf, uncut, gouge, tol):
    """(uncut, gouge, loose) in mm3: thin layers from the surface points, thick ones by counting points in the stock."""
    layer = lambda d: float((np.where(d > 0.003, d, 0) * surf.weight).sum())
    lo, hi = np.minimum(sim.stock.lo, surface.bounds(shape)[0]), np.maximum(sim.stock.hi, surface.bounds(shape)[1])
    pts, inside, one = surface.dexels(shape, lo - 0.01, hi + 0.01)
    left = sim.left(pts, 0.06)
    thick_g = float((inside & (left < 0)).sum() * one)
    spare, bad = pts[~inside & (left > tol)], np.flatnonzero(uncut > tol)
    touching = np.zeros(len(spare), bool)               # stock that hangs on an uncut surface; the rest is a loose piece
    for k in bad[np.linspace(0, len(bad) - 1, min(len(bad), 1000)).astype(int)]:
        touching |= ((spare - surf.pts[k]) ** 2).sum(1) < (1.5 * uncut[k]) ** 2
    return (layer(uncut) if uncut.max() < 1 else float(touching.sum() * one), layer(gouge) if gouge.max() < 1 else thick_g,
            float((~touching).sum() * one))


def _corners(surf, uncut, tol):
    """The sharp inner corners in which nothing but a small fillet is left: (corner, radius, face points under it)."""
    out = []
    for corner in surf.corners:
        left = uncut[corner.index]
        if not tol[list(corner.faces)].min() < left.max() < 5:
            continue
        radius = corner.accept(left, FILLET, 0.002)                     # 0.002: rounded coordinates
        if radius:
            idx = np.flatnonzero(np.isin(surf.face, corner.faces) & (uncut > 1e-3))
            idx = idx[corner.beside(surf.pts[idx])[0] < 5]
            fits = lambda r: uncut[idx] <= corner.allowed(r, surf.pts[idx], surf.face[idx]) + 0.004
            inside = fits(FILLET)
            # at a short edge, cut off by milling, the edge shows less than the radius that was left: ask the faces as well
            for more in (radius, *(k * FILLET for k in (.25, .375, .5, .625, .75, .875)), FILLET):
                if more >= radius and (more == FILLET or fits(more)[inside].all()):
                    radius = more
                    break
            out.append((corner, radius, idx[inside]))
    return out


def _own(surf, idx, others, gouge, tol):
    """Which points of a feature are gouged by themselves: not merely at the edge of a neighbour that is gouged more."""
    own = idx[gouge[idx] > tol]
    own = own[np.argsort(-gouge[own])][:1500]
    others = others[(gouge[others] > tol) & (surf.weight[others] > 0)]
    keep = np.ones(len(own), bool)
    for n, k in enumerate(own):
        near = others[((surf.pts[others] - surf.pts[k]) ** 2).sum(1) < (2 * gouge[k] + 3.5) ** 2]
        keep[n] = not (gouge[near] > 0.95 * gouge[k]).any()
        if keep[n]:
            break                                       # sorted: this is the worst one
    return own[keep]


def _compare(part, features, sim, surf):
    depth, record = _depths(sim, surf)
    unanswered = _digs(sim, surf, part, depth, record)
    uncut, gouge = np.maximum(depth, 0), np.maximum(-depth, 0)
    owner = {i: f["id"] for f in features["features"] for i in f["faces"]}
    working = {f["id"]: [o for o in sim.ops if f["id"] in o["features"]] for f in features["features"]}
    turned_only = all(o["mode"] == "turn" for o in sim.ops)
    face_tol = np.array([TURN_TOL if all(o["mode"] == "turn" for o in working.get(owner.get(i)) or sim.ops) else MILL_TOL for i in surf.ids])
    groups = {}                                         # feature id, or face id if no feature has it -> face indices
    for k, i in enumerate(surf.ids):
        groups.setdefault(owner.get(i, i), []).append(k)
    result, warnings, lost, corners, in_corners = [], list(sim.warnings), [], [], 0.0
    rest = uncut.copy()
    for corner, radius, under in _corners(surf, uncut, face_tol):
        rest[under] = 0
        name = next((owner[surf.ids[k]] for k in corner.faces if surf.ids[k] in owner), None)
        if name:
            corners.append({"feature": name, "radius": round(radius, 3), "at": [round(float(v), 3) + 0.0 for v in corner.line[0]]})
        else:
            warnings.append(f"a fillet of {radius:.2f} mm is left in the sharp corner at {_place(corner.line[0])}")
        in_corners += corner.length() * radius ** 2 * (1 / np.tan(corner.half) - np.pi / 2 + corner.half)
    blame = {n: _own(surf, np.flatnonzero(np.isin(surf.face, ks)), np.flatnonzero(~np.isin(surf.face, ks)), gouge, face_tol[ks[0]])
             for n, ks in groups.items()}
    if not any(map(len, blame.values())):               # two neighbours that point at each other: both have it
        blame = {n: _own(surf, np.flatnonzero(np.isin(surf.face, ks)), np.zeros(0, int), gouge, face_tol[ks[0]]) for n, ks in groups.items()}
    for name, ks in groups.items():
        ops, tol = working.get(name, []), face_tol[ks[0]]
        idx = np.flatnonzero(np.isin(surf.face, ks))
        worst = blame[name][0] if len(blame[name]) else idx[int(np.argmax(np.where(gouge[idx] > tol, 0, gouge[idx])))]
        u, g = float(rest[idx].max()), float(gouge[worst])
        notes = [_say_uncut(part, surf, uncut, idx, rest[idx], tol, ops)] if u > tol else []
        if g > tol:
            notes.append(_say_gouge(sim, surf, worst, g, record))
        ok = not notes
        lost.append(not ok)
        here = [k["radius"] for k in corners if k["feature"] == name]
        if here:
            notes.append(f"{len(here)} sharp inner corner(s) keep the tool's radius, up to {max(here):.2f} mm")
        if name in working:
            result.append({"id": name, "passed": ok, "uncut": round(u, 4), "gouge": round(g, 4)})
            if notes:
                result[-1]["note"] = "; ".join(notes)
        else:
            warnings.append(f"face {name} belongs to no feature: " + ("checked, it is right" if ok else "; ".join(notes)))
    order = {f["id"]: k for k, f in enumerate(features["features"])}
    result.sort(key=lambda f: order[f["id"]])
    tol = TURN_TOL if turned_only else MILL_TOL
    vol_u, vol_g, loose = _volumes(sim, part.shape, surf, rest, gouge, tol)
    if loose > 0.002 * np.prod(sim.stock.hi - sim.stock.lo):
        warnings.append(f"about {loose:.0f} mm3 of stock is never cut and does not touch the finished part: "
                        "it comes off loose or stays in the chuck or vice")
    for hit in sim.collisions:
        op = sim.op_of[hit["record"]]
        hit["info"]["note"] = f"operation {hit['op']} ({op['name']}): " + SAID[hit["kind"]].format(d=hit["info"].get("depth", "?"))
    safe = not sim.collisions and not sim.unchecked and not bool((gouge > face_tol[surf.face]).any())
    passed = safe and not any(lost)
    return {"contract": "verify/1", "part": part.data["id"], "passed": passed, "safe": safe, "tolerance": tol,
            "uncut": {"volume": round(vol_u, 2), "max": round(float(rest.max()), 4)},
            "gouge": {"volume": round(vol_g, 2), "max": round(float(gouge.max()), 4)},
            "collisions": sim.collisions, "features": result, "corners": corners, "warnings": warnings,
            "info": {"simulated": True, "accuracy": ACCURACY, "points": len(surf.pts), "doubtful_cutter_points_left": unanswered,
                     "corner_uncut_volume": round(float(in_corners), 3),
                     "tolerance_turned": TURN_TOL, "tolerance_milled": MILL_TOL}}


def _place(p):
    return "X{:.2f} Y{:.2f} Z{:.2f}".format(*(round(float(v), 2) + 0.0 for v in p))


def _name(f):
    size = f"dia {f['dia']:g} " if "dia" in f else " x ".join(f"{v:g}" for v in f["size"]) + " " if "size" in f else ""
    return size + f["type"].replace("_", " ")


def _say_uncut(part, surf, uncut, idx, rest, tol, ops):
    left = idx[rest > tol]
    # a round tool in a sharp corner: everything that is left lies under one radius in the corners
    under, radius = np.zeros(len(left), bool), 0.0
    for corner in surf.corners:
        if np.isin(surf.face[left], corner.faces).any():
            r = corner.fillet(float(uncut[corner.index].max()))
            if FILLET < r < 30:
                hit = np.isin(surf.face[left], corner.faces) & (uncut[left] <= corner.under(r, surf.pts[left]) + 0.03)
                under, radius = under | hit, max(radius, r) if hit.any() else radius
    worst = idx[int(np.argmax(rest))]
    place = f"at {_place(surf.pts[worst])} (part frame)"
    if ops and under.all():
        help = "erosion" if any(o["mode"] == "mill" for o in ops) else "a smaller nose radius"
        return (f"corner left with R{radius:.1f}, {rest.max():.3f} mm of material {place}, more than the {tol:g} mm allowed here "
                f"(needs {help} or a corner radius in the drawing)")
    where = surface.describe(part.faces[surf.ids[surf.face[worst]]])
    if not ops:
        return f"up to {rest.max():.2f} mm of material is left on {where} {place}: no operation cuts this feature"
    share = surf.weight[left].sum() / surf.weight[idx].sum()
    much = "all over the feature" if share > 0.98 else "in a narrow strip" if share < 0.02 else f"over {100 * share:.0f} % of the feature"
    return f"up to {rest.max():.2f} mm of material is left {much}, most on {where} {place}"


def _say_gouge(sim, surf, k, g, record):
    p, i, back = surf.pts[k], int(record[k]), ""
    if i < 0:
        i, front = sim.turning_record(p - surf.normal[k] * min(g / 2, 0.05))
        if i is None:
            return f"the stock does not cover the part: {g:.2f} mm is missing at {_place(p)}"
        back = "" if front else " with the back edge of the insert (the slope is steeper than the insert's clearance)"
    op = sim.op_of[i]
    return f"cut {g:.2f} mm too deep at {_place(p)} (part frame) by operation {op['n']} ({op['name']}), record {i}{back}"
