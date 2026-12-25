"""Planner stage. Entry point: make_plan(part, features, material='aluminium', tap=False, avoid=()) -> plan.json
Second ways: failures() and leftovers() turn what went wrong with a plan into `avoid` for the next one: the other side, the other
end first, halves from both ends, milling instead of drilling.

turning.py  round parts: setups, stock and grip from the half-section; bores
milling.py  parts from plate or block: outside, stock and vice
live.py     holes, pockets, areas, flats, T-slots and chamfers in any plane, for both
stock.yaml  standard sizes, allowances and clearances

What an operation carries in `info`:
  drill          pilot: true before a bore_mill; point: angle of the cone drawn at the end of the hole
  drill, pocket_*  half: true when the other half is cut from the far end
  any            long: true asks for the tool whose holder stays highest, narrow: true for the slimmest one, after the first ran into something;
                 on od/id_finish narrow asks for the next smaller nose
  surface_finish, waterline_finish   faces: only these faces of the feature; gap, as for area_*
  any hole op    at: [[x, y, z], ...] in the PART frame where it is not the feature's own: a turned bore, a countersink at the far end,
                 those copies of a row of holes that belong to this setup
  area_*         limit: [xmin, ymin, xmax, ymax] in the PLANE frame; gap: the narrowest gap that the cutter
                 has to pass, between bosses or between the shoulders beside a flat; floor_r: 0 asks for a square end mill
  bore_mill      floor_r: radius between wall and floor of a blind bore, for a bull-nose cutter; drilled, mouth: the hole is drilled to that
                 diameter already, from the height `mouth`, and only the cone at its bottom is taken out
  t_slot_mill    part: "head", head_height, neck_width, head_width
  t_slot_mill    groove: true, hole_dia: a groove from `top` to `bottom` in a hole that narrow, `dia` is the groove's
  dovetail_mill  angle, height, limit; width (at the mouth) and floor_width of a groove. A straight cutter was there before it
  tap            pitch, thread_dia
  od_rough/finish  hand: "left" for a shoulder that only an insert feeding away from the chuck can reach
  od/id_groove   recess: true, width, depth, when it clears a recess between larger diameters; `features` are all that lie in it
  od/id_groove   reach: how deep the insert must reach, where a shoulder rises right beside the groove
  chamfer_mill   countersinks only, which also have `dia`: angle (included), hole_dia
surface_finish and waterline_finish span the heights top..bottom of their free-form surface; for a rounded edge `bottom` leaves room
for the ball below the rounding.
"""
import numpy as np

from .. import contracts as c
from . import milling, turning
from .common import EPS, FAULTS, Failures, end_of, tool_way

__all__ = ["classify", "failures", "leftovers", "make_plan", "worth_trying"]


def _turnable(f, length):
    if f["type"] in c.schemas.TURNED or end_of(f, length):
        return True
    on_axis = f.get("on_axis") or abs(f.get("dir", [0, 0, 0])[2]) > 0.999 and all(
        abs(p[0]) < EPS and abs(p[1]) < EPS for p in f.get("at", [[1, 1, 1]]))
    return f["type"] == "hole" and bool(on_axis)


def classify(part, features):
    """(process, reason): turning, milling or mill_turn, from the round outside and what does not turn about Z."""
    fs, length = features["features"], -part["envelope"]["min"][2]
    if part["envelope"]["kind"] != "cylinder" and not any(f["type"] in ("od_step", "od_taper") for f in fs):
        return "milling", "The outside is not round, so nothing calls for a lathe."
    other = sorted({f["type"].replace("_", " ") for f in fs if not _turnable(f, length)})
    if other:
        return "mill_turn", f"The outside is turned about Z, but these features are not: {', '.join(other)}."
    return "turning", "Every feature turns about the Z axis."


def _for_milling(features, length):
    """Turned features in the words of milled ones. What a mill cannot make keeps its type and is refused by name."""
    out = []
    steps = [f for f in features["features"] if f["type"] == "od_step" and "dia" in f and "z" in f]
    for f in features["features"]:
        if f["type"] == "face" and "z" in f:
            up = f.get("side", "front" if abs(f["z"][0]) < EPS else "back") == "front"
            f = {**f, "type": "flat_face", "normal": [0, 0, 1 if up else -1], "at": [[0, 0, f["z"][0]]]}
        elif f in steps:
            up = not any(g["dia"] > f["dia"] and g["z"][0] > f["z"][0] for g in steps)     # nothing wider stands in front of it
            f = {**f, "type": "boss", "dir": [0, 0, -1 if up else 1], "at": [[0, 0, f["z"][0 if up else 1]]], "depth": abs(f["z"][0] - f["z"][1])}
        elif f["type"] == "bore" and "dia" in f and "z" in f:
            up = f.get("through") or f["z"][0] > -length / 2
            f = {**f, "type": "hole", "on_axis": True, "dir": [0, 0, -1 if up else 1], "at": [[0, 0, f["z"][0 if up else 1]]],
                 "depth": abs(f["z"][0] - f["z"][1])}
        out.append(f)
    return {**features, "features": out}


def failures(plan, tools, skipped=()):
    """What later stages could not do with a plan, for make_plan(avoid=...). `skipped`: info.skipped of the program record.

    Entries of all rounds belong together: pass the old ones along with the new ones."""
    return _entries(plan, {r["op"]: r["reason"] for r in [*tools["refused"], *skipped] if "nothing it can remove" not in r["reason"]})


def leftovers(plan, verify):
    """What the simulation found wrong although no stage said so, as entries for make_plan(avoid=...).

    Corners that only keep a tool's radius are left out: another way would leave them too."""
    lost = {}
    for f in verify["features"]:
        note = f.get("note", "")
        if not f["passed"] and "smaller nose" in note:          # a turned corner: only the finishing insert is to blame
            lost.update({o["id"]: f"{f['id']}: {note}" for o in plan["operations"] if f["id"] in o["features"] and o["type"] in ("od_finish", "id_finish")})
        elif not f["passed"] and "corner left with" not in note:
            lost.update({o["id"]: f"{f['id']}: {f.get('note', 'not as drawn')}" for o in plan["operations"] if f["id"] in o["features"]})
    lost.update({c["op"]: c["info"].get("note", c["kind"]) for c in verify["collisions"]})
    return _entries(plan, lost)


def _ways(part, features, plan):
    """{face: from where its operations come, as directions in the file}: turned about an axis, a hole along a line, all else from one side."""
    out, to_file = {}, np.array(part["file_from_part"])[:, :3]
    faces, setups = {f["id"]: f["faces"] for f in features["features"]}, {s["id"]: s for s in plan["setups"]}
    for o in plan["operations"]:
        d = to_file @ (tool_way(o, setups[o["setup"]]) or [0, 0, 1])
        line = o["mode"] == "turn" or o["type"] in ("drill", "bore_mill", "tap")
        if line and d[np.argmax(np.abs(d) > 0.05)] < 0:         # no matter from which end
            d = -d
        way = "turn" if o["mode"] == "turn" else "line" if line else "side", *(int(v) for v in np.rint(20 * d))
        for face in (face for i in o["features"] for face in faces.get(i, [])):
            out.setdefault(face, set()).add(way)
    return out


def worth_trying(result, part, features):
    """Can the part on another main axis do better than this result of the first one? `part`, `features`: on the other axis.

    Only if something that was lost is cut in another way there: from another side, or milled instead of turned."""
    if not result["verify"]["safe"]:
        return True
    try:
        plan = make_plan(part, features)
    except ValueError:
        return False
    faces, before, after = {f["id"]: f["faces"] for f in result["features"]["features"]}, _ways(result["part"], result["features"], result["plan"]), _ways(
        part, features, plan)
    lost = [faces[f["id"]] for f in result["verify"]["features"] if not f["passed"]]
    return not lost or any(after.get(face, set()) - before.get(face, set()) for own in lost for face in own)


def _stuck(plan, avoid, gaps=()):
    """Would every feature that was lost before be tried again in the very same way? `gaps`: widths of the passes added for what was left."""
    key = lambda e: (e["type"], tuple(sorted(e["features"])), e.get("front"), repr((e.get("dir"), e.get("range"))), repr(sorted((e.get("info") or {}).items())))      # noqa: E731
    tried, again = {key(e) for e in avoid}, _entries(plan, {o["id"]: "" for o in plan["operations"]})
    same = {i for e in again if key(e) in tried for i in e["features"]}
    fresh = any(e["type"].startswith("area_") and (e["info"].get("gap") in gaps) and key(e) not in tried for e in again)
    return not fresh and {i for e in avoid for i in e["features"]} <= same


def _entries(plan, lost):
    front = {s["id"]: s["setup_from_part"][2][2] > 0 for s in plan["setups"]}
    way = {s["id"]: s for s in plan["setups"]}
    return [{"type": o["type"], "features": o["features"], "front": front[o["setup"]], "info": o.get("info", {}), "reason": lost[o["id"]],
             "range": o.get("z_range") or [o.get("top"), o.get("bottom")],
             **({} if o["mode"] == "turn" else {"dir": tool_way(o, way[o["setup"]])})}
            for o in plan["operations"] if o["id"] in lost]


def _netted(plan, part, features, tap, failed):
    """A plan; if one feature makes it throw, the plan of all the others, with that one as not planned."""
    try:
        return plan(part, features, tap, failed)
    except FAULTS as why:
        for f in sorted(features["features"], key=lambda f: f["type"] in ("outer_profile", "face", "flat_face", "od_step", "bore")):
            profile = {k: [s if s.get("feature") != f["id"] else {**s, "feature": None} for s in run] for k, run in features.get("turned_profile", {}).items()}
            fewer = {**features, "features": [g for g in features["features"] if g is not f], **({"turned_profile": profile} if profile else {})}
            try:
                body = plan(part, fewer, tap, failed)
            except FAULTS:
                continue
            body["not_planned"] = [*body["not_planned"], {"feature": f["id"], "reason": f"No plan can be made for it, internal fault: {type(why).__name__}: {why}"}]
            return body
        raise


def make_plan(part, features, material="aluminium", tap=False, avoid=()):
    """avoid: what failed in earlier rounds, from failures(); such operations are replaced by another way if there is one.
    If there is none for any of them, that is a ValueError: the earlier plan stands."""
    failed = Failures(avoid)
    c.check("part", part), c.check("features", features)
    process, reason = classify(part, features)
    body, trouble = None, "it is not known"
    make = {"turning": turning.plan, "milling": milling.plan}
    if process != "milling" and features.get("turned_profile", {}).get("outer"):
        try:
            body = _netted(make["turning"], part, features, tap, failed)
        except FAULTS as why:                                   # a half-section that does not hang together: never a crash
            trouble = f"it does not hang together ({type(why).__name__}: {why})"
    if body is None:
        if process != "milling":
            process, reason = "milling", f"The outside is round, but its half-section cannot be used: {trouble}. So it is milled instead of turned."
            features = _for_milling(features, -part["envelope"]["min"][2])
        try:
            body = _netted(make["milling"], part, features, tap, failed)
        except FAULTS as why:
            raise ValueError(f"no plan can be made for {part['id']}: its description does not hang together ({type(why).__name__}: {why})") from why
    failed.other_tools(body)
    notes = [f"The material is {material}; the .stp file does not say.", *body.pop("notes")]
    tapped = {i for o in body["operations"] if o["type"] == "tap" for i in o["features"]}
    hints = {f["id"]: f"{f['id']} matches {f['thread_hint']}" for f in features["features"] if f.get("thread_hint")}
    if hints.keys() - tapped:
        notes.append("Threads are not in the .stp file; these holes are only drilled: "
                     f"{'; '.join(h for i, h in hints.items() if i not in tapped)}.")
    if tapped:
        notes.append(f"Tapped on request, going by the size of the hole alone: {'; '.join(h for i, h in hints.items() if i in tapped)}.")
    if features["unrecognised"]:
        notes.append(f"{len(features['unrecognised'])} faces were not recognised; no operation is planned for them.")
    if not body["operations"]:
        raise ValueError(f"no operation can be planned for {part['id']}: "
                         + "; ".join(f"{n['feature']}: {n['reason']}" for n in body["not_planned"]))
    plan = c.check("plan", {"contract": "plan/1", "part": part["id"], "process": process, "reason": reason,
                            "material": material, **body, "assumptions": notes})
    c.check_chain(part, features, plan)
    if avoid and _stuck(plan, avoid, set(failed.left.values())):
        raise ValueError(f"there is no other way to cut {part['id']} than those that failed")
    return plan
