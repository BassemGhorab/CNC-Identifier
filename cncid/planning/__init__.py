"""Planner stage. Entry point: make_plan(part, features, material='aluminium') -> plan.json"""
from .. import contracts as c
from . import milling, turning
from .common import EPS, end_of

__all__ = ["classify", "make_plan"]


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


def make_plan(part, features, material="aluminium", tap=False):
    c.check("part", part), c.check("features", features)
    process, reason = classify(part, features)
    body = (milling if process == "milling" else turning).plan(part, features)
    notes = [f"The material is {material}; the .stp file does not say.", *body.pop("notes")]
    hints = [f"{f['id']} matches {f['thread_hint']}" for f in features["features"] if f.get("thread_hint")]
    if hints:
        notes.append(f"Threads are not in the .stp file and are not cut, only drilled: {'; '.join(hints)}.")
    if features["unrecognised"]:
        notes.append(f"{len(features['unrecognised'])} faces were not recognised; no operation is planned for them.")
    if not body["operations"]:
        raise ValueError(f"no operation can be planned for {part['id']}: "
                         + "; ".join(f"{n['feature']}: {n['reason']}" for n in body["not_planned"]))
    plan = c.check("plan", {"contract": "plan/1", "part": part["id"], "process": process, "reason": reason,
                            "material": material, **body, "assumptions": notes})
    c.check_chain(part, features, plan)
    return plan
