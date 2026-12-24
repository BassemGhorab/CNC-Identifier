"""Tooling stage. Entry point: select(part, features, plan) -> tools.json

1. limits.py lists, per operation, the hard limits and a score for how well a tool suits (stiffness, mostly).
2. Tools within the limits and close to the best score are acceptable; of these the plan gets as few as possible.
3. speeds.py gives the cutting data."""
from .. import contracts as c
from . import catalogue, limits, speeds

__all__ = ["select"]

# what must have been cut before: such an operation is refused with the one it relies on
NEEDS = {"od_finish": ["od_rough"], "id_rough": ["drill"], "id_finish": ["drill", "id_rough"], "contour_finish": ["contour_rough"],
         "pocket_finish": ["pocket_rough"], "area_finish": ["area_rough"], "surface_finish": ["area_rough"], "waterline_finish": ["area_rough"],
         "t_slot_mill": ["slot_mill", "area_rough"], "ream": ["drill"], "tap": ["drill"], "id_groove": ["id_rough", "drill"], "id_thread": ["id_rough", "drill"]}
WOBBLY = 15                 # x diameter: how far a tool that was asked to be long sticks out at most, if there is a choice
CLOSE = 0.5                 # a tool this close to the best score may be used if that saves a tool


def _judge(job, tools):
    """(tools within the limits as {id: score}, None) or (None, refusal)"""
    if job.refuse:
        return None, {"reason": job.refuse}
    good, bad = {}, []
    for t in tools:
        failed = [f for f in job.failures(t) if f]
        if failed:
            bad.append((sum(miss for miss, _ in failed), -job.score(t), t["catalogue"], failed))
        else:
            good[t["catalogue"]] = job.score(t)
    if good:
        return good, None
    if not bad:
        return None, {"reason": f"The catalogue has no {job.wanted} for this."}
    closest = min(bad)
    why = " and ".join(text for _, text in closest[3])
    return None, {"reason": f"No standard {job.wanted} fits: the closest, {closest[2]}, {why}.{job.advice}", "closest": closest[2]}


def _share(scores):
    """{op: tool id}: the tool that serves most operations first, until every operation has one."""
    left = {op: {k: s / max(good.values()) for k, s in good.items() if s >= CLOSE * max(good.values())} for op, good in scores.items()}
    chosen = {}
    while left:
        value = {}
        for good in left.values():
            for k, s in good.items():
                n, total = value.get(k, (0, 0))
                value[k] = (n + 1, total + s)
        best = min(value, key=lambda k: (-value[k][0], -round(value[k][1], 6), k))
        chosen.update({op: best for op, good in left.items() if best in good})
        left = {op: good for op, good in left.items() if best not in good}
    return chosen


def _longest(tools, first):
    """A tool whose holder sits (nearly) as high above the tip as any, and is slim; None if that is no better than the first choice."""
    if "stickout" not in first:
        return None
    better = [t for t in tools if t["stickout"] > first["stickout"] + 0.1 or t["stickout"] > first["stickout"] - 0.1 and t["holder_dia"] < first["holder_dia"]] \
        if "holder_dia" in first else [t for t in tools if t["stickout"] > first["stickout"] + 0.1]
    usual = [t for t in better if t["stickout"] <= WOBBLY * t.get("dia", 1e9)]                  # thinner ones only if nothing else is left
    top = 0.9 * max((t["stickout"] for t in usual or better), default=0)                          # of the longest ones the slimmest
    return min((t for t in usual or better if t["stickout"] >= top), key=lambda t: (t.get("holder_dia", 0), -t["stickout"], t["catalogue"]), default=None)


def select(part, features, plan, max_turn_rpm=None, max_mill_rpm=None):
    real, part = getattr(part, "faces", None), getattr(part, "data", part)      # a Part gives the true outline of its faces
    c.check("plan", plan)
    material, data = speeds.material(plan["material"])
    top = catalogue.cutting_data()["limits"]
    speed = speeds.Speeds(material, data, max_turn_rpm or top["turn_rpm"], max_mill_rpm or top["mill_rpm"])
    jobs, scores, refused, by_id = {}, {}, {}, {t["catalogue"]: t for t in [*catalogue.tools(), *catalogue.slim()]}

    def refuse(op, refusal):
        scores.pop(op["id"], None)
        refused[op["id"]] = {"op": op["id"], "features": op["features"], **refusal}

    def follow():
        """Refuse what relies on a refused operation."""
        for op in plan["operations"]:
            missing = [p["id"] for p in plan["operations"] if p["id"] in refused and p["id"] < op["id"] and p["type"] in NEEDS.get(op["type"], ())
                       and p["setup"] == op["setup"] and set(p["features"]) & set(op["features"])]
            if op["id"] in scores and missing:
                refuse(op, {"reason": f"It follows operation {missing[0]}, which has no tool, so the material would still be there."})
    for op in plan["operations"]:
        job = jobs[op["id"]] = limits.Job(part, features, plan, op, material)
        fit = [t for t in catalogue.tools() if t["kind"] in job.kinds and job.suits(t)]
        good, refusal = _judge(job, fit)
        if refusal:                                         # the same again in slim holders, then with less asked of the walls
            good, _ = _judge(job, [t for t in catalogue.slim() if t["kind"] in job.kinds and job.suits(t)])
        if not good and job.relax():
            good, second = _judge(job, fit)
            refusal = second and refusal
        if not good and job.advice and job.advice not in refusal["reason"]:
            refusal["reason"] += job.advice
        if good:
            scores[op["id"]] = good
        else:
            refuse(op, refusal)
    follow()
    first = _share(scores)
    for op in plan["operations"]:
        if op.get("info", {}).get("long") and op["id"] in scores:
            job = jobs[op["id"]]
            slim, _ = _judge(job, [t for t in catalogue.slim() if t["kind"] in job.kinds and job.suits(t)])
            longest = _longest([by_id[k] for k in {**scores[op["id"]], **(slim or {})}], by_id[first[op["id"]]])
            if longest:
                scores[op["id"]] = {longest["catalogue"]: 1.0}
            else:
                refuse(op, {"reason": "No standard tool that fits this operation keeps its holder further from the part than "
                                      f"{first[op['id']]}, and that one runs into it.", "closest": first[op["id"]]})
    follow()
    chosen = _share(scores)

    numbers, tools, assignments = {}, [], []
    for op in plan["operations"]:
        if op["id"] not in chosen:
            continue
        cid, job = chosen[op["id"]], jobs[op["id"]]
        entry, first = by_id[cid], cid not in numbers
        if first:
            numbers[cid] = len(tools) + 1
            fields = {k: v for k, v in entry.items() if k != "info"}
            if job.pitch:
                fields["pitch"] = job.pitch
            info = {k: v for k, v in entry["info"].items() if k in ("reach", "standard", "holder", "overhang", "tap_drill")}
            name = entry["name"].format(use="FINISH" if op["type"].endswith("finish") else "ROUGH")
            if any(t["name"] == name for t in tools):
                name += f"_R{entry['nose_r']:g}" if "nose_r" in entry else f"_{len(tools) + 1}"
            tools.append({"t": numbers[cid], **fields, "name": name, **({"info": info} if info else {})})
        reason = job.reason(entry)
        if not first:
            reason += "; already in use, so no extra tool"
        if op.get("info", {}).get("long"):
            reason += "; the long version, to keep the holder clear of the part"
        elif first and cid != max(scores[op["id"]], key=scores[op["id"]].get):
            reason += "; not the stiffest that fits, but it also serves another operation"
        assignments.append({"op": op["id"], "t": numbers[cid], **speed.cut(job, entry), "reason": reason,
                            **({"info": job.info(entry)} if job.info(entry) else {})})
    out = {"contract": "tools/1", "part": plan["part"], "material": material, "tools": tools, "assignments": assignments,
           "refused": [refused[k] for k in sorted(refused)], "info": {"max_rpm": {"turn": speed.turn_rpm, "mill": speed.mill_rpm}}}
    c.check("tools", out)
    c.check_chain(plan=plan, tools=out)
    return out
