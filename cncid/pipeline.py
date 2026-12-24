"""The whole chain. The Lead owns this file; each stage is one function call."""
from pathlib import Path

from . import contracts as c

def toolpath(part, features, plan, tools, solid=None):
    """Assemble the neutral toolpath: headers here, the moves of each operation from the Turning or Milling stage.

    An operation that has no tool or cannot be cut is left out and named in the program record's info.skipped. The
    operations after it see a plan without it, so that they do not count on material that is still there.
    """
    from .toolpath import milling, turning
    by_op = {a["op"]: a for a in tools["assignments"]}
    by_t = {t["t"]: t for t in tools["tools"]}
    left = [o for o in plan["operations"] if o["id"] in by_op]
    skipped = [{"op": r["op"], "reason": r["reason"]} for r in tools.get("refused", [])]
    body = []
    for op in list(left):
        a = by_op[op["id"]]
        job = {"part": part, "features": features, "plan": {**plan, "operations": left}, "tools": tools, "solid": solid}
        try:
            moves = (turning if op["mode"] == "turn" else milling).make(op, a, by_t[a["t"]], job)
        except (ValueError, NotImplementedError) as e:
            left = [o for o in left if o is not op]
            skipped.append({"op": op["id"], "reason": str(e)})
            continue
        head = {"rec": "op", "n": op["id"], "name": op["name"], "type": op["type"], "mode": op["mode"], "setup": op["setup"],
                "features": op["features"], "t": a["t"], "plane": op["plane"], "feed_unit": a["feed_unit"]}
        head.update({k: a[k] for k in ("rpm", "css", "max_rpm") if k in a})
        body += [head, *moves, {"rec": "end_op"}]
    records = [{"rec": "program", "contract": "cnci/1", "part": part["id"], "units": "mm", "stock": plan["stock"],
                **({"info": {"skipped": skipped}} if skipped else {})}]
    records += [{"rec": "setup", "id": s["id"], "setup_from_part": s["setup_from_part"], "spindle": "main",
                 "holding_z": s["holding"]["z"]} for s in plan["setups"]]
    records += [{"rec": "tool", **t} for t in tools["tools"]]
    return c.check_records(records + body)


def run(stp, out, material="aluminium", axis=None, force=False, tap=False):
    """Convert one .stp file; writes every stage's file into `out` and returns them all in a dict.

    G-code is written when the simulation passes. When it is safe (no gouge, no collision) but leaves material that no
    tool or stage could remove, the files are named _INCOMPLETE. Anything else gets no G-code unless `force` is set."""
    from . import features as features_stage
    from . import geometry, output, planning, tooling, verify
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result = {}

    def keep(name, data):
        c.check(name, data)
        c.save(out / f"{name}.json", data)
        result[name] = data
        c.check_chain(*(result.get(k) for k in ("part", "features", "plan", "tools")))
        return data

    ident = Path(stp).stem                                  # geometry.load names the part after its file
    for old in [*(f for kind in ("", "_INCOMPLETE", "_FAILED") for f in out.glob(f"{ident}{kind}_OP*.NC")),
                out / f"{ident}.cnci", *(out / f"{k}.json" for k in c.schemas.FILES)]:
        old.unlink(missing_ok=True)                         # never leave G-code of an earlier run beside a failed one
    solid = geometry.load(stp, axis=axis)
    part = keep("part", solid.data)
    feats = keep("features", features_stage.recognise(solid))
    plan = keep("plan", planning.make_plan(part, feats, material=material, tap=tap))
    tools = keep("tools", tooling.select(part, feats, plan))
    records = result["cnci"] = toolpath(part, feats, plan, tools, solid)
    output.write_cnci(records, out / f"{part['id']}.cnci")
    keep("verify", verify.run(solid, feats, records))
    result["gcode"] = []
    v = result["verify"]
    if v["passed"] or v["safe"] or force:
        name = part["id"] + ("" if v["passed"] else "_INCOMPLETE" if v["safe"] else "_FAILED")
        result["gcode"] = output.write_gcode(records, out / f"{name}.NC")
    return result
