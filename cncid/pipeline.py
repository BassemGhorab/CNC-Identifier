"""The whole chain. The Lead owns this file; each stage is one function call."""
from pathlib import Path

from . import contracts as c

TURN_OPS = {"face_turn", "od_rough", "od_finish", "od_groove", "od_thread", "id_rough", "id_finish", "id_groove",
            "id_thread", "cutoff"}


def toolpath(part, features, plan, tools):
    """Assemble the neutral toolpath: headers here, the moves of each operation from the Turning or Milling stage."""
    from .toolpath import milling, turning
    records = [{"rec": "program", "contract": "cnci/1", "part": part["id"], "units": "mm", "stock": plan["stock"]}]
    records += [{"rec": "setup", "id": s["id"], "setup_from_part": s["setup_from_part"], "spindle": "main",
                 "holding_z": s["holding"]["z"]} for s in plan["setups"]]
    records += [{"rec": "tool", **t} for t in tools["tools"]]
    by_op = {a["op"]: a for a in tools["assignments"]}
    by_t = {t["t"]: t for t in tools["tools"]}
    job = {"part": part, "features": features, "plan": plan, "tools": tools}
    for op in plan["operations"]:
        a = by_op.get(op["id"])
        if a is None:
            continue                                        # refused by Tooling, which says why
        maker = turning if op["mode"] == "turn" else milling
        moves = maker.make(op, a, by_t[a["t"]], job)
        head = {"rec": "op", "n": op["id"], "name": op["name"], "type": op["type"], "mode": op["mode"], "setup": op["setup"],
                "features": op["features"], "t": a["t"], "plane": op["plane"], "feed_unit": a["feed_unit"]}
        head.update({k: a[k] for k in ("rpm", "css", "max_rpm") if k in a})
        records += [head, *moves, {"rec": "end_op"}]
    return c.check_records(records)


def run(stp, out, material="aluminium", axis=None, force=False):
    """Convert one .stp file; writes every stage's file into `out` and returns them all in a dict.

    A toolpath that fails its check gets no G-code unless `force` is set."""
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

    solid = geometry.load(stp, axis=axis)
    for old in [*out.glob(f"{solid.data['id']}_OP*.NC"), out / f"{solid.data['id']}.cnci",
                *(out / f"{k}.json" for k in c.schemas.FILES)]:
        old.unlink(missing_ok=True)                         # never leave G-code of an earlier run beside a failed one
    part = keep("part", solid.data)
    feats = keep("features", features_stage.recognise(solid))
    plan = keep("plan", planning.make_plan(part, feats, material=material))
    tools = keep("tools", tooling.select(part, feats, plan))
    records = result["cnci"] = toolpath(part, feats, plan, tools)
    output.write_cnci(records, out / f"{part['id']}.cnci")
    keep("verify", verify.run(solid, feats, records))
    result["gcode"] = []
    if result["verify"]["passed"] or force:
        result["gcode"] = output.write_gcode(records, out / f"{part['id']}.NC")
    return result
