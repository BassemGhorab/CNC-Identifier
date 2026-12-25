"""The whole chain. The Lead owns this file; each stage is one function call."""
import math
from pathlib import Path

from . import contracts as c

TINY, FLAT, CHORD = 0.02, 900.0, 0.002                      # mm: smallest and largest arc radius a control should see, and the
                                                            # deviation allowed when an arc is written as lines


def tidy(moves):
    """Exact geometry leaves arcs of a thousandth of a millimetre and arcs that are all but straight, with a centre metres
    away. A control takes neither, so they become lines."""
    out, at = [], None
    for m in moves:
        if m["rec"] == "arc" and at is not None:
            u, v = (0, 1) if m["axis"] == "z" else (2, 0)   # seen from the end of the axis: X to Y, or Z to X
            (cu, cv), p = (m["centre"][u], m["centre"][v]), m["p"]
            radius = math.hypot(at[u] - cu, at[v] - cv)
            if radius < TINY or radius > FLAT:
                start, end = math.atan2(at[v] - cv, at[u] - cu), math.atan2(p[v] - cv, p[u] - cu)
                turn = (end - start) % math.tau if m["ccw"] else -((start - end) % math.tau)
                n = 1 if radius < TINY else max(1, math.ceil(abs(turn) / math.sqrt(8 * CHORD / radius)))
                for k in range(1, n + 1):
                    q = [a + (b - a) * k / n for a, b in zip(at, p)]
                    if k < n:
                        q[u], q[v] = cu + radius * math.cos(start + turn * k / n), cv + radius * math.sin(start + turn * k / n)
                    q = [round(x, 4) + 0.0 for x in q]
                    if q != out[-1]["p"]:
                        out.append({"rec": "line", "p": q, "f": m["f"]})
                at = p
                continue
        out.append(m)
        at = m.get("p", None if m["rec"] == "cycle" else at)
    return out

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
    body, warnings = [], []
    for op in list(left):
        a = by_op[op["id"]]
        job = {"part": part, "features": features, "plan": {**plan, "operations": left}, "tools": tools, "solid": solid}
        try:
            moves = (turning if op["mode"] == "turn" else milling).make(op, a, by_t[a["t"]], job)
        except (ValueError, NotImplementedError) as e:
            moves = getattr(e, "moves", None)               # an incomplete but sound cut is better than none
            skipped.append({"op": op["id"], "reason": str(e), **({"partly": True} if moves else {})})
            if not moves:
                left = [o for o in left if o is not op]
                continue
        except Exception as e:                              # a fault of ours: lose this operation, never the whole part
            left = [o for o in left if o is not op]
            skipped.append({"op": op["id"], "reason": f"internal fault in {op['type']}: {type(e).__name__}: {e}"})
            continue
        warnings += job.get("warnings", [])
        head = {"rec": "op", "n": op["id"], "name": op["name"], "type": op["type"], "mode": op["mode"], "setup": op["setup"],
                "features": op["features"], "t": a["t"], "plane": op["plane"], "feed_unit": a["feed_unit"]}
        head.update({k: a[k] for k in ("rpm", "css", "max_rpm") if k in a})
        if a.get("info", {}).get("notes"):
            head["info"] = {"notes": a["info"]["notes"]}    # for the operator: in the report and beside the operation
        body += [head, *tidy(moves), {"rec": "end_op"}]
    records = [{"rec": "program", "contract": "cnci/1", "part": part["id"], "units": "mm", "stock": plan["stock"],
                "info": {"skipped": skipped, "warnings": warnings}}]
    records += [{"rec": "setup", "id": s["id"], "setup_from_part": s["setup_from_part"], "spindle": "main",
                 "holding_z": s["holding"]["z"]} for s in plan["setups"]]
    records += [{"rec": "tool", **t} for t in tools["tools"]]
    return c.check_records(records + body)


ROUNDS = 3                                                  # how often the Planner may look for another way


def attempt(stp, axis, material, tap, say=lambda text: None, first=None):
    """Every stage in memory, for one orientation.

    When an operation gets no tool or no toolpath, the Planner is told and plans again another way; the round that loses
    the least is kept and verified. With the result of the `first` orientation: None when this one cannot do better.
    """
    from . import features as features_stage
    from . import geometry, planning, tooling, verify
    solid = geometry.load(stp, axis=axis)
    part = c.check("part", solid.data)
    feats = c.check("features", features_stage.recognise(solid))
    if first and not planning.worth_trying(first, part, feats):
        say("what is left cannot be reached that way either")
        return None

    def round_of(avoid):
        plan = c.check("plan", planning.make_plan(part, feats, material=material, tap=tap, avoid=avoid))
        tools = c.check("tools", tooling.select(solid, feats, plan))
        c.check_chain(part, feats, plan, tools)
        records = toolpath(part, feats, plan, tools, solid)
        new = planning.failures(plan, tools, records[0].get("info", {}).get("skipped", []))
        return new, {"part": part, "features": feats, "plan": plan, "tools": tools, "cnci": records}

    def judged(r):
        return {**r, "verify": c.check("verify", verify.run(solid, feats, r["cnci"]))}

    avoid, best = [], None
    for k in range(ROUNDS):
        say(f"planning and cutting paths, round {k + 1}")
        try:
            new, r = round_of(avoid)
        except Exception:                                   # a refusal or a fault of ours: the same here
            if best is None:
                raise
            break                                           # no further way; an earlier round stands
        lost = len(new) + 3 * len(r["plan"]["not_planned"])  # a feature given up loses all its operations, not one
        if best is None or lost < best[0]:
            best = lost, r
        if not lost or all(e in avoid for e in new):
            break
        avoid = avoid + new
    say("simulating")
    result = judged(best[1])
    if not result["verify"]["passed"]:                      # what only the simulation could see gets another way too
        seen = planning.leftovers(result["plan"], result["verify"])
        if any(e not in avoid for e in seen):
            say("material is left: trying another way")
            try:
                other = judged(round_of(avoid + seen)[1])
            except Exception:
                return result
            result = max(result, other, key=_rank)          # the first one on a tie
    return result


def _rank(r):
    v = r["verify"]
    return v["passed"], v["safe"], -v["uncut"]["volume"]


def run(stp, out, material="aluminium", axis=None, force=False, tap=False, say=lambda text: None):
    """Convert one .stp file; writes every stage's file into `out` and returns them all in a dict.

    If the first orientation leaves material, the runner-up of the Geometry stage is tried too and the better result kept.
    G-code is written when the simulation passes. When it is safe (no gouge, no collision) but leaves material that no
    tool or stage could remove, the files are named _INCOMPLETE. Anything else gets no G-code unless `force` is set.
    `say` is told what is being done, since a part with many curved surfaces can take several minutes."""
    from . import geometry, output
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ident = Path(stp).stem                                  # geometry.load names the part after its file
    for old in [*(f for kind in ("", "_INCOMPLETE", "_FAILED") for f in out.glob(f"{ident}{kind}_OP*.NC")),
                out / f"{ident}.cnci", *(out / f"{k}.json" for k in c.schemas.FILES)]:
        old.unlink(missing_ok=True)                         # never leave G-code of an earlier run beside a failed one
    result, trouble = None, None
    try:
        result = attempt(stp, axis, material, tap, say)
    except Exception as e:
        if axis is not None:
            raise
        trouble = e
    if axis is None and not (result and result["verify"]["passed"]):
        first = (result["part"] if result else geometry.load(stp).data)["orientation"]
        other, second = None, first.get("runner_up")
        if second:
            say("not complete this way up: trying the second choice of the main axis")
            try:
                other = attempt(stp, ",".join(repr(float(x)) for x in second["axis_in_file"]), material, tap, say, first=result)
            except Exception:
                pass                                        # the first orientation stands
        if other and (result is None or _rank(other) > _rank(result)):
            why = "left material" if result else f"failed: {trouble}"
            other["part"]["orientation"].update(reason=f"second choice, because the first {why} ({first['reason']})",
                                                confidence=round(1 - first["confidence"], 3))
            result = other
    if result is None:
        raise trouble
    for name in c.schemas.FILES:
        c.save(out / f"{name}.json", c.check(name, result[name]))
    output.write_cnci(result["cnci"], out / f"{ident}.cnci")
    v = result["verify"]
    result["gcode"] = []
    if v["passed"] or v["safe"] or force:
        name = ident + ("" if v["passed"] else "_INCOMPLETE" if v["safe"] else "_FAILED")
        result["gcode"] = output.write_gcode(result["cnci"], out / f"{name}.NC")
    return result
