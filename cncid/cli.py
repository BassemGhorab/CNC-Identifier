"""python -m cncid part.stp [-o out]"""
import argparse
import sys
import traceback
from pathlib import Path

from . import pipeline


def _size(f):
    d = f"D{f['dia']:g}" if "dia" in f else " x ".join(f"{v:g}" for v in f["size"]) if "size" in f else ""
    if "cbore_dia" in f:
        d += f", counterbore D{f['cbore_dia']:g} x {f['cbore_depth']:g}"
    if "width" in f:
        d += f" width {f['width']:g}"
    if "depth" in f:
        d += f" depth {f['depth']:g}"
    return d.strip()


def report(r):
    """The plain-text summary: what was found, assumed, and not done."""
    part, feats, plan, tools, ver = (r[k] for k in ("part", "features", "plan", "tools", "verify"))
    o, e = part["orientation"], part["envelope"]
    size = f"D{2 * e['radius']:g} x {e['max'][2] - e['min'][2]:g}" if "radius" in e else " x ".join(f"{b - a:g}" for a, b in zip(e["min"], e["max"]))
    lines = [f"PART      {part['id']}  {size} mm", f"AXIS      {o['reason']} (confidence {o['confidence']:.0%})",
             f"PROCESS   {plan['process'].upper()}: {plan['reason']}", "", "FEATURES"]
    lines += [f"  {f['id']:4} {f.get('count', 1)} x {f['type']:14} {_size(f)}{'  [' + f['thread_hint'] + ']' if 'thread_hint' in f else ''}" for f in feats["features"]]
    if feats["unrecognised"]:
        lines.append(f"  NOT RECOGNISED: faces {', '.join(feats['unrecognised'])}")
    by_op, by_t = {a["op"]: a for a in tools["assignments"]}, {t["t"]: t for t in tools["tools"]}
    lines += ["", "OPERATIONS"]
    for op in plan["operations"]:
        a = by_op.get(op["id"])
        what = f"T{a['t']} {by_t[a['t']]['name']}" if a else "NO TOOL"
        lines.append(f"  {op['id']:3} setup {op['setup']}  {op['type']:15} {what:28} {' '.join(op['features'])}")
        lines += [f"      note: {n}" for n in (a or {}).get("info", {}).get("notes", [])]
    lines += [f"  NOT PLANNED {n['feature']}: {n['reason']}" for n in plan["not_planned"]]
    lines += [f"  {'NOT NEEDED' if 'finds nothing it can remove' in n['reason'] else 'PARTLY CUT' if n.get('partly') else 'NOT CUT'} op {n['op']}: {n['reason']}" for n in r["cnci"][0].get("info", {}).get("skipped", [])]
    lines += ["", "ASSUMED (not in the .stp)", *(f"  {a}" for a in plan["assumptions"])]
    lines += ["", f"SIMULATION {'PASSED' if ver['passed'] else 'FAILED'}: uncut up to {ver['uncut']['max']:.3f} mm, gouge up to "
              f"{ver['gouge']['max']:.3f} mm, {len(ver['collisions'])} collisions (tolerance {ver['tolerance']} mm)"]
    lines += [f"  sharp inner corner of {k['feature']} at Z{k['at'][2]:g}: the tool leaves R{k['radius']:g} there" for k in ver.get("corners", [])]
    lines += [f"  op {x['op']}: {x['kind']} at {x['at']}" for x in ver["collisions"][:10]]
    lines += [f"  {f['id']}: {f.get('note', 'failed')}" for f in ver["features"] if not f["passed"]]
    lines += [f"  warning: {w}" for d in (part, feats, r["cnci"][0].get("info", {}), ver) for w in d.get("warnings", [])]
    if not r["gcode"]:
        lines += ["", "NO G-CODE WRITTEN: the simulation failed (--force writes it anyway)"]
    else:
        if not ver["passed"]:
            lines += ["", "INCOMPLETE: the programs are free of gouges and collisions but leave the material listed above." if ver["safe"]
                      else "FORCED: the simulation failed. Do not run these programs."]
        lines += ["", *(f"WROTE     {p}" for p in r["gcode"])]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="cncid", description="Cutting coordinates from a .stp file.")
    p.add_argument("stp", type=Path)
    p.add_argument("-o", "--out", type=Path, help="output folder (default: out/<name of the .stp>)")
    p.add_argument("--material", default="aluminium")
    p.add_argument("--axis", help="override the main axis, in the file's coordinates: X, -Z, or 0,1,1")
    p.add_argument("--tap", action="store_true", help="also cut the threads that a hole's diameter suggests")
    p.add_argument("--force", action="store_true", help="write G-code even if the simulation fails")
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--axis" in argv[:-1]:                               # argparse would take the -Z of "--axis -Z" for an option
        i = argv.index("--axis")
        argv[i:i + 2] = [f"--axis={argv[i + 1]}"]
    a = p.parse_args(argv)
    try:
        result = pipeline.run(a.stp, a.out or Path("out") / a.stp.stem, material=a.material, axis=a.axis, force=a.force, tap=a.tap,
                              say=lambda text: print(f"... {text}", file=sys.stderr, flush=True))
    except (ValueError, NotImplementedError, OSError) as e:
        print(f"{a.stp.name} could not be processed: {e}", file=sys.stderr)
        return 1
    except Exception as e:                                  # a fault in the program: say so, and keep what is needed to find it
        log = (a.out or Path("out") / a.stp.stem) / "fault.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(traceback.format_exc(), encoding="utf-8")
        print(f"{a.stp.name} could not be processed, internal fault: {type(e).__name__}: {e} (details in {log})", file=sys.stderr)
        return 1
    text = report(result)
    ((a.out or Path("out") / a.stp.stem) / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["verify"]["passed"] else 2 if result["verify"]["safe"] else 1


if __name__ == "__main__":
    sys.exit(main())
