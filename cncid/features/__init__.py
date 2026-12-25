"""Stage 2, Features: the solid's faces, sorted into the features a machinist would name.

Order of the rules: holes, because a drill makes them on any part; then the turned half-section, if the outside is round;
then milled features. A face that no rule explains is listed as unrecognised, never forced into the nearest type.
"""
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_OUT

from .. import contracts as c
from . import graph, holes, safety, turned
from .milled import Milled

ORDER = ("od_step", "od_taper", "od_groove", "bore", "id_taper", "id_groove", "outer_profile", "step", "slot", "keyway", "t_slot", "dovetail", "pocket",
         "boss", "flat", "angled_face", "freeform_surface", "hole", "end", "od_chamfer", "od_fillet", "id_chamfer", "id_fillet", "chamfer", "fillet")


def _is_air(shape):
    """is_air(p) for a point outside the solid."""
    test = BRepClass3d_SolidClassifier(shape)

    def at(p):
        test.Perform(gp_Pnt(*map(float, p)), 1e-6)
        return test.State() == TopAbs_OUT
    return at


def _is_clear(shape):
    """is_clear(p, d): a tool can come along d to the point p, for nothing of the solid lies behind it."""
    ray = IntCurvesFace_ShapeIntersector()
    ray.Load(shape, 1e-6)

    def at(p, d):
        ray.Perform(gp_Lin(gp_Pnt(*map(float, p)), gp_Dir(*map(float, -d))), 1e-3, 1e6)
        return ray.NbPnt() == 0
    return at


def _rank(f):
    """Front face, main shapes, back face, then the small edge features; each kind from front to back."""
    kind = f["type"]
    if kind in ("face", "flat_face"):
        front = f.get("side") == "front"
        return (-1 if front else ORDER.index("end"), -(f.get("z") or f["at"][0][-1:])[0])
    return (ORDER.index(kind), -f["z"][0] if "z" in f else 0)


def recognise(part):
    """Part -> features.json (docs/CONTRACTS.md, section 4)."""
    faces = graph.build(part)
    round_part = part.data["envelope"]["kind"] == "cylinder"
    is_air, is_clear = _is_air(part.shape), _is_clear(part.shape)
    warnings, profile, outer = [], None, []
    inch = "INCH" in part.data.get("source", {}).get("unit", "")
    drilled = lambda left=(): safety.attempt("holes", warnings, [], holes.find, faces, round_part, is_air, is_clear, left, warnings, inch)
    found = drilled()
    used = {i: "hole" for f in found for i in f["faces"]}
    for exact in (True, False) if round_part else ():    # if the faces themselves give no sound half-section, the envelope may
        got = safety.attempt("turned", warnings, None, turned.find, faces, used, part.shape, is_air, exact)
        if got and len(safety.only_sound("turned", got[0], warnings)) == len(got[0]):
            made, profile, outer = got
            found += made
            used.update((i, f["type"]) for f in made for i in f["faces"])
            break
    milled = Milled(faces, used, round_part, part.data["envelope"], outer, is_air, is_clear, part.shape)
    milled.run()
    left = {f.id for f in milled.left}
    cut = drilled(left) if left else []
    milled.left = [f for f in milled.left if f.id in left - {i for g in cut for i in g["faces"]}]
    milled.guard(milled.rest)
    made, left, notes = milled.result()
    warnings += notes
    found = safety.one_owner(sorted(found + made + cut, key=_rank), warnings)

    ids = {id(f): f"F{i}" for i, f in enumerate(found, 1)}
    pieces = {f.id: f.ids for f in faces}
    number = {i: n for n, i in enumerate(x["id"] for x in part.data["faces"])}
    left = sorted((p for i in left for p in pieces[i]), key=number.get)
    out = []
    for f in found:
        g = {"id": ids[id(f)], **f, "faces": sorted({p for i in f["faces"] for p in pieces[i]}, key=number.get)}
        if "parent" in f:
            g["parent"] = ids.get(id(f["parent"]))
            if g["parent"] is None:                      # it was no sound feature
                del g["parent"]
        out.append(g)
    result = {"contract": "features/1", "part": part.data["id"], "features": out, "unrecognised": left}
    if profile:
        result["turned_profile"] = {k: [{**s, "feature": ids[id(s["feature"])]} if id(s["feature"]) in ids else {q: v for q, v in s.items() if q != "feature"} for s in v]
                                     for k, v in profile.items()}
    if left:
        warnings.insert(0, f"{len(left)} of {len(number)} faces are not recognised: {', '.join(result['unrecognised'])}")
    if warnings:
        result["warnings"] = warnings
    try:
        c.check("features", result)
        c.check_chain(part.data, result)
    except Exception as e:                               # the last resort: a part without features can still be shown and refused
        result = {"contract": "features/1", "part": part.data["id"], "features": [], "unrecognised": list(number),
                  "warnings": [safety.note("recognise", e), *warnings]}
        c.check("features", result)
    return result
