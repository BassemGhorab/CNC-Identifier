"""Stage 2, Features: the solid's faces, sorted into the features a machinist would name.

Order of the rules: holes, because a drill makes them on any part; then the turned half-section, if the outside is round;
then milled features. A face that no rule explains is listed as unrecognised, never forced into the nearest type.
"""
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_OUT

from .. import contracts as c
from . import graph, holes, turned
from .milled import Milled

ORDER = ("od_step", "od_taper", "od_groove", "bore", "id_taper", "id_groove", "outer_profile", "step", "slot", "keyway", "t_slot", "pocket",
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
    found = holes.find(faces, round_part, is_air, is_clear)
    used = {i: "hole" for f in found for i in f["faces"]}
    profile, warnings, outer = None, [], []
    if round_part:
        made, profile, outer = turned.find(faces, used, part.shape, is_air)
        found += made
        used.update((i, f["type"]) for f in made for i in f["faces"])
    milled = Milled(faces, used, round_part, part.data["envelope"], outer, is_air, is_clear, part.shape)
    milled.run()
    left = {f.id for f in milled.left}
    cut = holes.find(faces, round_part, is_air, is_clear, partial=left) if left else []
    milled.rest(left - {i for f in cut for i in f["faces"]})
    made, left, notes = milled.result()
    made += cut
    found = sorted(found + made, key=_rank)

    ids = {id(f): f"F{i}" for i, f in enumerate(found, 1)}
    pieces = {f.id: f.ids for f in faces}
    number = {i: n for n, i in enumerate(x["id"] for x in part.data["faces"])}
    left = sorted((p for i in left for p in pieces[i]), key=number.get)
    out = []
    for f in found:
        g = {"id": ids[id(f)], **f, "faces": sorted({p for i in f["faces"] for p in pieces[i]}, key=number.get)}
        if "parent" in f:
            g["parent"] = ids[id(f["parent"])]
        out.append(g)
    result = {"contract": "features/1", "part": part.data["id"], "features": out, "unrecognised": left}
    if profile:
        result["turned_profile"] = {k: [{**s, "feature": ids[id(s["feature"])]} for s in v] for k, v in profile.items()}
    if left:
        warnings.append(f"{len(left)} of {len(number)} faces are not recognised: {', '.join(result['unrecognised'])}")
    warnings += notes
    if warnings:
        result["warnings"] = warnings
    c.check("features", result)
    c.check_chain(part.data, result)
    return result
