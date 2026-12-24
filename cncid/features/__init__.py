"""Stage 2, Features: the solid's faces, sorted into the features a machinist would name.

Order of the rules: holes, because a drill makes them on any part; then the turned half-section, if the outside is round;
then milled features. A face that no rule explains is listed as unrecognised, never forced into the nearest type.
"""
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_OUT

from .. import contracts as c
from . import graph, holes, turned
from .milled import Milled

ORDER = ("od_step", "od_taper", "od_groove", "bore", "id_taper", "id_groove", "outer_profile", "step", "slot", "keyway", "t_slot", "pocket",
         "boss", "flat", "angled_face", "freeform_surface", "hole", "end", "od_chamfer", "od_fillet", "id_chamfer", "id_fillet", "chamfer", "fillet")


def _is_air(shape):
    test = BRepClass3d_SolidClassifier(shape)

    def at(p):
        test.Perform(gp_Pnt(*map(float, p)), 1e-6)
        return test.State() == TopAbs_OUT
    return at


def _rank(f):
    """Front face, main shapes, back face, then the small edge features; each kind from front to back."""
    kind = f["type"]
    if kind in ("face", "flat_face"):
        front = f["side"] == "front"
        return (-1 if front else ORDER.index("end"), -(f.get("z") or f["at"][0][-1:])[0])
    return (ORDER.index(kind), -f["z"][0] if "z" in f else 0)


def recognise(part):
    """Part -> features.json (docs/CONTRACTS.md, section 4)."""
    faces = graph.build(part)
    round_part = part.data["envelope"]["kind"] == "cylinder"
    found = holes.find(faces, round_part, _is_air(part.shape))
    used = {i: "hole" for f in found for i in f["faces"]}
    profile, warnings = None, []
    if round_part:
        made, profile, warnings = turned.find(faces, used)
        found += made
        used.update((i, f["type"]) for f in made for i in f["faces"])
    made, left = Milled(faces, used, round_part, part.data["envelope"]).run()
    found = sorted(found + made, key=_rank)

    ids = {id(f): f"F{i}" for i, f in enumerate(found, 1)}
    number = {f.id: i for i, f in enumerate(faces)}
    out = []
    for f in found:
        g = {"id": ids[id(f)], **f, "faces": sorted(set(f["faces"]), key=number.get)}
        if "parent" in f:
            g["parent"] = ids[id(f["parent"])]
        out.append(g)
    result = {"contract": "features/1", "part": part.data["id"], "features": out, "unrecognised": sorted(left, key=number.get)}
    if profile:
        result["turned_profile"] = {k: [{**s, "feature": ids[id(s["feature"])]} for s in v] for k, v in profile.items()}
    if left:
        warnings.append(f"{len(left)} of {len(faces)} faces fit no rule: {', '.join(result['unrecognised'])}")
    if warnings:
        result["warnings"] = warnings
    c.check("features", result)
    c.check_chain(part.data, result)
    return result
