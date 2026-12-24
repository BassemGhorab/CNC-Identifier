"""Hand-made examples of every contract file, for T01 (turning) and M01 (milling).

    python examples/make_examples.py

The numbers are typed in from the design dimensions, not produced by any stage, so a stage can use them as its input
before the stage in front of it exists. They show the format: the .cnci files are correct but do NOT cut the whole part,
and the plans are one sensible answer, not the only one.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "samples")]

import build as samples  # noqa: E402
from cncid import contracts as c  # noqa: E402

MANIFEST = {p["id"]: p for p in json.loads((HERE.parent / "samples/manifest.json").read_text())["parts"]}


def faces_of(ident):
    """part.json faces, measured from the sample in its truth frame."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepGProp import BRepGProp
    from OCP.gp import gp_Trsf
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopoDS import TopoDS
    t = gp_Trsf()
    t.SetValues(*[v for row in MANIFEST[ident]["file_from_truth"] for v in row])
    solid = BRepBuilderAPI_Transform(samples.read_step(samples.HERE / MANIFEST[ident]["file"]), t.Inverted(), True).Shape()
    xyz = lambda q: [round(v, 6) + 0.0 for v in (q.X(), q.Y(), q.Z())]
    out, total = [], 0.0
    for i, f in enumerate(samples.explore(solid, TopAbs_FACE), 1):
        f = TopoDS.Face(f)
        a, box, g = BRepAdaptor_Surface(f), Bnd_Box(), GProp_GProps()
        BRepBndLib.AddOptimal_s(f, box, False, False)
        BRepGProp.SurfaceProperties_s(f, g)
        total += g.Mass()
        kind = str(a.GetType()).split("_")[-1].split(":")[0].lower()
        d = {"id": f"f{i}", "surface": kind, "area": round(g.Mass(), 4), "box": [xyz(box.CornerMin()), xyz(box.CornerMax())]}
        rev = f.Orientation() == TopAbs_REVERSED
        if kind == "plane":
            n = xyz(a.Plane().Axis().Direction())
            direct = a.Plane().Position().Direct()
            d.update(normal=[(-v if rev == direct else v) + 0.0 for v in n], origin=xyz(a.Plane().Location()))
        else:
            q = {"cylinder": a.Cylinder, "cone": a.Cone, "torus": a.Torus}[kind]()
            d.update(axis=xyz(q.Axis().Direction()), origin=xyz(q.Axis().Location()), outward=q.Position().Direct() != rev)
            if kind == "torus":
                d.update(radius=round(q.MajorRadius(), 6), minor_radius=round(q.MinorRadius(), 6))
            elif kind == "cone":
                d.update(radius=round(q.RefRadius(), 6), half_angle=round(q.SemiAngle() * 57.29577951308232, 6))
            else:
                d.update(radius=round(q.Radius(), 6))
        out.append(d)
    return out, round(total, 4)


def part(ident, envelope, method, reason):
    m = MANIFEST[ident]
    faces, area = faces_of(ident)
    return {"contract": "part/1", "id": ident, "source": {"file": f"{ident}.stp", "unit": m["file_unit"], "schema": m["schema"]},
            "file_from_part": m["file_from_truth"], "envelope": envelope,
            "orientation": {"method": method, "confidence": 0.95, "reason": reason}, "volume": m["volume"], "area": area, "faces": faces}


def profile(points, features):
    """Outer or inner half-section from (r, z[, arc centre, ccw]) points; features[i] owns the segment that ends at point i+1."""
    out = []
    for (a, b), f in zip(zip(points, points[1:]), features):
        s = {"kind": "line", "from": list(a[:2]), "to": list(b[:2]), "feature": f}
        if len(b) > 2:
            s.update(kind="arc", centre=list(b[2]), ccw=b[3])
        out.append(s)
    return out


def rounded(x, y, r, z=0.0):
    """Closed contour of a 2x by 2y rectangle with corner radius r, counter-clockwise seen from the tool."""
    a, b = x - r, y - r
    pts = [(-a, -y), (a, -y), (x, -b), (x, b), (a, y), (-a, y), (-x, b), (-x, -b)]
    cen = {1: (a, -b), 3: (a, b), 5: (-a, b), 7: (-a, -b)}
    segs = []
    for i, p in enumerate(pts):
        q = pts[(i + 1) % 8]
        s = {"kind": "line", "from": [p[0], p[1], z], "to": [q[0], q[1], z]}
        if i in cen:
            s.update(kind="arc", centre=[*cen[i], z], ccw=True)
        segs.append(s)
    return {"closed": True, "segments": segs}


def shaft():
    ident = "T01_motor_shaft"
    pt = part(ident, {"kind": "cylinder", "min": [-20, -20, -160], "max": [20, 20, 0], "radius": 20}, "round_envelope",
              "the outermost face is a cylinder of radius 20 about Z")
    chamfer = lambda i, f, z: {"id": i, "type": "od_chamfer", "faces": [f], "z": z, "width": 1, "angle": 45}
    feats = {"contract": "features/1", "part": ident, "features": [
        {"id": "F1", "type": "face", "faces": ["f1"], "side": "front", "z": [0, 0]},
        {"id": "F2", "type": "od_step", "faces": ["f3", "f4"], "dia": 20, "z": [0, -30]},
        {"id": "F3", "type": "od_step", "faces": ["f6", "f10", "f12"], "dia": 30, "z": [-30, -70]},
        {"id": "F4", "type": "od_step", "faces": ["f14"], "dia": 40, "z": [-70, -110]},
        {"id": "F5", "type": "od_step", "faces": ["f18", "f16"], "dia": 30, "z": [-110, -160]},
        {"id": "F6", "type": "od_groove", "faces": ["f7", "f8", "f9"], "dia": 28.6, "width": 1.6, "z": [-60, -61.6], "parent": "F3"},
        {"id": "F7", "type": "face", "faces": ["f20"], "side": "back", "z": [-160, -160]},
        chamfer("F8", "f2", [0, -1]), chamfer("F9", "f5", [-30, -31]), chamfer("F10", "f13", [-70, -71]),
        chamfer("F11", "f15", [-109, -110]), chamfer("F12", "f19", [-159, -160]),
        {"id": "F13", "type": "od_fillet", "faces": ["f11"], "z": [-69, -70], "corner_r": 1},
        {"id": "F14", "type": "od_fillet", "faces": ["f17"], "z": [-110, -111], "corner_r": 1}], "unrecognised": [],
        "turned_profile": {"inner": [], "outer": profile(
            [(0, 0), (9, 0), (10, -1), (10, -30), (14, -30), (15, -31), (15, -60), (14.3, -60), (14.3, -61.6), (15, -61.6),
             (15, -69), (16, -70, (16, -69), False), (19, -70), (20, -71), (20, -109), (19, -110), (16, -110),
             (15, -111, (16, -111), False), (15, -159), (14, -160), (0, -160)],
            ["F1", "F8", "F2", "F2", "F9", "F3", "F6", "F6", "F6", "F3", "F13", "F3", "F10", "F4", "F11", "F5", "F14", "F5",
             "F12", "F7"])}}
    flat = {"B": 0, "C": 0}
    op = lambda i, s, kind, f, **k: {"id": i, "setup": s, "type": kind, "mode": "turn", "name": kind.upper(), "features": f, "plane": flat, **k}
    plan = {"contract": "plan/1", "part": ident, "process": "turning", "reason": "every face turns about Z", "material": "aluminium",
            "stock": {"form": "round_bar", "dia": 45, "z": [2, -162]},
            "setups": [{"id": 1, "setup_from_part": c.frames.IDENTITY, "holding": {"kind": "3_jaw_chuck", "z": [-122, -162], "note": "raw bar"}},
                       {"id": 2, "setup_from_part": c.frames.flip(160), "holding": {"kind": "3_jaw_chuck", "z": [-32, -58], "note": "finished 30 mm step"}}],
            "operations": [
                op(1, 1, "face_turn", ["F1"], z_range=[2, 0]),
                op(2, 1, "od_rough", ["F2", "F3", "F4", "F8", "F9", "F10", "F13"], z_range=[0, -112], leave={"x": 0.4, "z": 0.1}),
                op(3, 1, "od_finish", ["F2", "F3", "F4", "F8", "F9", "F10", "F13"], z_range=[0, -112]),
                op(4, 1, "od_groove", ["F6"], z_range=[-60, -61.6]),
                op(5, 2, "face_turn", ["F7"], z_range=[-162, -160]),
                op(6, 2, "od_rough", ["F5", "F11", "F12", "F14"], z_range=[-160, -110], leave={"x": 0.4, "z": 0.1}),
                op(7, 2, "od_finish", ["F5", "F11", "F12", "F14"], z_range=[-160, -109])],
            "not_planned": [], "assumptions": ["material is aluminium", "held in a three-jaw chuck, turned over by hand for setup 2"]}
    od = {"kind": "turn_od", "tip": [-1, -1]}
    tools = {"contract": "tools/1", "part": ident, "material": "aluminium", "tools": [
        {"t": 1, "catalogue": "CNMG120408", "name": "OD_ROUGH_CNMG", **od, "nose_r": 0.8, "insert": "CNMG 12 04 08", "insert_angle": 80, "lead_angle": 95, "edge_len": 12},
        {"t": 2, "catalogue": "DNMG110404", "name": "OD_FINISH_DNMG", **od, "nose_r": 0.4, "insert": "DNMG 11 04 04", "insert_angle": 55, "lead_angle": 93, "edge_len": 11},
        {"t": 3, "catalogue": "GROOVE_OD_W1.6", "name": "OD_GROOVE_W1.6", "kind": "groove_od", "tip": [-1, -1], "nose_r": 0.1, "width": 1.6, "max_depth": 2}],
        "assignments": [{"op": i, "t": t, "css": v, "max_rpm": 2000, "feed": f, "feed_unit": "mm/rev", "depth_of_cut": d, "reason": why}
                        for i, t, v, f, d, why in [
                            (1, 1, 295, 0.2, 2, "rigid 80 degree insert"), (2, 1, 295, 0.2, 2, "rigid 80 degree insert"),
                            (3, 2, 295, 0.1, 0.4, "0.4 nose fits the 1 mm fillet"), (4, 3, 200, 0.05, 0.7, "insert as wide as the groove"),
                            (5, 1, 295, 0.2, 2, "as op 1"), (6, 1, 295, 0.2, 2, "as op 2"), (7, 2, 295, 0.1, 0.4, "as op 3")]], "refused": []}
    # Tool positions: the imaginary sharp tip (see docs/CONTRACTS.md). OD_FINISH rounds the 1 mm chamfer and stops on the first step.
    k = 0.4 * (1 - 0.41421356237)                       # tip shift of a 0.4 nose on a 45 degree chamfer
    moves = {
        1: [("rapid", [26, 0, 5]), ("rapid", [26, 0, 0]), ("line", [-0.8, 0, 0], 0.2), ("line", [-0.8, 0, 2], 0.2), ("rapid", [26, 0, 5])],
        3: [("rapid", [26, 0, 5]), ("rapid", [round(9 - k - 2, 4), 0, 2]), ("line", [round(9 - k, 4), 0, 0], 0.1), ("line", [10, 0, round(-1 - k, 4)], 0.1),
            ("line", [10, 0, -30], 0.1), ("line", [round(14 - k, 4), 0, -30], 0.1), ("line", [15, 0, round(-31 - k, 4)], 0.1), ("line", [15, 0, -69.4], 0.1),
            ("arc", [15.6, 0, -70], 0.1, [15.6, 0, -69.4], "y", False), ("line", [24, 0, -70], 0.1), ("rapid", [26, 0, 5])],
        4: [("rapid", [26, 0, 5]), ("rapid", [26, 0, -61.6]), ("line", [14.3, 0, -61.6], 0.05), ("line", [16, 0, -61.6], 0.05), ("rapid", [26, 0, -61.6]), ("rapid", [26, 0, 5])]}
    return ident, pt, feats, plan, tools, moves


def plate():
    ident = "M01_mounting_plate"
    pt = part(ident, {"kind": "box", "min": [-75, -50, -20], "max": [75, 50, 0]}, "feature_score", "every hole and the pocket open towards +Z")
    down = {"dir": [0, 0, -1]}
    feats = {"contract": "features/1", "part": ident, "features": [
        {"id": "F1", "type": "flat_face", "faces": ["f5"], "side": "front", "normal": [0, 0, 1], "at": [[0, 0, 0]], "size": [150, 100]},
        {"id": "F2", "type": "outer_profile", "faces": ["f1", "f2", "f3", "f6", "f7", "f8", "f9", "f10"], "size": [150, 100], "corner_r": 10,
         "depth": 20, "at": [[0, 0, 0]], **down, "contour": rounded(75, 50, 10)},
        {"id": "F3", "type": "pocket", "faces": ["f19", "f20", "f21", "f22", "f23", "f24", "f25", "f26", "f34"], "closed": True, "size": [70, 40],
         "corner_r": 6, "floor_r": 0, "depth": 10, "at": [[0, 0, 0]], "count": 1, **down, "contour": rounded(35, 20, 6)},
        {"id": "F4", "type": "hole", "faces": ["f11", "f12", "f13", "f14", "f15", "f16", "f18", "f28", "f29", "f30", "f31", "f32"], "dia": 9, "depth": 20,
         "through": True, "cbore_dia": 15, "cbore_depth": 8.6, "at": [[-60, -37, 0], [-60, 37, 0], [60, -37, 0], [60, 37, 0]], "count": 4, **down},
        {"id": "F5", "type": "hole", "faces": ["f17", "f27", "f33", "f35"], "dia": 8, "depth": 15, "tip": 118, "through": False,
         "at": [[-60, 0, 0], [60, 0, 0]], "count": 2, **down},
        {"id": "F6", "type": "flat_face", "faces": ["f4"], "side": "back", "normal": [0, 0, -1], "at": [[0, 0, -20]], "size": [150, 100]}], "unrecognised": []}
    flat = {"B": 0, "C": 0}
    op = lambda i, s, kind, f, top, bottom, **k: {"id": i, "setup": s, "type": kind, "mode": "mill", "name": kind.upper(), "features": f, "plane": flat,
                                                  "top": top, "bottom": bottom, **k}
    plan = {"contract": "plan/1", "part": ident, "process": "milling", "reason": "no round envelope", "material": "aluminium",
            "stock": {"form": "plate", "min": [-80, -55, -33], "max": [80, 55, 2]},
            "setups": [{"id": 1, "setup_from_part": c.frames.IDENTITY, "holding": {"kind": "vice", "z": [-24, -33], "note": "9 mm of extra stock, below the drill tips"}},
                       {"id": 2, "setup_from_part": c.frames.flip(20), "holding": {"kind": "vice", "z": [-2, -12], "note": "finished long sides"}}],
            "operations": [
                op(1, 1, "face_mill", ["F1"], 2, 0), op(2, 1, "contour_rough", ["F2"], 0, -20.5, leave={"wall": 0.3, "floor": 0}),
                op(3, 1, "contour_finish", ["F2"], 0, -20.5), op(4, 1, "pocket_rough", ["F3"], 0, -10, leave={"wall": 0.3, "floor": 0.1}),
                op(5, 1, "pocket_finish", ["F3"], 0, -10), op(6, 1, "drill", ["F4"], 0, -20.5, dia=9), op(7, 1, "bore_mill", ["F4"], 0, -8.6, dia=15),
                op(8, 1, "drill", ["F5"], 0, -15, dia=8), op(9, 2, "face_mill", ["F6"], 13, 0)],
            "not_planned": [], "assumptions": ["material is aluminium", "held in a vice, turned over by hand for setup 2"]}
    tools = {"contract": "tools/1", "part": ident, "material": "aluminium", "tools": [
        {"t": 1, "catalogue": "FACE_D50_R0.8", "name": "D50_FACEMILL_R0.8", "kind": "face_mill", "dia": 50, "corner_r": 0.8, "flutes": 5, "flute_len": 8},
        {"t": 2, "catalogue": "EM_D16", "name": "D16_ENDMILL", "kind": "end_mill", "dia": 16, "corner_r": 0, "flutes": 3, "flute_len": 32, "stickout": 45},
        {"t": 3, "catalogue": "EM_D10", "name": "D10_ENDMILL", "kind": "end_mill", "dia": 10, "corner_r": 0, "flutes": 3, "flute_len": 22, "stickout": 35},
        {"t": 4, "catalogue": "DRILL_D9", "name": "D9_DRILL", "kind": "drill", "dia": 9, "point_angle": 118, "flute_len": 81},
        {"t": 5, "catalogue": "DRILL_D8", "name": "D8_DRILL", "kind": "drill", "dia": 8, "point_angle": 118, "flute_len": 75}],
        "assignments": [{"op": i, "t": t, "rpm": s, "feed": f, "feed_unit": "mm/min", **k} for i, t, s, f, k in [
            (1, 1, 1655, 990, {"reason": "widest standard cutter", "depth_of_cut": 2, "stepover": 33}),
            (2, 2, 4000, 1200, {"reason": "outside contour, no corner limit", "depth_of_cut": 7, "stepover": 6.4}),
            (3, 2, 5000, 900, {"reason": "as op 2", "depth_of_cut": 20.5}),
            (4, 3, 6000, 1100, {"reason": "radius 5 fits the 6 mm corners", "depth_of_cut": 4, "stepover": 4, "plunge_feed": 300}),
            (5, 3, 6000, 800, {"reason": "as op 4", "depth_of_cut": 10}), (6, 4, 2800, 420, {"reason": "hole size", "peck": 5}),
            (7, 3, 6000, 800, {"reason": "helical in a 15 mm counterbore", "depth_of_cut": 3, "plunge_feed": 300}),
            (8, 5, 3000, 420, {"reason": "hole size", "peck": 5}), (9, 1, 1655, 990, {"reason": "as op 1", "depth_of_cut": 2, "stepover": 33})]], "refused": []}
    r = rounded(30, 15, 1)["segments"]                  # tool centre: 5 mm inside the 70 x 40, radius 6 pocket
    moves = {
        1: [("rapid", [-110, 34, 10]), ("rapid", [-110, 34, 0]), ("line", [110, 34, 0], 990), ("rapid", [110, 34, 10]), ("rapid", [-110, 0, 10]), ("rapid", [-110, 0, 0]),
            ("line", [110, 0, 0], 990), ("rapid", [110, 0, 10]), ("rapid", [-110, -34, 10]), ("rapid", [-110, -34, 0]), ("line", [110, -34, 0], 990), ("rapid", [110, -34, 10])],
        5: [("rapid", [*r[0]["from"][:2], 10]), ("rapid", [*r[0]["from"][:2], 1]), ("line", [*r[0]["from"][:2], -10], 300),
            *[("line", [*s["to"][:2], -10], 800) if s["kind"] == "line" else ("arc", [*s["to"][:2], -10], 800, [*s["centre"][:2], -10], "z", True) for s in r],
            ("line", [-28, -13, -10], 800), ("rapid", [-28, -13, 10])],
        8: [("rapid", [-60, 0, 10]), ("cycle", "peck", 2, -17.4034, 420, [[-60, 0], [60, 0]], 5), ("rapid", [60, 0, 10])]}
    return ident, pt, feats, plan, tools, moves


def record(m):
    if m[0] == "rapid":
        return {"rec": "rapid", "p": m[1]}
    if m[0] == "line":
        return {"rec": "line", "p": m[1], "f": m[2]}
    if m[0] == "arc":
        return {"rec": "arc", "p": m[1], "f": m[2], "centre": m[3], "axis": m[4], "ccw": m[5]}
    return {"rec": "cycle", "kind": m[1], "clear": m[2], "bottom": m[3], "f": m[4], "at": m[5], "peck": m[6]}


def main():
    for ident, pt, feats, plan, tools, moves in (shaft(), plate()):
        for name, data in (("part", pt), ("features", feats), ("plan", plan), ("tools", tools)):
            c.check(name, data)
        c.check_chain(pt, feats, plan, tools)
        out = HERE / ident
        out.mkdir(exist_ok=True)
        rec = [{"rec": "program", "contract": "cnci/1", "part": ident, "units": "mm", "stock": plan["stock"]},
               {"rec": "setup", "id": 1, "setup_from_part": plan["setups"][0]["setup_from_part"], "spindle": "main"}]
        rec += [{"rec": "tool", **t} for t in tools["tools"]]
        for n, m in moves.items():
            o, a = plan["operations"][n - 1], tools["assignments"][n - 1]
            rec.append({"rec": "op", "n": n, "name": o["name"], "type": o["type"], "mode": o["mode"], "setup": o["setup"], "features": o["features"], "t": a["t"],
                        "plane": o["plane"], "feed_unit": a["feed_unit"], **{k: a[k] for k in ("rpm", "css", "max_rpm") if k in a}})
            rec += [record(x) for x in m] + [{"rec": "end_op"}]
        ver = c.check("verify", {"contract": "verify/1", "part": ident, "passed": True, "safe": True, "tolerance": 0.02 if ident[0] == "T" else 0.05,
                                 "uncut": {"volume": 0, "max": 0}, "gouge": {"volume": 0, "max": 0}, "collisions": [],
                                 "features": [{"id": f["id"], "passed": True, "uncut": 0, "gouge": 0} for f in feats["features"]],
                                 "info": {"note": "shows the format of a good result; it was not computed"}})
        for name, data in (("part.json", pt), ("features.json", feats), ("plan.json", plan), ("tools.json", tools),
                           ("verify.json", ver), (f"{ident}.cnci", c.check_records(rec))):
            c.save(out / name, data)
        print(ident, "ok")


if __name__ == "__main__":
    main()
