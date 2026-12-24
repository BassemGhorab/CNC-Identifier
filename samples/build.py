"""Build samples/parts/*.stp and samples/manifest.json, then reload every file and check it against its truth.

    python samples/build.py            rebuild and check
    python samples/build.py --check    check the committed files only
"""
import argparse
import json
import math
import sys
from pathlib import Path

from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.Message import Message
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cad import clean  # noqa: E402
from parts import PARTS  # noqa: E402


for _printer in list(Message.DefaultMessenger_s().Printers()):
    Message.DefaultMessenger_s().RemovePrinter(_printer)      # OpenCASCADE's transfer chatter


def placement(spec):
    t = gp_Trsf()
    if spec:
        axis, angle, shift = spec
        t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(*axis)), math.radians(angle))
        t.SetTranslationPart(gp_Vec(*shift))
    return t


def point(t, p):
    q = gp_Pnt(*p).Transformed(t)
    return (q.X(), q.Y(), q.Z())


def vector(t, v):
    q = gp_Vec(*v).Transformed(t)
    return (q.X(), q.Y(), q.Z())


def explore(shape, kind):
    e, out = TopExp_Explorer(shape, kind), []
    while e.More():
        out.append(e.Current())
        e.Next()
    return out


def volume(shape):
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g, 1e-7)   # adaptive: the default integration is off by 2e-5 on tilted cuts
    return g.Mass()


def write_step(shape, path, unit, schema):
    writer = STEPControl_Writer()
    assert Interface_Static.SetCVal_s("write.step.unit", unit)
    assert Interface_Static.SetCVal_s("write.step.schema", schema)
    writer.Model(True)                          # a new model, so that the schema above is the one written
    assert writer.Transfer(shape, STEPControl_AsIs) == IFSelect_RetDone
    assert writer.Write(str(path)) == IFSelect_RetDone


def read_step(path):
    reader = STEPControl_Reader()
    assert reader.ReadFile(str(path)) == IFSelect_RetDone, f"cannot read {path}"
    reader.TransferRoots()
    return reader.OneShape()                    # millimetres, whatever unit the file is in


def build():
    manifest = {"units": "mm", "frame": "truth frame: Z = main axis, Z0 = finished front face, material at Z <= 0; "
                "file_from_truth maps it to the coordinates stored in the .stp (rows of a 3x4 matrix)", "parts": []}
    for ident, builder, unit, schema, spec in PARTS:
        shape, truth = builder()
        shape = clean(shape)
        t = placement(spec)
        path = HERE / "parts" / f"{ident}.stp"
        write_step(BRepBuilderAPI_Transform(shape, t, True).Shape(), path, unit, schema)
        manifest["parts"].append({
            "id": ident, "file": f"parts/{ident}.stp", "file_unit": unit, "schema": schema, **truth,
            "volume": round(volume(shape), 3), "faces": len(explore(shape, TopAbs_FACE)),
            "file_from_truth": [[round(t.Value(r, c), 9) for c in range(1, 5)] for r in range(1, 4)]})
    text = json.dumps(manifest, indent=1)
    (HERE / "manifest.json").write_text(text + "\n")


def cylinders(shape):
    out = []
    for f in explore(shape, TopAbs_FACE):
        s = BRepAdaptor_Surface(TopoDS.Face(f) if callable(getattr(TopoDS, "Face", None)) else f)
        if s.GetType() == GeomAbs_Cylinder:
            c = s.Cylinder()
            o, d = c.Axis().Location(), c.Axis().Direction()
            out.append((c.Radius(), (o.X(), o.Y(), o.Z()), (d.X(), d.Y(), d.Z())))
    return out


def has_cylinder(cyls, dia, p, d):
    """A cylinder of this diameter whose axis passes through p along d."""
    for r, o, a in cyls:
        if abs(2 * r - dia) < 1e-3 and abs(abs(sum(x * y for x, y in zip(a, d))) - 1) < 1e-6:
            w = [p[i] - o[i] for i in range(3)]
            along = sum(x * y for x, y in zip(w, a))
            if math.dist(w, [along * k for k in a]) < 1e-3:
                return True
    return False


def check():
    bad = 0
    manifest = json.loads((HERE / "manifest.json").read_text())
    for part in manifest["parts"]:
        errors, shape = [], read_step(HERE / part["file"])
        m = part["file_from_truth"]
        t = gp_Trsf()
        t.SetValues(*[v for row in m for v in row])
        if not BRepCheck_Analyzer(shape).IsValid():
            errors.append("invalid B-rep")
        if len(explore(shape, TopAbs_SOLID)) != 1:
            errors.append(f"{len(explore(shape, TopAbs_SOLID))} solids")
        if abs(volume(shape) / part["volume"] - 1) > 1e-5:
            errors.append(f"volume {volume(shape):.3f}, expected {part['volume']}")
        if len(explore(shape, TopAbs_FACE)) != part["faces"]:
            errors.append(f"{len(explore(shape, TopAbs_FACE))} faces, expected {part['faces']}")
        cyls = cylinders(shape)
        for f in part["features"]:
            want = []
            if f["type"] == "hole":
                want = [(d, p, f["dir"]) for d in (f["dia"], f.get("cbore_dia")) if d for p in f["at"]]
            elif f["type"] in ("od_step", "bore", "od_groove", "id_groove"):
                want = [(f["dia"], (0, 0, 0), (0, 0, 1))]
            for dia, p, d in want:
                if not has_cylinder(cyls, dia, point(t, p), vector(t, d)):
                    errors.append(f"{f['type']} dia {dia} at {p} is not in the file")
        bad += bool(errors)
        print(f"{part['id']:24} {part['process']:10} {part['file_unit']:5} {part['faces']:3} faces  "
              f"{part['volume']:12.1f} mm3  {'ok' if not errors else 'FAIL: ' + '; '.join(errors)}")
    return bad


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--check", action="store_true")
    if not a.parse_args().check:
        build()
    sys.exit(1 if check() else 0)
