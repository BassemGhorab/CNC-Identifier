"""Reading a .stp file into one valid solid, in millimetres."""
import re
from pathlib import Path

from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepLib import BRepLib
from OCP.collections import Sequence_TCollection_AsciiString as Names
from OCP.IFSelect import IFSelect_RetDone
from OCP.Message import Message
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_EDGE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopoDS import TopoDS

from .canonical import TOL, recover
from .measure import Mesh, explore, faces_of, rough_volume

for _printer in list(Message.DefaultMessenger_s().Printers()):
    Message.DefaultMessenger_s().RemovePrinter(_printer)      # OpenCASCADE's transfer chatter

UNITS = {"millimetre": "MM", "millimeter": "MM", "centimetre": "CM", "metre": "M", "meter": "M", "micrometre": "UM",
         "inch": "INCH", "foot": "FOOT"}
SEW = 0.01                  # mm: the widest gap between loose surfaces that is closed
GAP = 0.1                   # mm: a solid with wider gaps between its faces is refused
DAMAGED = "the solid is damaged (faces missing, crossing or inside out): export it again"


class GeometryError(ValueError):
    """The file cannot be turned into one solid part."""


def _schema(path):
    """The FILE_SCHEMA text of the header, and its short name such as AP214."""
    with open(path, encoding="latin-1") as f:
        head = f.read(200_000)
    if not head.lstrip("\ufeff\xef\xbb\xbf \t\r\n").startswith("ISO-10303-21"):
        raise GeometryError(f"{path.name} is not a STEP file (it does not start with ISO-10303-21)")
    found = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'", head)
    raw = found[1].strip() if found else "unknown"
    name = raw.upper()
    number = re.match(r"AP(\d{3})", name)
    short = ("AP" + number[1] if number else "AP214" if name.startswith("AUTOMOTIVE_DESIGN") else
             "AP203" if name.startswith("CONFIG_CONTROL_DESIGN") else raw.split("{")[0].strip())
    return raw, short


def read(path):
    """-> (solid in mm, its Mesh, {"file", "unit", "schema"}, extra info, warnings)"""
    path = Path(path)
    if not path.is_file():
        raise GeometryError(f"no such file: {path}")
    raw, schema = _schema(path)
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise GeometryError(f"{path.name} is damaged: the STEP data cannot be read")
    lengths, angles, solid_angles = Names(), Names(), Names()
    reader.FileUnits(lengths, angles, solid_angles)
    units = sorted({lengths.Value(i).ToCString() for i in range(1, lengths.Length() + 1)})
    units = [UNITS.get(u.lower(), u.upper()) for u in units if u]
    warnings = []
    if not units:
        warnings.append("the file names no length unit: read as mm, check the size of the part")
    elif len(units) > 1:
        warnings.append(f"the file declares {len(units)} length units {units}: check the size of the part")
    reader.TransferRoots()                                    # converts to mm, whatever unit the file is in
    shape = reader.OneShape() if reader.NbShapes() else None
    if shape is None or shape.IsNull():
        raise GeometryError(f"{path.name} contains no solid: it holds no shape at all")
    solids = explore(shape, TopAbs_SOLID)                     # placed where an assembly puts them; wires, points and
    if len(solids) > 1:                                       # annotation beside the solid are no solids and drop out here
        sizes = {f"{rough_volume(s):.4g}" for s in solids}
        raise GeometryError(f"{path.name} contains {len(solids)}{' identical' * (len(sizes) == 1)} solids: export one part per file, "
                            "not an assembly")
    if solids:
        solid = TopoDS.Solid(solids[0])
        own, every = faces_of(solid), faces_of(shape)
        loose = [] if len(own) == len(every) else [f for f in every if not any(f.IsSame(g) for g in own)]
        # Of a broken shell the reader may close up a fragment and leave the rest: that must not pass for the part.
        if len(loose) > len(own) or any(BRepExtrema_DistShapeShape(f, solid).Value() < SEW for f in loose):
            raise GeometryError(f"{path.name}: {DAMAGED}")
        if loose:
            warnings.append(f"{len(loose)} loose surface(s) beside the solid were ignored")
    else:
        faces = faces_of(shape)
        solid = _sewn(faces)
        if solid is None:
            raise GeometryError(f"{path.name} contains no solid" + (f", only {len(faces)} surface(s) that do not close up"
                                if faces else ", only wires or points") + ": export the part as a solid body")
        warnings.append(f"the file holds {len(faces)} surfaces and no solid; they were sewn into one")
    # The reader has repaired small faults; what is left is contradictory, and more ShapeFix or sewing does not help.
    if not BRepCheck_Analyzer(solid).IsValid():
        raise GeometryError(f"{path.name}: {DAMAGED}")
    solid, found, rebuilt = recover(solid)
    if found:
        warnings.append(f"{found} faces stored as splines are planes, cylinders, cones, spheres or tori within {TOL} mm"
                        + ("" if rebuilt else ", but the solid could not be rebuilt on them: they stay free-form"))
    solid = _joined(solid)
    mesh = Mesh(solid)
    if mesh.empty or mesh.open_edges():                       # OpenCASCADE's own check passes some bodies that are not closed
        raise GeometryError(f"{path.name}: {DAMAGED}")
    gap = max(BRep_Tool.Tolerance_s(TopoDS.Edge(e)) for e in explore(solid, TopAbs_EDGE))
    if gap > GAP:
        raise GeometryError(f"{path.name}: faces of the solid miss each other by {gap:.2f} mm; the limit is {GAP} mm")
    if gap > 0.01:
        warnings.append(f"faces of the solid miss each other by up to {gap:.3f} mm: the file is not exact")
    source = {"file": path.name, "unit": "+".join(units) or "unknown", "schema": schema}
    return solid, mesh, source, {"file_schema": raw}, warnings


def _sewn(faces):
    """A solid from loose surfaces, or None if they do not close up but for tiny gaps."""
    sew = BRepBuilderAPI_Sewing(SEW)
    for f in faces:
        sew.Add(f)
    sew.Perform()
    shells = explore(sew.SewedShape(), TopAbs_SHELL) if faces else []
    if len(shells) != 1 or sew.NbFreeEdges() or len(faces_of(shells[0])) != len(faces):
        return None
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(shells[0])).Solid()
    BRepLib.OrientClosedSolid_s(solid)                        # sewing may leave it inside out
    return solid


def _joined(solid):
    """Faces that the file splits, such as a cylinder in two halves, made one again. Only if that changes nothing else."""
    unify = ShapeUpgrade_UnifySameDomain(solid, True, True, False)
    unify.Build()
    out = explore(unify.Shape(), TopAbs_SOLID)
    if (len(out) != 1 or len(faces_of(out[0])) == len(faces_of(solid)) or not BRepCheck_Analyzer(out[0]).IsValid()
            or abs(rough_volume(out[0]) / rough_volume(solid) - 1) > 1e-4):
        return solid
    return TopoDS.Solid(out[0])
