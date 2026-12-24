"""Reading a .stp file into one valid solid, in millimetres."""
import re
from pathlib import Path

from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepLib import BRepLib
from OCP.collections import Sequence_TCollection_AsciiString as Names
from OCP.IFSelect import IFSelect_RetDone
from OCP.Message import Message
from OCP.ShapeFix import ShapeFix_Shape
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID
from OCP.TopoDS import TopoDS

from .measure import explore, volume

for _printer in list(Message.DefaultMessenger_s().Printers()):
    Message.DefaultMessenger_s().RemovePrinter(_printer)      # OpenCASCADE's transfer chatter

UNITS = {"millimetre": "MM", "millimeter": "MM", "centimetre": "CM", "metre": "M", "meter": "M", "micrometre": "UM",
         "inch": "INCH", "foot": "FOOT"}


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
    """-> (solid in mm, {"file", "unit", "schema"}, extra info, warnings)"""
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
    solids = [] if shape is None or shape.IsNull() else explore(shape, TopAbs_SOLID)
    if not solids:
        shells = 0 if shape is None or shape.IsNull() else len(explore(shape, TopAbs_SHELL))
        raise GeometryError(f"{path.name} contains no solid" + (f", only {shells} surface shell(s)" if shells else "")
                            + ": export the part as a solid body")
    if len(solids) > 1:
        raise GeometryError(f"{path.name} contains {len(solids)} solids: export one part per file, not an assembly")
    solid = TopoDS.Solid(solids[0])
    if not BRepCheck_Analyzer(solid).IsValid():
        solid = _repair(solid, path.name, warnings)
    if volume(solid) < 0:                                     # written inside out
        BRepLib.OrientClosedSolid_s(solid)
        warnings.append("the solid was stored inside out; turned the right way")
    if not volume(solid) > 1e-6:
        raise GeometryError(f"{path.name}: the solid has no volume")
    return solid, {"file": path.name, "unit": "+".join(units) or "unknown", "schema": schema}, {"file_schema": raw}, warnings


def _repair(solid, name, warnings):
    fix = ShapeFix_Shape(solid)
    fix.Perform()
    fixed = explore(fix.Shape(), TopAbs_SOLID)
    if len(fixed) != 1:
        raise GeometryError(f"{name}: the solid is faulty and could not be repaired")
    ok = BRepCheck_Analyzer(fixed[0]).IsValid()
    warnings.append("small faults in the solid were repaired" if ok else
                    "the solid has faults that could not be repaired: check the result with care")
    return TopoDS.Solid(fixed[0])
