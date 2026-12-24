"""What the Geometry stage hands over in memory: part.json plus the solid it describes."""
from dataclasses import dataclass, field


@dataclass
class Part:
    data: dict                                   # part.json
    shape: object                                # TopoDS_Solid, already in the PART frame
    faces: dict = field(default_factory=dict)    # "f1" -> TopoDS_Face of `shape`; ids follow TopExp_Explorer order
