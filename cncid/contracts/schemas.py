"""JSON schemas of the files that pass between the stages. docs/CONTRACTS.md explains them; the Lead owns them."""

NUM = {"type": "number"}
STR = {"type": "string"}
BOOL = {"type": "boolean"}
POS = {"type": "number", "exclusiveMinimum": 0}
NONNEG = {"type": "number", "minimum": 0}


def arr(items, n=None, least=0):
    s = {"type": "array", "items": items, "minItems": n or least}
    return {**s, "maxItems": n} if n else s


def obj(required, optional=None, extra=False):
    return {"type": "object", "properties": {**required, **(optional or {})}, "required": list(required),
            "additionalProperties": extra}


def enum(*values):
    return {"enum": list(values)}


VEC = arr(NUM, 3)
RZ = arr(NUM, 2)
MATRIX = arr(arr(NUM, 4), 3)
FID = {"type": "string", "pattern": "^f[0-9]+$"}            # a face
FEATURE_ID = {"type": "string", "pattern": "^F[0-9]+$"}     # a feature
OP_ID = {"type": "integer", "minimum": 1}
PLANE = obj({"B": NUM, "C": NUM})
INFO = {"type": "object"}                                   # free room for anything a stage wants to add

FACE = obj({"id": FID, "surface": enum("plane", "cylinder", "cone", "torus", "sphere", "freeform"), "area": POS,
            "box": arr(VEC, 2)},
           {"normal": VEC, "axis": VEC, "origin": VEC, "radius": POS, "minor_radius": POS, "half_angle": NUM,
            "outward": BOOL, "info": INFO})

PART = obj(
    {"contract": enum("part/1"), "id": STR,
     "source": obj({"file": STR, "unit": STR, "schema": STR}),
     "file_from_part": MATRIX,
     "envelope": obj({"kind": enum("cylinder", "box"), "min": VEC, "max": VEC}, {"radius": POS}),
     "orientation": obj({"method": enum("round_envelope", "feature_score", "longest_axis", "user"),
                         "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "reason": STR},
                        {"runner_up": obj({"axis_in_file": VEC, "reason": STR})}),
     "volume": POS, "area": POS, "faces": arr(FACE, least=1)},
    {"warnings": arr(STR), "info": INFO})

SEG3 = obj({"kind": enum("line", "arc"), "from": VEC, "to": VEC}, {"centre": VEC, "ccw": BOOL})
SEG2 = obj({"kind": enum("line", "arc"), "from": RZ, "to": RZ, "feature": FEATURE_ID}, {"centre": RZ, "ccw": BOOL})
CONTOUR = obj({"closed": BOOL, "segments": arr(SEG3, least=1)}, {"islands": arr(arr(SEG3, least=1))})

TURNED = ("face", "od_step", "od_taper", "od_groove", "bore", "id_taper", "id_groove", "od_chamfer", "od_fillet",
          "id_chamfer", "id_fillet")
MILLED = ("flat_face", "outer_profile", "step", "slot", "keyway", "t_slot", "dovetail", "pocket", "boss", "flat", "angled_face",
          "chamfer", "fillet", "freeform_surface")

FEATURE = obj(
    {"id": FEATURE_ID, "type": enum(*TURNED, *MILLED, "hole"), "faces": arr(FID, least=1)},
    {"z": RZ, "dia": POS, "dia2": POS, "width": POS, "length": POS, "size": arr(POS, 2), "depth": POS, "corner_r": NONNEG,
     "floor_r": NONNEG, "closed": BOOL, "open": BOOL, "through": BOOL, "at": arr(VEC, least=1), "dir": VEC, "count": OP_ID,
     "tip": POS, "cbore_dia": POS, "cbore_depth": POS, "csink_dia": POS, "csink_angle": POS, "pcd": POS, "on_axis": BOOL,
     "interrupted": BOOL, "angle": NUM, "normal": VEC, "across_flats": POS, "head_width": POS, "neck_width": POS, "floor_width": POS,
     "contour": CONTOUR, "thread_hint": STR, "side": enum("front", "back"), "parent": FEATURE_ID, "info": INFO})

FEATURES = obj(
    {"contract": enum("features/1"), "part": STR, "features": arr(FEATURE), "unrecognised": arr(FID)},
    {"turned_profile": obj({"outer": arr(SEG2), "inner": arr(SEG2)}), "warnings": arr(STR), "info": INFO})

OPS = ("face_turn", "od_rough", "od_finish", "od_groove", "od_thread", "id_rough", "id_finish", "id_groove", "id_thread",
       "cutoff", "face_mill", "contour_rough", "contour_finish", "pocket_rough", "pocket_finish", "slot_mill",
       "area_rough", "area_finish", "t_slot_mill", "dovetail_mill", "surface_finish", "waterline_finish", "chamfer_mill", "bore_mill", "spot_drill", "drill", "ream", "tap")
STOCK = obj({"form": enum("round_bar", "tube", "plate", "block")},
            {"dia": POS, "bore": POS, "z": RZ, "min": VEC, "max": VEC, "info": INFO})
OPERATION = obj(
    {"id": OP_ID, "setup": OP_ID, "type": enum(*OPS), "mode": enum("turn", "mill"), "name": STR,
     "features": arr(FEATURE_ID, least=1), "plane": PLANE},
    {"z_range": RZ, "leave": obj({}, {"x": NONNEG, "z": NONNEG, "wall": NONNEG, "floor": NONNEG}), "dia": POS,
     "top": NUM, "bottom": NUM, "info": INFO})
PLAN = obj(
    {"contract": enum("plan/1"), "part": STR, "process": enum("turning", "milling", "mill_turn"), "reason": STR,
     "material": STR, "stock": STOCK,
     "setups": arr(obj({"id": OP_ID, "setup_from_part": MATRIX, "holding": obj({"kind": STR, "z": RZ}, {"note": STR})}), least=1),
     "operations": arr(OPERATION, least=1), "not_planned": arr(obj({"feature": FEATURE_ID, "reason": STR})),
     "assumptions": arr(STR)},
    {"info": INFO})

TOOL_KINDS = ("turn_od", "turn_id", "groove_od", "groove_id", "thread_od", "thread_id", "cutoff", "drill", "spot_drill",
              "center_drill", "reamer", "tap", "end_mill", "bull_mill", "ball_mill", "face_mill", "chamfer_mill", "t_slot_cutter", "dovetail_cutter")
TOOL_FIELDS = (
    {"t": OP_ID, "catalogue": STR, "kind": enum(*TOOL_KINDS), "name": STR},
    {"nose_r": NONNEG, "tip": arr(enum(-1, 0, 1), 2), "insert": STR, "insert_angle": POS, "lead_angle": POS, "edge_len": POS,
     "width": POS, "min_bore": POS, "max_depth": POS, "dia": POS, "corner_r": NONNEG, "point_angle": POS, "angle": POS, "tip_dia": NONNEG,
     "flutes": OP_ID, "flute_len": POS, "stickout": POS, "shank_dia": POS, "neck_dia": POS, "holder_dia": POS, "pitch": POS,
     "info": INFO})
TOOL = obj(*TOOL_FIELDS)
SPEED = {"rpm": POS, "css": POS, "max_rpm": POS}
ASSIGNMENT = obj(
    {"op": OP_ID, "t": OP_ID, "feed": POS, "feed_unit": enum("mm/rev", "mm/min"), "reason": STR},
    {**SPEED, "plunge_feed": POS, "depth_of_cut": POS, "stepover": POS, "peck": POS, "info": INFO})
TOOLS = obj(
    {"contract": enum("tools/1"), "part": STR, "material": STR, "tools": arr(TOOL), "assignments": arr(ASSIGNMENT),
     "refused": arr(obj({"op": OP_ID, "features": arr(FEATURE_ID), "reason": STR}, {"closest": STR}))},
    {"info": INFO})

VERIFY = obj(
    {"contract": enum("verify/1"), "part": STR, "passed": BOOL, "safe": BOOL, "tolerance": POS,
     "uncut": obj({"volume": NONNEG, "max": NONNEG}), "gouge": obj({"volume": NONNEG, "max": NONNEG}),
     "collisions": arr(obj({"op": OP_ID, "record": {"type": "integer"}, "kind": STR, "at": VEC}, {"info": INFO})),
     "features": arr(obj({"id": FEATURE_ID, "passed": BOOL, "uncut": NONNEG, "gouge": NONNEG}, {"note": STR}))},
    {"corners": arr(obj({"feature": FEATURE_ID, "radius": POS, "at": VEC})), "warnings": arr(STR), "info": INFO})

# the neutral toolpath, one record per line
P = {"p": VEC}
RECORDS = {
    "program": obj({"rec": STR, "contract": enum("cnci/1"), "part": STR, "units": enum("mm"), "stock": STOCK}, {"info": INFO}),
    "setup": obj({"rec": STR, "id": OP_ID, "setup_from_part": MATRIX, "spindle": enum("main")}, {"holding_z": RZ, "info": INFO}),
    "tool": obj({"rec": STR, **TOOL_FIELDS[0]}, TOOL_FIELDS[1]),
    "op": obj({"rec": STR, "n": OP_ID, "name": STR, "type": enum(*OPS), "mode": enum("turn", "mill"), "setup": OP_ID,
               "features": arr(FEATURE_ID, least=1), "t": OP_ID, "plane": PLANE, "feed_unit": enum("mm/rev", "mm/min")},
              {**SPEED, "info": INFO}),
    "rapid": obj({"rec": STR, **P}),
    "line": obj({"rec": STR, **P, "f": POS}),
    "arc": obj({"rec": STR, **P, "f": POS, "centre": VEC, "axis": enum("y", "z"), "ccw": BOOL}),
    "cycle": obj({"rec": STR, "kind": enum("drill", "peck", "ream", "tap"), "clear": NUM, "bottom": NUM, "f": POS,
                  "at": arr(RZ, least=1)}, {"peck": POS, "pitch": POS}),
    "end_op": obj({"rec": STR}),
}
FILES = {"part": PART, "features": FEATURES, "plan": PLAN, "tools": TOOLS, "verify": VERIFY}
