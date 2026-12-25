"""G-code -> neutral records: enough of a control to walk what the writer produces and the reference programs.

Points come back in PLANE coordinates with X as a radius. What G-code does not hold is minimal: operation types are taken
from the names, feature "F0" stands for "unknown". Codes that are not followed are listed in the op's info: "unsupported"."""
import math
import re
from pathlib import Path

import numpy as np

from .. import contracts as c
from ..contracts.schemas import OPS
from .words import RAPID_FEED

IGNORED = {"G5.1", "G28", "G49", "G54", "G55", "G56", "G57", "G58", "G59", "G40", "G17", "G18", "G19", "G80",
           "G0", "G1", "G2", "G3", "G68.1", "G69.1", "G92", "G94", "G95", "G96", "G97"}
KINDS = {"G83": "peck", "G84": "tap", "G85": "ream"}        # G83 whose Q covers the whole depth is a plain drill
# the first word that occurs in the name decides: TAP comes after the drills, some of which have a TAPER shank
TOOL_NAMES = (("DOVETAIL", "dovetail_cutter"), ("SPOT", "spot_drill"), ("CENT", "center_drill"), ("DRILL", "drill"), ("REAM", "reamer"),
              ("TAP", "tap"), ("FACE", "face_mill"), ("CHAMFER", "chamfer_mill"), ("COUNTERSINK", "chamfer_mill"),
              ("SLOT", "t_slot_cutter"), ("BALL", "ball_mill"), ("BULL", "bull_mill"), ("", "end_mill"))
INSERT_NAMES = (("THREAD", "thread"), ("GROOVE", "groove"), ("", "turn"))


def read_gcode(path):
    r = _Reader(Path(path).stem)
    for i, line in enumerate(Path(path).read_text(encoding="ascii", errors="replace").splitlines(), 1):
        try:
            r.line(line)
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{path}, line {i}: {line.strip()!r}: {e}") from e
    return r.records()


def _code(letter, value):
    head, dot, tail = value.partition(".")
    return letter + (head.lstrip("0") or "0") + (dot + tail if tail else "")


class _Reader:
    def __init__(self, name):
        self.part, self.setup, self.stock = name, 1, {"form": "block"}
        self.tools, self.ops, self.op, self.title, self.name = {}, [], None, None, None
        self.turn, self.b, self.c, self.tilted, self.arc_axis = False, 0.0, 0.0, False, "z"
        self.pos, self.motion, self.cycle, self.f, self.unit = [None] * 3, None, None, None, "mm/min"
        self.rpm, self.css, self.max_rpm, self.t, self.notes, self.five_axis = None, None, None, 1, [], False
        self.lost = []                                      # operations without one move that could be followed

    def records(self):
        self.close()
        used = {o[0]["t"] for o in self.ops}
        tools = [*self.tools.values()] + [self.make_tool(t, "UNKNOWN") for t in sorted(used - set(self.tools))]
        out = [{"rec": "program", "contract": "cnci/1", "part": self.part, "units": "mm", "stock": self.stock,
                **({"info": {"unsupported": self.lost}} if self.lost else {})},
               {"rec": "setup", "id": self.setup, "setup_from_part": c.frames.IDENTITY, "spindle": "main"}, *tools]
        for op, moves in self.ops:
            out += [op, *moves, {"rec": "end_op"}]
        return out

    # ---- comments

    def comment(self, s):
        s = s.strip()
        if m := re.fullmatch(r"OPERATION # (\d+)", s):
            self.close()
            self.title, self.name = int(m[1]), None
        elif m := re.fullmatch(r"T(\d{3})\d{3} \| (.*?) \|\s*(DIA|INSERT)\W*(.*)", s):
            self.tools.setdefault(int(m[1]), self.make_tool(int(m[1]), m[2].strip(), m[3] == "INSERT", m[4]))
        elif s.startswith("PART - "):
            self.part = s[7:]
        elif s.startswith("SETUP - "):
            self.setup = int(s[8:])
        elif m := re.fullmatch(r"STOCK - (ROUND BAR|TUBE|PLATE|BLOCK) (.*)", s):
            v = [float(x) for x in re.findall(r"-?\d*\.\d*", m[2])]
            if m[1] in ("PLATE", "BLOCK"):
                self.stock = {"form": m[1].lower(), "min": v[::2], "max": v[1::2]}
            else:
                self.stock = {"form": m[1].lower().replace(" ", "_"), "dia": v[0], "z": [v[-1], v[-2]],
                              **({"bore": v[1]} if len(v) == 4 else {})}
        elif self.title is not None and self.name is None:
            self.name = s

    @staticmethod
    def make_tool(t, name, insert=False, size=""):
        tool = {"rec": "tool", "t": t, "catalogue": name, "name": name}
        if insert:
            kind = next(k for word, k in INSERT_NAMES if word in name.upper())
            side = "id" if "ID" in re.split(r"[^A-Z]+", name.upper()) else "od"
            return {**tool, "kind": "cutoff" if "CUTOFF" in name.upper() else f"{kind}_{side}", "insert": size}
        tool["kind"] = next(k for word, k in TOOL_NAMES if word in name.upper())
        if m := re.fullmatch(r"(?:([\d.]+) MEASURED, )?([\d.]+) AT SHARP CORNER, (?:TIP R([\d.]+), )?ANGLE ([\d.]+), CONE HEIGHT ([\d.]+)", size):
            measured, *sizes = (v and float(v) for v in m.groups())
            tool |= {k: v for k, v in zip(("dia", "corner_r", "angle", "flute_len"), sizes) if v}
            return tool | ({"info": {"measured_dia": measured}} if measured else {})
        return {**tool, "dia": float(size)} if re.fullmatch(r"\d*\.?\d+", size) and float(size) else tool

    # ---- operations

    def close(self):
        """End the operation; the contract wants a rapid at its end, which G-code omits when nothing moves."""
        if self.op and self.op[1]:
            head, moves = self.op
            if self.notes:
                head["info"] = {"unsupported": sorted(set(self.notes))}
            if moves[-1]["rec"] == "cycle":
                moves.append({"rec": "rapid", "p": [*moves[-1]["at"][-1], moves[-1]["clear"]]})
            self.ops.append(self.op)
        elif self.notes:
            self.lost += [f"operation {self.title}: {n}" for n in sorted(set(self.notes))]
        self.op, self.notes = None, []

    def emit(self, rec):
        if self.op is None:
            name = self.name or "UNNAMED"
            kind = next((o for o in OPS if name.lower().startswith(o)), "od_finish" if self.turn else "contour_finish")
            self.guessed = not name.lower().startswith(kind)
            plane = {"B": 0.0, "C": 0.0} if self.turn else {"B": self.b, "C": self.c}
            self.op = ({"rec": "op", "n": self.title or len(self.ops) + 1, "name": name, "type": kind,
                        "mode": "turn" if self.turn else "mill", "setup": self.setup, "features": ["F0"], "t": self.t,
                        "plane": plane, "feed_unit": self.unit}, [])
            self.set_speed()
        if rec["rec"] != "rapid":
            self.op[0]["feed_unit"] = self.unit
        if rec["rec"] == "cycle" and self.guessed:
            self.op[0]["type"] = rec["kind"].replace("peck", "drill")
        self.op[1].append(rec)

    def set_speed(self):
        if self.op:
            for k in ("rpm", "css", "max_rpm"):
                self.op[0].pop(k, None)
            self.op[0].update({"css": self.css, "max_rpm": self.max_rpm or 1} if self.css else {"rpm": self.rpm or 1})

    # ---- one line

    def line(self, raw):
        for s in re.findall(r"\(([^)]*)\)", raw):
            self.comment(s)
        code = re.sub(r"\([^)]*\)", "", raw).strip()
        if not code or code[0] in "%O":
            return
        pairs = re.findall(r"([A-Z])\s*([-+]?[\d.]+)", code)
        g = [_code("G", v) for a, v in pairs if a == "G"]
        m = [_code("M", v) for a, v in pairs if a == "M"]
        w = {a: float(v) for a, v in reversed(pairs) if a not in "GMN"}      # the first of two T words is the tool
        self.modes(g, m, w)
        if "G28" in g:
            for i, a in enumerate("UVW"):
                if a in w:
                    self.pos[i] = 0.0 if a == "V" and self.turn else None
            return
        strange = [x for x in g if x not in IGNORED and x not in KINDS]
        self.notes += strange
        if self.five_axis or {"G71", "G72", "G70", "G73", "G76"} & set(strange) or "G92" in g:
            return
        for x in g:
            if x in ("G0", "G1", "G2", "G3"):
                self.motion, self.cycle = x, None
            elif x == "G80":
                self.motion, self.cycle = None, None
            elif re.fullmatch(r"G8[1-9]", x):
                self.motion, self.cycle = x, None
        if "F" in w:
            self.f = w["F"]
        self.turn_axes(g, w)
        target = [w.get(a) for a in "XYZ"]
        if self.turn and target[0] is not None:
            target[0] /= 2
        if self.motion in KINDS:
            if any(v is not None for v in target) or "C" in w:
                self.drill(target, w)
        elif self.motion in ("G0", "G1", "G2", "G3") and any(v is not None for v in target):
            self.move(target, w)

    def modes(self, g, m, w):
        if "M34" in m or "M35" in m:
            self.turn = "M34" in m
            if self.turn:
                self.pos[1] = 0.0
        if "M6" in m:
            self.t = int(w["T"])
        if "G92" in g and "S" in w:
            self.max_rpm = w["S"]
        elif "S" in w:
            self.css, self.rpm = (w["S"], self.rpm) if "G96" in g else (None, w["S"])
        if "S" in w:
            self.set_speed()
        for x, axis in (("G17", "z"), ("G18", "y"), ("G19", None)):
            self.arc_axis = axis if x in g else self.arc_axis
        for x, unit in (("G94", "mm/min"), ("G95", "mm/rev")):
            self.unit = unit if x in g else self.unit
        if "G43.4" in g:
            self.five_axis = True
        elif "G49" in g:
            self.five_axis, self.pos = False, [None] * 3

    def tilt(self, inverse=False):
        m = c.frames.plane_from_setup({"B": self.b, "C": 0.0})
        return c.frames.invert(m) if inverse else m

    def turn_axes(self, g, w):
        """B, C and the tilted plane. The approach made in machine axes before G68.1 is given again after it."""
        if "G68.1" in g:
            if abs(w.get("R", 0.0) - self.b) > 1e-6:
                self.notes.append("G68.1 with R other than B")
            if self.op and len(self.op[1]) == 1:
                self.op = None
            if None not in self.pos:
                self.pos = [float(v) for v in c.frames.point(self.tilt(), self.pos)]
            self.tilted = True
        elif "G69.1" in g:
            if self.tilted and None not in self.pos:
                self.pos = [float(v) for v in c.frames.point(self.tilt(inverse=True), self.pos)]
            self.tilted = False
        if {"G68.1", "G69.1"} & set(g):                     # X Y Z of these are the origin of the plane, not a move
            for a in "XYZ":
                w.pop(a, None)
        if self.motion in KINDS or not {"B", "C"} & set(w):
            return
        new = w.get("B", self.b), w.get("C", self.c)
        if new != (self.b, self.c) and self.op and self.op[1] and not self.turn:
            title, name = self.title, self.name             # a new plane in the middle: the operation goes on as a new record
            self.close()
            self.title, self.name = title, name
        self.b, self.c = new

    def local(self, p):
        if self.turn or self.tilted or not self.b:
            return list(p)
        return [float(v) for v in c.frames.point(self.tilt(), p)]

    def move(self, target, w):
        old, self.pos = self.pos, [b if t is None else t for t, b in zip(target, self.pos)]
        if None in self.pos:
            return
        p = self.local(self.pos)
        fed_rapid = self.motion == "G1" and self.f == RAPID_FEED and self.tilted and not self.turn and 0 < self.b < 90
        if self.motion == "G0" or fed_rapid or None in old:
            return self.emit({"rec": "rapid", "p": p})
        if self.motion == "G1":
            return self.emit({"rec": "line", "p": p, "f": self.f})
        if self.arc_axis is None or "R" in w or self.b and not self.tilted and not self.turn:
            self.notes.append("arc in G19 or with R")
            return self.emit({"rec": "line", "p": p, "f": self.f})
        centre = [old[0] + w.get("I", 0.0), old[1] + w.get("J", 0.0), old[2] + w.get("K", 0.0)]
        self.emit({"rec": "arc", "p": p, "f": self.f, "centre": centre, "axis": self.arc_axis, "ccw": self.motion == "G3"})

    def drill(self, target, w):
        """One line of a canned cycle. R is the step from the height before the cycle down to where the feed starts."""
        x, y = (b if t is None else t for t, b in zip(target[:2], self.pos))
        height = self.pos[2]
        self.pos = [x, y, height]
        if self.cycle is None:
            clear, bottom = height + w.get("R", 0.0), target[2]
            kind, peck = KINDS[self.motion], w.get("Q", 0.0) / 1000
            if kind == "peck" and not 0 < peck < clear - bottom:
                kind = "drill"
            self.cycle = {"rec": "cycle", "kind": kind, "clear": clear, "bottom": bottom, "f": self.f, "at": []}
            if kind == "peck":
                self.cycle["peck"] = peck
            elif kind == "tap":
                self.cycle["pitch"] = round(self.f / (self.rpm if self.unit == "mm/min" else 1), 4)
            self.c_start = self.c
            self.emit(self.cycle)
            self.after = height
        self.c = w.get("C", self.c)
        a = math.radians(self.c - self.c_start)             # a hole on a circle: C turns the part under a fixed tool
        if a and self.b:
            self.notes.append("C in a cycle of a tilted plane")
        self.cycle["at"].append([x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)])
