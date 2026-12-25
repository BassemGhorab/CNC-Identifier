"""Neutral toolpath -> G-code in the style of the reference programs. Rules: docs/OUTPUT_FORMAT.md.

X becomes a diameter here, in turning operations, and nowhere else."""
import itertools
import math
from pathlib import Path

import numpy as np

from .. import contracts as c
from .words import CYCLES, RAPID_FEED, num, plain, sweep, text

LIMIT = 2000.0                                              # mm; a coordinate beyond it is a mistake, not a part
MAX_FEED = {"mm/rev": 10.0, "mm/min": 20000.0}              # catches a feed given in the wrong unit
ARC_ERROR = 0.002                                           # allowed difference between the start and end radius of an arc
PARK = 10.0                                                 # extra retract above the raw stock when an op ends below its top
TAP_Q = 3000                                                # every G84 of the references has it: 3 mm pecks, in microns
WARNINGS = {"_INCOMPLETE": "(INCOMPLETE - MATERIAL IS LEFT, SEE REPORT)", "_FAILED": "(FAILED SIMULATION - DO NOT RUN)"}
# B of the head for a turning tool, by its kind, read from 11-1.NC. A tool can override it with info: {"B": degrees}
TURN_B = {"turn_od": 45.0, "groove_od": 90.0, "thread_od": 90.0, "cutoff": 90.0}


def check_values(records):
    """Refuse NaN, infinity and coordinates that cannot be real, anywhere in the records."""
    def walk(v, where):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, f"{where} {k}")
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x, where)
        elif isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"{where}: {v} is not a number")

    for i, r in enumerate(records):
        walk(r, f"record {i} ({r.get('rec')})")
        points = [r.get("p", []), r.get("centre", []), [r.get("clear", 0), r.get("bottom", 0)], *r.get("at", [])]
        if r.get("rec") in ("rapid", "line", "cycle", "arc") and any(abs(v) > LIMIT for p in points for v in p):
            raise ValueError(f"record {i} ({r['rec']}): a coordinate is beyond {LIMIT:g} mm")


def write_gcode(records, path):
    """One program per setup that has operations, `<stem>_OP10.NC`, `<stem>_OP20.NC`. Returns their paths.

    A stem that ends in _INCOMPLETE or _FAILED puts a warning in the header."""
    check_values(records)
    c.check_records(records)
    tools = {r["t"]: r for r in records if r["rec"] == "tool"}
    setups = {r["id"]: r for r in records if r["rec"] == "setup"}
    ops = []
    for r in records:
        if r["rec"] == "op":
            ops.append((r, []))
        elif r["rec"] in ("rapid", "line", "arc", "cycle"):
            ops[-1][1].append(r)
    groups = [(s, list(g)) for s, g in itertools.groupby(ops, key=lambda o: o[0]["setup"])]
    if len({s for s, _ in groups}) != len(groups):
        raise ValueError("the operations of a setup must follow each other: a setup cannot be returned to")
    path = Path(path)
    stem = path.stem if path.suffix.lower() == ".nc" else path.name
    warning = [w for end, w in WARNINGS.items() if stem.endswith(end)]
    done = [(path.with_name(f"{stem}_OP{s * 10}.NC"), _Program(records[0], setups[s], tools, g, warning).text()) for s, g in groups]
    for p, t in done:                                       # nothing is written unless every setup is good
        p.write_bytes(t.encode("ascii"))
    return [p for p, _ in done]


def _stock_box(stock):
    """(low, high) corners of the raw stock in the PART frame."""
    if "dia" in stock:
        r, z = stock["dia"] / 2, stock["z"]
        return [-r, -r, min(z)], [r, r, max(z)]
    return stock["min"], stock["max"]


class _Program:
    def __init__(self, program, setup, tools, ops, warning):
        self.warning = warning
        self.part, self.setup, self.tools, self.ops = program["part"], setup, tools, ops
        self.stock = program["stock"]
        low, high = _stock_box(self.stock)
        corners = [c.frames.point(setup["setup_from_part"], p) for p in itertools.product(*zip(low, high))]
        self.box = np.min(corners, axis=0), np.max(corners, axis=0)
        self.out, self.seq, self.b, self.c, self.plane = [], 100, None, None, None

    def add(self, *lines):
        self.out += lines

    def text(self):
        self.header()
        previous = None
        for i, (op, moves) in enumerate(self.ops):
            following = self.ops[i + 1][0] if i + 1 < len(self.ops) else None
            try:
                self.operation(op, moves, previous, following)
            except ValueError as e:
                raise ValueError(f"operation {op['n']} ({op['name']}): {e}") from None
            previous = op
        self.add("M30", "", "%")
        return "\r\n".join(self.out) + "\r\n"

    # ---- the frame of a program

    def header(self):
        low, high = self.box
        span = [f"{a}{num(l)} TO {num(h)}" for a, l, h in zip("XYZ", low, high)]
        if "dia" in self.stock:
            bore = f" BORE {num(self.stock['bore'])}" if "bore" in self.stock else ""
            span = [f"DIA {num(self.stock['dia'])}{bore}", span[2]]
        self.add("%", "O0000 ( UPPER TURRET )", f"(PART - {text(self.part)})", *self.warning, "(CNC-IDENTIFIER - GENERIC FANUC MILL TURN)",
                 "(NOT PROVEN - SIMULATE AND DRY RUN FIRST)", f"(SETUP - {self.setup['id']})",
                 f"(STOCK - {self.stock['form'].replace('_', ' ').upper()} {' '.join(span)})",
                 "(UNITS - MM, Z0 IS THE FINISHED FACE TOWARDS THE TOOL)")
        if any(op["mode"] == "turn" for op, _ in self.ops):
            self.add("(B ANGLE AND SPINDLE DIRECTION OF TURNING TOOLS ARE ASSUMED - CHECK)")
        for t in dict.fromkeys(op["t"] for op, _ in self.ops):
            self.add(self.tool_line(t, "DIA - ", "INSERT - "))
        self.add("G28 U0. V0.", "G28 W0.")

    def tool_line(self, t, dia, insert):
        tool = self.tools[t]
        if t > 999:
            raise ValueError(f"tool number {t} has more than 3 digits")
        turning = tool["kind"].endswith(("_od", "_id")) or tool["kind"] == "cutoff"
        size = insert + text(tool.get("insert", tool["catalogue"])) if turning else dia + f"{round(tool.get('dia', 0), 3):g}"
        if tool["kind"] == "dovetail_cutter":
            if not {"dia", "angle", "flute_len"} <= set(tool):
                raise ValueError(f"tool {t} ({tool['name']}): a dovetail cutter needs its dia, angle and flute_len")
            measured = tool.get("info", {}).get("measured_dia")        # over the rounded tip; `dia` is where the edges would meet
            tip = f"TIP R{plain(tool['corner_r'])}, " if tool.get("corner_r") else ""
            size = (dia + (f"{plain(measured)} MEASURED, " if measured else "") + f"{plain(tool['dia'])} AT SHARP CORNER, {tip}"
                    f"ANGLE {plain(tool['angle'])}, CONE HEIGHT {plain(tool['flute_len'])}")
        return f"(T{t:03d}{t:03d} | {text(tool['name'])} |  {size})"

    # ---- one operation

    def operation(self, op, moves, previous, following):
        self.op, self.tool, self.turn = op, self.tools[op["t"]], op["mode"] == "turn"
        self.spindle = "R11" if self.turn else "R12"
        self.oblique = not self.turn and 0 < round(op["plane"]["B"], 3) < 90
        self.last, self.motion, self.feed_word, self.feed_mode = {}, None, None, None
        self.check_op(moves)
        same = previous is not None and self.keeps_tool(previous, op)
        notes = [f"(NOTE - {text(n)})" for n in op.get("info", {}).get("notes", [])]
        if same:
            self.add("", f"(OPERATION # {op['n']})", f"({text(op['name'])})", *notes, "G00 G28 U0. V0.")
        else:
            self.add("", f"N{self.seq}", f"(OPERATION # {op['n']})", f"({text(op['name'])})", *notes, "G00 G28 U0. V0.",
                     self.tool_line(op["t"], "DIA. -  ", "INSERT -  "), "M34" if self.turn else "M35", "G54", self.tool_call())
            self.seq += 10
        new_speed = not same or self.speed(op) != self.speed(previous)
        start = self.parked(moves[0]["p"])
        if self.turn:
            self.start_turning(start or moves[0]["p"], same, new_speed)
        else:
            self.start_milling(start or moves[0]["p"], same, new_speed)
        if start:
            self.go("G00", moves[0]["p"])
        for r in moves[1:]:
            getattr(self, r["rec"])(r)
        end = self.parked(moves[-1]["p"])
        if end:
            self.go("G00", end)
        if op["plane"]["B"] and not self.turn:
            self.add("G69.1")
        if following is None or not self.keeps_tool(op, following):
            self.add("G00 G28 U0. V0.", f"M05 {self.spindle}")
            if following and following["mode"] == "turn" and not self.turn:
                self.add("M90", "M34")
            self.add("M01")

    @staticmethod
    def keeps_tool(a, b):
        return a["t"] == b["t"] and a["mode"] == b["mode"]

    @staticmethod
    def speed(op):
        """What the spindle does; the hand of a turning tool is assumed: M04 in every grooving op of the references."""
        turn = "M04" if op["type"] in ("od_groove", "id_groove") else "M03"
        return turn, op.get("css"), op.get("max_rpm"), op.get("rpm")

    def check_op(self, moves):
        op, kinds = self.op, {r["rec"] for r in moves}
        if op["type"] in ("od_thread", "id_thread"):
            raise ValueError("thread turning needs G76, which the neutral records cannot describe yet; G01 would not follow the spindle")
        if self.turn:
            if op["plane"]["B"] or op["plane"]["C"]:
                raise ValueError("a turning operation cannot have a tilted plane")
            if any(abs(r["p"][1]) > 1e-6 for r in moves if "p" in r) or any(
                    math.hypot(*xy) > 1e-6 for r in moves for xy in r.get("at", [])):
                raise ValueError("a turning operation must stay at Y0, and its drills on the axis")
            self.drills = "cycle" in kinds
            if self.drills and "arc" in kinds:
                raise ValueError("arcs and drilling cycles in one turning operation need two planes")
        elif not 0 <= op["plane"]["B"] <= 90:
            raise ValueError(f"B{op['plane']['B']:g} is outside 0 to 90, the range seen in the reference programs")
        if "css" in op and not (self.turn and "max_rpm" in op):
            raise ValueError("constant surface speed is for turning only, and needs max_rpm")
        if "rpm" in op and round(op["rpm"]) < 1:
            raise ValueError("the speed rounds to zero")

    def tool_call(self):
        """T<current> T<next tool of this program, after the last one the first> M6 D<offset>"""
        order = [op["t"] for op, _ in self.ops]
        here = next(i for i, (op, _) in enumerate(self.ops) if op is self.op)
        t = order[here]
        ahead = next((n for n in order[here:] + order if n != t), None)
        return f"T{t:03d} " + (f"T{ahead:03d} " if ahead else "") + f"M6 D{t:03d}"

    def parked(self, p):
        """None when the way from `p` to the home position is free; otherwise a point above the raw stock.

        The home position lies outside in +X, so any height above the stock along the tool axis is free."""
        low, high = self.box
        if self.turn:
            radius = self.stock["dia"] / 2 if "dia" in self.stock else math.hypot(*np.maximum(-low, high)[:2])
            top, free = high[2], p[0] > radius or p[2] > high[2]
        else:
            plane, sides = self.op["plane"], list(zip(low, high))
            if "dia" in self.stock:                         # round: C does not matter, its highest line is at Y0
                plane, sides[1] = {**plane, "C": 0}, [0]
            m = c.frames.plane_from_setup(plane)
            top = max(c.frames.point(m, q)[2] for q in itertools.product(*sides))
            free = p[2] > top
        return None if free else [p[0], p[1], math.ceil(top + PARK)]

    def turn_head(self, b, cc=None):
        """Bring B and C to their angles, with the clamps released, away from the part."""
        cc = None if cc is None else round(cc % 360, 3) % 360
        new_b = b != self.b
        if new_b and self.b is not None:
            self.add("G00 G28 W0.")
        off, on = ["M107"] * new_b + ["M90"] * (cc is not None), ["M106"] * new_b + ["M89"] * (cc is not None)
        words = [f"B{num(b)}"] * new_b + ([f"C{num(cc)}"] if cc is not None else [])
        if words:
            self.add(" ".join(off), "G00 " + words[0], *words[1:], " ".join(on))
        self.b, self.c = b, cc

    def start_turning(self, p, same, new_speed):
        op = self.op
        plane = "G17" if self.drills else "G18"             # a cycle drills along the axis across its plane
        if not same or plane != self.plane:
            self.add(plane)
        self.plane = plane
        if new_speed:
            rpm = op.get("rpm")
            if "css" in op:                                 # the speed that css gives at the approach diameter
                rpm = min(op["max_rpm"], 1000 * op["css"] / (math.pi * max(2 * abs(p[0]), 1e-3)))
            self.add(f"G97 S{round(rpm)} {self.speed(op)[0]} {self.spindle}")
        self.turn_head(float(self.tool.get("info", {}).get("B", TURN_B.get(self.tool["kind"], 0.0))))
        self.motion = "G00"
        self.add(f"G00 Y0. Z{num(p[2])}", f"X{num(2 * p[0])}")
        self.set(p)
        if new_speed and "css" in op:
            self.add(f"G92 S{int(op['max_rpm'])}", f"G96 S{round(op['css'])} {self.spindle}")

    def start_milling(self, p, same, new_speed):
        plane = self.op["plane"]
        if not same:
            self.add(f"G97 S{round(self.op['rpm'])} M03 {self.spindle}", "M248")
        elif new_speed:
            self.add(f"S{round(self.op['rpm'])} M03 {self.spindle}")
        if not same or (plane["B"], round(plane["C"] % 360, 3) % 360) != (self.b, self.c):
            self.turn_head(plane["B"], plane["C"])
        m = c.frames.invert(c.frames.plane_from_setup({"B": plane["B"], "C": 0}))
        x, y, z = c.frames.point(m, p)                      # machine axes: Z first while X is home, then X Y
        self.motion = "G00"
        self.add(f"G00 G17 Z{num(z)}", f"X{num(x)} Y{num(y)}")
        if plane["B"]:
            self.add(f"G68.1 X0. Y0. Z0. I0. J1. K0. R{num(plane['B'])}", f"G00 X{num(p[0])} Y{num(p[1])} Z{num(p[2])}")
        self.set(p)

    # ---- moves

    def rounded(self, p):
        """The point as the control will have it."""
        k = 2 if self.turn else 1
        return [round(k * p[0], 3) / k, round(p[1], 3), round(p[2], 3)]

    def set(self, p):
        """Remember the position: exact, rounded, and as the words that need not be repeated."""
        self.exact, self.at = p, self.rounded(p)
        self.last = {"X": num((2 if self.turn else 1) * p[0]), "Y": num(p[1]), "Z": num(p[2])}

    def go(self, code, p, f=None, extra=""):
        """One move. In an oblique plane a rapid needs two machine axes, which G00 may run at their own rates: it is fed."""
        if code == "G00" and self.oblique:
            code, f = "G01", "F" + num(RAPID_FEED)
        before = self.last
        self.set(p)
        words = [a + v for a, v in self.last.items() if v != before[a]]
        if not words:
            return
        if extra:
            words.append(extra)
        if f is not None:
            words += [f] * (f != self.feed_word)
            self.feed_word = f
        head = [code] * (code != self.motion)
        self.motion = code
        self.add(" ".join([*self.mode_word(f), *head, *words]))

    def mode_word(self, f):
        """G94 or G95 before the first cut of an operation."""
        if f is None or self.feed_mode:
            return []
        self.feed_mode = "G95" if self.turn and self.op["feed_unit"] == "mm/rev" else "G94"
        return [self.feed_mode]

    def feed(self, f):
        if f > MAX_FEED[self.op["feed_unit"]]:
            raise ValueError(f"feed {f:g} is too high for {self.op['feed_unit']}")
        if not self.turn and self.op["feed_unit"] == "mm/rev":
            f *= round(self.op["rpm"])                      # the references mill and drill in mm/min only
        if round(f, 3) <= 0:
            raise ValueError("the feed rounds to zero")
        if self.oblique and round(f, 3) == RAPID_FEED:
            f -= 1                                          # that feed means a rapid here
        return "F" + num(f)

    def rapid(self, r):
        self.go("G00", r["p"])

    def line(self, r):
        self.go("G01", r["p"], self.feed(r["f"]))

    def arc(self, r):
        """Split at the quadrants, as the references are; I J K run from the rounded start to the centre."""
        if r["axis"] != ("y" if self.turn else "z"):
            raise ValueError(f"an arc about {r['axis']} is not possible in {self.op['mode']} mode")
        u, v, w = (2, 0, 1) if self.turn else (0, 1, 2)     # seen from the + end of the axis: Z X in G18, X Y in G17
        start, end, centre = self.exact, r["p"], r["centre"]
        s, e, m = ([p[u], p[v]] for p in (start, end, centre))
        r0, r1 = math.dist(s, m), math.dist(e, m)
        if abs(r0 - r1) > 0.01 or min(r0, r1) < 0.001:
            raise ValueError(f"arc to {end}: radius {r0:.4f} at its start and {r1:.4f} at its end")
        a0, turn = sweep(s, e, m, r["ccw"])
        way = math.copysign(1, turn)
        quarter = math.floor(way * a0 / (math.pi / 2)) + 1
        parts = [(k * math.pi / 2 - way * a0) / abs(turn) for k in range(quarter, quarter + 5)]
        margin = 0.005 / (r0 * abs(turn))                   # a quadrant this close to an end is not worth a cut
        code, f, done = "G03" if r["ccw"] else "G02", self.feed(r["f"]), 0.0
        for t in [*(t for t in parts if margin < t < 1 - margin), 1.0]:
            p = list(end)
            if t < 1:
                a, rad = a0 + t * turn, r0 + t * (r1 - r0)
                p[u], p[v], p[w] = m[0] + rad * math.cos(a), m[1] + rad * math.sin(a), start[w] + t * (end[w] - start[w])
            a, b = [self.at[u], self.at[v]], self.rounded(p)
            to_centre = self.centre(a, [b[u], b[v]], m, (t - done) * turn)
            if to_centre is None:
                self.go("G01", p, f)                        # shorter than the rounding: a line
            else:
                i, j = to_centre[::-1] if self.turn else to_centre
                self.go(code, p, f, f"I{num(i)} {'K' if self.turn else 'J'}{num(j)}")
            done = t

    @staticmethod
    def centre(a, b, m, turn):
        """The step from a to the centre m in whole 0.001 mm, such that the radius at b agrees; None for a tiny arc."""
        if a == b:
            return None
        found = []
        for du, dv in itertools.product((0, -0.001, 0.001), repeat=2):
            i, j = round(m[0] - a[0] + du, 3), round(m[1] - a[1] + dv, 3)
            error = abs(math.hypot(i, j) - math.hypot(a[0] + i - b[0], a[1] + j - b[1]))
            found.append((error > ARC_ERROR / 2, abs(du) + abs(dv), error, i, j))
        _, _, error, i, j = min(found)
        if math.hypot(i, j) < 0.001 or abs(sweep(a, b, [a[0] + i, a[1] + j], turn > 0)[1]) > math.pi:
            return None
        if error > ARC_ERROR:
            raise ValueError(f"arc about {m}: its radius cannot be written within {ARC_ERROR} mm")
        return i, j

    def cycle(self, r):
        """R0. as in the references: the tool feeds from, and returns to, the height it has before the cycle.

        The control goes from hole to hole with G00, so in an oblique plane every hole is a cycle of its own."""
        if self.oblique and len(r["at"]) > 1:
            for xy in r["at"]:
                self.cycle({**r, "at": [xy]})
            return
        clear, bottom, first = r["clear"], r["bottom"], r["at"][0]
        if clear <= bottom:
            raise ValueError("a cycle must feed downwards")
        x, y, z = self.exact
        self.go("G00", [*first, z] if z >= clear else [x, y, clear])
        self.go("G00", [*first, clear])
        f, q = self.feed(r["f"]), ""
        if r["kind"] == "tap":
            f, q = self.tap_feed(r), f" Q{TAP_Q}"
        elif r["kind"] != "ream":                           # Q in microns; a plain drill goes down in one peck
            if r["kind"] == "peck" and "peck" not in r:
                raise ValueError("a peck cycle needs its peck")
            depth = math.ceil(round(1000 * (clear - bottom), 3)) + 1
            q = f" Q{min(depth, max(1, round(1000 * r['peck']))) if r['kind'] == 'peck' else depth}"
        mode = self.mode_word(f)
        self.add(*mode, f"{CYCLES[r['kind']]} Z{num(bottom)} R0.{q} {f}")
        for xy in r["at"][1:]:
            before = self.last
            self.set([*xy, clear])
            self.add(" ".join(a + self.last[a] for a in "XY" if self.last[a] != before[a] or self.last == before) + q)
        self.add("G80")
        self.motion, self.feed_word = None, None

    def tap_feed(self, r):
        pitch = r.get("pitch", self.tool.get("pitch"))
        if not pitch or "rpm" not in self.op:
            raise ValueError("a tap needs its pitch and a constant rpm")
        per_minute = self.op["feed_unit"] == "mm/min"
        if abs(r["f"] / (pitch * (self.op["rpm"] if per_minute else 1)) - 1) > 0.01:
            raise ValueError(f"tapping feed {r['f']:g} {self.op['feed_unit']} does not follow the pitch {pitch:g}")
        return "F" + num(pitch * (round(self.op["rpm"]) if per_minute or not self.turn else 1))
