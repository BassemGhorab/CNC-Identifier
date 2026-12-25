"""The Output stage: G-code format, and that what is written reads back as the same moves."""
import copy
import math
import random
import re
from pathlib import Path

import pytest

from cncid import contracts as c
from cncid import output
from cncid.output.words import num
from cncid.tooling import catalogue

EXAMPLES = Path(__file__).parent.parent / "examples"
REFERENCE = Path("/home/user/matrixpost/REFERENCES/Verification/Ibarmia4000/Input")
needs_reference = pytest.mark.skipif(not REFERENCE.is_dir(), reason="the reference programs are not here")
TOOLS = {"em": {"kind": "end_mill", "dia": 10}, "drill": {"kind": "drill", "dia": 8}, "tap": {"kind": "tap", "dia": 6, "pitch": 1},
         "od": {"kind": "turn_od", "insert": "DNMG 15 06 08"}, "bar": {"kind": "turn_id", "insert": "CCMT 09 T3 04"},
         "dove": {k: v for k, v in next(t for t in catalogue.tools() if t["catalogue"] == "DOVETAIL_45_D40").items() if k != "catalogue"},
         "inch": {"kind": "drill", "name": "D5.159_DRILL_13/64", "dia": 5.159375}}
T = {k: i for i, k in enumerate(TOOLS, 1)}


# ---- helpers

def rapid(*p):
    return {"rec": "rapid", "p": list(p)}


def line(*p, f=500):
    return {"rec": "line", "p": list(p), "f": f}


def arc(p, centre, ccw, axis="z", f=500):
    return {"rec": "arc", "p": list(p), "centre": list(centre), "axis": axis, "ccw": ccw, "f": f}


def cycle(kind, at, clear=2, bottom=-12.5, f=300, **more):
    return {"rec": "cycle", "kind": kind, "clear": clear, "bottom": bottom, "f": f, "at": at, **more}


def op(tool, moves, mode="mill", setup=1, B=0, C=0, unit=None, type=None, **speed):
    head = {"rec": "op", "name": "OP", "type": type or ("contour_finish" if mode == "mill" else "od_finish"), "mode": mode, "setup": setup,
            "features": ["F1"], "t": T[tool], "plane": {"B": B, "C": C}, "feed_unit": unit or ("mm/min" if mode == "mill" else "mm/rev")}
    return [head | (speed or {"rpm": 3000}), *moves, {"rec": "end_op"}]


def program(*ops, stock=None):
    stock = stock or {"form": "round_bar", "dia": 60, "z": [2, -102]}
    ops = copy.deepcopy(ops)
    for i, o in enumerate(ops, 1):
        o[0]["n"] = i
    return [{"rec": "program", "contract": "cnci/1", "part": "P1", "units": "mm", "stock": stock},
            {"rec": "setup", "id": 1, "setup_from_part": c.frames.IDENTITY, "spindle": "main"},
            {"rec": "setup", "id": 2, "setup_from_part": c.frames.flip(100), "spindle": "main"},
            *[{"rec": "tool", "t": i, "catalogue": k, "name": k.upper(), **TOOLS[k]} for k, i in T.items()], *sum(ops, [])]


def write(records, tmp_path):
    return output.write_gcode(records, tmp_path / "P1.NC")


def body(path):
    return path.read_bytes().decode("ascii").split("\r\n")


def turned(start, end, centre, ccw):
    """Swept angle, always positive, by a formula of its own."""
    a, b = (complex(p[0] - centre[0], p[1] - centre[1]) for p in (start, end))
    angle = math.atan2((a.conjugate() * b).imag, (a.conjugate() * b).real) * (1 if ccw else -1)
    return angle % math.tau if abs(b - a) > 1e-4 else math.tau


def walk(records):
    """[(op, moves)] with cycles written out, arcs about one centre joined, and moves that go nowhere left out."""
    ops, at = [], None
    for r in records:
        kind = r["rec"]
        if kind == "op":
            ops.append((r, []))
            at = None
        if kind == "cycle":
            for xy in r["at"]:
                ops[-1][1].extend([("rapid", [*xy, r["clear"]]), (r["kind"], [*xy, r["bottom"]], r["f"]), ("rapid", [*xy, r["clear"]])])
            at = [*r["at"][-1], r["clear"]]
        if kind not in ("rapid", "line", "arc"):
            continue
        moves = ops[-1][1]
        if kind == "arc":
            u, v = (0, 1) if r["axis"] == "z" else (2, 0)
            mid = [r["centre"][u], r["centre"][v]]
            a = turned([at[u], at[v]], [r["p"][u], r["p"][v]], mid, r["ccw"])
            if moves[-1][0] == "arc" and math.dist(moves[-1][3], mid) < 0.004 and moves[-1][4] == r["ccw"]:
                a += moves.pop()[5]
            moves.append(("arc", r["p"], r["f"], mid, r["ccw"], a))
        else:
            moves.append((kind, r["p"], *([r["f"]] if kind == "line" else [])))
        at = r["p"]
    return [(o, [m for i, m in enumerate(ms) if not (m[0] == "rapid" and i and math.dist(m[1], ms[i - 1][1]) < 1e-3)]) for o, ms in ops]


def assert_same(records, paths):
    read = [r for p in paths for r in c.check_records(output.read_gcode(p))]
    want, got = walk(records), walk(read)
    assert len(want) == len(got)
    for (a, x), (b, y) in zip(want, got):
        assert [a[k] for k in ("n", "t", "mode", "setup")] == [b[k] for k in ("n", "t", "mode", "setup")]
        assert b["plane"]["B"] == pytest.approx(a["plane"]["B"], abs=1e-3)
        assert abs((b["plane"]["C"] - a["plane"]["C"] + 180) % 360 - 180) < 1e-3
        assert (a.get("css"), a.get("rpm")) == (b.get("css"), b.get("rpm")) and a["feed_unit"] == b["feed_unit"]
        assert [m[0] for m in x] == [m[0] for m in y]
        for m, n in zip(x, y):
            assert n[1] == pytest.approx(m[1], abs=1e-3), (m, n)
            assert n[2:3] == pytest.approx(m[2:3], abs=1e-3)
            if m[0] == "arc":
                assert n[3] == pytest.approx(m[3], abs=2e-3) and m[4] == n[4]
                assert n[5] == pytest.approx(m[5], abs=1e-2)


# ---- the same moves come back

@pytest.mark.parametrize("ident", ["T01_motor_shaft", "M01_mounting_plate"])
def test_examples_round_trip(ident, tmp_path):
    records = c.load(EXAMPLES / ident / f"{ident}.cnci")
    paths = output.write_gcode(records, tmp_path / f"{ident}.NC")
    assert [p.name for p in paths] == [f"{ident}_OP10.NC"]
    assert_same(records, paths)
    output.write_cnci(records, tmp_path / "again.cnci")
    assert c.load(tmp_path / "again.cnci") == records


def test_arcs_everywhere(tmp_path):
    """Random arcs, both ways round, milling (helical too) and turning, and full circles from any angle."""
    rnd, mill, turn = random.Random(7), [rapid(40, 0, 30)], [rapid(60, 0, 5)]
    for i in range(300):
        cx, cy, r = rnd.uniform(-50, 50), rnd.uniform(-50, 50), rnd.choice([0.2, 0.4, 3, 12, 40])
        a, sweep = rnd.uniform(0, 7), rnd.uniform(0.02, math.tau) if i % 4 else math.tau
        ccw = rnd.random() < 0.5
        b = a + (sweep if ccw else -sweep)
        z0, z1 = rnd.uniform(-20, 0), rnd.uniform(-20, 0)
        mill += [line(cx + r * math.cos(a), cy + r * math.sin(a), z0),
                 arc([cx + r * math.cos(b), cy + r * math.sin(b), z1], [cx, cy, z0], ccw)]
        turn += [line(70 + cx + r * math.sin(a), 0, cy + r * math.cos(a), f=0.2),
                 arc([70 + cx + r * math.sin(b), 0, cy + r * math.cos(b)], [70 + cx, 0, cy], ccw, "y", 0.2)]
    records = program(op("em", [*mill, rapid(40, 0, 30)]), op("od", [*turn, rapid(60, 0, 5)], "turn", css=200, max_rpm=2500))
    paths = write(records, tmp_path)
    assert_same(records, paths)
    at, arcs = None, 0
    for r in output.read_gcode(paths[0]):                   # as printed: one radius per arc, at most a quarter turn, never closed
        if r["rec"] == "arc":
            u, v = (0, 1) if r["axis"] == "z" else (2, 0)
            s, e, m = ([q[u], q[v]] for q in (at, r["p"], r["centre"]))
            assert s != e and abs(math.dist(s, m) - math.dist(e, m)) < 0.002
            assert turned(s, e, m, r["ccw"]) < math.pi / 2 + 0.1
            arcs += 1
        at = r.get("p", at)
    assert arcs > 1000


def test_quadrants_of_a_full_circle_and_helix(tmp_path):
    records = program(op("em", [rapid(40, 0, 10), line(5, 0, 0), arc([5, 0, -4], [0, 0, 0], True), arc([5, 0, -4], [0, 0, -4], False), rapid(40, 0, 10)]))
    text = body(write(records, tmp_path)[0])
    i = text.index("G03 X0. Y5. Z-1. I-5. J0.")
    assert text[i:i + 8] == ["G03 X0. Y5. Z-1. I-5. J0.", "X-5. Y0. Z-2. I0. J-5.", "X0. Y-5. Z-3. I5. J0.", "X5. Y0. Z-4. I0. J5.",
                             "G02 X0. Y-5. I-5. J0.", "X-5. Y0. I0. J5.", "X0. Y5. I5. J0.", "X5. Y0. I0. J-5."]


def test_tilted_tap_same_tool_and_two_setups(tmp_path):
    c1, c2 = 2 / 3, 359.99999
    records = program(
        op("em", [rapid(-20, 3, 45), rapid(-20, 3, 32), line(-20, 3, 25), line(-60, 8, 25), rapid(-60, 8, 45)], B=90, C=30),
        op("em", [rapid(20, 0, 50), line(20, 1, 20), rapid(20, 1, 50)], B=45, C=c1),
        op("em", [rapid(20, 0, 50), line(20, 1, 19), rapid(20, 1, 50)], B=45, C=c1, rpm=2500),
        op("tap", [rapid(5, 5, 20), cycle("tap", [[5, 5], [5, -5], [-5, -5]], f=500, pitch=1), rapid(-5, -5, 20)], rpm=500, C=c2),
        op("drill", [rapid(0, 0, 20), cycle("drill", [[0, 0]], f=0.1, bottom=-40.0004), rapid(0, 0, 20)], "turn", type="drill", rpm=900),
        op("od", [rapid(40, 0, 5), line(20, 0, 0, f=.2), rapid(40, 0, 5)], "turn", css=250, max_rpm=1800),
        op("od", [rapid(35, 0, 5), line(20, 0, -10, f=.1), rapid(35, 0, 5)], "turn", css=250, max_rpm=1800),
        op("od", [rapid(35, 0, 5), line(20, 0, -10, f=.1), rapid(35, 0, 5)], "turn", rpm=700),
        op("drill", [rapid(9, 0, 20), cycle("peck", [[9, 0], [9, 0.0001], [9, 1]], peck=3), rapid(9, 1, 20)], setup=2))
    paths = write(records, tmp_path)
    assert [p.name for p in paths] == ["P1_OP10.NC", "P1_OP20.NC"]
    assert_same(records, paths)
    first, second = (body(p) for p in paths)
    ops = "\n".join(first).split("(OPERATION # ")
    assert "T001 T003 M6 D001" in ops[1] and "M01" not in ops[1] and "G69.1" in ops[1]
    assert ops[2].startswith("2)\n(OP)\nG00 G28 U0. V0.\nG00 G28 W0.\nM107 M90\nG00 B45.\nC.667\nM106 M89\n")
    assert "M6" not in ops[2]
    assert ops[3].startswith("3)\n(OP)\nG00 G28 U0. V0.\nS2500 M03 R12\nG00 G17 Z")
    assert "C0." in ops[4] and "G84 Z-12.5 R0. Q3000 F500.\nY-5. Q3000\nX-5. Q3000\nG80" in ops[4] and ops[4].count("M90\nM34\nM01") == 1
    assert "G17\nG97 S900 M03 R11" in ops[5] and "G95\nG83 Z-40. R0. Q42002 F.1\nG80" in ops[5]
    assert "G97 S995 M03 R11" in ops[6] and "G92 S1800\nG96 S250 R11" in ops[6]
    assert ops[7].startswith("7)\n(OP)\nG00 G28 U0. V0.\nG00 Y0. Z5.\nX70.\nG95 G01")
    assert "G97 S700 M03 R11" in ops[8] and "G96" not in ops[8]
    assert "T002 M6 D002" in second and "(T001001 | EM |  DIA - 10)" not in second and "(STOCK - ROUND BAR DIA 60. Z-102. TO 2.)" in second


def test_ends_below_the_top_of_the_stock_get_a_retract(tmp_path):
    records = program(op("em", [rapid(-45, 0, -5), line(45, 20, -5), rapid(45, 40, -5)]),
                      op("bar", [rapid(10, 0, 1), line(10, 0, -9, f=.1), rapid(9, 0, 1)], "turn", css=100, max_rpm=1500))
    text = "\n".join(body(write(records, tmp_path)[0]))
    assert "G00 G17 Z12.\nX-45. Y0.\nZ-5." in text and "G00 Y40.\nZ12.\nG00 G28 U0. V0." in text
    assert "G00 Y0. Z12.\nX20.\nG92 S1500\nG96 S100 R11\nZ1.\n" in text and "G00 X18. Z1.\nZ12.\nG00 G28" in text


def test_dovetail_cutter_and_inch_drill(tmp_path):
    """The size of the cone is in the header and at the tool call, and the reader finds kind and sizes again."""
    cut = [rapid(-50, 10, 40), rapid(-50, 10, -8), line(50, 10, -8, f=250), rapid(50, 10, 40)]
    records = program(op("dove", cut, type="dovetail_mill"), op("dove", [rapid(*p["p"][:2], 40) if p["p"][2] == 40 else {**p, "p": [*p["p"][:2], 25]} for p in cut],
                                                               type="dovetail_mill", B=35, C=90),
                      op("inch", [rapid(3, 0, 20), cycle("peck", [[3, 0], [-3, 0]], peck=2.5), rapid(-3, 0, 20)], type="drill"))
    paths = write(records, tmp_path)
    assert_same(records, paths)
    lines = body(paths[0])
    cone = "40 MEASURED, 40.5657 AT SHARP CORNER, TIP R0.2, ANGLE 45, CONE HEIGHT 10)"
    for s in (f"(T006006 | D40_DOVETAIL_45 |  DIA - {cone}", f"(T006006 | D40_DOVETAIL_45 |  DIA. -  {cone}",
              "(T007007 | D5.159_DRILL_13/64 |  DIA - 5.159)", "(T007007 | D5.159_DRILL_13/64 |  DIA. -  5.159)"):
        assert lines.count(s) == 1
    inch = next(r for r in output.read_gcode(paths[0]) if r["rec"] == "tool" and r["t"] == T["inch"])
    assert (inch["kind"], inch["name"], inch["dia"]) == ("drill", "D5.159_DRILL_13/64", 5.159)
    output.write_cnci(records, tmp_path / "again.cnci")
    assert c.load(tmp_path / "again.cnci") == records
    del next(r for r in records if r.get("kind") == "dovetail_cutter")["angle"]
    with pytest.raises(ValueError, match="D40_DOVETAIL_45.*needs its dia, angle"):
        write(records, tmp_path)


def test_every_dovetail_cutter_of_the_catalogue_reads_back(tmp_path):
    """Measured size, sharp corner, tip, angle and height come back exactly; no comment is longer than the references' 127."""
    cutters = [t for t in catalogue.tools() if t["kind"] == "dovetail_cutter"]
    assert cutters
    for t in cutters:
        records = clear_op(line(0, 0, 0), tool="dove", type="dovetail_mill")
        i = next(i for i, r in enumerate(records) if r.get("kind") == "dovetail_cutter")
        records[i] = {"rec": "tool", "t": T["dove"], **t}
        path, = write(records, tmp_path)
        got = next(r for r in output.read_gcode(path) if r["rec"] == "tool")
        assert {k: got[k] for k in ("kind", "name", "dia", "corner_r", "angle", "flute_len")} == {
            k: t[k] for k in ("kind", "name", "dia", "corner_r", "angle", "flute_len")}
        assert got["info"]["measured_dia"] == t["info"]["measured_dia"] and max(map(len, body(path))) <= 127


def test_reader_knows_every_rotating_tool_of_the_catalogue_by_its_name():
    from cncid.output.reader import _Reader
    for t in catalogue.tools():
        if not t["kind"].endswith(("_od", "_id")) and t["kind"] != "cutoff":
            assert _Reader.make_tool(1, t["name"], size=f"{t['dia']:g}")["kind"] == t["kind"], t["name"]


# ---- format

def test_expected_program(tmp_path):
    """Line by line as 11-1.NC writes a finishing pass and a radial hole; numbers worked out by hand."""
    records = program(
        op("od", [rapid(32, 0, 5), rapid(18.5, 0, 1), line(19.5, 0, 0, f=.15), arc([20, 0, -.5], [19.5, 0, -.5], True, "y", .15),
                  line(20, 0, -30, f=.15), rapid(32, 0, 5)], "turn", css=200, max_rpm=2000),
        op("drill", [rapid(12, 0, 60), cycle("peck", [[12, 0], [20, 4]], clear=32, bottom=15.25, f=240, peck=2.5), rapid(20, 4, 60)], B=90, C=30, rpm=2400))
    text = body(write(records, tmp_path)[0])
    assert text[text.index("G28 W0."):] == """G28 W0.

N100
(OPERATION # 1)
(OP)
G00 G28 U0. V0.
(T004004 | OD |  INSERT -  DNMG 15 06 08)
M34
G54
T004 T002 M6 D004
G18
G97 S995 M03 R11
M107
G00 B45.
M106
G00 Y0. Z5.
X64.
G92 S2000
G96 S200 R11
X37. Z1.
G95 G01 X39. Z0. F.15
G03 X40. Z-.5 I0. K-.5
G01 Z-30.
G00 X64. Z5.
G00 G28 U0. V0.
M05 R11
M01

N110
(OPERATION # 2)
(OP)
G00 G28 U0. V0.
(T002002 | DRILL |  DIA. -  8)
M35
G54
T002 T004 M6 D002
G97 S2400 M03 R12
M248
G00 G28 W0.
M107 M90
G00 B90.
C30.
M106 M89
G00 G17 Z-12.
X60. Y0.
G68.1 X0. Y0. Z0. I0. J1. K0. R90.
G00 X12. Y0. Z60.
Z32.
G94
G83 Z15.25 R0. Q2500 F240.
X20. Y4. Q2500
G80
G00 Z60.
G69.1
G00 G28 U0. V0.
M05 R12
M01
M30

%
""".split("\n")


def test_bytes_and_numbers(tmp_path):
    records = c.load(EXAMPLES / "M01_mounting_plate/M01_mounting_plate.cnci")
    records[0]["part"] = "Pl\u00e4tte (rev 1)"
    first, again = (output.write_gcode(records, tmp_path / n)[0].read_bytes() for n in ("a.NC", "b"))
    assert first == again and first.isascii()
    assert first.count(b"\n") == first.count(b"\r\n") == first.count(b"\r")
    lines = first.decode().split("\r\n")
    assert lines[0] == lines[-2] == "%" and lines[-4] == "M30" and "(PART - Platte rev 1)" in lines
    assert "(NOT PROVEN - SIMULATE AND DRY RUN FIRST)" in lines
    for s in lines:
        assert s.count("(") == s.count(")") <= 1
        for axis, v in re.findall(r"([XYZIJKBCRF])(\S+)", re.sub(r"\(.*\)", "", s)):
            assert axis == "R" and v in ("11", "12") or re.fullmatch(r"-?([1-9]\d*|0)\.|-?([1-9]\d*)?\.\d{0,2}[1-9]", v), s
    assert [num(v) for v in (65, -.566, -.0004, .05, 100, 10.05, 0.9996, -0.9996, 323.52)] == \
        ["65.", "-.566", "0.", ".05", "100.", "10.05", "1.", "-1.", "323.52"]


def shape(s):
    return re.sub(r"-?\d*\.\d*|(?<=[SQTDN])\d+", "#", s)


@needs_reference
def test_every_line_has_a_shape_that_the_references_use(tmp_path):
    known = {shape(re.sub(r" F\S+$", "", s)) for p in REFERENCE.iterdir() for s in p.read_text(encoding="ascii", errors="replace").splitlines()}
    known.add("G00 G28 W#")                                 # ours: Z home before the head tilts
    for ident in ("T01_motor_shaft", "M01_mounting_plate"):
        for s in body(output.write_gcode(c.load(EXAMPLES / ident / f"{ident}.cnci"), tmp_path / "x.NC")[0]):
            assert s.startswith("(") or shape(re.sub(r" F\S+$", "", s)) in known, s


# ---- refusals

def clear_op(*moves, tool="em", mode="mill", **more):
    return program(op(tool, [rapid(40, 0, 20), *moves, rapid(40, 0, 20)], mode, **more))


@pytest.mark.parametrize("records, why", [
    (clear_op(line(0, 0, math.nan)), "not a number"),
    (clear_op(line(0, 0, 0, f=math.inf)), "not a number"),
    (clear_op(line(0, 2500, 0)), "beyond"),
    (clear_op(cycle("drill", [[0, 9999]])), "beyond"),
    (clear_op({"rec": "line", "p": [0, 0, 0]}), "'f' is a required"),
    (clear_op(line(0, 0, 0, f=1e-5)), "rounds to zero"),
    (clear_op(line(0, 0, 0, f=300), unit="mm/rev"), "too high"),
    (clear_op(line(0, 0, 0), feed="x"), "Additional"),
    (clear_op(line(0, 0, 0), css=100), "constant surface speed"),
    (clear_op(line(5, 0, 0), arc([0, 6, 0], [0, 0, 0], True)), "radius"),
    (clear_op(line(5, 0, 0), arc([-5, 0, 0], [0, 0, 0], True, "y")), "not possible"),
    (clear_op(cycle("tap", [[0, 0]], f=300, pitch=1), tool="tap"), "does not follow the pitch"),
    (clear_op(cycle("drill", [[0, 0]], clear=2, bottom=3)), "downwards"),
    (clear_op(line(0, 0, 0), B=120), r"operation 1 \(OP\): B120"),
    (clear_op(line(0, 1, 0, f=.1), tool="od", mode="turn"), "Y0"),
    (clear_op(line(9, 0, -9, f=1), tool="od", mode="turn", type="od_thread"), "G76"),
    (program(*[op("em", [rapid(40, 0, 20), rapid(41, 0, 20)], setup=s) for s in (1, 2, 1)]), "returned to"),
])
def test_refused(records, why, tmp_path):
    with pytest.raises(ValueError, match=why):
        write(records, tmp_path)
    assert not list(tmp_path.iterdir())


def test_no_speed_is_refused(tmp_path):
    records = clear_op(line(0, 0, 0))
    del next(r for r in records if r["rec"] == "op")["rpm"]
    with pytest.raises(ValueError, match="no speed"):
        write(records, tmp_path)
    with pytest.raises(ValueError, match="no speed"):
        output.write_cnci(records, tmp_path / "x.cnci")


# ---- complete parts: turning and milling mixed, many planes

HOME = (400.0, 300.0, 500.0)


def machine_walk(path, radius, front):
    """A second look at the text, without the reader: machine axes, clamps, spindles, and the ways from and to home.

    Home is far out in +X. A way outside a tilted plane may take its axes in any order, so its whole box must miss the raw bar."""
    pos, turn, running, tilt, held, b, seen = [None] * 3, None, None, None, set(), 0.0, set()

    def miss(a, z):
        low, high = [min(v) for v in zip(a, z)], [max(v) for v in zip(a, z)]
        return low[2] > front or math.hypot(max(low[0], -high[0], 0), max(low[1], -high[1], 0)) > radius

    for s in body(path):
        s = re.sub(r"\(.*?\)", "", s)
        words = {a: float(v) for a, v in re.findall(r"([XYZBCSR])(-?[\d.]+)", s)}
        codes = set(re.findall(r"[GM]\d+(?:\.\d)?", s))
        if codes & {"M34", "M35"}:
            assert running is None and ("M35" in codes or "C" not in held)      # the main spindle must be free to turn
            turn = "M34" in codes
        if codes & {"M03", "M04"}:
            assert words["R"] == (11 if turn else 12)
            running = words["R"]
        if "M05" in codes:
            assert words["R"] == running
            running = None
        held = (held | {a for m, a in (("M106", "B"), ("M89", "C")) if m in codes}) - {a for m, a in (("M107", "B"), ("M90", "C")) if m in codes}
        if {"B", "C"} & set(words):
            assert pos[0] == HOME[0] and pos[1] == HOME[1] and tilt is None and not held & set(words), s
            assert "B" not in words or pos[2] == HOME[2]
            b = words.get("B", b)
            seen |= {"B", "C"} & set(words)
        if "G28" in codes:
            assert tilt is None
            to = [HOME[i] if a in s else pos[i] for i, a in enumerate("UVW")]
            assert None in pos or miss(pos, to), s
            pos = to
        elif "G68.1" in codes:
            tilt = c.frames.plane_from_setup({"B": b, "C": 0})
            assert words["R"] == b
            here = c.frames.point(tilt, pos)
        elif "G69.1" in codes:
            pos, tilt = list(c.frames.point(c.frames.invert(tilt), here)), None
        elif "G80" not in codes and {"X", "Y", "Z"} & set(words):
            assert held == ({"B"} if turn else {"B", "C"})
            at = here if tilt is not None else pos
            to = [words.get(a, at[i]) if a in words else at[i] for i, a in enumerate("XYZ")]
            if turn and "X" in words:
                to[0] /= 2
            if "G83" in codes or "G84" in codes or "G85" in codes:
                to = at                                     # back to the height before it
            if tilt is not None:
                assert at[0] != HOME[0]
                here = to
            else:
                assert HOME[0] not in (at[0], to[0]) or miss(at, to), s
                pos = to
    assert running is None and pos[:2] == list(HOME[:2])
    return seen


def mixed(rnd, n):
    """A long random mill-turn job in one setup on a bar of 60: many planes in a row and back to turning."""
    ops = []
    for _ in range(n):
        kind = rnd.choice(["turn", "groove", "mill", "mill", "drill", "tap", "axis"])
        B, C = rnd.choice([0, 0, 45, 90, 90, round(rnd.uniform(1, 89), 3)]), rnd.choice([0, 30, 270, round(rnd.uniform(0, 360), 3)])
        x, y, up = round(rnd.uniform(-20, 20), 3), round(rnd.uniform(-20, 20), 3), 48
        if kind == "turn":
            tool, r = rnd.choice(["od", "bar"]), rnd.uniform(5, 25)
            ops.append(op(tool, [rapid(33, 0, 5), rapid(r, 0, 3), line(r, 0, -20, f=.2), line(r + 1, 0, -20, f=.2), rapid(r + 1, 0, 3), rapid(33, 0, 5)],
                          "turn", **rnd.choice([{"rpm": 900}, {"css": 200, "max_rpm": 2500}])))
        elif kind == "groove":
            ops.append(op("od", [rapid(33, 0, 5), rapid(33, 0, -30), line(25, 0, -30, f=.05), rapid(33, 0, -30)], "turn", type="od_groove", rpm=900))
        elif kind == "mill":
            ops.append(op("em", [rapid(x, y, up), line(x, y, 20), arc([x, y, 18], [x + 3, y, 20], True), line(x + 9, y, 18), rapid(x + 9, y, up)],
                          type=rnd.choice(["area_rough", "area_finish", "t_slot_mill", "surface_finish", "waterline_finish"]), B=B, C=C))
        elif kind == "axis":
            ops.append(op("drill", [rapid(0, 0, 20), cycle("peck", [[0, 0]], peck=4), rapid(0, 0, 20)], type="drill"))
        else:
            how = {"f": 500, "pitch": 1} if kind == "tap" else {}
            ops.append(op(kind, [rapid(x, y, up), cycle(kind, [[x, y], [y, x], [x, -y - 1]], clear=40, bottom=20, **how), rapid(x, -y - 1, up)],
                          type=kind, B=B, C=C, rpm=500))
    return program(*ops)


@pytest.mark.parametrize("seed", range(4))
def test_mill_turn_sequences(seed, tmp_path):
    records = mixed(random.Random(seed), 60)
    paths = write(records, tmp_path)
    assert_same(records, paths)
    assert machine_walk(paths[0], 30, 2) == {"B", "C"}


def test_first_and_last_way_in_a_tilted_plane_miss_the_part(tmp_path):
    """Points beside the bar and below its top: at B90 the extra retract is one axis, between B0 and B90 it feeds."""
    moves = [rapid(5, 45, 0), line(5, 20, 0), rapid(5, 45, 0)]
    paths = write(program(op("em", moves, B=90, C=10), op("em", moves, B=30)), tmp_path)
    machine_walk(paths[0], 30, 2)
    ninety, thirty = "\n".join(body(paths[0])).split("(OPERATION # ")[1:]
    assert "G00 X5. Y45. Z40.\nZ0.\nG94 G01 Y20." in ninety and "G00 Y45.\nZ40.\nG69.1" in ninety
    assert "G00 X5. Y45. Z27.\nG94 G01 Z0. F5000.\nY20. F500.\nY45. F5000.\nZ27.\nG69.1" in thirty


def test_rapids_in_an_oblique_plane_are_fed(tmp_path):
    """No G00 between the entry and G69.1, one cycle per hole, and a cutting feed of 5000 stays a cut."""
    records = program(
        op("em", [rapid(5, 0, 50), rapid(5, 0, 40), line(5, 0, 20, f=5000), line(9, 0, 20, f=300), rapid(9, 0, 40), rapid(20, 9, 40),
                  line(20, 9, 20, f=300), rapid(20, 9, 50)], B=30),
        op("drill", [rapid(5, 0, 50), cycle("peck", [[5, 0], [30, 0]], clear=35, bottom=9, peck=4), rapid(30, 0, 50)], type="drill", B=60),
        op("tap", [rapid(5, 0, 50), cycle("tap", [[5, 0], [30, 0]], clear=35, bottom=9, f=5000, pitch=1), rapid(30, 0, 50)], type="tap", B=60, rpm=5000))
    mill, drill, tap = "\n".join(body(write(records, tmp_path)[0])).split("(OPERATION # ")[1:]
    assert "G00 X5. Y0. Z50.\nG94 G01 Z40. F5000.\nZ20. F4999.\nX9. F300.\nZ40. F5000.\nX20. Y9.\nZ20. F300.\nZ50. F5000.\nG69.1" in mill
    assert "G94 G01 Z35. F5000.\nG83 Z9. R0. Q4000 F300.\nG80\nG01 X30. F5000.\nG83 Z9. R0. Q4000 F300.\nG80\nG01 Z50. F5000.\nG69.1" in drill
    assert "G84 Z9. R0. Q3000 F5000.\nG80\nG01 X30. F5000.\nG84" in tap
    for s in (mill, drill, tap):
        assert "G00" not in s.split("G68.1")[1].split("G69.1")[0].split("\n", 2)[2]
    next(r for r in records if r["rec"] == "line")["f"] = 4999
    assert_same(records, [tmp_path / "P1_OP10.NC"])


def test_tilted_tap_and_drill_on_the_axis_with_the_live_tool(tmp_path):
    text = "\n".join(body(write(program(
        op("tap", [rapid(10, 0, 60), cycle("tap", [[10, 0], [20, 0]], clear=35, bottom=18, f=250, pitch=1), rapid(20, 0, 60)], type="tap", B=90, C=100, rpm=250),
        op("drill", [rapid(0, 0, 20), cycle("peck", [[0, 0]], peck=4), rapid(0, 0, 20)], type="drill"), ), tmp_path)[0]))
    assert "G68.1 X0. Y0. Z0. I0. J1. K0. R90.\nG00 X10. Y0. Z60.\nZ35.\nG94\nG84 Z18. R0. Q3000 F250.\nX20. Q3000\nG80\nG00 Z60.\nG69.1" in text
    assert "M35\nG54\nT002 T003 M6 D002\nG97 S3000 M03 R12\nM248\nG00 G28 W0.\nM107 M90\nG00 B0.\nC0.\nM106 M89\nG00 G17 Z20.\nX0. Y0.\nZ2.\nG94\nG83" in text


@pytest.mark.parametrize("end, warning", [("", None), ("_INCOMPLETE", "(INCOMPLETE - MATERIAL IS LEFT, SEE REPORT)"), ("_FAILED", "(FAILED SIMULATION - DO NOT RUN)")])
def test_header_says_what_the_simulation_found(end, warning, tmp_path):
    path, = output.write_gcode(clear_op(line(0, 0, 0)), tmp_path / f"P1{end}.NC")
    lines = body(path)
    assert path.name == f"P1{end}_OP10.NC" and lines[2] == "(PART - P1)"
    assert [s for s in lines if "INCOMPLETE" in s or "FAILED" in s] == ([warning] if warning else [])


def test_long_surface_path(tmp_path):
    """Every point of a long path arrives; time is not asserted, a run of 60000 lines took 2 s to write and 0.3 s to read."""
    path = [line(-30 + i % 200 * .3, -30 + i // 200 * .6, -5 + 3 * math.sin(i / 40), f=900) for i in range(8000)]
    records = clear_op(*path, type="surface_finish")
    assert_same(records, write(records, tmp_path))


# ---- the reader on the real programs

@needs_reference
def test_reader_walks_the_reference_programs():
    for name, n_ops in (("11-1.NC", 33), ("O7709.nc", 50), ("O7710.NC", 25)):
        records = output.read_gcode(REFERENCE / name)
        assert len({r["n"] for r in records if r["rec"] == "op"}) >= n_ops - 5
        at = None
        for r in records:
            if r["rec"] == "arc":
                u, v = (0, 1) if r["axis"] == "z" else (2, 0)
                a, b = (math.hypot(q[u] - r["centre"][u], q[v] - r["centre"][v]) for q in (at, r["p"]))
                assert abs(a - b) < 0.002
            at = r.get("p", at)
    holes = [r for r in output.read_gcode(REFERENCE / "11-1.NC") if r["rec"] == "cycle"]
    assert holes[0]["at"][1] == pytest.approx(holes[3]["at"][1], abs=1e-3)      # C340 X65 is the hole at X61.08 Y-22.231
