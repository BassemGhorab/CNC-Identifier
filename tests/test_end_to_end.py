"""From the .stp to the text of the G-code, through the real command line, checked by an independent simulation."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

from cncid import cli

ROOT = Path(__file__).parent.parent
PARTS = {"T01": "T01_motor_shaft", "M01": "M01_mounting_plate"}


@pytest.fixture(scope="module")
def programs(tmp_path_factory):
    out = tmp_path_factory.mktemp("nc")
    for short, name in PARTS.items():
        assert cli.main([str(ROOT / f"samples/parts/{name}.stp"), "-o", str(out / short)]) == 0
    return out


def simulate(folder):
    r = subprocess.run([sys.executable, str(ROOT / "tests/nc_check.py"), str(folder)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def test_tool_notes_reach_the_operator(programs):
    """The shaft's finishing insert leaves R0.4 in a sharp corner; the report and the program must both say so."""
    assert "note: leaves R0.4" in (programs / "T01/report.txt").read_text()
    assert "(NOTE - LEAVES R0.4" in (programs / "T01/T01_motor_shaft_OP10.NC").read_text().upper()


def test_gcode_makes_both_parts(programs):
    code, text = simulate(programs)
    assert code == 0, text


@pytest.mark.parametrize("file, old, new, complaint", [
    ("M01/M01_mounting_plate_OP10.NC", "Z-10. F343", "Z-10.1 F343", "cut too deep"),
    ("T01/T01_motor_shaft_OP10.NC", "X28.6 ", "X28.4 ", "gouge"),
])
def test_the_check_itself_catches_a_wrong_number(programs, tmp_path, file, old, new, complaint):
    for f in programs.glob("*/*.NC"):
        (tmp_path / f.parent.name).mkdir(exist_ok=True)
        text = f.read_text()
        if f == programs / file:
            assert old in text
            text = text.replace(old, new)
        (tmp_path / f.parent.name / f.name).write_text(text)
    code, text = simulate(tmp_path)
    assert code and re.search(f"{complaint}.*BAD", text), text


def test_failed_simulation_writes_no_gcode(tmp_path, monkeypatch, capsys):
    from cncid import verify
    real = verify.run
    monkeypatch.setattr(verify, "run", lambda *a: {**real(*a), "passed": False, "safe": False})
    (tmp_path / "T01_motor_shaft_OP10.NC").write_text("left over from an earlier run")
    (tmp_path / "someone_elses.NC").write_text("not ours")
    assert cli.main([str(ROOT / "samples/parts/T01_motor_shaft.stp"), "-o", str(tmp_path)]) == 1
    assert [f.name for f in tmp_path.glob("*.NC")] == ["someone_elses.NC"] and "NO G-CODE WRITTEN" in capsys.readouterr().out


def test_an_impossible_operation_is_skipped_and_reported(tmp_path, monkeypatch, capsys):
    from cncid.toolpath import turning
    real, seen = turning.make, []

    def make(op, assignment, tool, job):
        seen.append([o["id"] for o in job["plan"]["operations"]])
        if op["type"] == "od_groove":
            raise ValueError("no way in")
        return real(op, assignment, tool, job)
    monkeypatch.setattr(turning, "make", make)
    assert cli.main([str(ROOT / "samples/parts/T01_motor_shaft.stp"), "-o", str(tmp_path)]) == 2
    text = capsys.readouterr().out
    assert "NOT CUT op 4: no way in" in text and "INCOMPLETE" in text
    assert 4 in seen[3] and 4 not in seen[4]
    names = sorted(f.name for f in tmp_path.glob("*.NC"))
    assert names == ["T01_motor_shaft_INCOMPLETE_OP10.NC", "T01_motor_shaft_INCOMPLETE_OP20.NC"]
    assert "(INCOMPLETE" in (tmp_path / names[0]).read_text()


def test_l_shaped_part_leaves_room_for_the_holder(tmp_path):
    """The side of an angle is an L: the counterbores in its foot are open to a short cutter, beside a tall leg."""
    import build
    from cad import box, cut, drill, fuse
    from cncid import pipeline
    angle = fuse(box(-30, 30, -25, 25, -80, -66), box(18, 30, -25, 25, -66, 0))
    angle = cut(angle, *[drill(d, (-14, y, -66), (0, 0, -1), h) for y in (-14, 14) for d, h in ((5.5, 15), (10, 5.5))])
    build.write_step(build.clean(angle), tmp_path / "angle.stp", "MM", "AP214IS")
    r = pipeline.run(tmp_path / "angle.stp", tmp_path / "out")
    assert not r["tools"]["refused"] and r["verify"]["passed"]


@pytest.mark.parametrize("name, text", [("missing.stp", None), ("not_step.stp", "hello")])
def test_a_bad_file_gives_a_sentence_not_a_traceback(tmp_path, capsys, name, text):
    if text:
        (tmp_path / name).write_text(text)
    assert cli.main([str(tmp_path / name), "-o", str(tmp_path / "out")]) == 1
    assert f"{name} could not be processed: " in capsys.readouterr().err


def test_a_fault_in_one_operation_does_not_lose_the_part(tmp_path, monkeypatch, capsys):
    from cncid.toolpath import turning
    real = turning.make
    monkeypatch.setattr(turning, "make", lambda op, *a: None.oops if op["type"] == "od_groove" else real(op, *a))
    assert cli.main([str(ROOT / "samples/parts/T01_motor_shaft.stp"), "-o", str(tmp_path)]) == 2
    assert "NOT CUT op 4: internal fault in od_groove: AttributeError" in capsys.readouterr().out


def test_a_partial_cut_is_kept_and_reported(tmp_path, monkeypatch, capsys):
    from cncid.toolpath import turning
    real = turning.make

    def make(op, *a):
        moves = real(op, *a)
        if op["type"] == "od_groove":
            error = ValueError("0.1 mm stays in the groove")
            error.moves = moves
            raise error
        return moves
    monkeypatch.setattr(turning, "make", make)
    assert cli.main([str(ROOT / "samples/parts/T01_motor_shaft.stp"), "-o", str(tmp_path)]) == 0
    assert "PARTLY CUT op 4: 0.1 mm stays in the groove" in capsys.readouterr().out
    assert "(OD_GROOVE)" in (tmp_path / "T01_motor_shaft_OP10.NC").read_text()


def test_a_stage_that_crashes_gives_the_other_orientation_a_chance(tmp_path, monkeypatch, capsys):
    from cncid import planning
    real, calls = planning.make_plan, []

    def once(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RecursionError("deep")
        return real(*a, **k)
    monkeypatch.setattr(planning, "make_plan", once)
    assert cli.main([str(ROOT / "samples/parts/M02_bearing_block.stp"), "-o", str(tmp_path)]) in (0, 2)
    assert "second choice, because the first failed: deep" in capsys.readouterr().out
    monkeypatch.setattr(planning, "make_plan", lambda *a, **k: None.oops)
    assert cli.main([str(ROOT / "samples/parts/M02_bearing_block.stp"), "-o", str(tmp_path)]) == 1
    assert "internal fault: AttributeError" in capsys.readouterr().err and "Traceback" in (tmp_path / "fault.txt").read_text()
    assert not list(tmp_path.glob("*.NC"))
