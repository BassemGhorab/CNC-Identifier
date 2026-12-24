"""Output stage. Entry point: write_cnci(records, path); write_gcode(records, path) -> [paths]; read_gcode(path) -> records"""
from pathlib import Path

from .. import contracts as c
from .reader import read_gcode
from .writer import check_values, write_gcode

__all__ = ["read_gcode", "write_cnci", "write_gcode"]


def write_cnci(records, path):
    """The neutral toolpath, one JSON record per line; refuses records that break the contract."""
    check_values(records)
    c.check_records(records)
    c.save(Path(path).with_suffix(".cnci"), records)
