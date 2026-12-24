"""Geometry stage. Entry point: load(path, axis=None) -> Part"""
from pathlib import Path

import numpy as np

from .. import contracts as c
from .measure import Mesh, box_of, describe, faces_of, moved, volume_and_centroid
from .orient import Solid, orient, parse_axis
from .step import GeometryError, read

__all__ = ["GeometryError", "load"]


def load(path, axis=None):
    """Read a .stp file and put the part on the machine: Z along its main axis, Z0 on the finished front face.

    `axis` ("X", "-Z", "0,1,1", in the file's coordinates) is the direction the front faces, instead of the automatic choice."""
    try:
        wanted = None if axis is None else parse_axis(axis)
    except ValueError as e:
        raise GeometryError(str(e)) from None
    shape, source, info, warnings = read(path)
    volume, centroid = volume_and_centroid(shape)
    faces = faces_of(shape)
    size = float(np.linalg.norm(np.ptp(box_of(shape), axis=0)))
    solid = Solid(shape, faces, [describe(f) for f in faces], Mesh(shape, faces, size), volume, centroid)
    rotation, on_axis, radius, orientation = orient(solid, wanted)

    lo, hi = box_of(moved(shape, rotation))
    zero = [*((lo + hi)[:2] / 2 if on_axis is None else (rotation @ on_axis)[:2]), hi[2]]
    placed = moved(shape, rotation, zero)
    faces = faces_of(placed)
    records = [_record(i, f) for i, f in enumerate(faces, 1)]
    low, high = _box(np.array([lo, hi]) - zero)
    envelope = {"kind": "box", "min": low, "max": high}
    if on_axis is not None:
        r = _num(radius)
        envelope = {"kind": "cylinder", "min": [-r, -r, low[2]], "max": [r, r, high[2]], "radius": r}
    if "runner_up" in orientation:
        orientation["runner_up"]["axis_in_file"] = _num(orientation["runner_up"]["axis_in_file"], 9)
    orientation["confidence"] = round(orientation["confidence"], 2)
    data = {"contract": "part/1", "id": Path(path).stem, "source": source,
            "file_from_part": _num(np.column_stack([rotation.T, rotation.T @ zero]), 12),
            "envelope": envelope, "orientation": orientation, "volume": round(volume, 6),
            "area": round(sum(d["area"] for d in records), 4), "faces": records, "info": info}
    if warnings:
        data["warnings"] = warnings
    return c.Part(c.check("part", data), placed, {d["id"]: f for d, f in zip(records, faces)})


def _num(v, digits=6):
    """Rounded plain numbers, without -0.0."""
    return (np.round(np.asarray(v, float), digits) + 0.0).tolist()


def _box(b):
    return [_num(b[0]), _num(b[1])]


def _record(i, face):
    d = describe(face)
    out = {"id": f"f{i}", "surface": d["surface"], "area": round(d["area"], 4), "box": _box(box_of(face))}
    for k in ("normal", "axis", "origin", "radius", "minor_radius", "half_angle"):
        if k in d:
            out[k] = _num(d[k], 9 if k in ("normal", "axis") else 6)
    return {**out, **{k: d[k] for k in ("outward", "info") if k in d}}
