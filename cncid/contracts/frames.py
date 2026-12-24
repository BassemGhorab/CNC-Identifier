"""The coordinate frames and the only maths that converts between them.

FILE   the coordinates stored in the .stp
PART   Z = main axis, Z0 = finished front face, material at Z <= 0, mm. part.json, features.json, plan.json
SETUP  the same convention for the side being machined: Z0 = the finished face that points at the tool.
       plan.json gives setup_from_part for every setup. Setup 1 is normally the PART frame itself
PLANE  a setup seen by a tilted tool, given by {"B": degrees, "C": degrees}. Toolpath coordinates are in this frame.
       C turns the part so that part angle C faces +X; B tilts the tool from +Z towards +X.
       B0 C0 = the setup frame. B90 C30 = a radial feature at 30 degrees, tool axis pointing outwards along +Z_local

Matrices are 3x4 (rotation | shift) as nested lists or arrays; `a_from_b` maps b coordinates to a coordinates.
"""
import math

import numpy as np

IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]


def compose(a_from_b, b_from_c):
    a, b = np.asarray(a_from_b, float), np.asarray(b_from_c, float)
    return np.hstack([a[:, :3] @ b[:, :3], a[:, :3] @ b[:, 3:] + a[:, 3:]])


def invert(a_from_b):
    a = np.asarray(a_from_b, float)
    return np.hstack([a[:, :3].T, -a[:, :3].T @ a[:, 3:]])


def point(a_from_b, p):
    a = np.asarray(a_from_b, float)
    return a[:, :3] @ np.asarray(p, float) + a[:, 3]


def vector(a_from_b, v):
    return np.asarray(a_from_b, float)[:, :3] @ np.asarray(v, float)


def flip(length):
    """setup_from_part for the back side of a part of this length: turned over about X."""
    return [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, -float(length)]]


def plane_from_setup(plane):
    """Rotation of a tilted plane; the G68.1 rule of docs/OUTPUT_FORMAT.md, after the C rotation."""
    b, c = math.radians(plane["B"]), math.radians(plane["C"])
    turn = np.array([[math.cos(c), math.sin(c), 0], [-math.sin(c), math.cos(c), 0], [0, 0, 1.0]])
    tilt = np.array([[math.cos(b), 0, -math.sin(b)], [0, 1.0, 0], [math.sin(b), 0, math.cos(b)]])
    return np.hstack([tilt @ turn, np.zeros((3, 1))])


def plane_for(direction):
    """The plane whose tool cuts along `direction` (unit vector INTO the material, in the setup frame)."""
    x, y, z = (-float(v) for v in direction)
    b = math.degrees(math.acos(max(-1.0, min(1.0, z))))
    c = 0.0 if math.hypot(x, y) < 1e-9 else math.degrees(math.atan2(y, x)) % 360.0
    return {"B": round(b, 6) + 0.0, "C": round(c, 6) % 360.0}


def plane_from_part(setup, plane):
    """part coordinates -> toolpath coordinates, for one operation of a plan."""
    return compose(plane_from_setup(plane), setup["setup_from_part"])
