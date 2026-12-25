"""Random but realistic machined parts, to stress the whole program.

    python tests/random_parts.py --seeds 1-200 --out DIR --jobs 3 [--family c]    make the parts and run cncid on each
    python tests/random_parts.py --report DIR                                     the summary of everything in DIR again
    python tests/random_parts.py --check --seeds 1-300                            the generator alone, with statistics

Within one VERSION a seed always gives the same part; VERSION is raised when seeds may give other parts, and it is printed
with the results. The family follows from the seed (ORDER, over and over), and --family keeps the seeds of that family.

Families: a shafts and pins; b discs, flanges, pulleys, bushings, rings; c mill-turn: a or b with holes, flats, keyways;
d plates and blocks; e brackets, channels, clevises, ribs, housings. In random_shapes.py: f turned outlines with arcs; g milled
shapes; h mill-turn with a small round part; i mixtures of these, every fourth or fifth part.

RULES. Every part can be made on a mill-turn machine with standard tools in two setups:
 1. Straight tools only, from the axis, the sides (B90, any C) or tilted between. No dovetails, T-slots, inner keyways, lofts.
 2. Vertical inner corners have a radius of 2 mm or more. Sharp inner corners only where a wall meets a floor, or turned.
 3. Milled depth at most 4 x the largest catalogue cutter that fits the corners and the narrowest passage, counted from the
    highest wall that the holder would touch.
 4. Slots, milled ring grooves and gaps between bosses 5 mm or wider. Walls and floors 2 mm or thicker, also between any two
    holes, pockets or flats; they meet only where one starts in the other or a hole comes out square in a flat wall.
 5. Holes at most 8 x diameter deep, and a drill that sticks out 8 x diameter + 10 mm brings its holder past every wall.
 6. Bores: 12 mm or more when stepped or flat-bottomed, each step at most 4 x its diameter from its mouth. Smaller or deeper
    ones are plain drilled holes, at most 8 x diameter, or go right through, at most 8 x diameter. Inner grooves lie within
    20 mm of the mouth in bores under 20 mm, else within 2.5 x diameter and 60 mm. A radial hole that opens into a bore stays
    its radius plus 1 mm clear of the bore's floors, steps, chamfers and grooves.
 7. Shafts are at most 10 x their largest diameter long. A recess between larger diameters is 6 mm or wider and at most 15 mm
    and 2 x its width deep. Outside grooves are 1.1 mm or wider, at most 2 x their width deep (belt grooves: DIN 2211), and
    6 mm from a shoulder of more than 2 mm. The shoulder beside an undercut stands at most 15 mm above the undercut's floor.
 8. One valid solid, no face under 0.05 mm2, no edge under 0.05 mm, and every feature is still there at the end.
Rules 1 to 4 and 8 are also measured on the finished solid: `reach` asks of many points of the surface whether a cutter of a
catalogue diameter, seen as a bundle of lines and not as one, stands there free with its holder 4 x its diameter + 8 mm up (a
drill: 8 x + 10 mm), and `reach_corner` asks the same of sharp inner corners. Turned outlines are asked in random_shapes.
Version 1: families a to e. Version 2: f to i, and the measured reach for all families. A drawing that breaks one is thrown away and drawn again; the
reasons are counted in the description under "rejected" (whole parts) and "no_room" (single features).
"""
import argparse
import collections
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "samples"))
from OCP.Bnd import Bnd_Box  # noqa: E402
from OCP.BRep import BRep_Tool  # noqa: E402
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface  # noqa: E402
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common  # noqa: E402
from OCP.BRepBndLib import BRepBndLib  # noqa: E402
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform  # noqa: E402
from OCP.BRepCheck import BRepCheck_Analyzer  # noqa: E402
from OCP.BRepClass3d import BRepClass3d_SolidClassifier  # noqa: E402
from OCP.BRepExtrema import BRepExtrema_DistShapeShape  # noqa: E402
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet  # noqa: E402
from OCP.BRepGProp import BRepGProp  # noqa: E402
from OCP.BRepMesh import BRepMesh_IncrementalMesh  # noqa: E402
from OCP.GCPnts import GCPnts_AbscissaPoint  # noqa: E402
from OCP.GeomAbs import (GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_SurfaceOfRevolution,  # noqa: E402
                         GeomAbs_Torus)  # noqa: E402
from OCP.gp import gp_Ax1, gp_Ax3, gp_Dir, gp_Lin, gp_Pnt, gp_Trsf, gp_Vec  # noqa: E402
from OCP.GProp import GProp_GProps  # noqa: E402
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector  # noqa: E402
from OCP.ShapeAnalysis import ShapeAnalysis_Surface  # noqa: E402
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED, TopAbs_SOLID  # noqa: E402
from OCP.TopLoc import TopLoc_Location  # noqa: E402
from OCP.TopoDS import TopoDS  # noqa: E402

from build import explore, volume, write_step  # noqa: E402
from cad import _corner, box, clean, cut, fuse, prism, turned  # noqa: E402

as_face, as_edge = (getattr(TopoDS, f"{k}_s", None) or getattr(TopoDS, k) for k in ("Face", "Edge"))   # by OCP version
sys.modules.setdefault("random_parts", sys.modules[__name__])                # random_shapes imports this very module
VERSION = 2                                                 # raise it when a seed may give another part than before
FAMILIES = "abcdefghi"
ORDER = "afgibhcifgdihe"                                    # the family of seeds 1, 2, 3 ...; every fourth or fifth is a mixture (i)
MILLS = (4, 5, 6, 8, 10, 12, 16, 20)
RADII = (2, 2.5, 3, 4, 5, 6, 8, 10)
STD = (6, 8, 10, 12, 14, 15, 16, 17, 18, 20, 22, 24, 25, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 55, 60, 65, 70, 75, 80, 85, 90,
       100, 110, 120, 130, 140, 150, 160)
TAP_DRILLS = (2.5, 3.3, 4.2, 5, 6.8, 8.5, 10.2, 12, 14)
CLEARANCE = (3.4, 4.5, 5.5, 6.6, 9, 11, 13.5)
DOWELS = (3, 4, 5, 6, 8, 10, 12)
CBORE = ((3.4, 6.5, 3.4), (4.5, 8, 4.6), (5.5, 10, 5.7), (6.6, 11, 6.8), (9, 15, 9), (11, 18, 11), (13.5, 20, 13))  # DIN 974
CSINK = ((3.4, 6.6), (4.5, 9), (5.5, 11), (6.6, 13), (9, 17.2), (11, 21.5))                                       # DIN 74, 90 deg
CIRCLIP = {10: (9.6, 1.1), 12: (11.5, 1.1), 14: (13.4, 1.1), 15: (14.3, 1.1), 16: (15.2, 1.1), 17: (16.2, 1.1), 18: (17, 1.3),
           20: (19, 1.3), 22: (21, 1.3), 24: (22.9, 1.3), 25: (23.9, 1.3), 28: (26.6, 1.6), 30: (28.6, 1.6), 32: (30.3, 1.6),
           35: (33, 1.6), 38: (36, 1.85), 40: (37.5, 1.85), 42: (39.5, 1.85), 45: (42.5, 1.85), 48: (45.5, 1.85), 50: (47, 2.15),
           55: (52, 2.15), 60: (57, 2.15), 65: (62, 2.65), 70: (67, 2.65), 75: (72, 2.65), 80: (76.5, 2.65)}      # DIN 471
CIRCLIP_ID = {12: (12.5, 1.1), 14: (14.6, 1.1), 15: (15.7, 1.1), 16: (16.8, 1.1), 18: (19, 1.1), 20: (21, 1.1), 22: (23, 1.1),
              24: (25.2, 1.3), 25: (26.2, 1.3), 28: (29.4, 1.3), 30: (31.4, 1.3), 32: (33.7, 1.3), 35: (37, 1.6), 40: (42.5, 1.85),
              42: (44.5, 1.85), 45: (47.5, 1.85), 47: (49.5, 1.85), 50: (53, 2.15), 55: (58, 2.15), 60: (63, 2.15),
              65: (68, 2.65), 70: (73, 2.65), 75: (78, 2.65), 80: (83.5, 2.65)}                                   # DIN 472
KEYS = ((12, 17, 5, 3), (17, 22, 6, 3.5), (22, 30, 8, 4), (30, 38, 10, 5), (38, 44, 12, 5), (44, 50, 14, 5.5), (50, 58, 16, 6),
        (58, 65, 18, 7), (65, 75, 20, 7.5), (75, 85, 22, 9))                                                      # DIN 6885
KEY_LENGTHS = (10, 12, 14, 16, 18, 20, 22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 70, 80)
ACROSS_FLATS = (8, 10, 12, 13, 14, 16, 17, 19, 22, 24, 27, 30, 32, 36, 41, 46, 50, 55, 60, 65, 70, 75)
CENTRES = ((1.6, 3.35), (2, 4.25), (2.5, 5.3), (3.15, 6.7), (4, 8.5), (5, 10.6))                                  # DIN 332 A
BELTS = ((9.7, 11, (34, 38)), (12.7, 14, (34, 38)), (16.3, 17.5, (34, 38)))                                       # SPZ SPA SPB
TAN59 = math.tan(math.radians(59))

# Every option a part can have. --check and the tests look whether each one occurs.
OPTIONS = {
    "a": """shaft hill|shaft free|chamfer|fillet|large radius|round nose|taper|circlip groove|outer groove|undercut|centre holes|
        blind drilled bore|through drilled bore|stepped bore|flat bore|bores from both ends|bore chamfer|inner groove""",
    "b": """flange|pulley|bushing|ring|cover|hub front|hub back|recess|ring groove|belt groove|outer groove|bolt circle|
        lightening holes|stepped bore|through bore|bore chamfer|inner groove|chamfer|fillet""",
    "c": """on a shaft|on a disc|radial blind holes|radial holes into the bore|cross hole|one flat|two flats|hex|square|
        flat with hole|keyway|open keyway|slot across the face|cross slot|tilted hole|eccentric pin|axial holes""",
    "d": """plate|block|sharp outline|rounded outline|chamfered outline|obround outline|notched outline|step|corner notch|boss|
        closed pocket|round pocket|open pocket|through pocket|pocket with island|pocket in pocket|pocket floor radius|slot|
        through hole|blind hole|counterbore|countersink|chamfered hole|hole row|hole grid|hole circle|top edge chamfer|
        bottom edge chamfer|side hole|side pocket|angled face|hole in angled face|bottom pocket|hole in pocket floor""",
    "e": """angle bracket|channel|clevis|pillow block|housing|ribbed plate|tee|rib|inner fillet|rounded ends|cross bore|
        through hole|blind hole|counterbore|countersink|corner posts|cover holes|wall bore|slot"""}
OPTIONS = {k: tuple(" ".join(s.split()) for s in v.split("|")) for k, v in OPTIONS.items()}


NO_PART = (IndexError, ValueError, ZeroDivisionError)       # an empty choice or impossible sizes: draw again, but count it


class Reject(Exception):
    """The whole drawing is thrown away."""


class Miss(Exception):
    """This feature does not fit here; try another place."""


# ---------------------------------------------------------------------------------------------------------- vectors

def add(p, d, k=1.0):
    return (p[0] + d[0] * k, p[1] + d[1] * k, p[2] + d[2] * k)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def neg(v):
    return (-v[0], -v[1], -v[2])


def xyz(p):
    return (p.X(), p.Y(), p.Z())


class Frame:
    """A place on the part: origin on the surface, n out of the material, x along it. Local z is n, the tool cuts at z < 0."""

    def __init__(self, o, n, x):
        self.o, self.n, self.x, self.y = o, n, x, cross(n, x)

    def at(self, u, v, w=0.0):
        return tuple(self.o[i] + u * self.x[i] + v * self.y[i] + w * self.n[i] for i in range(3))

    def moved(self, u, v, w=0.0, turn=0.0):
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        return Frame(self.at(u, v, w), self.n, tuple(c * a + s * b for a, b in zip(self.x, self.y)))

    def put(self, shape):
        t = gp_Trsf()
        t.SetDisplacement(gp_Ax3(), gp_Ax3(gp_Pnt(*self.o), gp_Dir(*self.n), gp_Dir(*self.x)))
        return BRepBuilderAPI_Transform(shape, t, True).Shape()


class Site:
    """A flat rectangle (half sizes a, b) of the surface on which features may start."""

    def __init__(self, frame, a, b, name="", within=()):
        self.frame, self.a, self.b, self.name, self.within = frame, a, b, name, within


# --------------------------------------------------------------------------------------------- questions to a solid

def surface_samples(shape, step=3.0, cap=500):
    """Points spread over the surface with their exact outward normals and faces."""
    BRepMesh_IncrementalMesh(shape, 0.2, False, 0.4)
    out = []
    for f in explore(shape, TopAbs_FACE):
        f = as_face(f)
        t = BRep_Tool.Triangulation_s(f, TopLoc_Location())
        if t is None or not t.HasUVNodes():
            continue
        s = BRepAdaptor_Surface(f)
        flip = -1.0 if f.Orientation() == TopAbs_REVERSED else 1.0
        for i in range(1, t.NbTriangles() + 1):
            nodes = t.Triangle(i).Get()
            uv = [(q.X(), q.Y()) for q in (t.UVNode(k) for k in nodes)]
            p = [xyz(t.Node(k)) for k in nodes]
            k = min(range(3), key=lambda k: math.dist(p[k - 1], p[k - 2]))      # the corner opposite the shortest side
            p, uv = p[k:] + p[:k], uv[k:] + uv[:k]
            rows = max(1, math.ceil(max(math.dist(p[0], p[1]), math.dist(p[0], p[2])) / step))
            for a in range(rows):
                far = (a + 0.5) / rows
                cols = max(1, math.ceil(far * math.dist(p[1], p[2]) / step))
                for b in range(cols):
                    u, v = 1 - far, far * (b + 0.5) / cols
                    w = 1 - u - v
                    pnt, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
                    s.D1(*(uv[0][k] * u + uv[1][k] * v + uv[2][k] * w for k in (0, 1)), pnt, du, dv)
                    n = du.Crossed(dv)
                    if n.Magnitude() > 1e-9:
                        n = n.Normalized().Multiplied(flip)
                        out.append((xyz(pnt), xyz(n), f))
    k = max(1, math.ceil(len(out) / cap))
    return out[::k]


class Solid:
    """Inside and ray questions to one solid."""

    def __init__(self, shape):
        self.shape = shape
        self._c = BRepClass3d_SolidClassifier(shape)
        self._r = IntCurvesFace_ShapeIntersector()
        self._r.Load(shape, 1e-6)

    def inside(self, p):
        """Two rays that agree about their crossings are certain and fast; else ask the slow classifier."""
        odd = [len(self.hits(p, d)) % 2 for d in ((0.3713906763, 0.5570860145, 0.7427813527), (-0.6163156344, 0.7704, -0.1632993162))]
        if odd[0] == odd[1]:
            return odd[0] == 1
        self._c.Perform(gp_Pnt(*p), 1e-7)
        return self._c.State() == TopAbs_IN

    def hits(self, p, d, far=1000.0):
        """Sorted (distance, face) where the ray meets the surface."""
        self._r.Perform(gp_Lin(gp_Pnt(*p), gp_Dir(*d)), 1e-9, far)
        n = self._r.NbPnt() if self._r.IsDone() else 0
        return sorted(((self._r.WParameter(i), i) for i in range(1, n + 1)))

    def free(self, p, d):
        return not self.hits(p, d)


def boxes_gap(a, b):
    """Distance between the bounding boxes: quick, and never more than that between the shapes."""
    boxes = []
    for shape in (a, b):
        q = Bnd_Box()
        BRepBndLib.Add_s(shape, q)
        if q.IsVoid():
            return 0.0
        boxes.append(xyz(q.CornerMin()) + xyz(q.CornerMax()))
    p, q = boxes
    return math.hypot(*(max(0.0, p[k] - q[k + 3], q[k] - p[k + 3]) for k in range(3)))


class Body:
    """The part while it is being made."""

    def __init__(self, shape, options=()):
        self.options, self.no_room, self.witness, self.removed = list(options), collections.Counter(), [], []
        self._set(shape)

    def _set(self, shape):
        solids = explore(shape, TopAbs_SOLID)
        if len(solids) != 1:
            raise Reject(f"{len(solids)} solids")
        self.solid = Solid(solids[0])

    def note(self, *names):
        self.options += names

    def mark(self):
        return self.solid, len(self.witness), len(self.options), len(self.removed)

    def undo(self, mark):
        self.solid = mark[0]
        del self.witness[mark[1]:], self.options[mark[2]:], self.removed[mark[3]:]

    def _witness(self, name, solid, points):
        """Points of a new feature's own surface; most of them must still be surface at the end."""
        own = [(p, n) for p, n in points if solid.inside(add(p, n, 0.05)) and not solid.inside(add(p, n, -0.05))]
        if len(own) < 3:
            raise Miss("the feature leaves no surface")
        self.witness.append((name, own))

    def carve(self, name, tool):
        """Cut without asking about walls: for the rough shape of the part, whose rules hold by construction."""
        self._set(cut(self.solid.shape, tool))
        self._witness(name, self.solid, [(p, n) for p, n, _ in surface_samples(tool, cap=300)])
        self.note(name)

    def add(self, name, extra):
        self._set(fuse(self.solid.shape, extra))
        self._witness(name, self.solid, [(p, neg(n)) for p, n, _ in surface_samples(extra, cap=200)])
        self.note(name)

    def cut(self, name, tools, seats=(), wall=2.0, curved=None, within=(), apart=True):
        """Cut features that belong together. Each seat is (points on the surface, normal, radius, holder radius, height above
        the surface at which the holder begins). curved = (point, inward direction, depth): above this depth the surface is
        round and the wall is not asked for. The material removed must lie 2 mm from what every other feature removed, except
        those in `within` (numbers in self.removed: the pocket or flat this one starts in, a pocket the hole comes out in), and
        with `apart` the tools from each other. Raises Miss, and changes nothing, when a rule is broken."""
        s, mark = self.solid, self.mark()
        for points, n, r, holder, height in seats:
            side = _ring_axes(n)
            for p in points:
                if not all(s.free(add(q, n, 0.2), n) for q in [p, *_ring(p, side, r, 8)]):
                    raise Miss("no straight access")
                if not all(s.free(add(q, n, max(height, 0.2)), n) for q in _ring(p, side, holder, 12)):
                    raise Miss("the holder meets a wall")
        try:
            for tool in tools:
                pts = [(p, n) for p, n, _ in surface_samples(tool, 1.0, 1500) if s.inside(add(p, n, -0.05))]
                if len(pts) < 4:
                    raise Miss("outside the material")
                chip = BRepAlgoAPI_Common(self.solid.shape, tool).Shape()
                for i, other in enumerate(self.removed):
                    if i not in within and (i < mark[3] or apart) and boxes_gap(chip, other) < 1.99 and BRepExtrema_DistShapeShape(chip, other).Value() < 1.99:
                        raise Miss("under 2 mm from another feature")
                self.removed.append(chip)
                for p, n in pts:
                    if curved and dot(add(p, curved[0], -1), curved[1]) < curved[2]:
                        continue
                    if not s.inside(add(p, n, wall)):
                        raise Miss("wall under 2 mm")
                shape = explore(cut(s.shape, tool), TopAbs_SOLID)
                if len(shape) != 1:
                    raise Miss("cuts the part in pieces")
                s = Solid(shape[0])
                self._witness(name, s, pts)
        except Miss:
            self.undo(mark)
            raise
        self.solid = s
        self.note(name)

    def attempt(self, name, make, tries=10):
        """Call make() until it fits; its result, or None."""
        why = None
        for _ in range(tries):
            try:
                return make() or True
            except Miss as e:
                why = str(e)
            except NO_PART as e:
                why = f"fault: {type(e).__name__}"
            except Exception as e:
                if not type(e).__module__.startswith("OCP"):
                    raise
                why = f"kernel: {type(e).__name__}"
        self.no_room[f"{name}: {why}"] += 1
        return None


def _ring_axes(n):
    x = (1.0, 0.0, 0.0) if abs(n[0]) < 0.7 else (0.0, 1.0, 0.0)
    a = cross(n, x)
    k = math.sqrt(dot(a, a))
    a = tuple(c / k for c in a)
    return a, cross(n, a)


def _ring(p, axes, r, n):
    return [tuple(p[i] + r * (math.cos(t) * axes[0][i] + math.sin(t) * axes[1][i]) for i in range(3))
            for t in (2 * math.pi * k / n for k in range(n))]


# ------------------------------------------------------------------------------------------------------ final checks

def _surface(face):
    s = BRepAdaptor_Surface(face)
    k = s.GetType()
    if k == GeomAbs_Plane:
        return "plane", xyz(s.Plane().Axis().Direction()), None, None
    if k == GeomAbs_Cylinder:
        c = s.Cylinder()
        return "cylinder", xyz(c.Axis().Direction()), xyz(c.Axis().Location()), c.Radius()
    if k == GeomAbs_Cone:
        c = s.Cone()
        return "cone", xyz(c.Axis().Direction()), xyz(c.Axis().Location()), None
    if k == GeomAbs_Torus:
        a = s.Torus().Axis()
        return "torus", xyz(a.Direction()), xyz(a.Location()), None
    if k == GeomAbs_Sphere:                                 # it has every axis; take the main one
        return "sphere", (0.0, 0.0, 1.0), xyz(s.Sphere().Location()), s.Sphere().Radius()
    if k == GeomAbs_SurfaceOfRevolution:
        a = s.AxeOfRevolution()
        return "revolved", xyz(a.Direction()), xyz(a.Location()), None
    return "other", None, None, None


def _same_axis(a, b):
    """Do two axes (direction, point) coincide? A plane has no point: then only the direction counts."""
    if a[0] is None or b[0] is None or abs(abs(dot(a[0], b[0])) - 1) > 1e-6:
        return False
    if a[1] is None or b[1] is None:
        return True
    w = add(a[1], b[1], -1)
    return math.dist(w, tuple(dot(w, a[0]) * c for c in a[0])) < 1e-4


def _normal(face, p):
    uv = ShapeAnalysis_Surface(BRep_Tool.Surface_s(face)).ValueOfUV(gp_Pnt(*p), 1e-6)
    pnt, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    BRepAdaptor_Surface(face, False).D1(uv.X(), uv.Y(), pnt, du, dv)
    n = du.Crossed(dv)
    return xyz(n.Normalized().Multiplied(-1.0 if face.Orientation() == TopAbs_REVERSED else 1.0)) if n.Magnitude() > 1e-9 else None


def tool_fits(s, tip, d, r, stick):
    """Can a tool of radius r stand with its tip here, seen as a bundle of lines, and its holder `stick` mm further up?"""
    axes, c = _ring_axes(d), add(tip, d, 0.05)
    if not all(s.free(q, d) for q in [c, *_ring(c, axes, 0.97 * r, 12), *_ring(c, axes, 0.5 * r, 6)]):
        return False
    return stick is None or all(s.free(q, d) for q in _ring(add(tip, d, stick), axes, holder_radius(2 * r), 12))


def _tangent(curve):
    p, d = gp_Pnt(), gp_Vec()
    curve.D1((curve.FirstParameter() + curve.LastParameter()) / 2, p, d)
    return d.Normalized() if d.Magnitude() > 1e-12 else d


def _hollow(p, n, at, axis):
    """Does the normal at p point to the axis of its cylinder or cone?"""
    w = add(p, at, -1)
    return dot(n, add(w, axis, -dot(w, axis))) < 0


def reach(s, p, n, surface, dirs):
    """Is there a straight tool of real width, at most 4 x its diameter deep below its holder, that touches the surface point p?"""
    _, kind, axis, at, radius = surface
    if kind in ("cylinder", "cone") and at is not None:
        w = add(p, at, -1)
        foot_ = add(at, axis, dot(w, axis))
        r = math.dist(p, foot_)
        if r > 0.02 and dot(n, add(p, foot_, -1)) < 0:      # hollow: the drill, countersink or boring tool that made it
            for d in (axis, neg(axis)):
                if kind == "cylinder" and tool_fits(s, foot_, d, r, 16 * r + 10) or \
                        kind == "cone" and dot(n, d) > 0 and tool_fits(s, foot_, d, r, None):
                    return True
    out = math.hypot(p[0], p[1])                            # any C: straight away from the main axis too
    more = [n] + ([(p[0] / out, p[1] / out, 0.0)] if out > 1 else [])
    ways = [d for d in [*dirs, *more] if dot(n, d) > -1e-3 and s.free(add(p, n, 0.02), d)]
    for size in reversed(MILLS):
        r = size / 2
        for d in ways:
            c = dot(n, d)
            side, tips = add(n, d, -c), []
            k = math.sqrt(dot(side, side))
            if c > 0.9999:                                  # a floor under the end of the tool, pushed off the walls near by
                axes = _ring_axes(d)
                tips, low = [p, *_ring(p, axes, 0.95 * r, 8)], add(p, d, 0.05)
                for q in _ring(low, axes, 1.0, 12):
                    h = s.hits(low, add(q, low, -1), r)
                    m = h and _normal(as_face(s._r.Face(h[0][1])), xyz(s._r.Pnt(h[0][1])))
                    if m:
                        t = add(add(low, add(q, low, -1), h[0][0]), m, r + 0.02)
                        tips += [add(t, d, dot(add(p, t, -1), d))] if math.dist(t, p) < 1.05 * r else []
            if k > 1e-4:                                    # a wall or slope: square, bull-nose or ball end, seen from its corner's centre up
                tips += [add(add(p, n, q), side, (r - q + 0.02) / k) for q in ((0,) if c < 1e-3 else (0, 0.5, 1, 2, r))]
            if any(tool_fits(s, t, d, r, 4 * size + 8) for t in tips):
                return True
    return False


def reach_corner(s, p, na, nb):
    """Can a square end mill cut the sharp corner between two surfaces, with its end on one and its side on the other?"""
    if dot(na, nb) < -0.02:
        return False                                        # narrower than 90 degrees
    for floor, wall in ((na, nb), (nb, na)):
        side = add(wall, floor, -dot(floor, wall))
        k = math.sqrt(dot(side, side))
        for size in reversed(MILLS):
            if tool_fits(s, add(p, side, (size / 2 + 0.02) / k), floor, size / 2, 4 * size + 8):
                return True
    return False


def on_contour(contour):
    """A test whether a point lies on the turned outline: those surfaces obey rules 6 and 7, the lathe reaches them."""
    if contour is None:
        return lambda p: False
    line = contour.line(0, len(contour.points) - 1)
    a = np.array(line)
    d = np.array(line[1:] + line[:1]) - a
    k = np.maximum((d * d).sum(1), 1e-12)

    def test(p):
        q = np.array((math.hypot(p[0], p[1]), p[2]))
        t = np.clip(((q - a) * d).sum(1) / k, 0, 1)
        return float(np.min(np.hypot(*(a + d * t[:, None] - q).T))) < 0.02
    return test


def inspect(shape, contour=None):
    """Raise Reject when the finished solid breaks a rule that can be measured on it."""
    if len(explore(shape, TopAbs_SOLID)) != 1:
        raise Reject(f"{len(explore(shape, TopAbs_SOLID))} solids")
    if not BRepCheck_Analyzer(shape).IsValid():
        raise Reject("invalid solid")
    v = volume(shape)
    if not math.isfinite(v) or v <= 0:
        raise Reject("volume is not positive")
    faces = [as_face(f) for f in explore(shape, TopAbs_FACE)]
    for f in faces:
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, g)
        if g.Mass() < 0.05:
            raise Reject("sliver face")
    lathe = on_contour(contour)
    kinds = [(f, *_surface(f)) for f in faces]
    owners = {}
    for i, f in enumerate(faces):
        for e in explore(f, TopAbs_EDGE):
            e = as_edge(e)
            if BRep_Tool.Degenerated_s(e):
                continue
            owners.setdefault(e.TShape(), (e, []))[1].append(i)
    s = Solid(shape)
    dirs = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    for _, kind, d, _, _ in kinds:
        if kind in ("plane", "cylinder", "cone") and not any(abs(abs(dot(d, q)) - 1) < 1e-6 for q in dirs):
            dirs.append(d)
    dirs += [neg(d) for d in dirs]
    for e, own in owners.values():
        c = BRepAdaptor_Curve(e)
        if GCPnts_AbscissaPoint.Length_s(c) < 0.05:
            raise Reject("sliver edge")
        own = sorted(set(own))
        if len(own) != 2:
            continue
        a, b = kinds[own[0]], kinds[own[1]]
        if "cone" in (a[1], b[1]) and _same_axis(a[2:4], b[2:4]):
            continue                                        # the point of a drill
        p = xyz(c.Value((c.FirstParameter() + c.LastParameter()) / 2))
        if lathe(p) and lathe(add(p, xyz(_tangent(c)), 0.01)) and all(_same_axis(k[2:4], ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0))) for k in (a, b)):
            continue
        na, nb = _normal(a[0], p), _normal(b[0], p)
        if na is None or nb is None or dot(na, nb) > 0.98:
            continue
        d = add(na, nb, -1)
        if s.inside(add(p, d, 0.02)) and s.inside(add(p, d, -0.02)) and not reach_corner(s, p, na, nb):
            raise Reject("sharp inner corner that no tool reaches")
    points = surface_samples(shape, step=4.0, cap=900)
    for f, kind, d, at, r in kinds:
        if kind == "cylinder" and r < 1.99:
            u = BRepAdaptor_Surface(f)                      # a radius along a floor is a bull-nose cutter's, a corner lies along the tool
            q = next((add(p, n, 0.02) for p, n, g in points if g.IsSame(f) and _hollow(p, n, at, d) and not lathe(p)), None)
            if u.LastUParameter() - u.FirstUParameter() < 6 and q and (s.free(q, d) or s.free(q, neg(d))):
                raise Reject("inner corner radius under 2 mm")
    index = {f.TShape(): k for f, k in zip(faces, kinds)}
    for p, n, f in points:
        k = index[f.TShape()]
        if not lathe(p) and not reach(s, p, n, k, dirs):
            raise Reject("surface that no straight tool reaches")
        for way, limit, why in ((-1, 1.95, "wall under 2 mm"), (1, 4.95, "gap under 5 mm")):
            if way == 1 and (k[1] != "plane" or lathe(p)):
                continue
            t = next((t for t, _ in s.hits(add(p, n, 0.02 * way), n if way == 1 else neg(n), limit) if t > 1e-3), None)
            if t is not None:
                s.hits(add(p, n, 0.02 * way), n if way == 1 else neg(n), limit)
                i = s.hits(add(p, n, 0.02 * way), n if way == 1 else neg(n), limit)[0][1]
                m = _normal(as_face(s._r.Face(i)), xyz(s._r.Pnt(i)))
                if m and dot(m, n) < -0.95:
                    raise Reject(why)


def finish(body, contour=None):
    shape = clean(body.solid.shape)
    solids = explore(shape, TopAbs_SOLID)
    if len(solids) != 1:
        raise Reject(f"{len(solids)} solids")
    shape = solids[0]
    inspect(shape, contour)
    s = Solid(shape)
    for name, own in body.witness:                          # what stands out must stay whole; a pocket may hold another one
        need = 0.85 if name in ("eccentric pin", "boss", "rib") else 0.4
        if sum(s.inside(add(p, n, 0.05)) and not s.inside(add(p, n, -0.05)) for p, n in own) < need * len(own):
            raise Reject(f"a feature vanished: {name}")
    return shape


# ------------------------------------------------------------------------------------------------------------- holes

def holder_radius(d):
    return 14 if d <= 10 else 17 if d <= 13 else 21 if d <= 16 else 25


def pick_hole(rng, thick, through, room, kinds=("through", "blind", "counterbore", "countersink")):
    """(name, drill diameter, mouth radius, depth of the drill, local profile) of a hole for this thickness and mouth radius."""
    up = 0.5
    for _ in range(30):
        kind = rng.choice(kinds)
        if kind == "blind":
            d = rng.choice(TAP_DRILLS)
            deepest = min(8 * d, thick - 2.5) - d / 2 / TAN59
            if d / 2 > room or deepest < d:
                continue
            depth = round(rng.uniform(d, min(deepest, 3.5 * d if rng.random() < 0.8 else deepest)), 0)
            if not d * 0.9 <= depth <= deepest:
                continue
            c = rng.choice((0, 0, 0.5, 1)) if d / 2 + 1 <= room else 0
            pts = [(0, up), (d / 2 + c, up)] + ([(d / 2 + c, 0), (d / 2, -c)] if c else []) + [(d / 2, -depth), (0, -depth - d / 2 / TAN59)]
            return ("chamfered hole" if c else "blind hole"), d, d / 2 + c, depth + d / 2 / TAN59, pts
        if not through:
            continue
        end = -thick - 1
        if kind == "through":
            d = rng.choice(CLEARANCE + DOWELS + TAP_DRILLS[2:])
            c = rng.choice((0, 0, 0, 0.5, 1)) if d / 2 + 1 <= room and thick > 4 else 0
            if d / 2 + c > room or thick > 8 * d or thick < 2:
                continue
            pts = [(0, up), (d / 2 + c, up)] + ([(d / 2 + c, 0), (d / 2, -c)] if c else []) + [(d / 2, end), (0, end)]
            return ("chamfered hole" if c else "through hole"), d, d / 2 + c, thick, pts
        if kind == "counterbore":
            d, big, deep = rng.choice(CBORE)
            if big / 2 > room or thick < deep + 2.5 or thick > 8 * d:
                continue
            return "counterbore", d, big / 2, thick, [(0, up), (big / 2, up), (big / 2, -deep), (d / 2, -deep), (d / 2, end), (0, end)]
        if kind == "countersink":
            d, big = rng.choice(CSINK)
            c = (big - d) / 2
            if big / 2 > room or thick < c + 1.5 or thick > 8 * d:
                continue
            return "countersink", d, big / 2, thick, [(0, up), (big / 2, up), (big / 2, 0), (d / 2, -c), (d / 2, end), (0, end)]
    raise Miss("no hole fits")


def thickness(body, frame, u, v, r):
    """(material below this place, does it end in a flat parallel face all around the ring of radius r?)"""
    p = frame.at(u, v, -0.01)
    ts = []
    for q in [p, *_ring(p, (frame.x, frame.y), r, 8)]:
        h = body.solid.hits(q, neg(frame.n))
        if not h or not body.solid.inside(q):
            raise Miss("no material under the hole")
        ts.append(h[0][0] + 0.01)
    return min(ts), max(ts) - min(ts) < 1e-3


def drill(body, rng, frame, places, room, kinds=("through", "blind", "counterbore", "countersink"), extra=(), within=()):
    """The same hole at every (u, v); room = largest mouth radius."""
    if not places:
        raise Miss("no place")
    t = [thickness(body, frame, u, v, 1.0) for u, v in places]
    name, d, mouth, depth, pts = pick_hole(rng, min(a for a, _ in t), all(f for _, f in t), room, kinds)
    if depth > min(a for a, _ in t) - 1e-6 or name in ("counterbore", "countersink", "through hole"):
        t = [thickness(body, frame, u, v, d / 2 + 1.5) for u, v in places]
        if not all(f for _, f in t) or max(a for a, _ in t) - min(a for a, _ in t) > 1e-3:
            raise Miss("the hole does not come out in a flat face")
    for u, v in places:
        for q in _ring(frame.at(u, v), (frame.x, frame.y), mouth + 1.0, 12):
            if not body.solid.inside(add(q, frame.n, -0.05)) or body.solid.inside(add(q, frame.n, 0.05)):
                raise Miss("the mouth is not on a flat face")
    seat = ([frame.at(u, v) for u, v in places], frame.n, mouth, holder_radius(d), 8 * d + 10 - depth)
    if abs(depth - min(a for a, _ in t)) < 1e-6:           # it may come out in the wall or floor of a pocket
        outs = [BRepBuilderAPI_MakeVertex(gp_Pnt(*frame.at(u, v, -depth))).Vertex() for u, v in places]
        within = tuple(within) + tuple(i for i, r in enumerate(body.removed) if any(BRepExtrema_DistShapeShape(o, r).Value() < 1e-3 for o in outs))
    body.cut(name, [frame.moved(u, v).put(turned(pts)) for u, v in places], [seat], within=within)
    if len(places) > 1:
        body.note("hole pattern")
    body.note(*extra)
    return name


def holes(body, rng, site, extra=(), patterns=("single", "row", "grid", "circle", "corners"), kinds=None):
    """One hole or a pattern of equal holes somewhere on a site."""
    kinds = kinds or ("through", "through", "blind", "counterbore", "countersink")

    def make():
        a, b, pattern = site.a, site.b, rng.choice(patterns)
        room = min(a, b) - 2.5
        if room < 1.2:
            raise Miss("the face is too small")
        m = rng.choice((5, 6, 8, 10, 12, 15))
        if pattern == "single":
            places, room = [(round(rng.uniform(-a + m, a - m)), round(rng.uniform(-b + m, b - m)))], min(room, m - 2)
        elif pattern == "corners":
            room = min(room, m - 2, a - m - 1.5, b - m - 1.5)
            places = [(x, y) for x in (-a + m, a - m) for y in (-b + m, b - m)]
        elif pattern in ("row", "grid"):
            n, k = rng.randint(2, 5), rng.randint(2, 3) if pattern == "grid" else 1
            p, q = rng.choice((10, 12, 15, 16, 20, 25, 30, 40)), rng.choice((10, 12, 15, 20, 25, 30))
            wide, high = (n - 1) * p / 2, (k - 1) * q / 2
            if wide + m > a or high + m > b:
                raise Miss("the pattern is too large")
            x, y = round(rng.uniform(-(a - wide - m), a - wide - m)), round(rng.uniform(-(b - high - m), b - high - m))
            places = [(x - wide + i * p, y - high + j * q) for i in range(n) for j in range(k)]
            room = min(room, m - 2, p / 2 - 1.5, q / 2 - 1.5 if k > 1 else room)
        else:
            n, r = rng.choice((3, 4, 5, 6, 8)), rng.choice((8, 10, 12, 15, 18, 20, 25, 30, 35))
            if r + m > min(a, b):
                raise Miss("the pattern is too large")
            x, y = round(rng.uniform(-(a - r - m), a - r - m)), round(rng.uniform(-(b - r - m), b - r - m))
            t0 = rng.choice((0, 30, 45, 90))
            places = [(x + r * math.cos(math.radians(t0 + 360 * i / n)), y + r * math.sin(math.radians(t0 + 360 * i / n))) for i in range(n)]
            room = min(room, m - 2, r * math.sin(math.pi / n) - 1.5)
        drill(body, rng, site.frame, places, room, kinds, extra, site.within)
        body.note(*{"row": ["hole row"], "grid": ["hole grid"], "corners": ["hole grid"], "circle": ["hole circle"]}.get(pattern, []))
    return body.attempt("holes", make)


# ----------------------------------------------------------------------------------------------------------- pockets

def cutter(width, r):
    """The largest cutter for this narrowest passage and corner radius."""
    fits = [d for d in MILLS if d <= 2 * r + 1e-9 and d <= 0.95 * width + 1e-9]
    if not fits:
        raise Miss("no cutter fits")
    return fits[-1]


def rounded(w, h, r, x=0.0, y=0.0):
    c = [(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)]
    return [p + ("r", r) for p in c] if r else c


def up_prism(points, z0, z1):
    return prism(points, (0, 0, z0), (1, 0, 0), (0, 0, 1), z1 - z0)


def pocket(body, rng, site, kind, extra=(), max_depth=1e9):
    """Cut a pocket or slot; returns its floor as a site (None for a through pocket or one with an island)."""

    def make():
        a, b, notes, island = site.a, site.b, list(extra), None
        u = v = 0.0
        turn = rng.choice((0, 0, 0, 0, 30, 45, 60)) if kind in ("closed pocket", "slot") and rng.random() < 0.5 else 0
        if kind == "round pocket":
            top = min(a, b) - 3
            if top < 6:
                raise Miss("the face is too small")
            r = rng.choice([x for x in (6, 7.5, 8, 10, 11, 12.5, 15, 16, 17.5, 20, 22.5, 25, 30, 35, 40) if x <= top])
            w = h = 2 * r
            cut_d = cutter(2 * r / 1.3, r)
        elif kind == "slot":
            h = rng.choice([x for x in (5, 6, 8, 10, 12, 14, 16, 18, 20) if x <= 2 * min(a, b) - 6] or [0])
            top = min(2 * max(a, b) - 6, 8 * h)
            if not h or top < 1.8 * h:
                raise Miss("the face is too small")
            w, r = round(rng.uniform(1.8 * h, top)), h / 2
            cut_d = cutter(h / 0.95, r)                     # a slot may be cut at full width
            if a < b and not turn:
                turn = 90
        else:
            if 2 * min(a, b) < 18:
                raise Miss("the face is too small")
            w, h = round(rng.uniform(12, min(2 * a - 6, 160))), round(rng.uniform(12, min(2 * b - 6, 120)))
            r = rng.choice([x for x in RADII if x <= min(w, h) / 2 - 1])
            gap = min(w, h)
            if kind == "pocket with island":
                gap = rng.choice((8, 10, 12, 15))
                iw, ih = w - 2 * gap, h - 2 * gap
                if min(iw, ih) < 8:
                    raise Miss("no room for an island")
                iw, ih = round(rng.uniform(8, iw)), round(rng.uniform(8, ih))
                island = turned([(0, -200), (min(iw, ih) / 2, -200), (min(iw, ih) / 2, 200), (0, 200)]) if rng.random() < 0.4 else \
                    up_prism(rounded(iw, ih, rng.choice([x for x in (0, 2, 3, 4) if 2 * x < min(iw, ih) - 1])), -200, 200)
                gap = min((w - iw) / 2, (h - ih) / 2)
            cut_d = cutter(gap, r)
        c, s = abs(math.cos(math.radians(turn))), abs(math.sin(math.radians(turn)))
        su, sv = (w * c + h * s) / 2 if w != h or s * c < 1e-9 else w / 2, (w * s + h * c) / 2 if w != h or s * c < 1e-9 else h / 2
        if kind == "round pocket":
            su = sv = w / 2
        if kind == "open pocket":
            turn = rng.choice((0, 90, 180, 270))
            half, across = (a, b) if turn % 180 == 0 else (b, a)
            deep, h = min(w, round(1.4 * half)), min(h, 2 * across - 6)
            if h < 10 or r > h / 2 - 1:
                raise Miss("the face is too small")
            cut_d = cutter(h, r)
            t = round(rng.uniform(-(across - h / 2 - 3), across - h / 2 - 3)) if across - h / 2 > 3 else 0
            f = site.frame.moved(0, 0, 0, turn)
            pts = [(half - deep, t - h / 2, "r", r), (half + 3, t - h / 2), (half + 3, t + h / 2), (half - deep, t + h / 2, "r", r)]
            spots = [f.at(x, y) for x in (half - deep + cut_d / 2, half) for y in (t - h / 2 + cut_d / 2, t + h / 2 - cut_d / 2)]
            f0 = f
        else:
            if su + 3 > a or sv + 3 > b:
                raise Miss("the face is too small")
            u, v = (round(rng.uniform(-(k - e - 3), k - e - 3)) if rng.random() < 0.6 else 0 for k, e in ((a, su), (b, sv)))
            f = f0 = site.frame.moved(u, v, 0, turn)
            pts = rounded(w, h, r)
            k = cut_d / 2
            spots = [f.at(x, y) for x in (-w / 2 + k, w / 2 - k) for y in ((-h / 2 + k, h / 2 - k) if h > cut_d else (0,))]
            if kind == "round pocket":
                spots = [f.at(x, y) for x, y in ((r - k, 0), (0, r - k), (k - r, 0), (0, k - r))]
        if kind == "round pocket":
            grid = [(k * r * math.cos(q), k * r * math.sin(q)) for k in (0.3, 0.65, 0.98) for q in (2 * math.pi * i / 16 for i in range(16))]
        else:
            box_u = [min(q[0] for q in pts), min(max(q[0] for q in pts), site.a if turn % 180 == 0 else site.b) if kind == "open pocket" else w / 2]
            box_v = [min(q[1] for q in pts), max(q[1] for q in pts)]
            i, j = (max(3, min(14, math.ceil((q[1] - q[0]) / 4))) for q in (box_u, box_v))
            grid = [(box_u[0] + (box_u[1] - box_u[0]) * (0.02 + 0.96 * a / i), box_v[0] + (box_v[1] - box_v[0]) * (0.02 + 0.96 * b / j))
                    for a in range(i + 1) for b in range(j + 1)]
            grid = [q for q in grid if max(box_u[0] + r - q[0], 0 if kind == "open pocket" else q[0] - box_u[1] + r, 0) ** 2
                    + max(box_v[0] + r - q[1], q[1] - box_v[1] + r, 0) ** 2 <= r * r]
        if not all(body.solid.inside(f.at(*q, -0.05)) and body.solid.free(f.at(*q, 0.05), f.n) for q in grid):
            raise Miss("another feature lies in the way")
        reach = 4 * cut_d
        ts = [body.solid.hits(add(p, f.n, -0.01), neg(f.n)) for p in [*spots, f0.at(0, 0)] if body.solid.inside(add(p, f.n, -0.01))]
        if not ts:
            raise Miss("no material under the pocket")
        ts = [t[0][0] + 0.01 for t in ts if t]
        thick = min(ts)
        if kind == "through pocket" or (kind == "slot" and thick <= reach and rng.random() < 0.35):
            if thick > reach or max(ts) - thick > 1e-3:
                raise Miss("too thick to go through")
            depth, notes, through = thick, notes + ["through pocket"], True
        else:
            deepest = min(reach, thick - 2.5, max_depth)
            if deepest < 2:
                raise Miss("too thin for a pocket")
            depth, through = round(rng.uniform(2, deepest) * 2) / 2, False
            depth = max(2, min(depth, math.floor(deepest * 2) / 2))
        low = -depth - (1 if through else 0)
        if kind == "round pocket":
            tool = turned([(0, low), (r, low), (r, 0.5), (0, 0.5)])
        else:
            tool = up_prism(pts, low, 0.5)
        if not through and not island and cut_d >= 6 and kind != "open pocket" and rng.random() < 0.2:
            fr = rng.choice((0.5, 1, 2))
            if fr <= r - 0.5 and fr < depth - 0.5:
                m = BRepFilletAPI_MakeFillet(tool)
                for e in explore(tool, TopAbs_EDGE):
                    q = BRepAdaptor_Curve(as_edge(e))
                    if all(abs(q.Value(x).Z() - low) < 1e-6 for x in (q.FirstParameter(), (q.FirstParameter() + q.LastParameter()) / 2)):
                        m.Add(fr, as_edge(e))
                m.Build()
                tool, notes = m.Shape(), notes + ["pocket floor radius"]
        if island is not None:
            if not through and rng.random() < 0.4 and depth >= 4:
                island = cut(island, box(-200, 200, -200, 200, -round(rng.uniform(0.2, 0.7) * depth, 1), 300))
            tool = cut(tool, island)
        seat = (spots, f.n, cut_d / 2 - 0.4, holder_radius(cut_d), reach + 8 - depth)
        body.cut(kind, [f.put(tool)], [seat], within=site.within)
        body.note(*notes)
        inside = (*site.within, len(body.removed) - 1)
        if through or island is not None:
            return True
        if kind == "open pocket":
            return Site(f.moved(half - deep / 2, t, -depth), deep / 2, h / 2, "floor", inside)
        return Site(f.moved(0, 0, -depth), w / 2 * (0.75 if kind == "round pocket" else 1), h / 2 * (0.75 if kind == "round pocket" else 1),
                    "floor", inside)
    return body.attempt(kind, make)


# ---------------------------------------------------------------------------------------------------- turned contours

class Contour:
    """A closed (radius, z) polygon that runs from the front mouth outwards, back along the outside, home along the inside.
    A point may carry a corner ("r" or "c", size), or ("a", radius, z): the way to the next point is the arc through that middle."""

    def __init__(self, points):
        self.points = points = [p for i, p in enumerate(points) if math.dist(p[:2], points[i - 1][:2]) > 1e-9]
        n = len(points)
        if any(len(p) > 2 and p[2] != "a" and len(points[i - 1]) > 2 and points[i - 1][2] == "a" for i, p in enumerate(points)):
            raise Miss("a corner beside an arc")
        self.corners = [(p[:2], p[:2], None) if len(p) > 2 and p[2] == "a" else _corner(points[i - 1], p, points[(i + 1) % n])
                        for i, p in enumerate(points)]
        self.lands, self.flats = [], []
        for i in range(n):
            p, q, a, b = points[i], points[(i + 1) % n], self.corners[i][1], self.corners[(i + 1) % n][0]
            full, left = math.dist(p[:2], q[:2]), math.dist(a, b)
            if len(p) > 2 and p[2] == "a":
                continue
            if full < 0.09 or (len(p) > 2 or len(q) > 2) and (
                    left < 0.1 or (b[0] - a[0]) * (q[0] - p[0]) + (b[1] - a[1]) * (q[1] - p[1]) < 0):
                raise Miss("a corner is larger than its edge")
            if abs(p[0] - q[0]) < 1e-9 and q[1] < p[1] and p[0] > 0:
                self.lands.append({"r": p[0], "z0": a[1], "z1": b[1], "raw0": p[1], "raw1": q[1], "before": points[i - 1][0],
                                   "after": points[(i + 2) % n][0], "sharp0": len(p) == 2, "sharp1": len(q) == 2})
            elif abs(p[1] - q[1]) < 1e-9 and abs(p[0] - q[0]) > 1e-9:
                self.flats.append({"z": p[1], "ra": min(a[0], b[0]), "rb": max(a[0], b[0]), "side": 1 if q[0] > p[0] else -1})

    def line(self, first, last):
        """The corner points first..last as a chain of points 0.5 mm apart."""
        out = []
        for i in range(first, last + 1):
            a, b, m = self.corners[i]
            out += [a, *arc_points(a, m, b, 0.2), b] if m else [a, b]
            p = self.points[i]
            if i < last and len(p) > 2 and p[2] == "a":
                out += arc_points(p[:2], p[3:5], self.points[(i + 1) % len(self.points)][:2])
        dense = [out[0]]
        for a, b in zip(out, out[1:]):
            k = max(1, math.ceil(math.dist(a, b) / 0.5))
            dense += [(a[0] + (b[0] - a[0]) * j / k, a[1] + (b[1] - a[1]) * j / k) for j in range(1, k + 1)]
        return dense


def arc_points(p, m, q, step=0.5):
    """Points on the arc from p through m to q, without its ends."""
    d = 2 * (p[0] * (m[1] - q[1]) + m[0] * (q[1] - p[1]) + q[0] * (p[1] - m[1]))
    if abs(d) < 1e-9:
        return [m]
    w = [v[0] ** 2 + v[1] ** 2 for v in (p, m, q)]
    c = ((w[0] * (m[1] - q[1]) + w[1] * (q[1] - p[1]) + w[2] * (p[1] - m[1])) / d, (w[0] * (q[0] - m[0]) + w[1] * (p[0] - q[0]) + w[2] * (m[0] - p[0])) / d)
    r, (a, b, e) = math.dist(c, p), (math.atan2(v[1] - c[1], v[0] - c[0]) for v in (p, m, q))
    turn = (e - a) % (2 * math.pi)
    if (b - a) % (2 * math.pi) > turn:
        turn -= 2 * math.pi
    k = max(2, math.ceil(abs(turn) * r / step))
    return [(c[0] + r * math.cos(a + turn * i / k), c[1] + r * math.sin(a + turn * i / k)) for i in range(1, k)]


def broken(p):
    """How much of the edges beside this contour point its corner takes."""
    return p[3] if len(p) > 2 and p[2] != "a" else 0


def clear_of(outer, inner, need):
    """Is every point of the inside at least `need` from the outside?"""
    return all(math.dist(p, q) >= need for p in outer for q in inner)


def edge(rng, *limits):
    """Break of an outer or mouth edge: (kind, size) or nothing."""
    top = min(limits)
    size = rng.choice([x for x in (0.5, 0.5, 1, 1, 1.5, 2, 3) if x <= top] or [0])
    return () if not size or rng.random() < 0.2 else ("c", size) if rng.random() < 0.8 else ("r", size)


def foot(rng, *limits):
    """Fillet at the foot of a shoulder or nothing (a sharp turned corner)."""
    size = rng.choice([x for x in (0.4, 0.5, 0.8, 1, 1.5, 2, 2.5, 3) if x <= min(limits)] or [0])
    return ("r", size) if size and rng.random() < 0.55 else ()


def notes_of(corner, notes):
    if corner:
        notes.append("chamfer" if corner[0] == "c" else "fillet")
    return corner


def cavity(rng, r_out, room, notes, last=None, steps=None, blind=True):
    """The inside from one mouth: [(radius, depth[, corner])], depth growing from 0. `last` = radius it must end in, when the
    bore goes on; otherwise it ends blind."""
    ds = [d for d in (12, 14, 15, 16, 18, 20, 22, 24, 25, 28, 30, 32, 35, 40, 42, 45, 47, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120)
          if d <= 2 * (r_out - 2.5) and (last is None or d >= 2 * last + 2)]
    k = steps if steps is not None else rng.choice((1, 1, 2, 3))
    if len(ds) < max(k, 1):
        raise Miss("no room for a bore")
    chosen = next((c for c in (sorted(rng.sample(ds, k), reverse=True) for _ in range(20))
                   if all(a - b >= 2 for a, b in zip(c, c[1:]))), None)
    if chosen is None:
        raise Miss("no room for a bore")
    pts, t = [], 0.0
    for i, d in enumerate(chosen):
        r, last_step = d / 2, i == len(chosen) - 1
        long = min(3.5 * d, room) - t
        if long < 5:
            raise Miss("no room for a bore")
        t1 = round(t + rng.uniform(4, max(4.5, min(long, 1.5 * d))) if not (last_step and blind) else t + rng.uniform(4, long), 0)
        inner = last if last_step and last is not None else 0 if last_step else chosen[i + 1] / 2
        height = r - inner
        mouth = edge(rng, 0.3 * height, 0.25 * (t1 - t)) if i else edge(rng, 2, r_out - r - 1.5, 0.25 * (t1 - t))
        if mouth:
            notes.append("bore chamfer" if mouth[0] == "c" else "fillet")
        pts.append((r, t) + mouth)
        zs = t + (mouth[1] if mouth else 0) + 2
        g = None
        if rng.random() < 0.35:
            if d in CIRCLIP_ID and rng.random() < 0.7:
                gd, w = CIRCLIP_ID[d]
                deep = (gd - d) / 2
            else:
                w = rng.choice((2, 2.5, 3, 4, 5)) if d >= 25 else rng.choice((2, 2.5, 3))
                deep = rng.choice([x for x in (0.5, 1, 1.5, 2, 2.5, 4) if x <= min(w, 2 if d < 20 else 2.8 if d < 25 else 4)])
            lim = min(t1 - 2.5 - w, (20 if d < 20 else min(60, 2.5 * d)) - w)
            if lim > zs:
                g = round(rng.uniform(zs, lim), 1)
                pts += [(r, g), (r + deep, g), (r + deep, g + w), (r, g + w)]
                notes.append("inner groove")
        bottom = foot(rng, height - 0.6 if not last_step else 0.4 * r, 0.2 * (t1 - t), 2)
        pts.append((r, t1) + bottom)
        t = t1
        if last_step and last is None:
            if d <= 20 and rng.random() < 0.5:              # as drilled
                pts[-1] = (r, t1)
                pts.append((0, t1 + r / TAN59))
                notes.append("blind drilled bore")
            else:
                pts.append((0, t1))
                notes.append("flat bore")
    if len(chosen) > 1 or (last is not None and chosen):
        notes.append("stepped bore")
    return pts, t


def drilled(rng, r_out, room, notes):
    """A plain drilled blind hole on the axis."""
    ds = [d for d in (5, 6, 6.8, 8, 8.5, 10, 10.2, 12, 14, 16, 17.5, 20) if d <= 2 * (r_out - 3)]
    if not ds:
        raise Miss("no room for a bore")
    d = rng.choice(ds)
    deepest = min(8 * d, room) - d / 2 / TAN59
    if deepest < d:
        raise Miss("no room for a bore")
    t = round(rng.uniform(d, deepest))
    m = edge(rng, 1.5, r_out - d / 2 - 2)
    m = ("c", m[1]) if m else ()
    if m:
        notes.append("bore chamfer")
    notes.append("blind drilled bore")
    return [(d / 2, 0) + m, (d / 2, t), (0, t + d / 2 / TAN59)], t + d / 2 / TAN59


def centre_hole(rng, r_out, notes):
    small, big = rng.choice([c for c in CENTRES if c[1] / 2 <= r_out - 1.5] or [CENTRES[0]])
    if big / 2 > r_out - 1.0:
        raise Miss("no room for a centre hole")
    t = (big - small) / 2 / math.tan(math.radians(30))
    notes.append("centre holes")
    return [(big / 2, 0), (small / 2, t), (small / 2, t + 0.9 * small), (0, t + 0.9 * small + small / 2 / TAN59)], t + 1.3 * small


def with_inside(rng, outer, length, notes, choice, need=2.5):
    """Close an outer contour (front to back) with an inside of this kind."""
    r0, r1 = outer[0][0] - broken(outer[0]), outer[-1][0] - broken(outer[-1])
    why = "no room for a bore"
    for _ in range(12):
        n, front, back = [], [], []
        try:
            if choice == "solid":
                front, back = [(0, 0)], [(0, 0)]
            elif choice == "centres":
                front, back = centre_hole(rng, r0, n)[0], centre_hole(rng, r1, n)[0] if rng.random() < 0.7 else [(0, 0)]
            elif choice in ("drilled", "blind", "both blind"):
                make = (lambda r, room: drilled(rng, r, room, n)) if choice == "drilled" else \
                    (lambda r, room: cavity(rng, r, room, n) if rng.random() < 0.7 else drilled(rng, r, room, n))
                other_end = choice != "both blind" and rng.random() < 0.3
                front, t = ([(0, 0)], 0) if other_end else make(r0, length - 4)
                back = make(r1, length - 4)[0] if other_end else [(0, 0)]
                if choice == "both blind":
                    back, _ = make(r1, length - t - 6)
                    n.append("bores from both ends")
            else:                                           # through, perhaps with steps at the ends
                ds = [d for d in (6, 8, 8.5, 10, 11, 12, 14, 15, 16, 18, 20, 22, 25, 28, 30, 32, 35, 40, 42, 45, 50, 55, 60, 70, 80, 90, 100, 120)
                      if d <= 2 * (min(r0, r1) - 2.5) and d * 8 >= length]
                if not ds:
                    raise Miss("no room for a bore")
                d = rng.choice(ds)
                n.append("through drilled bore" if d <= 20 else "through bore")
                n.append("through bore")
                room = 0.45 * length
                ends = rng.choice(((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (1, 1))) if choice == "stepped" else (0, 0)
                sides = []
                for k, r in zip(ends, (r0, r1)):
                    if k:
                        pts, t = cavity(rng, r, room, n, last=d / 2, steps=k, blind=False)
                        e = edge(rng, 1, 0.3 * (pts[-1][0] - d / 2))
                        sides.append(pts + [(d / 2, t) + e])
                    else:
                        e = edge(rng, 2, r - d / 2 - 1.5)
                        if e:
                            n.append("bore chamfer" if e[0] == "c" else "fillet")
                        sides.append([(d / 2, 0) + e])
                front, back = sides
                if all(ends):
                    n.append("bores from both ends")
            inner = [(p[0], -length + p[1], *p[2:]) for p in back] + [(p[0], -p[1], *p[2:]) for p in reversed(front)]
            c = Contour(outer + inner)
            k = len(c.points) - len(inner)
            if len(c.points) != len(outer) + len(inner):
                raise Miss("two points of the contour coincide")
            if front[-1][0] == 0 and back[-1][0] == 0 and (max(p[1] for p in front) + max(p[1] for p in back) > length - 3):
                raise Miss("the bores meet")
            if choice != "solid":
                half = [p for p in c.line(k, len(c.points) - 1) if -length + 0.6 < p[1] < -0.6]
                if half and not clear_of(c.line(0, k - 1), half, 0.6 if choice == "centres" else need):
                    raise Miss("wall under 2 mm")
                if min(r0 - front[0][0] - (front[0][3] if len(front[0]) > 2 else 0),
                       r1 - back[0][0] - (back[0][3] if len(back[0]) > 2 else 0)) < 1:
                    raise Miss("wall under 2 mm")
            notes += n
            return c
        except Miss as e:
            why = str(e)
    raise Miss(why)


def shaft(rng, simple=False):
    """(contour, length, options) of family a."""
    notes = []
    top = rng.choice((12, 16, 20, 25, 30, 35, 40, 50, 60, 80) if not simple else (20, 25, 30, 35, 40, 50, 60, 80))
    ds = [d for d in STD if max(6, 0.35 * top) <= d <= top]
    n = min(rng.randint(2, 7) if not simple else rng.randint(1, 4), len(ds))
    if rng.random() < 0.6 or n < 3:
        some = sorted(rng.sample(ds[:-1], n - 1) + [top])
        front, back = [], []
        for d in some[:-1]:
            (front if rng.random() < 0.5 else back).append(d)
        dias, peak = front + [top] + back[::-1], len(front)
        notes.append("shaft hill")
    else:
        dias = [rng.choice(ds)]
        while len(dias) < n:
            dias.append(rng.choice([d for d in ds if abs(d - dias[-1]) >= 2] or [top]))
        peak = None
        notes.append("shaft free")
    if any(abs(a - b) < 2 for a, b in zip(dias, dias[1:])):
        raise Reject("two diameters are too close")
    lens = [max(5, round(rng.uniform(0.3, 1.8) * d)) for d in dias]
    if simple:
        lens = [max(12, k) for k in lens]
    limit = min(10 * max(dias), 320)
    if sum(lens) > limit:
        lens = [max(5, round(k * limit / sum(lens) - 0.5)) for k in lens]
    if sum(lens) > limit:
        raise Reject("too long for its diameter")
    for i, d in enumerate(dias):                            # valleys
        left = next((j for j in range(i - 1, -1, -1) if dias[j] > d), None)
        right = next((j for j in range(i + 1, n) if dias[j] > d), None)
        if left is not None and right is not None:
            wide, deep = sum(lens[left + 1:right]), (min(dias[left], dias[right]) - d) / 2
            if wide < 6 or deep > min(15, 2 * wide):
                raise Reject("a recess is too deep or too narrow")
    ends = [[d, d] for d in dias]
    if rng.random() < 0.45:
        i = rng.randrange(n)
        up = peak is not None and i < peak
        if peak is None or i != peak:
            angle = rng.choice((1, 2, 3, 5, 10, 15, 20, 30) if peak is not None else (1, 2, 3, 5, 10))
            change = 2 * lens[i] * math.tan(math.radians(angle))
            if up:                                          # rises towards the next one
                goal = dias[i + 1]
                far = dias[i] + change
                ends[i][1] = goal if far > goal - 2 else round(far, 1)
            elif peak is not None and i > peak:
                goal = dias[i + 1] if i + 1 < n else max(4, 0.4 * dias[i])
                far = dias[i] - change
                ends[i][1] = goal if far < goal + 2 else round(far, 1)
            elif i + 1 == n:
                ends[i][1] = round(max(0.5 * dias[i], dias[i] - change), 1)
            if abs(ends[i][1] - ends[i][0]) > 0.3:
                notes.append("taper")
            else:
                ends[i][1] = ends[i][0]
    length, pts, z = sum(lens), [], 0.0
    straight = [abs(a - b) < 1e-9 for a, b in ends]
    r = ends[0][0] / 2
    kind = rng.choice(("centres", "centres", "solid", "drilled", "blind", "both blind", "through", "stepped", "stepped"))
    nose = straight[0] and lens[0] > r and kind in ("solid",) and rng.random() < 0.6
    if nose:
        first = ("r", round(rng.choice((0.4, 0.5, 0.7, 0.8)) * r, 1))
        notes.append("round nose")
    else:
        first = notes_of(edge(rng, 0.2 * r, 0.25 * lens[0]), notes) if straight[0] else ()
    pts.append((r, 0.0) + first)
    used = first[1] if first else 0                         # how much of the running land its corners have taken
    for j in range(n):
        z1 = z - lens[j]
        rb = ends[j][1] / 2
        after = ends[j + 1][0] / 2 if j + 1 < n else None
        lead = tail = ()
        relief_here = relief_next = None
        if after is None:
            tail = notes_of(edge(rng, 0.2 * rb, 0.25 * lens[j]), notes) if straight[j] else ()
        elif abs(after - rb) > 1e-9:
            high = abs(after - rb)
            low_j = j if rb < after else j + 1              # the segment at the foot
            big_j = j + 1 if rb < after else j
            convex = notes_of(edge(rng, 0.35 * high, 0.2 * lens[big_j]), notes) if straight[big_j] else ()
            left = high - (convex[1] if convex else 0) - 0.3
            low_r = min(rb, after)
            relief = concave = ()
            if straight[low_j] and lens[low_j] >= 12 and 1.5 < left and high <= 13 and rng.random() < 0.18:
                w, t = rng.choice(((2.5, 0.8), (3, 1), (4, 1.2), (5, 1.5)))
                if low_r - t > max(3, 0.75 * low_r):
                    relief = (w, t)
                    notes.append("undercut")
            elif straight[low_j] and left > 3 and rng.random() < 0.25 and lens[low_j] > 8:
                size = round(min(rng.uniform(0.5, 0.98) * left, 0.4 * lens[low_j], 25), 1)
                if size >= 3:
                    concave = ("r", size)
                    notes.append("large radius")
            if not relief and not concave:
                concave = notes_of(foot(rng, left, 0.2 * lens[low_j]), notes) if straight[low_j] else ()
            if rb < after:
                tail, lead, relief_here = concave, convex, relief or None
            else:
                tail, lead, relief_next = convex, concave, relief or None
        low_end = (relief_here[0] + relief_here[1] * 1.8 if relief_here else 0) + (tail[1] if tail else 0)
        if straight[j]:
            steps = ((ends[j - 1][1] if j else 0) - ends[j][0]) / 2, ((2 * after if after else 0) - ends[j][0]) / 2
            a, b = z - used - (6 if steps[0] > 2 else 2), z1 + low_end + (6 if steps[1] > 2 else 2)
            d = ends[j][0]
            for _ in range(1 + (rng.random() < 0.15)):
                if rng.random() < 0.35 and a - b > 3:
                    if d in CIRCLIP and rng.random() < 0.65:
                        gd, w = CIRCLIP[d]
                        t, what = (d - gd) / 2, "circlip groove"
                    else:
                        w = rng.choice((1.5, 2, 2.5, 3, 4, 5, 6))
                        t = rng.choice([x for x in (0.5, 1, 1.5, 2, 2.5, 3, 4) if x <= min(1.5 * w, 0.15 * d)] or [0.5])
                        what = "outer groove"
                    if a - b > w:
                        g = round(rng.uniform(b + w, a), 1)
                        if g > a or g - w < b:
                            continue
                        pts += [(d / 2, g), (d / 2 - t, g), (d / 2 - t, g - w), (d / 2, g - w)]
                        notes.append(what)
                        a = g - w - 2.5
        if after is None:
            pts.append((rb, z1) + tail)
            break
        if abs(after - rb) < 1e-9:
            pts.append((rb, z1))
            used = 0
        else:
            if relief_here:
                w, t = relief_here
                pts += [(rb, z1 + w + t / math.tan(math.radians(30))), (rb - t, z1 + w), (rb - t, z1, "r", 0.6)]
            else:
                pts.append((rb, z1) + tail)
            if relief_next:
                w, t = relief_next
                pts += [(after - t, z1, "r", 0.6), (after - t, z1 - w), (after, z1 - w - t / math.tan(math.radians(30)))]
                used = w + 1.8 * t
            else:
                pts.append((after, z1) + lead)
                used = lead[1] if lead else 0
        z = z1
    for choice in (kind, "solid"):
        try:
            return with_inside(rng, pts, length, notes, choice), length, notes
        except Miss as e:
            if choice == "solid":
                raise Reject(str(e))


def disc(rng, simple=False):
    """(contour, length, options) of family b."""
    what = rng.choice(("flange", "flange", "pulley", "bushing", "ring", "cover"))
    notes = [what]
    big = rng.choice({"bushing": (30, 35, 40, 50, 60, 80), "ring": (40, 50, 60, 80, 100, 120, 160)}.get(what, (50, 60, 80, 90, 100, 120, 140, 160)))
    if simple:
        big = max(big, 50)
    R = big / 2
    belts = None
    if what == "pulley":
        belts = rng.choice([b for b in BELTS if R - b[1] > 13.9])
        count = rng.choice((1, 1, 2, 3))
        pitch, side = belts[0] + rng.choice((2.5, 3, 4)), belts[0] / 2 + rng.choice((2.5, 3, 4))
        rim = (count - 1) * pitch + 2 * side
    else:
        rim = rng.choice({"bushing": (5, 6, 8, 10), "ring": (8, 10, 12, 15, 20, 25), "cover": (10, 12, 15, 20)}.get(what, (8, 10, 12, 15, 16, 20, 25, 30)))
    core = R - (belts[1] if belts else 0)                   # radius up to which the faces are free
    sides = []                                              # front, back: (hub radius, hub height, recess radius, recess depth, groove)
    for k in range(2):
        hub = height = rec = deep = 0
        groove = None
        wants = {"flange": 0.75, "pulley": 0.5, "bushing": 1.0, "ring": 0.1, "cover": 0.4}[what] * (1 if k == 0 else 0.35)
        if rng.random() < wants:
            hubs = [d / 2 for d in STD if d >= 16 and d / 2 <= (0.8 * R if what == "bushing" else 0.7 * core)]
            if hubs:
                hub = rng.choice(hubs)
                height = round(rng.uniform(0.6, 2.2) * 2 * hub if what == "bushing" else rng.uniform(5, 1.2 * 2 * hub))
                height = max(3, min(height, 120))
        inner = hub or 12
        width = core - 5 - inner
        if width > 10 and rng.random() < {"cover": 0.9, "pulley": 0.6, "flange": 0.25}.get(what, 0.05):
            w = rng.uniform(max(8, 0.5 * width), width) if hub else 0
            rec = round(2 * (inner + w)) / 2 if hub else round(rng.uniform(inner + 4, core - 4))
            deep = round(rng.uniform(1.5, min(0.35 * rim, 25)), 0)
            deep = max(1, deep)
            if hub and deep + height > 3.5 * (rec - hub):   # rule 3
                deep = rec = 0
        a, b = (rec or hub or 14) + 3, R - (belts[1] if belts else 0) - 3
        if not belts and rng.random() < 0.25:
            gw, gd = rng.choice(((5.2, 3.2), (6.5, 4), (5, 3), (6, 4), (8, 3)))
            if b - a > gw and rim - 2 * deep > 2.5 * gd:
                g = round(rng.uniform(a, b - gw), 1)
                if height == 0 or g - hub > 12 or height < 20:
                    groove = (g, gw, gd)
        sides.append((hub, height, rec, deep, groove))
    if rim - sides[0][3] - sides[1][3] < 4 or rim - sum(s[4][2] if s[4] else 0 for s in sides) < 4:
        raise Reject("the web is too thin")

    def face(side):
        """Points from the mouth outwards, (radius, height above the rim's face)."""
        hub, height, rec, deep, groove = side
        pts = []
        if hub:
            pts.append((hub, height) + notes_of(edge(rng, 0.2 * hub, 0.25 * height), notes))
            pts.append((hub, -deep) + notes_of(foot(rng, 0.3 * height, 2, (rec or R) * 0.3), notes))
        if rec:
            pts.append((rec, -deep) + notes_of(foot(rng, 0.4 * deep, 2), notes))
            pts.append((rec, 0.0) + notes_of(edge(rng, 0.3 * deep, 1, 0.2 * (core - rec)), notes))
            notes.append("recess")
        if groove:
            g, w, d = groove
            pts += [(g, 0.0), (g, -d), (g + w, -d), (g + w, 0.0)]
            notes.append("ring groove")
        return pts

    f, b = face(sides[0]), face(sides[1])
    if sides[0][0]:
        notes.append("hub front")
    if sides[1][0]:
        notes.append("hub back")
    zf = -max(sides[0][1], 0)                               # rim front face
    zb = zf - rim
    length = -zb + max(sides[1][1], 0)
    outer = [(r, zf + h, *c) for r, h, *c in f]
    e0, e1 = (notes_of(edge(rng, 0.2 * rim, 2 if not belts else 0.5, 0.3 * (R - max(s[2], s[0]))), notes) for s in sides)
    outer.append((R, zf) + e0)
    if belts:
        w, d, angles = belts
        half = math.tan(math.radians(rng.choice(angles) / 2)) * d
        for i in range(count):
            m = zf - side - i * pitch
            outer += [(R, m + w / 2), (R - d, m + w / 2 - half), (R - d, m - w / 2 + half), (R, m - w / 2)]
        notes.append("belt groove")
    elif rim >= 10 and rng.random() < 0.3:
        w = rng.choice((2, 3, 4, 5))
        t = rng.choice([x for x in (1, 1.5, 2, 3, 4) if x <= min(1.5 * w, 0.1 * big)])
        if rim > w + 8:
            m = round(rng.uniform(zf - 4, zb + 4 + w), 1)
            outer += [(R, m), (R - t, m), (R - t, m - w), (R, m - w)]
            notes.append("outer groove")
    outer.append((R, zb) + e1)
    outer += [(r, zb - h, *c) for r, h, *c in reversed(b)]
    # the mouths: with no hub the faces run in to the bore, at the depth of a central recess
    r_mouth = min([s[0] for s in sides if s[0]] + [s[2] for s in sides if s[2] and not s[0]] + [g[4][0] for g in sides if g[4] and not g[0]]
                  + [core if not sides[0][0] or not sides[1][0] else 1e9])
    kind = "through" if what == "ring" else rng.choice(("through", "through", "stepped", "stepped", "blind", "solid"))
    d0, d1 = (0 if s[0] else -s[3] for s in sides)          # height of the face at the mouth above the end of the part
    for choice in (kind, "through", "solid"):
        try:
            return _disc_inside(rng, outer, length, notes, choice, r_mouth, d0, d1, sides, what), length, notes
        except Miss as e:
            if choice == "solid":
                raise Reject(str(e))


def _disc_inside(rng, outer, length, notes, choice, r_mouth, d0, d1, sides, what):
    """Like with_inside, for faces that may lie below the ends of the part (a central recess)."""
    zf, zb = d0, -length - d1
    for _ in range(12):
        n = []
        try:
            depth = zf - zb
            cap = [(r_mouth, 0.0), (r_mouth, -depth)]
            if choice == "solid":
                inner = [(0, zb), (0, zf)]
            else:
                c = with_inside(rng, cap, depth, n, choice)
                inner = [(p[0], p[1] + zf, *p[2:]) for p in c.points[2:]]
                if what == "ring":                          # a ring has a wide bore
                    wide = [d for d in STD if 0.45 * outer[0][0] * 2 <= d <= 2 * r_mouth - 8]
                    if not wide:
                        raise Miss("no room for a bore")
                    r = rng.choice(wide) / 2
                    e = edge(rng, 1.5)
                    n = ["through bore"] + (["bore chamfer"] if e and e[0] == "c" else [])
                    inner = [(r, zb) + e, (r, zf) + e]
            whole = Contour(outer + inner)
            if len(whole.points) != len(outer) + len(inner):
                raise Miss("two points of the contour coincide")
            k = len(outer)
            if choice != "solid":
                ends = (zf - 0.6, zb + 0.6)
                half = [p for p in whole.line(k, len(whole.points) - 1) if ends[1] < p[1] < ends[0]]
                if half and not clear_of(whole.line(0, k - 1), half, 2.5):
                    raise Miss("wall under 2 mm")
            notes += n
            return whole
        except Miss as e:
            why = str(e)
    raise Miss(why)


# ------------------------------------------------------------------------------------- features on turned parts

def radial_frame(r, angle, z):
    a = math.radians(angle)
    return Frame((r * math.cos(a), r * math.sin(a), z), (math.cos(a), math.sin(a), 0.0), (0.0, 0.0, 1.0))


def axial_holes(body, rng, contour, name, big=False):
    """Holes on a circle in one of the flat faces square to the axis."""

    def make():
        flat = rng.choice(contour.flats)
        ra, rb = max(flat["ra"], 0), flat["rb"]
        if rb - ra < (18 if big else 9):
            raise Miss("the face is too small")
        frame = Frame((0.0, 0.0, flat["z"]), (0.0, 0.0, float(flat["side"])), (1.0, 0.0, 0.0))
        r = round(((ra + rb) / 2 if rng.random() < 0.6 and ra > 3 else rng.uniform(ra + 4.5, rb - 4.5)) * 2) / 2
        n = rng.choice((3, 4, 5, 6, 8) if big else (2, 3, 4, 6, 6, 8, 12))
        room = min(r - ra, rb - r, r * math.sin(math.pi / n)) - 2.2
        t0 = rng.choice((0, 0, 15, 30, 45))
        places = [(r * math.cos(math.radians(t0 + 360 * i / n)), r * math.sin(math.radians(t0 + 360 * i / n))) for i in range(n)]
        if not big:
            drill(body, rng, frame, places, room, extra=())
        else:
            ds = [d for d in (12, 14, 15, 16, 18, 20, 22, 25, 28, 30, 32, 35, 40) if d / 2 <= room]
            if not ds:
                raise Miss("the face is too small")
            d = rng.choice(ds)
            t = [thickness(body, frame, u, v, d / 2 + 1.5) for u, v in places]
            if not all(f for _, f in t) or t[0][0] > 2.5 * d:
                raise Miss("the hole does not come out in a flat face")
            tool = turned([(0, 0.5), (d / 2, 0.5), (d / 2, -t[0][0] - 1), (0, -t[0][0] - 1)])
            body.cut(name, [frame.moved(u, v).put(tool) for u, v in places],
                     [([frame.at(u, v) for u, v in places], frame.n, d / 2, holder_radius(d), 4 * min(d, 20) + 8 - t[0][0])])
        body.note(name)
    return body.attempt(name, make, 14)


def _runs(land, floor):
    """The z range of a flat at radius `floor` on a land: beyond the land where the part is thinner, else up to a wall."""
    z0 = land["raw0"] + 1 if land["before"] < floor - 0.1 and land["before"] != land["r"] else land["raw0"] if land["sharp0"] and land["before"] > land["r"] else land["z0"] - 2
    z1 = land["raw1"] - 1 if land["after"] < floor - 0.1 and land["after"] != land["r"] else land["raw1"] if land["sharp1"] and land["after"] > land["r"] else land["z1"] + 2
    return z0, z1


def milled_on_turned(body, rng, contour, length, kind):
    lands = [k for k in contour.lands if k["z0"] - k["z1"] >= 6 and k["r"] >= 5]

    def radial(into):
        """Radial holes, blind or into the bore."""
        k = rng.choice(lands)
        r, wide = k["r"], k["z0"] - k["z1"]
        n, a0 = rng.choice((1, 1, 2, 3, 4, 6)), rng.choice((0, 30, 45, 90))
        d = rng.choice([d for d in TAP_DRILLS + CLEARANCE + DOWELS if d <= min(0.6 * r, wide - 5) and n * (d + 3) < 5 * r] or [0])
        if not d:
            raise Miss("the land is too small")
        z = round(rng.uniform(k["z1"] + d / 2 + 2.3, k["z0"] - d / 2 - 2.3) * 2) / 2
        z = min(max(z, k["z1"] + d / 2 + 2.2), k["z0"] - d / 2 - 2.2)
        dip = r - math.sqrt(max(0, r * r - (d / 2 + 2) ** 2)) + 0.3
        frames = [radial_frame(r, a0 + 360 * i / n, z) for i in range(n)]
        h = body.solid.hits(frames[0].at(0, 0, -0.01), neg(frames[0].n))
        if not h:
            raise Miss("no material under the hole")
        t = h[0][0] + 0.01
        if into:
            if t > r - 1 or t > 8 * d or len(h) < 2 or h[1][0] - t < 1.3 * d:
                raise Miss("no bore under the land")
            reach, k2 = d / 2 + 1, math.ceil((d + 2) / 0.4)     # rule 6: a plain bore all along the mouth, no floor, step or groove
            for q in (radial_frame(r, a0 + 360 * i / n, z - reach + 2 * reach * j / k2) for i in range(n) for j in range(k2 + 1)):
                g = body.solid.hits(q.at(0, 0, -0.01), neg(q.n))
                if not g or abs(g[0][0] + 0.01 - t) > 1e-3:
                    raise Miss("the hole meets a floor, step or groove of the bore")
            end = -t - 0.3 * (h[1][0] - t)
            pts, depth, name = [(0, 1), (d / 2, 1), (d / 2, end), (0, end)], t, "radial holes into the bore"
        else:
            top = min(8 * d, t - 2.5 if t < 2 * r - 2 else (r if n == 1 else 0.7 * r)) - d / 2 / TAN59
            if top < d:
                raise Miss("no depth for a hole")
            depth = max(d, round(rng.uniform(d, min(top, 4 * d))))
            if depth > top:
                raise Miss("no depth for a hole")
            pts, name = [(0, 1), (d / 2, 1), (d / 2, -depth), (0, -depth - d / 2 / TAN59)], "radial blind holes"
        seats = [([f.at(0, 0, 0.5)], f.n, d / 2, holder_radius(d), 8 * d + 10 - depth) for f in frames]
        if into:                                            # near the bore the wall ends: ask only down to there
            for f in frames:
                for w in (dip, (dip + t) / 2, t - 0.6):
                    if w < t - 0.3 and not all(body.solid.inside(q) for q in _ring(f.at(0, 0, -w), (f.x, f.y), d / 2 + 2, 12) if math.hypot(q[0], q[1]) > r - t + 0.3):
                        raise Miss("wall under 2 mm")
            body.cut(name, [f.put(turned(pts)) for f in frames], seats, wall=0.1, curved=(frames[0].o, neg(frames[0].n), dip) if n == 1 else None)
        else:
            keep = body.mark()     # one by one, undone together
            try:
                for f, s in zip(frames, seats):
                    body.cut(name, [f.put(turned(pts))], [s], curved=(f.o, neg(f.n), dip))
            except Miss:
                body.undo(keep)
                raise

    def cross_hole():
        k = rng.choice(lands)
        r = k["r"]
        d = rng.choice([d for d in CLEARANCE + DOWELS if d <= min(0.6 * r, k["z0"] - k["z1"] - 5) and 8 * d >= 2 * r] or [0])
        if not d:
            raise Miss("the land is too small")
        z = round(rng.uniform(k["z1"] + d / 2 + 2.3, k["z0"] - d / 2 - 2.3), 1)
        f = radial_frame(r, rng.choice((0, 30, 90)), z)
        h = body.solid.hits(f.at(0, 0, 1), neg(f.n))
        if len(h) != 2 or abs(h[1][0] - 2 * r - 1) > 0.01:
            raise Miss("the way through is not clear")
        dip = r - math.sqrt(r * r - (d / 2 + 2) ** 2) + 0.3
        tool = f.put(turned([(0, 1), (d / 2, 1), (d / 2, -2 * r - 1), (0, -2 * r - 1)]))
        for w in (dip, r, 2 * r - dip):
            if not all(body.solid.inside(q) for q in _ring(f.at(0, 0, -w), (f.x, f.y), d / 2 + 2, 12)):
                raise Miss("wall under 2 mm")
        body.cut("cross hole", [tool], [([f.at(0, 0, 0.5)], f.n, d / 2, holder_radius(d), 8 * d + 10 - 2 * r)], wall=0.3,
                 curved=(f.o, neg(f.n), dip))

    def flats(count, hole=False):
        """1, 2, 4 or 6 flats around a land."""
        k = rng.choice(lands)
        r = k["r"]
        if count == 1:
            floor = r - max(1, round(rng.uniform(0.08, 0.3) * r * 2) / 2)
        else:
            lo, hi = {2: (0.7, 0.93), 4: (0.72, 0.9), 6: (0.84, 0.97)}[count]
            floor = rng.choice([a / 2 for a in ACROSS_FLATS if lo * r <= a / 2 <= hi * r] or [0])
        if floor < 3:
            raise Miss("the land is too small")
        z0, z1 = _runs(k, floor)
        if count < 3 and z0 - z1 > 24 and rng.random() < 0.4:
            z1 = round(rng.uniform(z1 + 6, z0 - 12))
        if z0 - z1 < 7:
            raise Miss("the land is too short")
        a0, frames = rng.choice((0, 0, 30, 45, 90)), []
        for i in range(count):
            frames.append(radial_frame(floor, a0 + 360 * i / count, (z0 + z1) / 2))
        a, b = k["raw0"] - 0.3, k["raw1"] + 0.3             # a recess behind the flat would leave a loose ring
        if not all(body.solid.inside(radial_frame(floor - 2.5, a0 + 360 * i / count, a + (b - a) * j / 8).o) for i in range(count) for j in range(9)):
            raise Miss("nothing solid behind the flat")
        half = r + 2
        tool = up_prism(rounded(z0 - z1, 2 * half, 0), 0, r - floor + 2)
        reach = 4 * cutter((z0 - z1) if z0 - z1 < 21 else 21, 10)
        if r - floor > reach:
            raise Miss("the flat is too deep")
        name = {1: "one flat", 2: "two flats", 4: "square", 6: "hex"}[count]
        keep = body.mark()
        try:
            for f in frames:
                body.cut(name, [f.put(tool)], [([f.at(0, 0, r - floor + 0.5)], f.n, 2, 14, reach)], within=range(keep[3], len(body.removed)))
            if hole:
                f = frames[0]
                inside = min(k["z0"], z0), max(k["z1"], z1)
                u = (inside[0] + inside[1]) / 2 - (z0 + z1) / 2
                chord = math.sqrt(r * r - floor * floor)
                drill(body, rng, f, [(u, 0)], min((inside[0] - inside[1]) / 2, chord) - 2.2, ("blind", "through", "counterbore"),
                      ("flat with hole",), range(keep[3], len(body.removed)))
        except Miss:
            body.undo(keep)
            raise

    def keyway(is_open):
        k = rng.choice([q for q in lands if q["raw0"] == 0 or not is_open] or lands)
        d = 2 * k["r"]
        row = next((q for q in KEYS if q[0] <= d < q[1]), None)
        if not row:
            raise Miss("no key for this diameter")
        w, t = row[2], row[3]
        wide = k["z0"] - k["z1"] - 4
        ls = [q for q in KEY_LENGTHS if 1.5 * w <= q <= min(wide, 2.2 * d)]
        if not ls:
            raise Miss("the land is too short")
        n = rng.choice(ls)
        f = radial_frame(k["r"], rng.choice((0, 90, 180)), 0.0)
        if is_open:                                         # one round end, runs out at the front of a land with nothing before it
            if k["raw0"] != 0:
                raise Miss("the land is not at the end")
            tool = up_prism([(-n, -w / 2, "r", w / 2), (2, -w / 2), (2, w / 2), (-n, w / 2, "r", w / 2)], -t, 3)
            mid = -n / 2
        else:
            mid = round(rng.uniform(k["z1"] + 2 + n / 2, k["z0"] - 2 - n / 2), 1)
            tool = up_prism(rounded(n, w, w / 2, mid), -t, 3)
        dip = k["r"] - math.sqrt(k["r"] ** 2 - (w / 2 + 2) ** 2) + 0.3
        c = cutter(w / 0.95, w / 2)
        body.cut("open keyway" if is_open else "keyway", [f.put(tool)],
                 [([f.at(mid + s * (n - w) / 2, 0, 0.5) for s in (-1, 1)], f.n, w / 2, holder_radius(c), 4 * c + 8 - t)],
                 curved=(f.o, neg(f.n), dip))

    def face_slot(both):
        k = next((q for q in contour.lands if q["raw0"] == 0), None)
        if not k or body.solid.hits((0.0, 0.0, 0.5), (0.0, 0.0, 1.0)):
            raise Miss("nothing to slot")
        r = k["r"]
        w = rng.choice([q for q in (5, 6, 8, 10, 12, 16, 20) if q <= 0.8 * r and (r - q / 2) > 3] or [0])
        if not w:
            raise Miss("the land is too small")
        top = min(4 * cutter(w / 0.95, w), -k["z1"] - 2, 1.2 * r)
        if top < 2:
            raise Miss("the land is too short")
        t = round(rng.uniform(2, top) * 2) / 2
        a0 = rng.choice((0, 45, 90))
        name = "cross slot" if both else "slot across the face"
        f = Frame((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
        tool = f.moved(0, 0, 0, a0).put(up_prism(rounded(2 * r + 2, w, 0), -t, 1))
        if both:
            tool = fuse(tool, f.moved(0, 0, 0, a0 + 90).put(up_prism(rounded(2 * r + 2, w, 0), -t, 1)))
        body.cut(name, [tool], [([(0.0, 0.0, 0.0)], f.n, r, r + 5, 0)])

    def tilted():
        k = next((q for q in contour.lands if q["raw0"] == 0), None)
        if not k:
            raise Miss("nothing to tilt")
        r, wide = k["r"], -k["z1"]
        b = math.radians(rng.choice((30, 45, 45, 60)))
        mouth = min((q["ra"] for q in contour.flats if q["side"] == 1 and q["z"] == 0), default=0)
        lo, hi = 8 * math.cos(b), min(0.7 * r, (wide - 2) / math.tan(b), 40, r - mouth - 4 if mouth > 0.1 else r)
        if hi < lo:
            raise Miss("the land is too small")
        a = round(rng.uniform(lo, hi) * 2) / 2
        a = max(lo, a)
        n = (math.sin(b), 0.0, math.cos(b))
        size = a / math.cos(b)
        f = Frame((r - a / 2, 0.0, -a / 2 * math.tan(b)), n, (0.0, 1.0, 0.0))
        chord = math.sqrt(r * r - (r - a) ** 2)
        spin = rng.choice((0, 90, 180))
        c, s = math.cos(math.radians(spin)), math.sin(math.radians(spin))
        f = Frame((f.o[0] * c, f.o[0] * s, f.o[2]), (n[0] * c, n[0] * s, n[2]), (-s, c, 0.0))
        tool = f.put(up_prism(rounded(2 * chord + 4, size + 60, 0), 0, 80))
        keep = body.mark()
        try:
            body.cut("angled flat", [tool], [([f.at(0, 0, a * math.sin(b) + 0.3)], f.n, size / 2 - 1, 25, 60)], wall=2.0)
            two = chord > 22 and rng.random() < 0.4
            places = [(-chord / 3, 0), (chord / 3, 0)] if two else [(0, 0)]
            drill(body, rng, f, places, min(size / 2, chord) - 2.2, ("blind", "blind", "through"), ("tilted hole",), range(keep[3], len(body.removed)))
        except Miss:
            body.undo(keep)
            raise

    def pin():
        flat = next((q for q in contour.flats if q["side"] == 1 and q["z"] == 0), None)
        if not flat or flat["rb"] - flat["ra"] < 5:
            raise Miss("the face is too small")
        ra, rb = flat["ra"], flat["rb"]
        ds = [q for q in (5, 6, 8, 10, 12, 16, 20, 25) if q <= rb - ra - 1 and (ra > 0 or q < 1.4 * rb)]
        if not ds:
            raise Miss("the face is too small")
        d = rng.choice(ds)
        e = round(rng.uniform(max(ra + d / 2 + 0.5, 1.5), rb - d / 2 - 0.5), 1)
        if e < max(ra + d / 2, 1.4) or e > rb - d / 2 - 0.4:
            raise Miss("the face is too small")
        h = round(rng.uniform(0.6, 2) * d)
        n = rng.choice((1, 1, 2, 3))
        if n > 1 and 2 * e * math.sin(math.pi / n) - d < 8:
            n = 1
        c = rng.choice((0, 0.5, 1))
        for i in range(n):
            q = (e * math.cos(2 * math.pi * i / n), e * math.sin(2 * math.pi * i / n), 0.0)
            if not all(body.solid.inside(add(t, (0, 0, -0.05))) for t in _ring(q, ((1, 0, 0), (0, 1, 0)), d / 2 + 0.3, 12)):
                raise Miss("the pin does not stand on the face")
        for i in range(n):
            f = Frame((e * math.cos(2 * math.pi * i / n), e * math.sin(2 * math.pi * i / n), 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
            body.add("eccentric pin", f.put(turned([(0, -1), (d / 2, -1), (d / 2, h) + (("c", c) if c else ()), (0, h)])))

    if not lands and kind != "eccentric pin":
        body.no_room[f"{kind}: no land"] += 1
        return None
    make = {"radial blind holes": lambda: radial(False), "radial holes into the bore": lambda: radial(True), "cross hole": cross_hole,
            "one flat": lambda: flats(1), "two flats": lambda: flats(2), "square": lambda: flats(4), "hex": lambda: flats(6),
            "flat with hole": lambda: flats(1, True), "keyway": lambda: keyway(False), "open keyway": lambda: keyway(True),
            "slot across the face": lambda: face_slot(False), "cross slot": lambda: face_slot(True), "tilted hole": tilted,
            "eccentric pin": pin}[kind]
    return body.attempt(kind, make, 14)


# ----------------------------------------------------------------------------------------------------------- families

def family_a(rng):
    c, _, notes = shaft(rng)
    return Body(turned(c.points), notes), c


def family_b(rng):
    c, _, notes = disc(rng)
    body = Body(turned(c.points), notes)
    what = notes[0]
    if what in ("flange", "cover", "bushing") and rng.random() < 0.9 or what == "ring" and rng.random() < 0.6:
        axial_holes(body, rng, c, "bolt circle")
    if what in ("pulley", "flange", "cover") and rng.random() < 0.6:
        axial_holes(body, rng, c, "lightening holes", big=True)
    return body, c


def family_c(rng):
    on_shaft = rng.random() < 0.6
    c, length, notes = (shaft if on_shaft else disc)(rng, simple=True)
    body = Body(turned(c.points), ["on a shaft" if on_shaft else "on a disc", *notes])
    kinds = ["radial blind holes", "radial holes into the bore", "cross hole", "one flat", "two flats", "square", "hex", "flat with hole",
             "keyway", "open keyway", "slot across the face", "cross slot", "tilted hole", "eccentric pin"]
    if on_shaft:
        kinds += ["keyway", "open keyway"]
    done, want = 0, rng.randint(1, 4)
    for kind in rng.sample(kinds, 9):
        done += bool(milled_on_turned(body, rng, c, length, kind))
        if done == want:
            break
    if rng.random() < (0.25 if on_shaft else 0.6):
        done += bool(axial_holes(body, rng, c, "axial holes"))
    if not done:
        raise Reject("no milled feature found room")
    return body, c


def break_edges(shape, z, c):
    """Chamfer the outline of a prism at height z."""
    m = BRepFilletAPI_MakeChamfer(shape)
    seen = set()
    for e in explore(shape, TopAbs_EDGE):
        e = as_edge(e)
        q = BRepAdaptor_Curve(e)
        if e.TShape() not in seen and all(abs(q.Value(x).Z() - z) < 1e-6 for x in (q.FirstParameter(), (q.FirstParameter() + q.LastParameter()) / 2, q.LastParameter())):
            seen.add(e.TShape())
            m.Add(c, e)
    m.Build()
    if not m.IsDone():
        raise Reject("the edge chamfer failed")
    return m.Shape()


def family_d(rng):
    plate = rng.random() < 0.55
    if plate:
        W, D, H = rng.choice(range(50, 205, 10)), rng.choice(range(30, 155, 10)), rng.choice((8, 10, 12, 15, 16, 20, 25))
    else:
        W, D, H = rng.choice(range(30, 135, 5)), rng.choice(range(25, 105, 5)), rng.choice((25, 30, 35, 40, 45, 50, 60, 70))
    D = min(D, W)
    x, y, notes = W / 2, D / 2, ["plate" if plate else "block"]
    style = rng.choice(("sharp", "rounded", "rounded", "chamfered", "obround", "notched"))
    if style == "obround" and D > 80:
        style = "rounded"
    c = [(-x, -y), (x, -y), (x, y), (-x, y)]
    if style in ("rounded", "chamfered"):
        some = c if rng.random() < 0.7 else rng.sample(c, 2)
        size = rng.choice([q for q in (3, 4, 5, 6, 8, 10, 12, 15, 20) if q <= D / 4])
        c = [p + ("r" if style == "rounded" else "c", size) if p in some else p for p in c]
    elif style == "obround":
        c = [p + ("r", y) for p in c] if W > D else c
        style = style if W > D else "sharp"
    elif style == "notched":
        r = rng.choice([q for q in RADII if 8 * q >= H] or [10])
        nx, ny = round(rng.uniform(0.2, 0.5) * W), round(rng.uniform(0.2, 0.5) * D)
        if min(nx, ny) < r + 2:
            raise Reject("the notch is too small")
        c = [(-x, -y), (x, -y), (x, y - ny), (x - nx, y - ny, "r", r), (x - nx, y), (-x, y)]
    notes.append(f"{style} outline")
    base = up_prism(c, -H, 0)
    ec = rng.choice((0.5, 1, 1, 1.5, 2))
    flat_sides = style in ("sharp", "rounded", "chamfered")
    bosses = rng.random() < 0.25
    if rng.random() < 0.35 and not bosses:
        base, notes = break_edges(base, 0.0, ec), notes + ["top edge chamfer"]
    if rng.random() < 0.15:
        base, notes = break_edges(base, -float(H), ec), notes + ["bottom edge chamfer"]
    body = Body(base, notes)
    x0, x1, y0, y1 = -x, x, -y, y                           # what is left of the top face
    sites, side_top = [], [0.0] * 4
    top = Frame((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))

    def side(k):
        """Outward direction, direction along the side, distance from the middle, half length."""
        e = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0))[k]
        return e, cross((0.0, 0.0, 1.0), e), (x, y)[k % 2], (y, x)[k % 2]

    if bosses:
        placed = []
        for _ in range(rng.randint(1, 4)):
            r, h = rng.choice((6, 8, 10, 12, 15, 20, 25)), rng.choice((4, 5, 6, 8, 10, 12, 15, 20))
            square = rng.random() < 0.3
            q = r * (1.42 if square else 1)
            if x - q - 3 < 0 or y - q - 3 < 0:
                continue
            u, v = round(rng.uniform(-(x - q - 3), x - q - 3)), round(rng.uniform(-(y - q - 3), y - q - 3))
            if all(math.hypot(u - a, v - b) > q + s + max(8, max(h, t) / 3) for a, b, s, t in placed):
                f = top.moved(u, v)
                if not all(body.solid.inside(add(p, (0, 0, -0.1))) for p in _ring(f.o, (f.x, f.y), q + 2.5, 16)):
                    continue                                # hangs over a notch or a round end
                ch = rng.choice((0, 0, 1))
                body.add("boss", f.put(up_prism(rounded(2 * r, 2 * r, rng.choice((0, 2, 3))), -1, h) if square
                                       else turned([(0, -1), (r, -1), (r, h) + (("c", ch) if ch else ()), (0, h)])))
                placed.append((u, v, q, h))
                if rng.random() < 0.7:
                    holes(body, rng, Site(f.moved(0, 0, h), r, r, "boss"), patterns=("single",))
    elif flat_sides or style == "notched":
        for k in rng.sample(range(4), rng.choice((0, 0, 1, 1, 2)) if flat_sides else 0):
            e, t, half, along = side(k)
            size, deep = round(rng.uniform(0.12, 0.3) * 2 * half), round(rng.uniform(0.2, 0.65) * H)
            if size < 6 or deep < 2:
                continue
            if rng.random() < 0.5 and H >= 20 and 2 * half > 40:
                b = math.radians(rng.choice((30, 45, 45, 60)))
                a = min(size, (H - 6) / math.tan(b) - 0.5)
                if a / math.cos(b) < 10 or side_top[k]:
                    continue
                n = tuple(math.sin(b) * e[i] + (math.cos(b) if i == 2 else 0) for i in range(3))
                f = Frame(tuple(e[i] * (half - a / 2) + (-a / 2 * math.tan(b) if i == 2 else 0) for i in range(3)), n, t)
                body.carve("angled face", f.put(up_prism(rounded(2 * along + 20, a / math.cos(b) + 40, 0), 0, 100)))
                sites.append(("angled", Site(f, along, a / math.cos(b) / 2)))
                side_top[k] = -a * math.tan(b)
                size = a
            else:
                f = Frame(tuple(e[i] * (half - size) for i in range(3)), (0.0, 0.0, 1.0), e)
                body.carve("step", f.put(up_prism([(0, -along - 5), (size + 5, -along - 5), (size + 5, along + 5), (0, along + 5)], -deep, 5)))
                sites.append(("step", Site(f.moved(size / 2, 0, -deep), size / 2, along)))
                side_top[k] = -deep
            if k == 0:
                x1 -= size
            elif k == 1:
                y1 -= size
            elif k == 2:
                x0 += size
            else:
                y0 += size
        if rng.random() < 0.25 and flat_sides:
            deep = round(rng.uniform(0.3, 0.7) * H)
            r = rng.choice([q for q in RADII if 8 * q >= deep] or [10])
            u, v = round(rng.uniform(0.15, 0.3) * W), round(rng.uniform(0.15, 0.3) * D)

            def notch():
                if min(u, v) < r + 2 or deep < 3:
                    raise Miss("the notch is too small")
                sx, sy = rng.choice((-1, 1)), rng.choice((-1, 1))
                pts = [(sx * (x - u), sy * (y - v), "r", r), (sx * (x + 5), sy * (y - v)), (sx * (x + 5), sy * (y + 5)), (sx * (x - u), sy * (y + 5))]
                f = top
                body.cut("corner notch", [f.put(up_prism(pts, -deep, 1))], [([(sx * (x - u / 2), sy * (y - v / 2), 0.0)], (0.0, 0.0, 1.0), 1.5, 14, 8 * r + 8 - deep)])
            body.attempt("corner notch", notch, 4)
    f = top.moved((x0 + x1) / 2, (y0 + y1) / 2)
    main = Site(f, (x1 - x0) / 2, (y1 - y0) / 2, "top")
    sites.insert(0, ("top", main))
    kinds = ["closed pocket", "closed pocket", "round pocket", "open pocket", "through pocket", "pocket with island", "slot", "slot"]
    for _ in range(rng.choice((0, 1, 1, 2, 2, 3))):
        kind = rng.choice(kinds)
        floor = pocket(body, rng, main, kind)
        if isinstance(floor, Site):
            if rng.random() < 0.3 and kind != "slot":
                pocket(body, rng, floor, rng.choice(("closed pocket", "round pocket")), ("pocket in pocket",))
            if rng.random() < 0.3:
                holes(body, rng, floor, ("hole in pocket floor",))
    for _ in range(rng.choice((1, 1, 2, 3))):
        holes(body, rng, main)
    for what, s in sites[1:]:
        if rng.random() < 0.7:
            holes(body, rng, s, ("hole in angled face",) if what == "angled" else (),
                  patterns=("single", "row", "corners"), kinds=("blind",) if what == "angled" else None)
    if rng.random() < 0.25:
        low = Site(Frame((0.0, 0.0, -float(H)), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)), x, y, "bottom")
        if rng.random() < 0.6:
            pocket(body, rng, low, rng.choice(("closed pocket", "round pocket", "slot")), ("bottom pocket",))
        else:
            holes(body, rng, low)
    if H >= 12:
        for k in rng.sample(range(4), rng.choice((0, 1, 1, 2, 3))):
            e, t, half, along = side(k)
            if style == "obround" and k % 2 == 0:
                continue
            tall = H + side_top[k]
            f = Frame(tuple(e[i] * half + (side_top[k] - tall / 2 if i == 2 else 0) for i in range(3)), e, t)
            s = Site(f, along, tall / 2, "side")
            if tall >= 28 and rng.random() < 0.3:
                pocket(body, rng, s, rng.choice(("closed pocket", "slot", "round pocket")), ("side pocket",))
            holes(body, rng, s, ("side hole",), patterns=("single", "single", "row"))
    if len(body.options) == len(notes):
        raise Reject("no feature found room")
    return body, None


def family_e(rng):
    what = rng.choice(("angle bracket", "angle bracket", "channel", "clevis", "pillow block", "housing", "housing", "ribbed plate", "tee"))
    up, X = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
    T = rng.choice((6, 8, 10, 12, 15))                      # thickness of the base; its top is z = 0

    def bore(body, frame, name, sizes, room):
        """A large hole square through one or more walls in line."""
        def make():
            ds = [d for d in sizes if d / 2 <= room]
            if not ds:
                raise Miss("the wall is too small")
            d = rng.choice(ds)
            h = body.solid.hits(frame.at(0, 0, 0.2), neg(frame.n))
            deep = h[-1][0]
            if deep > 8 * d:
                raise Miss("the bore is too deep")
            c = rng.choice((0, 0, 1)) if d / 2 + 1 <= room else 0
            pts = [(0, 1), (d / 2 + c, 1)] + ([(d / 2 + c, 0), (d / 2, -c)] if c else []) + [(d / 2, -deep - 1), (0, -deep - 1)]
            body.cut(name, [frame.put(turned(pts))], [([frame.at(0, 0)], frame.n, d / 2, holder_radius(d), 8 * d + 10 - deep)])
        return body.attempt(name, make, 6)

    if what in ("angle bracket", "tee"):
        W, L, H, t = rng.choice(range(25, 105, 5)), rng.choice(range(40, 105, 5)), rng.choice(range(30, 85, 5)), rng.choice((6, 8, 10, 12))
        x0 = -L / 2 if what == "angle bracket" else rng.choice((-t / 2, -L / 6))
        narrow = W - 2 * rng.choice((4, 6, 8)) if rng.random() < 0.3 and W > 45 else W
        r = rng.choice([q for q in (5, 6, 8, 10, 12, 15) if 2 * q < min(narrow, W, L) - 4])
        notes = [what]
        rounded_ends = rng.random() < 0.6
        base = up_prism([(-L / 2, -W / 2), (L / 2, -W / 2) + (("r", r) if rounded_ends else ()), (L / 2, W / 2) + (("r", r) if rounded_ends else ()), (-L / 2, W / 2)], -T, 0)
        wall_pts = [(-narrow / 2, -T), (narrow / 2, -T), (narrow / 2, H) + (("r", r) if rounded_ends else ()), (-narrow / 2, H) + (("r", r) if rounded_ends else ())]
        body = Body(base, notes + (["rounded ends"] if rounded_ends else []))
        body.add("wall", prism(wall_pts, (x0, 0, 0), (0, 1, 0), (1, 0, 0), t))
        xw = x0 + t
        fillet = narrow == W and rng.random() < 0.35
        if fillet:
            fr = rng.choice([q for q in (3, 4, 5, 6, 8, 10) if 8 * q >= W / 2] or [10])
            corners = [(xw, 1)] + ([(x0, -1)] if what == "tee" else [])
            tri = [prism([(-s, -1), (s * fr, -1), (s * fr, 0), (0, fr), (-s, fr)][::s], (cx, W / 2, 0), (1, 0, 0), (0, -1, 0), W) for cx, s in corners]
            for (cx, s), wedge in zip(corners, tri):        # prism's y runs up when its normal is -Y
                body.add("inner fillet", cut(wedge, Frame((cx + s * fr, W / 2 + 1, fr), (0.0, 1.0, 0.0), X).put(turned([(0, 0), (fr, 0), (fr, -W - 2), (0, -W - 2)]))))
        elif rng.random() < 0.55:
            free = L / 2 - xw
            rh, rl = round(rng.uniform(0.5, 0.95) * H), round(rng.uniform(0.5, 0.95) * free)
            rt = rng.choice((5, 6, 8, 10))
            rr = rng.choice([q for q in (3, 4, 5, 6, 8, 10) if 8 * q >= H] or [0])       # rule 3: down from the top of the wall
            ys = [0.0] if narrow < 60 or rng.random() < 0.6 else [-narrow / 4, narrow / 4]
            if rr and rl > rr + 6 and narrow / 2 / len(ys) - rt / 2 > max(rr * 2, 10):
                for y in ys:
                    foot_pts = [(-1, -rt / 2 - rr), (0, -rt / 2 - rr), (rr, -rt / 2), (rl, -rt / 2), (rl, rt / 2), (rr, rt / 2), (0, rt / 2 + rr), (-1, rt / 2 + rr)]
                    plan = up_prism(foot_pts, -1, rh)
                    for s in (-1, 1):
                        plan = cut(plan, up_prism(rounded(2 * rr, 2 * rr, rr, rr, s * (rt / 2 + rr)), -2, rh + 1))
                    low = rng.choice((4, 6))
                    slope = prism([(0, rh), (rl + 1, low - (rh - low) / rl), (rl + 1, rh + 5), (0, rh + 5)], (0, 60, 0), (1, 0, 0), (0, -1, 0), 120)
                    body.add("rib", Frame((xw, y, 0.0), up, X).put(cut(plan, slope)))
        sites = [Site(Frame(((xw + L / 2) / 2, 0.0, 0.0), up, X), (L / 2 - xw) / 2, W / 2), Site(Frame((xw, 0.0, H / 2), X, (0.0, 1.0, 0.0)), narrow / 2, H / 2)]
        if what == "tee" and x0 + L / 2 > 16:
            sites.append(Site(Frame(((x0 - L / 2) / 2, 0.0, 0.0), up, X), (x0 + L / 2) / 2, W / 2))
        if rng.random() < 0.4:
            bore(body, Frame((xw, 0.0, H - min(H, narrow) / 2), X, (0.0, 1.0, 0.0)), "wall bore", (12, 15, 16, 20, 22, 25, 26, 30, 35, 40, 47), min(H, narrow) / 2 - 5)
        if rng.random() < 0.35:
            pocket(body, rng, rng.choice(sites), "slot")
        for s in sites:
            for _ in range(rng.choice((1, 1, 2))):
                holes(body, rng, s)
    elif what in ("channel", "clevis"):
        gap, t, H, W = rng.choice((12, 15, 16, 20, 25, 30, 40)), rng.choice((6, 8, 10, 12, 15)), rng.choice(range(20, 75, 5)), rng.choice(range(20, 85, 5))
        if what == "clevis":
            W = min(W, 50)
        if H > 4 * cutter(gap, 10):
            raise Reject("the channel is too deep")
        ears = 2 if what == "channel" or rng.random() < 0.8 else 3
        B = ears * t + (ears - 1) * gap                     # size along x
        ext = rng.choice((0, 0, 15, 20, 25)) if what == "clevis" else 0
        round_top = what == "clevis" or rng.random() < 0.4
        R = W / 2 if what == "clevis" and H > W / 2 + 2 else rng.choice([q for q in (4, 5, 6, 8, 10) if q < min(W, H) / 2 - 1])
        ear = [(-W / 2, -T), (W / 2, -T), (W / 2, H) + (("r", R) if round_top else ()), (-W / 2, H) + (("r", R) if round_top else ())]
        body = Body(up_prism(rounded(B + 2 * ext, W, rng.choice((0, 4, 5)) if ext else 0), -T, 0), [what] + (["rounded ends"] if round_top else []))
        for i in range(ears):
            body.add("wall", prism(ear, (-B / 2 + i * (t + gap), 0, 0), (0, 1, 0), (1, 0, 0), t))
        z = H - R if what == "clevis" and R == W / 2 else round(rng.uniform(0.45, 0.65) * H)
        f = Frame((B / 2, 0.0, z), X, (0.0, 1.0, 0.0))
        if rng.random() < 0.85 or what == "clevis":
            bore(body, f, "cross bore", (6, 8, 10, 12, 14, 15, 16, 20, 25, 30), min(H - z, W / 2, z) - 4)
        floor = Site(Frame((-(B / 2 - t - gap / 2) if ears == 3 else 0.0, 0.0, 0.0), up, (0.0, 1.0, 0.0)), W / 2, gap / 2)
        holes(body, rng, floor, patterns=("single", "row"))
        if ext:
            for s in (-1, 1):
                holes(body, rng, Site(Frame((s * (B / 2 + ext / 2), 0.0, 0.0), up, (0.0, 1.0, 0.0)), W / 2, ext / 2), patterns=("single", "row"))
        if what == "channel":
            holes(body, rng, Site(Frame((B / 2, 0.0, H / 2), X, (0.0, 1.0, 0.0)), W / 2, H / 2), patterns=("single", "row", "corners"))
            if rng.random() < 0.3:
                pocket(body, rng, Site(Frame((0.0, 0.0, -float(T)), neg(up), (0.0, 1.0, 0.0)), W / 2, B / 2), "slot")
    elif what == "pillow block":
        d = rng.choice((26, 32, 35, 42, 47, 52, 62))
        R = d / 2 + rng.choice((6, 8, 10, 12))
        deep, foot_l = rng.choice((16, 20, 25, 30, 40)), rng.choice((18, 20, 25, 30))
        z = max(R - T + 4, R * 0.7) if rng.random() < 0.5 else R + 4
        z = round(z)
        body = Body(up_prism(rounded(2 * R + 2 * foot_l, deep, rng.choice((0, 3, 5, 6))), -T, 0), [what, "rounded ends"])
        body.add("wall", prism([(-R, -T), (R, -T), (R, z + R, "r", R), (-R, z + R, "r", R)], (0, deep / 2, 0), (1, 0, 0), (0, -1, 0), deep))
        f = Frame((0.0, -deep / 2, float(z)), (0.0, -1.0, 0.0), X)
        if z - d / 2 < -T + 3:
            raise Reject("the bore is too low")
        bore(body, f, "cross bore", (d,), d / 2) or _reject("no bore in the pillow block")
        if rng.random() < 0.5:                              # screws of the bearing cover, around the bore
            def cover():
                n, r = rng.choice((3, 4, 6)), (d / 2 + R) / 2
                q = [(r * math.cos(math.radians(90 + 360 * i / n)), r * math.sin(math.radians(90 + 360 * i / n))) for i in range(n)]
                drill(body, rng, f, q, (R - d / 2) / 2 - 2.05, ("blind",), ("cover holes",))
            body.attempt("cover holes", cover, 6)
        for s in (-1, 1):
            holes(body, rng, Site(Frame((s * (R + foot_l / 2), 0.0, 0.0), up, X), foot_l / 2, deep / 2), patterns=("single", "row"), kinds=("through", "counterbore", "blind"))
    elif what == "housing":
        W, D, H = rng.choice(range(60, 165, 10)), rng.choice(range(50, 125, 10)), rng.choice((25, 30, 35, 40, 50, 60))
        D = min(D, W)
        t, r = rng.choice((3, 4, 5, 6, 8)), rng.choice((3, 4, 5, 6, 8))
        if H > 8 * r:
            raise Reject("the housing is too deep for its corners")
        outer_r = r + t if rng.random() < 0.6 else rng.choice((0, 3, 5))
        lug = rng.choice((0, 0, 14, 16, 20))
        body = Body(up_prism(rounded(W, D, outer_r), -T, H), [what])
        if lug:
            body._set(fuse(body.solid.shape, up_prism(rounded(W + 2 * lug, D, rng.choice((4, 5, 6))), -T, 0)))
        w, h = W / 2 - t, D / 2 - t
        posts = rng.random() < 0.6 and min(w, h) > 26
        s = rng.choice((9, 10, 12)) - t / 2 if posts else 0
        s = round(max(s, r + 1.5))
        pts = [(-w, -h), (w, -h), (w, h), (-w, h)]
        if posts:
            full = []
            for (px, py), (qx, qy) in zip(pts, ((1, 1), (-1, 1), (-1, -1), (1, -1))):
                p1, p2, p3 = (px, py + qy * s, "r", r), (px + qx * s, py + qy * s, "r", 2), (px + qx * s, py, "r", r)
                full += [p1, p2, p3] if qx * qy > 0 else [p3, p2, p1]
            if s < r + 2.2:
                full = [p[:2] + (("r", r) if p[3] == r else ()) for p in full]
            pts = full
        else:
            pts = [p + ("r", r) for p in pts]
        body.carve("corner posts" if posts else "cavity", up_prism(pts, 0, H + 1))
        lid = Frame((0.0, 0.0, float(H)), up, X)
        if posts:
            m = (t + s) / 2
            q = [(a * (W / 2 - m), b * (D / 2 - m)) for a in (-1, 1) for b in (-1, 1)]
            body.attempt("cover holes", lambda: drill(body, rng, lid, q, (t + s) / 2 - 2.05, ("blind",), ("cover holes",)), 6)
        if rng.random() < 0.4 and min(w, h) > 25 and T >= 6:
            b, bh = rng.choice((6, 8, 10)), round(rng.uniform(0.2, 0.7) * H)
            f = Frame((0.0, 0.0, 0.0), up, X)
            body.add("boss", f.put(turned([(0, -1), (b, -1), (b, bh), (0, bh)])))
            holes(body, rng, Site(f.moved(0, 0, bh), b, b), patterns=("single",))
        else:
            holes(body, rng, Site(Frame((0.0, 0.0, 0.0), up, X), w, h))
        for k in rng.sample(range(4), rng.choice((0, 1, 1, 2))):
            e = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0))[k]
            half, along = ((W, D) if k % 2 == 0 else (D, W))
            f = Frame(tuple(e[i] * half / 2 + (H / 2 if i == 2 else 0) for i in range(3)), e, cross(up, e))
            if rng.random() < 0.6:
                bore(body, f, "wall bore", (10, 12, 16, 20, 22, 26, 30, 35, 40), min(H / 2 - 4, along / 2 - t - r - s - 3))
            else:
                holes(body, rng, Site(f, along / 2 - t, H / 2), ("side hole",), patterns=("single", "row"), kinds=("through",))
        if lug:
            for s in (-1, 1):
                holes(body, rng, Site(Frame((s * (W / 2 + lug / 2), 0.0, 0.0), up, (0.0, 1.0, 0.0)), D / 2, lug / 2), patterns=("single", "row"), kinds=("through",))
    else:                                                   # ribbed plate: pockets side by side with ribs between them
        nx, ny, rib = rng.randint(2, 4), rng.randint(1, 3), rng.choice((3, 4, 5, 6))
        px, py, r, H = rng.choice((22, 25, 30, 35, 40, 45)), rng.choice((22, 25, 30, 35, 40)), rng.choice((3, 4, 5, 6)), rng.choice((12, 15, 16, 20, 25))
        edge_w = rng.choice((5, 8, 12, 15))
        W, D = nx * px + (nx - 1) * rib + 2 * edge_w, ny * py + (ny - 1) * rib + 2 * edge_w
        body = Body(up_prism(rounded(W, D, rng.choice((0, 5, 8))), -H, 0), [what])
        deep = min(H - rng.choice((3, 4, 5)), 8 * r)
        for i in range(nx):
            for j in range(ny):
                u, v = (i - (nx - 1) / 2) * (px + rib), (j - (ny - 1) / 2) * (py + rib)
                body.carve("closed pocket" if i + j else "rib", up_prism(rounded(px, py, r, u, v), -deep, 1))
        top = Frame((0.0, 0.0, 0.0), up, X)
        if edge_w >= 12:
            holes(body, rng, Site(top, W / 2, D / 2), patterns=("corners",))
        holes(body, rng, Site(Frame(((-(nx - 1) / 2) * (px + rib), (-(ny - 1) / 2) * (py + rib), -float(deep)), up, X), px / 2, py / 2))
        if H >= 15 and rng.random() < 0.5:
            holes(body, rng, Site(Frame((W / 2, 0.0, -H / 2), X, (0.0, 1.0, 0.0)), D / 2, H / 2), ("side hole",), patterns=("single", "row"), kinds=("blind",))
    return body, None


def _reject(why):
    raise Reject(why)


BUILDERS = {"a": family_a, "b": family_b, "c": family_c, "d": family_d, "e": family_e}
import random_shapes  # noqa: E402  families f to i; it needs all of the above
BUILDERS.update(random_shapes.BUILDERS)
OPTIONS.update(random_shapes.OPTIONS)


# ------------------------------------------------------------------------------------------------------- one part

def family_of(seed):
    return ORDER[(seed - 1) % len(ORDER)]


def make(seed):
    """(shape in its design position, description)."""
    family = family_of(seed)
    rejected = collections.Counter()
    for attempt in range(60):
        rng = random.Random(f"part {seed} {attempt}")
        try:
            shape = finish(*(built := BUILDERS[family](rng)))
            body = built[0]
        except (Reject, Miss) as e:
            rejected[str(e)] += 1
            continue
        except NO_PART as e:
            rejected[f"fault: {type(e).__name__}"] += 1
            continue
        except Exception as e:                              # OpenCASCADE raises its own classes
            if not type(e).__module__.startswith("OCP"):
                raise
            rejected[f"kernel: {type(e).__name__}"] += 1
            continue
        size = [[1e9, -1e9] for _ in range(3)]
        for p, _, _ in surface_samples(shape, cap=10 ** 9):
            size = [[min(a, c), max(b, c)] for (a, b), c in zip(size, p)]
        return shape, {
            "seed": seed, "version": VERSION, "family": family, "options": sorted(set(body.options)), "faces": len(explore(shape, TopAbs_FACE)),
            "volume": round(volume(shape), 2), "size": [round(b - a) for a, b in size], "attempts": attempt + 1,
            "rejected": dict(sorted(rejected.items())), "no_room": dict(sorted(body.no_room.items()))}
    raise RuntimeError(f"seed {seed}: no part in 60 attempts: {dict(rejected)}")


def write(seed, folder):
    """Write part_<seed>.stp in a random position, unit and schema. Returns (path, description)."""
    shape, about = make(seed)
    rng = random.Random(f"pose {seed}")
    t = gp_Trsf()
    if rng.random() < 0.8:
        t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(*(rng.gauss(0, 1) for _ in range(3)))), rng.uniform(0, 2 * math.pi))
    t.SetTranslationPart(gp_Vec(*(round(rng.uniform(-200, 200), 1) for _ in range(3))))
    about["unit"], about["schema"] = rng.choice(("MM", "MM", "INCH")), rng.choice(("AP203", "AP214IS", "AP242DIS"))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"part_{seed:04d}.stp"
    write_step(BRepBuilderAPI_Transform(shape, t, True).Shape(), path, about["unit"], about["schema"])
    about["file"] = path.name
    return path, about


# ----------------------------------------------------------------------------------------------- running the program

UNSAFE = "UNSAFE: gouge or collision"
OUTCOMES = (UNSAFE, "crash", "failed", "timeout", "generator", "incomplete", "complete")


def normalised(reason):
    """The reason without what differs from part to part, so that equal troubles group."""
    s = re.sub(r"\b([A-Z]{1,2}|op |operation )?-?\d+(\.\d+)?([eE]-?\d+)?", lambda m: (m[1] or "") + "#", reason)
    s = re.sub(r"-?\d+(\.\d+)?", "#", s)
    s = re.sub(r"[XYZ]#( [XYZ]#)*( \(part frame\))?", "a point", s)
    return re.sub(r"#(, #)+", "#", s).strip()


def reasons(out):
    """(outcome or None, every reason why the part is not complete) from the files the program wrote."""
    read = lambda n: json.loads((out / f"{n}.json").read_text())
    verify, plan, feats = read("verify"), read("plan"), read("features")
    kind = {f["id"]: f["type"] for f in feats["features"]}
    bad = []
    if verify["gouge"]["max"] > verify["tolerance"]:
        worst = [f for f in verify["features"] if f.get("gouge", 0) > verify["tolerance"]]
        bad += [f"gouge in {kind.get(f['id'], '?')}" for f in worst] or ["gouge outside every feature"]
    op = {o["id"]: o["type"] for o in plan["operations"]}
    bad += [f"collision: {c['kind']} in {op.get(c['op'], c['op'])}" for c in verify["collisions"]]
    if bad:
        bad = [b for b, _ in collections.Counter(bad).most_common()]
    rest = [f"not planned, {kind.get(n['feature'], '?')}: {n['reason']}" for n in plan["not_planned"]]
    first = json.loads(next(out.glob("*.cnci")).open(encoding="utf-8").readline())
    rest += [f"not cut, {op.get(s['op'], '?')}: {s['reason']}" for s in first.get("info", {}).get("skipped", [])
             if "finds nothing it can remove" not in s["reason"]]
    rest += [f"not recognised: faces {', '.join(feats['unrecognised'])}"] if feats["unrecognised"] else []
    left = [f"left uncut, {kind.get(f['id'], '?')}: {f.get('note', 'no note')}" for f in verify["features"] if not f["passed"]]
    if not bad and not rest:
        rest = left or [f"warning: {w}" for w in verify.get("warnings", [])] or ["no reason given"]
    return (UNSAFE if bad else None), bad + rest


def run_one(seed, out, limit):
    folder = Path(out) / f"{seed:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    r = {"seed": seed, "family": family_of(seed), "exit": None, "seconds": 0.0, "reasons": []}
    command, last = [sys.executable, __file__, "--write", str(seed), "--out", str(folder)], ""
    try:
        made = subprocess.run(command, capture_output=True, text=True, env=env, timeout=600)
        if made.returncode:
            last = (made.stderr.strip() or f"exit {made.returncode}").splitlines()[-1]
    except subprocess.TimeoutExpired:
        last = "no part within 600 s"
    if last:
        r.update(outcome="generator", reasons=[f"generator: {last}"])
    else:
        r["part"] = json.loads(made.stdout.splitlines()[-1])
        result = folder / "out"
        for old in result.glob("*"):
            old.unlink()
        start = time.time()
        try:
            p = subprocess.run([sys.executable, "-m", "cncid", str(folder / r["part"]["file"]), "-o", str(result)], cwd=ROOT,
                               capture_output=True, text=True, timeout=limit, env=env)
            r["exit"] = p.returncode
            (folder / "log.txt").write_text(p.stdout + "\n" + p.stderr)
            if p.returncode in (0, 1, 2) and "SIMULATION" in p.stdout:   # it came to its report
                unsafe, why = reasons(result)
                r["outcome"] = unsafe or {0: "complete", 2: "incomplete"}.get(p.returncode, "failed")
                r["reasons"] = [] if r["outcome"] == "complete" else why
            else:
                last = (p.stderr.strip() or f"exit {p.returncode}").splitlines()[-1]
                r["outcome"] = "crash" if "Traceback" in p.stderr or p.returncode < 0 else "failed"
                r["reasons"] = [last.replace(r["part"]["file"], "part")]
        except subprocess.TimeoutExpired:
            r.update(outcome="timeout", reasons=[f"no result within {limit:g} s"])
        r["seconds"] = round(time.time() - start, 1)
    (folder / "result.json").write_text(json.dumps(r, indent=1))
    return r


def summary(results):
    lines, n = [], len(results)
    versions = sorted({r.get("part", {}).get("version", 0) for r in results} - {0})
    lines.append(f"\ngenerator version {', '.join(map(str, versions)) or VERSION}: {n} parts" + (f", median {statistics.median(r['seconds'] for r in results):.0f} s" if n else ""))
    lines.append(f"{'family':28}" + "".join(f"{f:>6}" for f in FAMILIES) + f"{'all':>6}")
    count = collections.Counter((r["outcome"], r["family"]) for r in results)
    for o in OUTCOMES:
        row = [count[o, f] for f in FAMILIES]
        if sum(row):
            lines.append(f"{o:28}" + "".join(f"{c:6}" for c in row) + f"{sum(row):6}")
    groups = {}
    for r in results:
        for i, why in enumerate(dict.fromkeys(map(normalised, r["reasons"]))):
            groups.setdefault((r["outcome"] == UNSAFE and why.startswith(("gouge", "collision")), why), []).append((r["seed"], i == 0))
    for serious, title in ((True, "GOUGES AND COLLISIONS, the most serious group"), (False, "REASONS")):
        some = sorted(((k[1], v) for k, v in groups.items() if k[0] == serious), key=lambda q: (-len(q[1]), q[0]))
        if some:
            lines += ["", f"{title}  (parts; of these, it is the first reason of; seeds)"]
            lines += [f"{len(v):4} {sum(first for _, first in v):4}  {why}\n           seeds {', '.join(str(s) for s, _ in sorted(v, key=lambda q: (not q[1], q[0]))[:5])}"
                      for why, v in some]
    return "\n".join(lines)


def collect(out):
    results = [json.loads(p.read_text()) for p in sorted(Path(out).glob("[0-9]*/result.json"))]
    (Path(out) / "results.json").write_text(json.dumps(results, indent=1))
    return results


def check(seeds):
    """The generator alone."""
    seen, faces, tries, rejected, missed, slow = {f: collections.Counter() for f in FAMILIES}, {f: [] for f in FAMILIES}, [], collections.Counter(), collections.Counter(), []
    for s in seeds:
        start = time.time()
        shape, about = make(s)
        seen[about["family"]].update(about["options"])
        faces[about["family"]].append(about["faces"])
        tries.append(about["attempts"])
        rejected.update({f"{about['family']}: {k}": v for k, v in about["rejected"].items()})
        missed.update({f"{about['family']}: {k}": v for k, v in about["no_room"].items()})
        slow.append((time.time() - start, s))
        assert math.isfinite(about["volume"]) and about["volume"] > 0
    print(f"generator version {VERSION}: {len(tries)} parts, {statistics.mean(tries):.1f} drawings per part, {sum(t for t, _ in slow) / len(slow):.1f} s each, slowest {max(slow)}")
    absent = []
    for f in FAMILIES:
        if faces[f]:
            print(f"\nfamily {f}: {len(faces[f])} parts, faces {min(faces[f])} to {max(faces[f])}, median {statistics.median(faces[f]):g}")
            print("  " + ", ".join(f"{o} {seen[f][o]}" for o in OPTIONS[f]))
            absent += [f"{f}: {o}" for o in OPTIONS[f] if not seen[f][o]]
    print("\nnever seen: " + (", ".join(absent) or "none"))
    print("\nrejected drawings\n" + "\n".join(f"{v:5}  {k}" for k, v in rejected.most_common()))
    print("\nfeatures without room\n" + "\n".join(f"{v:5}  {k}" for k, v in missed.most_common(40)))
    return 1 if absent else 0


def seed_list(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=seed_list, default="1-20", help="1-200 or 3,8,20-30")
    p.add_argument("--family", choices=list(FAMILIES), help="only the seeds of this family")
    p.add_argument("--out", type=Path, default=ROOT / "out" / "random")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--limit", type=float, default=180, help="seconds for one run of the program")
    p.add_argument("--write", type=int, metavar="SEED", help="only write this part into --out")
    p.add_argument("--report", type=Path, metavar="DIR", help="only print the summary of the results in DIR")
    p.add_argument("--check", action="store_true", help="only make the parts and print statistics")
    a = p.parse_args()
    if a.write is not None:
        print(json.dumps(write(a.write, a.out)[1]))
        return 0
    if a.report:
        print(summary(collect(a.report)))
        return 0
    seeds = [s for s in a.seeds if a.family in (None, family_of(s))]
    if a.check:
        return check(seeds)
    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(a.jobs) as pool:
        for f in as_completed([pool.submit(run_one, s, a.out, a.limit) for s in seeds]):
            r = f.result()
            results.append(r)
            mark = "" if r["outcome"] in ("complete", "incomplete") else r["outcome"] + ": "
            print(f"{r['seed']:5} {r['family']}  exit {'-' if r['exit'] is None else r['exit']}  {r['seconds']:6.1f} s  "
                  f"{(mark + r['reasons'][0])[:220] if r['reasons'] else 'complete'}", flush=True)
    collect(a.out)
    print(summary(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
