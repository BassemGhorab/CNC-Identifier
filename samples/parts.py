"""The sample parts: geometry and ground truth side by side.

Each function returns (shape, truth). Truth is written from the DESIGN dimensions, never measured from the model, so a
test that compares the recogniser with it is an independent check. All coordinates are in the truth frame (see cad.py).

Feature fields: type, dia / width / depth / length (mm), at = position of the mouth, dir = unit vector INTO the material,
z = [front, back] for turned features. `count` equal features are listed once with every position in `at`.
"""
import math

from cad import box, cut, drill, fuse, prism, slot, turned, unit

S45 = math.sqrt(0.5)


def polar(r, deg, z=0.0):
    return (round(r * math.cos(math.radians(deg)), 6), round(r * math.sin(math.radians(deg)), 6), z)


def hole(dia, at, direction, depth, **more):
    at = [at] if isinstance(at[0], (int, float)) else at
    return {"type": "hole", "dia": dia, "at": [list(p) for p in at], "dir": list(direction), "depth": depth,
            "count": len(at), **more}


def motor_shaft():
    s = turned([(0, 0), (10, 0, "c", 1), (10, -30), (15, -30, "c", 1), (15, -60), (14.3, -60), (14.3, -61.6),
                (15, -61.6), (15, -70, "r", 1), (20, -70, "c", 1), (20, -110, "c", 1), (15, -110, "r", 1),
                (15, -160, "c", 1), (0, -160)])
    return s, dict(
        name="Motor output shaft", process="turning", setups=2, stock={"form": "round_bar", "min_dia": 40, "min_len": 160},
        features=[{"type": "od_step", "dia": 20, "z": [0, -30]}, {"type": "od_step", "dia": 30, "z": [-30, -70]},
                  {"type": "od_step", "dia": 40, "z": [-70, -110]}, {"type": "od_step", "dia": 30, "z": [-110, -160]},
                  {"type": "od_groove", "dia": 28.6, "width": 1.6, "z": [-60, -61.6], "note": "DIN 471 circlip, 30 shaft"}])


def bearing_sleeve():
    s = turned([(21, 0, "c", 1), (30, 0, "c", 1), (30, -37, "r", 1), (40, -37, "c", 1), (40, -45, "c", 1), (17.5, -45, "c", 1),
                (17.5, -16), (21, -16), (21, -13.85), (22.25, -13.85), (22.25, -12), (21, -12)])
    return s, dict(
        name="Bearing sleeve with flange", process="turning", setups=2,
        stock={"form": "round_bar", "min_dia": 80, "min_len": 45},
        features=[{"type": "od_step", "dia": 60, "z": [0, -37]}, {"type": "od_step", "dia": 80, "z": [-37, -45]},
                  {"type": "bore", "dia": 42, "z": [0, -16], "note": "6004 bearing seat"},
                  {"type": "bore", "dia": 35, "z": [-16, -45], "through": True},
                  {"type": "id_groove", "dia": 44.5, "width": 1.85, "z": [-12, -13.85], "note": "DIN 472 circlip, 42 bore"}])


def belt_pulley():
    half_top, depth = 6.35, 14.0
    half_bottom = half_top - depth * math.tan(math.radians(19))
    s = turned([(12.5, 0, "c", 1), (25, 0, "c", 1), (25, -10, "r", 2), (75, -10, "c", 0.5), (75, -20 + half_top),
                (75 - depth, -20 + half_bottom), (75 - depth, -20 - half_bottom), (75, -20 - half_top), (75, -30, "c", 0.5),
                (12.5, -30, "c", 1)])
    return s, dict(
        name="V-belt pulley", process="turning", setups=2, stock={"form": "round_bar", "min_dia": 150, "min_len": 30},
        trap="the longest dimension (150) is across the rotation axis, not along it",
        features=[{"type": "od_step", "dia": 50, "z": [0, -10]}, {"type": "od_step", "dia": 150, "z": [-10, -30]},
                  {"type": "od_groove", "dia": 122, "width": 12.7, "z": [-13.65, -26.35], "note": "SPA belt groove, 38 degrees"},
                  {"type": "bore", "dia": 25, "z": [0, -30], "through": True}])


def mounting_plate():
    b = box(-75, 75, -50, 50, -20, 0, r=10)
    corners = [(x, y, 0.0) for x in (-60, 60) for y in (-37, 37)]
    dowels = [(-60.0, 0.0, 0.0), (60.0, 0.0, 0.0)]
    b = cut(b, *[drill(9, p, (0, 0, -1), 21) for p in corners], *[drill(15, p, (0, 0, -1), 8.6) for p in corners],
            *[drill(8, p, (0, 0, -1), 15, tip=118) for p in dowels], box(-35, 35, -20, 20, -10, 1, r=6))
    return b, dict(
        name="Mounting plate", process="milling", setups=2,
        stock={"form": "plate", "min_size": [150, 100, 20]},
        features=[{"type": "outer_profile", "size": [150, 100], "corner_r": 10, "depth": 20, "dir": [0, 0, -1]},
                  {"type": "pocket", "closed": True, "size": [70, 40], "corner_r": 6, "depth": 10, "at": [[0, 0, 0]],
                   "dir": [0, 0, -1], "count": 1},
                  hole(9, corners, (0, 0, -1), 20, through=True, cbore_dia=15, cbore_depth=8.6, note="M8 cap screw"),
                  hole(8, dowels, (0, 0, -1), 15, through=False, tip=118, note="dowel")])


def bearing_block():
    b = fuse(box(-60, 60, -20, 20, -80, -60), box(-35, 35, -20, 20, -60, 0, r=0))
    b = cut(b, drill(47, (0, -20, -32), (0, 1, 0), 41), drill(5, (0, 0, 0), (0, 0, -1), 20),
            *[drill(11, (x, 0, -60), (0, 0, -1), 21) for x in (-48, 48)])
    return b, dict(
        name="Bearing block", process="milling", setups=2, stock={"form": "block", "min_size": [120, 40, 80]},
        features=[{"type": "step", "size": [25, 40], "depth": 60, "at": [[-47.5, 0, 0], [47.5, 0, 0]], "dir": [0, 0, -1], "count": 2},
                  hole(47, (0, -20, -32), (0, 1, 0), 40, through=True, note="6005 bearing seat"),
                  hole(11, [(-48, 0, -60), (48, 0, -60)], (0, 0, -1), 20, through=True, note="M10 clearance"),
                  hole(5, (0, 0, 0), (0, 0, -1), round(32 - math.sqrt(23.5 ** 2 - 2.5 ** 2), 3), through=True,
                       note="M6 tap drill, breaks into the bore")])


def manifold_block():
    b = box(-50, 50, -30, 30, -50, 0)
    ports = [(-30.0, 0.0, 0.0), (0.0, 0.0, 0.0), (30.0, 0.0, 0.0)]
    mounts = [(x, y, 0.0) for x in (-42, 42) for y in (-22, 22)]
    b = cut(b, drill(10, (-50, 0, -30), (1, 0, 0), 85, tip=118),
            *[drill(11.8, p, (0, 0, -1), 15, tip=118) for p in ports], *[drill(6, p, (0, 0, -1), 30) for p in ports],
            *[drill(6.6, p, (0, 0, -1), 51) for p in mounts], drill(6, (0, -30, -30), (0, 1, 0), 30))
    return b, dict(
        name="Hydraulic manifold block", process="milling", setups=4, stock={"form": "block", "min_size": [100, 60, 50]},
        trap="intersecting holes: the cylinders are interrupted and share edges",
        features=[hole(10, (-50, 0, -30), (1, 0, 0), 85, through=False, tip=118, note="gallery"),
                  hole(11.8, ports, (0, 0, -1), 15, through=False, tip=118, note="G1/4 tap drill"),
                  hole(6, ports, (0, 0, -1), 26, through=True, note="port to gallery, below the 11.8 hole; to where its wall ends"),
                  hole(6, (0, -30, -30), (0, 1, 0), 26, through=True, note="side port to gallery; to where its wall ends"),
                  hole(6.6, mounts, (0, 0, -1), 50, through=True, note="M6 clearance")])


def clevis_bracket():
    base = box(-40, 40, -25, 25, -65, -50)
    ear = [(-18, -50), (18, -50), (18, 0, "r", 18), (-18, 0, "r", 18)]
    ears = [prism(ear, (0, y, 0), (-1, 0, 0), (0, 1, 0), 12) for y in (-25, 13)]
    # 30 degree chamfer face on the +X end of the base, with a tapped hole square to it
    n = (math.sin(math.radians(30)), 0.0, math.cos(math.radians(30)))
    p = (32.0, 0.0, -50.0)
    b = fuse(base, *ears)
    b = cut(b, prism([(0, -60), (20, -60), (20, 60), (0, 60)], p, (n[2], 0, -n[0]), n, 40))
    t = 4.6                                     # middle of the angled face
    q = (p[0] + t * n[2], 0.0, p[2] - t * n[0])
    b = cut(b, drill(16, (0, -25, -18), (0, 1, 0), 51), drill(3.3, q, tuple(-c for c in n), 8, tip=118))
    r6 = lambda v: [round(c, 6) for c in v]
    return b, dict(
        name="Clevis bracket", process="milling", setups=3, stock={"form": "block", "min_size": [80, 50, 65]},
        features=[{"type": "slot", "open": True, "width": 26, "length": 36, "depth": 50, "at": [[0, 0, 0]], "dir": [0, 0, -1], "count": 1},
                  {"type": "step", "size": [22, 50], "depth": 50, "at": [[-29, 0, 0], [29, 0, 0]], "dir": [0, 0, -1], "count": 2},
                  {"type": "outer_profile", "note": "rounded ear tops", "corner_r": 18, "dir": [0, 1, 0], "count": 2},
                  {"type": "angled_face", "angle": 30, "normal": r6(n), "count": 1},
                  hole(16, (0, -25, -18), (0, 1, 0), 50, through=True, interrupted=True, note="pin hole through both ears"),
                  hole(3.3, tuple(r6(q)), r6(tuple(-c for c in n)), 8, through=False, tip=118, note="M4 tap drill, tilted 30 degrees")])


def flanged_shaft():
    s = turned([(0, 0), (20, 0, "c", 1), (20, -80, "r", 1.5), (45, -80, "c", 1), (45, -92, "c", 1), (0, -92)])
    bolts = [polar(35, a, -80.0) for a in range(0, 360, 60)]
    key = prism([p + ("r", 6) for p in [(-22.5, -6), (22.5, -6), (22.5, 6), (-22.5, 6)]], (15, 0, -32.5), (0, 0, 1), (1, 0, 0), 8)
    s = cut(s, *[drill(9, p, (0, 0, -1), 13) for p in bolts], key, drill(8.5, (0, 0, 0), (0, 0, -1), 25, tip=118),
            drill(5, (0, 20, -68), (0, -1, 0), 10, tip=118))
    return s, dict(
        name="Flanged drive shaft", process="mill_turn", setups=2, stock={"form": "round_bar", "min_dia": 90, "min_len": 92},
        features=[{"type": "od_step", "dia": 40, "z": [0, -80]}, {"type": "od_step", "dia": 90, "z": [-80, -92]},
                  hole(9, bolts, (0, 0, -1), 12, through=True, pcd=70, note="bolt circle"),
                  {"type": "keyway", "width": 12, "length": 45, "depth": 5, "at": [[20, 0, -32.5]], "dir": [-1, 0, 0], "count": 1,
                   "note": "DIN 6885, 40 shaft"},
                  hole(8.5, (0, 0, 0), (0, 0, -1), 25, through=False, tip=118, on_axis=True, note="M10 tap drill"),
                  hole(5, (0, 20, -68), (0, -1, 0), 10, through=False, tip=118, note="radial")])


def hex_fitting():
    s = turned([(6, 0, "c", 0.5), (10, 0, "c", 1), (10, -20), (15, -20), (15, -34), (12, -34), (12, -52, "c", 1),
                (6, -52, "c", 0.5)])
    af = 27.0
    for k in range(6):
        a = math.radians(60 * k)
        n = (math.cos(a), math.sin(a), 0.0)
        o = (n[0] * af / 2, n[1] * af / 2, -27.0)
        s = cut(s, prism([(-7, -20), (7, -20), (7, 20), (-7, 20)], o, (0, 0, 1), n, 10))
    s = cut(s, drill(4, (0, 12, -43), (0, -1, 0), 12))
    return s, dict(
        name="Hex pipe fitting", process="mill_turn", setups=2, stock={"form": "round_bar", "min_dia": 30, "min_len": 52},
        features=[{"type": "od_step", "dia": 20, "z": [0, -20]}, {"type": "od_step", "dia": 30, "z": [-20, -34], "interrupted": True},
                  {"type": "od_step", "dia": 24, "z": [-34, -52]},
                  {"type": "flat", "count": 6, "across_flats": 27, "z": [-20, -34]},
                  {"type": "bore", "dia": 12, "z": [0, -52], "through": True},
                  hole(4, (0, 12, -43), (0, -1, 0), round(12 - math.sqrt(36 - 4), 3), through=True, note="cross hole into the bore")])


def nozzle_flange():
    s = turned([(50, 0, "c", 1), (78, 0, "c", 1), (78, -40, "c", 1), (90, -40, "c", 1), (90, -56, "c", 1), (50, -56, "c", 1)])
    n = (S45, 0.0, S45)
    p = (68.0, 0.0, 0.0)
    x45 = (S45, 0.0, -S45)
    s = cut(s, prism([(-60, -60), (60, -60), (60, 60), (-60, 60)], p, x45, n, 60))
    c = (73.0, 0.0, -5.0)                       # middle of the 45 degree flat
    at = lambda u, v: (c[0] + u * x45[0], v, c[2] + u * x45[2])
    r6 = lambda v: [round(k, 6) for k in v]
    tilted = [at(0, y) for y in (-20.0, 20.0)]
    axial = [polar(65, a) for a in (90, 180, 270)]
    radial = [polar(78, a, -20.0) for a in (120, 240)]
    s = cut(s, prism([q + ("r", 2.5) for q in [(-4, -12), (4, -12), (4, 12), (-4, 12)]], tuple(c[i] - 4 * n[i] for i in range(3)), x45, n, 10),
            *[drill(5, q, (0, 0, -1), 15, tip=118) for q in axial], *[drill(5, q, tuple(-k for k in n), 12, tip=118) for q in tilted],
            *[drill(5, q, (-q[0] / 78, -q[1] / 78, 0), 12, tip=118) for q in radial])
    return s, dict(
        name="Nozzle flange with 45 degree face", process="mill_turn", setups=2,
        stock={"form": "round_bar", "min_dia": 180, "min_len": 56},
        features=[{"type": "od_step", "dia": 156, "z": [0, -40]}, {"type": "od_step", "dia": 180, "z": [-40, -56]},
                  {"type": "bore", "dia": 100, "z": [0, -56], "through": True},
                  {"type": "angled_face", "angle": 45, "normal": r6(n), "count": 1},
                  {"type": "pocket", "closed": True, "size": [8, 24], "corner_r": 2.5, "depth": 4, "at": [r6(c)], "dir": r6([-k for k in n]), "count": 1},
                  hole(5, axial, (0, 0, -1), 15, through=False, tip=118, pcd=130, note="axial, M6 tap drill"),
                  hole(5, [tuple(r6(q)) for q in tilted], r6([-k for k in n]), 12, through=False, tip=118, note="tilted 45 degrees"),
                  *[hole(5, q, r6((-q[0] / 78, -q[1] / 78, 0)), 12, through=False, tip=118, note="radial") for q in radial]])


def tslot_sharp_pocket():
    b = box(-45, 45, -30, 30, -25, 0)
    b = cut(b, box(-31, -20, -31, 31, -10, 1), box(-35.5, -15.5, -31, 31, -18, -10), box(5, 35, -15, 15, -12, 1))
    return b, dict(
        name="Fixture block, T-slot and sharp-cornered pocket", process="milling", setups=1,
        stock={"form": "block", "min_size": [90, 60, 25]},
        trap="the pocket's corners are sharp: no end mill reaches them, the residual must be reported, not hidden",
        features=[{"type": "t_slot", "neck_width": 11, "head_width": 20, "depth": 18, "at": [[-25.5, 0, 0]], "dir": [0, 0, -1], "count": 1,
                   "needs_tool": "t_slot_cutter"},
                  {"type": "pocket", "closed": True, "size": [30, 30], "corner_r": 0, "depth": 12, "at": [[20, 0, 0]], "dir": [0, 0, -1],
                   "count": 1, "unreachable": "4 vertical corners"}])


def freeform_core():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    from OCP.gp import gp_Ax2, gp_Dir, gp_Elips, gp_Pnt
    loft = BRepOffsetAPI_ThruSections(True, False)
    for z, a, b in [(-30.0, 40, 28), (-18.0, 37, 24), (-6.0, 27, 17), (0.0, 14, 9)]:
        e = BRepBuilderAPI_MakeEdge(gp_Elips(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)), a, b)).Edge()
        loft.AddWire(BRepBuilderAPI_MakeWire(e).Wire())
    loft.Build()
    b = fuse(box(-55, 55, -40, 40, -50, -30), loft.Shape())
    return b, dict(
        name="Mould core insert", process="milling", setups=1, stock={"form": "block", "min_size": [110, 80, 50]},
        trap="a free-form surface: it must be named as one, not forced into a prismatic feature",
        features=[{"type": "freeform_surface", "dir": [0, 0, -1], "count": 1, "z": [0, -30]}])


# id, builder, STEP unit, schema, stored orientation: None = as designed, else (axis, angle in degrees, shift)
PARTS = [
    ("T01_motor_shaft", motor_shaft, "MM", "AP214IS", ((1, 0.3, 0.2), 73, (120, -40, 15))),
    ("T02_bearing_sleeve", bearing_sleeve, "MM", "AP242DIS", ((0, 1, 0), 90, (0, 0, 0))),
    ("T03_belt_pulley", belt_pulley, "MM", "AP203", ((1, 0, 0), 90, (10, 20, 30))),
    ("M01_mounting_plate", mounting_plate, "INCH", "AP214IS", ((0.2, 1, 0.4), 38, (-15, 60, 5))),
    ("M02_bearing_block", bearing_block, "MM", "AP242DIS", ((1, 0, 0), -90, (0, 0, 0))),
    ("M03_manifold_block", manifold_block, "MM", "AP214IS", ((1, 1, 0.1), 121, (300, 0, 0))),
    ("M04_clevis_bracket", clevis_bracket, "MM", "AP214IS", ((0, 0, 1), 27, (0, 0, 0))),
    ("X01_flanged_shaft", flanged_shaft, "MM", "AP214IS", ((0, 1, 0), -90, (0, 0, 0))),
    ("X02_hex_fitting", hex_fitting, "INCH", "AP203", ((0.5, -1, 0.25), 200, (5, 5, 5))),
    ("X03_nozzle_flange", nozzle_flange, "MM", "AP242DIS", None),
    ("E01_tslot_sharp_pocket", tslot_sharp_pocket, "MM", "AP214IS", ((1, 0, 0), 180, (0, 0, 0))),
    ("E02_freeform_core", freeform_core, "MM", "AP214IS", ((0.7, 0.1, -1), 64, (0, -80, 0))),
]
