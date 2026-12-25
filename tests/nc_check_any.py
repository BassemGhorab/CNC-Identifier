"""The Lead's check of finished G-code for ANY part: .NC text -> simulation -> the original .stp.

    python tests/nc_check_any.py part.stp <output folder>

It shares no code with cncid. From the output folder it takes the .NC text, the raw material, how the part lies in each
setup, and the tool dimensions; it takes the shape from the .stp itself. Method: points a hair inside and outside the
finished surface, and random points through the raw material, are tested against every move. Points inside must never be
touched by any part of a tool, shank or holder included, in a feed or a rapid; points outside must all be cut away; and
no rapid may touch material that is still there.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import shapely
from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape, BRepExtrema_IsInFace
from OCP.BRepGProp import BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.Message import Message
from OCP.STEPControl import STEPControl_Reader
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

for pr in list(Message.DefaultMessenger_s().Printers()):
    Message.DefaultMessenger_s().RemovePrinter(pr)
RNG = np.random.default_rng(7)


# ---------------------------------------------------------------- the shape
def triangles(shape, deflection, angle):
    BRepTools.Clean_s(shape)
    BRepMesh_IncrementalMesh(shape, deflection, False, angle)
    out, e, n = [], TopExp_Explorer(shape, TopAbs_FACE), 0
    while e.More():
        f, loc = TopoDS.Face(e.Current()), TopLoc_Location()
        t = BRep_Tool.Triangulation_s(f, loc)
        m = loc.Transformation()
        p = np.array([[q.X(), q.Y(), q.Z()] for q in (t.Node(i).Transformed(m) for i in range(1, t.NbNodes() + 1))])
        k = np.array([t.Triangle(i).Get() for i in range(1, t.NbTriangles() + 1)]) - 1
        if f.Orientation() == TopAbs_REVERSED:
            k = k[:, ::-1]
        out.append((n, p[k]))
        n += 1
        e.Next()
    return np.concatenate([np.full(len(t), i) for i, t in out]), np.concatenate([t for _, t in out])


def surface_points(face, tri, count):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1)
    ok = area > 1e-9
    face, tri, n, area = face[ok], tri[ok], n[ok] / area[ok, None], area[ok]
    per_face = np.bincount(face, area)                          # small faces get their share too
    w = area * (1 / per_face[face] / len(per_face) + 1 / area.sum())
    i = RNG.choice(len(tri), count, p=w / w.sum())
    a, b = RNG.random(count), RNG.random(count)
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    t = tri[i]
    return t[:, 0] + a[:, None] * (t[:, 1] - t[:, 0]) + b[:, None] * (t[:, 2] - t[:, 0]), n[i], face[i]


def inside(points, tri):
    """Parity of the crossings of a ray along +Z."""
    x, y = tri[:, :, 0], tri[:, :, 1]
    d = (y[:, 1] - y[:, 2]) * (x[:, 0] - x[:, 2]) + (x[:, 2] - x[:, 1]) * (y[:, 0] - y[:, 2])
    ok = abs(d) > 1e-12
    x, y, z, d = x[ok], y[ok], tri[ok, :, 2], d[ok]
    out, order = np.zeros(len(points), bool), np.argsort(points[:, 0])
    lo, hi = x.min(1), x.max(1)
    for k in range(0, len(points), 200):                        # neighbours in X share the few triangles above them
        i = order[k:k + 200]
        p = points[i]
        m = (hi >= p[0, 0]) & (lo <= p[-1, 0])
        u, v, w, e = x[m], y[m], z[m], d[m]
        px, py = p[:, 0, None], p[:, 1, None]
        a = ((v[:, 1] - v[:, 2]) * (px - u[:, 2]) + (u[:, 2] - u[:, 1]) * (py - v[:, 2])) / e
        b = ((v[:, 2] - v[:, 0]) * (px - u[:, 2]) + (u[:, 0] - u[:, 2]) * (py - v[:, 2])) / e
        c = 1 - a - b
        hit = (a >= 0) & (b > 0) & (c > 0) & (a * w[:, 0] + b * w[:, 1] + c * w[:, 2] > p[:, 2, None])
        out[i] = hit.sum(1) % 2 == 1
    return out


# ---------------------------------------------------------------- the G-code
def tilt(b):
    b = math.radians(b)
    return np.array([[math.cos(b), 0, -math.sin(b)], [0, 1, 0], [math.sin(b), 0, math.cos(b)]])


def turn(c):
    c = math.radians(c)
    return np.array([[math.cos(c), math.sin(c), 0], [-math.sin(c), math.cos(c), 0], [0, 0, 1.0]])


def read(path):
    """[(line, operation, turning, tool, B, C, rapid, start, end)]; positions in the tilted plane, X as a radius."""
    out, pos, g, mode, b, c, tool, local, cyc, op, plane = [], [None] * 3, 0, None, 0.0, 0.0, None, False, None, None, 17
    for n, l in enumerate(path.read_text().splitlines(), 1):
        m = re.match(r"\(OPERATION # (\d+)", l)
        if m:
            op = int(m[1])
        if l.startswith("(") or not l.strip() or l == "%" or re.match(r"N\d+$", l) or l.startswith("O"):
            continue
        for w in re.findall(r"M(\d+)", l):
            if w in ("34", "35"):
                mode = w == "34"
        m = re.match(r"T(\d{3}) ", l)
        if m:
            tool = int(m[1])
            continue
        if "G28" in l:
            if local:
                raise SystemExit(f"{path.name}:{n}: G28 inside a tilted plane")
            for a, i in (("U", 0), ("V", 1), ("W", 2)):
                if re.search(a + r"-?\d", l):
                    pos[i] = None
            g = 0
            continue
        word = {a: float(v) for a, v in re.findall(r"([A-Z])(-?\d*\.?\d+)", l) if a not in "GMN"}
        gs = [float(v) for v in re.findall(r"G(\d+\.?\d*)", l)]
        if 68.1 in gs:
            assert not local and word["R"] == b and word["J"] == 1
            if None not in pos:
                pos = list(tilt(b) @ pos)
            local = True
            continue
        if 69.1 in gs:
            pos, local = [None] * 3, False
            continue
        if "B" in word or "C" in word:
            assert not local, f"{path.name}:{n}: B or C moves inside a tilted plane"
            assert pos[0] is None or mode, f"{path.name}:{n}: B or C moves with the tool at the part"
            b, c = word.get("B", b), word.get("C", c)
            continue
        for v in gs:
            if v in (0, 1, 2, 3):
                g = int(v)
            if v in (17, 18, 19):
                plane = int(v)
        if {92, 96, 97, 50} & set(gs):
            continue
        if 80 in gs:
            cyc = None
            continue
        k = 0.5 if mode else 1.0
        new = [word["X"] * k if "X" in word else pos[0], word.get("Y", pos[1]), word.get("Z", pos[2])]
        cyc_new = {83, 84, 85} & set(gs)
        if cyc_new:
            assert word["R"] == 0
            cyc, new[2] = word["Z"], pos[2]
        if not cyc and not ({"X", "Y", "Z"} & set(word)):
            continue
        if None in pos:
            pos = new if None in new or not local else new
            continue
        lin = (lambda p: list(tilt(b) @ p)) if not local and not mode else (lambda p: list(p))
        add = lambda rapid, p, q: out.append((n, op, mode, tool, b, c, rapid, lin(p), lin(q)))
        if cyc is not None:
            low = [new[0], new[1], cyc]
            add(True, pos, new)
            add(False, new, low)
            add(True, low, new)
        elif g < 2:
            fast = g == 0 or word.get("F") == 5000 and 0 < b < 90
            add(fast, pos, new)
            if g == 0 and not (local and 0 < b < 90):           # axes at equal rate: the longer one arrives last
                d = [q - p for p, q in zip(pos, new)]
                t = min((abs(v) for v in d if abs(v) > 1e-9), default=0)
                mid = [p + math.copysign(min(abs(v), t), v) for p, v in zip(pos, d)]
                add(True, pos, mid)
                add(True, mid, new)
        else:
            i, j = ((0, 2) if plane == 18 else (0, 1))
            cen = (pos[i] + word.get("I", 0), pos[j] + word.get("K" if plane == 18 else "J", 0))
            r0, r1 = math.dist((pos[i], pos[j]), cen), math.dist((new[i], new[j]), cen)
            assert abs(r0 - r1) < 0.004, f"{path.name}:{n}: arc radius {r0} against {r1}"
            t0, t1 = math.atan2(pos[j] - cen[1], pos[i] - cen[0]), math.atan2(new[j] - cen[1], new[i] - cen[0])
            ccw = (g == 3) != (plane == 18)                     # in (x, z) order G18 appears mirrored
            d = (t1 - t0) % (2 * math.pi) if ccw else -((t0 - t1) % (2 * math.pi))
            steps = max(2, math.ceil(abs(d) / math.sqrt(8 * 0.002 / max(r0, 0.1))))
            p = pos
            for s in range(1, steps + 1):
                q = [pos[a] + (new[a] - pos[a]) * s / steps for a in range(3)]
                q[i], q[j] = cen[0] + r0 * math.cos(t0 + d * s / steps), cen[1] + r0 * math.sin(t0 + d * s / steps)
                add(False, p, q)
                p = q
        pos = new
    return out


# ---------------------------------------------------------------- the tools
def cutter(t):
    """(radius that cuts, radius of anything) as functions of the height above the tip."""
    r, cr, kind, flute = t["dia"] / 2, t.get("corner_r", 0.0), t["kind"], t.get("flute_len", t.get("width", 1e9))
    if kind == "ball_mill":
        cr = r
    if kind == "tap":                                           # the thread is meant to go into the wall; its core is not
        r -= 0.5413 * t["pitch"]

    def cut(h):
        q = np.full(h.shape, r)
        if kind in ("drill", "spot_drill", "center_drill", "tap", "reamer") and t.get("point_angle"):
            q = np.minimum(r, h * math.tan(math.radians(t["point_angle"] / 2)))
        elif kind == "chamfer_mill":
            q = np.minimum(r, t.get("tip_dia", 0) / 2 + h * math.tan(math.radians(t.get("point_angle", 90) / 2)))
        elif kind == "dovetail_cutter":                         # widest at the tip, which is round where the flank and the bottom meet
            a = math.radians(t["angle"])
            q = r - h / math.tan(a)
            if cr:
                mid = r - cr / math.tan(a / 2)
                q = np.where(h < cr * (1 + math.cos(a)), np.minimum(q, mid + np.sqrt(np.maximum(0, cr * cr - (cr - h) ** 2))), q)
        elif cr:
            q = np.where(h < cr, r - cr + np.sqrt(np.maximum(0, cr * cr - (cr - h) ** 2)), r)
        return np.where((h < 0) | (h > flute), -1.0, q)

    def body(h):
        q = cut(h)
        above = t.get("neck_dia", t.get("shank_dia", t["dia"])) / 2
        reach = t.get("info", {}).get("reach", flute) if "neck_dia" in t else flute
        q = np.where(h > flute, above, q)
        q = np.where(h > max(reach, flute), t.get("shank_dia", t["dia"]) / 2, q)
        return np.where(h > t.get("stickout", 1e9), t.get("holder_dia", 0) / 2, q)
    return cut, body, max(r, t.get("shank_dia", 0) / 2, t.get("holder_dia", 0) / 2), r


def insert(t, x, z):
    """The insert as a polygon in (radius, z) with its programmed point at x, z."""
    sx, r = t["tip"][0], t.get("nose_r", 0.0)
    if "width" in t:
        r = min(r, t["width"] / 2 - 1e-4)                       # a full round one would shrink to nothing
        up = -sx * (t.get("max_depth", 5) + 0.2)
        return shapely.box(min(x, x + up), z, max(x, x + up), z + t["width"]).buffer(-r).buffer(r)
    sz = t["tip"][1]                                           # +1: a left-hand tool, the mirror image
    cx, cz, parts = x - sx * r, z - sz * r, []
    for a in (None, t["lead_angle"], t["lead_angle"] + t["insert_angle"]):
        e = 0 if a is None else 0.85 * t["edge_len"]
        a = math.radians(a or 0)
        parts.append(shapely.Point(cx - sx * e * math.sin(a), cz + sz * e * math.cos(a)).buffer(max(r, 1e-3), 48))
    return shapely.union_all(parts).convex_hull


# ---------------------------------------------------------------- the simulation
def swept(local, order, xs, a, b, radius, reach):
    """Of the points (sorted by x), those near the move: (indices, height above tip, distance), for its pieces."""
    dz = abs(b[2] - a[2])
    flat = math.dist(a[:2], b[:2])
    pieces = 1 if flat < 1e-9 or dz < 1e-9 else max(1, math.ceil(dz / 0.02))
    i0, i1 = np.searchsorted(xs, [min(a[0], b[0]) - reach, max(a[0], b[0]) + reach])
    idx = order[i0:i1]
    q = local[idx]
    near = (q[:, 1] > min(a[1], b[1]) - reach) & (q[:, 1] < max(a[1], b[1]) + reach) & (q[:, 2] > min(a[2], b[2]) - 1e-9)
    idx, q = idx[near], q[near]
    if not len(idx):
        return
    a, b = np.array(a), np.array(b)
    for k in range(pieces):
        p0, p1 = a + (b - a) * k / pieces, a + (b - a) * (k + 1) / pieces
        d = p1[:2] - p0[:2]
        n = d @ d
        t = np.clip((q[:, :2] - p0[:2]) @ d / n, 0, 1) if n > 1e-18 else np.zeros(len(q))
        dist = np.hypot(*(q[:, :2] - p0[:2] - t[:, None] * d).T)
        yield idx, q[:, 2] - min(p0[2], p1[2]), dist


def run(stp, folder):
    folder = Path(folder)
    plan = json.loads((folder / "plan.json").read_text())
    tools = {t["t"]: t for t in json.loads((folder / "tools.json").read_text())["tools"]}
    part = json.loads((folder / "part.json").read_text())
    reader = STEPControl_Reader()
    reader.ReadFile(str(stp))
    reader.TransferRoots()
    shape = reader.OneShape()
    f = np.array(part["file_from_part"])
    to_part = lambda p: (p - f[:, 3]) @ f[:, :3]
    turned = all(o["mode"] == "turn" for o in plan["operations"])
    delta = 0.03 if turned else 0.06                            # the promised 0.02 / 0.05 plus this check's own error
    _, fine = triangles(shape, 0.004, 0.12)
    coarse = to_part(triangles(shape, 0.05, 0.3)[1].reshape(-1, 3)).reshape(-1, 3, 3)
    s, n, _ = surface_points(_, to_part(fine.reshape(-1, 3)).reshape(-1, 3, 3), 60000)
    st = plan["stock"]
    if "dia" in st:
        r, a = st["dia"] / 2 * np.sqrt(RNG.random(40000)), 2 * math.pi * RNG.random(40000)
        z0, z1 = sorted(st["z"])
        bulk = np.c_[r * np.cos(a), r * np.sin(a), z0 + (z1 - z0) * RNG.random(40000)]
    else:
        lo, hi = np.array(st["min"]), np.array(st["max"])
        bulk = lo + (hi - lo) * RNG.random((40000, 3))
    is_in = inside(bulk, coarse)
    pts = np.r_[s - n * delta, s + n * delta, bulk]
    keep = np.r_[np.ones(len(s), bool), np.zeros(len(s), bool), is_in]      # True: must survive
    alive = np.ones(len(pts), bool)
    touched, rapids = {}, {}
    ncs = sorted(folder.glob("*.NC"))
    moves_total = 0
    for nc in ncs:
        setup = plan["setups"][int(re.search(r"_OP(\d+)\.NC", nc.name)[1]) // 10 - 1]
        m = np.array(setup["setup_from_part"], float)
        q = pts @ m[:, :3].T + m[:, 3]
        rz = np.c_[np.hypot(q[:, 0], q[:, 1]), q[:, 2]]
        state, shapes = None, {}
        for line, op, turning, tool, b, c, rapid, p0, p1 in read(nc):
            moves_total += 1
            t = tools[tool]
            if turning:
                if state != "turn":
                    state, order = "turn", np.argsort(rz[:, 1])
                    xs = rz[order, 1]
                poly = shapely.union_all([insert(t, p0[0], p0[2]), insert(t, p1[0], p1[2])]).convex_hull
                x0, z0, x1, z1 = poly.bounds
                i0, i1 = np.searchsorted(xs, [z0, z1])
                idx = order[i0:i1]
                idx = idx[(rz[idx, 0] >= x0) & (rz[idx, 0] <= x1)]
                hit = body_hit = idx[shapely.contains_xy(poly, rz[idx, 0], rz[idx, 1])]
            else:
                if state != (b, c):
                    state = (b, c)
                    local = q @ (tilt(b) @ turn(c)).T
                    order = np.argsort(local[:, 0])
                    xs = local[order, 0]
                if tool not in shapes:
                    shapes[tool] = cutter(t)
                cut, body, reach, r = shapes[tool]
                hits, bodies = [], []
                for idx, h, d in swept(local, order, xs, p0, p1, r, reach):
                    if t["kind"] in ("t_slot_cutter", "dovetail_cutter") and abs(p0[2] - p1[2]) > 1e-9 and math.dist(p0[:2], p1[:2]) < 1e-9:
                        top = h - abs(p0[2] - p1[2])            # going straight down, the head passes every height
                        h = np.where(top > 0, top, np.minimum(h, 0.0 * h))
                    bodies.append(idx[d < body(h)])
                    if not rapid:
                        hits.append(idx[d < cut(h)])
                body_hit = np.concatenate(bodies) if bodies else np.empty(0, int)
                hit = np.concatenate(hits) if hits else np.empty(0, int)
            wrong = body_hit[keep[body_hit]]
            if len(wrong):
                for i in wrong:
                    touched.setdefault(int(i), (op, line, nc.name))
            if rapid:
                bad = body_hit[alive[body_hit]]
                if len(bad):
                    rapids.setdefault((nc.name, op, line), pts[bad[0]].round(2).tolist())
            else:
                extra = body_hit[alive[body_hit] & ~np.isin(body_hit, hit)]
                if len(extra):
                    rapids.setdefault((nc.name, op, f"{line} shank"), pts[extra[0]].round(2).tolist())
                alive[hit] = False
    # judge every suspicious point with the exact solid: is it inside, and how far from each face?
    solid, faces, e = BRepClass3d_SolidClassifier(shape), [], TopExp_Explorer(shape, TopAbs_FACE)
    while e.More():
        faces.append(e.Current())
        e.Next()

    def exact(i):
        w = gp_Pnt(*(f[:, :3] @ pts[i] + f[:, 3]))
        solid.Perform(w, 1e-7)
        v = BRepBuilderAPI_MakeVertex(w).Vertex()
        near = []
        for x in faces:
            e = BRepExtrema_DistShapeShape(v, x)
            q = e.PointOnShape2(1)
            near.append((e.Value(), (w.X() - q.X(), w.Y() - q.Y(), w.Z() - q.Z()), e.SupportTypeShape2(1) == BRepExtrema_IsInFace, x))
        near.sort(key=lambda n: n[0])
        return solid.State() == TopAbs_IN, [n[0] for n in near], (w, near)

    def walls(w, near):
        """The two walls nearest to a point as (distance, vector from the wall), each as if it ran on beyond its edge.

        A face split in the file has its other pieces close by: they are the same wall, and count once."""
        out = []
        for d, to, square, x in near:
            if d > 1.5 or len(out) == 2:
                break
            if not square:                                  # met at its edge: measure to the surface that runs on
                on = GeomAPI_ProjectPointOnSurf(w, BRep_Tool.Surface_s(TopoDS.Face(x)))
                if not on.NbPoints():
                    continue
                q, d = on.NearestPoint(), on.LowerDistance()
                to = (w.X() - q.X(), w.Y() - q.Y(), w.Z() - q.Z())
                at, normal = gp_Pnt(), gp_Vec()
                BRepGProp_Face(TopoDS.Face(x)).Normal(*on.LowerDistanceParameters(), at, normal)
                # behind that wall, where its edge sticks out, or beside it, where a spline ends: no corner
                if normal.Dot(gp_Vec(*to)) < 0.999 * normal.Magnitude() * d:
                    continue
            if d < 1e-9 or not out or abs(sum(a * b for a, b in zip(to, out[0][1])) / (d * max(out[0][0], 1e-12))) < 0.99:
                out.append((d, to))
        return sorted(out, key=lambda n: n[0])

    def in_corner(at, r=0.4):
        """Is it what a radius of 0.4 that touches both faces leaves between them, whatever the angle of the corner?"""
        near = walls(*at)
        if len(near) < 2:
            return False
        (d, a), (e, b) = near[:2]
        if d < 1e-9 or e < 1e-9:
            return True
        c = sum(x * y for x, y in zip(a, b)) / (d * e)              # of the angle between the two normals
        if abs(c) > 0.99 or e >= r * (1 - c):
            return False
        a, b = r - d, r - e
        return math.sqrt((a * a + b * b - 2 * a * b * c) / (1 - c * c)) > r - 1e-3

    pick = lambda ids: [int(i) for i in (ids if len(ids) <= 250 else RNG.choice(ids, 250, replace=False))]
    gouges, corner, uncut = {}, 0, []
    for i in pick(list(touched)):
        within, d, near = exact(i)
        if within and d[0] > 0.9 * delta:
            gouges[i] = d[0]
    for i in pick(np.flatnonzero(alive & ~keep)):
        within, d, near = exact(i)
        if within or d[0] < 0.9 * delta:
            continue
        if in_corner(near):
            corner += 1                                         # left in a sharp corner
        else:
            uncut.append(i)
    return dict(files=len(ncs), moves=moves_total, gouges=len(gouges), left=len(uncut), corner=corner, rapids=len(rapids),
                where_gouge=[(touched[i], pts[i].round(2).tolist(), round(d, 3)) for i, d in list(gouges.items())[:3]],
                where_left=[pts[i].round(2).tolist() for i in uncut[:4]], where_rapid=list(rapids.items())[:3])


if __name__ == "__main__":
    r = run(sys.argv[1], sys.argv[2])
    good = r["files"] and not (r["gouges"] or r["left"] or r["rapids"])
    print(f"{Path(sys.argv[2]).name:24} {'OK ' if good else 'BAD'} files {r['files']} moves {r['moves']:6} gouges {r['gouges']} "
          f"left {r['left']} (corner points {r['corner']}) rapid/shank hits {r['rapids']}")
    for k in ("where_gouge", "where_left", "where_rapid"):
        for w in r[k]:
            print("   ", k, w)
    sys.exit(0 if good else 1)
