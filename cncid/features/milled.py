"""Milled features: planar floors with their walls, the outside contour, bosses, flats, edges, tilted and freeform faces.

Every feature is worked out in the frame of its own tool (contour.axes): x and y across, z towards the tool. `size` is
always [along x, along y] of that frame, which for a tool from the front is [X, Y] of the part.
"""
import itertools
import math

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopoDS import TopoDS

from . import dovetail, envelope, safety
from .contour import (Foot, air_left, area, axes, chain, corner_r, edge_foot, extent, fault, footprint, from_records, length, merged, ordered,
                      records)
from .graph import TOL, Edge, axis_gap, clean, curve, entry, explore, loops, parallel, same, square
from .holes import drill_direction

Z = np.array([0, 0, 1.0])
SMALL = 5.0         # mm; a wider tilted strip is a face of its own, not a broken edge


class Milled:
    """Rules run in order; each takes faces out of `left`, so that a face can only ever be used once.

    faces: the graph; used: {face id: feature type} of holes and turned features; profile: the outer half-section of a
    round part; is_air(p): True outside the solid; clear(p, d): True when a tool can come along d to p."""

    def __init__(self, faces, used, round_part, envelope, profile, is_air, clear, shape):
        self.faces, self.round, self.profile, self.is_air, self.clear, self.shape = faces, round_part, profile, is_air, clear, shape
        self.left = [f for f in faces if f.id not in used]
        self.shared = {i for i, kind in used.items() if kind != "hole"}    # floors of turned shoulders, and of dovetails
        self.holes = {i for i, kind in used.items() if kind == "hole"}
        self.lo, self.hi = np.array(envelope["min"], float), np.array(envelope["max"], float)
        self.cloud = np.vstack([f.points for f in faces])
        self.notes = []                                  # said to the user about faces that stay unrecognised
        self.now, self.aside = None, set()               # see guard
        self.made, self.standing = [], set()             # standing: faces of bosses
        self.undercut = set()                            # walls that a dovetail cutter makes
        self.closed_off = set()                          # faces known to need a tool of another kind
        self.breaks, self.behind = {}, {}                # chamfer or rounding -> normal of the plane it was cut from; face -> [face across a broken edge]

    def run(self):
        rules = [self.broken_edges, self.dovetails, self.closed_pockets, self.windows, self.notches]
        if self.round:
            rules += [self.flats, self.bosses, self.floors]
        else:
            rules[2:2] = [self.end_faces]
            rules += [self.outside, self.bosses, self.floors, self.other_outlines, self.roundings]
        for rule in rules + [self.slits, self.tilted, self.lone_floors]:
            self.guard(rule)

    def result(self):
        self.guard(self.check_contours)
        for f in self.made:                              # known only to the rules
            f.pop("line", None)
            f.pop("reach", None)
        return safety.attempt("group", self.notes, self.made, self.group), [f.id for f in self.left], self.notes

    def guard(self, rule, *args):
        """Run a rule. If it throws at one face, it runs again without that face, so that all others are still found."""
        before = list(self.made)
        self.aside = set()
        while True:
            self.now = None                              # the face at work, set by `each`
            try:
                rule(*args)
                break
            except Exception as e:
                self.notes.append(safety.note(rule.__name__, e, f" at {self.now.id}" if self.now else ""))
                if self.now is None:
                    break
                self.aside.add(self.now)
        new = [f for f in self.made if not any(f is g for g in before)]
        good = safety.only_sound(rule.__name__, new, self.notes)
        if len(good) < len(new):
            back = {i for f in new if not any(f is g for g in good) for i in f["faces"]}
            self.made = before + good
            self.left = [f for f in self.faces if f in self.left or f.id in back]

    def each(self, faces):
        """The faces one by one, without those that the rule at work has failed on."""
        for f in faces:
            if f not in self.aside:
                self.now = f
                yield f
        self.now = None

    # ---- helpers ----

    def add(self, faces, **f):
        """A floor can serve several slots and steps; the first one gets the face."""
        faces = [g for g in dict.fromkeys(faces) if g in self.left]
        self.left = [g for g in self.left if g not in faces]
        self.made.append({"type": f.pop("type"), "faces": [g.id for g in faces], **f})
        return self.made[-1]

    def planes(self, test):
        return [f for f in self.left if f.kind == "plane" and test(f)]

    def reach(self, d):
        """How far the part extends along a direction."""
        d = np.asarray(d, float)
        if max(abs(d)) > 1 - 1e-9:                       # along an axis the envelope is exact, also over curved faces
            i = int(np.argmax(abs(d)))
            return float((self.hi if d[i] > 0 else self.lo) @ np.round(d))
        return float((self.cloud @ d).max())

    @staticmethod
    def inward(f, m):
        """From the middle of an arc of a contour towards the open side of its wall."""
        r = f.centre - f.points()[len(f.points()) // 2]
        return m.T[:, :2] @ r / np.linalg.norm(r) * (-1 if f.wall.outward else 1)

    def near(self, f):
        """[(bend, face)] round a face, as if no edge had been chamfered or rounded."""
        return [(e.bend, g) for e, g in f.meets() if g not in self.breaks] + [("convex", g) for g in self.behind.get(f, [])]

    def height(self, f, n):
        """Highest point of a face along n, up to the sharp edge that a chamfer or rounding has taken away."""
        crown = f.origin @ n + f.radius if f.kind == "cylinder" and f.outward and square(f.axis, n) and f.middle @ n > math.cos(f.sweep / 2) - 1e-9 else -math.inf
        return max([f.span(n)[1], crown] + [g.span(n)[1] for _, g in f.meets() if g in self.breaks and self.breaks[g] @ n > 1 - 1e-6])

    def depth_range(self, f, n):
        return -self.height(f, -n), self.height(f, n)

    # ---- broken edges ----

    def breaks_edge(self, f, cap, wall, slope):
        """Of faces at 45 degrees to each other, as on an octagon, only the narrow ones are chamfers; all alike, none is. `slope`: how
        wide a chamfer from this cap to this wall would be. An end of the part is a face, however narrow the land between its chamfers."""
        if parallel(f.normal, Z) and same(f.level(), self.reach(f.normal)):
            return False
        along = np.cross(cap.normal, wall.normal)
        own, *beside = (float(np.ptp(g.span(np.cross(g.normal, along)))) for g in (f, cap, wall))
        return own < slope + 0.01 and own < 0.99 * max(beside)

    def strip(self, f):
        """(cap, wall, width, depth) if f is a chamfer or rounding between a plane and a wall square to it, else None.
        Width is taken off the plane, depth off the wall."""
        flat = f.kind in ("plane", "cone")
        if not flat and (f.kind not in ("cylinder", "torus") or not f.outward or f.full and f.kind == "cylinder"):
            return None
        if not self.round and (f.kind == "plane" and square(f.normal, Z) or f.kind == "cylinder" and parallel(f.axis, Z)):
            return None                                  # an upright corner is cut with the outline
        around = [(e, g) for e, g in f.meets("convex" if flat else "tangent")]
        caps = [(e, g) for e, g in around if g.kind == "plane" and (parallel(f.axis, g.normal) if f.kind in ("cone", "torus") else
                                                                   square(f.axis, g.normal) if f.kind == "cylinder" else 0 < f.normal @ g.normal < 1 - 1e-6)]
        for e, cap in sorted(caps, key=lambda c: (-abs(round(c[1].normal[2], 6)), -round(c[1].normal[2], 6), c[1].id)):
            n = cap.normal
            for e2, wall in around:
                if wall is cap or not (wall.kind == "plane" and square(wall.normal, n) or
                                       wall.kind == "cylinder" and parallel(wall.axis, n) and (f.axis is not None and axis_gap(wall, f.origin, n) < TOL)):
                    continue
                if f.kind == "plane" and not (wall.kind == "plane" and f.normal @ wall.normal > 1e-6 and
                                              same(1, (f.normal @ n) ** 2 + (f.normal @ wall.normal) ** 2, 1e-6)):
                    continue
                depth = cap.level() - float(np.max(e2.points @ n))
                if wall.kind == "plane":
                    width = wall.level() - float(np.max(e.points @ wall.normal))
                else:
                    width = abs(wall.radius - (e.circle[2] if e.circle else math.inf))
                if not (TOL < depth < SMALL + TOL and TOL < width < SMALL + TOL) or f.kind == "plane" and not self.breaks_edge(f, cap, wall, math.hypot(width, depth)):
                    continue
                return cap, wall, width, depth
        return None

    def broken_edges(self):
        """Chamfers and roundings along edges. The edge they follow is found again, sharp: that is where a chamfer mill is
        programmed, and all later rules see the part as if the edge were still there."""
        found = {f: s for f in self.left for s in [self.strip(f)] if s}
        # where they meet at a corner there is a small triangle or ball; its edge on an upright wall belongs to the run
        caps = {s[0] for s in found.values()} | {s[1] for s in found.values()}
        wall = lambda f, g: any(footprint(g, axes(-found[h][0].normal)) for _, h in f.meets() if h in found)
        corners = [f for f in self.left if f not in found and f not in caps and f.kind in ("plane", "sphere") and sum(g in found for _, g in f.meets()) > 1
                   and all(e.bend != "concave" and (g in found or wall(f, g)) for e, g in f.meets()) and np.ptp(f.points, axis=0).max() < 2 * SMALL]
        self.breaks = {f: found[f][0].normal if f in found else next(found[g][0].normal for _, g in f.meets() if g in found) for f in [*found, *corners]}
        for cap, wall, _, _ in found.values():
            self.behind.setdefault(cap, []).append(wall)
            self.behind.setdefault(wall, []).append(cap)
        rounded = lambda f: f.kind in ("cylinder", "torus")
        alike = lambda f, g: g in corners or f in corners or (rounded(f) == rounded(g) and found[f][0].normal @ found[g][0].normal > 1 - 1e-9 and
                             same(found[f][0].level(), found[g][0].level()) and same(found[f][2], found[g][2]) and same(found[f][3], found[g][3]))
        todo = list(found)
        while todo:
            patch = [todo.pop(0)]
            for f in patch:
                for _, g in f.meets():
                    if g not in patch and (g in todo or g in corners) and alike(f, g):
                        patch.append(g)
                        if g in todo:
                            todo.remove(g)
            cap, _, width, depth = found[patch[0]]
            n = cap.normal
            m = axes(-n)
            feet = [x for f in patch for e, g in f.meets()
                    if (g is found[f][1] if f in found else g not in found and footprint(g, m)) for x in edge_foot(e, m, g)]
            runs = []
            for closed, run in chain(feet):
                run = ordered(run) if closed else run if air_left(run[0], m) else [x.reverse() for x in run[::-1]]
                runs.append((closed, run))
            if not runs:
                self.breaks = {f: k for f, k in self.breaks.items() if f not in patch}
                continue
            closed, run = max(runs, key=lambda r: length(r[1]))
            centre, _, _ = extent(run)
            round_ = rounded(patch[0])
            info = {"material": "right" if air_left(run[0], m) else "left"}
            if len(runs) > 1:
                info["runs"] = [records(r, m, cap.level()) for _, r in runs]
            size = {"corner_r": clean(width)} if round_ else {"width": clean(width), "angle": clean(math.degrees(math.atan2(width, depth)))}
            self.add(patch, type="fillet" if round_ else "chamfer", **size, depth=clean(depth), at=[clean(m.T @ np.array([*centre, cap.level()]))],
                     count=1, dir=clean(-n), contour={"closed": bool(closed), "segments": records(run, m, cap.level())}, info=info)

    def dovetails(self):
        """The floor belongs to a groove. Beside a slide or a single wall it goes on, and is a face or a step of its own."""
        for _, own, f in dovetail.find(self.left, self.is_air, self.clear):
            self.add(own, **f)
            self.shared |= {g.id for g in own}
            self.undercut |= {g.id for g in own if not (g.kind == "plane" and parallel(g.normal, f["dir"]))}

    # ---- flat faces across the main axis ----

    def flat_face(self, faces, side):
        n = faces[0].normal
        m = axes(-n)
        every = faces + [g for f in faces for _, g in f.meets() if g in self.breaks]
        lo, hi = (np.array([g(f.span(a)[k] for f in every) for a in m[:2]]) for k, g in ((0, min), (1, max)))
        self.add(faces, type="flat_face", **({"side": side} if side else {}), normal=clean(n), size=clean(hi - lo),
                 at=[clean(m.T @ np.array([*(lo + hi) / 2, faces[0].level()]))])

    def end_faces(self):
        """The faces that touch the front and the back of the envelope."""
        for n, side in ((Z, "front"), (-Z, "back")):
            top = self.planes(lambda f: f.normal @ n > 1 - 1e-9 and same(f.level(), self.reach(n)))
            if top:
                self.flat_face(top, side)

    def lone_floors(self):
        """What is left square to the axis without a flat wall beside it: the plane round a boss, the top of an island."""
        for f in self.each(self.planes(lambda f: parallel(f.normal, Z) or any(g.id in self.standing | self.undercut for _, g in f.meets()))):
            beside = any(g.id in self.undercut for _, g in f.meets())    # what a dovetail hides of it is cut with the dovetail
            walls = [g for bend, g in self.near(f) if bend != "convex" and g.kind != "freeform" and g.id not in self.standing | self.undercut]
            foot = [g for g in walls if g.kind in ("torus", "cylinder") and not g.outward and any(h.id in self.standing for _, h in g.meets("tangent"))]
            if len(foot) == len(walls) and (beside or self.open_above(f)):
                self.flat_face([f], "front" if f.normal[2] > 0.5 else "back" if f.normal[2] < -0.5 else None)

    def open_above(self, f):
        """True when a tool square to a plane reaches all of it."""
        return self.seen(f, -f.normal).all()

    def seen(self, f, d):
        """For every sample of a face: does a straight tool that comes along d get to it? Where the surface runs along d
        the side of the tool cuts it."""
        p, n = f.samples()
        return np.array([-0.02 < v @ -d and self.clear(q + 0.02 * v, d) for q, v in zip(p, n)], bool)

    # ---- floors and what stands round them ----

    def sides(self, floor):
        """([walls, corner roundings, the largest radius of those, True if nothing is open] of the outer edge, the same for each inner
        loop with walls). Holes, windows and deeper pockets in the floor open no side of it."""
        out = []
        rims = loops([e for e, _ in floor.meets()])
        m = axes(-floor.normal)
        spread = lambda lp: float(np.prod(np.ptp(np.vstack([e.points for e in lp]) @ m.T[:, :2], axis=0)))
        for k, rim in enumerate(sorted(rims, key=spread, reverse=True)):
            walls, blends, r, closed = [], [], 0.0, True
            for e in rim:
                g = e.other(floor)
                if g.id in self.holes:
                    continue
                if e.bend == "concave" and g not in self.breaks:
                    walls.append(g)
                elif e.bend == "tangent" and g.kind in ("cylinder", "torus", "sphere") and not g.outward:
                    blends.append(g)
                    r = max(r, g.minor if g.kind == "torus" else g.radius)
                else:
                    closed = False
            for b in blends:
                walls += [g for _, g in b.meets("tangent") if g is not floor and g not in blends]
            if k == 0 or walls:
                out.append((list(dict.fromkeys(walls)), list(dict.fromkeys(blends)), r, closed))
        return out[0], out[1:]

    def foot(self, floor, walls, blends):
        """(floor_r, info) of a feature with these walls: the smallest rounding at the foot of one, and whether another
        foot is sharp, for then no single cutter makes both."""
        radii = [b.minor if b.kind == "torus" else b.radius for b in self.touching(blends, walls) if b.kind != "sphere"]
        sharp = any(g in walls for _, g in floor.meets("concave"))
        return min(radii, default=0.0), {"sharp_foot": True} if radii and sharp else {}

    def closed_pockets(self):
        """A floor with walls all round it, square to it. Keyways and closed slots are pockets with two round ends."""
        for floor in self.each(self.planes(lambda f: True)):
            (walls, blends, floor_r, closed), inner = self.sides(floor)
            if floor not in self.left or not walls or not closed or not all(whole for *_, whole in inner):
                continue
            # holes as wide as a ring groove part its floor
            twins = [g for g in dict.fromkeys(g for w in walls for _, g in w.meets("concave")) if g is not floor and g in self.left and g.kind == "plane"
                     and g.normal @ floor.normal > 1 - 1e-9 and same(g.level(), floor.level()) and {h for _, h in g.meets("concave")} == {h for _, h in floor.meets("concave")}]
            d = -floor.normal
            m = axes(d)
            stands = [w for walls_in, *_ in inner for w in walls_in]
            feet, island_feet = ([footprint(w, m) for w in ws] for ws in (walls, stands))
            if not all(feet) or not all(island_feet) or any(w not in self.left for w in walls):
                continue
            outline, islands = (chain([f for fs in x for f in fs]) for x in (feet, island_feet))
            own = walls + stands + blends + [b for _, bs, *_ in inner for b in bs] + [floor, *twins]
            above = [(bend, g) for w in walls for bend, g in self.near(w) if g not in own]
            if any(bend == "concave" and not (g.kind == "plane" and g.normal @ d < -1 + 1e-9) for bend, g in above):
                continue                                 # something hangs over it; a ledge that faces the tool does not
            deep = max([floor_r, *(r for _, _, r, _ in inner)])
            floor_r, info = self.foot(floor, walls + stands, blends + [b for _, bs, *_ in inner for b in bs])
            more = {"info": info}
            rims = [lp for _, lp in outline if air_left(ordered(lp)[0], m)] if all(c for c, _ in outline + islands) else []
            if len(rims) == 1:                           # in a parted ring the wall of the hub is one of those that close it in
                loop, islands = ordered(rims[0]), [ordered(lp) for _, lp in outline + islands if lp is not rims[0]]
            else:
                # posts that end below the rim stand in its walls: the outline is then that of the cut just above the floor
                found = [ordered(merged(ordered(lp))) for closed, lp in chain(self.cut_feet(m, floor.level() + deep + 0.05, walls + stands)) if closed]
                rims = [lp for lp in found if all(f.wall for f in lp) and air_left(lp[0], m)]
                if len(rims) != 1 or not {f.wall for f in rims[0]} <= set(walls):
                    continue                             # open at a side
                loop, islands = rims[0], [lp for lp in found if all(f.wall in stands for f in lp)]
                if abs(d[2]) > 1 - 1e-9:
                    more["info"] = {**info, "levels": clean(sorted((-k * d[2] for k in (min(f.wall.span(-d)[1] for f in loop), floor.level())), reverse=d[2] < 0))}
            if not air_left(loop[0], m):
                continue
            centre, size, turn = extent(loop)
            at = m.T @ np.array([*centre, floor.level()])
            depth = -(entry(at, d, [g for _, g in above], -self.reach(floor.normal) + floor.level() - self.hi[0]) or 0.0)
            # just inside every wall: the middle may be an island
            inside = [m.T @ np.array([*(f.points()[len(f.points()) // 2] if f.sweep else (f.a + f.b) / 2), 0]) - depth * d + floor.level() * floor.normal
                      + 0.1 * (f.wall.normal if f.wall.kind == "plane" else self.inward(f, m)) for f in loop]
            if depth < TOL or not all(self.clear(p, d) for p in inside):
                continue
            self.pocket(own, loop, islands, m, at - depth * d, floor.level() + depth, depth, d, floor_r, [g for _, g in above], turn, size, **more)

    def pocket(self, own, loop, islands, m, at, top, depth, d, floor_r, above, turn, size, **more):
        if not more.get("info"):
            more.pop("info", None)
        more["contour"] = {"closed": True, "segments": records(loop, m, top)}
        if islands:
            more["contour"]["islands"] = [records(lp, m, top) for lp in islands]
        if abs(turn) > 1e-6:
            more["info"] = {**more.get("info", {}), "turned_by": clean(math.degrees(turn))}
        more.update(corner_r=clean(corner_r(loop)), floor_r=clean(floor_r), depth=clean(depth), at=[clean(at)], count=1, dir=clean(d))
        arcs = [f for f in loop if f.sweep]
        if len(loop) == 4 and len(arcs) == 2 and all(same(f.sweep, math.pi) for f in arcs) and not islands:
            on_shaft = self.round and any(g.kind == "cylinder" and g.outward and axis_gap(g, (0, 0, 0), Z) < TOL for g in above)
            self.add(own, type="keyway" if on_shaft and not more.get("through") else "slot", closed=True, width=clean(min(size)), length=clean(max(size)), **more)
        else:
            self.add(own, type="pocket", closed=True, size=clean(size), **more)

    def windows(self):
        """A ring of walls along one direction, round an opening. Without a floor it goes right through. With what is left of
        a floor it is a pocket that breaks into something behind it, such as a keyway over a bore: still one cut."""
        found, todo = [], list(self.left)
        for w in self.each(todo):
            for e, g in w.meets("concave", "tangent"):
                v = e.line
                if v is None or w not in self.left or g not in self.left or not footprint(w, axes(v)) or not footprint(g, axes(v)):
                    continue
                m, ring = axes(v), [w]
                for f in ring:
                    ring += [x for e, x in f.meets("concave", "tangent") if x not in ring and x in self.left and e.line is not None
                             and parallel(e.line, v) and footprint(x, m)]
                if len(chain([x for f in ring for x in footprint(f, m)])) != 1 or not chain([x for f in ring for x in footprint(f, m)])[0][0]:
                    for f in ring:                       # an opening whose outline also turns outside corners
                        ring += [x for e, x in f.meets() if x not in ring and x in self.left and e.line is not None and parallel(e.line, v) and footprint(x, m)]
                ends = [g for f in ring for bend, g in self.near(f) if g not in ring]
                shape = chain([x for f in ring for x in footprint(f, m)])
                feet = [g for f in ring for bend, g in self.near(f) if g not in ring and bend != "convex"]
                blends = [g for g in feet if g.kind in ("cylinder", "torus", "sphere") and not g.outward]
                floors = list(dict.fromkeys([g for g in feet if g not in blends] + [h for g in blends for _, h in g.meets("tangent") if h.kind == "plane" and parallel(h.normal, v)]))
                if len(shape) != 1 or not shape[0][0] or blends and not floors:
                    continue
                if floors and not all(g in self.left and g.kind == "plane" and g.normal @ floors[0].normal > 1 - 1e-9 and same(g.level(), floors[0].level())
                                      and parallel(g.normal, v) for g in floors):
                    continue
                loop = ordered(shape[0][1])
                if not air_left(loop[0], m) or any(set(ring) == set(r) for r, *_ in found):
                    continue
                if floors:
                    self.broken_floor(ring, floors, list(dict.fromkeys(blends)), ends)
                    break
                centre, size, turn = extent(loop)
                o = m.T @ np.array([*centre, 0.0])
                tops = []
                for d in (v, -v):                        # where each side is entered, and whether a tool gets there
                    low = min(f.span(d)[0] for f in ring)
                    t = entry(o, d, ends, low - max(size))
                    tops.append(min(low, t if t is not None else low))
                found.append((ring, m, o, v, tops, ends))
                break
        while found:                                     # one cut through two walls with only air between them is one window
            ring, m, o, v, (front, back), ends = found.pop(0)
            joined = False
            for other in list(found):
                ring2, _, o2, v2, tops2, ends2 = other
                if not parallel(v, v2) or np.linalg.norm(np.cross(o2 - o, v)) > 1e-3 or self.outline_of(ring, m) != self.outline_of(ring2, m):
                    continue
                f2, b2 = (tops2 if v @ v2 > 0 else tops2[::-1])
                gap = (-back, f2) if -back <= f2 + TOL else (-b2, front)
                if all(self.is_air(o + t * v) for t in np.linspace(*gap, 9)[1:-1]):
                    front, back, ring, ends, joined = min(front, f2), min(back, b2), ring + ring2, ends + ends2, True
                    found.remove(other)
            way = min(((v, front), (-v, back)), key=lambda w: (not self.clear(o + w[1] * w[0], w[0]), drill_direction(v) @ w[0] < 0))
            d, top = way
            m, depth = axes(d), -front - back
            loop = ordered(chain([x for f in ring[:len(ring) // (2 if joined else 1)] for x in footprint(f, m)])[0][1])
            _, size, turn = extent(loop)
            at = o + top * d
            self.pocket(ring, loop, [], m, at, float(at @ -d), depth, d, 0.0, [], turn, size, through=True, **({"interrupted": True} if joined else {}))

    def notches(self):
        """A slot of one width that breaks right through a wall and runs out at one end: two facing walls, the round or square end
        between them, no floor. It is cut across the wall, which is thin, and not along it."""
        tried = set()
        for w in self.each(list(self.left)):
            for e, g in w.meets("concave", "tangent"):
                v = e.line
                if v is None or not self.round and parallel(v, Z) or not {w, g} <= set(self.left):    # upright on a block: part of an outline
                    continue
                m, ring = axes(v), [w]
                for f in ring:
                    ring += [x for e, x in f.meets("concave", "tangent") if x not in ring and x in self.left and footprint(x, m)]
                if frozenset(ring) in tried:
                    continue
                tried.add(frozenset(ring))
                runs = chain([x for f in ring for x in footprint(f, m)])
                if len(runs) != 1 or runs[0][0] or any(bend != "convex" for f in ring for bend, x in self.near(f) if x not in ring):
                    continue
                a, b = runs[0][1][0].wall, runs[0][1][-1].wall
                if len(ring) < 3 or not a.kind == b.kind == "plane" or a.normal @ b.normal > -1 + 1e-9 or a.level() + b.level() > -TOL:
                    continue
                n, width = a.normal, -a.level() - b.level()
                if any(f.span(n)[0] < a.level() - TOL or f.span(n)[1] > -b.level() + TOL for f in ring):
                    continue
                u = np.cross(v, n)                       # towards the open end, away from the end wall
                u = u if all(sum(f.span(u)) < sum(a.span(u)) + TOL for f in ring if f not in (a, b)) else -u
                low, high = min(f.span(u)[0] for f in ring), max(self.height(f, u) for f in (a, b))
                near, far = min(f.span(v)[0] for f in ring), max(f.span(v)[1] for f in ring)
                thick, mid = far - near, (a.level() - b.level()) / 2 * n + (low + high) / 2 * u
                within = [mid + (near + far) / 2 * v + k * (high - low) * u for k in (-0.4, -0.2, 0, 0.2, 0.4)]
                ways = [d for d in (v, -v) if all(self.clear(p, d) for p in within)]      # through what lies opposite no tool comes
                square_end = any(f.kind == "plane" for f in ring if f not in (a, b))
                if not ways or square_end and (len(ways) > 1 or high - low < thick):     # its end is a floor for a tool along the wall: that is the better way
                    continue
                d = min(ways, key=lambda d: (round(max(a.span(d)[0], b.span(d)[0]), 3) if self.round else 0, drill_direction(d) @ d < 0))
                m, top = axes(d), self.top_of([a, b], -d) if within[2] @ d < 0 else max(self.height(f, -d) for f in (a, b))
                _, run = chain([x for f in ring for x in footprint(f, m)])[0]
                run = run if air_left(run[0], m) else [f.reverse() for f in run[::-1]]
                self.add(ring, type="slot", open=True, through=True, width=clean(width), length=clean(high - low), corner_r=clean(corner_r(run, False)),
                         depth=clean(top + max(f.span(d)[1] for f in ring)), at=[clean(mid - top * d)], count=1, dir=clean(d),
                         contour={"closed": False, "segments": records(run, m, top)})
                break

    def broken_floor(self, ring, floors, blends, ends):
        """A closed pocket of which only a part of the floor is there."""
        d = -floors[0].normal
        m = axes(d)
        loop = ordered(chain([x for f in ring for x in footprint(f, m)])[0][1])
        centre, size, turn = extent(loop)
        o = m.T @ np.array([*centre, 0.0])
        low = min(f.span(d)[0] for f in ring)
        above = [g for g in ends if g not in floors + blends]
        t = entry(o, d, above, low - max(size))
        at = o + (low if t is None else min(low, t)) * d
        depth = -floors[0].level() - at @ d
        if depth < TOL or not self.clear(at, d):
            return
        feet = [self.foot(f, ring, blends) for f in floors]
        info = {"open_floor": True, **({"sharp_foot": True} if any(i for _, i in feet) else {})}
        self.pocket(ring + blends + floors, loop, [], m, at, float(at @ -d), depth, d, min((r for r, _ in feet if r), default=0.0), above, turn, size, info=info)

    @staticmethod
    def outline_of(ring, m):
        return sorted(tuple(np.round(p, 3) + 0.0) for f in ring for x in footprint(f, m) for p in (x.a, x.b))

    def bosses(self):
        """Studs and pads standing on a floor. The floor round them is a flat face of its own."""
        for floor in self.each([f for f in self.faces if f.kind == "plane"]):
            _, inner = self.sides(floor)
            n = floor.normal
            m = axes(-n)
            for walls, blends, r, whole in inner:
                feet = [footprint(w, m) for w in walls]
                shape = chain([f for fs in feet for f in fs])
                if not whole or not all(feet) or any(w not in self.left for w in walls) or len(shape) != 1 or not shape[0][0]:
                    continue
                loop = ordered(shape[0][1])
                top = max(self.height(w, n) for w in walls)
                centre, size, turn = extent(loop)
                at = m.T @ np.array([*centre, top])
                if air_left(loop[0], m) or not self.clear(at, -n):
                    continue
                shape = {"dia": clean(2 * walls[0].radius)} if len(walls) == 1 else {"size": clean(size), "corner_r": clean(corner_r(loop))}
                r, info = self.foot(floor, walls, blends)
                if r:
                    shape["floor_r"] = clean(r)
                if info:
                    shape["info"] = info
                if abs(turn) > 1e-6:
                    shape["info"] = {**info, "turned_by": clean(math.degrees(turn))}
                self.standing |= {f.id for f in walls + blends}
                self.add(walls + blends, type="boss", **shape, depth=clean(top - floor.level()), at=[clean(at)], count=1, dir=clean(-n),
                         contour={"closed": True, "segments": records(loop, m, top)})

    # ---- the outside of a prismatic part ----

    def outside(self):
        """Walls along Z that a cutter follows round the whole part.

        If the walls that run from front to back close into a loop, that loop is the outline, whatever its shape. If steps
        interrupt them, it is the largest cross-section that has upright walls all round, and `info.levels` says between
        which heights the part has that outline. Without such a cross-section, because a side slopes or is round, it is the
        convex hull seen from the front, made by the walls that no part of the solid stands out from."""
        m = axes(-Z)
        upright = [f for f in self.left if footprint(f, m)]
        zs = {f: self.depth_range(f, Z) for f in upright}
        full = [f for f in upright if same(zs[f][0], self.lo[2]) and same(zs[f][1], self.hi[2])]
        for closed, loop in chain([s for f in full for s in footprint(f, m)]):
            if closed and np.allclose(extent(loop, 0.0)[1], (self.hi - self.lo)[:2], atol=1e-3):
                walls = [f.wall for f in loop] + [w for w in upright if any(self.along(w, f, m) for f in loop)]
                self.outline(ordered(loop), walls, self.hi[2], self.hi[2] - self.lo[2])
                return
        found = self.cross_sections(upright)
        if found:
            loop, top, low = max(found, key=lambda k: (round(area(k[0]), 3), k[1] - k[2]))
            # the same walls again beyond a slot that runs round the side, or at another height
            walls = list(dict.fromkeys([f.wall for f in loop] + [w for w in upright if any(self.along(w, f, m) for f in loop)]))
            ends = min(zs[f][0] for f in walls), max(zs[f][1] for f in walls)
            whole = all(same(f.span(Z)[0], low) and same(f.span(Z)[1], top) for f in walls)
            self.outline(loop, walls, ends[1], ends[1] - ends[0], **({} if whole else {"info": {"levels": clean([top, low])}}))
            return
        sides = {}

        def angle(n):                                    # a hair below a full turn is no turn: noise must not make two sides of one
            a = round(math.atan2(n[1], n[0]) % (2 * math.pi), 4)
            return 0.0 if a > 2 * math.pi - 2e-4 else a

        for f in upright:
            if f.kind == "plane" and self.reach(f.normal) < f.level() + TOL:
                sides.setdefault((angle(f.normal), 0), []).append(f)
            elif f.kind == "cylinder" and f.outward and self.reach(f.middle) < f.origin @ f.middle + f.radius + TOL:
                sides.setdefault((angle(f.middle), 1), []).append(f)
        if not sides:
            return
        walls = [f for o in sides.values() for f in o]
        if not self.bounded(sides):                      # no upright wall on one side: the envelope closes the outline there
            for n in np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], float):
                line = type(walls[0])("", "plane", normal=n, origin=n * self.reach(n))
                sides.setdefault((angle(n), 0), [line])
        order = [sides[k] for k in sorted(sides)]
        corners = []                                     # between each side and the next one
        for a, b in zip(order, order[1:] + order[:1]):
            if a[0].kind == "cylinder":
                corners.append(footprint(a[0], m)[0].b)
            elif b[0].kind == "cylinder":
                corners.append(footprint(b[0], m)[0].a)
            else:
                pair = np.array([a[0].normal[:2], b[0].normal[:2]])
                corners.append(np.linalg.solve(pair, [a[0].level(), b[0].level()]) if abs(np.linalg.det(pair)) > 1e-6 else np.full(2, math.inf))
        loop = []
        for i, o in enumerate(order):
            arc = footprint(o[0], m)[0] if o[0].kind == "cylinder" else None
            loop.append(arc or Foot(corners[i - 1], corners[i], wall=o[0]))
        ends = np.array([p for f in loop for p in (f.a, f.b)])
        if (ends < self.lo[:2] - 1e-3).any() or (ends > self.hi[:2] + 1e-3).any():
            # neighbours that do not meet inside the part: a slanting or round side lies between them. The envelope closes it
            p = [np.array([self.lo[0] if x < 0 else self.hi[0], self.lo[1] if y < 0 else self.hi[1]]) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            loop = [Foot(p[i], p[(i + 1) % 4]) for i in range(4)]
        top, low = max(zs[f][1] for f in walls), min(zs[f][0] for f in walls)
        self.outline(ordered(loop), walls, top, top - low)

    @staticmethod
    def bounded(sides):
        order = [sides[k][0] for k in sorted(sides)]
        turn = [math.atan2(*(f.normal if f.kind == "plane" else f.middle)[1::-1]) for f in order]
        half = [f.sweep / 2 if f.kind == "cylinder" else 0.0 for f in order]
        n = len(order)
        return n > 2 and all((turn[(i + 1) % n] - turn[i]) % (2 * math.pi) - half[i] - half[(i + 1) % n] < math.pi - 1e-3 for i in range(n))

    def cross_sections(self, upright):
        """[(outline, top, low)]: closed outlines made of upright walls only, each with the heights between which it holds."""
        m, out = axes(-Z), []
        # holes in the sides break a section, so there must be sections above and below them as well
        levels = sorted({round(k, 4) for f in self.faces for k in f.span(Z)}, reverse=True)
        broken = False                                   # no outline at all since the last one
        for top, low in zip(levels, levels[1:]):
            if top - low < 0.05:
                continue
            before = len(out), [k[2] for k in out]
            for closed, loop in chain(self.cut_feet(m, (top + low) / 2, upright)):
                if not closed or any(f.wall is None for f in loop):
                    continue
                loop = ordered(merged(ordered(loop)))
                if air_left(loop[0], m):
                    continue                             # the wall of an opening
                last = next((k for k in out if len(k[0]) == len(loop) and (same(k[2], top) or broken) and
                             all(np.linalg.norm(f.a - g.a) < 1e-3 for f, g in zip(k[0], loop))), None)
                if last:
                    last[2] = low
                else:
                    out.append([loop, top, low])
            broken = before == (len(out), [k[2] for k in out])
        return out

    def cut_feet(self, m, height, walls):
        """[Foot] of the cross-section at a height along the tool axis, each with the wall it lies on or None. A round or
        free surface that is cut on the slant is no line or arc, and leaves a gap."""
        cut = BRepAlgoAPI_Section(self.shape, gp_Pln(gp_Pnt(*map(float, height * m[2])), gp_Dir(*map(float, m[2]))), True)
        out = []
        for e in explore(cut.Shape(), TopAbs_EDGE):
            e = Edge((), "", *curve(TopoDS.Edge(e)))
            p = e.points[len(e.points) // 2] if e.circle else e.points.mean(0)
            out += edge_foot(e, m, next((f for f in walls if (f.kind == "cylinder") == bool(e.circle) and self.on_wall(f, p, m[2])), None))
        return out

    @staticmethod
    def along(wall, foot, m):
        """True when a wall stands on a part of an outline, whatever its height."""
        own = footprint(wall, m)[0]
        if wall.kind == "cylinder":
            return bool(foot.sweep) and np.linalg.norm(own.centre - foot.centre) < 1e-3 and same(own.radius, foot.radius, 1e-3) and wall.outward == foot.wall.outward
        if foot.sweep or wall.normal @ foot.wall.normal < 1 - 1e-9 or not same(wall.level(), foot.wall.level(), 1e-3):
            return False
        t = (foot.b - foot.a) / np.linalg.norm(foot.b - foot.a)
        a, b = sorted((own.a @ t, own.b @ t))
        return a > foot.a @ t - 1e-3 and b < foot.b @ t + 1e-3

    @staticmethod
    def on_wall(f, p, n):
        """True when a point of a cross-section square to n lies on this wall along n."""
        z = f.span(n)
        if not z[0] < p @ n < z[1]:
            return False
        if f.kind == "cylinder":
            r = p - f.origin - ((p - f.origin) @ n) * n
            return same(np.linalg.norm(r), f.radius, 1e-3) and (f.full or r @ f.middle * (1 if f.outward else -1) > f.radius * math.cos(f.sweep / 2) - 1e-3)
        t = np.cross(n, f.normal)
        lo, hi = f.span(t)
        return same(p @ f.normal, f.level(), 1e-3) and lo - 1e-3 < p @ t < hi + 1e-3

    def other_outlines(self):
        """Upright outside walls that no step, slot or boss has taken, where the part has another outline than the main one.
        The contour is the run of these walls only; info.levels has its heights."""
        m = axes(-Z)
        upright = [f for f in self.faces if footprint(f, m)]
        if not any(f in self.left for f in upright):
            return
        for loop, top, low in sorted(self.cross_sections(upright), key=lambda k: -area(k[0])):
            mine = [f for f in loop if f.wall in self.left]
            if len(mine) < 2:                            # one wall by itself is a face, not an outline
                continue
            runs = sorted((run if not air_left(run[0], m) else [f.reverse() for f in run[::-1]] for _, run in chain(mine)), key=length, reverse=True)
            walls = list(dict.fromkeys(f.wall for f in mine))
            centre, size, _ = extent([f for r in runs for f in r], 0.0)
            closed = len(mine) == len(loop)
            info = {"levels": clean([top, low])}
            if len(runs) > 1:
                info["runs"] = [records(r, m, top) for r in runs]
            self.add(walls, type="outer_profile", size=clean(np.maximum(size, 1e-3)), corner_r=clean(corner_r(loop)), depth=clean(top - low),
                     at=[clean([*centre, top])], dir=clean(-Z), contour={"closed": closed, "segments": records(loop if closed else runs[0], m, top)}, info=info)

    def check_contours(self):
        """A closed contour is handed on only if a tool could follow it: simple, nowhere without width, and, for an
        outline, as large as the walls it stands for."""
        by_id = {f.id: f for f in self.faces}

        def fault_of(f):
            path = f["contour"]
            m = axes(np.array(f["dir"], float))
            loop = from_records(path["segments"], m)
            wrong = fault(loop) or next((k for i in path.get("islands", []) for k in [fault(from_records(i, m))] if k), None)
            feet = [x for i in f["faces"] for x in footprint(by_id[i], m)] if f["type"] == "outer_profile" else []
            if feet and not wrong:
                (c0, s0, _), (c1, s1, _) = extent(loop, 0.0), extent(feet, 0.0)
                if (c0 - s0 / 2 < c1 - s1 / 2 - 0.02).any() or (c0 + s0 / 2 > c1 + s1 / 2 + 0.02).any():
                    wrong = "is larger than its walls"
            return wrong

        for f in self.made:
            if f.get("contour", {}).get("closed"):
                wrong = safety.attempt("check_contours", self.notes, "could not be checked", fault_of, f)
                if wrong:
                    del f["contour"]
                    self.notes.append(f"the contour of the {f['type']} with {', '.join(f['faces'][:6])} {wrong}, so it is left out")

    def outline(self, loop, walls, top, depth, **more):
        centre, size, _ = extent(loop, 0.0)
        self.add(walls, type="outer_profile", size=clean(size), corner_r=clean(corner_r(loop)), depth=clean(depth),
                 at=[clean([*centre, top])], dir=clean(-Z), contour={"closed": True, "segments": records(loop, axes(-Z), top)}, **more)

    # ---- floors that are open at a side ----

    def floors(self):
        """Slots, T-slots, steps and open pockets. A floor that faces the front counts first: a step's floor and wall are
        alike, and the tool that comes from the main direction decides which is which. On a round part the larger one is
        the floor: a cut in a shaft that is open at its end is still a cut from the side."""
        rank = lambda f: (-round(f.area, 3) if self.round else 0, -abs(round(f.normal[2], 6)), -round(f.normal[2], 6),
                          -round(f.area, 3), tuple(np.round(f.origin, 3)))
        others = [f for f in self.faces if f.id in self.shared - self.undercut and f.kind == "plane" and (parallel(f.normal, Z) or not self.round)]
        for floor in self.each(sorted(self.planes(lambda f: True), key=rank) + others):
            shared = floor.id in self.shared             # a slot down to such a floor, as between the jaws of a coupling, has only walls of its own
            if floor not in self.left and not shared:
                continue
            n = floor.normal
            (walls, blends, _, _), _ = self.sides(floor)
            walls, blends = ([g for g in x if g.id not in self.undercut] for x in (walls, blends))
            m = axes(-n)
            leaning = [w for w in walls if not footprint(w, m) and w.kind != "freeform"]
            if leaning:
                if any(w.kind == "plane" and -1 + 1e-6 < w.normal @ n < -1e-3 for w in walls):
                    self.closed_off |= {f.id for f in walls + [floor]}
                    self.notes.append(f"{', '.join(f.id for f in walls + [floor])}: an undercut, the walls lean over the floor as in a dovetail; "
                                      "no straight tool reaches it")
                    continue
            walls = [w for w in walls if w.kind != "freeform" and w not in leaning and (w in self.left or not shared)]
            roofed = lambda w: any(g.kind == "plane" and g.normal @ n < -1 + 1e-9 for bend, g in self.near(w) if bend == "concave")
            if any(g in walls and not (e.bend == "tangent" and w.outward and g.outward) for w in walls for e, g in w.meets("concave", "tangent")):
                if not shared and not any(roofed(w) for w in walls):    # walls that turn an inside corner
                    self.open_pocket(floor, walls, blends)
                continue
            if leaning:                                  # a slot or step with one sloping side has no plain width
                continue
            lines = {}                                   # walls in one plane act as one wall
            for w in walls:
                if w.kind == "plane":
                    lines.setdefault((*(np.round(w.normal, 5) + 0.0), round(w.level(), 4)), []).append(w)
            lines, alone = list(lines.values()), []
            while lines:                                 # slots first: the floor between two walls is theirs
                a = lines.pop(0)
                facing = [b for b in lines if a[0].normal @ b[0].normal < -1 + 1e-9 and a[0].level() + b[0].level() < -TOL]
                b = max(facing, key=lambda b: b[0].level(), default=None)
                if b:
                    lines.remove(b)
                    self.slot(floor, a, b, blends)
                else:
                    alone.append(a)
            for a in alone:
                if not self.round and not shared and not any(roofed(w) for w in a):
                    self.step(floor, a, blends)

    def slits(self):
        """Two planes that face each other with only air between them and no floor: a cut into a bore, as in a clamp. It is
        taken from the side where it is shallowest."""
        for f in self.each(self.planes(lambda f: True)):
            n = f.normal
            if f not in self.left or any(bend != "convex" for bend, _ in self.near(f)):
                continue
            ways = [e.line for e, _ in f.meets() if e.line is not None]
            if not ways:
                continue
            u = ways[0]
            v = np.cross(n, u)
            box = lambda g: np.array([g.span(u), g.span(v)])
            pair = next((g for g in self.planes(lambda g: g.normal @ n < -1 + 1e-9 and f.level() + g.level() < -TOL)
                         if all(bend == "convex" for bend, _ in self.near(g)) and np.allclose(box(f), box(g), atol=1e-3)
                         and self.is_air(box(f).mean(1) @ np.array([u, v]) + (f.level() - g.level()) / 2 * n)), None)
            if pair is None:
                continue
            width = -f.level() - pair.level()
            mid = box(f).mean(1) @ np.array([u, v]) + (f.level() - pair.level()) / 2 * n
            size = np.ptp(box(f), axis=1)
            options = [(size[i], size[1 - i], s * a, b) for i, (a, b) in enumerate(((u, v), (v, u))) for s in (1, -1)]
            options = [(depth, along, d, b) for depth, along, d, b in options
                       if all(self.clear(mid - (depth / 2 - 0.1) * d + k * along * b, d) for k in (-0.4, 0, 0.4))]
            if not options:
                continue
            depth, along, d, b = min(options, key=lambda o: (round(o[0], 3), drill_direction(o[2]) @ o[2] < 0))
            m, at = axes(d), mid - depth / 2 * d
            c = [m[:2] @ (at + s * width / 2 * n + t * along / 2 * b) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            loop = ordered([Foot(c[i], c[(i + 1) % 4]) for i in range(4)])
            self.add([f, pair], type="slot", open=True, through=True, width=clean(width), length=clean(along), depth=clean(depth), at=[clean(at)], count=1,
                     dir=clean(d), contour={"closed": True, "segments": records(loop, m, float(at @ -d))})

    def top_of(self, walls, n):
        """Highest point of the walls, following roundings that carry them on without an edge."""
        seen = list(walls)
        for w in seen:
            seen += [g for _, g in w.meets("tangent") if g not in seen and (g.kind == "cylinder" and g.outward)]
        top = max(self.height(w, n) for w in seen)
        if self.round and square(n, Z):                  # the crown of the shaft stands higher than the edges of the cut
            top = max([top] + [g.radius for w in walls for bend, g in self.near(w) if g.kind == "cylinder" and g.outward and axis_gap(g, (0, 0, 0), Z) < TOL])
        return top

    def open_pocket(self, floor, walls, blends):
        """A floor with walls on some sides that meet in inside corners. The contour is the open run of its walls. Two equal
        walls with one end between them are a slot, on a shaft a keyway, that runs out at one side."""
        n = floor.normal
        m = axes(-n)
        # a wall may run on past the floor, as the base of a rib does: where they meet directly, their edge is the run
        meet = {w: [x for e, g in floor.meets("concave") if g is w for x in edge_foot(e, m, w)] for w in walls}
        runs = chain([f for w in walls for f in meet[w] or footprint(w, m)])
        if all(len(r) == 1 for _, r in runs) or any(closed for closed, _ in runs):
            return
        runs = sorted((run if air_left(run[0], m) else [f.reverse() for f in run[::-1]] for _, run in runs), key=length, reverse=True)
        run, turn = runs[0], extent(runs[0])[2]
        p = np.vstack([f.points(turn) for r in runs for f in r])
        u = np.array([[math.cos(turn), math.sin(turn)], [-math.sin(turn), math.cos(turn)]])
        box = np.array([floor.span(a) for a in u @ m[:2]])
        box = np.c_[np.minimum(box[:, 0], (p @ u.T).min(0)), np.maximum(box[:, 1], (p @ u.T).max(0))]
        size, top = box[:, 1] - box[:, 0], self.top_of(walls, n)
        at = m.T @ np.array([*box.mean(1) @ u, top])
        if not self.clear(at, -n):
            return
        first, last = run[0], run[-1]
        u, v = first.b - first.a, last.b - last.a
        more, kind = {"size": clean(size)}, "pocket"
        if len(runs) == 1 and not first.sweep and not last.sweep and u @ v < -(1 - 1e-9) * np.linalg.norm(u) * np.linalg.norm(v):
            u = u / np.linalg.norm(u)
            across = abs(u[0] * (last.a - first.a)[1] - u[1] * (last.a - first.a)[0])
            along = floor.points @ m.T[:, :2] @ u
            key = self.round and square(n, Z)
            if key or all(same(2 * f.radius, across) for f in run[1:-1]):
                kind, more = "keyway" if key else "slot", {"width": clean(across), "length": clean(np.ptp([*along, *(p @ u)]))}
        floor_r, info = self.foot(floor, walls, blends)
        if abs(turn) > 1e-6 and "size" in more:
            info["turned_by"] = clean(math.degrees(turn))
        if len(runs) > 1:
            info["runs"] = [records(r, m, top) for r in runs]
        if info:
            more["info"] = info
        self.add(walls + blends + [floor], type=kind, closed=False, open=True, **more, corner_r=clean(min(corner_r(r, False) for r in runs if len(r) > 1)),
                 floor_r=clean(floor_r), depth=clean(top - floor.level()), at=[clean(at)], count=1, dir=clean(-n),
                 contour={"closed": False, "segments": records(run, m, top)})

    def slot(self, floor, a, b, blends):
        n = floor.normal
        if tuple(np.round(a[0].normal, 5) + 0.0) < tuple(np.round(b[0].normal, 5) + 0.0):
            a, b = b, a                                  # the same sense for every piece of one slot
        across, along = a[0].normal, np.cross(n, a[0].normal)
        width = -a[0].level() - b[0].level()
        mid = (a[0].level() - b[0].level()) / 2
        spans = [w.span(along) for w in a + b + ([floor] if self.round and floor in self.left else [])]
        lo, hi = min(s[0] for s in spans), max(s[1] for s in spans)
        if floor not in self.left:                       # of a shoulder, what lies between the walls or outside them
            p = floor.points[abs(floor.points @ across - mid) < width / 2 + TOL] @ along
            lo, hi = min([lo, *p]) if lo < 0 else lo, max([hi, *p]) if hi > 0 else hi
        roofs = [[g for w in side for _, g in w.meets("concave") if g is not floor and g in self.left and g.kind == "plane" and g.normal @ n < -1 + 1e-9]
                 for side in (a, b)]
        kind, own, more, wide = "slot", a + b, {"width": clean(width)}, width
        if any(roofs):                                   # the head of a T-slot is wider than its neck
            necks = [[g for r in side for bend, g in self.near(r) if bend == "convex" and g in self.left and g.kind == "plane" and parallel(g.normal, across)]
                     for side in roofs]
            if not all(roofs) or not all(necks):
                return
            low = [side[0].level() for side in necks]
            wide = -sum(low)
            if necks[0][0].normal @ across < 0 or wide > width - TOL:
                return
            mid = (low[0] - low[1]) / 2
            own = own + [f for side in roofs + necks for f in side]
            kind = "t_slot"
            more = {"neck_width": clean(wide), "head_width": clean(width),
                    "info": {"head_height": clean(-roofs[0][0].level() - floor.level())}}
        top, m = self.top_of(own, n), axes(-n)
        place = lambda lo, hi: mid * across + (lo + hi) / 2 * along + top * n
        in_bore = any(g.kind == "cylinder" and not g.outward and parallel(g.axis, along) for w in a + b for _, g in self.near(w))
        hidden = not any(roofs) and self.seen(floor, -n).mean() < 0.5
        if hidden and not in_bore:                       # something stands before it, as when a window is looked at from the wrong side
            return
        if hidden or not self.clear(place(lo, hi), -n):
            self.closed_off |= {f.id for f in own + [floor]}
            self.notes.append(f"the slot {clean(width)} wide at {', '.join(f.id for f in own + [floor])} opens where no rotating tool can come from, such as "
                              "a keyway in a bore; it needs a broach")
            return
        floor_r, info = self.foot(floor, a + b, blends)
        if floor_r:
            more["floor_r"] = clean(floor_r)
        if info:
            more["info"] = {**more.get("info", {}), **info}
        faces = own + self.touching(blends, own) + [floor]
        way = np.round(across, 5) + 0.0
        line = (kind, clean(-n), clean(way), clean(mid * across), clean(wide), clean(width), clean(top), clean(floor.level()))
        for f in self.made:                              # the same slot again, beyond a bore or a pocket that it crosses
            if f.get("line") == line:
                l0, h0 = f["reach"]
                gap = (h0, lo) if lo > h0 else (hi, l0)
                # no post, and no narrower opening, may stand in the way of the cutter
                if all(self.is_air(place(t, t) - (top - floor.level()) / 2 * n + k * wide * across)
                       for t in np.linspace(*gap, 9 + int(gap[1] - gap[0]))[1:-1] for k in (-0.45, 0, 0.45)):
                    lo, hi = min(lo, l0), max(hi, h0)
                    f["faces"] += [g.id for g in dict.fromkeys(faces) if g in self.left]
                    self.left = [g for g in self.left if g not in faces]
                    f.update(interrupted=True)
                    break
        else:
            f = self.add(faces, type=kind, open=True, **more, depth=clean(top - floor.level()), count=1, dir=clean(-n), line=line)
        at = place(lo, hi)
        c = [m[:2] @ (at + s * wide / 2 * across + t * (hi - lo) / 2 * along) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        f.update(length=clean(hi - lo), at=[clean(at)], reach=(lo, hi))
        f["contour"] = {"closed": True, "segments": records(ordered([Foot(c[i], c[(i + 1) % 4]) for i in range(4)]), m, top)}

    def touching(self, blends, walls):
        return [b for b in blends if any(g in walls for _, g in b.meets("tangent"))]

    def step(self, floor, wall, blends):
        """A wall with nothing opposite: the tool clears everything between it and the outside of the part."""
        n, out = floor.normal, wall[0].normal
        along = np.cross(n, out)
        spans = [w.span(along) for w in wall]
        lo, hi, edge = min(s[0] for s in spans), max(s[1] for s in spans), self.reach(out)
        if max(abs(n)) < 1 - 1e-6:                       # on a slope the cut ends with its floor, not at the envelope
            edge = floor.span(out)[1]
        low = wall[0].level()
        over = [(low + k * (edge - low)) * out + (lo + hi) / 2 * along + (floor.level() + 0.05) * n for k in (0.02, 0.2, 0.4, 0.6, 0.8, 0.98)]
        if not all(self.clear(p, -n) for p in over):     # something stands further out, as beyond a ledge inside a tray
            edge, (lo, hi) = floor.span(out)[1], floor.span(along)
        top, m = self.top_of(wall, n), axes(-n)
        at = (wall[0].level() + edge) / 2 * out + (lo + hi) / 2 * along + top * n
        if edge - wall[0].level() < TOL or not self.clear(at, -n):
            return
        turn = math.atan2(*(m[:2] @ out)[::-1])
        tilt = (turn + math.pi / 4) % (math.pi / 2) - math.pi / 4
        size = (edge - wall[0].level(), hi - lo)
        size = size if abs(math.cos(turn - tilt)) > 0.5 else size[::-1]
        foot = Foot(*(m[:2] @ (wall[0].level() * out + t * along) for t in (lo, hi)), wall=wall[0])
        foot = foot if air_left(foot, m) else foot.reverse()     # the material to remove lies on the left, as in a pocket
        floor_r, info = self.foot(floor, wall, blends)
        more = {"floor_r": clean(floor_r)} if floor_r else {}
        if abs(tilt) > 1e-6:
            info["turned_by"] = clean(math.degrees(tilt))
        if info:
            more["info"] = info
        # a rounded outside corner of what the steps leave standing goes with the first step beside it
        turns = [g for w in wall for _, g in w.meets("tangent") if g.kind == "cylinder" and g.outward and parallel(g.axis, n)]
        self.add(wall + turns + self.touching(blends, wall + turns) + [floor], type="step", open=True, size=clean(size), depth=clean(top - floor.level()),
                 at=[clean(at)], count=1, dir=clean(-n), contour={"closed": False, "segments": records([foot], m, top)}, **more)

    def roundings(self):
        """Large roundings across the main axis that end smoothly in their neighbours are outside contours, such as the
        top of an ear. A small one that is left has no edge that a rule could name."""
        for f in self.each([f for f in self.left if f.kind == "cylinder" and f.outward and not f.full]):
            if len({g.id for _, g in f.meets("tangent")}) < 2:
                continue
            d = drill_direction(f.axis)
            m = axes(d)
            low, top = f.span(-d)
            c = f.origin - (f.origin @ d + top) * d
            more = {"info": {"wall": True}} if parallel(f.axis, Z) else {}
            self.add([f], type="fillet" if f.radius < SMALL else "outer_profile", corner_r=clean(f.radius), depth=clean(top - low), at=[clean(c)], count=1,
                     dir=clean(d), contour={"closed": False, "segments": records(footprint(f, m), m, top)}, **more)

    # ---- faces of their own ----

    def turned_radius(self, lo, hi):
        """Largest radius of the turned envelope between two heights."""
        cut = [s for s in self.profile if min(s.p[1], s.q[1]) < hi - TOL and max(s.p[1], s.q[1]) > lo + TOL]
        ball = lambda s: s.centre and envelope.bulge(s) and min(s.p[1], s.q[1]) < s.centre[1] < max(s.p[1], s.q[1])
        return max((s.centre[0] + math.dist(s.centre, s.p) if ball(s) else max(s.p[0], s.q[0]) for s in cut), default=0.0)

    def flats(self):
        """Planes along the axis of a round part, cut into the turned envelope: a single flat, or a square or hexagon."""
        cuts = {}
        for f in self.each(self.planes(lambda f: square(f.normal, Z))):
            ends = [g for bend, g in self.near(f) if bend != "convex"]
            lo, hi = f.span(Z)
            r = self.turned_radius(lo, hi)
            if not TOL < f.level() < r - TOL or any(g.kind != "plane" or not parallel(g.normal, Z) for g in ends):
                continue
            if not self.clear(f.normal * r + Z * (lo + hi) / 2, -f.normal):
                continue
            cuts.setdefault((round(f.level(), 4), round(lo, 4), round(hi, 4), round(r, 4)), []).append((f, ends, r))
        for found in cuts.values():
            f, _, r = found[0]
            lo, hi = f.span(Z)
            dist = f.level()
            found.sort(key=lambda c: round(math.atan2(c[0].normal[1], c[0].normal[0]) % (2 * math.pi), 5))
            more = {}
            if any(c[0].normal @ f.normal < -1 + 1e-9 for c in found):
                more["across_flats"] = clean(2 * dist)
            self.add([g for c in found for g in [c[0], *c[1]]], type="flat", count=len(found), **more, z=[clean(hi), clean(lo)],
                     depth=clean(r - dist), width=clean(np.ptp(f.span(np.cross(Z, f.normal)))),
                     at=[clean(c[0].normal * r + Z * (lo + hi) / 2) for c in found], info={"normals": [clean(c[0].normal) for c in found]})

    def tilted(self):
        """Planes neither along nor across Z that stand clear on all sides."""
        for f in self.each(self.planes(lambda f: not parallel(f.normal, Z) and not square(f.normal, Z))):
            if any(bend != "convex" for bend, _ in self.near(f)):
                continue
            m = axes(-f.normal)
            box = np.array([f.span(a) for a in m[:2]])
            size, at = box[:, 1] - box[:, 0], m.T @ np.array([*box.mean(1), f.level()])
            if not self.clear(at, -f.normal):
                continue
            self.add([f], type="angled_face", angle=clean(math.degrees(math.acos(min(1.0, abs(f.normal[2]))))),
                     normal=clean(f.normal), size=clean(size), at=[clean(at)], count=1, dir=clean(-f.normal))

    # ---- the rest: faces that no rule names, but that a tool can see ----

    def rest(self):
        """Curved faces are given as surfaces to be followed, planes as faces, each with the directions from which a
        straight tool sees them. What no tool sees stays unrecognised, and the reason is noted."""
        hidden = []
        for f in self.each(self.planes(lambda f: True)):
            if f.id not in self.closed_off and not self.plane(f):
                way = self.directions(f)
                if len(way) == 1 and abs(f.normal @ way[0]) > 0.02:
                    self.surface([f], way)               # it leans, and what stands before it leaves only a slanting view
                    continue
                hidden.append(f)
        todo = [f for f in self.left if f.kind != "plane"]
        ways = {f: self.directions(f) for f in self.each(todo)}
        todo = list(ways)
        while todo:
            patch = [todo.pop(0)]
            self.now = patch[0]
            if not ways[patch[0]]:
                hidden.append(patch[0])
                continue
            for f in patch:                              # neighbours seen from the same directions are one surface
                for _, g in f.meets():
                    if g in todo and repr(ways[g]) == repr(ways[f]):
                        todo.remove(g)
                        patch.append(g)
            self.surface(patch, ways[patch[0]])
        if hidden:
            names = ", ".join(i for f in hidden for i in f.ids)
            self.notes.append(f"{names}: an undercut, no straight tool reaches all of it from any direction")

    def plane(self, f):
        """A plane seen square on, or else along itself as the wall of something that ends at a floor or lies along Z."""
        n = f.normal
        if self.open_above(f):
            if parallel(n, Z):
                self.flat_face([f], "front" if n[2] > 0 else "back")
            else:
                self.face_seen(f, -n)
            return True
        lines = [s * e.line for e, _ in f.meets() if e.line is not None for s in (1, -1)]
        for d in [d for d in (-Z, Z) if square(n, d)] + lines:
            foot = [e for e, _ in f.meets("concave", "tangent") if square(e.points[-1] - e.points[0], d) and same(max(e.points @ d), f.span(d)[1])]
            if square(n, d) and (foot or abs(d[2]) > 0.99) and self.seen(f, d).all():
                self.face_seen(f, d, wall=True)
                return True
        return False

    def face_seen(self, f, d, wall=False):
        m = axes(-f.normal)
        box = np.array([f.span(a) for a in m[:2]])
        self.add([f], type="angled_face", angle=clean(math.degrees(math.acos(min(1.0, abs(f.normal[2]))))), normal=clean(f.normal),
                 size=clean(np.ptp(box, axis=1)), at=[clean(m.T @ np.array([*box.mean(1), f.level()]))], count=1, dir=clean(d),
                 **({"info": {"wall": True}} if wall else {}))

    def directions(self, f):
        """The fewest tool directions that together see a whole face: front, back, then the sides; [] if they cannot."""
        p, n = f.samples()
        if not len(p):
            return []
        sides = [np.array(d, float) for d in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0))]
        flat = n.mean(0) * [1, 1, 0]
        if np.linalg.norm(flat) > 1e-3:                  # and square to the face itself, when it looks to some side
            sides.append(-flat / np.linalg.norm(flat))
        # from the front or back a wall counts as seen; from a side the face must look at the tool, not run along it
        facing = lambda d: (n @ -d)[n @ -d > 0].sum() > 0.3 * (n @ -d > -0.02).sum()
        views = [(d, self.seen(f, d)) for d in (-Z, Z, *(d for d in sides if facing(d)))]
        whole = next((d for d, v in views if v.all()), None)
        if whole is not None:
            return [whole]
        views = [(d, v) for d, v in views if v.any()]    # front and back together come before any pair with a side
        for count in (2, 3):
            for some in itertools.combinations(views, count):
                if np.any([v for _, v in some], axis=0).all():
                    return [d for d, _ in some]
        return []

    def deepest(self, patch, d):
        """How far along d a tool sees a surface: up to where it turns away, which for a round bar is its middle."""
        far = []
        for f in patch:
            p, n = f.samples(15)
            seen = p[(n @ -d) > -0.02] @ d
            if not len(seen):
                continue
            end = max(float(seen.max()), f.span(d)[1])
            centred = f.kind in ("sphere", "torus") or f.kind == "cylinder" and square(f.axis, d)
            if f.outward and centred and ((n @ -d) < -0.02).any():
                end = float(f.origin @ d)
            elif ((n @ -d) < -0.02).any():
                end = float(seen.max())
            far.append(end)
        return max(far) if far else 0.0

    def surface(self, patch, ways):
        ends = [f.height() for f in patch]
        top, low = max(e[1] for e in ends), min(e[0] for e in ends)
        more = {}
        if len(ways) > 1:                                # levels along Z are heights in the part, others distances along d
            levels = [self.deepest(patch, d) * (d[2] if abs(d[2]) > 0.99 else 1) for d in ways]
            more["info"] = {"dirs": [clean(d) for d in ways], "levels": clean(levels)}
        elif all((abs(f.samples()[1] @ ways[0]) < 0.02).all() for f in patch):
            more["info"] = {"wall": True}                # it stands along the tool, whose side cuts it
        self.add(patch, type="freeform_surface", z=[clean(top), clean(low)], count=1, dir=clean(ways[0]), **more)

    # ---- equal features ----

    def group(self):
        """Equal features at one height are one entry. `contour` belongs to at[0]; info.contours has one for every `at`.

        Steps, broken edges and rounded ears count as equal when mirrored; other contours must be the same shape in the
        same pose."""
        out, seen = [], {}
        for f in self.made:
            path = f.get("contour")
            if path and "count" in f:
                near = lambda p: tuple(np.round(np.subtract(p, f["at"][0]), 3) + 0.0)
                loose = f["type"] in ("step", "chamfer", "fillet", "outer_profile")
                shape = round(sum(math.dist(s["from"], s["to"]) for s in path["segments"]), 3) if loose else \
                    [(near(s["from"]), near(s["to"])) for s in path["segments"]]
                level = None if f["type"] == "outer_profile" else round(float(np.dot(f["at"][0], f["dir"])), 3)
                key = repr((f["type"], [np.round(f.get(k, 0), 3) + 0.0 for k in ("size", "dia", "width", "length", "corner_r", "floor_r", "depth", "dir")],
                            level, shape, len(path.get("islands", [])), [f.get("info", {}).get(k) for k in ("material", "sharp_foot")]))
                if key in seen:
                    seen[key].append(f)
                    continue
                seen[key] = [f]
            out.append(f)
        for f, *others in seen.values():
            if others:
                every = sorted([dict(f), *others], key=lambda g: g["at"][0])
                f.update(faces=[i for g in every for i in g["faces"]], at=[g["at"][0] for g in every], count=len(every), contour=every[0]["contour"])
                f["info"] = {**f.get("info", {}), "contours": [g["contour"] for g in every]}
        return out
