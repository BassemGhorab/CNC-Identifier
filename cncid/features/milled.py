"""Milled features: planar floors with their walls, the outside contour, flats, tilted and freeform faces.

Every feature is worked out in the frame of its own tool (contour.axes): x and y across, z towards the tool. `size` is
always [along x, along y] of that frame, which for a tool from the front is [X, Y] of the part.
"""
import math

import numpy as np

from .contour import Foot, area, axes, chain, corner_r, extent, footprint, ordered, records, rectangle
from .graph import TOL, axis_gap, clean, entry, parallel, same, square
from .holes import drill_direction

Z = np.array([0, 0, 1.0])
SMALL = 5.0         # mm; a narrower tilted strip is a chamfer and a smaller edge rounding a fillet


class Milled:
    """Rules run in order; each takes faces out of `left`, so that a face can only ever be used once."""

    def __init__(self, faces, used, round_part, envelope):
        self.faces, self.round = faces, round_part
        self.left = [f for f in faces if f.id not in used]
        self.holes = {i for i, kind in used.items() if kind == "hole"}
        self.lo, self.hi = np.array(envelope["min"], float), np.array(envelope["max"], float)
        self.cloud = np.vstack([f.points for f in faces])
        self.made, self.standing = [], set()             # standing: faces of bosses

    def reach(self, d):
        """How far the part extends along a direction."""
        d = np.asarray(d, float)
        if max(abs(d)) > 1 - 1e-9:                       # along an axis the envelope is exact, also over curved faces
            i = int(np.argmax(abs(d)))
            return float((self.hi if d[i] > 0 else self.lo) @ np.round(d))
        return float((self.cloud @ d).max())

    def add(self, faces, **f):
        """A floor can serve several slots and steps; the first one gets the face."""
        faces = [g for g in dict.fromkeys(faces) if g in self.left]
        self.left = [g for g in self.left if g not in faces]
        self.made.append({"type": f.pop("type"), "faces": [g.id for g in faces], **f})
        return self.made[-1]

    def free(self, *faces):
        return all(f in self.left for f in faces)

    def planes(self, test):
        return [f for f in self.left if f.kind == "plane" and test(f)]

    def run(self):
        if not self.round:
            self.end_faces()
        self.closed_pockets()
        if self.round:
            self.flats()
        else:
            self.outside()
            self.bosses()
        self.floors()
        if not self.round:
            self.roundings()
        self.tilted()
        self.freeform()
        if not self.round:
            self.lone_floors()
        return self.group(), [f.id for f in self.left]

    # ---- flat faces across the main axis ----

    def flat_face(self, faces, side):
        n = faces[0].normal
        m = axes(-n)
        lo, hi = (np.array([g(f.span(a)[k] for f in faces) for a in m[:2]]) for k, g in ((0, min), (1, max)))
        self.add(faces, type="flat_face", side=side, normal=clean(n), size=clean(hi - lo),
                 at=[clean(m.T @ np.array([*(lo + hi) / 2, faces[0].level()]))])

    def end_faces(self):
        """The faces that touch the front and the back of the envelope."""
        for n, side in ((Z, "front"), (-Z, "back")):
            top = self.planes(lambda f: f.normal @ n > 1 - 1e-9 and same(f.level(), self.reach(n)))
            if top:
                self.flat_face(top, side)

    def lone_floors(self):
        """What is left square to the axis without a flat wall beside it, such as the plane round a mould core."""
        for f in self.planes(lambda f: parallel(f.normal, Z)):
            if all(e.bend == "convex" or g.kind == "freeform" or g.id in self.standing for e, g in f.meets("convex", "concave", "tangent")):
                self.flat_face([f], "front" if f.normal[2] > 0 else "back")

    # ---- pockets ----

    def walls_of(self, floor):
        """(walls, roundings between them and the floor, radius of those, True when the walls go all round)."""
        walls, blends, r, closed = [], [], 0.0, True
        for e, g in floor.meets("convex", "concave", "tangent"):
            if g.id in self.holes:
                continue
            if g not in self.left or e.bend == "convex":
                closed = False
            elif e.bend == "concave":
                walls.append(g)
            elif g.kind in ("cylinder", "torus") and not g.outward:
                blends.append(g)
                r = g.radius if g.kind == "cylinder" else g.minor
            else:
                closed = False
        for b in blends:
            walls += [g for _, g in b.meets("tangent") if g is not floor and g not in blends and g in self.left]
        return list(dict.fromkeys(walls)), list(dict.fromkeys(blends)), r, closed

    def closed_pockets(self):
        """A floor with walls all round it, square to it. Keyways and closed slots are pockets with two round ends."""
        for floor in self.planes(lambda f: True):
            if not self.free(floor):
                continue
            walls, blends, floor_r, closed = self.walls_of(floor)
            if not walls or not closed:
                continue
            d = -floor.normal
            m = axes(d)
            feet = [footprint(w, m) for w in walls]
            if not all(feet):
                continue
            loops = chain([f for fs in feet for f in fs])
            above = [(e, g) for w in walls for e, g in w.meets("convex", "concave", "tangent") if g not in walls + blends + [floor]]
            if not all(closed for closed, _ in loops) or any(e.bend == "concave" for e, _ in above):
                continue                                 # open at a side, or something hangs over it
            loops = sorted((ordered(lp) for _, lp in loops), key=area, reverse=True)
            loop, islands = loops[0], loops[1:]
            centre, size, turn = extent(loop)
            at = m.T @ np.array([*centre, floor.level()])
            depth = -(entry(at, d, [g for _, g in above]) or 0.0)
            if depth < TOL:
                continue
            at, top = at - depth * d, floor.level() + depth
            more = {"contour": {"closed": True, "segments": records(loop, m, top)}}
            if islands:
                more["contour"]["islands"] = [records(lp, m, top) for lp in islands]
            if abs(turn) > 1e-6:
                more["info"] = {"turned_by": clean(math.degrees(turn))}
            arcs = [f for f in loop if f.sweep]
            obround = len(loop) == 4 and len(arcs) == 2 and all(same(f.sweep, math.pi) for f in arcs) and not islands
            where = dict(depth=clean(depth), at=[clean(at)], count=1, dir=clean(d))
            if obround:
                on_shaft = self.round and any(g.kind == "cylinder" and g.outward and axis_gap(g, (0, 0, 0), Z) < TOL for _, g in above)
                self.add(walls + blends + [floor], type="keyway" if on_shaft else "slot", closed=True, width=clean(min(size)),
                         length=clean(max(size)), corner_r=clean(corner_r(loop)), floor_r=clean(floor_r), **where, **more)
            else:
                self.add(walls + blends + [floor], type="pocket", closed=True, size=clean(size), corner_r=clean(corner_r(loop)),
                         floor_r=clean(floor_r), **where, **more)

    # ---- the outside of a prismatic part ----

    def outside(self):
        """Walls along Z that a cutter follows round the whole part.

        If the walls that run from front to back close into a loop, that loop is the outline, whatever its shape (and any
        further loop is a pocket right through). If steps interrupt them, the outline is the convex hull seen from the
        front, made by the walls that no part of the solid stands out from."""
        m = axes(-Z)
        upright = [f for f in self.left if footprint(f, m)]
        zs = {f: f.span(Z) for f in upright}
        full = [f for f in upright if same(zs[f][0], self.lo[2]) and same(zs[f][1], self.hi[2])]
        loops = [lp for closed, lp in chain([s for f in full for s in footprint(f, m)]) if closed]
        loops = sorted((ordered(lp) for lp in loops), key=area, reverse=True)
        if loops and all(same(size, box, 1e-3) for size, box in zip(np.ptp(np.vstack([f.points() for f in loops[0]]), 0), (self.hi - self.lo)[:2])):
            self.outline(loops[0], [f.wall for f in loops[0]], self.hi[2], self.hi[2] - self.lo[2])
            for lp in loops[1:]:
                centre, size, _ = extent(lp)
                self.add([f.wall for f in lp], type="pocket", closed=True, through=True, size=clean(size), corner_r=clean(corner_r(lp)),
                         depth=clean(self.hi[2] - self.lo[2]), at=[clean([*centre, self.hi[2]])], count=1, dir=clean(-Z),
                         contour={"closed": True, "segments": records(lp, m, self.hi[2])})
            return
        sides = {}
        for f in upright:
            if f.kind == "plane" and self.reach(f.normal) < f.level() + TOL:
                sides.setdefault((round(math.atan2(*f.normal[1::-1]), 5), 0), []).append(f)
            elif f.kind == "cylinder" and f.outward and self.reach(f.middle) < f.origin @ f.middle + f.radius + TOL:
                sides.setdefault((round(math.atan2(*f.middle[1::-1]), 5), 1), []).append(f)
        order = [sides[k] for k in sorted(sides)]
        n = len(order)
        gaps = [(math.atan2(*b.normal[1::-1]) - math.atan2(*a.normal[1::-1])) % (2 * math.pi) for a, b in
                zip([o[0] for o in order], [o[0] for o in order[1:] + order[:1]]) if a.kind == b.kind == "plane"]
        if n < 3 or any(g > math.pi - 1e-3 for g in gaps):
            return
        corners = []                                     # between each side and the next one
        for a, b in zip(order, order[1:] + order[:1]):
            if a[0].kind == "cylinder":
                corners.append(footprint(a[0], m)[0].b)
            elif b[0].kind == "cylinder":
                corners.append(footprint(b[0], m)[0].a)
            else:
                corners.append(np.linalg.solve(np.array([a[0].normal[:2], b[0].normal[:2]]), [a[0].level(), b[0].level()]))
        loop = []
        for i, o in enumerate(order):
            arc = footprint(o[0], m)[0] if o[0].kind == "cylinder" else None
            loop.append(arc or Foot(corners[i - 1], corners[i], wall=o[0]))
        walls = [f for o in order for f in o]
        top, low = max(zs[f][1] for f in walls), min(zs[f][0] for f in walls)
        self.outline(ordered(loop), walls, top, top - low)

    def outline(self, loop, walls, top, depth):
        centre, size, _ = extent(loop)
        self.add(walls, type="outer_profile", size=clean(size), corner_r=clean(corner_r(loop)), depth=clean(depth),
                 at=[clean([*centre, top])], dir=clean(-Z), contour={"closed": True, "segments": records(loop, axes(-Z), top)})

    def bosses(self):
        """Full round studs standing on a floor along Z. The floor round them is a flat face of its own."""
        for f in [f for f in self.left if f.kind == "cylinder" and f.outward and parallel(f.axis, Z) and f.sweep > 2 * math.pi - 1e-3]:
            foot = [g for _, g in f.meets("concave") if g.kind == "plane" and parallel(g.normal, Z)]
            if len(foot) != 1 or any(e.bend != "convex" for e, g in f.meets("convex", "concave", "tangent") if g is not foot[0]):
                continue
            n = foot[0].normal
            top = f.span(n)[1]
            at = f.origin + (top - f.origin @ n) * n
            m = axes(-n)
            self.standing.add(f.id)
            self.add([f], type="boss", dia=clean(2 * f.radius), depth=clean(top - foot[0].level()), at=[clean(at)], count=1, dir=clean(-n),
                     contour={"closed": True, "segments": records(ordered(footprint(f, m)), m, top)})

    # ---- floors that are open at a side ----

    def floors(self):
        """Slots, T-slots and steps. A floor that faces the front counts first: a step's floor and wall are alike, and
        the tool that comes from the main direction decides which is which. On a round part the larger one is the floor:
        a cut in a shaft that is open at its end is still a cut from the side."""
        spread = lambda f: np.prod([np.ptp(f.span(a)) for a in axes(-f.normal)[:2]])
        rank = lambda f: (-round(spread(f), 3) if self.round else 0, -abs(round(f.normal[2], 6)), -round(f.normal[2], 6),
                          round(-abs(f.normal[0]), 6), tuple(np.round(f.origin, 3)))
        for floor in sorted(self.planes(lambda f: True), key=rank):
            if not self.free(floor):
                continue
            n = floor.normal
            walls, blends, floor_r, _ = self.walls_of(floor)
            walls = [w for w in walls if footprint(w, axes(-n))]
            roofed = lambda w: any(g.kind == "plane" and g.normal @ n < -1 + 1e-9 for _, g in w.meets("concave"))
            corners = [w for w in walls for e, g in w.meets("concave", "tangent") if g in walls and not (e.bend == "tangent" and (w.outward and g.outward))]
            if corners:                                  # walls that turn an inside corner
                if not any(roofed(w) for w in walls):
                    self.open_pocket(floor, walls, blends, floor_r)
                continue
            walls = [w for w in walls if w.kind == "plane"]
            lines = {}                                   # walls in one plane act as one wall
            for w in walls:
                lines.setdefault((*(np.round(w.normal, 5) + 0.0), round(w.level(), 4)), []).append(w)
            lines, alone = list(lines.values()), []
            while lines:                                 # slots first: the floor between two walls is theirs
                a = lines.pop(0)
                facing = [b for b in lines if a[0].normal @ b[0].normal < -1 + 1e-9 and a[0].level() + b[0].level() < -TOL]
                b = max(facing, key=lambda b: b[0].level(), default=None)
                if b:
                    lines.remove(b)
                    self.slot(floor, a, b, blends, floor_r)
                else:
                    alone.append(a)
            for a in alone:
                if not self.round and not any(roofed(w) for w in a):
                    self.step(floor, a, blends, floor_r)

    def top_of(self, walls, n):
        """Highest point of the walls, following roundings that carry them on without an edge."""
        seen = list(walls)
        for w in seen:
            seen += [g for _, g in w.meets("tangent") if g not in seen and (g.kind == "cylinder" and g.outward)]
        top = max(self.cap(w, n) for w in seen)
        if self.round:                                   # the crown of the shaft stands higher than the edges of the cut
            top = max([top] + [g.radius for w in walls for _, g in w.meets("convex")
                               if g.kind == "cylinder" and g.outward and square(n, Z) and axis_gap(g, (0, 0, 0), Z) < TOL])
        return top

    @staticmethod
    def cap(f, n):
        """Extent of a face along n; the crown of a rounding is not on its boundary."""
        crown = f.origin @ n + f.radius if f.kind == "cylinder" and f.outward and f.middle @ n > math.cos(f.sweep / 2) - 1e-9 else -math.inf
        return max(f.span(n)[1], crown)

    def open_pocket(self, floor, walls, blends, floor_r):
        """A floor with walls on some sides that meet in inside corners. The contour is the open run of its walls."""
        n = floor.normal
        m = axes(-n)
        runs = chain([f for w in walls for f in footprint(w, m)])
        if len(runs) != 1 or runs[0][0]:
            return
        run, box = runs[0][1], np.array([floor.span(a) for a in m[:2]])
        box[:, 0] = np.minimum(box[:, 0], np.vstack([f.points() for f in run]).min(0))
        box[:, 1] = np.maximum(box[:, 1], np.vstack([f.points() for f in run]).max(0))
        first = run[0].wall.normal if run[0].wall.kind == "plane" else None
        if first is None:
            return
        t = run[0].b - run[0].a
        if t[0] * (m[1] @ first) - t[1] * (m[0] @ first) < 0:
            run = [f.reverse() for f in run[::-1]]       # the material to remove lies on the left, as in a closed pocket
        top = self.top_of(walls, n)
        self.add(walls + blends + [floor], type="pocket", closed=False, open=True, size=clean(box[:, 1] - box[:, 0]),
                 corner_r=clean(corner_r(run, False)), floor_r=clean(floor_r), depth=clean(top - floor.level()),
                 at=[clean(m.T @ np.array([*box.mean(1), top]))], count=1, dir=clean(-n), contour={"closed": False, "segments": records(run, m, top)})

    def slot(self, floor, a, b, blends, floor_r):
        n = floor.normal
        across, along = a[0].normal, np.cross(n, a[0].normal)
        width = -a[0].level() - b[0].level()
        mid = (a[0].level() - b[0].level()) / 2
        spans = [w.span(along) for w in a + b]
        lo, hi = min(s[0] for s in spans), max(s[1] for s in spans)
        roofs = [[g for w in side for _, g in w.meets("concave") if g is not floor and g in self.left and g.kind == "plane" and g.normal @ n < -1 + 1e-9]
                 for side in (a, b)]
        kind, own, more, wide = "slot", a + b, {"width": clean(width)}, width
        if any(roofs):                                   # the head of a T-slot is wider than its neck
            necks = [[g for r in side for _, g in r.meets("convex") if g in self.left and g.kind == "plane" and parallel(g.normal, across)] for side in roofs]
            if not all(roofs) or not all(necks):
                return
            low = [side[0].level() for side in necks]
            wide = -sum(low)
            sign = necks[0][0].normal @ across
            if sign < 0 or wide > width - TOL:
                return
            mid = (low[0] - low[1]) / 2
            own = own + [f for side in roofs + necks for f in side]
            kind = "t_slot"
            more = {"neck_width": clean(wide), "head_width": clean(width),
                    "info": {"head_height": clean(-roofs[0][0].level() - floor.level())}}
        top = self.top_of(own, n)
        m = axes(-n)
        at = mid * across + (lo + hi) / 2 * along + top * n
        c = [m[:2] @ (at + s * wide / 2 * across + t * (hi - lo) / 2 * along) for s, t in ((-1, -1), (1, 1))]
        loop = ordered(rectangle(c[0][0], c[1][0], c[0][1], c[1][1])) if all(square(x, y) or parallel(x, y) for x in (across, along) for y in m[:2]) else None
        if loop:
            more["contour"] = {"closed": True, "segments": records(loop, m, top)}
        if floor_r:
            more["floor_r"] = clean(floor_r)
        self.add(own + self.touching(blends, own) + [floor], type=kind, open=True, **more, length=clean(hi - lo), depth=clean(top - floor.level()), at=[clean(at)],
                 count=1, dir=clean(-n))

    def touching(self, blends, walls):
        return [b for b in blends if any(g in walls for _, g in b.meets("tangent"))]

    def step(self, floor, wall, blends, floor_r):
        """A wall with nothing opposite: the tool clears everything between it and the outside of the part."""
        n, out = floor.normal, wall[0].normal
        along = np.cross(n, out)
        spans = [w.span(along) for w in wall]
        lo, hi, edge = min(s[0] for s in spans), max(s[1] for s in spans), self.reach(out)
        top, m = self.top_of(wall, n), axes(-n)
        if edge - wall[0].level() < TOL:
            return
        at = (wall[0].level() + edge) / 2 * out + (lo + hi) / 2 * along + top * n
        half = (edge - wall[0].level()) / 2 * abs(m[:2] @ out) + (hi - lo) / 2 * abs(m[:2] @ along)
        foot = [m[:2] @ (wall[0].level() * out + t * along) for t in (lo, hi)]
        if (foot[1] - foot[0])[0] * (m[1] @ out) - (foot[1] - foot[0])[1] * (m[0] @ out) < 0:
            foot.reverse()                               # the material to remove lies on the left, as in a pocket
        more = {"floor_r": clean(floor_r)} if floor_r else {}
        self.add(wall + self.touching(blends, wall) + [floor], type="step", open=True, size=clean(2 * half), depth=clean(top - floor.level()),
                 at=[clean(at)], count=1, dir=clean(-n), contour={"closed": False, "segments": records([Foot(*foot)], m, top)}, **more)

    def roundings(self):
        """Convex roundings that end smoothly in their neighbours. Small ones break an edge: one fillet, however many
        edges it follows. A large one across the main axis is an outside contour, such as the top of an ear."""
        small = lambda f: f.outward and (f.kind == "cylinder" and f.radius < SMALL and f.sweep < math.pi / 2 + 1e-3 or
                                         f.kind == "torus" and f.minor < SMALL or f.kind == "sphere" and f.radius < SMALL)
        todo = [f for f in self.left if small(f) and f.meets("tangent")]
        size = lambda f: f.minor if f.kind == "torus" else f.radius
        while todo:
            patch = [todo.pop(0)]
            for f in patch:
                for g in dict.fromkeys(g for _, g in f.meets("tangent")):
                    if g in todo and same(size(f), size(g)):
                        todo.remove(g)
                        patch.append(g)
            self.add(patch, type="fillet", corner_r=clean(size(patch[0])), count=1)
        for f in [f for f in self.left if f.kind == "cylinder" and f.outward and f.sweep < 2 * math.pi - 1e-3]:
            if len({g.id for _, g in f.meets("tangent")}) < 2:
                continue
            d = drill_direction(f.axis)
            m = axes(d)
            low, top = f.span(-d)
            c = f.origin - (f.origin @ d + top) * d
            self.add([f], type="outer_profile", corner_r=clean(f.radius), depth=clean(top - low), at=[clean(c)], count=1, dir=clean(d),
                     contour={"closed": False, "segments": records(footprint(f, m), m, top)})

    # ---- faces of their own ----

    def flats(self):
        """Planes along the axis of a round part, cut into a turned surface: a single flat, or a square or hexagon."""
        cuts = {}
        for f in self.planes(lambda f: square(f.normal, Z)):
            sides = f.meets("convex", "concave", "tangent")
            shaft = [g for _, g in sides if g.kind == "cylinder" and g.outward and axis_gap(g, (0, 0, 0), Z) < TOL]
            ends = [g for e, g in sides if e.bend == "concave"]
            if f.level() < TOL or not shaft or any(g not in self.left or not parallel(g.normal, Z) for g in ends if g.kind == "plane") \
                    or any(g.kind != "plane" for g in ends):
                continue
            lo, hi = f.span(Z)
            r = max(g.radius for g in shaft)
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
        """Planes neither along nor across Z that stand clear on all sides. A narrow one only breaks an edge."""
        for f in self.planes(lambda f: not parallel(f.normal, Z) and not square(f.normal, Z)):
            if any(e.bend != "convex" for e in f.edges):
                continue
            m = axes(-f.normal)
            box = np.array([f.span(a) for a in m[:2]])
            size, at = box[:, 1] - box[:, 0], m.T @ np.array([*box.mean(1), f.level()])
            strip = min(size) < SMALL and not any(g.id in self.holes for _, g in f.meets("convex"))
            self.add([f], type="chamfer" if strip else "angled_face", angle=clean(math.degrees(math.acos(min(1.0, abs(f.normal[2]))))),
                     normal=clean(f.normal), size=clean(size), at=[clean(at)], count=1, dir=clean(-f.normal), **({"width": clean(min(size))} if strip else {}))

    def freeform(self):
        """Freeform faces that touch each other are one surface. It is named, not described: the solid itself is the data."""
        todo = [f for f in self.left if f.kind == "freeform"]
        while todo:
            patch = [todo.pop(0)]
            for f in patch:
                for _, g in f.meets("tangent", "convex", "concave"):
                    if g in todo:
                        todo.remove(g)
                        patch.append(g)
            up = np.vstack([f.normals for f in patch])[:, 2]
            d = -Z if up.min() > -1e-3 else Z if up.max() < 1e-3 else None
            spans = [f.span(Z) for f in patch]
            self.add(patch, type="freeform_surface", z=[clean(max(s[1] for s in spans)), clean(min(s[0] for s in spans))], count=1,
                     **({} if d is None else {"dir": clean(d)}))

    # ---- equal features ----

    def group(self):
        """Equal features at one height are one entry. `contour` belongs to at[0]; info.contours has one for every `at`.

        Steps and rounded ears count as equal when mirrored; closed contours must be the same shape in the same pose."""
        out, seen = [], {}
        for f in self.made:
            path = f.get("contour")
            if path and "count" in f:
                near = lambda p: tuple(np.round(np.subtract(p, f["at"][0]), 3) + 0.0)
                shape = [(near(s["from"]), near(s["to"])) for s in path["segments"]] if path["closed"] or f["type"] == "pocket" else None
                level = None if f["type"] == "outer_profile" else round(float(np.dot(f["at"][0], f["dir"])), 3)
                key = repr((f["type"], [np.round(f.get(k, 0), 3) + 0.0 for k in ("size", "width", "length", "corner_r", "floor_r", "depth", "dir")],
                            level, shape, len(path.get("islands", []))))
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
