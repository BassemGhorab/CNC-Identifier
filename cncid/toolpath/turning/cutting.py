"""One turning operation: its tool, the stock as it is now, and the moves that are written.

Everything is in the setup frame with x = radius outside and x = -radius inside a bore, so that boring is outside turning
seen in a mirror: the tool always has its tip at (-1, -1), feeds to -Z and retracts
to (+1, +1), or steeper if the insert is so slim that its back edge would touch there. A left-hand tool, which feeds to +Z,
is the same again with z mirrored: then the chuck is behind the tool and the free end in front of it."""
import math

import shapely
from shapely import affinity

from .geometry import (Seg, above, at, below, chords, cut, envelope, heading, height, length, material, meet, merge, mirror,
                       offset, one_way, points, reachable, shift, split_valleys, stand_off, straight_after_peak, upright, where)

SAFE = 3.0              # home position beyond the raw stock, in x and z
FRONT = 1.5             # approach in front of the current stock
SKIM = 0.3              # left on cylinders by the roughing passes for the pass along the contour
OUT = 1 + 1j
RUB = 0.02              # the holder of a grooving insert is this much wider on both sides, so that it never rubs
SPARE = 0.1             # left by the plunges into a groove for the cuts along its walls and floor


class Cut:
    def __init__(self, op, assignment, tool, job, stock):
        self.op, self.a, self.tool, self.job = op, assignment, tool, job
        self.inside = op["type"].startswith("id_")
        self.sign = -1 if self.inside else 1
        self.nose = tool.get("nose_r", 0)
        tip = tuple(tool.get("tip", (-self.sign, -1)))
        self.hand = -1 if tip == (-1, 1) and not self.inside and tool["kind"] == "turn_od" else 1
        if tip != (-self.sign, -self.hand):
            raise ValueError(f"operation {op['id']}: a {tool['kind']} tool with tip {list(tip)} is not supported here")
        setup = next(s for s in job["plan"]["setups"] if s["id"] == op["setup"])
        self.k, self.z0 = (self.hand * v for v in z_map(setup))
        self.stock = affinity.affine_transform(stock, [self.sign, 0, 0, self.k, 0, self.z0])
        raw = affinity.affine_transform(raw_stock(job["plan"]["stock"]), [1, 0, 0, self.k, 0, self.z0]).bounds
        self.home = complex(self.sign * (raw[2] + SAFE), raw[3] + SAFE if self.hand > 0 else raw[1] - SAFE)
        self.start, self.end = sorted((self.z(z) for z in op["z_range"]), reverse=True) if "z_range" in op else (None, None)
        hold = max(self.z(z) for z in setup["holding"]["z"])
        self.back_off = 0.4 if self.inside else 1.0
        # 45 degrees back, but always between the two edges of the insert: there it moves in what it has already cut
        back = min(135, tool.get("lead_angle", 95) + tool.get("insert_angle", 80) - 2)
        self.out = 1 - 1j / math.tan(math.radians(back))
        self.body, self.behind, self.bars = self._shapes()
        self.ceiling = math.inf
        if self.hand > 0:
            hold -= min(0, self.behind.bounds[1])           # a neutral insert leans ahead of its tip
            self.floor = max(hold, min(hold + 1, math.inf if self.end is None else self.end))
        else:                                               # what trails behind the tip must stay clear of the grip
            self.floor, hold = -math.inf, -math.inf
            self.ceiling = min(self.z(z) for z in setup["holding"]["z"]) - self.behind.bounds[3] - self.back_off * self.out.imag
        self.hole = 0
        if self.inside:
            self._milled_above()
            self._find_hole()
        self.moves, self.pos, self.left = [], None, []      # left: what the operation should cut and cannot
        if self.end is not None and hold > self.end + 1e-3:
            self.left.append(f"it stops {hold - self.end:.2f} mm before the end of its range, where the insert would enter the grip")
        if self.start is not None and self.start > self.ceiling + 1e-3:
            self.left.append(f"it begins {self.start - self.ceiling:.2f} mm after the start of its range, where the holder would enter the grip")
        self.go(self.home)

    def z(self, part_z):
        return self.k * part_z + self.z0

    def place(self, p):
        return f"x {abs(p.real):.2f} z {self.hand * p.imag:.2f}"

    def _shapes(self):
        """Around the programmed point (0, 0): the insert, what else stands behind it, and the parts of a boring bar."""
        n, centre, tool = self.nose, self.nose * OUT, self.tool
        if tool["kind"].startswith("groove"):
            w, far = tool["width"], tool.get("max_depth") or 2 * tool["width"]
            pts = [centre, centre + 1j * (w - 2 * n), far + 1j * (w - n), far + 1j * n]
            behind = shapely.box(far, -RUB, far + 20, w + RUB)
        else:
            edge, lead = tool.get("edge_len", 10), math.radians(tool.get("lead_angle", 95))
            back = lead + math.radians(tool.get("insert_angle", 80))
            e1, e2 = (edge * complex(math.sin(w), -math.cos(w)) for w in (lead, back))
            pts = [centre, centre + e1, centre + e1 + e2, centre + e2]
            behind = _hull([centre, centre + 2.5 * e1, centre + 2.5 * e2]).buffer(n)
        bars = []
        if self.inside and "min_bore" in tool:              # the middle of the bar is min_bore / 2 away from the tip
            off, r, reach = tool["min_bore"] / 2, tool.get("shank_dia", 0) / 2, tool.get("info", {}).get("reach", 40)
            stick = tool.get("stickout", reach)
            head = tool["kind"] != "turn_id" or r >= off    # a head that fits into min_bore, on a thicker shank
            near, far = (tool.get("max_depth", 1), 2 * off - 0.1) if head else (max(off - r, 0.1), off + r)
            bars = [shapely.box(near, 1, far, min(reach, stick) if head else stick), shapely.box(off - r - 8, stick, off + r + 8, stick + 40)]
            if head and stick > reach:
                bars.append(shapely.box(off - r, reach, off + r, stick))
        return _hull(pts).buffer(n), behind, bars

    def _milled_above(self):
        """A bore that begins below the end face opens into something that was milled before, as deep as its mouth.

        What stands farther out than 3 mm from the mouth is not known, and counts as still there."""
        mouth = self.profile()[0].b
        plan, own = self.job["plan"]["operations"], self.op
        before = [o for o in plan[:next((i for i, o in enumerate(plan) if o["id"] == own["id"]), 0)] if o["setup"] == own["setup"]]
        if mouth.imag < -0.01 and any(o["mode"] == "mill" and o["plane"]["B"] == 0 and o.get("bottom", 0) < mouth.imag + 0.01
                                      and o["type"].split("_")[0] in ("area", "pocket") for o in before):
            self.stock = self.stock.difference(shapely.box(mouth.real - 3, mouth.imag, 1, 1e4))

    def _find_hole(self):
        """How far the bar can go: the tip stays above material that is in the way of the bar and not of the insert."""
        self.hole = max(self.tool.get("min_bore", 1) / 2 - 0.02, 0.5)
        core = self.stock.intersection(shapely.box(-self.hole, -1e4, 1, 1e4))
        block = core.bounds[3] - 1e-6 if core.area > 1e-3 else -math.inf
        if block > self.start - 0.05:
            raise ValueError(f"operation {self.op['id']}: boring needs a hole of {2 * self.hole:.1f} mm to start from")
        wall = self.stock_box(max(self.end, block), self.start)
        if block > self.end and (wall and -wall[2] > 0.9 * self.tool.get("edge_len", 0)):
            self.floor = max(self.floor, block)             # else the first pass clears the bottom right across
        else:
            self.floor = max(self.floor, min(block, self.end))
        if "stickout" in self.tool:                         # its holder stays in front of the part, if the range allows it
            self.floor = max(self.floor, min(self.end, self.stock.bounds[3] - self.tool["stickout"] + 0.2))

    # ---- moves

    @staticmethod
    def _swept(shape, pts):
        placed = [affinity.translate(shape, p.real, p.imag) for p in pts]
        return shapely.union_all([shapely.union(a, b).convex_hull for a, b in zip(placed, placed[1:])] or placed)

    def _write(self, rec, p, **more):
        out = [round(self.sign * p.real, 4) + 0.0, 0, round(self.hand * p.imag, 4) + 0.0]
        if self.moves and self.moves[-1]["p"] == out:
            return
        self.moves.append({"rec": rec, "p": out, **more})

    def clear(self, *pts):
        if any(self._swept(s, pts).intersection(self.stock).area > 1e-3 for s in (self.body, self.behind)):
            return False
        return not self._bar_hits(pts)

    def _bar_hits(self, pts):
        if not self.bars:
            return False
        both = shapely.union(self.stock, affinity.scale(self.stock, -1, 1, origin=(0, 0)))
        return any(self._swept(bar, pts).intersection(both).area > 1e-3 for bar in self.bars)

    def go(self, p):
        """Rapid to p, parallel to the axes and through air only; if the last bit is in material it is fed."""
        if self.pos is not None and abs(p - self.pos) > 1e-6:
            q, lane = self.pos, self.home
            routes = [[complex(q.real, p.imag)], [complex(p.real, q.imag)],
                      [complex(q.real, lane.imag), complex(p.real, lane.imag)]]
            if not self.inside:
                routes.insert(2, [complex(lane.real, q.imag), complex(lane.real, p.imag)])
            free = [r for r in routes if self.clear(q, *r)]
            route = next((r for r in free if self.clear(r[-1], p)), None)
            if not free:
                self._stuck(q)
            for r in route or free[-1]:
                self._write("rapid", r)
            if route is None:
                self.pos = free[-1][-1]
                return self.line(p)
        self._write("rapid", p)
        self.pos = p

    def _stuck(self, q):
        """Say what has no room at q."""
        where_ = f"operation {self.op['id']}: at {self.place(q)} "
        bars, self.bars = self.bars, []
        if bars and self.clear(q):
            raise ValueError(where_ + f"the boring bar does not fit between the walls of the bore: it needs {self.tool['min_bore']:g} mm, "
                             "and more where its tip is away from the wall")
        raise ValueError(where_ + "the insert or its holder has no free way out through the stock that is left")

    def line(self, p, f=None):
        self.feed(Seg(self.pos, p), f)

    def feed(self, s, f=None):
        f = f or self.a["feed"]
        if abs(s.b - s.a) < 5e-5:
            return
        n = 1
        if s.turn and abs(s.a - s.c) > 1e-3 and abs(s.b - s.a) > 5e-3:         # shorter arcs mean nothing to a control
            n = chords(s)
            centre = [round(self.sign * s.c.real, 4) + 0.0, 0, round(self.hand * s.c.imag, 4) + 0.0]
            # seen from +Y the (radius, z) drawing is mirrored, hence ccw there is clockwise in the drawing
            self._write("arc", s.b, f=f, centre=centre, axis="y", ccw=s.turn * self.sign * self.hand < 0)
        else:
            self._write("line", s.b, f=f)
        way = [at(s, i / n) for i in range(n + 1)]
        self.stock = self.stock.difference(self._swept(self.body, way))
        if not self._swept(self.behind, way).intersection(self.stock).buffer(-0.01).is_empty:
            raise ValueError(f"operation {self.op['id']}: at {self.place(s.b)} the stock is higher than the insert "
                             "reaches, and its holder would run into it; it has to be roughed first")
        if self._bar_hits(way):
            raise ValueError(f"operation {self.op['id']}: at {self.place(s.b)} the boring bar or its holder "
                             f"would run into the part; it sticks out {self.tool.get('stickout', 0):g} mm")
        self.pos = s.b

    def stock_box(self, z0, z1, x0=-1e4):
        """Bounds of the stock between two heights and outside x0, or None; without a core that is too thin to bore."""
        # a floor or shoulder just at z0 or z1 does not count
        part = self.stock.intersection(shapely.box(x0, z0 + 1e-3, -self.hole if self.inside else 1e4, max(z0 + 2e-3, z1 - 1e-3)))
        return part.bounds if part.area > 1e-3 else None

    # ---- the contour to follow

    def profile(self):
        """The finished profile of this side, front to back, in this frame. Tags are feature ids, or 'face'."""
        chain = []
        for s in self.job["features"].get("turned_profile", {}).get("inner" if self.inside else "outer", []):
            a, b = (complex(self.sign * r, self.z(z)) for r, z in (s["from"], s["to"]))
            c = complex(self.sign * s["centre"][0], self.z(s["centre"][1])) if s["kind"] == "arc" else None
            turn = self.sign * (-1 if s["ccw"] else 1) if c is not None else 0      # turning the part over keeps it
            chain.append(Seg(a, b, c, turn, s.get("feature")) if self.k > 0 else Seg(b, a, c, turn, s.get("feature")))
        if not chain:
            raise ValueError(f"operation {self.op['id']}: there is no turned profile on this side")
        chain = chain if self.k > 0 else chain[::-1]
        for i in range(len(chain) - 1, 0, -1):              # two blind bores: the bar cannot pass the web between them
            if abs(chain[i].a - chain[i - 1].b) > 1e-3:
                chain.insert(i, Seg(chain[i - 1].b, chain[i].a))
        if self.inside:
            chain.insert(0, Seg(chain[0].a - 100, chain[0].a))
            if chain[-1].b.real < -1e-6:
                chain.append(Seg(chain[-1].b, chain[-1].b - 100))
        front = chain[0].a.imag
        for i, s in enumerate(chain):
            if s.turn or abs(s.a.imag - front) + abs(s.b.imag - front) > 1e-6:
                break
            chain[i] = s._replace(tag="face")
        return one_way(chain)

    def grooves(self, chain):
        """[(feature, first index, last index)] of the grooves on this side."""
        out = []
        for f in self.job["features"]["features"]:
            if f["type"] == ("id_groove" if self.inside else "od_groove"):
                lo, hi = sorted(self.z(z) for z in f["z"])
                own = [i for i, s in enumerate(chain) if s.tag == f["id"]] or [
                    i for i, s in enumerate(chain) if min(s.a.imag, s.b.imag) > lo - 1e-3 and max(s.a.imag, s.b.imag) < hi + 1e-3]
                if own:
                    out.append((f, own[0], own[-1]))
        return sorted(out, key=lambda g: g[1])

    def without_grooves(self, chain, keep=(), fall="gap"):
        """The grooves bridged, a groove inside another one first; those to keep stay, and so does what is around them.

        A bridge is level from the lower rim to the opposite wall and follows that wall up. If the groove ends lower
        than it begins, all of it gets the tag `fall` (None: that of the parent); a gap is left to without_recesses."""
        keep, done = set(keep), set()
        while True:
            found = [g for g in self.grooves(chain) if g[0]["id"] not in done]
            kept = [(i, j) for f, i, j in found if f["id"] in keep]
            found = [g for g in found if g[0]["id"] not in keep and not any(g[1] <= i and j <= g[2] for i, j in kept)]
            if not found:
                return chain
            f, i, j = min(found, key=lambda g: g[2] - g[1])
            done.add(f["id"])
            parent = f.get("parent")
            while i < j and chain[i].b.real > chain[i].a.real + 1e-6:       # a rim that swells first stays as it is
                chain[i] = chain[i]._replace(tag=parent)
                i += 1
            while i < j and chain[j].b.real < chain[j].a.real - 1e-6:
                chain[j] = chain[j]._replace(tag=parent)
                j -= 1
            p, q, own = chain[i].a, chain[j].b, chain[i:j + 1]
            falls = p.real > q.real + 1e-6
            low, way = (q, 1j) if falls else (p, -1j)
            hits = [(abs(h - low), k, h) for k, s in enumerate(own) for h in meet(Seg(low, low + 1000 * way), s) if abs(h - low) > 1e-5]
            if hits:
                _, k, h = min(hits, key=lambda x: x[:2])
                wall = [*own[:k], own[k]._replace(b=h)] if falls else [own[k]._replace(a=h), *own[k + 1:]]
            else:
                h = complex(low.real, (p if falls else q).imag)
                wall = [Seg(p, h) if falls else Seg(h, q)]
            tag, level = (fall or parent) if falls else parent, Seg(h, q) if falls else Seg(p, h)
            chain[i:j + 1] = [s._replace(tag=tag) for s in ([*wall, level] if falls else [level, *wall]) if abs(s.b - s.a) > 1e-6]

    def without_recesses(self, chain):
        """Level lines over every fall of the profile that belongs to a feature of another operation."""
        out, own = [], {None, "face", *self.op["features"]}
        while chain:
            s, *chain = chain
            if s.tag in own or s.b.real > s.a.real - 1e-6 or s.b.imag > self.start - 1e-3:       # or in front of the range
                out.append(s)
                continue
            n = next((i for i, t in enumerate(chain) if t.tag in own), len(chain))
            level, end = Seg(s.a, s.a - 1000j), (chain[n - 1] if n else s).b
            # the shoulder behind the recess may belong to this operation
            hit = next(((i, q) for i, t in enumerate(chain[:n + 1]) for q in meet(level, t) if abs(q - s.a) > 1e-5), None)
            n = max(n, hit[0] + 1 if hit else 0)
            run, chain = chain[:n], chain[n:]
            corner = hit[1] if hit else complex(s.a.real, end.imag)
            rest = [run[hit[0]]._replace(a=corner), *run[hit[0] + 1:]] if hit else [Seg(corner, end)]
            chain = [t for t in rest if abs(t.b - t.a) > 1e-5] + chain
            if abs(corner - s.a) > 1e-6:
                out.append(Seg(s.a, corner))
        return out

    def over_the_hole(self, chain):
        """A bore's floor ends at a hole that is there already, and the path goes on along its wall; without one, at the axis.
        What comes after the axis is a bore from the other end. A closed floor of another operation that is bare already,
        from the axis to within the nose of the wall, is left alone: the path ends at the foot of the wall."""
        i = next((i for i, s in enumerate(chain) if abs(s.b.real) + abs(s.a.imag - s.b.imag) < 1e-6), None)
        if not self.inside or i is None:
            return chain
        s, chain = chain[i], chain[:i + 1]
        under = self.stock.intersection(shapely.box(-1e4, s.a.imag - 0.1, 1, s.a.imag - 0.05))
        x = max(s.a.real, under.bounds[2]) if under.area else s.a.real
        if x < -0.5:
            edge = complex(x, s.a.imag)
            chain[-1:] = [s._replace(b=edge)] * (abs(edge - s.a) > 1e-3) + [Seg(edge, edge - 1000j)]
        elif i and s.tag not in self.op["features"] and s.a.real + self.nose < 0:
            z = s.a.imag
            if self.stock.intersection(shapely.box(s.a.real + self.nose, z + 1e-3, 0, z + 0.1)).area < 1e-3:
                self.floor = max(self.floor, z + self.op.get("leave", {}).get("z", 0))
                chain[-1] = Seg(s.a, s.a - 1000j)
        return chain

    def rolled(self, chain):
        """The path of the nose centre; what it has to leave out is reported."""
        lost = []
        path = offset(chain, self.nose, lost)
        self.left += [f"the profile from {self.place(a)} to {self.place(b)} is not followed exactly, "
                      "material may be left standing there" for a, b in lost]
        return path

    def contour(self, leave, beyond):
        """Path of the programmed point along the profile (+ leave), over the grooves, and `beyond` past the range."""
        chain = self.over_the_hole(self.profile())
        self.open = self.hand > 0 and self.start >= chain[0].a.imag - 0.01          # begins at the free end
        mine = self.op["features"]
        chain = self.without_recesses(straight_after_peak(self.without_grooves(chain, keep=mine), mine))
        chain, first = shift(chain, leave), self.start + 0.5
        if not self.open:
            chain_x, top = height(chain, self.start), self.stock_box(self.start, self.start + 2)
            if top and top[2] > chain_x + 1:                                        # raw stock in front: ramp down into it
                rest, x = below(chain, self.start), top[2]
                pts = [complex(x, self.start + 50), complex(x, self.start), rest[0].a]
                chain, first = [Seg(a, b) for a, b in zip(pts, pts[1:])] + rest, self.start + 2
        chain = reachable(chain, self.tool.get("lead_angle", 95), self.tool.get("insert_angle", 80), self.end)
        path = shift(self.rolled(chain), -self.nose * OUT)
        if self.open:
            wanted = {f["type"] for f in self.job["features"]["features"] if f["id"] in self.op["features"]}
            skip = {"ray"} if "face" in wanted else {"ray", "face"}
            path = path[next((i for i, s in enumerate(path) if s.tag not in skip), len(path)):]
        else:
            path = below(path, min(first, self.ceiling))
        path = above(path, max(self.end - beyond, self.floor))
        if not path:
            raise ValueError(f"operation {self.op['id']}: nothing of the profile lies in z_range {self.op['z_range']}")
        return merge(path)

    def follow(self, path):
        """Along the path, with a tangential lead-in at the free end or a 45 degree one elsewhere."""
        p, t = path[0].a, heading(path[0], 0)
        if self.open:
            near = self.stock_box(-1e4, 1e4, p.real - 3 if self.inside else -1e4)
            top = max(near[3] if near else p.imag, p.imag) + FRONT
            q = p - t * (min(3, (top - p.imag) / -t.imag) if t.imag < -0.3 else 2)
            self.go(complex(q.real, max(top, q.imag)))
            self.line(q)
        else:
            # farther out if the stock is still high there; a left-hand tool comes in radially, as the chuck is behind it
            more = self.out if self.hand > 0 else 1
            ways = [p + self.back_off * self.out + i / 2 * more for i in range(200)]
            self.go(next((q for q in ways if self.clear(q)), ways[0]))
        self.line(p)
        for s in path:
            self.feed(s)
        self.line(self.pos + self.back_off * self.out)

    # ---- the operations

    def face_turn(self):
        """From outside the stock to just past the centre, or to just inside the bore."""
        x1, top = self.stock.bounds[2:]
        goal = max(self.end + self.op.get("leave", {}).get("z", 0), self.floor)
        cut_away = self.stock_box(goal, top + 1)
        x = -self.nose + max(0, cut_away[0] - 0.5 if cut_away and cut_away[0] > 0.01 else 0)
        depth = max(0, top - goal)
        n = max(1, math.ceil(depth / self.a.get("depth_of_cut", 1) - 1e-3))
        for i in range(n - 1, -1, -1):
            z = goal + i * depth / n
            self.go(complex(x1 + FRONT, z))
            self.line(complex(x, z))
            self.line(complex(x, z + 1))

    def rough(self):
        leave = self.op.get("leave", {})
        path, deep = self.contour(complex(leave.get("x", 0), leave.get("z", 0)), 2.0), self.a.get("depth_of_cut", 1)
        whole, path = path, one_way(path)
        front = max(self.stock.bounds[3], path[0].a.imag) if self.open else path[0].a.imag
        box = self.stock_box(path[-1].b.imag, front)
        if box:
            upper = box[2]
            for x in self.levels(path, box[2], deep):
                for entry, stop in self.free_runs(path, x, upper):
                    self.rough_pass(x, entry, stop, front)
                upper = x
        self.follow(whole)

    def levels(self, path, top, deep):
        """x of the passes: just above every cylinder, and evenly between them. The last bit is for follow()."""
        flat = {s.a.real + SKIM for s in path if not s.turn and abs(s.a.real - s.b.real) < 1e-6 and length(s) > 0.5}
        out, x = [], top
        for goal in sorted(flat, reverse=True):
            if x - goal > deep / 4:
                n = math.ceil((x - goal) / deep - 1e-6)
                out += [x + (goal - x) * (i + 1) / n for i in range(n)]
                x = goal
        low = min(min(s.a.real, s.b.real) for s in path)
        n = math.ceil((x - low) / deep - 1e-6)
        return out + [x + (low - x) * (i + 1) / n for i in range(n - 1)]

    def free_runs(self, path, x, upper):
        """[(way in, z of the end)] where the level x is outside the path. The way in goes down along the path from the
        level above; it is None for a run that starts in front of the part."""
        level, runs, first = Seg(complex(x, 1e4), complex(x, -1e4)), [], complex(x, path[0].a.imag)
        free, entry = path[0].a.real < x, None if self.open else [Seg(first, first)]
        for i, s in enumerate(path):
            ends = sorted({0, 1, *(min(1, max(0, where(s, p))) for p in meet(s, level))})
            for u, v in zip(ends, ends[1:]):
                under = at(s, (u + v) / 2).real < x
                if under and not free:
                    entry = self.way_in(path[:i] + ([cut(s, 0, u)] if u else []), at(s, u), upper)
                elif free and not under:
                    runs.append((entry, at(s, u).imag))
                free = under
        return runs + [(entry, path[-1].b.imag)] if free else runs

    def way_in(self, path, p, upper):
        way = [Seg(p, p)]
        for s in reversed(path):
            if s.a.real <= s.b.real or way[0].a.real > upper - 1e-6:
                break
            hit = meet(s, Seg(complex(upper, 1e4), complex(upper, -1e4)))
            way.insert(0, cut(s, where(s, hit[0]), 1) if hit else s)
        return way

    def rough_pass(self, x, entry, stop, front):
        box = self.stock_box(stop, entry[0].a.imag if entry else front + 1, x)
        if not box:
            return
        if entry:
            self.go(entry[0].a + self.back_off * self.out)
            self.line(entry[0].a)
            for s in entry:
                self.feed(s)
        else:
            self.go(complex(x, box[3] + FRONT))
        self.line(complex(x, max(stop, box[1] - 1)))
        self.line(self.pos + self.back_off * self.out)

    def finish(self):
        leave = self.op.get("leave", {})
        path, most = self.contour(complex(leave.get("x", 0), leave.get("z", 0)), self.nose + 0.5), self.tool.get("edge_len", 10) / 2
        before = self.stock
        self.follow(path)
        if not before.difference(self.stock).buffer(-most / 2).is_empty:
            raise ValueError(f"operation {self.op['id']}: more than {most:g} mm is left for finishing; it has to be roughed first")

    def groove(self):
        """Every groove or recess of the operation: neighbouring features, such as a groove and its rims, are cut as one."""
        mine = self.op["features"]
        chain = self.without_grooves(self.profile(), keep=mine, fall=None)
        own = {k for f, i, j in self.grooves(chain) if f["id"] in mine for k in range(i, j + 1)}
        own |= {k for k, s in enumerate(chain) if s.tag in mine}
        runs = [(k, next(j for j in range(k, len(chain)) if j + 1 not in own)) for k in sorted(own) if k - 1 not in own]
        if not runs:
            raise ValueError(f"operation {self.op['id']}: the profile has no groove for {', '.join(mine)}")
        for i, j in runs:
            self.one_groove(chain[i:j + 1], chain[max(0, i - 4):i], chain[j + 1:j + 5])

    def one_groove(self, own, before, after):
        """Plunges side by side, the deepest first, then down each wall and along the floor to the middle."""
        width, plunge = self.tool["width"], self.a.get("plunge_feed", self.a["feed"])
        # a floor that goes on beside the groove, or a face in front of it: the holder must not rub there
        deep, beside = min(p.real for p in points(own)), material([*before, *own, *after])
        true, spare = beside, own[0].a.imag - own[-1].b.imag - width
        if spare > 1.5 * RUB and affinity.translate(self.behind, deep, own[-1].b.imag).intersection(beside).area > 1e-3:
            own, after = stand_off(own, after, 1.5 * RUB)
        if spare > 3 * RUB and affinity.translate(self.behind, deep, own[0].a.imag - width).intersection(beside).area > 1e-3:
            own, before = (mirror(c) for c in stand_off(mirror(own), mirror(before), 1.5 * RUB))
        high, low, name = own[0].a.imag, own[-1].b.imag, own[0].tag or self.op["features"][0]
        room = high - low - width
        if room < -1e-3:
            raise ValueError(f"operation {self.op['id']}: insert {width} is wider than groove {name}")
        if low < self.floor:
            raise ValueError(f"operation {self.op['id']}: groove {name} is in the holding zone or below the hole")
        # the path of each corner of the insert, both given for the programmed corner
        around = [*before, *(s._replace(tag=own) for s in upright(own)), *after]
        ring, solid = self.rolled(around), material(around)
        back, front = shift(ring, -self.nose * OUT), shift(ring, -self.nose - 1j * (width - self.nose))

        def depth(z):
            """Smallest x at which the insert fits at z."""
            under = solid.intersection(shapely.box(-1e4, z + self.nose + 1e-5, 1e4, z + width - self.nose - 1e-5))
            return max(height(back, z + 1e-5), height(front, z - 1e-5), under.bounds[2] if under.area else -math.inf)

        def fits(p):
            """Nothing but the path's own surface is cut at p, to 1e-4 sideways: on a steep wall the height alone says little."""
            return min(depth(p.imag + d) for d in (-1e-4, 0, 1e-4)) - p.real < 2e-3

        def walls(path, corner):
            """Without the neighbours and the turn round the last edge, given as the centre of that turn."""
            return [s for s in path if s.tag is own and not (s.turn < 0 and abs(s.c - corner) < 1e-6)]

        valleys = []
        if room > 0.02:
            shape = envelope(walls(front, own[-1].b - self.nose - 1j * (width - self.nose)), walls(back, own[-1].b - self.nose * OUT), fits)
            valleys = split_valleys(shape, 0.05)
        bottoms = [min((v[0] or v[1])[-1].b, (v[1] or v[0])[-1].b, key=lambda p: p.real) for v in valleys]
        middle = min(bottoms, key=lambda p: round(p.real, 3)).imag if bottoms else low + room / 2
        spare = min(SPARE, room / 2) if room > 0.02 else 0
        square = all(not s.turn and min(abs((s.b - s.a).real), abs((s.b - s.a).imag)) < 1e-6 for s in own)
        steps = math.ceil((room - 2 * spare) / ((0.75 if square else 0.5) * width) - 1e-6) if spare else 0
        places = [low + spare + (room - 2 * spare) * n / steps for n in range(steps + 1)] if steps else [low + room / 2]
        if not square:
            places += [p.imag for p in bottoms]
        surface = max(own[0].a.real, own[-1].b.real, (self.stock_box(low, high) or [-math.inf] * 3)[2])
        top = round(surface, 2) + self.back_off
        for z in sorted(places, key=lambda z: (round(depth(z), 1), abs(z - middle))):
            goal, here = depth(z) + spare, self.stock_box(z, z + width)
            if not here or here[2] < goal + 0.01:
                continue
            here = round(here[2], 2)
            pecks = max(1, math.ceil((here - goal) / self.a.get("depth_of_cut", width) - 1e-2))
            self.go(complex(top, z))
            for m in range(1, pecks + 1):
                x = goal + (here - goal) * (1 - m / pecks)
                self.line(complex(x, z), plunge)
                if m < pecks:
                    self.line(complex(x + 0.2, z), plunge)                          # break the chip
            self.line(complex(top, z), plunge)
        for path in (p for valley in valleys for p in valley if p):
            self.go(complex(top, path[0].a.imag))
            for s in [Seg(self.pos, path[0].a), *path]:
                self.feed(s)
            self.line(self.pos + 0.2)
            self.go(complex(top, self.pos.imag))
        # the nose leaves its radius in sharp corners, as any insert does; anything else that is left is reported
        round_nose = true.buffer(self.nose, quad_segs=64).buffer(0.02 - self.nose, quad_segs=64)
        shape, rims = points(own), min(own[0].a.real, own[-1].b.real)
        floor, zs = min(p.real for p in shape), [p.imag for p in shape]
        inside = shapely.union(shapely.box(floor, low, 1e4, high), shapely.box(floor, min(zs), rims, max(zs)))      # with undercuts
        rest = self.stock.intersection(inside).difference(round_nose)
        if rest.area > 1e-3:
            far = max(true.distance(shapely.Point(q)) for q in shapely.get_coordinates(rest.segmentize(0.2)))
            self.left.append(f"up to {far:.2f} mm stays in groove {name}, where an insert {width:g} mm wide with nose radius "
                             f"{self.nose:g} mm cannot reach")


def gouge(before, after, profile):
    """Where the finished part was cut deeper than 0.004 mm: a point (x, z), or None."""
    bad = before.difference(after).intersection(material(profile).buffer(-0.004))
    return bad.representative_point() if bad.area > 1e-4 else None


def _hull(pts):
    return shapely.MultiPoint([(p.real, p.imag) for p in pts]).convex_hull


def z_map(setup):
    """(k, z0): z in the setup = k * z in the part + z0, for a side that is turned about the same axis."""
    m = setup["setup_from_part"]
    if abs(abs(m[2][2]) - 1) > 1e-6:
        raise ValueError(f"setup {setup['id']} does not turn about the main axis")
    return m[2][2], m[2][3]


def raw_stock(stock):
    if "dia" in stock:
        return shapely.box(stock.get("bore", 0) / 2, min(stock["z"]), stock["dia"] / 2, max(stock["z"]))
    lo, hi = stock["min"], stock["max"]                                             # a block swings as its corners do
    return shapely.box(0, lo[2], max(math.hypot(x, y) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])), hi[2])
