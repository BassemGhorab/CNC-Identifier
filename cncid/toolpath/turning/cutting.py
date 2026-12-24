"""One turning operation: its tool, the stock as it is now, and the moves that are written.

Everything is in the setup frame with x = radius outside and x = -radius inside a bore, so that boring is outside turning
seen in a mirror: the tool always has its tip at (-1, -1), feeds to -Z and retracts to (+1, +1)."""
import math

import shapely
from shapely import affinity

from .geometry import (Seg, above, at, below, cut, heading, height, length, material, meet, merge, offset, reachable,
                       shift, straight_after_peak, sweep, where)

SAFE = 3.0              # home position beyond the raw stock, in x and z
FRONT = 1.5             # approach in front of the current stock
SKIM = 0.3              # left on cylinders by the roughing passes for the pass along the contour
OUT = 1 + 1j


class Cut:
    def __init__(self, op, assignment, tool, job, stock):
        self.op, self.a, self.tool, self.job = op, assignment, tool, job
        self.inside = op["type"].startswith("id_")
        self.sign = -1 if self.inside else 1
        self.nose = tool.get("nose_r", 0)
        if tuple(tool.get("tip", (-self.sign, -1))) != (-self.sign, -1):
            raise ValueError(f"operation {op['id']}: only tools with tip {[-self.sign, -1]} are supported here")
        setup = next(s for s in job["plan"]["setups"] if s["id"] == op["setup"])
        self.k, self.z0 = z_map(setup)
        self.stock = affinity.affine_transform(stock, [self.sign, 0, 0, self.k, 0, self.z0])
        raw = affinity.affine_transform(raw_stock(job["plan"]["stock"]), [1, 0, 0, self.k, 0, self.z0]).bounds
        self.home = complex(self.sign * (raw[2] + SAFE), raw[3] + SAFE)
        self.start, self.end = sorted((self.z(z) for z in op["z_range"]), reverse=True) if "z_range" in op else (None, None)
        hold = max(self.z(z) for z in setup["holding"]["z"])
        self.floor = -math.inf if self.inside else max(hold, min(hold + 1, math.inf if self.end is None else self.end))
        self.back_off = 0.5 if self.inside else 1.0
        self.body = self._body()
        self.moves, self.pos = [], None
        self.go(self.home)

    def z(self, part_z):
        return self.k * part_z + self.z0

    def _body(self):
        """The insert around the programmed point (0, 0)."""
        n, centre = self.nose, self.nose * OUT
        if self.tool["kind"].startswith("groove"):
            far, w = max(self.tool.get("max_depth", 0), 2 * self.tool["width"]), self.tool["width"]
            pts = [centre, centre + 1j * (w - 2 * n), far + 1j * (w - n), far + 1j * n]
        else:
            edge, lead = self.tool.get("edge_len", 10), math.radians(self.tool.get("lead_angle", 95))
            back = lead + math.radians(self.tool.get("insert_angle", 80))
            e1, e2 = (edge * complex(math.sin(w), -math.cos(w)) for w in (lead, back))
            pts = [centre, centre + e1, centre + e1 + e2, centre + e2]
        return shapely.MultiPoint([(p.real, p.imag) for p in pts]).convex_hull.buffer(n)

    # ---- moves

    def _swept(self, pts):
        placed = [affinity.translate(self.body, p.real, p.imag) for p in pts]
        return shapely.union_all([shapely.union(a, b).convex_hull for a, b in zip(placed, placed[1:])] or placed)

    def _write(self, rec, p, **more):
        out = [round(self.sign * p.real, 4) + 0.0, 0, round(p.imag, 4) + 0.0]
        if self.moves and self.moves[-1]["p"] == out:
            return
        self.moves.append({"rec": rec, "p": out, **more})

    def clear(self, *pts):
        return self._swept(pts).intersection(self.stock).area < 1e-3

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
                raise ValueError(f"operation {self.op['id']}: no free way to x {p.real:.3f} z {p.imag:.3f}")
            for r in route or free[-1]:
                self._write("rapid", r)
            if route is None:
                self.pos = free[-1][-1]
                return self.line(p)
        self._write("rapid", p)
        self.pos = p

    def line(self, p, f=None):
        self.feed(Seg(self.pos, p), f)

    def feed(self, s, f=None):
        f = f or self.a["feed"]
        if abs(s.b - s.a) < 5e-5:
            return
        n = 1
        if s.turn and abs(s.a - s.c) > 1e-3:
            n = max(1, math.ceil(sweep(s) / math.radians(3)))
            centre = [round(self.sign * s.c.real, 4) + 0.0, 0, round(s.c.imag, 4) + 0.0]
            # seen from +Y the (radius, z) drawing is mirrored, hence ccw there is clockwise in the drawing
            self._write("arc", s.b, f=f, centre=centre, axis="y", ccw=s.turn * self.sign < 0)
        else:
            self._write("line", s.b, f=f)
        self.stock = self.stock.difference(self._swept([at(s, i / n) for i in range(n + 1)]))
        self.pos = s.b

    def stock_box(self, z0, z1, x0=-1e4):
        """Bounds of the stock between two heights and outside x0, or None."""
        part = self.stock.intersection(shapely.box(x0, z0, 1e4, z1))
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
        if self.inside:
            chain.insert(0, Seg(chain[0].a - 100, chain[0].a))
            if chain[-1].b.real < -1e-6:
                chain.append(Seg(chain[-1].b, chain[-1].b - 100))
        front = chain[0].a.imag
        for i, s in enumerate(chain):
            if s.turn or abs(s.a.imag - front) + abs(s.b.imag - front) > 1e-6:
                break
            chain[i] = s._replace(tag="face")
        return chain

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

    def contour(self, leave, beyond):
        """Path of the programmed point along the profile (+ leave), over the grooves, and `beyond` past the range."""
        chain = self.profile()
        self.open = self.start >= chain[0].a.imag - 0.01                            # begins at the free end
        for f, i, j in reversed(self.grooves(chain)):
            p, q = chain[i].a, chain[j].b
            x = min(p.real, q.real)
            pts = [p, complex(x, p.imag), complex(x, q.imag), q]
            chain[i:j + 1] = [Seg(a, b, tag=f.get("parent")) for a, b in zip(pts, pts[1:]) if abs(b - a) > 1e-6]
        if not self.inside:
            chain = straight_after_peak(chain)
        chain, first = shift(chain, leave), self.start + 0.5
        if not self.open:
            chain_x, top = height(chain, self.start), self.stock_box(self.start, self.start + 2)
            if top and top[2] > chain_x + 1:                                        # raw stock in front: ramp down into it
                rest, x = below(chain, self.start), top[2]
                pts = [complex(x, self.start + 50), complex(x, self.start), rest[0].a]
                chain, first = [Seg(a, b) for a, b in zip(pts, pts[1:])] + rest, self.start + 2
        chain = reachable(chain, self.tool.get("lead_angle", 95), self.tool.get("insert_angle", 80), self.end)
        path = shift(offset(chain, self.nose), -self.nose * OUT)
        if self.open:
            wanted = {f["type"] for f in self.job["features"]["features"] if f["id"] in self.op["features"]}
            skip = {"ray"} if "face" in wanted else {"ray", "face"}
            path = path[next((i for i, s in enumerate(path) if s.tag not in skip), len(path)):]
        else:
            path = below(path, first)
        path = above(path, max(self.end - beyond, self.floor))
        if not path:
            raise ValueError(f"operation {self.op['id']}: nothing of the profile lies in z_range {self.op['z_range']}")
        return merge(path)

    def follow(self, path):
        """Along the path, with a tangential lead-in at the free end or a 45 degree one elsewhere."""
        p, t = path[0].a, heading(path[0], 0)
        if self.open:
            top = max(self.stock.bounds[3], p.imag) + FRONT
            q = p - t * (min(3, (top - p.imag) / -t.imag) if t.imag < -0.3 else 2)
            self.go(complex(q.real, max(top, q.imag)))
            self.line(q)
        else:
            d = self.back_off
            while not self.clear(p + d * OUT) and d < 100:
                d += 1
            self.go(p + d * OUT)
        self.line(p)
        for s in path:
            self.feed(s)
        self.line(self.pos + self.back_off * OUT)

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
        front = max(self.stock.bounds[3], path[0].a.imag) if self.open else path[0].a.imag
        box = self.stock_box(path[-1].b.imag, front)
        if box:
            if self.inside and box[2] > -0.5:
                raise ValueError(f"operation {self.op['id']}: boring needs a hole to start from")
            upper = box[2]
            for x in self.levels(path, box[2], deep):
                for entry, stop in self.free_runs(path, x, upper):
                    self.rough_pass(x, entry, stop, front)
                upper = x
        self.follow(path)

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
            self.go(entry[0].a + self.back_off * OUT)
            self.line(entry[0].a)
            for s in entry:
                self.feed(s)
        else:
            self.go(complex(x, box[3] + FRONT))
        self.line(complex(x, max(stop, box[1] - 1)))
        self.line(self.pos + self.back_off * OUT)

    def finish(self):
        leave = self.op.get("leave", {})
        self.follow(self.contour(complex(leave.get("x", 0), leave.get("z", 0)), self.nose + 0.5))

    def groove(self):
        chain = self.profile()
        for f, i, j in self.grooves(chain):
            if f["id"] in self.op["features"]:
                self.one_groove(f, chain[i:j + 1])

    def one_groove(self, f, own):
        """Plunges side by side, then down each wall and along the floor to the middle."""
        width, plunge = self.tool["width"], self.a.get("plunge_feed", self.a["feed"])
        high, low = own[0].a.imag, own[-1].b.imag
        room = high - low - width
        if room < -1e-3:
            raise ValueError(f"operation {self.op['id']}: insert {width} is wider than groove {f['id']}")
        if low < self.floor:
            raise ValueError(f"operation {self.op['id']}: groove {f['id']} is in the holding zone")
        # the path of each corner of the insert, both given for the programmed corner
        ring, solid = offset(own, self.nose), material(own)
        back, front = shift(ring, -self.nose * OUT), shift(ring, -self.nose - 1j * (width - self.nose))

        def depth(z):
            """Smallest x at which the insert fits at z."""
            under = solid.intersection(shapely.box(-1e4, z + self.nose + 1e-5, 1e4, z + width - self.nose - 1e-5))
            return max(height(back, z + 1e-5), height(front, z - 1e-5), under.bounds[2] if under.area else -math.inf)

        spare = min(0.1, room / 2) if room > 0.02 else 0                            # for the cuts along wall and floor
        steps = math.ceil((room - 2 * spare) / (0.75 * width) - 1e-6) if spare else 0
        edge = self.stock_box(low, high)
        surface = round(max(own[0].a.real, own[-1].b.real, edge[2] if edge else -math.inf), 2)
        top = surface + self.back_off
        for n in range(steps + 1):
            z = low + spare + (room - 2 * spare) * n / max(1, steps) if spare else low + room / 2
            goal = depth(z) + spare
            pecks = max(1, math.ceil((surface - goal) / self.a.get("depth_of_cut", width) - 1e-6))
            self.go(complex(top, z))
            for m in range(1, pecks + 1):
                x = goal + (surface - goal) * (1 - m / pecks)
                self.line(complex(x, z), plunge)
                if m < pecks:
                    self.line(complex(x + 0.2, z), plunge)                          # break the chip
            self.line(complex(top, z), plunge)
        if not spare:
            return
        middle = low + room / 2
        up = [s._replace(a=s.b, b=s.a, turn=-s.turn) for s in reversed(below(back, middle + 0.05))]
        for path in (up, above(front, middle - 0.05)):
            if any(depth(p.imag) - p.real > 2e-3 for s in path for p in (at(s, 0.5), s.b)):
                raise ValueError(f"operation {self.op['id']}: insert {width} does not fit the shape of groove {f['id']}")
            self.go(complex(top, path[0].a.imag))
            for s in [Seg(self.pos, path[0].a), *path]:
                self.feed(s)
            self.line(self.pos + 0.2)
            self.go(complex(top, self.pos.imag))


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
