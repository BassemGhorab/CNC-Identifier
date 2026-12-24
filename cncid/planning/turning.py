"""Turning plan, with the milled and drilled features of a turned part.

Two setups that meet on the largest diameter, worked out on the finished half-section. Both orders of the ends are tried; the
one that leaves nothing out and gives setup 2 the better grip is taken, and the front goes first if there is no difference.
Order in a setup: face, rough outside, drill and bore, finish outside, grooves, then the live tools.
"""
import math

import numpy as np

from .common import EPS, Failures, SIZES, Operations, Side, at_least, end_of, num, standard, tip
from .live import POCKET, Live, Refuse, as_wall, axial, is_closed, upright

RULE = SIZES["turning"]
MILL = SIZES["milling"]
OUTSIDE = ("face", "flat_face", "od_step", "od_taper", "od_chamfer", "od_fillet")
INSIDE = ("bore", "id_taper", "id_chamfer", "id_fillet", "face")
GROOVES = ("od_groove", "id_groove")
EDGES = ("id_chamfer", "id_fillet")


def _points(seg):
    """A profile segment as (radius, z) points."""
    a, b = seg["from"], seg["to"]
    if seg["kind"] == "line":
        return [tuple(a), tuple(b)]
    r0, z0 = seg["centre"]
    start, end = (math.atan2(p[0] - r0, p[1] - z0) for p in (a, b))     # Z towards X is counter-clockwise about Y
    sweep = (end - start) % math.tau if seg["ccw"] else -((start - end) % math.tau)
    size = math.hypot(a[0] - r0, a[1] - z0)
    inner = [(r0 + size * math.sin(t), z0 + size * math.cos(t)) for t in (start + sweep * i / 16 for i in range(1, 16))]
    return [tuple(a), *inner, tuple(b)]


def _hidden(walk, sign):
    """Runs of features that a tool feeding along `walk` cannot follow, because the surface turns away from it again.

    sign: 1 outside, -1 inside. -> [([features], [z, z], depth, steepest fall in degrees from the axis)]"""
    runs, top, before = [], -math.inf, None
    for i, (fid, points) in enumerate(walk):
        if any(sign * r < top - EPS for r, _ in points):
            zs, low = [z for _, z in points], min(sign * r for r, _ in points)
            fall = max(math.degrees(math.atan2(max(0, sign * (a[0] - b[0])), abs(a[1] - b[1]))) if a != b else 0 for a, b in zip(points, points[1:]))
            if before == i - 1:
                ids, span, depth, steep = runs[-1]
                runs[-1] = (ids + [fid] * (fid not in ids), [span[0], zs[-1]], max(depth, top - low), max(steep, fall))
            else:
                runs.append(([fid], [zs[0], zs[-1]], top - low, fall))
            before = i
        top = max(top, *(sign * r for r, _ in points))
    return runs


def _without(span, taken):
    """A (front, back) range with other ranges taken out."""
    out = [span]
    for high, low in taken:
        out = [p for a, b in out for p in ((a, max(b, high)), (min(a, low), b)) if p[0] - p[1] > EPS]
    return list(dict.fromkeys(out))


class Turning:
    def __init__(self, part, features, radius, front_first, tap, failed=Failures(), early=False):
        """early: whatever goes through is cut in setup 1, so that nothing deep is left for the short grip of setup 2."""
        self.failed, self.early = failed, early
        self.length, self.radius = -part["envelope"]["min"][2], radius
        self.side = Side(self.length, front_first)
        self.fs = {f["id"]: f for f in features["features"]}
        self.why, self.notes, self.low = {}, [], {1: [], 2: []}         # low: heights in the setup frame that the jaws stay below
        self.bars = {1: [], 2: []}                              # the same, how deep boring bars cut
        self.slim = {}
        self.outer, self.inner = (self._walk(features["turned_profile"].get(k, [])) for k in ("outer", "inner"))
        ends = {e: [i for i, f in self.fs.items() if end_of(f, self.length) == e] for e in ("front", "back")}
        self.ends = {1: ends[self.side.first], 2: ends[self.side.second]}
        self._outside()
        self.live = Live(part, features, self.side, 1.0, tap, -self.cut_end[1], failed)
        self._inside()
        self._live()
        self._hold()

    def _walk(self, segments):
        """[(feature, points)] in the local frame, from the end of setup 1 to the other."""
        out = [(s.get("feature"), [(r, self.side.z(z)) for r, z in _points(s)]) for s in segments]
        return out if self.side.front_first else [(fid, points[::-1]) for fid, points in out[::-1]]

    def _is(self, fid, kinds):
        return fid in self.fs and self.fs[fid]["type"] in kinds

    def _narrow(self, fid):
        """A groove for a grooving insert, not a wide or V-shaped one whose walls a slim profile insert can follow."""
        if fid not in self.slim:
            walls = [(abs(b[0] - a[0]), abs(b[1] - a[1])) for i, points in self.outer if i == fid for a, b in zip(points, points[1:])]
            self.slim[fid] = self._is(fid, GROOVES) and not (walls and max(math.degrees(math.atan2(*w)) for w in walls) <= RULE["vee_slope"])
        return self.slim[fid]

    def _z(self, n, z):
        """local <-> setup n"""
        return z if n == 1 else -self.length - z

    def _feed(self, n, zs):
        """A local range as part heights, in feeding direction."""
        return [self.side.z(z) for z in sorted(zs, reverse=n == 1)]

    def _split(self, walk, sign):
        """What setup 1 and setup 2 see of a profile, and where they meet: at the end of the radius that both reach."""
        peak = max(sign * r for fid, points in walk if not self._narrow(fid) for r, _ in points)
        k = max(i for i, (_, points) in enumerate(walk) if any(abs(sign * r - peak) < EPS for r, _ in points[1:]))
        return {1: walk[:k + 1], 2: [(fid, points[::-1]) for fid, points in walk[k + 1:][::-1]]}, walk[k][1][-1][1]

    def _over_grooves(self, walk, sign):
        """The walk without its grooves. A shoulder that starts at the floor of a groove starts at the surface beside it."""
        out, jump = [], False
        for fid, points in walk:
            if self._narrow(fid):
                jump = True
                continue
            if jump and out:
                before = out[-1][1][-1][0]
                if len({round(z, 4) for _, z in points}) == 1 and sign * points[-1][0] >= sign * before - EPS:
                    points = [(r if sign * r > sign * before else before, z) for r, z in points]
            jump = False
            out.append((fid, points))
        return out

    def _surfaces(self, n, walk, sign, kinds, groove, deepest):
        """(features to turn along the profile, groove jobs) for one setup."""
        hidden = _hidden(self._over_grooves(walk, sign), sign)
        gone, seen, jobs = {i for ids, *_ in hidden for i in ids}, list(dict.fromkeys(fid for fid, _ in walk)), []
        cut = [([i], [self.side.z(z) for z in self.fs[i]["z"]], "GROOVE", self._beside([i], walk, sign)) for i in seen if self._is(i, (groove,)) and self._narrow(i)]
        for (fid, _), (rim, points) in zip(walk, walk[1:]):     # an edge that rises from a groove: an insert would leave its nose in the corner
            own = next((g for g in cut if g[0][0] == fid), None)
            if own and rim not in gone and rim not in own[0] and self._is(rim, ("od_chamfer", "od_fillet", *EDGES)) and sign * points[0][0] < sign * points[-1][0] - EPS:
                gone.add(rim)
                own[0].append(rim)
                own[1][:] = [max(own[1] + [self.side.z(z) for _, z in points]), min(own[1] + [self.side.z(z) for _, z in points])]
                own[3].update(self._beside(own[0], walk, sign))
        for ids, span, depth, steep in hidden:
            own = next((g for g in cut if min(g[1]) <= max(span) + EPS and max(g[1]) >= min(span) - EPS), None)
            inside = [(i, points) for i, points in walk if i in ids and min(z for _, z in points) > min(span) - EPS
                      and max(z for _, z in points) < max(span) + EPS and len({round(z, 4) for _, z in points}) > 1]
            if own and all(self._is(i, ("od_chamfer", "od_fillet", *EDGES)) or i == own[0][0] for i, _ in inside):     # the broken rim of a groove
                gone -= {i for i in ids if not self._is(i, ("od_chamfer", "od_fillet", *EDGES))}       # only its shoulder is in there
                ids = [i for i in ids if i in gone]
                own[0].extend(i for i in ids if i not in own[0])
                own[1][:] = [max(own[1] + span), min(own[1] + span)]
                own[3].update(self._beside(own[0], walk, sign))
                continue
            width = abs(span[0] - span[1])
            slopes = [math.degrees(math.atan2(abs(b[0] - a[0]), abs(b[1] - a[1]))) for i, points in walk if i in ids for a, b in zip(points, points[1:]) if a != b]
            if None not in ids and (steep <= RULE["profile_fall"] or max(slopes) <= RULE["vee_slope"]):     # a slim insert can follow it
                jobs.append((sorted(ids, key=list(self.fs).index), span, "WAIST", {}))
                continue
            if depth > deepest or width < 1 or None in ids:
                self.why.update(dict.fromkeys(ids, "It lies in a recess that is too deep or too narrow for a grooving insert."))
            else:
                info = {"recess": True, "width": num(width), "depth": num(depth)}
                jobs.append((sorted(ids, key=list(self.fs).index), span, "RECESS", {"info": info}))
        return [i for i in self.fs if i in seen and i not in gone and self._is(i, kinds) and not end_of(self.fs[i], self.length)], jobs + cut

    def _beside(self, ids, walk, sign):
        """How deep the insert must reach if a shoulder rises right at the edge of a groove or of its broken rim, else nothing."""
        walk = [(i, [p for p in points if p[0] > EPS]) for i, points in walk]        # a floor may only close the profile over a drilled hole
        own = [r for i, points in walk if i in ids for r, _ in points]
        zs = [self.side.z(z) for i in ids for z in self.fs[i]["z"]]
        z0, z1 = min(zs), max(zs)
        high = [sign * r for i, points in walk if i not in ids and all(min(abs(z - z0), abs(z - z1)) < 0.05 for _, z in points) for r, _ in points]
        if any(self.failed(("od_groove", "id_groove"), i) for i in ids):       # what the turning tool left in the corner before the shoulder, too
            high += [sign * r for i, points in walk if i not in ids for r, z in points if z0 - RULE["beside"] < z < z1 + RULE["beside"]]
        rims = [[sign * r for i, points in walk if i == ids[0] for r, z in points if abs(z - end) < 0.05] for end in (
            max(z for i, points in walk if i == ids[0] for _, z in points), min(z for i, points in walk if i == ids[0] for _, z in points))]
        depth = min(max(r) for r in rims) - min(sign * r for r in own)
        reach = max(high + [sign * r for r in own]) - min(sign * r for r in own)
        return {"info": {"reach": num(reach)}} if reach > depth + 0.05 else {}

    def _follow(self, ops, n, kind, ids, zs, more):
        ops.add(n, f"{kind}_rough", "WAIST_ROUGH", ids, "turn", z_range=self._feed(n, zs), leave=dict(RULE["leave"]), **more)
        ops.add(n, f"{kind}_finish", "WAIST_FINISH", ids, "turn", z_range=self._feed(n, zs), **more)

    def _outside(self):
        parts, meet = self._split(self.outer, 1)
        self.steps, self.od, self.od_grooves = parts[1], {}, {}
        for n in (1, 2):
            self.od[n], self.od_grooves[n] = self._surfaces(n, parts[n], 1, OUTSIDE, "od_groove", RULE["recess_depth"])
        done = {i for ids, *_ in self.od_grooves[1] for i in ids}
        self.od_grooves[2] = [g for g in self.od_grooves[2] if not done & set(g[0])]
        self.cut_end = {1: meet - RULE["overlap"], 2: meet if self.od[2] or self.od_grooves[2] else -self.length}

    # ---- bores

    def _inside(self):
        """Every bore is drilled first, right through if it is open at both ends, then bored from the side that sees it."""
        self.bore_jobs, runs = {1: [], 2: []}, []                # (type, name, features, the rest)
        for w in self.inner:                                    # two blind bores are two runs
            if runs and math.dist(runs[-1][-1][1][-1], w[1][0]) < 0.01:
                runs[-1].append(w)
            else:
                runs.append([w])
        self.start = {1: 0.0, 2: 0.0}                           # where the bores begin, in setup n
        for run in runs:
            opens = [run[0][1][0][1] > -EPS, run[-1][1][-1][1] < -self.length + EPS]
            for n, z in ((1, run[0][1][0][1]), (2, run[-1][1][-1][1])):
                if not opens[n - 1] and any(f["type"] == "flat_face" and self.live.tilt(n, f["normal"]) > 0.999 and abs(self.side.z(f["at"][0][2]) - z) < 0.01
                                            for f in self.fs.values() if "normal" in f):
                    opens[n - 1], self.start[n] = True, self._z(n, z)       # in a face that lies lower: bored after that is cleared
            if not any(opens):
                self.why.update({fid: "This hollow is not open at either end." for fid, _ in run})
            elif all(opens):
                parts, meet = self._split(run, -1)
                self._bore(1, parts[1], parts[2], meet)
            else:
                n = 1 if opens[0] else 2
                self._bore(n, run if n == 1 else [(fid, points[::-1]) for fid, points in run[::-1]])

    def _bore(self, n, near, far=None, meet=None):
        """near: what setup n sees of the bore; far: what is left for the other setup if the bore goes through."""
        through = far is not None
        if not through and not any(self._is(i, ("bore",)) for i, _ in near):       # only the edge of a hole that is drilled by itself
            for fid, points in near:
                if self._is(fid, ("id_chamfer",)):
                    if max(points)[1] != min(points)[1]:        # not the floor that closes the profile
                        self._sink(n, fid, points)
                elif fid:
                    self._turn_edge(n, fid, points)
            return
        smallest = 2 * min(r for fid, points in near for r, _ in points if r > EPS and not self._narrow(fid))
        if not through:                                         # not the edge of a rounded floor
            smallest = min((self.fs[i]["dia"] for i, _ in near if self._is(i, ("bore",)) and "dia" in self.fs[i]), default=smallest)
        rounding = next((i for i, points in near if self._is(i, ("id_fillet",)) and any(r < smallest / 2 - EPS for r, _ in points)
                         and any(r > smallest / 2 - 0.01 for r, _ in points)), None)
        owner = next((i for i, _ in near if self._is(i, ("bore",)) and abs(self.fs[i].get("dia", 0) - smallest) < 0.01),
                     next((i for i, _ in near if i), None))
        mill = not through and self._is(owner, ("bore",))       # a bar has no room to face a floor to its centre
        edge = next((k for k, (i, points) in enumerate(near) if mill and self._is(i, EDGES) and max(points)[0] < smallest / 2 - EPS
                     and i != rounding), None)
        sunk = [p for p in near[edge:] if self._is(p[0], EDGES)] if edge else []      # of a smaller hole in the floor: countersunk
        near = near[:edge]
        most = RULE["deep_bore"] if smallest >= RULE["min_bored"] else MILL["deep_hole"]
        deep_bore = through and smallest <= RULE["max_drilled"] and (
            self.length > smallest * most or self.failed(("drill", "id_rough", "id_finish"), owner))
        to_size = through and (smallest < RULE["min_bored"] or deep_bore)
        halves = deep_bore and not self.failed(("drill",), owner, None, half=True)
        if halves:
            end = self.length / 2 + MILL["halves_meet"]
            dia, deep = num(smallest), end
        elif through:
            end = self.length + RULE["bore_overrun"]
            dia = num(smallest) if to_size else min(RULE["max_pilot"], math.floor(smallest - 2))
            deep = end if to_size else end + RULE["bar_overrun"][0]
        else:                                                   # the tip stays above the floor of a blind bore
            end = max(-self._z(n, z) for _, points in near for _, z in points)
            dia = next((d for d in range(min(RULE["max_pilot"], math.floor(smallest - 2)), 9, -1) if end + self.start[n] - tip(d) - 0.5 >= 2), 0)
            deep = end - tip(dia) - 0.5
            if not dia and not mill:
                self.why.update(dict.fromkeys((i for i, _ in near), "This blind bore is too small or too shallow to be drilled for a boring bar."))
                return
        name = "AXIAL_DRILLING" if to_size else "BORE_DRILLING"
        mouth = [0, 0, self.side.z(self._z(n, self.start[n]))]
        if dia:
            for m in (1, 2) if halves else (n,):
                info = {"at": [[0, 0, self.side.z(self._z(m, self.start[m]))]], **({"half": True} if halves else {})}
                self.bore_jobs[m].insert(0 if halves else len(self.bore_jobs[m]), (
                    "drill", name, [owner], {"top": self.start[m], "bottom": num(-deep), "dia": dia, "info": info}))
                self.low[m].append(-deep - tip(dia) - MILL["drill_clearance"])
        sized = {owner} if to_size else set()
        if mill:
            sized = {owner} | ({rounding} if rounding else set())
            self._bore_mill(n, owner, rounding, self.start[n], -end, smallest)
            self.low[n].append(-end - MILL["cutter_clearance"])
        for m, walk in ((n, near), (3 - n, far or [])):
            ids, grooves = self._surfaces(m, walk, -1, INSIDE, "id_groove", RULE["recess_depth_inside"])
            ids = [i for i in ids if i not in sized]
            if ids and ((smallest if mill else dia) < RULE["min_bar"] or self.start[m] < -EPS or any(self.failed(("id_rough", "id_finish"), i, self.side.matrix[m][2][2] > 0) for i in ids)):
                past = None if m != n or not through or to_size else -end if all(self._is(i, EDGES) for i, _ in far) else meet - 1
                ids = self._milled(m, [p for p in walk if p[0] in ids], past)
            if ids:
                stop = min(self._z(m, z) for fid, points in walk if fid in ids for _, z in points)
                if m == n and through and not to_size:          # past the smallest bore, or right out of the part
                    stop = -end if all(self._is(i, EDGES) for i, _ in far) else meet - 1
                zone = [self.side.z(self._z(m, self.start[m])), self.side.z(self._z(m, stop))]
                big = not all(self._is(i, EDGES) for i in ids)
                if not big and self.start[m] < -EPS:            # down in what was milled: straight to the edge
                    zone[0] = self.side.z(self._z(m, max(self._z(m, z) for fid, points in walk if fid in ids for _, z in points)))
                if big:
                    self.bore_jobs[m].append(("id_rough", "ID_ROUGH", ids, {"mode": "turn", "z_range": zone, "leave": dict(RULE["leave"])}))
                self.bore_jobs[m].append(("id_finish", "ID_FINISH" if big else "ID_CHAMFER", ids, {"mode": "turn", "z_range": list(zone)}))
                self.bars[m].append(stop)
            for g_ids, zs, name, more in grooves:
                if name == "WAIST":
                    self.why.update(dict.fromkeys(g_ids, "This bore widens behind a narrower place; not planned yet."))
                    continue
                self.bore_jobs[m].append(("id_groove", f"ID_{name}", g_ids, {"mode": "turn", "z_range": self._feed(m, zs), **more}))
                self.bars[m].append(min(self._z(m, z) for z in zs))
        for fid, points in sunk:                                # at last, when a bar has all the room it can get
            if self._is(fid, ("id_chamfer",)):
                self._sink(n, fid, points)
            else:
                self._turn_edge(n, fid, points)

    def _clear(self, n, radius):
        """Does nothing stand beside a bore that starts below the end face, where a turning tool runs out over the edge?"""
        return self.start[n] > -EPS or not any(
            f["type"] == "boss" and axial(f) and 0 < math.hypot(*p[:2]) - (f.get("dia") or max(f.get("size", [0]))) / 2 < radius + RULE["run_out"]
            for f in self.fs.values() for p in f.get("at", []))

    def _turn_edge(self, n, fid, points):
        """An edge of a drilled hole that no countersink makes: a boring bar in the hole."""
        if not self._clear(n, max(points)[0]):
            self.why[fid] = "Something stands too close beside this edge for a turning tool, and a countersink cannot make it."
            return
        zs = [self._z(n, z) for _, z in points]
        self.bore_jobs[n].append(("id_finish", "ID_CHAMFER", [fid], {"mode": "turn", "z_range": [self.side.z(self._z(n, max(zs))), self.side.z(self._z(n, min(zs)))]}))
        self.bars[n].append(min(zs))

    def _sink(self, n, fid, points):
        """An edge of a bore that a countersink makes, or a boring bar if that has no room and the bore is wide enough."""
        if self.failed(("chamfer_mill",), fid) and 2 * min(points)[0] >= RULE["min_bored"] and self._clear(n, max(points)[0]):
            return self._turn_edge(n, fid, points)
        (wide, high), (tight, low) = ((2 * r, -self._z(n, z)) for r, z in (max(points), min(points)))
        angle = 2 * math.degrees(math.atan2(wide - tight, 2 * (low - high)))
        self.bore_jobs[n].append(("chamfer_mill", "COUNTERSINK", [fid], {"top": num(-high), "bottom": num(-low), "dia": num(wide), "info": {
            "angle": num(angle), "hole_dia": num(tight), "at": [[0, 0, self.side.z(self._z(n, -high))]]}}))
        self.low[n].append(-low - max(0, tip(min(tight - 1.5, MILL["cone"]), angle)) - MILL["cutter_clearance"])

    def _bore_mill(self, n, bore, foot, top, low, dia):
        """A flat-bottomed bore; its rounded foot with a bull-nose cutter, or in steps if there is none that goes into the bore."""
        ids, info = sorted([bore, foot] if foot else [bore]), {"at": [[0, 0, self.side.z(self._z(n, top))]]}
        job = lambda low, dia, **more: self.bore_jobs[n].append((      # noqa: E731
            "bore_mill", "BORE_MILL", ids, {"top": num(top), "bottom": num(low), "dia": num(dia), "info": {**info, **more}}))
        r = self.fs[foot]["corner_r"] if foot else 0
        if not foot or not self.failed(("bore_mill",), bore, None, floor_r=r):
            return job(low, dia, **({"floor_r": r} if foot else {}))
        if low + r < top - EPS:
            job(low + r, dia)
        job(low, dia - 2 * r)
        self.bore_jobs[n].append(("waterline_finish", "FOOT_FINISH", ids, {"top": num(low + r), "bottom": num(low), "info": {
            **info, "faces": self.fs[foot]["faces"], "floor_r": 0}}))

    def _milled(self, n, walk, past=None):
        """Steps and edges of a bore that is too small for a boring bar, from the mouth inwards. -> ids that this does not make

        past: height behind the last bore, if that goes through."""
        left, top, feet = [], self.start[n], {}
        for fid, points in walk:                                # a rounding between the wall of a bore and its floor is cut with it
            for i in {i for i, _ in walk if self._is(i, ("bore",)) and "dia" in self.fs[i]} if self._is(fid, ("id_fillet",)) else ():
                floor = min(self._z(n, z) for j, own in walk if j == i for _, z in own)
                if abs(max(points)[0] - self.fs[i]["dia"] / 2) < 0.01 and abs(min(self._z(n, z) for _, z in points) - floor) < 0.01:
                    feet[i] = fid
        for fid, points in sorted(walk, key=lambda p: not self._is(p[0], ("bore",))):       # an edge comes after the bore that it leads into
            if fid in feet.values():
                continue
            low = min(self._z(n, z) for i, own in walk if i == fid for _, z in own)
            if past is not None and fid == next((i for i, _ in walk[::-1] if self._is(i, ("bore",))), None):
                low = min(low, past)
            if self._is(fid, ("bore",)) and low > top - EPS:
                continue
            if self._is(fid, ("bore",)) and "dia" in self.fs[fid]:
                self._bore_mill(n, fid, feet.get(fid), top, low, self.fs[fid]["dia"])
                self.low[n].append(low - MILL["cutter_clearance"])
                top = low
            elif self._is(fid, ("id_chamfer",)) and max(points)[1] != min(points)[1]:
                self._sink(n, fid, points)
            else:
                left.append(fid)
        return left

    # ---- milled and drilled features

    def _live(self):
        self.centre, self.cuts, self.occupied = {1: [], 2: []}, {1: [], 2: []}, []
        on_profile = {fid for fid, _ in [*self.outer, *self.inner]}
        fs = [f for f in self.fs.values() if f["id"] not in on_profile and f["type"] not in GROOVES and not end_of(f, self.length)]
        flat = [{**f, "dir": [-v for v in f["normal"]]} for f in fs if f["type"] == "flat_face" and "normal" in f]
        fs = [f for f in fs if f["type"] not in ("flat_face", *OUTSIDE, *INSIDE)] + flat
        done = set()
        for f in sorted(fs, key=lambda f: (f["type"] == "hole", "parent" in f, -f.get("dia", 0))):
            try:
                if f["id"] in done:
                    continue
                if upright(f, self.live.part["faces"]):
                    f = as_wall(f, self.live.part["faces"])
                if f["type"] == "freeform_surface" and (f.get("dir") or f.get("info", {}).get("dirs")):
                    for n, cut in self.live.surfaces(f, f.get("info", {}).get("dirs") or [f["dir"]]):
                        self.cuts[n].append(cut)
                        self.low[n].append(cut.low)
                    zs = [self.side.z(p[2]) for p in self.live._corners(f)]
                    self.occupied.append((max(zs), min(zs)))
                    continue
                if "at" not in f or "dir" not in f and f["type"] != "flat":
                    raise Refuse(f"Milling this {f['type'].replace('_', ' ')} on a turned part is not planned yet.")
                if f["type"] != "flat" and abs(f["dir"][2]) < 0.1 and sum(-a * b for a, b in zip(f["at"][0][:2], f["dir"][:2])) < -EPS:
                    raise Refuse("It lies inside the bore, where no tool from outside gets to; a keyway there has to be broached.")
                ways = self.live.options(f)
                ways = [1] if self.early and 1 in ways else ways
                if not ways:
                    raise Refuse("No setup reaches this direction.")
                beside = [g for g in fs if axial(f) and axial(g) and {f["type"], g["type"]} <= {"boss", "flat_face"} and self.live.options(g) == ways]
                done |= {g["id"] for g in beside}
                made = self.live.around(beside, ways[0]) if beside else self.live.plan(f, ways[0])
            except Refuse as why:
                self.why[f["id"]] = str(why)
                continue
            made = [*made, *(self._sunk_flat(f) if f["type"] == "flat" else [])]
            centred = f["type"] == "hole" and axial(f) and all(math.hypot(*p[:2]) < EPS for p in f["at"])
            for n, cut in made:
                (self.centre if centred else self.cuts)[n].append(cut)
                self.low[n].append(cut.low)
            if f["type"] == "flat" and (self._between(f) or abs(f["z"][0] - f["z"][1]) < RULE["short_flat"]):
                for cut in [c for _, c in made if c.plane["B"] > 1]:
                    cut.more["info"]["gap"] = num(abs(f["z"][0] - f["z"][1]))
            if f["type"] != "hole" and not (axial(f) and is_closed(f)) and any(n == 1 for n, _ in made):
                zs = [self.side.z(p[2]) for i in range(len(f["at"])) for p in self.live.region(f, i)]
                self.occupied.append((max(zs), min(zs)))

    def _sunk_flat(self, f):
        """The end of a flat that goes down into a recess round the hub: its rim keeps a tool from the side out, so from the end as well."""
        out, zs = [], sorted(f["z"])
        for g in self.fs.values():
            if not (g["type"] == "pocket" and is_closed(g) and axial(g)):
                continue
            mouth, floor = g["at"][0][2], g["at"][0][2] + g["dir"][2] * g["depth"]
            end = zs[0] if g["dir"][2] < 0 else zs[1]
            if not min(mouth, floor) - 0.05 < end < max(mouth, floor) + 0.05 or abs(end - mouth) < 0.05:
                continue
            for normal in f.get("info", {}).get("normals", [np.multiply(f.get("dir", [0, 0, 0]), -1).tolist()]):
                faces = [k["id"] for k in self.live.part["faces"] if k["id"] in f["faces"] and k["surface"] == "plane" and np.dot(k["normal"], normal) > 0.999]
                n = 1 if self.live.tilt(1, g["dir"]) < 0 else 2
                if faces:
                    wall = {"id": f["id"], "type": "angled_face", "faces": faces, "normal": normal, "dir": g["dir"], "at": g["at"], "info": {"wall": True}}
                    for m, cut in self.live.wall(wall, n):
                        cut.top, cut.rank = self._depth(m, mouth), POCKET + 0.2
                        cut.more["info"] = {**cut.more["info"], "gap": max(3, min(MILL["wall_room"], g.get("corner_r", math.inf) - f["width"] / 2))}
                        out.append((m, cut))
            break
        return out

    def _depth(self, n, z):
        """Height of a part z in setup n."""
        return self._z(n, self.side.z(z))

    def _between(self, f):
        """Does a flat lie between two shoulders, so that the cutter has to fit in?"""
        level, (a, b) = math.dist(f["at"][0][:2], (0, 0)) - f["depth"], sorted((self.side.z(z) for z in f["z"]), reverse=True)
        beside = lambda z: max((r for _, points in self.outer for (r, y), (_, w) in zip(points, points[1:])  # noqa: E731
                                if min(y, w) - EPS <= z <= max(y, w) + EPS), default=0)
        return beside(a + 0.5) > level + EPS and beside(b - 0.5) > level + EPS

    # ---- stock and holding

    def _hold(self):
        side, length, notes, allowance = self.side, self.length, self.notes, RULE["face_allowance"]
        self.dia = standard("round_bar", 2 * self.radius * (1 + RULE["dia_allowance_part"]) + RULE["dia_allowance"], notes)
        self.raw = math.floor(num(2 * min([self.cut_end[1] - RULE["jaw_clearance"][0], *self.low[1], *(z - RULE["bar_overrun"][0] for z in self.bars[1])]))) / 2
        self.stock_end = num(min(-length - allowance, self.raw - math.ceil(at_least(RULE["min_grip"], -self.raw))))
        self.grip = self._grip()
        spare = num(-length - self.stock_end)
        notes.append(f"Stock is a {self.dia:g} mm round bar, {num(allowance - self.stock_end):g} mm long: {allowance} mm to face at the "
                     f"{side.first}, {spare:g} mm at the {side.second}, {num(self.dia / 2 - self.radius):g} mm per side on the largest diameter.")
        if spare > 2 * allowance:
            notes.append(f"The {spare:g} mm at the {side.second} are there to hold the bar and to keep the tools clear of the chuck; saw most of it "
                         "off before setup 2, and shorten the first facing cut to match.")
        notes.append(f"Setup 1 holds the raw bar in a three-jaw chuck and machines the {side.first} end past the largest diameter.")
        if -self.raw > RULE["max_overhang"] * self.dia:
            notes.append("The bar sticks far out of the chuck in setup 1; support it with a tailstock.")

    def _lands(self, broken):
        """Finished cylinders of setup 1 for the jaws: [(radius, [(front, back) of each land])], split only by grooves."""
        out, reach, last = [], 0.0, None
        for fid, points in self.steps:
            (r0, z0), (r1, z1) = points[0], points[-1]
            if self._narrow(fid):
                continue
            if fid in self.od[1] and self._is(fid, ("od_step",)) and len(points) == 2 and abs(r0 - r1) < EPS and r0 > reach - EPS \
                    and (broken or not self.fs[fid].get("interrupted")):
                if last == fid:
                    out[-1][1].append((z0, z1))
                else:
                    out.append((r0, [(z0, z1)]))
                last = fid
            reach = max(reach, *(r for r, _ in points))
        return out

    def _grip(self, broken=False, tight=False):
        """(long enough, comfortable, radius, zone, contact) of the best place to hold the finished end in setup 2, or None.

        `broken`: also cylinders that flats or slots have cut into, `tight`: with the least room for a boring bar; if there is no other."""
        over = RULE["bar_overrun"][1 if tight else 0]
        limit, found, margin = -self.length - min(self.low[2] + [z - over for z in self.bars[2]], default=0), [], RULE["jaw_margin"] / (2 if tight else 1)
        for r, lands in self._lands(broken):
            for clearance in RULE["jaw_clearance"]:
                lowest = max(limit, self.cut_end[2] + clearance)
                for front, back in _without((lands[0][0], lands[-1][1]), [] if broken else self.occupied):
                    a, b = front - margin, math.ceil(num(2 * max(back + margin, lowest))) / 2
                    contact = sum(max(0, min(a, z0) - max(b, z1)) for z0, z1 in lands)
                    across = tight and a - b >= RULE["across_groove"][0] and contact >= RULE["across_groove"][1]       # on both rims of a groove
                    least = min(RULE["least_contact"], max(1.5, r / 3)) if tight else RULE["least_contact"]     # less will do for something tiny
                    if not across and (a - b < least or contact < least):
                        continue
                    free = b + self.length + RULE["face_allowance"]
                    enough = a - b >= max(at_least(RULE["min_grip_finished"], free), RULE["min_grip_dia"] * 2 * r)
                    wide = clearance == RULE["jaw_clearance"][0]
                    found.append(((enough, wide, -free / r if enough else a - b), (enough, wide, r, [num(a), num(b)], contact)))
        if not found and not (broken and tight):
            found = [((0,), self._grip(tight or broken, not tight))]
        return max(found)[1] if found else None

    # ---- result

    def quality(self):
        """For choosing the order of the ends: nothing left out, then a sound grip, then a long one if it is not."""
        plan = self.plan()
        lost = len(plan["not_planned"]) + self.failed.repeated(plan)
        if not self.grip:
            return -lost, False, False, 0
        enough, wide, _, zone, _ = self.grip
        return -lost, enough, wide, 0 if enough else zone[0] - zone[1]

    def plan(self):
        side, ops, notes = self.side, Operations(), [*self.notes, *self._grip_notes()]
        setups = [side.setup(1, "3_jaw_chuck", [self.raw, self.stock_end], "raw bar")]
        if self.grip:
            setups.append(side.setup(2, "3_jaw_chuck", self.grip[3], f"finished {num(2 * self.grip[2]):g} mm diameter"))
        start = {1: float(RULE["face_allowance"]), 2: self._z(2, self.stock_end)}
        for n in (1, 2)[:len(setups)]:
            facing = self.ends[n] or self.od[n][:1]             # a round or pointed end: at least the spare stock comes off
            if facing:
                ops.add(n, "face_turn", "FACE_TURN", facing, "turn", z_range=[side.z(self._z(n, start[n])), side.z(self._z(n, 0))])
            zone = [side.z(self._z(n, 0.0 if facing else start[n])), side.z(self.cut_end[n])]
            if self.od[n]:
                ops.add(n, "od_rough", "OD_ROUGH", self.od[n], "turn", z_range=zone, leave=dict(RULE["leave"]))
            def bores(*kinds, late):
                for kind, name, ids, more in self.bore_jobs[n]:
                    if (kind == "id_groove") == (kinds == ("id_groove",)) and late == (self.start[n] < -EPS):
                        ops.add(n, kind, name, ids, **more)

            sunken = [c for c in self.centre[n] if c.top < -EPS and not self.bore_jobs[n]]      # below what an area op clears first
            clearing = [c for c in self.cuts[n] if c.kind.startswith("area")] if self.start[n] < -EPS or sunken else []
            sunken = sunken if clearing else []
            for cut in self.centre[n]:
                if not any(cut is s for s in sunken):
                    ops.add_cuts(n, [cut])
            bores(late=False)
            if self.od[n]:
                ops.add(n, "od_finish", "OD_FINISH", self.od[n], "turn", z_range=list(zone))
            for ids, zs, name, more in self.od_grooves[n]:
                if name == "WAIST":
                    self._follow(ops, n, "od", ids, zs, more)
                    continue
                ops.add(n, "od_groove", f"OD_{name}", ids, "turn", z_range=self._feed(n, zs), **more)
            bores("id_groove", late=False)
            ops.add_cuts(n, clearing)
            for cut in sunken:
                ops.add_cuts(n, [cut])
            bores(late=True)
            bores("id_groove", late=True)
            ops.add_cuts(n, [c for c in self.cuts[n] if not any(c is a for a in clearing)])
        done = {i for o in ops for i in o["features"]}
        lost = "It is not part of the turned profile." if self.grip else "There is no finished cylinder to hold the part by for the second side."
        not_planned = [{"feature": i, "reason": self.why.get(i, lost)} for i in self.fs if i not in done or i in self.why]
        z = sorted((side.z(RULE["face_allowance"]), side.z(self.stock_end)), reverse=True)
        return {"stock": {"form": "round_bar", "dia": self.dia, "z": z}, "setups": setups, "operations": list(ops),
                "not_planned": not_planned, "notes": notes}

    def _grip_notes(self):
        if not self.grip:
            return []
        enough, _, r, zone, contact = self.grip
        notes = [f"For setup 2 the part is turned over by hand and held on the finished {num(2 * r):g} mm diameter, "
                 f"over {num(zone[0] - zone[1]):g} mm of length; use soft jaws."]
        if contact < zone[0] - zone[1] - EPS:
            notes.append(f"Grooves cross that grip, so the jaws touch only {num(contact):g} mm of it.")
        holes = [f["id"] for f in self.fs.values() if f["type"] == "hole" and not axial(f) and "at" in f
                 and any(zone[1] < self.side.z(p[2]) < zone[0] for p in f["at"])]
        if holes:
            notes.append(f"Turn the part in the jaws so that they stay off the holes there: {', '.join(holes)}.")
        if any(zone[1] < a - EPS and b < zone[0] - EPS for a, b in self.occupied):
            notes.append("The jaws must stay off what is milled into that diameter; use jaws shaped to it.")
        if not enough:
            notes.append("That grip in setup 2 is short for the length that sticks out; check it, or use special jaws or a mandrel.")
        if zone[1] + self.length > RULE["max_overhang"] * 2 * r:
            notes.append("The part sticks far out of the chuck in setup 2; support it with a tailstock.")
        return notes


def plan(part, features, tap=False, failed=Failures()):
    if not features.get("turned_profile", {}).get("outer"):
        raise ValueError(f"{part['id']} is a turned part, but its features have no turned_profile")
    box = part["envelope"]
    radius = box["radius"] if box["kind"] == "cylinder" and "radius" in box else math.hypot(
        *(max(abs(box["min"][i]), abs(box["max"][i])) for i in (0, 1)))
    ways = [Turning(part, features, radius, first, tap, failed) for first in (True, False)]
    if not any(w.grip for w in ways):
        ways += [Turning(part, features, radius, first, tap, failed, early=True) for first in (True, False)]
    return max(ways, key=Turning.quality).plan()
