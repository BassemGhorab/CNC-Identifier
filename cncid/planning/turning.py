"""Turning plan, with the milled and drilled features of a turned part.

Two setups that meet on the largest diameter, worked out on the finished half-section. Both orders of the ends are tried; the
one that leaves nothing out and gives setup 2 the better grip is taken, and the front goes first if there is no difference.
Order in a setup: face, rough outside, drill and bore, finish outside, grooves, then the live tools.
"""
import itertools
import math
from dataclasses import replace
from operator import itemgetter

import numpy as np

from .common import EPS, FAULTS, Failures, SIZES, Operations, Side, at_least, best_of, clear_of_jaws, end_of, num, standard, tip
from .live import AREA_FINISH, AREA_ROUGH, POCKET, Cut, Live, Refuse, as_wall, at_mouth, axial, from_end, is_closed, is_drilled, upright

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
    at = (start + sweep * i / 16 for i in (0.1, *range(1, 16), 15.9))          # also near the ends, for their slopes
    inner = [(r0 + size * math.sin(t), z0 + size * math.cos(t)) for t in at]
    return [tuple(a), *inner, tuple(b)]


def _bulge(seg):
    """The highest point (radius, z) of an arc that swells between its ends and its steeper end in degrees from the axis, or None."""
    if seg["kind"] == "line":
        return None
    (a, za), (b, zb), (r0, z0) = seg["from"], seg["to"], seg["centre"]
    top = r0 + math.hypot(a - r0, za - z0)
    swells = min(za, zb) + 0.05 < z0 < max(za, zb) - 0.05 and max(r for r, _ in _points(seg)) > max(a, b) + 0.005 and top > max(a, b) + 0.005
    return ((top, z0), math.degrees(math.asin(min(1, max(abs(za - z0), abs(zb - z0)) / (top - r0))))) if swells else None


def _throat(seg):
    """The narrowest point (radius, z) of an arc between its ends, or None."""
    if seg["kind"] == "line":
        return None
    (a, za), (b, zb), (r0, z0) = seg["from"], seg["to"], seg["centre"]
    low = r0 - math.hypot(a - r0, za - z0)
    return (low, z0) if min(za, zb) + 0.05 < z0 < max(za, zb) - 0.05 and EPS < low < min(a, b) - 0.005 and min(r for r, _ in _points(seg)) < min(a, b) else None


def _tip_angle(points):
    """The included angle of a cone in the half-section if it is one that a drill leaves, or None."""
    (wide, z0), (tight, z1) = max(points), min(points)
    angle = 2 * math.degrees(math.atan2(wide - tight, abs(z0 - z1)))
    return num(angle) if 100 < angle < 150 else None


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
    def __init__(self, part, features, radius, front_first, tap, failed=Failures(), early=False, close=False, whole=False):
        """early: whatever goes through or stands at the side is cut in setup 1, partly in raw stock if need be, so that nothing
        deep is left for the short grip of setup 2. close: tilted drills may come near the jaws.
        whole: setup 1 turns the outside from end to end, grooving behind the largest diameter; only the last face and its edge are left."""
        self.failed, self.early, self.whole = failed, early, whole
        self.length, self.radius = -part["envelope"]["min"][2], radius
        self.side = Side(self.length, front_first)
        self.fs = {f["id"]: f for f in features["features"]}
        self.why, self.notes, self.low = {}, [], {1: [], 2: []}         # low: heights in the setup frame that the jaws stay below
        self.bars = {1: [], 2: []}                              # the same, how deep boring bars cut
        self.slim, self.bulges = {}, {}
        self.outer, self.inner = (self._walk(features["turned_profile"].get(k, []), k == "inner") for k in ("outer", "inner"))
        ends = {e: [i for i, f in self.fs.items() if end_of(f, self.length) == e] for e in ("front", "back")}
        self.ends = {1: ends[self.side.first], 2: ends[self.side.second]}
        self._outside()
        self.live = Live(part, features, self.side, 1.0, tap, math.inf if early else -self.cut_end[1], failed, -self.cut_end[1], close)
        self._inside()
        self._live()
        self._hold()

    def _walk(self, segments, inside=False):
        """[(feature, points)] in the local frame, from the end of setup 1 to the other."""
        out, highest = [], max((max(r for r, _ in _points(s)) for s in segments), default=0)
        for s in segments:
            points, (top, steep), waist = _points(s), _bulge(s) or (None, 0), _throat(s) if inside else None
            if waist:                                           # two halves, one for each end
                up = s["from"][1] > s["to"][1]
                halves = [p for p in points if (p[1] > waist[1]) == up] + [waist], [waist] + [p for p in points if (p[1] < waist[1]) == up]
                out += [(s.get("feature"), [(r, self.side.z(z)) for r, z in half]) for half in halves]
                continue
            if top:                                             # two halves, where the arc is the widest place or falls too steeply for one tool
                zs = sorted((s["from"][1], s["to"][1]), reverse=True)
                halves = [p for p in points if p[1] > top[1] + EPS] + [top], [top] + [p for p in points if p[1] < top[1] - EPS]
                if top[0] > highest - 0.01 or steep > RULE["profile_fall"]:
                    self.bulges[s.get("feature")] = steep
                    out += [(s.get("feature"), [(r, self.side.z(z)) for r, z in half]) for half in halves if zs[0] >= half[0][1]]
                    continue
            out.append((s.get("feature"), [(r, self.side.z(z)) for r, z in points]))
        return out if self.side.front_first else [(fid, points[::-1]) for fid, points in out[::-1]]

    def _is(self, fid, kinds):
        return fid in self.fs and self.fs[fid]["type"] in kinds

    def _narrow(self, fid):
        """A groove for a grooving insert, not a wide or V-shaped one whose walls a slim profile insert can follow."""
        if fid not in self.slim:
            pairs = [(a, b) for i, points in self.outer if i == fid for a, b in zip(points, points[1:]) if a != b]
            slopes = [(b[0] > a[0], math.degrees(math.atan2(abs(b[0] - a[0]), abs(b[1] - a[1])))) for a, b in pairs]
            follow = bool(slopes) and max(s for _, s in slopes) <= RULE["vee_slope"]
            if slopes and not follow and pairs[0][0][1] - pairs[-1][1][1] >= RULE["held_groove"]:     # a square wall only where the insert climbs out
                widest = max((r, -z) for _, points in self.outer for r, z in points)
                falls = [s for rises, s in slopes if rises == (pairs[0][0][1] < -widest[1] + EPS)]
                shaped = sum(abs(a[1] - b[1]) for (a, b), (_, s) in zip(pairs, slopes) if 1 < s < RULE["vee_slope"])
                follow = shaped > 2 and max(falls, default=0) <= RULE["profile_fall"]
            self.slim[fid] = self._is(fid, GROOVES) and not follow
        return self.slim[fid]

    def _z(self, n, z):
        """local <-> setup n"""
        return z if n == 1 else -self.length - z

    def _feed(self, n, zs):
        """A local range as part heights, in feeding direction."""
        return [self.side.z(z) for z in sorted(zs, reverse=n == 1)]

    def _split(self, walk, sign):
        """What setup 1 and setup 2 see of a profile, and where they meet: at the end of the radius that both reach."""
        peak = max([sign * r for fid, points in walk if not self._narrow(fid) for r, _ in points] or [sign * r for _, points in walk for r, _ in points])
        k = max((i for i, (_, points) in enumerate(walk) if any(abs(sign * r - peak) < 1e-5 for r, _ in points[1:])), default=0)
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
        hidden = [self._whole_bulge(walk, *run) for run in hidden]
        gone, seen, jobs = {i for ids, span, depth, steep in hidden for i in ids if i not in self.bulges or steep > RULE["profile_fall"]}, list(
            dict.fromkeys(fid for fid, _ in walk)), []
        for fid, points in walk:                                # a step whose far wall only is hidden: its cylinder is not
            a, b = max(z for _, z in points), min(z for _, z in points)
            if fid not in self.bulges and a - b > 0.05 and all(b > max(span) - EPS or a < min(span) + EPS for _, span, *_ in hidden):
                gone.discard(fid)
        cut = [([i], [self.side.z(z) for z in self.fs[i]["z"]], "GROOVE", self._beside([i], walk, sign)) for i in seen if self._is(i, (groove,)) and self._narrow(i)]
        barbs = [([i], zs, "BARB", {"info": {"hand": "left"}}) for (i,), zs, *_ in cut if self._barb(i, walk, sign)]
        cut = [g for g in cut if g[0][0] not in {b[0][0] for b in barbs}]
        for a, b in zip(barbs[-2::-1], barbs[:0:-1]):           # one right behind the other: in one go
            if max(b[1]) > min(a[1]) - EPS:
                a[0].extend(b[0])
                a[1][:] = [max(a[1]), min(b[1])]
                barbs = [g for g in barbs if g is not b]
        for (fid, _), (rim, points) in zip(walk, walk[1:]):     # an edge that rises from a groove: an insert would leave its nose in the corner
            own = next((g for g in cut if g[0][0] == fid), None)
            if own and rim not in gone and rim not in own[0] and self._is(rim, ("od_chamfer", "od_fillet", *EDGES)) and sign * points[0][0] < sign * points[-1][0] - EPS:
                gone.add(rim)
                own[0].append(rim)
                own[1][:] = [max(own[1] + [self.side.z(z) for _, z in points]), min(own[1] + [self.side.z(z) for _, z in points])]
                own[3].update(self._beside(own[0], walk, sign))
        for ids, span, depth, steep in hidden:
            if any(set(ids) <= set(b[0]) for b in barbs):
                continue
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
            elif self._mixed(walk, ids, span, sign, depth):
                jobs += self._mixed(walk, ids, span, sign, depth)
            else:
                info = {"recess": True, "width": num(width), "depth": num(depth)}
                jobs.append((sorted(ids, key=list(self.fs).index), span, "RECESS", {"info": info}))
        # a groove right beside a slope is cut before it, so that the slim insert gets down to the end of the slope
        beside = [g for g in cut if any(j[2] == "WAIST" and min(g[1]) < max(j[1]) + EPS and max(g[1]) > min(j[1]) - EPS for j in jobs)]
        listed = [i for i in self.fs if i in seen and i not in gone and self._is(i, kinds) and not end_of(self.fs[i], self.length)]
        return listed, beside + jobs + [g for g in cut if g not in beside] + barbs

    def _barb(self, fid, walk, sign):
        """Has a hollow a square shoulder on the side where the tool comes in, and only slopes behind it? Then a left-hand tool
        that feeds the other way follows it."""
        pairs = [(a, b) for i, points in walk if i == fid for a, b in zip(points, points[1:]) if a != b]
        slopes = [(sign * (b[0] - a[0]) > EPS, math.degrees(math.atan2(abs(b[0] - a[0]), abs(b[1] - a[1])))) for a, b in pairs]
        long = sum(abs(a[1] - b[1]) for (a, b), (rises, s) in zip(pairs, slopes) if rises and s > 1)
        return sign > 0 and long > 2 and any(not rises and s > RULE["vee_slope"] for rises, s in slopes) and all(
            s <= RULE["profile_fall"] for rises, s in slopes if rises) and not self.failed(("od_rough", "od_finish"), fid, hand="left")

    def _mixed(self, walk, ids, span, sign, depth):
        """[groove jobs] of a hollow with a square wall at one end and slopes at the other: the flat floor beside the wall
        with a grooving insert, then the slopes with one that follows them. [] if it is not such a hollow."""
        low, high = sorted(span)
        parts = [(i, a, b, math.degrees(math.atan2(abs(b[0] - a[0]), abs(b[1] - a[1])))) for i, points in walk if i in ids
                 for a, b in zip(points, points[1:]) if a != b and min(a[1], b[1]) > low - EPS and max(a[1], b[1]) < high + EPS]
        shaped = [p for p in parts if 1 < p[3] <= RULE["vee_slope"]]
        if sum(abs(p[1][1] - p[2][1]) for p in shaped) < 2:
            return []
        out, left = [], [tuple(sorted(span, reverse=True))]
        for run in (parts, parts[::-1]):
            walls = list(itertools.takewhile(lambda p: p[3] > RULE["vee_slope"], run))
            floor = list(itertools.takewhile(lambda p: p[3] < 1, run[len(walls):]))
            zs = [z for p in walls + floor for z in (p[1][1], p[2][1])]
            if walls and floor and max(zs) - min(zs) >= 1:
                rs = [sign * r for p in walls + floor for r in (p[1][0], p[2][0])]
                size = {"width": num(max(zs) - min(zs)), "depth": num(depth), "reach": num(max(rs) - min(rs))}
                out.append((list(dict.fromkeys(p[0] for p in walls + floor)), sorted((max(zs), min(zs)), reverse=True), "RECESS", {"info": {"recess": True, **size}}))
                left = _without(left[0], [(max(zs), min(zs))])
        if not out or len(left) != 1:
            return []
        rest = list(dict.fromkeys(p[0] for p in shaped))
        return [*out, (sorted(rest, key=list(self.fs).index), list(left[0]), "WAIST", {})]

    def _whole_bulge(self, walk, ids, span, depth, steep):
        """A bulge whose far side falls too steeply for the outside tool is left to the slim insert that cuts the hollow behind it."""
        steep = max(steep, *(self.bulges.get(i, 0) for i in ids))
        if steep > RULE["profile_fall"]:
            zs = [z for i, points in walk if i in ids and i in self.bulges for _, z in points]
            order = max if span[0] >= span[1] else min
            span = [order([span[0], *zs]), (min if order is max else max)([span[1], *zs])]
        return ids, span, depth, steep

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

    def _follow(self, ops, n, kind, ids, zs, more, name):
        zone = self._feed(n, zs)[::-1 if name == "BARB" else 1]
        ops.add(n, f"{kind}_rough", f"{name}_ROUGH", ids, "turn", z_range=zone, leave=dict(RULE["leave"]), **more)
        ops.add(n, f"{kind}_finish", f"{name}_FINISH", ids, "turn", z_range=list(zone), **more)

    def _outside(self):
        parts, meet = self._split(self.outer, 1)
        if self.whole:
            last = next((k for k in range(len(self.outer), 0, -1) if not self._is(self.outer[k - 1][0], ("od_chamfer", "od_fillet"))
                         and self.outer[k - 1][0] not in self.ends[2]), 0)
            meet = self.outer[last][1][0][1] if last < len(self.outer) else -self.length
            parts = {1: self.outer[:last], 2: [(fid, points[::-1]) for fid, points in self.outer[last:][::-1]]}
        self.steps, self.od, self.od_grooves = parts[1], {}, {}
        for n in (1, 2):
            self.od[n], self.od_grooves[n] = self._surfaces(n, parts[n], 1, OUTSIDE, "od_groove", RULE["recess_depth"])
        done = {i for ids, *_ in self.od_grooves[1] for i in ids}
        self.od_grooves[2] = [g for g in self.od_grooves[2] if not done & set(g[0])]
        self.cut_end = {1: meet - RULE["overlap"], 2: meet if self.od[2] or self.od_grooves[2] else -self.length}
        ahead = {n: [self._z(n, z) - RULE["waist_room"] for _, zs, name, _ in self.od_grooves[n] if name == "WAIST" for z in zs] for n in (1, 2)}
        self.low[1] += ahead[1]                                 # the holder of the insert that follows a hollow leans forward
        self.ahead = ahead[2]
        self.reach = max([self.cut_end[2], *(z for _, zs, *_ in self.od_grooves[2] for z in zs)])      # how far setup 2 works towards the grip

    # ---- bores

    def _inside(self):
        """Every bore is drilled first, right through if it is open at both ends, then bored from the side that sees it."""
        self.bore_jobs, runs = {1: [], 2: []}, []                # (type, name, features, the rest)
        for w in self.inner:                                    # two blind bores are two runs
            if runs and math.dist(runs[-1][-1][1][-1], w[1][0]) < 0.01:
                runs[-1].append(w)
            else:
                runs.append([w])
        self.cuts_in_bores = []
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
                while run and min(r for r, _ in run[-1][1]) < EPS:      # a face across the axis at an end that is open closes only the drawing
                    run = run[:-1]
                while run and min(r for r, _ in run[0][1]) < EPS:
                    run = run[1:]
                if not run:
                    continue
                back = [(fid, points[::-1]) for fid, points in run[::-1]]
                if run[0][1][0][0] < min(r for _, points in back for r, _ in points[:-1]) - EPS:
                    # it widens from the first end on: setup 2 sees it all
                    self._bore(2, back, [], -self.length)
                    continue
                parts, meet = self._split(run, -1)
                self._bore(1, parts[1], parts[2], meet)
            else:
                n = 1 if opens[0] else 2
                self._bore(n, run if n == 1 else [(fid, points[::-1]) for fid, points in run[::-1]])

    def _bore(self, n, near, far=None, meet=None):
        """near: what setup n sees of the bore; far: what is left for the other setup if the bore goes through."""
        through = far is not None
        floor = near[-1][0] if not through and self._cup(near) else None            # of a taper that ends there; milled or drilled like that of a bore
        if not through and not floor and not any(self._is(i, ("bore",)) for i, _ in near):       # only the edge of a hole that is drilled by itself
            dish = {fid for fid, points in near if min(r for r, _ in points) < EPS and self._is(fid, ("id_fillet",))
                    and max(points)[1] != min(points)[1]}       # not the line that only closes the profile
            for fid in dish:
                self._dish(n, fid, near)
            for fid, points in near:
                if fid in dish or max(points)[1] == min(points)[1] and (min(points)[0] < EPS or self._is(fid, ("id_chamfer",))):
                    continue
                if self._is(fid, ("id_chamfer",)):
                    self._sink(n, fid, points)
                elif fid:
                    self._turn_edge(n, fid, points)
            return
        smallest = 2 * min(r for fid, points in near for r, _ in points if r > EPS and not self._narrow(fid))
        if not through:                                         # not the edge of a rounded floor
            smallest = min((self.fs[i]["dia"] for i, _ in near if self._is(i, ("bore",)) and "dia" in self.fs[i]), default=smallest)
        smallest -= 0.5 if floor else 0                         # the bar that comes after it rounds the corner a little
        rounding = next((i for i, points in near if self._is(i, ("id_fillet",)) and any(r < smallest / 2 - EPS for r, _ in points)
                         and any(r > smallest / 2 - 0.01 for r, _ in points)), None)
        owner = floor or next((i for i, _ in near if self._is(i, ("bore",)) and abs(self.fs[i].get("dia", 0) - smallest) < 0.01),
                     next((i for i, _ in near if i), None))
        point = None if through else self._point(near, smallest)
        near, cone = [p for p in near if p[0] != point] if point else near, near[-1][1]
        mill = not through and not point and (floor or self._is(owner, ("bore",)))       # a bar has no room to face a floor to its centre
        edge = next((k for k, (i, points) in enumerate(near) if mill and self._is(i, EDGES) and max(points)[0] < smallest / 2 - EPS
                     and i != rounding), None)
        sunk = [p for p in near[edge:] if self._is(p[0], EDGES)] if edge else []      # of a smaller hole in the floor: countersunk
        near = near[:edge]
        most = RULE["deep_bore"] if smallest >= RULE["min_bored"] else MILL["deep_hole"]
        deep_bore = through and smallest <= RULE["max_drilled"] and (
            self.length > smallest * most or self.failed(("drill", "id_rough", "id_finish"), owner))
        round_ = self._is(owner, ("bore",)) and abs(self.fs[owner].get("dia", 0) - smallest) < 0.01     # else the narrowest place is on a cone or an arc:
        to_size = point or through and round_ and (smallest < RULE["min_bored"] or deep_bore)           # a smaller drill, and a bar for the shape
        flat_floor = None
        halves = deep_bore and not self.failed(("drill",), owner, None, half=True)
        if halves:
            end = self.length / 2 + MILL["halves_meet"]
            dia, deep = num(smallest) if to_size else self._pilot(smallest), end
            end = end if to_size else self.length + RULE["bore_overrun"]
        elif through:
            end = self.length + RULE["bore_overrun"]
            dia = num(smallest) if to_size else self._pilot(smallest)
            deep = end if to_size else end + RULE["bar_overrun"][0]
        elif mill and not rounding and self._sized(n, owner, smallest, max(-self._z(n, z) for _, points in near for _, z in points) + self.start[n]):
            end = max(-self._z(n, z) for _, points in near for _, z in points)
            dia, deep = num(smallest), end - tip(smallest)
            flat_floor = self._flat_floor(n, owner, -deep, -end, dia)
        elif point:                                             # drawn with the cone that a drill leaves
            end = deep = max(-self._z(n, z) for i, points in near if i == owner for _, z in points)
            dia = num(smallest)
        else:                                                   # the tip stays above the floor of a blind bore
            end = max(-self._z(n, z) for _, points in near for _, z in points)
            dia = next((d for d in range(min(RULE["max_pilot"], math.floor(smallest - 2)), 9, -1) if end + self.start[n] - tip(d) - 0.5 >= 2), 0)
            deep = end - tip(dia) - 0.5
            if not dia and not mill:
                self.why.update(dict.fromkeys((i for i, _ in near), "This blind bore is too small or too shallow to be drilled for a boring bar."))
                return
        name = "AXIAL_DRILLING" if to_size or flat_floor else "BORE_DRILLING"
        if dia:
            for m in (1, 2) if halves else (n,):
                info = {"at": [[0, 0, self.side.z(self._z(m, self.start[m]))]], **({"half": True} if halves else {}),
                        **({"point": _tip_angle(cone)} if point else {})}
                self.bore_jobs[m].insert(0 if halves else len(self.bore_jobs[m]), (
                    "drill", name, [owner, *([point] if point else [])], {"top": self.start[m], "bottom": num(-deep), "dia": dia, "info": info}))
                self.low[m].append(-deep - tip(dia) - MILL["drill_clearance"])
        sized = {owner} if to_size else set()
        if flat_floor:
            self.bore_jobs[n].append(flat_floor)
            self.low[n].append(-end - MILL["cutter_clearance"])
            sized, mill = {owner}, False
        if mill and rounding and self.fs[rounding]["corner_r"] > smallest / 2 - 1:        # a ball socket: its wall, then the ball
            depth = max(-self._z(n, z) for i, points in near if i == rounding for _, z in points) - self.fs[rounding]["corner_r"]
            sized, mill = {owner, rounding}, False
            if depth > EPS:
                self._bore_mill(n, owner, None, self.start[n], -depth, smallest)
            self._dish(n, rounding, near)
        if mill:
            sized = {owner} | ({rounding} if rounding else set())
            self._bore_mill(n, owner, rounding, self.start[n], -end, smallest)
            self.low[n].append(-end - MILL["cutter_clearance"])
        shared = through and not to_size and (self.length > RULE["long_bore"] or self.failed(("id_rough", "id_finish"), owner)) and near[-1][0] == owner
        if shared:                                              # the longest cylinder of the bore half from each end
            middle, r = -self.length / 2, smallest / 2
            (first, z0), end_z = near[-1][1][0], near[-1][1][-1][1]
            shared = min(z0, end_z) < middle < max(z0, end_z)
            if shared:
                near = [*near[:-1], (owner, [*[p for p in near[-1][1] if (p[1] - middle) * (z0 - middle) > 0], (r, middle + (1 if z0 < middle else -1))])]
                far = [*(far or []), (owner, [(r, end_z), (r, middle + (1 if z0 > middle else -1))])]
        for m, walk in ((n, near), (3 - n, far or [])):
            ids, grooves = self._surfaces(m, walk, -1, INSIDE, "id_groove", RULE["recess_depth_inside"])
            ids = [i for i in ids if i not in sized]
            if ids and ((smallest if mill else dia) < RULE["min_bar"] or self.start[m] < -EPS or any(self.failed(("id_rough", "id_finish"), i, self.side.matrix[m][2][2] > 0) for i in ids)):
                past = None if m != n or not through or to_size else -end if all(self._is(i, EDGES) for i, _ in far) else meet - 1
                ids = self._milled(m, [p for p in walk if p[0] in ids], past)
            if ids:
                stop = min(self._z(m, z) for fid, points in walk if fid in ids for _, z in points)
                if m == n and through and not to_size and not shared:          # past the smallest bore, or right out of the part
                    stop = -end if all(self._is(i, EDGES) for i, _ in far) else meet - 1
                zone = [self.side.z(self._z(m, self.start[m])), self.side.z(self._z(m, stop))]
                big = not all(self._is(i, EDGES) and max(points)[0] - min(points)[0] <= RULE["finished_edge"] for i, points in walk if i in ids)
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

    def _cup(self, near):
        """Is this a tapered hollow with a flat floor of its own, and no hole goes on from there?"""
        fid, points = near[-1]
        return self._is(fid, ("face", "flat_face")) and min(points)[0] < EPS and max(points)[1] == min(points)[1] and not any(
            self._is(i, ("bore",)) for i, _ in near) and any(self._is(i, ("id_taper", "id_fillet")) for i, _ in near) and not any(
            f["type"] == "hole" and axial(f) and any(math.hypot(*p[:2]) < EPS for p in f.get("at", [])) for f in self.fs.values())

    @staticmethod
    def _pilot(narrow):
        """The drill before a boring bar: so much smaller that the bar has something to cut, and wide enough to let it in."""
        return min(RULE["max_pilot"], next((d for d in (math.floor(narrow - 2), math.floor(2 * (narrow - 0.8)) / 2) if d >= RULE["min_bar"]),
                                           math.floor(5 * (narrow - 0.4)) / 5))

    def _dish(self, n, fid, near):
        """A hollow that closes on the axis in an arc: no bar gets in, a ball does."""
        d, zs = [0.0, 0.0, -1.0 if (n == 1) == self.side.front_first else 1.0], [z for i, points in near if i == fid for _, z in points]
        top = max(zs) if n == 1 else min(zs)
        for m, cut in self.live.surfaces({**self.fs[fid], "type": "freeform_surface", "dir": d, "at": [[0, 0, self.side.z(top)]]}, [d]):
            if cut.kind in ("area_rough", "surface_finish"):    # it has neither a floor nor a foot
                self.cuts_in_bores.append((m, cut))
            if cut.kind == "surface_finish" and cut.top - cut.bottom > 0.5 * self.fs[fid]["corner_r"]:         # so deep that it gets steep above
                steep = num(cut.top - 0.4 * self.fs[fid]["corner_r"])
                self.cuts_in_bores.append((m, replace(cut, rank=cut.rank + 0.1, kind="waterline_finish", name="STEEP_FINISH", bottom=steep,
                                                      more={"info": {"faces": self.fs[fid]["faces"], "floor_r": 0}})))

    def _sized(self, n, bore, dia, deep):
        """Is this blind bore with a flat floor drilled to its size?"""
        return is_drilled(dia, deep, True, lambda kind, floor: self.failed((kind,), bore, self.side.matrix[n][2][2] > 0, **(
            {"pilot": None} if kind == "drill" else {"drilled": num(dia) if floor else None})))

    def _flat_floor(self, n, bore, top, low, dia):
        return "bore_mill", "FLAT_FLOOR", [bore], {"top": num(top), "bottom": num(low), "dia": num(dia), "info": {
            "at": [[0, 0, self.side.z(self._z(n, self.start[n]))]], "drilled": num(dia), "mouth": num(self.start[n])}}

    def _point(self, near, dia):
        """The cone at the bottom of a blind bore if it is the one that a drill of this diameter leaves, or None."""
        fid, points = near[-1]
        fits = self._is(fid, ("id_chamfer",)) and min(points)[0] < EPS and abs(max(points)[0] - dia / 2) < 0.01 and dia <= RULE["max_pilot"]
        return fid if fits and _tip_angle(points) else None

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

    def _bore_mill(self, n, bore, foot, top, low, dia, cone=None):
        """A flat-bottomed bore, drilled if it is deep or ends in the `cone` of a drill, else milled; its rounded foot with a bull-nose cutter, or in steps if there is none that goes into the bore."""
        ids, info = sorted([bore, foot] if foot else [bore]), {"at": [[0, 0, self.side.z(self._z(n, top))]]}
        job = lambda low, dia, **more: self.bore_jobs[n].append((      # noqa: E731
            "bore_mill", "BORE_MILL", ids, {"top": num(top), "bottom": num(low), "dia": num(dia), "info": {**info, **more}}))
        r = self.fs[foot]["corner_r"] if foot else 0
        cone, angle = cone or (None, None)
        if cone or not foot and self._sized(n, bore, dia, self.start[n] - low):
            deep = low if cone else low + tip(dia)
            self.bore_jobs[n].append(("drill", "AXIAL_DRILLING", [bore, *([cone] if cone else [])], {
                "top": num(top), "bottom": num(deep), "dia": num(dia), "info": {**info, **({"point": angle} if cone else {})}}))
            self.low[n].append(deep - tip(dia) - MILL["drill_clearance"])
            if not cone:
                self.bore_jobs[n].append(self._flat_floor(n, bore, deep, low, dia))
            return None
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
        cones = {}
        for (fid, points), (cone, own) in zip(walk, walk[1:]):  # the end of a bore as a drill leaves it, with a smaller hole going on
            if self._is(fid, ("bore",)) and self._is(cone, ("id_chamfer", "id_taper")) and abs(max(own)[0] - points[-1][0]) < 0.01 and _tip_angle(
                    own) and max(own)[0] <= MILL["max_sized"] / 2:
                cones[fid] = cone, _tip_angle(own)
        for fid, points in sorted(walk, key=lambda p: not self._is(p[0], ("bore",))):       # an edge comes after the bore that it leads into
            if fid in feet.values() or fid in [i for i, _ in cones.values()]:
                continue
            low = min(self._z(n, z) for i, own in walk if i == fid for _, z in own)
            if past is not None and fid == next((i for i, _ in walk[::-1] if self._is(i, ("bore",))), None):
                low = min(low, past)
            if self._is(fid, ("bore",)) and low > top - EPS:
                continue
            if self._is(fid, ("bore",)) and "dia" in self.fs[fid]:
                self._bore_mill(n, fid, feet.get(fid), top, low, self.fs[fid]["dia"], cones.get(fid))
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
        fs = [f for f in self.fs.values() if f["id"] not in on_profile and (f["type"] not in GROOVES or "dir" in f and any(
            math.hypot(*np.subtract(p, np.multiply(np.dot(p, f["dir"]), f["dir"]))) > EPS for p in f["at"])) and not end_of(f, self.length)]
        flat = [{**f, "dir": [-v for v in f["normal"]]} for f in fs if f["type"] == "flat_face" and "normal" in f]
        fs = [f for f in fs if f["type"] not in ("flat_face", *OUTSIDE, *INSIDE)] + flat         # a groove here lies off the axis
        for n, cut in self.cuts_in_bores:
            self.cuts[n].append(cut)
            self.low[n].append(cut.low)
        done, rims = set(), []                                  # rims: (high, low, setup) of flanges that are cut to their shape there
        for members, cuts in self._outlined(fs):
            done |= {f["id"] for f in members}
            for n, cut in cuts:
                self.cuts[n].append(cut)
                self.low[n].append(cut.low)
            zs = [self.side.z(p[2]) for f in members for p in self.live._corners(f)]
            rims.append((max(zs), min(zs), cuts[0][0]))
            if cuts[0][0] == 1:
                self.occupied.append((max(zs), min(zs)))
        for f in sorted((from_end(at_mouth(f, self.live.part["faces"]), self.live.part["faces"], self.length) for f in fs), key=lambda f: (f["type"] == "hole", "parent" in f, -f.get("dia", 0))):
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
                if not axial(f):                                # into the rim of a flange once that has its shape
                    late = max((n for a, b, n in rims for p in f["at"] if b < self.side.z(p[2]) < a), default=1)
                    ways = [n for n in ways if n >= late] or ways
                if not ways:
                    raise Refuse("No setup reaches this direction.")
                beside = [g for g in fs if axial(f) and axial(g) and {f["type"], g["type"]} <= {"boss", "flat_face"} and self.live.options(g) == ways]
                done |= {g["id"] for g in beside}
                made = self.live.around(beside, ways[0]) if beside else self.live.plan(f, ways[0])
            except Refuse as why:
                self.why[f["id"]] = str(why)
                continue
            made = [*made, *([*self._sunk_flat(f), *self._ground(f)] if f["type"] == "flat" else [])]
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

    def _outlined(self, fs):
        """[(features, cuts)] of flanges whose rim is not round: all the upright walls round one are cleared from the end in one go."""
        rings, out, faces = {}, [], self.live.part["faces"]
        for f in fs:
            own = [g for g in faces if g["id"] in f["faces"]]
            if own and f["type"] in ("angled_face", "freeform_surface", "fillet", "flat") and all(
                    g["surface"] == "cylinder" and abs(g["axis"][2]) > 0.9999 or g["surface"] == "plane" and abs(g["normal"][2]) < 1e-4 for g in own):
                rings.setdefault((round(min(g["box"][0][2] for g in own), 1), round(max(g["box"][1][2] for g in own), 1)), []).append((f, own))
        for (low, high), members in rings.items():
            own = [g for _, gs in members for g in gs]
            waste = [g for g in own if g.get("outward") or g["surface"] == "plane" and np.dot(g["normal"], g["origin"]) > EPS]
            if high - low > RULE["deep_rim"] or len(members) < 3 or 2 * len(waste) < len(own) or any(f["type"] == "flat" for f, _ in members) and all(f["type"] == "flat" for f, _ in members):
                continue
            nearest = min(min(np.dot(g["normal"], g["origin"]) if g["surface"] == "plane" else abs(math.hypot(*g["origin"][:2]) - g["radius"]) for g in waste),
                          self.radius)
            for n in (1, 2) if self.early else (2, 1):          # held by the finished other side rather
                top = self._depth(n, high if self.live.tilt(n, [0, 0, -1.0]) < 0 else low)
                bottom = top - (high - low)
                before = lambda level: max((r for _, points in self.outer for r, z in points if self._z(n, z) > level + 0.05), default=0)      # noqa: E731
                if before(top) > nearest:                       # perhaps only the broken edge of the flange itself
                    top += max((f.get("width", f.get("corner_r", 0)) for f in self.fs.values() if f["type"] in ("chamfer", "fillet") and axial(f)), default=0)
                if before(top) > nearest or n == 1 and -bottom > -self.cut_end[1]:
                    continue
                through = max((r for _, points in self.outer for r, z in points if abs(self._z(n, z) - bottom + 1) < 1), default=0) < nearest
                deep, ids, plane = bottom - (MILL["overcut"] if through else 0), [f["id"] for f, _ in members], {"B": 0, "C": 0}
                hollow = [g["radius"] for g in own if g["surface"] == "cylinder" and not g.get("outward")]
                kinds = [("ROUGH", AREA_ROUGH, {"leave": {**MILL["leave"], **({"floor": 0} if through else {})}}), ("FINISH", AREA_FINISH, {})]
                cuts = [(n, Cut(rank, f"area_{k.lower()}", f"AREA_{k}", ids, plane, top, deep, deep - MILL["cutter_clearance"], dict(more))) for k, rank, more in kinds]
                if hollow and min(hollow) < 12:
                    cuts += [(n, Cut(c.rank + 0.1, c.kind, c.name.replace("AREA", "AREA_REST"), ids, plane, c.top, c.bottom, c.low,
                                     {**c.more, "info": {"gap": num(2 * min(hollow) + 0.1)}})) for _, c in cuts]
                out.append(([f for f, _ in members], cuts))
                break
        return out

    def _ground(self, f):
        """A floor across the axis that goes on past the flats, between what is left standing: a tool from the side never gets there."""
        out = []
        for g in self.live.part["faces"]:
            if g["id"] not in f["faces"] or g["surface"] != "plane" or abs(g["normal"][2]) < 0.9999:
                continue
            corners = np.array([[g["box"][i][0], g["box"][j][1]] for i in (0, 1) for j in (0, 1)])
            sides = [np.array(v[:2]) for v in f.get("info", {}).get("normals", [np.multiply(f.get("dir", [0, 0, 0]), -1)])]
            if any((corners @ v).min() > np.dot(at[:2], v) - f["depth"] - 0.5 for v, at in zip(sides, f["at"])):
                continue
            n = 1 if self.live.tilt(1, np.multiply(g["normal"], -1)) < 0 else 2
            plane, view = self.live.view(n, np.multiply(g["normal"], -1))
            seen, bottom = np.array([view([*p, g["origin"][2]]) for p in corners]), num(self._depth(n, g["origin"][2]))
            info = {"limit": [num(v) for v in (*(seen.min(0)[:2] - MILL["into_raw"]), *(seen.max(0)[:2] + MILL["into_raw"]))]}
            out += [(n, Cut(rank, f"area_{kind.lower()}", f"FLOOR_{kind}", [f["id"]], plane, 0.0, bottom, bottom - MILL["cutter_clearance"], {"info": dict(info), **more}))
                    for rank, kind, more in ((AREA_ROUGH, "ROUGH", {"leave": dict(MILL["leave"])}), (AREA_FINISH, "FINISH", {}))]
        return out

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
        self.shaped = False
        self.grip = self._grip()
        if not self.grip and self.ahead:                        # perhaps the insert that leans back will do
            self.ahead = []
            self.grip = self._grip()
        spare = num(-length - self.stock_end)
        notes.append(f"Stock is a {self.dia:g} mm round bar, {num(allowance - self.stock_end):g} mm long: {allowance} mm to face at the "
                     f"{side.first}, {spare:g} mm at the {side.second}, {num(self.dia / 2 - self.radius):g} mm per side on the largest diameter.")
        if spare > 2 * allowance:
            notes.append(f"The {spare:g} mm at the {side.second} are there to hold the bar and to keep the tools clear of the chuck; saw most of it "
                         "off before setup 2, and shorten the first facing cut to match.")
        notes.append("Setup 1 holds the raw bar in a three-jaw chuck and machines " + (
            f"all but the {side.second} face and its edge, as there is too little to hold the part by for more." if self.whole else
            f"the {side.first} end past the largest diameter."))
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
        limit, found, margin = -self.length - min(self.low[2] + self.ahead + [z - over for z in self.bars[2]], default=0), [], RULE["jaw_margin"] / (2 if tight else 1)
        for r, lands in self._lands(broken):
            for clearance in RULE["jaw_clearance"]:
                lowest = max(limit, self.reach + clearance)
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
        best = max(found)[1] if found else None
        best = best or (self._shaped_grip(limit) if broken == tight else None)
        if not best and self.whole and broken == tight:         # only the last face is left to cut: a thin flange in soft jaws will do
            thin = [(front - back, (False, False, r, [num(front), num(back)], front - back)) for r, lands in self._lands(True) for front, back in lands
                    if front - back >= RULE["least_flange"] - EPS and back >= max(limit, self.reach + RULE["jaw_clearance"][1]) - EPS]
            best = max(thin)[1] if thin else None
        return best

    def _shaped_grip(self, limit):
        """A finished cone, arc or waist for soft jaws that are bored to its shape, where no cylinder can be held."""
        lowest, runs, steep = max(limit, self.reach + RULE["jaw_clearance"][1]), [], math.tan(math.radians(RULE["held_slope"]))
        for fid, points in self.steps:
            for (r0, z0), (r1, z1) in zip(points, points[1:]):
                if z0 - z1 < EPS or abs(r1 - r0) > steep * (z0 - z1) or self._narrow(fid) and z0 - z1 < RULE["held_groove"]:
                    runs.append([])
                    continue
                if not runs or not runs[-1] or abs(runs[-1][-1][2] - z0) > EPS or abs(runs[-1][-1][0] - r0) > 0.3:
                    runs.append([])
                runs[-1].append((r1, z0, z1))
        found = []
        for run in filter(None, runs):
            for free in (self.occupied, []):                    # rather beside what is milled into it
                for front, back in _without((run[0][1], run[-1][2]), free):
                    a, b = front - 0.5, max(back + 0.5, lowest)
                    r = sum(r * (z0 - z1) for r, z0, z1 in run) / (run[0][1] - run[-1][2])
                    if a - b >= max(RULE["least_shaped"], r / 4):
                        found.append((free is self.occupied, a - b, (False, False, r, [num(math.floor(a * 100) / 100), num(math.ceil(b * 100) / 100)], a - b)))
        if not found:
            return None
        self.shaped = True
        return max(found, key=lambda g: g[:2])[2]

    # ---- result

    def quality(self):
        """For choosing the order of the ends: nothing left out, then a sound grip, then a long one if it is not."""
        plan = self.plan()
        lost = self.failed.lost(plan)
        if not self.grip:
            return -lost, False, False, 0
        enough, wide, _, zone, _ = self.grip
        return -lost, enough, wide, 0 if enough else zone[0] - zone[1]

    def plan(self):
        side, ops, notes = self.side, Operations(), [*self.notes, *self._grip_notes()]
        setups = [side.setup(1, "3_jaw_chuck", [self.raw, self.stock_end], "raw bar")]
        if self.grip:
            setups.append(side.setup(2, "3_jaw_chuck", self.grip[3], f"finished {num(2 * self.grip[2]):g} mm diameter" if not self.shaped else
                                     f"finished shape, about {num(2 * self.grip[2]):.3g} mm across, in soft jaws bored to it"))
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
            inside = [c for c in self.centre[n] if c.kind == "chamfer_mill" and c.top < -EPS and self.bore_jobs[n]]        # the bore makes room for these
            for cut in self.centre[n]:
                if not any(cut is s for s in [*sunken, *inside]):
                    ops.add_cuts(n, [cut])
            bores(late=False)
            if self.od[n]:
                ops.add(n, "od_finish", "OD_FINISH", self.od[n], "turn", z_range=list(zone))
            for ids, zs, name, more in self.od_grooves[n]:
                if name in ("WAIST", "BARB"):
                    self._follow(ops, n, "od", ids, zs, more, name)
                    continue
                ops.add(n, "od_groove", f"OD_{name}", ids, "turn", z_range=self._feed(n, zs), **more)
            bores("id_groove", late=False)
            ops.add_cuts(n, clearing)
            for cut in sunken:
                ops.add_cuts(n, [cut])
            bores(late=True)
            ops.add_cuts(n, inside)
            bores("id_groove", late=True)
            ops.add_cuts(n, [c for c in self.cuts[n] if not any(c is a for a in clearing)])
        done = {i for o in ops for i in o["features"]}
        lost = "It is not part of the turned profile." if self.grip else "There is no finished cylinder to hold the part by for the second side."
        not_planned = [{"feature": i, "reason": self.why.get(i, lost)} for i in self.fs if i not in done or i in self.why]
        z = sorted((side.z(RULE["face_allowance"]), side.z(self.stock_end)), reverse=True)
        return clear_of_jaws({"stock": {"form": "round_bar", "dia": self.dia, "z": z}, "setups": setups, "operations": list(ops),
                              "not_planned": not_planned, "notes": notes}, self.length)

    def _grip_notes(self):
        if not self.grip:
            return []
        enough, _, r, zone, contact = self.grip
        held = f"held on the finished {num(2 * r):g} mm diameter, over {num(zone[0] - zone[1]):g} mm of length; use soft jaws."
        if self.shaped:
            held = (f"held on its finished shape, about {num(2 * r):.3g} mm across, over {num(zone[0] - zone[1]):g} mm of length. No cylinder is left "
                    "to hold: use soft jaws bored to the shape, and cut lightly.")
        notes = [f"For setup 2 the part is turned over by hand and {held}"]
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
    def way(first, **more):
        made = Turning(part, features, radius, first, tap, failed, **more)
        return made.quality(), bool(made.grip), made.plan()

    best = best_of([lambda f=f: way(f) for f in (True, False)], itemgetter(0))
    for more in ({"early": True}, {"close": True}, {"whole": True}):
        if not best[1]:
            try:
                best = max(best, best_of([lambda f=f: way(f, **more) for f in (True, False)], itemgetter(0)), key=itemgetter(0))
            except FAULTS:
                pass                                            # the first way stands
    return best[2]
