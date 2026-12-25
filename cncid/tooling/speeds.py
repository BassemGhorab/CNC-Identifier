"""Speeds, feeds and depths for a chosen tool, from cutting_data.yaml."""
import math

import numpy as np

from .catalogue import cutting_data


def material(name):
    data = cutting_data()
    key = data["aliases"].get(name.strip().lower(), name.strip().lower())
    if key not in data["materials"]:
        raise ValueError(f"No cutting data for material {name!r}. Known: {', '.join(sorted(data['materials']))}.")
    return key, data["materials"][key]


class Speeds:
    def __init__(self, name, data, turn_rpm, mill_rpm):
        self.data, self.turn_rpm, self.mill_rpm, self.shared = data, turn_rpm, mill_rpm, cutting_data()

    def cut(self, job, t):
        kind = t["kind"]
        if kind in ("turn_od", "turn_id", "groove_od", "groove_id", "cutoff"):
            return self._turn(job, t)
        if kind.startswith("thread"):
            rpm = self._rpm(self.data["thread"], job.dia, self.turn_rpm)
            return {"rpm": rpm, "feed": job.pitch, "feed_unit": "mm/rev"}
        if kind in ("drill", "spot_drill", "reamer", "tap"):
            return self._hole(job, t)
        return self._mill(job, t)

    def _rpm(self, vc, dia, top):
        return max(1, round(min(1000 * vc / (math.pi * dia), top)))

    def _slow(self, table, ratio, row="speed"):
        """Factor for a slender tool."""
        return float(np.interp(ratio, self.shared[table]["ratio"], self.shared[table][row]))

    def _turn(self, job, t):
        d = self.data
        if t["kind"] in ("groove_od", "groove_id", "cutoff"):
            (css, feed), depth = d["groove"], min(job.depth, 1.5 * t["width"])      # deeper ones in steps, to break the chip
        else:
            inside, finish = t["kind"] == "turn_id", job.type.endswith("finish")
            row = d["turn"]["bore_" * inside + ("finish" if finish else "rough")]
            css, feed = row[:2]
            left = min(job.op.get("info", {}).get("depth_of_cut", 0.4), t.get("max_depth", 1))
            feed = min(feed, t["nose_r"] / 4) if t["nose_r"] < 0.4 else feed            # a small nose breaks at a big feed
            stiff = min(2, max(1, t["shank_dia"] / 12)) if inside else 1    # a thick bar takes more; own choice
            slim = {55: 0.75, 35: 0.5}.get(t["insert_angle"], 1)            # a sharp point takes less; own choice
            depth = left if finish else min(row[2] * stiff * slim, t["edge_len"] / 2)
        return {"css": css, "max_rpm": self.turn_rpm, "feed": feed, "feed_unit": "mm/rev", "depth_of_cut": round(depth, 3)}

    def _hole(self, job, t):
        turning = job.op["mode"] == "turn"                                  # the part turns, not the tool
        top, dia = self.turn_rpm if turning else self.mill_rpm, t["dia"]
        if t["kind"] == "tap":
            rpm, f, more = self._rpm(self.data["tap"], dia, top), job.pitch, {}
        else:
            insert = t["info"].get("indexable")
            row = self.data["ream" if t["kind"] == "reamer" else "indexable_drill" if insert else "drill"]
            slow = self._slow("slender_drill", (t["stickout"] if t["info"].get("flat") else t["flute_len"]) / dia) if t["kind"] == "drill" else 1
            rpm, more = self._rpm(row["vc"] * slow, dia, top), {}
            f = float(np.interp(dia, [21, 30, 40] if insert else self.shared["drill_dia"], row["f"])) * slow
            if t["kind"] == "drill" and not insert:                         # an indexable drill goes through in one push
                f *= min(1, dia / self.shared["drill_dia"][0])
                if job.depth > 1.5 * dia and not t["info"].get("flat"):
                    more = {"peck": round(max(0.5, row["peck"] * dia * slow), 1)}
        if turning:
            return {"rpm": rpm, "feed": round(f, 3), "feed_unit": "mm/rev", **more}
        return {"rpm": rpm, "feed": round(rpm * f, 2 if t["kind"] == "tap" else 1), "feed_unit": "mm/min", **more}

    def _mill(self, job, t):
        d, dia, finish = self.data, t["dia"], job.type.endswith("finish")
        if t["kind"] == "face_mill":
            m = d["face_mill"]
            rpm = self._rpm(m["vc"], dia, self.mill_rpm)
            return {"rpm": rpm, "feed": round(rpm * m["fz"] * t["flutes"]), "feed_unit": "mm/min",
                    "depth_of_cut": min(m["ap"], job.depth), "stepover": round(0.67 * dia, 1)}
        if t["kind"] == "t_slot_cutter":
            ring = t["info"].get("ring") and not t["info"].get("hss")
            m = d["ring_groove" if ring else "t_slot"]
            fz = float(np.interp(dia, self.shared["ring_dia" if ring else "t_slot_dia"], m["fz"]))
            rpm = self._rpm(m["vc"], dia, self.mill_rpm)
            return {"rpm": rpm, "feed": round(rpm * fz * t["flutes"], 1), "feed_unit": "mm/min", "depth_of_cut": t["width"]}
        if t["kind"] == "dovetail_cutter":                                  # the whole height of the wall at once, in lanes beside each other
            row = "dovetail_hss" if t["info"].get("hss") else "dovetail"
            rpm = self._rpm(d[row]["vc"], dia, self.mill_rpm)
            fz = float(np.interp(dia, self.shared[row + "_dia"], d[row]["fz"]))
            return {"rpm": rpm, "feed": round(rpm * fz * t["flutes"], 1), "feed_unit": "mm/min", "depth_of_cut": round(job.high, 3), "stepover": round(0.1 * dia, 2)}
        m, info, ratio = d["end_mill"], t["info"], t["info"].get("reach", dia) / dia
        slow, less = (self._slow("slender", ratio, row) for row in ("speed", "cut"))
        fz = float(np.interp(dia, self.shared["feed_dia"], m["fz"])) * min(1, dia / 3) * slow * (self.shared["finish_fz"] if finish else 1)
        vc = m["vc"][finish] * slow * (self.shared["hss"] if info.get("hss") else 1)
        if info.get("plunge_only"):                                         # countersinks are HSS too
            vc = d["drill"]["vc"] / 2
        rpm = self._rpm(vc, dia, self.mill_rpm)
        feed = rpm * fz * t["flutes"]
        out = {"rpm": rpm, "feed": round(feed, 1), "feed_unit": "mm/min", "plunge_feed": round(feed * self.shared["plunge"], 1)}
        if job.type == "chamfer_mill":
            return {**out, "depth_of_cut": round(job.chamfer, 3)}
        step = job.op.get("info", {}).get("step")
        if job.type == "surface_finish":
            h = self.shared["scallop"]
            return {**out, "stepover": step or math.floor(200 * math.sqrt(dia * h - h * h)) / 100}
        if job.type == "waterline_finish":
            return {**out, "depth_of_cut": step or self.shared["level"]}
        if finish:
            ap, ae = min(t["flute_len"], dia if job.sharp else 2 * dia if ratio > 3.5 else 1e9), dia / 2
        else:
            ap, ae = min(m["ap"] * less * dia, t["flute_len"]), m["ae"] * less * dia
            if t["kind"] == "ball_mill":
                ap = min(ap, 0.1 * dia)
        if t["corner_r"] and job.depth > ap and t["kind"] == "bull_mill":   # the next pass must also clear the round foot of this one
            ap = min(ap, max(0.2 * dia, t["flute_len"] - 2 * t["corner_r"]))
        return {**out, "depth_of_cut": round(min(ap, job.depth), 3), "stepover": round(ae, 2)}
