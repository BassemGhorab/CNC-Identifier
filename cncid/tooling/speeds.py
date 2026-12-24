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

    def _turn(self, job, t):
        d = self.data
        if t["kind"] in ("groove_od", "groove_id", "cutoff"):
            (css, feed), depth = d["groove"], job.depth
        else:
            inside, finish = t["kind"] == "turn_id", job.type.endswith("finish")
            row = d["turn"]["bore_" * inside + ("finish" if finish else "rough")]
            css, feed = row[:2]
            left = job.op.get("info", {}).get("depth_of_cut", 0.4)
            depth = left if finish else min(row[2], t["edge_len"] / 2)
        return {"css": css, "max_rpm": self.turn_rpm, "feed": feed, "feed_unit": "mm/rev", "depth_of_cut": round(depth, 3)}

    def _hole(self, job, t):
        turning = job.op["mode"] == "turn"                                  # the part turns, not the tool
        top, dia = self.turn_rpm if turning else self.mill_rpm, t["dia"]
        if t["kind"] == "tap":
            rpm, f, more = self._rpm(self.data["tap"], dia, top), job.pitch, {}
        else:
            row = self.data["ream" if t["kind"] == "reamer" else "drill"]
            rpm, f, more = self._rpm(row["vc"], dia, top), float(np.interp(dia, self.shared["drill_dia"], row["f"])), {}
            if t["kind"] == "drill":
                f *= min(1, dia / self.shared["drill_dia"][0])
                if job.depth > 1.5 * dia:
                    more = {"peck": round(max(0.5, row["peck"] * dia), 1)}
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
            m = d["t_slot"]
            fz = float(np.interp(dia, self.shared["t_slot_dia"], m["fz"]))
            rpm = self._rpm(m["vc"], dia, self.mill_rpm)
            return {"rpm": rpm, "feed": round(rpm * fz * t["flutes"], 1), "feed_unit": "mm/min", "depth_of_cut": t["width"]}
        m, long = d["end_mill"], self.shared["long"] if t["info"].get("long") else dict.fromkeys(("vc", "fz"), 1)
        fz = float(np.interp(dia, self.shared["feed_dia"], m["fz"])) * min(1, dia / 3) * long["fz"] * (self.shared["finish_fz"] if finish else 1)
        hss = t["kind"] == "chamfer_mill" and t["info"].get("plunge_only")  # countersinks are HSS
        rpm = self._rpm(d["drill"]["vc"] / 2 if hss else m["vc"][finish] * long["vc"], dia, self.mill_rpm)
        feed = rpm * fz * t["flutes"]
        out = {"rpm": rpm, "feed": round(feed, 1), "feed_unit": "mm/min", "plunge_feed": round(feed * self.shared["plunge"], 1)}
        if t["kind"] == "chamfer_mill":
            return {**out, "depth_of_cut": round(job.chamfer, 3)}
        ap = t["flute_len"] if finish else min(long.get("ap", m["ap"]) * dia, t["flute_len"])
        if t["kind"] == "ball_mill" and not finish:
            ap = min(ap, 0.1 * dia)
        ae = dia / 2 if finish else min(long["ae"] if "ae" in long else m["ae"], 1) * dia
        return {**out, "depth_of_cut": round(min(ap, job.depth), 3), "stepover": round(ae, 2)}
