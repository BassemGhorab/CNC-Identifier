"""What the writer and the reader of G-code share: number format, comment text and arc angles."""
import math
import unicodedata

# canned cycles of the reference programs, by the kind of the neutral cycle; G81 does not occur in them
CYCLES = {"drill": "G83", "peck": "G83", "ream": "G85", "tap": "G84"}
RAPID_FEED = 5000.0                                         # mm/min; G01 at this feed is a rapid between B0 and B90


def num(v):
    """At most 3 decimals, a point on whole numbers and no leading zero: 65. / -.566 / 0."""
    s = f"{round(v, 3) + 0.0:.3f}".rstrip("0")
    if s in ("0.", "-0."):
        return "0."
    return s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s


def plain(v):
    """A tool size for a comment: at most 4 decimals, no point on whole numbers."""
    return f"{v:.4f}".rstrip("0").rstrip(".")


def text(s):
    """Plain ASCII without the characters that would end or split a comment."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join("".join(ch if ch.isprintable() and ch not in "()%|" else " " for ch in s).split())


def sweep(start, end, centre, ccw):
    """(start angle, signed sweep) in the plane (u, v); an arc that ends where it starts is a full circle."""
    a0 = math.atan2(start[1] - centre[1], start[0] - centre[0])
    a1 = math.atan2(end[1] - centre[1], end[0] - centre[0])
    if math.dist(start, end) < 1e-6:
        return a0, math.tau if ccw else -math.tau
    return a0, (a1 - a0) % math.tau if ccw else -((a0 - a1) % math.tau)
