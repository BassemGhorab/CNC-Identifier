"""A fault in one rule must not cost the part. What a failed rule leaves goes on to the later rules, and in the end to the
surfaces that Milled.rest gives; a note names the rule and the fault, so that it is seen and mended."""
import json

from .. import contracts as c
from ..contracts import schemas


def note(rule, error, at=""):
    return f"the rule '{rule}' failed{at}: {type(error).__name__} {error}".rstrip() + "; the faces it leaves are given as surfaces"


def attempt(rule, notes, otherwise, call, *args, **more):
    """The result of a call, or `otherwise` with a note when it throws."""
    try:
        return call(*args, **more)
    except Exception as e:                               # whatever it is: the other rules still have work to do
        notes.append(note(rule, e))
        return otherwise


def sound(feature):
    """True when a feature is complete and within its contract by itself: nothing missing, empty or not a number."""
    f = {k: v for k, v in feature.items() if k not in ("parent", "line", "reach")}
    if f.get("type") in (*schemas.MILLED, "hole") and "at" not in f and f["type"] != "freeform_surface":
        return False
    try:
        json.dumps(f, allow_nan=False)
        c.check("features", {"contract": "features/1", "part": "", "features": [{"id": "F1", **f}], "unrecognised": []})
    except Exception:
        return False
    return True


def only_sound(rule, features, notes):
    good = []
    for f in features:
        if sound(f):
            good.append(f)
        else:
            notes.append(f"the rule '{rule}' made an incomplete {f.get('type', 'feature')} of {', '.join(f.get('faces', []))}; its faces are given as surfaces")
    return good


def one_owner(features, notes):
    """No face in two features: the first one keeps it."""
    seen, out = set(), []
    for f in features:
        own = [i for i in dict.fromkeys(f["faces"]) if i not in seen]
        if len(own) < len(set(f["faces"])):
            notes.append(f"{', '.join(i for i in f['faces'] if i in seen)}: named by two rules, so the first one keeps it")
            f["faces"] = own
        seen.update(own)
        if own:
            out.append(f)
    return out
