"""The contracts: what each stage writes and the next one reads. Every stage calls check() on what it returns."""
import json
from pathlib import Path

import jsonschema

from . import frames, schemas
from .part import Part

__all__ = ["ContractError", "Part", "check", "check_records", "check_chain", "frames", "load", "save", "schemas"]


class ContractError(ValueError):
    """A file or a stage result does not follow its contract."""


_VALIDATORS = {}


def _errors(data, schema, where):
    check = _VALIDATORS.setdefault(id(schema), jsonschema.Draft202012Validator(schema))    # the schemas live as long as we do
    if check.is_valid(data):
        return []
    found = check.iter_errors(data)
    return [f"{where}{''.join(f'[{p!r}]' for p in e.absolute_path)}: {e.message[:300]}" for e in found]


def _raise(errors):
    if errors:
        raise ContractError("\n".join(errors[:20]))


def check(kind, data):
    """Validate one of 'part', 'features', 'plan', 'tools', 'verify'; returns the data so that calls can be chained."""
    _raise(_errors(data, schemas.FILES[kind], kind))
    return data


def check_records(records):
    """Validate a neutral toolpath, including the order of its records."""
    errors, state, tool, setups, tools = [], "start", None, set(), set()
    for i, r in enumerate(records):
        kind = r.get("rec")
        if kind not in schemas.RECORDS:
            errors.append(f"record {i}: unknown rec {kind!r}")
            continue
        errors += _errors(r, schemas.RECORDS[kind], f"record {i} ({kind})")
        if kind == "program" and i or i == 0 and kind != "program":
            errors.append(f"record {i}: the file must start with its only program record")
        elif kind == "setup":
            setups.add(r.get("id"))
        elif kind == "tool":
            tools.add(r.get("t"))
        elif kind == "op":
            if state == "op":
                errors.append(f"record {i}: op before the end_op of the last one")
            if r.get("t") not in tools or r.get("setup") not in setups:
                errors.append(f"record {i}: op uses a tool or setup that is not defined above it")
            if "rpm" not in r and "css" not in r:
                errors.append(f"record {i}: op has no speed")
            state, first = "op", True
            continue
        elif kind in ("rapid", "line", "arc", "cycle", "end_op"):
            if state != "op":
                errors.append(f"record {i}: {kind} outside an op")
            elif first and kind != "rapid":
                errors.append(f"record {i}: an op must start with a rapid to a safe point")
            elif kind == "end_op":
                state = "idle"
                if records[i - 1].get("rec") != "rapid":
                    errors.append(f"record {i}: an op must end with a rapid to a safe point")
            first = False
        if kind in ("program", "setup", "tool") and state == "op":
            errors.append(f"record {i}: {kind} inside an op")
    if state == "op":
        errors.append("the last op has no end_op")
    _raise(errors)
    return records


def check_chain(part=None, features=None, plan=None, tools=None):
    """Cross-references between the files: ids must exist, and nothing may go missing without a reason."""
    errors = []
    if part and features:
        faces = [f["id"] for f in part["faces"]]
        used = [i for f in features["features"] for i in f["faces"]] + features["unrecognised"]
        errors += [f"features: face {i} does not exist" for i in sorted(set(used) - set(faces))]
        errors += [f"features: face {i} is in no feature and not in unrecognised" for i in faces if i not in used]
        errors += [f"features: face {i} is used {used.count(i)} times" for i in faces if used.count(i) > 1]
    if features and plan:
        ids = {f["id"] for f in features["features"]}
        done = {i for o in plan["operations"] for i in o["features"]} | {n["feature"] for n in plan["not_planned"]}
        errors += [f"plan: feature {i} does not exist" for i in sorted(done - ids)]
        errors += [f"plan: feature {i} is neither machined nor in not_planned" for i in sorted(ids - done)]
        setups = {s["id"] for s in plan["setups"]}
        errors += [f"plan: operation {o['id']} uses missing setup {o['setup']}" for o in plan["operations"] if o["setup"] not in setups]
    if plan and tools:
        ops = [o["id"] for o in plan["operations"]]
        got = [a["op"] for a in tools["assignments"]] + [r["op"] for r in tools["refused"]]
        errors += [f"tools: operation {i} is assigned or refused {got.count(i)} times" for i in ops if got.count(i) != 1]
        errors += [f"tools: operation {i} does not exist" for i in sorted(set(got) - set(ops))]
        have = {t["t"] for t in tools["tools"]}
        errors += [f"tools: tool {a['t']} is not listed" for a in tools["assignments"] if a["t"] not in have]
    _raise(errors)


def load(path):
    """A .json file, or a .cnci file as a list of records."""
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith(".cnci"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def save(path, data):
    text = "\n".join(json.dumps(r) for r in data) if str(path).endswith(".cnci") else json.dumps(data, indent=1)
    Path(path).write_text(text + "\n", encoding="utf-8")
