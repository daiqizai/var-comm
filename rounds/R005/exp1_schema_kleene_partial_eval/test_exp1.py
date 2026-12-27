"""Run with -B. No network, no remote references, no default dataset search."""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
from test_wire import tests as wire_tests
from semantics import META
from semantics import (HOLE, eval_full, eval_parent_abstain, eval_interval_bool,
                       eval_kleene, eval_exact)

CHECK = [eval_parent_abstain, eval_kleene, eval_interval_bool, eval_exact]
FILES = set("""type enum const properties required additionalProperties items minItems
maxItems minimum maximum exclusiveMinimum exclusiveMaximum minLength maxLength
allOf anyOf not oneOf boolean_schema additionalItems contains minProperties
maxProperties propertyNames uniqueItems""".split())


def paths(s):
    if isinstance(s, (list, dict)):
        for k, v in (enumerate(s) if isinstance(s, list) else s.items()):
            yield (k,)
            for p in paths(v):
                yield (k,) + p


def check(cases, seed, count):
    rng = random.Random(seed)
    certifications = [0]*4
    for s, x, expected in cases:
        assert eval_full(s, x) is expected, (s, x, expected)
        for f in CHECK:
            assert f(s, x) == expected, (s, x, expected, f.__name__)
    candidates = [(s, x, y, list(paths(s))) for s, x, y in cases if isinstance(s, dict) and s]
    for _ in range(count):
        s, x, expected, available = rng.choice(candidates)
        erased = copy.deepcopy(s)
        for p in sorted(rng.sample(available, rng.randint(1, min(4, len(available)))),
                        key=len, reverse=True):
            node = erased
            for k in p[:-1]:
                node = node[k]
            node[p[-1]] = HOLE
        for i, f in enumerate(CHECK):
            value = f(erased, x)
            if value is not None:
                assert value == expected, (s, x, expected, f.__name__)
                certifications[i] += 1
    return dict(cases=len(cases), erasures=count, certified=dict(zip(
        [f.__name__ for f in CHECK], certifications)), false_certifications=0)


def synthetic():
    cases = []
    for i in range(1, 21):
        rule = {"type": "integer", "minimum": i, "exclusiveMaximum": i + 3}
        for j in range(i-2, i+6):
            flag = i <= j < i+3
            cases.extend([
                ({"properties": {"a": rule}, "additionalProperties": False,
                  "required": ["a"]}, {"a": j}, flag),
                ({"allOf": [rule, {"not": {"enum": [i]}}]}, j, flag and j != i),
                ({"items": [rule, False], "additionalItems": False}, [j], flag),
                ({"anyOf": [rule, {"const": j+1}]}, j, flag),
                ({"$defs": {"a/b": rule}, "$ref": "#/$defs/a~1b"}, j, flag)])
    shared = {"$ref": "#/definitions/t"}
    tautology = {"definitions": {"t": HOLE}, "anyOf": [shared, {"not": shared}]}
    assert eval_exact(tautology, 0) == 1 and eval_kleene(tautology, 0) is None
    for f in CHECK:
        assert f({"$ref": "https://example.test"}, 2) is None
        assert f({"pattern": "ab"}, "ab") is None
        assert f({"definitions": {"t": shared}, **shared}, []) is None
        assert f({"oneOf": [True, HOLE]}, 0) is None
        assert f({"additionalProperties": False, "properties": HOLE}, {"x": 0}) is None
        assert f({"items": [shared, {"not": shared}], "definitions": {"t": HOLE}},
                 [0, 1]) is None
    assert eval_parent_abstain({"allOf": [False, HOLE]}, 0) is None
    assert eval_kleene({"allOf": [False, HOLE]}, 0) == 0
    assert eval_interval_bool({"anyOf": [True, HOLE]}, 0) == 1
    return check(cases, 501, 6000)


def supported(s):
    if type(s) is bool:
        return True
    if not isinstance(s, dict):
        return False
    for k, v in s.items():
        if k in ("properties", "definitions", "$defs"):
            if not all(map(supported, v.values())):
                return False
        elif k == "$ref":
            if not v.startswith(("#/definitions/", "#/$defs/")):
                return False
        elif k in ("allOf", "oneOf", "anyOf") or (k == "items" and isinstance(v, list)):
            if not all(map(supported, v)):
                return False
        elif k in ("items", "additionalProperties", "not", "contains", "additionalItems", "propertyNames"):
            if not supported(v):
                return False
        elif k not in FILES and k not in META:
            return False
    return True


def official(directory):
    assert directory.is_dir()
    cases, files, skipped = [], {}, 0
    for path in sorted(directory.glob("*.json")):
        if path.stem not in FILES:
            continue
        data = path.read_bytes()
        files[path.name] = hashlib.sha256(data).hexdigest()
        for g in json.loads(data):
            for t in g["tests"]:
                if not supported(g["schema"]):
                    skipped += 1
                    continue
                cases.append((g["schema"], t["data"], t["valid"]))
    assert len(files) >= 15 and cases
    return dict(check(cases, 502, 6000), files=files, unsupported=skipped)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite", type=Path)
    args = p.parse_args()
    print(json.dumps(dict(synthetic=synthetic(), wire=wire_tests(), official=official(args.suite) if args.suite else None)))
