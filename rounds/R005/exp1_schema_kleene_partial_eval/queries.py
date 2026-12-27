"""Evaluation-only generator. Never called by an encoder or decoder."""
import random
from semantics import resolve, META
from wire import pack

SEED = 500120


def stripped(rule):
    if not isinstance(rule, dict):
        return rule
    out = {}
    for k, v in rule.items():
        if k in ("properties", "definitions", "$defs", "patternProperties") and isinstance(v, dict):
            out[k] = {key: stripped(s) for key, s in v.items()}
        elif k in META and k not in ("$id", "id", "$schema"):
            continue
        elif k in ("items", "not", "contains", "additionalProperties", "propertyNames",
                   "additionalItems", "allOf", "anyOf", "oneOf", "if", "then", "else"):
            out[k] = [stripped(s) for s in v] if isinstance(v, list) else stripped(v)
        else:
            out[k] = v
    return out


def deref(root, s):
    for _ in range(8):
        if not isinstance(s, dict) or "$ref" not in s:
            break
        target = resolve(root, s["$ref"])
        if not target:
            break
        s = target[1]
    return s if isinstance(s, dict) else {}


def sample(root, rule, depth=0):
    if depth > 6:
        return None
    s = deref(root, rule)
    for k in ("const", "default"):
        if k in s:
            return s[k]
    if s.get("enum"):
        return s["enum"][0]
    for op in ("oneOf", "anyOf", "allOf"):
        if s.get(op):
            return sample(root, s[op][0], depth+1)
    t = s.get("type", "object" if "properties" in s or "required" in s else "string")
    t = t[0] if isinstance(t, list) else t
    if t == "object":
        return {k: sample(root, s.get("properties", {}).get(k), depth+1)
                for k in s.get("required", []) if isinstance(k, str)}
    if t == "array":
        v = s.get("items", {})
        return [sample(root, v[0] if isinstance(v, list) and v else v, depth+1)] * min(4, s.get("minItems", 0))
    if t in ("integer", "number"):
        return s.get("minimum", s.get("exclusiveMinimum", -1)+1)
    if t == "string":
        return "a"*min(512, s.get("minLength", 1))
    return False if t == "boolean" else None


def probes(root, s):
    s = deref(root, s)
    yield sample(root, s)
    vals = s.get("enum", [])
    yield from vals[:5] + vals[-2:]
    for name in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
                 "minLength", "maxLength", "minItems", "maxItems"):
        if name in s:
            for delta in (0, -1, 1):
                n = s[name] + delta
                if name.endswith(("Length", "Items")):
                    if 0 <= n <= 512:
                        yield ("x" if name.endswith("Length") else [0])*int(n)
                else:
                    yield n
    yield from (None, False, 0, "", "x", [], {}, True, 1, -1, 0.5, [1], {"extra": 1})


def fields(root):
    found = {}
    def visit(rule, path, stack):
        s = deref(root, rule)
        if len(path) > 5 or id(s) in stack or len(found) >= 1400:
            return
        stack = stack | {id(s)}
        for k, sub in s.get("properties", {}).items():
            found[path+(k,)] = (sub, k in s.get("required", []), s)
            visit(sub, path+(k,), stack)
        for name in ("allOf", "anyOf", "oneOf"):
            for child in s.get(name, []):
                visit(child, path, stack)
        if "items" in s:
            v = s["items"]
            if isinstance(v, list):
                v = v[0] if v else {}
            found[path+(0,)] = (v, False, s)
            visit(v, path+(0,), stack)
    visit(root, (), set())
    return found


def generate(a, b, pair):
    rng = random.Random(f"{SEED}/evaluation/{pair}")
    seen, xs = set(), []
    def add(x):
        key = pack(x)
        if key not in seen and len(xs) < 120:
            xs.append(x)
            seen.add(key)
    fa, fb = fields(a), fields(b)
    for root in (a, b):
        for x in probes(root, root):
            add(x)
        base = sample(root, root)
        if isinstance(base, dict):
            for k in list(base)[:8]:
                add({p: q for p, q in base.items() if p != k})
    paths = sorted(fa.keys() | fb.keys(), key=str)
    rng.shuffle(paths)
    def signature(root, f, p):
        if p in f:
            sub, req, _ = f[p]
            return pack([stripped(deref(root, sub)), req])
    priority = {p: signature(a, fa, p) != signature(b, fb, p) for p in paths}
    paths.sort(key=lambda p: (not priority[p], -len(p)))
    streams = []
    for p in paths[:100]:
        for root, f in ((a, fa), (b, fb)):
            if p in f:
                streams.append((root, f, p, list(probes(root, f[p][0]))))
    for i in range(32):
        for root, f, p, values in streams:
            if len(xs) == 120:
                return xs
            if i >= len(values):
                continue
            x = values[i]
            for j in reversed(range(len(p))):
                if p[j] == 0:
                    x = [x]
                else:
                    base = sample(root, f[p[:j+1]][2])
                    x = {**(base if isinstance(base, dict) else {}), p[j]: x}
            add(x)
    while len(xs) < 120:
        x = rng.choice(xs)
        v = rng.randint(-100000, 100000)
        if isinstance(x, dict):
            add({**x, rng.choice(list(x) or ["extra"]): v})
        elif isinstance(x, list):
            add(x+[v])
        else:
            add(rng.choice([v, str(v)]))
    return xs
