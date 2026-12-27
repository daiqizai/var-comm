"""Draft-07 assertion subset. None denotes abstention, HOLE an erased value."""
import operator
from urllib.parse import unquote

HOLE = object()
META = set("$schema $id id title description $comment examples default readOnly writeOnly definitions $defs".split())
BOUNDS = {"minimum": operator.ge, "maximum": operator.le,
          "exclusiveMinimum": operator.gt, "exclusiveMaximum": operator.lt,
          "minItems": operator.ge, "maxItems": operator.le,
          "minLength": operator.ge, "maxLength": operator.le,
          "minProperties": operator.ge, "maxProperties": operator.le}


def number(x):
    return type(x) in (int, float)


def matches(x, t):
    return {"number": number(x), "integer": type(x) is int or
            (type(x) is float and x.is_integer()), "boolean": type(x) is bool,
            "string": isinstance(x, str), "null": x is None,
            "array": isinstance(x, list), "object": isinstance(x, dict)}.get(t)


def contains_hole(x):
    if isinstance(x, dict):
        return any(map(contains_hole, x.values()))
    if isinstance(x, list):
        return any(map(contains_hole, x))
    return x is HOLE


def equal(x, y):
    if number(x) and number(y):
        return x == y
    if type(x) != type(y):
        return False
    if isinstance(x, list):
        return len(x) == len(y) and all(equal(a, b) for a, b in zip(x, y))
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
    return x == y


def resolve(root, ref):
    if not isinstance(ref, str) or not ref.startswith(("#/definitions/", "#/$defs/")):
        return None
    try:
        p = tuple(a.replace("~1", "/").replace("~0", "~")
                  for a in unquote(ref[2:], errors="strict").split("/"))
        # Only named definitions. No cross-resource lookup or nested scopes.
        if len(p) == 2:
            return p, root[p[0]][p[1]]
    except (TypeError, KeyError, UnicodeError):
        pass


def expression(schema, instance):
    """Instantiate a Boolean formula. Variables identify assertion AND data location."""
    def walk(s, x, path=(), loc=(), active=frozenset(), scoped=False):
        def unknown(k=None):
            return ("?", (path, loc, k))

        if isinstance(s, bool):
            return s
        if not isinstance(s, dict):
            return unknown()
        scoped = scoped or bool(path and "$id" in s)
        if "$ref" in s:
            hit = None if scoped else resolve(schema, s["$ref"])
            if not hit or hit[0] in active:
                return unknown()
            p, target = hit
            return walk(target, x, p, loc, active | {p})
        terms = []
        for k, v in s.items():
            def child(rule, suffix=(), data=x, step=()):
                return walk(rule, data, path + (k,) + suffix, loc + step, active, scoped)

            if k in META:
                continue
            if k in ("properties", "additionalProperties", "patternProperties",
                     "propertyNames", "dependencies", "required") and not isinstance(x, dict):
                continue
            if k in ("items", "additionalItems", "uniqueItems", "contains") and not isinstance(x, list):
                continue
            if k in ("pattern", "format") and not isinstance(x, str):
                continue
            if k in BOUNDS:
                if k.endswith("Items"):
                    applicable = isinstance(x, list)
                elif k.endswith("Properties"):
                    applicable = isinstance(x, dict)
                elif k.endswith("Length"):
                    applicable = isinstance(x, str)
                else:
                    applicable = number(x)
                if applicable:
                    terms.append(BOUNDS[k](x if number(x) else len(x), v)
                                 if number(v) else unknown(k))
            elif v is HOLE:
                terms.append(unknown(k))
            elif k == "type":
                ts = v if isinstance(v, list) else [v]
                flags = [matches(x, t) if isinstance(t, str) else None for t in ts]
                terms.append(unknown(k) if None in flags else any(flags))
            elif k in ("enum", "const"):
                terms.append(unknown(k) if contains_hole(v) else
                             (equal(x, v) if k == "const" else any(equal(x, y) for y in v)))
            elif k == "required":
                terms.append(unknown(k) if contains_hole(v) else all(a in x for a in v))
            elif k in ("allOf", "anyOf", "oneOf") and isinstance(v, list):
                terms.append((k, tuple(child(r, (i,)) for i, r in enumerate(v))))
            elif k == "not":
                terms.append(("not", (child(v),)))
            elif k == "properties" and isinstance(v, dict):
                terms.extend(child(v[a], (a,), y, (a,)) for a, y in x.items() if a in v)
            elif k == "propertyNames":
                terms.extend(child(v, (), a, (a, None)) for a in x)
            elif k == "additionalProperties":
                props = s.get("properties", {})
                if not isinstance(props, dict) or "patternProperties" in s:
                    terms.append(unknown(k))
                else:
                    terms.extend(child(v, (), y, (a,)) for a, y in x.items() if a not in props)
            elif k == "items":
                if isinstance(v, list):
                    terms.extend(child(r, (i,), y, (i,)) for i, (r, y) in enumerate(zip(v, x)))
                else:
                    terms.extend(child(v, (), y, (i,)) for i, y in enumerate(x))
            elif k == "additionalItems":
                items = s.get("items")
                if items is HOLE:
                    terms.append(unknown(k))
                elif isinstance(items, list):
                    terms.extend(child(v, (), x[i], (i,)) for i in range(len(items), len(x)))
            elif k == "contains":
                terms.append(("anyOf", tuple(child(v, (), y, (i,)) for i, y in enumerate(x))))
            elif k == "uniqueItems" and isinstance(v, bool):
                terms.append(not v or not any(equal(a, b) for i, a in enumerate(x) for b in x[:i]))
            else:
                terms.append(unknown(k))
        return ("allOf", tuple(terms))
    return walk(schema, instance)


def tri(e, strict=False, assignment=None):
    if type(e) is bool:
        return int(e)
    op, children = e
    if op == "?":
        return None if assignment is None else assignment[children]
    a = [tri(c, strict, assignment) for c in children]
    if None in a:
        if not strict and op == "allOf" and 0 in a:
            return 0
        if not strict and op == "anyOf" and 1 in a:
            return 1
        if not strict and op == "oneOf" and a.count(1) >= 2:
            return 0
        return None
    if op == "not":
        return 1 - a[0]
    if op == "oneOf":
        return int(sum(a) == 1)
    return int(all(a) if op == "allOf" else any(a))


def bounds(e):
    if type(e) is bool:
        return int(e), int(e)
    op, children = e
    if op == "?":
        return 0, 1
    a = [bounds(c) for c in children]
    if op == "not":
        return 1 - a[0][1], 1 - a[0][0]
    if op == "oneOf":
        lo, hi = sum(v[0] for v in a), sum(v[1] for v in a)
        return int(lo == hi == 1), int(lo <= 1 <= hi)
    f = all if op == "allOf" else any
    return tuple(int(f(v[i] for v in a)) for i in (0, 1))


def interval(e):
    l, h = bounds(e)
    return l if l == h else None


def exact(e):
    def leaves(t):
        if type(t) is not bool:
            if t[0] == "?":
                yield t[1]
            else:
                for c in t[1]:
                    yield from leaves(c)
    keys = list(dict.fromkeys(leaves(e)))
    if not keys or len(keys) > 6:
        return tri(e)
    results = {tri(e, assignment={k: (m >> i) & 1 for i, k in enumerate(keys)})
               for m in range(1 << len(keys))}
    return results.pop() if len(results) == 1 else None


def eval_full(schema, instance):
    value = tri(expression(schema, instance))
    return None if value is None else bool(value)


def eval_kleene(partial_ast, instance):
    return tri(expression(partial_ast, instance))


def eval_interval_bool(partial_ast, instance):
    return interval(expression(partial_ast, instance))


def eval_parent_abstain(partial_ast, instance):
    return tri(expression(partial_ast, instance), strict=True)


def eval_exact(partial_ast, instance):
    return exact(expression(partial_ast, instance))
