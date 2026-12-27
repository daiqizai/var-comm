"""EXP-4 development census and paired, exactly integrated two-block experiment."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import re

import numpy as np

SCHEMA = {
    "hotel": "area internet name parking pricerange stars type".split(),
    "train": "arriveby day departure destination leaveat".split(),
    "restaurant": "area food name pricerange".split(),
    "attraction": "area name type".split(),
}
DOMAINS = list(SCHEMA)
SLOTS = [f"{d}-{s}" for d in DOMAINS for s in SCHEMA[d]]
TIMES = {"leaveat", "arriveby"}
BLOCK = 128
UNIT = BLOCK // 2
CHUNK = UNIT - 4
PARTITIONS = ((0, 1), (0, 2), (0, 3))
PROBS = (0.5, 0.7, 0.85)
FIXED, DIVERSE, SPLIT, KILLER, ADAPT, SHUFFLE, ORACLE, PAIR = ARMS = (
    "Best-Fixed-Map", "Independent-Diversity", "Atomic-Commit (Forced Split)",
    "Killer-Atomic-Commit", "Adaptive-True-BlockMap", "Adaptive-Shuffled-BlockMap",
    "Oracle-Delta-BlockMap", "Oracle-Pair-Only",
)
METRICS = ("set_f1", "top1_containment", "valid_match", "mixed_dirty", "rx_nonempty")
SCOPES = ("domain", "turn")
SEED, REPS = 410022, 2000
EPS = 0.01


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def normalize(slot, value):
    v = " ".join(value.casefold().split())
    if v in {"don't care", "dont care", "do not care"}:
        return "dontcare"
    if slot in TIMES:
        m = re.fullmatch(r"(\d{1,2})(?:[:.]?(\d\d))?\.?\s*(am|pm)?", v)
        if m:
            h, minute, meridian = int(m[1]), int(m[2] or 0), m[3]
            if meridian and 1 <= h <= 12:
                h = h % 12 + 12 * (meridian == "pm")
            if h < 24 and minute < 60:
                return f"{h:02}:{minute:02}"
    return v


def state(turn):
    result = {}
    for frame in turn["frames"]:
        d = frame["service"]
        if d not in SCHEMA:
            continue
        for key, vals in frame["state"]["slot_values"].items():
            if key in SLOTS and vals:
                check(key.startswith(d + "-"), "wrong domain")
                slot = key.split("-")[1]
                result[key] = tuple(sorted({normalize(slot, v) for v in vals}))
    return result


def read_dev(manifest, root):
    m = json.loads(manifest.read_text())
    check((m["experiment"], m["split"], m["source_subpath"]) ==
          ("EXP-4", "dev_explore", "dev"), "requires EXP-4 development manifest")
    ids = m["dialogue_ids"]
    check(len(set(ids)) == len(ids) == m["n_dialogues"] and len(ids) % 2 == 0,
          "invalid dialogue split")
    folder = root / m["source_subpath"]
    if not folder.is_dir():
        folder = root / "data" / "MultiWOZ_2.2" / m["source_subpath"]
    data, hashes = {}, {"manifest": digest(manifest)}
    wanted = set(ids)
    for path in sorted(folder.glob("dialogues_*.json")):
        hashes[path.name] = digest(path)
        for item in json.loads(path.read_text()):
            key = item["dialogue_id"]
            if key in wanted:
                check(key not in data, "duplicate dialogue")
                data[key] = item["turns"]
    check(set(data) == wanted, "missing dev dialogues")
    return ids, data, hashes


class Database:
    """Row sets are arbitrary-precision bitsets, in file order with disjoint domain ranges."""

    def __init__(self, root, hashes):
        self.index, self.all_rows, self.counts = {}, {}, {}
        offset = 0
        for d, cols in SCHEMA.items():
            path = root / "db" / (d + "_db.json")
            hashes[path.name] = digest(path)
            rows = json.loads(path.read_text())
            self.counts[d] = len(rows)
            self.all_rows[d] = ((1 << len(rows)) - 1) << offset
            for s in cols:
                self.index[d + "-" + s] = defaultdict(int)
            for n, row in enumerate(rows):
                row = {k.casefold(): v for k, v in row.items()}
                for s in cols:
                    self.index[d + "-" + s][normalize(s, row[s])] |= 1 << (offset + n)
            offset += len(rows)

    @lru_cache(None)
    def predicate(self, key, values):
        d, s = key.split("-")
        if "dontcare" in values:
            return self.all_rows[d]
        index = self.index[key]
        mask = 0
        for v in values:
            if s in TIMES:
                if re.fullmatch(r"\d\d:\d\d", v):
                    for time, rows in index.items():
                        if (time >= v if s == "leaveat" else time <= v):
                            mask |= rows
            else:
                mask |= index.get(v, 0)
        return mask

    def query(self, domains, constraints):
        result = 0
        for d in domains:
            rows = self.all_rows[d]
            for s in SCHEMA[d]:
                key = d + "-" + s
                if key in constraints:
                    rows &= self.predicate(key, constraints[key])
            result |= rows
        return result


def utility(rx, gold, equal):
    common = (rx & gold).bit_count()
    total = rx.bit_count() + gold.bit_count()
    f1 = 2 * common / total if total else float(equal)
    return f1, int(bool((rx & -rx) & gold)), int(common > 0)


def binary(n, width):
    check(0 <= n < (1 << width), "field overflow")
    return f"{n:0{width}b}"


def crc8(bits):
    crc = 0
    for bit in bits:
        feedback = (crc >> 7) ^ int(bit)
        crc = ((crc << 1) & 255) ^ (7 if feedback else 0)
    return binary(crc, 8)


class Codec:
    """Frozen, exact tuple codes. Empty tuple means delete, final index means literal."""

    alphabet = "abcdefghijklmnopqrstuvwxyz "

    def __init__(self, db, fit_states):
        vocab = {k: {(v,) for v in db.index[k]} | {(), ("dontcare",)} for k in SLOTS}
        for k in SLOTS:
            if k.split("-")[1] in TIMES:
                vocab[k].update((f"{m // 60:02}:{m % 60:02}",) for m in range(1440))
        for frame in fit_states:
            for k, vals in frame.items():
                vocab[k].add(vals)
        self.table = {k: sorted(v) for k, v in vocab.items()}
        self.ids = {k: {v: i for i, v in enumerate(vs)} for k, vs in self.table.items()}
        self.width = {k: len(v).bit_length() for k, v in self.table.items()}

    def value(self, key, vals):
        code, width = self.ids[key], self.width[key]
        if vals in code:
            return binary(code[vals], width)
        bits = binary(len(code), width)
        for i, atom in enumerate(vals):
            if i:
                bits += binary(27, 5)
            if (atom,) in code:
                bits += binary(28, 5) + binary(code[(atom,)], width)
            else:
                for byte in atom.encode():
                    j = self.alphabet.find(chr(byte))
                    bits += binary(j, 5) if j >= 0 else binary(29, 5) + binary(byte, 8)
        return bits + binary(30, 5)

    def encode(self, changes):
        bits = ""
        for i, d in enumerate(DOMAINS, 1):
            keys = [d + "-" + s for s in SCHEMA[d]]
            if any(k in changes for k in keys):
                part = binary(i, 3) + "".join("1" if k in changes else "0" for k in keys)
                part += "".join(self.value(k, changes[k]) for k in keys if k in changes)
                part += binary(1, 4)
                bits += part + crc8(part)
        return bits

    def decode(self, bits):
        pos, result = 0, {}

        def take(n):
            nonlocal pos
            pos += n
            check(pos <= len(bits), "truncated packet")
            return int(bits[pos-n:pos], 2)

        while pos < len(bits) and "1" in bits[pos:]:
            start = pos
            idx = take(3)
            check(1 <= idx <= len(DOMAINS), "bad domain")
            d = DOMAINS[idx - 1]
            keys = [d + "-" + s for s in SCHEMA[d] if take(1)]
            check(keys, "empty bitmap")
            for k in keys:
                table, width = self.table[k], self.width[k]
                j = take(width)
                check(k not in result and j <= len(table), "bad index or repeated field")
                if j < len(table):
                    result[k] = table[j]
                    continue
                atoms, buf = [], bytearray()
                while True:
                    symbol = take(5)
                    if symbol < 27:
                        buf.append(ord(self.alphabet[symbol]))
                    elif symbol == 28:
                        buf.extend(table[take(width)][0].encode())
                    elif symbol == 29:
                        buf.append(take(8))
                    elif symbol in (27, 30):
                        atoms.append(buf.decode())
                        buf.clear()
                        if symbol == 30:
                            break
                    else:
                        raise ValueError("bad literal")
                result[k] = tuple(atoms)
            check(take(4) == 1, "bad version")
            crc = crc8(bits[start:pos])
            check(take(8) == int(crc, 2), "CRC mismatch")
        return result

    def frame(self, changes):
        # Keep one packet per slot if possible. Merge packets only to fit four units.
        groups = [{k: v} for k, v in changes.items()]

        def cost(group):
            return math.ceil(len(self.encode(group)) / CHUNK)

        while sum(map(cost, groups)) > 4:
            check(len(groups) > 1, "frame overflow")
            i, j = min(combinations(range(len(groups)), 2),
                       key=lambda ij: (cost(groups[ij[0]] | groups[ij[1]]) -
                                       cost(groups[ij[0]]) - cost(groups[ij[1]]),
                                       len(self.encode(groups[ij[0]] | groups[ij[1]])), ij))
            groups[i].update(groups.pop(j))
        units, owner = [], {}
        for group in groups:
            bits = self.encode(group)
            start = len(units)
            for off in range(0, len(bits), CHUNK):
                header = binary(len(units), 2) + binary(start, 2)
                units.append(header + bits[off:off+CHUNK].ljust(CHUNK, "0"))
            for key in group:
                owner[key] = tuple(range(start, len(units)))
        return units + ["0" * UNIT] * (4 - len(units)), owner

    def receive(self, units):
        groups = defaultdict(dict)
        for u in units:
            if "1" in u:
                groups[int(u[2:4], 2)][int(u[:2], 2)] = u[4:]
        changes = {}
        for start, parts in groups.items():
            if sorted(parts) != list(range(start, start + len(parts))):
                continue
            try:
                changes.update(self.decode("".join(parts[i] for i in sorted(parts))))
            except ValueError:
                continue  # missing trailing fragment
        return changes


def examples(ids, data):
    for index, did in enumerate(ids):
        old = {}
        for turn in data[did]:
            if turn["speaker"] != "USER":
                continue
            new = state(turn)
            changed = [k for k in SLOTS if old.get(k) != new.get(k)]
            if len(changed) >= 2:
                active = [d for d in DOMAINS if any(k.startswith(d + "-") for k in changed)]
                groups = [(active, ["turn"] if len(active) > 1 else list(SCOPES))]
                if len(active) > 1:
                    groups.extend(([d], ["domain"]) for d in active
                                  if sum(k.startswith(d + "-") for k in changed) >= 2)
                for domains, scopes in groups:
                    def restrict(s):
                        return {k: v for k, v in s.items() if k.split("-")[0] in domains}
                    yield dict(dialogue_id=did, manifest_index=index, manifest_size=len(ids),
                               turn_id=turn["turn_id"], domains=domains,
                               split="dev_fit" if index < len(ids)//2 else "dev_eval",
                               scopes=scopes, old=restrict(old), new=restrict(new),
                               keys=[k for k in changed if k.split("-")[0] in domains])
            old = new


def apply(old, changes):
    return {k: v for k, v in (old | changes).items() if v}


def subset(changes, mask):
    return {k: v for i, (k, v) in enumerate(changes.items()) if mask & (1 << i)}


def atomic_receive(codec, present):
    if not present:
        return {}
    if not present[0].startswith("000"):
        return codec.decode(present[0])
    if len(present) < 2:
        return {}
    return codec.decode("".join(a + b for a, b in zip(present[0][3:], present[1][3:])))


def packet_audit(row, codec):
    changes = {k: row["new"].get(k, ()) for k in row["keys"]}
    tx = codec.encode(changes)
    check(len(tx) <= 2 * BLOCK and codec.decode(tx) == changes, "atomic round trip")
    row["bits"] = len(tx)
    row["transaction"] = tx
    row["escapes"] = [k for k, v in changes.items() if v not in codec.ids[k]]
    row["deletes"] = sum(not v for v in changes.values())
    row["wildcards"] = sum("dontcare" in v for v in changes.values())
    row["active_changes"] = len(changes) - row["deletes"]
    units, owner = codec.frame(changes)
    row["unit_ids"] = [owner[k] for k in changes]
    row["mask_by_units"] = []
    for mask in range(16):
        received = codec.receive([units[i] for i in reversed(range(4)) if mask & (1 << i)])
        update = sum(1 << i for i, k in enumerate(changes)
                     if all(mask & (1 << j) for j in owner[k]))
        check(received == subset(changes, update), "fractured or incorrect packet accepted")
        row["mask_by_units"].append(update)

    for name in (KILLER, SPLIT):
        repeat = name == KILLER and len(tx) <= BLOCK
        # 000 cannot start a domain record. Split mode reserves this marker in
        # BOTH blocks, then stripes even/odd bits. No length or mode side channel.
        packets = (tx, tx) if repeat else ("000" + tx[::2], "000" + tx[1::2])
        blocks = [b.ljust(BLOCK, "0") for b in packets]
        check(sum(map(len, blocks)) == sum(map(len, units)) == 2 * BLOCK, "budget")
        for survival in range(4):
            present = [b for i, b in enumerate(blocks) if survival & (1 << i)]
            received = atomic_receive(codec, present)
            check(received == (changes if survival == 3 or repeat and survival else {}),
                  "atomic commit")
    return changes


def pair_record(metrics, full, i, j):
    a, b = 1 << i, 1 << j

    def compute(base):
        u = [metrics[base | add][0] for add in (0, a, b, a | b)]
        return u, u[3] - u[1] - u[2] + u[0]

    u, delta = compute(full ^ a ^ b)
    old_u, old_delta = compute(0)
    return dict(i=i, j=j, U00=u[0], U10=u[1], U01=u[2], U11=u[3], delta=delta,
                old_context_U=old_u, old_context_delta=old_delta)


def evaluate_states(row, db, changes):
    gold = db.query(row["domains"], row["new"])
    full = (1 << len(changes)) - 1
    row["gold_count"] = gold.bit_count()
    metrics = []
    counts, intersections = [], []
    for mask in range(full + 1):
        rx = apply(row["old"], subset(changes, mask))
        result = db.query(row["domains"], rx)
        check((rx == row["new"]) == (mask == full), "state reconstruction")
        metrics.append([*utility(result, gold, rx == row["new"]),
                        int(mask not in (0, full)), int(bool(result))])
        counts.append(result.bit_count())
        intersections.append((gold & result).bit_count())
    row["metrics_by_mask"] = metrics
    row["rx_counts"] = counts
    row["intersection_counts"] = intersections
    row["pairs"] = [pair_record(metrics, full, i, j)
                    for i, j in combinations(range(len(changes)), 2)]
    check(metrics[-1][0] == 1, "perfect update")


@dataclass(frozen=True)
class Visible:
    domains: tuple
    keys: tuple
    prior: bool

    def features(self, i, j):
        pair = (self.keys[i], self.keys[j])
        return ((self.domains, pair, self.prior), (pair,), (self.domains, self.prior),
                (self.domains,), ())


def visible(row):
    return Visible(tuple(row["domains"]), tuple(row["keys"]), bool(row["old"]))


def train(rows):
    totals = defaultdict(list)
    for row in rows:
        check(row["split"] == "dev_fit", "training leakage")
        x = visible(row)
        for pair in row["pairs"]:
            for key in x.features(pair["i"], pair["j"]):
                totals[key].append(pair["delta"])
    return {k: (math.fsum(v)/len(v), len(v)) for k, v in totals.items()}


def predict(x, model):
    return [next((model[k][0], model[k][1], level)
                 for level, k in enumerate(x.features(i, j)) if k in model)
            for i, j in combinations(range(len(x.keys)), 2)]


def position(order, channel):
    # order maps physical position -> logical unit. Block labels are exchangeable.
    bits = sum(1 << order[p] for p in PARTITIONS[channel])
    return bits if bits & 1 else 15 ^ bits


IDENTITY = tuple(range(4))
MASKS = tuple(position(IDENTITY, s) for s in range(3))


def route(target, observed):
    return next(order for order in permutations(IDENTITY)
                if position(order, observed) == target)


def choose(row, weights=None):
    # Only packet layout, slot types and supplied weights enter this rule.
    keys, owners = row["keys"], row["unit_ids"]

    def objective(mask):
        sides = [{(mask >> u) & 1 for u in units} for units in owners]
        intact = sum(len(s) == 1 for s in sides)
        values = []
        for n, (i, j) in enumerate(combinations(range(len(keys)), 2)):
            same = len(sides[i] | sides[j]) == 1
            if weights is None:
                weight = -int(keys[i].split("-")[0] == keys[j].split("-")[0])
            else:
                weight = weights[n]
            values.append(weight * same)
        return intact, math.fsum(values), -abs(mask_size(sides, 1) - mask_size(sides, 0))

    return max(MASKS, key=objective)


def mask_size(sides, b):
    return sum(s == {b} for s in sides)


def singleton_sum(row, mask):
    return sum(row["metrics_by_mask"][row["mask_by_units"][m]][0] for m in (mask, 15 ^ mask))


def tune_fixed(rows):
    check(all(r["split"] == "dev_fit" for r in rows), "fixed-map leakage")
    # All orderings induce the same three bipartitions under uniform states.
    scores = {}
    for order in permutations(IDENTITY):
        scores[order] = math.fsum(singleton_sum(r, position(order, s))
                                  for r in rows for s in range(3)) / (6 * len(rows))
    return max(scores, key=scores.get), min(scores.values()), max(scores.values())


def plans(row, fixed, predicted, diverse):
    actual_pair = choose(row, [p["delta"] for p in row["pairs"]])
    oracle = max(MASKS, key=lambda m: singleton_sum(row, m))
    row["target_masks"] = {DIVERSE: diverse, ADAPT: predicted, ORACLE: oracle, PAIR: actual_pair}
    result = {}
    for arm in ARMS:
        choices = []
        for s in range(3):
            if arm in (SPLIT, KILLER):
                choices.append([[-1, -1]])  # atomic handled directly in outcome_masks
                continue
            observations = [j for j in range(3) if j != s] if arm == SHUFFLE else [s]
            trial = []
            for obs in observations:
                if arm == FIXED:
                    order = fixed
                else:
                    target = row["target_masks"][ADAPT if arm == SHUFFLE else arm]
                    order = route(target, obs)
                m = position(order, s)
                if arm == SHUFFLE:
                    check(m != predicted, "shuffled state was correct")
                trial.append([obs if arm != FIXED else -1, m])
            choices.append(trial)
        result[arm] = choices
    row["plans"] = result


def outcome_masks(row, arm, mask):
    full = len(row["metrics_by_mask"]) - 1
    if arm == KILLER and row["bits"] <= BLOCK:
        return (0, full, full, full)
    if arm in (SPLIT, KILLER):
        return (0, 0, 0, full)
    u = row["mask_by_units"]
    return (0, u[mask], u[15 ^ mask], full)


def expected(row):
    values = np.asarray(row["metrics_by_mask"], dtype=float)
    # Survival patterns 00, 10, 01, 11. Integrate both wrong observations exactly.
    states = np.array([[np.mean([values[list(outcome_masks(row, arm, m))]
                                 for _, m in trials], axis=0)
                        for trials in row["plans"][arm]] for arm in ARMS])
    probs = np.array([[(1-p)**2, p*(1-p), p*(1-p), p*p] for p in PROBS])
    return np.einsum("pb,asbm->pasm", probs, states)


def experiment(ids, data, db, codec):
    rows = list(examples(ids, data))
    fit = [r for r in rows if r["split"] == "dev_fit"]
    for r in fit:
        evaluate_states(r, db, packet_audit(r, codec))
    models, orders, training = {}, {}, {}
    for scope in SCOPES:
        group = [r for r in fit if scope in r["scopes"]]
        models[scope] = train(group)
        order, low, high = tune_fixed(group)
        orders[scope] = order
        training[scope] = dict(order=order, min_single_survivor_f1=low,
                               max_single_survivor_f1=high, n_fit=len(group),
                               n_feature_groups=len(models[scope]))
    for r in rows:
        if r["split"] == "dev_fit":
            continue
        changes = packet_audit(r, codec)
        # Single-domain observations use the domain model in both views.
        scope = "domain" if len(r["domains"]) == 1 else "turn"
        pred = predict(visible(r), models[scope])
        r["predictions"] = pred
        adaptive = choose(r, [v[0] for v in pred])
        diverse = choose(r)
        evaluate_states(r, db, changes)
        plans(r, orders[scope], adaptive, diverse)
        r["expected"] = expected(r).tolist()
    return rows, training


def cluster_weights(ids, seed):
    rng = np.random.default_rng(seed)
    n = len(ids)
    draws = rng.integers(n, size=(REPS, n))
    return np.array([np.bincount(row, minlength=n) for row in draws], dtype=float)


def bootstrap(ids, weights, samples, values):
    """Paired ratio of cluster sums. Empty clusters stay in the sampling frame."""
    index = {did: i for i, did in enumerate(ids)}
    loc = np.array([index[r["dialogue_id"]] for r in samples])
    values = np.asarray(values)
    sums = np.zeros((len(ids), values[0].size))
    np.add.at(sums, loc, values.reshape(len(samples), -1))
    count = weights @ np.bincount(loc, minlength=len(ids))
    check(count.min() > 0, "empty bootstrap replicate")
    boot = (weights @ sums) / count[:, None]
    return boot.reshape((REPS,) + values.shape[1:])


def ci(values):
    return np.quantile(values, [0.025, 0.975], axis=0).tolist()


def distribution(data):
    return dict(zip(("min", "p05", "p10", "p25", "median", "p75", "p90", "p95", "max"),
                    np.quantile(data, [0, .05, .1, .25, .5, .75, .9, .95, 1]).tolist()))


def delta_stats(values):
    if not values:
        return {"pairs": 0}
    x = np.array(values)
    a, b = int((x > EPS).sum()), int((x < -EPS).sum())
    n = len(x)
    return dict(pairs=n, positive=a, negative=b, neutral=n-a-b, p_positive=a/n,
                p_negative=b/n, p_neutral=(n-a-b)/n, mean=float(x.mean()),
                positive_among_non_neutral=a/(a+b) if a+b else None,
                negative_among_non_neutral=b/(a+b) if a+b else None,
                signs_at_zero=[int((x > 0).sum()), int((x < 0).sum()), int((x == 0).sum())],
                quantiles=distribution(values))


def payload(rows):
    bits = [r["bits"] for r in rows]
    n = len(bits)
    return dict(transactions=n, dialogues=len({r["dialogue_id"] for r in rows}),
                bits=distribution(bits), histogram=dict(sorted(Counter(bits).items())),
                fits=sum(b <= BLOCK for b in bits), p_fits=sum(b <= BLOCK for b in bits)/n,
                p_below_128=sum(b < 128 for b in bits)/n,
                with_escape=sum(bool(r["escapes"]) for r in rows),
                with_deletion=sum(bool(r["deletes"]) for r in rows),
                with_wildcard=sum(bool(r["wildcards"]) for r in rows),
                with_fragment=sum(any(len(x) > 1 for x in r["unit_ids"]) for r in rows),
                with_merge=sum(len(set(map(tuple, r["unit_ids"]))) < len(r["keys"]) for r in rows),
                multi_domain=sum(len(r["domains"]) > 1 for r in rows),
                empty_gold=sum(r["gold_count"] == 0 for r in rows),
                k_histogram=dict(sorted(Counter(len(r["keys"]) for r in rows).items())))


def census(rows, ids, weights):
    groups, old, owners, vals = defaultdict(list), [], [], []
    for r in rows:
        domain = r["domains"][0] if len(r["domains"]) == 1 else "multiple"
        prior = "prior" if r["old"] else "fresh"
        names = ["all", domain, prior, domain + "/" + prior, r["split"],
                 "k2" if len(r["keys"]) == 2 else "k3plus",
                 "empty_gold" if not r["gold_count"] else "nonempty_gold"]
        if r["active_changes"] >= 2:
            names.append("two_or_more_present_changes")
        for p in r["pairs"]:
            owners.append(r)
            x = p["delta"]
            old.append(p["old_context_delta"])
            vals.append([x, x > EPS, x < -EPS, abs(x) <= EPS])
            for name in names:
                groups[name].append(x)
    draw = bootstrap(ids, weights, owners, vals)
    report = {key: delta_stats(v) for key, v in sorted(groups.items())}
    report["old_background"] = delta_stats(old)
    report["all"]["ci95"] = {k: ci(draw[:, i]) for i, k in
                              enumerate(["mean", "p_positive", "p_negative", "p_neutral"])}
    return report


def metrics_dict(vals):
    return dict(zip(METRICS, vals.tolist()))


def named_ci(draw):
    return dict(zip(METRICS, np.quantile(draw, [.025, .975], axis=0).T.tolist()))


def comparison(rows, ids, weights):
    # N x p x arm x channel x metric
    values = np.array([r["expected"] for r in rows])
    mean = values.mean(axis=3)
    point = mean.mean(axis=0)
    draw = bootstrap(ids, weights, rows, mean)
    a = ARMS.index(ADAPT)
    groups = {
        "nonempty_gold": [bool(r["gold_count"]) for r in rows],
        "k2": [len(r["keys"]) == 2 for r in rows],
        "k3plus": [len(r["keys"]) >= 3 for r in rows],
        "two_or_more_present_changes": [r["active_changes"] >= 2 for r in rows],
        "one_unit_per_change": [all(len(u) == 1 for u in r["unit_ids"]) and
                                len(set(map(tuple, r["unit_ids"]))) == len(r["keys"]) for r in rows],
        "compact_fits": [r["bits"] <= BLOCK for r in rows],
        "compact_overflow": [r["bits"] > BLOCK for r in rows],
    }
    subgroup = {}
    for name, flags in groups.items():
        if not any(flags):
            continue
        part = mean[flags]
        means = part.mean(axis=0)
        record = dict(n=sum(flags), f1={str(p): dict(zip(ARMS, means[j, :, 0].tolist()))
                                        for j, p in enumerate(PROBS)})
        if name == "nonempty_gold":
            subdraw = bootstrap(ids, weights, [r for r, f in zip(rows, flags) if f], part)
            record["conditional"] = {
                str(p): {arm: metrics_dict(means[j, i]) for i, arm in enumerate(ARMS)}
                for j, p in enumerate(PROBS)}
            record["adaptive_minus_killer_ci95"] = {
                str(p): named_ci(subdraw[:, j, a] - subdraw[:, j, ARMS.index(KILLER)])
                for j, p in enumerate(PROBS)}
        subgroup[name] = record
    results = {}
    for j, p in enumerate(PROBS):
        table = {}
        for i, arm in enumerate(ARMS):
            table[arm] = dict(mean=metrics_dict(point[j, i]), ci95=named_ci(draw[:, j, i]),
                              f1_by_state=values[:, j, i, :, 0].mean(axis=0).tolist(),
                              adaptive_minus_arm=metrics_dict(point[j, a] - point[j, i]),
                              adaptive_minus_arm_ci95=named_ci(draw[:, j, a] - draw[:, j, i]))
        mapping = [ARMS.index(arm) for arm in (FIXED, DIVERSE, ADAPT, SHUFFLE, PAIR)]
        oracle_values = mean[:, j, ARMS.index(ORACLE), 0]
        check(np.all(oracle_values + 1e-14 >= mean[:, j, :, 0][:, mapping].max(axis=1)),
              "oracle dominated")
        results[str(p)] = table
    predictions = [(pair["delta"], pred[0], pred[2])
                   for r in rows for pair, pred in zip(r["pairs"], r["predictions"])]
    active = [(x, y) for x, y, _ in predictions if abs(x) > EPS]
    return dict(sweep=results, subgroups=subgroup,
                prediction=dict(n=len(predictions), backoff_levels=dict(Counter(z for _, _, z in predictions)),
                                nonneutral=len(active), sign_accuracy_on_nonneutral=
                                sum(x*y > 0 for x, y in active)/len(active) if active else None))


def summarize(rows, ids):
    eval_ids = ids[len(ids)//2:]
    weights = cluster_weights(ids, SEED)
    ew = cluster_weights(eval_ids, SEED+1)
    result = {}
    for scope in SCOPES:
        group = [r for r in rows if scope in r["scopes"]]
        fit = [r for r in group if r["split"] == "dev_fit"]
        evaluation = [r for r in group if r["split"] == "dev_eval"]
        delta = census(group, ids, weights)
        sizes = dict(all=payload(group), dev_fit=payload(fit), dev_eval=payload(evaluation),
                     two_or_more_present_changes=payload([r for r in group if r["active_changes"] >= 2]))
        score = comparison(evaluation, eval_ids, ew)
        signs = delta["all"]
        margins = {arm: score["sweep"]["0.7"][arm]["adaptive_minus_arm"]["set_f1"]
                   for arm in (FIXED, DIVERSE, SHUFFLE, KILLER)}
        two_sided = min(signs["positive_among_non_neutral"],
                        signs["negative_among_non_neutral"]) >= .10
        result[scope] = dict(census=delta, payload=sizes, evaluation=score,
                             decision=dict(sign_gate=two_sided, margins_at_070=margins,
                                           advantage_gate=min(margins.values()) >= .02,
                                           p_under_128=sizes["all"]["p_below_128"],
                                           verdict="KILL" if not two_sided or min(margins.values()) < .02
                                           else "REVIEW_COMPACT_FIT"))
    return result


def distance(left, right):
    if isinstance(left, dict):
        check(left.keys() == right.keys(), "summary keys differ")
        return max((distance(left[k], right[k]) for k in left), default=0)
    if isinstance(left, (tuple, list)):
        check(len(left) == len(right), "summary dimensions differ")
        return max((distance(a, b) for a, b in zip(left, right)), default=0)
    if isinstance(left, (float, int)):
        return abs(left - right)
    check(left == right, "summary labels differ")
    return 0


def replay(path, original):
    rows = []
    error = 0.
    id_by_index = {}
    with path.open() as stream:
        for line in stream:
            r = json.loads(line)
            did = r["dialogue_id"]
            check(did == id_by_index.setdefault(r["manifest_index"], did), "dialogue order")
            check(len(r["transaction"]) == r["bits"], "serialized length")
            full = (1 << len(r["keys"])) - 1
            for mask, (num, intersection) in enumerate(zip(r["rx_counts"], r["intersection_counts"])):
                total = num + r["gold_count"]
                f1 = 2 * intersection / total if total else float(mask == full)
                values = r["metrics_by_mask"][mask]
                error = max(error, abs(f1 - values[0]))
                check(values[2:] == [int(intersection > 0), int(0 < mask < full), int(num > 0)],
                      "logged overlap or update mismatch")
                values[0] = f1
            pairs = [pair_record(r["metrics_by_mask"], full, i, j)
                     for i, j in combinations(range(len(r["keys"])), 2)]
            error = max(error, distance(pairs, r["pairs"]))
            r["pairs"] = pairs
            if r["split"] == "dev_eval":
                # Independent enumeration from realized update masks, avoiding einsum.
                out = np.empty_like(np.asarray(r["expected"]))
                metric = np.array(r["metrics_by_mask"])
                for i, arm in enumerate(ARMS):
                    for s, trials in enumerate(r["plans"][arm]):
                        singletons = sum((metric[b] + metric[c] for _, mask in trials
                                          for _, b, c, _ in [outcome_masks(r, arm, mask)]))
                        for j, p in enumerate(PROBS):
                            out[j, i, s] = ((1-p)**2 * metric[0] + p*p * metric[full] +
                                            p*(1-p)*singletons/len(trials))
                error = max(error, float(np.abs(out - r["expected"]).max()))
                r["expected"] = out.tolist()
            rows.append(r)
    # Inactive dialogues have no rows. Restore their sampling positions from indices.
    ids = [id_by_index.get(i, i) for i in range(rows[0]["manifest_size"])]
    measured = summarize(rows, ids)
    error = max(error, distance(original, measured))
    check(error < 1e-12, f"log mismatch: {error}")
    return dict(max_abs_error=error, tolerance=1e-12, rows=len(rows), sha256=digest(path),
                status="PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "multiwoz_root", "out_dir", "summary_out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    ids, data, hashes = read_dev(args.manifest, args.multiwoz_root)
    db = Database(args.multiwoz_root, hashes)
    codec = Codec(db, (state(t) for did in ids[:len(ids)//2] for t in data[did]
                       if t["speaker"] == "USER"))
    rows, training = experiment(ids, data, db, codec)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "dev_per_sample.jsonl"
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    statistics = summarize(rows, ids)
    audit = replay(path, statistics)
    report = dict(experiment="EXP-4", split="dev_explore", n_dialogues=len(ids),
                  dev_fit_dialogues=len(ids)//2, dev_eval_dialogues=len(ids)//2,
                  split_rule="manifest order, first half fit", hashes=hashes, db_rows=db.counts,
                  script_sha256=digest(Path(__file__)), numpy_version=np.__version__,
                  block_bits=BLOCK, unit_bits=UNIT, total_bits=2*BLOCK, primary_p=0.7,
                  channels=PARTITIONS, channel_probabilities=[1/3]*3,
                  metric_order=METRICS, arm_order=ARMS, prob_order=PROBS, delta_threshold=EPS,
                  training=training, codec={k: dict(size=len(codec.table[k])+1, bits=codec.width[k])
                                            for k in SLOTS},
                  bootstrap=dict(unit="dialogue_id", resamples=REPS, census_seed=SEED,
                                 evaluation_seed=SEED+1, ci="percentile 95%, paired"),
                  preflight=audit, **statistics)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(preflight=audit, decisions={s: statistics[s]["decision"]
                                                     for s in SCOPES}), indent=2))


if __name__ == "__main__":
    main()
