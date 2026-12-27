"""Dev manifest adapter. A query key is the one-based ordinal in the snapshot."""
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log2


@dataclass(frozen=True)
class Book:
    # Global marginal alphabets only. No row IDs, joint answers or document map.
    airports: tuple = ()
    tails: tuple = ()
    flights: tuple = ()
    routes: tuple = ()


@dataclass(frozen=True)
class Document:
    key: str
    month: str
    chains: tuple
    rows: tuple
    total: int | None = None


def amount(s):
    if s is None:
        return None
    digits = re.sub(r"\D", "", re.sub(r"[.,]00$", "", s.strip()))
    return (-1 if "-" in s else 1) * int(digits)


def receipt(r):
    p = r["ground_truth"]["gt_parse"]
    menu = p["menu"]
    rows = []
    for item in (menu if isinstance(menu, list) else [menu]):
        price = amount(item.get("price"))
        unit = amount(item.get("unitprice"))
        count = amount(item.get("cnt"))
        if unit is None and count and price is not None and price % count == 0:
            unit = price // count
        rows.append((unit, price, count))
    return Document(r["id"], r["id"], (), tuple(rows), amount(p["total"].get("total_price")))


def leg(item):
    sched = item["sched_dep_time"]
    minutes = 60 * (sched // 100) + sched % 100
    actual = (minutes + item["dep_delay"]) % 1440
    assert item["dep_time"] == actual // 60 * 100 + actual % 60
    return (minutes, item["dep_delay"], item["arr_delay"],
            (item["carrier"], item["flight"]),
            (item["origin"], item["dest"], item["distance"]))


def flight_row(r):
    a, b = r["legs"][:2]
    for rec in r["legs"]:
        assert (rec["year"], rec["month"], rec["day"], rec["tailnum"]) == (
            2013, r["month"], r["day"], r["tailnum"])
    assert a["sched_dep_time"] < b["sched_dep_time"]
    return ((r["month"] - 1) * 31 + r["day"], r["tailnum"], leg(a), leg(b))


def datasets(path):
    if path.name != "exp4_tables_dev_manifest.json" or path.parent.name != "dev_only":
        raise ValueError("expected EXP4 dev manifest")
    d = json.loads(path.read_bytes())
    assert d["split"] == "dev"
    days = defaultdict(list)
    original = []
    for doc in d["bts_documents"]:
        group = []
        for r in doc["rotations"]:
            assert r["time_block"] == doc["month_cluster"] == f"2013_M{r['month']:02}"
            row = flight_row(r)
            group.append((r["chain_id"], row))
            days[row[0]].append(group[-1])
        original.append(Document(doc["doc_id"], doc["month_cluster"], *map(tuple, zip(*group))))
    rows = [r for doc in original for r in doc.rows]
    legs = [l for r in rows for l in r[2:]]
    assert len({c for doc in original for c in doc.chains}) == len(rows)
    assert all(len(set(r[1] for _, r in g)) == len(g) for g in days.values())
    book = Book(*(tuple(sorted(set(seq))) for seq in (
        [l[4][1] for l in legs], [r[1] for r in rows],
        [l[3] for l in legs], [l[4] for l in legs])))
    sets = {}
    for k in (4, 8):
        snapshots = []
        for date, group in sorted(days.items()):
            for offset in range(0, len(group)-k+1, k):
                snapshots.append(Document(f"D{date:03}_{offset//k}", f"2013_M{(date-1)//31+1:02}",
                                          *map(tuple, zip(*group[offset:offset+k]))))
        sets[f"BTS_day_K{k}"] = (book, snapshots)
    sets["BTS_manifest_K4"] = (book, original)
    sets["CORD_v2"] = (Book(), [receipt(r) for r in d["cord_receipts"]])
    audit = dict(rotations=len(rows), tails=len(book.tails), days=len(days),
                 months=len(set(doc.month for doc in original)),
                 manifest_same_day=sum(len({r[0] for r in doc.rows}) == 1 for doc in original),
                 airport_contiguous=sum(r[2][4][1] == r[3][4][0] for r in rows),
                 third_leg_unused=sum(len(r["legs"]) > 2 for doc in d["bts_documents"]
                                      for r in doc["rotations"]))
    return sets, audit


def arithmetic(prices, total):
    values = sorted(v for v in prices if v is not None)
    check = None if total is None or len(values) < len(prices) else sum(values) == total
    gap = None if len(values) < 2 or len(values) < len(prices) else values[-1]-values[-2]
    return (total, check), gap


def truth(doc):
    if doc.chains:
        return tuple((a[1], a[4][1], (b[4][1], b[1], b[1]-a[2])) for _, _, a, b in doc.rows)
    return tuple(row[:2] for row in doc.rows), arithmetic([r[1] for r in doc.rows], doc.total)


def mode(values):
    return Counter(values).most_common(1)[0][0]


def prior(docs):
    answers = [truth(doc) for doc in docs]
    if docs[0].chains:
        return tuple(map(mode, zip(*(row for ans in answers for row in ans))))
    return (tuple(map(mode, zip(*(row for ans in answers for row in ans[0])))),
            tuple(map(mode, zip(*(ans[1] for ans in answers)))))


def collision(values):
    hist = Counter(values)
    n = hist.total()
    return -log2(sum(v*v for v in hist.values()) / (n*n))


def entropy(docs):
    vectors = [truth(doc) for doc in docs]
    result = dict(empirical_joint_H2_bits=collision(vectors),
                  empirical_support_ceiling_bits=log2(len(docs)), overload_proved=False)
    if docs[0].chains:
        bits = list(map(collision, zip(*vectors)))
        # Separate product law: one independent draw per ordinal, S fixed protocol.
        result.update(product_pool_H2_by_position=bits, product_pool_sum_bits=sum(bits),
                      product_pool_exceeds_1024=sum(bits) > 1024)
        assert sum(bits) <= 1024
    return result
