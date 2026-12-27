"""Preflight census before the full four-mask development screen."""
import hashlib
import json
import zlib
from pathlib import Path
import numpy as np
from records import datasets, entropy
from wire import table, packed, read_table, facts, deflate


def census(path):
    sets, audit = datasets(path)
    report = dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), audit=audit)
    for label, (book, docs) in sets.items():
        widths = []
        for doc in docs:
            raw = table(doc.rows, doc.total, book)
            assert read_table(raw, book) == (0, doc.rows, doc.total)
            core, delta = facts(doc, book)
            stream = packed(doc, book)
            mid = (len(doc.rows)+1)//2
            halves = [table(part, doc.total, book) for part in (doc.rows[:mid], doc.rows[mid:])]
            widths.append([len(x) for x in (raw, deflate(raw), core, delta,
                                            stream, zlib.compress(stream, 9), max(halves,key=len))])
        metrics = {}
        for field, x in zip(("source", "source_zlib", "short", "bridge", "direct",
                             "direct_zlib", "larger_half"), np.array(widths).T):
            metrics[field] = dict(min=int(x.min()), median=float(np.median(x)), max=int(x.max()),
                                  fit_counts={str(b): int((x <= b).sum()) for b in
                                              (60, 62, 64, 120, 124, 128)})
        report[label] = dict(n=len(docs), entropy=entropy(docs), lengths_bytes=metrics,
                             fixed_direct_repeat_full_fraction=metrics["direct"]["fit_counts"]["64"]/len(docs))
    return report


if __name__ == "__main__":
    import sys
    result = census(Path(sys.argv[1]))
    Path(sys.argv[2], "census.json").write_text(json.dumps(result, indent=2))
    for k, v in result.items():
        if isinstance(v, dict) and "entropy" in v:
            print(k, v["entropy"], {j:x["max"] for j,x in v["lengths_bytes"].items()})
        else:
            print(k,v)
