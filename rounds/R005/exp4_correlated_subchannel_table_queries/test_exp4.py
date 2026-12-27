"""Replay every recorded packet and mask from bytes, without encoder side objects."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
import sys
import zlib
from pathlib import Path
import numpy as np
from records import Book, datasets, truth, prior
from wire import decode, frame, crc8, read_table, DIRECT, JOINT, HALF, BRIDGE, EVIDENCE, UEP

ROOT = Path(__file__).parent


def reject(*args):
    try:
        decode(*args)
    except ValueError:
        return
    raise AssertionError("invalid packet accepted")


def test_guardrails():
    assert crc8(b"123456789") == 0xf4
    for h in (2, 4):
        pkt = frame(b"abc", 0, 0, h)
        reject((pkt, None), Book(), h, 0)
        reject((None, pkt), Book(), h)
        reject((pkt, frame(b"abc", 1, 1, h)), Book(), h)
        for bit in range(8*len(pkt)):
            corrupt = bytearray(pkt)
            corrupt[bit//8] ^= 1 << (bit%8)
            reject((bytes(corrupt), None), Book(), h)
    reject(({}, None), Book(), 0, 0)
    reject((bytes(65), None), Book(), 0, 0)


def keyed(doc, guess):
    # Truth and scores live on the evaluator side only.
    ans = truth(doc)
    rows = ans if doc.chains else ans[0]
    targets = {}
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            targets[i,j] = (value, guess[j] if doc.chains else guess[0][j], 2 if j == 2 else 1)
    if not doc.chains:
        for j, value in enumerate(ans[1]):
            targets[-1,j] = (value, guess[1][j], len(rows))
    return targets


def replay(raw, docs, params):
    with np.load(raw, allow_pickle=False) as f:
        sizes, data, modes, logged = [f[x] for x in ("lengths","wire","modes","u")]
        assert [d.key for d in docs] == f["doc"].tolist()
        assert [d.month for d in docs] == f["cluster"].tolist()
        assert [list(d.chains) for d in docs] == f["rotation"].tolist()
        if params.airports:
            assert [[r[1] for r in d.rows] for d in docs] == f["tail"].tolist()
        guesses = prior(docs)
        assert f["prior"].item() == json.dumps(guesses)
    assert sizes.max() <= 64 and sizes.shape == (len(docs), 207, 2)
    # Rebuild only the fixed protocol vocabularies. No row or document is passed.
    book = Book(*(tuple(tuple(x) if isinstance(x,list) else x for x in alphabet)
                  for alphabet in json.loads(json.dumps(list(vars(params).values())))))
    for i, doc in enumerate(docs):
        key = keyed(doc, guesses)
        for j, (h, m) in enumerate(modes.tolist()):
            a, b = [data[i,j,s,:sizes[i,j,s]].tobytes() for s in (0,1)]
            assert len(a) >= h and len(b) >= h
            if h:
                assert (a[0], b[0]) == (m, m+128)
            if m == JOINT:
                assert read_table(zlib.decompress(a[h:]+b[h:], -15), book) == (0, doc.rows, doc.total)
            if m == HALF:
                left, right = read_table(a[h:], book), read_table(b[h:], book)
                assert left[0] == 0 and right[0] == len(left[1]) and left[1]+right[1] == doc.rows
            for mask, packets in enumerate(((None,None), (a,None), (None,b), (a,b))):
                answers = decode(packets, book, h, None if h else m)
                assert mask or not answers
                assert all(key[q][0] == value for q, value in answers.items())
                if (mask and m in (DIRECT, UEP+64-h)) or (
                        mask == 3 and m in (JOINT, HALF, BRIDGE, EVIDENCE)):
                    assert len(answers) == len(key)
                num = sum(w for q, (v, g, w) in key.items() if answers.get(q, g) == v)
                assert abs(num/(4*len(doc.rows))-logged[i,j,mask]) < 1e-14
    return sizes.size, int(sizes.max())


def main(path, raw):
    test_guardrails()
    sets, _ = datasets(path)
    outputs = {k: replay(raw/(k+".npz"), docs, params) for k, (params, docs) in sets.items()}
    count = sum(n for n, _ in outputs.values())
    result = dict(passed=True, packets=count, mask_replays=count*2,
                  max_bytes=max(b for _, b in outputs.values()), by_set_count_max=outputs)
    print(json.dumps(result))
    (ROOT/"tests.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
