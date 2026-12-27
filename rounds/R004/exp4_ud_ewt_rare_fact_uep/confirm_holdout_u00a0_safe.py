#!/usr/bin/env python3
"""Attempt #2 one-shot Stage 5 UD-English-EWT holdout confirmation wrapper.

Preserves Attempt #1's `stage5_started.json` (which halted at `language.py:119` on a UTF-8
non-breaking space U+00A0 `\\xc2\\xa0` before capacity/Stage-A/Stage-B ran, producing 0 outputs)
and leaves all five frozen development source files and `calibration_lock.json` byte-identical.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import language
import run_exp4


def align_utf8_ws(docs, lm, gold):
    """Identical to language.align (bit-identical on dev), plus UTF-8 NBSP whitespace skip."""
    data, spans, facts = bytearray(), [], []
    sid = 0
    for d, (_, wire, sents) in enumerate(docs):
        a = pos = len(data)
        data.extend(wire)
        n_len = len(data)
        for words, labels in sents:
            for j, (surface, c) in enumerate(zip(words, language.windows(words))):
                while pos < n_len:
                    if data[pos] in b" \t\n\r":
                        pos += 1
                    elif data[pos : pos + 2] == b"\xc2\xa0":
                        pos += 2
                    elif data[pos : pos + 3] in (b"\xe2\x80\x89", b"\xe2\x80\xaf", b"\xe3\x80\x80"):
                        pos += 3
                    else:
                        break
                sb = surface.encode()
                end = pos + len(sb)
                assert data[pos:end] == sb, (d, sid, surface)
                w = language.norm(surface)
                cnt = lm.freq[w]
                st = "OOV" if not cnt else "R" if cnt <= 2 else "C" if cnt >= 20 else "mid"
                facts.append((d, sid, pos, end, w, st, labels[j] if gold else (), c))
                pos = end
            sid += 1
        spans.append((a, len(data)))
    return bytes(data), spans, facts


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--holdout_manifest", required=True)
    parser.add_argument("--lock_file", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--allow_holdout_confirm_attempt2", action="store_true", required=True)
    args = parser.parse_args()
    if not args.allow_holdout_confirm_attempt2:
        raise SystemExit("Explicit attempt-2 flag required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CPU-only execution requires empty CUDA_VISIBLE_DEVICES")

    public = run_exp4.guard(Path(__file__).resolve().parent)
    raw = run_exp4.guard(args.raw_dir)
    assert raw.is_dir() and raw.resolve() != public
    assert (public / "stage5_started.json").exists(), "Expected Attempt #1 marker stage5_started.json"
    assert not (raw / "holdout_per_doc.jsonl").exists(), "Refusing to rerun when holdout_per_doc.jsonl already exists"

    manifest_bytes = run_exp4.guard(args.manifest).read_bytes()
    m = json.loads(manifest_bytes)
    train = run_exp4.load_file(m, "train")
    train_ids = [v["doc_id"] for v in m["lm_train_docs"] + m["dev_cal_docs"]]
    assert len(set(train_ids)) == 540

    lock_path = run_exp4.guard(args.lock_file)
    lock = json.loads(lock_path.read_bytes())
    frozen = dict(
        manifest_sha256=language.sha(manifest_bytes),
        train_sha256=language.sha(train),
        code=run_exp4.fingerprint(),
        seed=language.SEED,
        K_src=run_exp4.K,
        fit_docs=440,
        cal_docs=100,
    )
    assert all(lock[k] == v for k, v in frozen.items()), "Frozen dev code or lock changed!"
    lock_digest = language.sha(lock_path.read_bytes())
    prior = json.loads((public / "dev_summary.json").read_bytes())
    assert prior["meta"]["lock_sha256"] == lock_digest

    hm_bytes = run_exp4.guard(args.holdout_manifest, True).read_bytes()
    assert language.sha(hm_bytes) == "aa0a98740cf0a93bf795b1c305b98824f6e9b68351e81440636c326780f8b853"
    hm = json.loads(hm_bytes)
    subset = hm["holdout_docs"]
    ids = [v["doc_id"] for v in subset]
    assert len(ids) == len(set(ids)) == 316 and set(ids).isdisjoint(train_ids)

    run_exp4.dump(
        public / "stage5_attempt2_started.json",
        dict(
            attempt=2,
            attempt1_failure="language.py:119 ASCII whitespace loop missed UTF-8 U+00A0 before capacity/StageA/StageB",
            lock_sha256=lock_digest,
            wrapper_sha256=language.sha(Path(__file__).read_bytes()),
        ),
        exclusive=True,
    )

    lm = language.LM(language.documents(train, m["lm_train_docs"]))
    blob = run_exp4.load_file(hm, "test", True)

    # Patch only align whitespace handling in memory; frozen files on disk stay untouched
    run_exp4.align = align_utf8_ws
    info = dict(
        split="holdout",
        lock_sha256=lock_digest,
        eval_sha256=language.sha(blob),
        train_sha256=language.sha(train),
        manifest_sha256=language.sha(manifest_bytes),
        code=run_exp4.fingerprint(),
    )
    run_exp4.execute(lm, language.documents(blob, subset, True), lock, raw, public, "holdout", args.workers, info)
    assert language.sha(lock_path.read_bytes()) == lock_digest
    print("EXP4_HOLDOUT_CONFIRM_COMPLETE=1", flush=True)


if __name__ == "__main__":
    main()
