#!/usr/bin/env python3
"""
Build strictly zero-intersection, source-unit-disjoint dev vs confirm_holdout manifests for Round 2 external datasets:
  1) Google Speech Commands v0.02 Core-10 (CC-BY-4.0, grouped strictly by speaker_id: 119 dev vs 120 confirm_holdout speakers)
  2) UCI HAPT-341 Continuous Raw 50Hz Inertial Streams (CC-BY-4.0, grouped strictly by human user_id: 15 dev vs 15 confirm_holdout subjects)
  3) UCI Sentiment-331 Multi-Domain Sentences (CC-BY-4.0, text-deduplicated first, then grouped into disjoint 3-domain triplets: dev vs confirm_holdout, zero text overlap)
Outputs rounds/round2/audits/R2_split_verification_report.json so Stage 4 --split dev NEVER opens *_confirm_holdout.json!
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

WT_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = WT_ROOT / "datasets" / "external"
MAN_DIR = WT_ROOT / "datasets" / "manifests"
AUD_DIR = WT_ROOT / "rounds" / "round2" / "audits"
MAN_DIR.mkdir(parents=True, exist_ok=True)
AUD_DIR.mkdir(parents=True, exist_ok=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def prepare_uci_hapt() -> dict:
    raw_dir = EXT_DIR / "uci_hapt" / "extracted" / "RawData"
    labels_path = raw_dir / "labels.txt"
    assert labels_path.exists(), f"Missing {labels_path}"

    # Parse labels.txt: exp_id user_id act_id start_sample end_sample
    # Activity IDs 1..6: standing/sitting/laying/walking/downstairs/upstairs; 7..12: 6 postural transitions!
    labels_by_exp_user: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for line in labels_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            exp_id, user_id, act_id, st, en = map(int, parts)
            labels_by_exp_user[(exp_id, user_id)].append({
                "act_id": act_id,
                "is_postural_transition": bool(act_id >= 7),
                "start_sample": st,
                "end_sample": en,
            })

    by_user: dict[int, list[dict]] = defaultdict(list)
    for acc_p in sorted(raw_dir.glob("acc_exp*_user*.txt")):
        m = re.match(r"acc_exp(\d+)_user(\d+)\.txt", acc_p.name)
        assert m, f"Unexpected filename {acc_p.name}"
        exp_id, user_id = int(m.group(1)), int(m.group(2))
        gyro_p = raw_dir / f"gyro_exp{exp_id:02d}_user{user_id:02d}.txt"
        assert gyro_p.exists(), f"Missing {gyro_p}"
        n_lines = sum(1 for _ in acc_p.open())
        segs = sorted(labels_by_exp_user.get((exp_id, user_id), []), key=lambda x: x["start_sample"])
        by_user[user_id].append({
            "recording_id": f"exp{exp_id:02d}_user{user_id:02d}",
            "exp_id": exp_id,
            "user_id": user_id,
            "num_samples_50hz": n_lines,
            "acc_rel_path": str(acc_p.relative_to(WT_ROOT)),
            "gyro_rel_path": str(gyro_p.relative_to(WT_ROOT)),
            "acc_sha256": sha256_bytes(acc_p.read_bytes()),
            "gyro_sha256": sha256_bytes(gyro_p.read_bytes()),
            "num_postural_transitions": sum(1 for s in segs if s["is_postural_transition"]),
            "segments": segs,
        })

    users = sorted(by_user.keys())
    rng = np.random.default_rng(20261227)
    perm_users = [users[i] for i in rng.permutation(len(users))]
    mid = len(perm_users) // 2
    dev_users = sorted(perm_users[:mid])
    conf_users = sorted(perm_users[mid:])
    assert len(set(dev_users) & set(conf_users)) == 0

    dev_recs = [{"user_id": u, "recordings": by_user[u]} for u in dev_users]
    conf_recs = [{"user_id": u, "recordings": by_user[u]} for u in conf_users]

    dev_hashes = {r["acc_sha256"] for u in dev_recs for r in u["recordings"]} | {r["gyro_sha256"] for u in dev_recs for r in u["recordings"]}
    conf_hashes = {r["acc_sha256"] for u in conf_recs for r in u["recordings"]} | {r["gyro_sha256"] for u in conf_recs for r in u["recordings"]}
    assert len(dev_hashes & conf_hashes) == 0

    (MAN_DIR / "uci_hapt_dev.json").write_text(json.dumps(dev_recs, indent=2))
    (MAN_DIR / "uci_hapt_confirm_holdout.json").write_text(json.dumps(conf_recs, indent=2))
    return {
        "dataset": "UCI-HAPT-341-Raw50Hz",
        "official_url": "https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions",
        "license": "CC-BY-4.0",
        "unit_of_independence": "human_subject_user_id",
        "dev_subjects": len(dev_recs),
        "confirm_holdout_subjects": len(conf_recs),
        "dev_recordings": sum(len(u["recordings"]) for u in dev_recs),
        "confirm_holdout_recordings": sum(len(u["recordings"]) for u in conf_recs),
        "subject_id_intersection": 0,
        "raw_file_sha256_intersection": 0,
    }


def prepare_uci_sentiment_triplets() -> dict:
    base = EXT_DIR / "uci_sentiment" / "extracted" / "sentiment labelled sentences"
    domains = [
        ("imdb", base / "imdb_labelled.txt"),
        ("amazon", base / "amazon_cells_labelled.txt"),
        ("yelp", base / "yelp_labelled.txt"),
    ]
    seen_texts: set[str] = set()
    by_dom: dict[str, list[dict]] = {}
    for dname, fpath in domains:
        assert fpath.exists(), f"Missing {fpath}"
        rows = []
        for idx, line in enumerate(fpath.read_text(encoding="utf-8", errors="ignore").splitlines()):
            if "\t" not in line:
                continue
            txt, lab_s = line.rsplit("\t", 1)
            lab_s = lab_s.strip()
            if lab_s not in ("0", "1"):
                continue
            nt = norm_text(txt)
            if len(nt) < 5 or nt in seen_texts:
                continue
            seen_texts.add(nt)
            rows.append({
                "sent_id": f"{dname}:{idx:04d}",
                "domain": dname,
                "text": txt.strip(),
                "norm_sha256": sha256_bytes(nt.encode("utf-8")),
                "label": int(lab_s),
            })
        by_dom[dname] = rows

    n_triplets = min(len(v) for v in by_dom.values())
    rng = np.random.default_rng(20261228)
    triplets = []
    perms = {d: rng.permutation(len(by_dom[d]))[:n_triplets] for d in by_dom}
    for k in range(n_triplets):
        t_items = [by_dom[d][int(perms[d][k])] for d in ("imdb", "amazon", "yelp")]
        triplets.append({
            "triplet_id": f"sent_triplet_{k:04d}",
            "tasks": t_items,
            "labels": [x["label"] for x in t_items],
        })

    mid = n_triplets // 2
    dev_t = triplets[:mid]
    conf_t = triplets[mid:]

    dev_sids = {x["sent_id"] for t in dev_t for x in t["tasks"]}
    conf_sids = {x["sent_id"] for t in conf_t for x in t["tasks"]}
    dev_shas = {x["norm_sha256"] for t in dev_t for x in t["tasks"]}
    conf_shas = {x["norm_sha256"] for t in conf_t for x in t["tasks"]}
    assert len(dev_sids & conf_sids) == 0
    assert len(dev_shas & conf_shas) == 0

    (MAN_DIR / "uci_sentiment_triplets_dev.json").write_text(json.dumps(dev_t, ensure_ascii=False, indent=2))
    (MAN_DIR / "uci_sentiment_triplets_confirm_holdout.json").write_text(json.dumps(conf_t, ensure_ascii=False, indent=2))
    return {
        "dataset": "UCI-Sentiment-331-Disjoint-3Domain-Triplets",
        "official_url": "https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences",
        "license": "CC-BY-4.0",
        "unit_of_independence": "disjoint_3sentence_triplet",
        "dev_triplets": len(dev_t),
        "confirm_holdout_triplets": len(conf_t),
        "sentence_id_intersection": 0,
        "normalized_text_sha256_intersection": 0,
    }


def verify_speech_commands_existing() -> dict:
    dev_sc = json.loads((MAN_DIR / "speech_commands_v002_dev.json").read_text())
    conf_sc = json.loads((MAN_DIR / "speech_commands_v002_confirm_holdout.json").read_text())
    dev_spk = {r["speaker_id"] for r in dev_sc}
    conf_spk = {r["speaker_id"] for r in conf_sc}
    dev_sha = {r["sha256"] for r in dev_sc}
    conf_sha = {r["sha256"] for r in conf_sc}
    assert len(dev_spk & conf_spk) == 0
    assert len(dev_sha & conf_sha) == 0
    return {
        "dataset": "Google-Speech-Commands-v0.02-Core10",
        "official_url": "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz",
        "license": "CC-BY-4.0",
        "unit_of_independence": "human_speaker_id",
        "dev_speakers": len(dev_spk),
        "confirm_holdout_speakers": len(conf_spk),
        "dev_utterances": len(dev_sc),
        "confirm_holdout_utterances": len(conf_sc),
        "speaker_id_intersection": 0,
        "wav_sha256_intersection": 0,
    }


def main() -> None:
    rep = {
        "speech_commands_v002": verify_speech_commands_existing(),
        "uci_hapt_341": prepare_uci_hapt(),
        "uci_sentiment_331": prepare_uci_sentiment_triplets(),
    }
    out_p = AUD_DIR / "R2_split_verification_report.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print("=== ROUND 2 SPLITS VERIFIED ZERO-INTERSECTION ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
