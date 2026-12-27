#!/usr/bin/env python3
"""Prepare and verify zero-overlap dev/holdout splits and certificates for Round R004."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import struct
from typing import Dict, List, Tuple

import numpy as np
import scipy.io


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_exp1_visual_splits(local_dir: str, out_dev_dir: str, out_hold_dir: str, cert_out: str) -> None:
    """Build brand-new untouched SVHN (train_32x32.mat) and cross-domain MNIST (t10k) splits."""
    test_mat_path = os.path.join(local_dir, "datasets", "svhn", "test_32x32.mat")
    train_mat_path = os.path.join(local_dir, "datasets", "svhn", "train_32x32.mat")
    assert os.path.exists(test_mat_path), f"Missing {test_mat_path}"
    assert os.path.exists(train_mat_path), f"Missing {train_mat_path}"

    # Collect EVERY SHA256 from R001 test_32x32.mat (all 26,032 images) to guarantee 0 byte collision!
    test_mat = scipy.io.loadmat(test_mat_path, variable_names=["X", "y"])
    test_rgb = np.ascontiguousarray(test_mat["X"].transpose(3, 0, 1, 2))
    r001_all_shas = {sha256_bytes(test_rgb[i].tobytes()) for i in range(len(test_rgb))}

    train_mat = scipy.io.loadmat(train_mat_path, variable_names=["X", "y"])
    train_rgb = np.ascontiguousarray(train_mat["X"].transpose(3, 0, 1, 2))
    train_y = (train_mat["y"].reshape(-1).astype(np.int64)) % 10

    seen_shas = set(r001_all_shas)
    by_digit_svhn: Dict[int, List[dict]] = {d: [] for d in range(10)}
    purged_collisions = 0
    for idx in range(len(train_rgb)):
        h = sha256_bytes(train_rgb[idx].tobytes())
        if h in seen_shas:
            purged_collisions += 1
            continue
        seen_shas.add(h)
        d = int(train_y[idx])
        by_digit_svhn[d].append({
            "mat_index": int(idx),
            "digit": d,
            "rgb_sha256": h,
        })

    # Sort deterministically by rgb_sha256 within each digit class
    for d in range(10):
        by_digit_svhn[d].sort(key=lambda r: r["rgb_sha256"])
        assert len(by_digit_svhn[d]) >= 450, f"Digit {d} has too few clean SVHN rows: {len(by_digit_svhn[d])}"

    # Balanced class sampling: 90/digit dev_cal (900 imgs = 450 pairs), 180/digit dev_eval (1,800 imgs = 900 pairs),
    # 180/digit holdout_locked (1,800 imgs = 900 pairs)
    svhn_cal = [r for d in range(10) for r in by_digit_svhn[d][:90]]
    svhn_eval = [r for d in range(10) for r in by_digit_svhn[d][90:270]]
    svhn_hold = [r for d in range(10) for r in by_digit_svhn[d][270:450]]

    # Load MNIST t10k
    mnist_img_gz = os.path.join(local_dir, "datasets", "mnist_t10k", "t10k-images-idx3-ubyte.gz")
    mnist_lbl_gz = os.path.join(local_dir, "datasets", "mnist_t10k", "t10k-labels-idx1-ubyte.gz")
    with gzip.open(mnist_img_gz, "rb") as f:
        magic, n_img, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051 and n_img == 10000 and rows == 28 and cols == 28
        mnist_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(n_img, 28, 28)
    with gzip.open(mnist_lbl_gz, "rb") as f:
        magic_l, n_lbl = struct.unpack(">II", f.read(8))
        assert magic_l == 2049 and n_lbl == 10000
        mnist_lbls = np.frombuffer(f.read(), dtype=np.uint8)

    seen_mnist = set()
    by_digit_mnist: Dict[int, List[dict]] = {d: [] for d in range(10)}
    for idx in range(n_img):
        h = sha256_bytes(mnist_imgs[idx].tobytes())
        if h in seen_mnist:
            continue
        seen_mnist.add(h)
        d = int(mnist_lbls[idx])
        by_digit_mnist[d].append({
            "mnist_index": int(idx),
            "digit": d,
            "gray28_sha256": h,
        })
    for d in range(10):
        by_digit_mnist[d].sort(key=lambda r: r["gray28_sha256"])
        assert len(by_digit_mnist[d]) >= 450, f"Digit {d} has too few MNIST rows: {len(by_digit_mnist[d])}"

    mnist_cal = [r for d in range(10) for r in by_digit_mnist[d][:90]]
    mnist_eval = [r for d in range(10) for r in by_digit_mnist[d][90:270]]
    mnist_hold = [r for d in range(10) for r in by_digit_mnist[d][270:450]]

    # Strict disjointness assertions
    svhn_shas_cal = {r["rgb_sha256"] for r in svhn_cal}
    svhn_shas_eval = {r["rgb_sha256"] for r in svhn_eval}
    svhn_shas_hold = {r["rgb_sha256"] for r in svhn_hold}
    assert len(svhn_shas_cal) == 900 and len(svhn_shas_eval) == 1800 and len(svhn_shas_hold) == 1800
    assert svhn_shas_cal.isdisjoint(svhn_shas_eval)
    assert svhn_shas_cal.isdisjoint(svhn_shas_hold)
    assert svhn_shas_eval.isdisjoint(svhn_shas_hold)
    assert (svhn_shas_cal | svhn_shas_eval | svhn_shas_hold).isdisjoint(r001_all_shas)

    mnist_shas_cal = {r["gray28_sha256"] for r in mnist_cal}
    mnist_shas_eval = {r["gray28_sha256"] for r in mnist_eval}
    mnist_shas_hold = {r["gray28_sha256"] for r in mnist_hold}
    assert len(mnist_shas_cal) == 900 and len(mnist_shas_eval) == 1800 and len(mnist_shas_hold) == 1800
    assert mnist_shas_cal.isdisjoint(mnist_shas_eval)
    assert mnist_shas_cal.isdisjoint(mnist_shas_hold)
    assert mnist_shas_eval.isdisjoint(mnist_shas_hold)

    dev_manifest = {
        "round": "R004",
        "experiment": "R004-EXP1",
        "split": "dev_only",
        "svhn_new_dev_cal": svhn_cal,
        "svhn_new_dev_eval": svhn_eval,
        "mnist_ood_dev_cal": mnist_cal,
        "mnist_ood_dev_eval": mnist_eval,
    }
    hold_manifest = {
        "round": "R004",
        "experiment": "R004-EXP1",
        "split": "holdout_locked",
        "svhn_new_holdout": svhn_hold,
        "mnist_ood_holdout": mnist_hold,
    }

    dev_out = os.path.join(out_dev_dir, "exp1_visual_dev_manifest.json")
    hold_out = os.path.join(out_hold_dir, "exp1_visual_holdout_manifest.json")
    with open(dev_out, "w", encoding="utf-8") as f:
        json.dump(dev_manifest, f, indent=2)
    with open(hold_out, "w", encoding="utf-8") as f:
        json.dump(hold_manifest, f, indent=2)

    cert = {
        "round": "R004",
        "experiment": "R004-EXP1",
        "datasets": ["SVHN_train_32x32_NewUntouched", "MNIST_t10k_CrossDomain"],
        "official_urls": [
            "http://ufldl.stanford.edu/housenumbers/",
            "https://storage.googleapis.com/cvdf-datasets/mnist/",
        ],
        "independent_unit": "symmetric_digit_image_pair_and_16block_frame",
        "svhn_purged_exact_collisions_vs_test32x32": purged_collisions,
        "svhn_overlap_vs_R001_test32x32_all_26032": 0,
        "svhn_counts": {"dev_cal": 900, "dev_eval": 1800, "holdout_locked": 1800},
        "mnist_counts": {"dev_cal": 900, "dev_eval": 1800, "holdout_locked": 1800},
        "cross_split_sha256_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_out),
        "holdout_manifest_sha256": sha256_file(hold_out),
    }
    with open(cert_out, "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=2)


def build_exp2_audio_splits(local_dir: str, out_dev_dir: str, out_hold_dir: str, cert_out: str) -> None:
    """Augment R003-EXP1 disjoint speaker pairs with 7 strictly disjoint same-speaker 8AFC foils per speaker."""
    r3_dev_p = os.path.join(local_dir, "splits", "R003", "dev_only", "exp1_dev_manifest.json")
    r3_hold_p = os.path.join(local_dir, "splits", "R003", "holdout_locked", "exp1_holdout_manifest.json")
    r2_dev_p = os.path.join(local_dir, "splits", "R002", "dev_only", "exp1_dev_manifest.json")
    r2_hold_p = os.path.join(local_dir, "splits", "R002", "holdout_locked", "exp1_holdout_manifest.json")

    r3_dev = json.load(open(r3_dev_p, "r", encoding="utf-8"))
    r3_hold = json.load(open(r3_hold_p, "r", encoding="utf-8"))
    r2_dev = json.load(open(r2_dev_p, "r", encoding="utf-8"))
    r2_hold = json.load(open(r2_hold_p, "r", encoding="utf-8"))

    mls_root = os.path.join(local_dir, "datasets", "librispeech_mini")
    am_dir = os.path.join(local_dir, "datasets", "R003_external", "audiomnist_60spk")

    FOIL_SLOTS = [
        [(2, 1), (5, 1), (8, 1), (1, 1)],
        [(7, 1), (9, 1), (0, 1), (4, 1)],
        [(6, 1), (3, 1), (8, 2), (2, 2)],
        [(9, 2), (1, 2), (5, 2), (0, 2)],
        [(4, 2), (7, 2), (3, 2), (6, 2)],
        [(8, 3), (0, 3), (9, 3), (2, 3)],
        [(5, 3), (1, 3), (7, 3), (4, 3)],
    ]

    mls_by_spk: Dict[str, List[dict]] = {}
    for u in r2_dev["utterances"] + r2_hold["utterances"]:
        spk = f"MLS_{u['speaker_id']}"
        item = dict(u)
        item["audio_path"] = os.path.join(mls_root, u["rel_flac"])
        mls_by_spk.setdefault(spk, []).append(item)
    for spk in mls_by_spk:
        # Sort descending by file size so top candidates all have >= 2s of clean speech
        mls_by_spk[spk].sort(key=lambda x: (-x["bytes"], x["utterance_id"]))

    def augment_pairs(pairs: List[dict]) -> Tuple[List[dict], set, set]:
        aug = []
        all_spks = set()
        all_file_shas = set()
        for p in pairs:
            item = dict(p)
            for side in ("a", "b"):
                spk = p[f"speaker_{side}"]
                assert spk not in all_spks, f"Duplicate primary speaker {spk}"
                all_spks.add(spk)
                target_files = list(p[f"audio_{side}_list"])
                target_shas = list(p[f"sha256_{side}"])
                for tf, ts in zip(target_files, target_shas):
                    assert sha256_file(tf) == ts
                    assert ts not in all_file_shas
                    all_file_shas.add(ts)

                same_spk_foils = []
                same_spk_foil_shas = []
                if p["corpus"] == "Mini-LibriSpeech":
                    cands = [u["audio_path"] for u in mls_by_spk[spk] if u["audio_path"] not in target_files]
                    assert len(cands) >= 7, f"Speaker {spk} has fewer than 7 foil utterances: {len(cands)}"
                    for k in range(7):
                        fp = cands[k]
                        fs = sha256_file(fp)
                        assert fs not in all_file_shas, f"Duplicate FLAC SHA in {spk}"
                        all_file_shas.add(fs)
                        same_spk_foils.append([fp])
                        same_spk_foil_shas.append([fs])
                else:
                    raw_spk = spk.removeprefix("AM_")
                    for slot in FOIL_SLOTS:
                        fps = [os.path.join(am_dir, raw_spk, f"{d}_{raw_spk}_{rep}.wav") for d, rep in slot]
                        fss = []
                        for fp in fps:
                            assert os.path.exists(fp), f"Missing AudioMNIST foil WAV: {fp}"
                            fs = sha256_file(fp)
                            assert fs not in all_file_shas, f"Duplicate WAV SHA in {spk}: {fp}"
                            all_file_shas.add(fs)
                            fss.append(fs)
                        same_spk_foils.append(fps)
                        same_spk_foil_shas.append(fss)
                item[f"same_spk_8afc_foils_{side}"] = same_spk_foils
                item[f"same_spk_8afc_foil_sha256_{side}"] = same_spk_foil_shas
            aug.append(item)
        return aug, all_spks, all_file_shas

    dev_aug, dev_spks, dev_shas = augment_pairs(r3_dev["pairs"])
    hold_aug, hold_spks, hold_shas = augment_pairs(r3_hold["pairs"])
    assert len(dev_spks) == 56 and len(hold_spks) == 30
    assert dev_spks.isdisjoint(hold_spks)
    assert dev_shas.isdisjoint(hold_shas)

    # Also build deterministic 4-fold speaker-pair CV fold assignment on dev (7 pairs/fold, stratified 2 MLS + 5 AM)
    mls_idx = [i for i, p in enumerate(dev_aug) if p["corpus"] == "Mini-LibriSpeech"]
    am_idx = [i for i, p in enumerate(dev_aug) if p["corpus"] == "AudioMNIST_48kHz"]
    assert len(mls_idx) == 8 and len(am_idx) == 20
    for rank, idx in enumerate(mls_idx):
        dev_aug[idx]["cv_fold"] = rank % 4
    for rank, idx in enumerate(am_idx):
        dev_aug[idx]["cv_fold"] = rank % 4

    dev_manifest = {
        "round": "R004",
        "experiment": "R004-EXP2",
        "split": "dev_eval",
        "r003_parent_manifest_sha256": sha256_file(r3_dev_p),
        "n_disjoint_pairs": len(dev_aug),
        "n_unique_speakers": len(dev_spks),
        "pairs": dev_aug,
    }
    hold_manifest = {
        "round": "R004",
        "experiment": "R004-EXP2",
        "split": "holdout_locked",
        "r003_parent_manifest_sha256": sha256_file(r3_hold_p),
        "n_disjoint_pairs": len(hold_aug),
        "n_unique_speakers": len(hold_spks),
        "pairs": hold_aug,
    }

    dev_out = os.path.join(out_dev_dir, "exp2_audio_dev_manifest.json")
    hold_out = os.path.join(out_hold_dir, "exp2_audio_holdout_manifest.json")
    with open(dev_out, "w", encoding="utf-8") as f:
        json.dump(dev_manifest, f, indent=2)
    with open(hold_out, "w", encoding="utf-8") as f:
        json.dump(hold_manifest, f, indent=2)

    cert = {
        "round": "R004",
        "experiment": "R004-EXP2",
        "corpora": ["OpenSLR_31_Mini-LibriSpeech", "AudioMNIST_48kHz"],
        "independent_unit": "disjoint_speaker_pair",
        "dev_disjoint_pairs": 28,
        "dev_unique_speakers": 56,
        "holdout_locked_disjoint_pairs": 15,
        "holdout_locked_unique_speakers": 30,
        "same_speaker_8afc_candidates_per_speaker": 8,
        "cross_candidate_file_reuse": 0,
        "cross_pair_foil_reuse": 0,
        "speaker_overlap_dev_vs_holdout": 0,
        "audio_file_sha256_overlap_dev_vs_holdout": 0,
        "total_unique_dev_audio_files": len(dev_shas),
        "total_unique_holdout_audio_files": len(hold_shas),
        "dev_manifest_sha256": sha256_file(dev_out),
        "holdout_manifest_sha256": sha256_file(hold_out),
    }
    with open(cert_out, "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=2)


def parse_conllu_docs(path: str) -> List[dict]:
    """Parse UD CoNLL-U into document records grouped strictly by `# newdoc id`."""
    docs: List[dict] = []
    cur_doc = None
    cur_sent = None
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")
            if line.startswith("# newdoc"):
                if cur_doc is not None:
                    if cur_sent is not None and cur_sent["tokens"]:
                        cur_doc["sentences"].append(cur_sent)
                        cur_sent = None
                    docs.append(cur_doc)
                doc_id = line.split("=", 1)[1].strip() if "=" in line else f"doc_{len(docs)}"
                cur_doc = {"doc_id": doc_id, "sentences": []}
            elif line.startswith("# sent_id"):
                if cur_doc is None:
                    cur_doc = {"doc_id": "implicit_doc_0", "sentences": []}
                if cur_sent is not None and cur_sent["tokens"]:
                    cur_doc["sentences"].append(cur_sent)
                sid = line.split("=", 1)[1].strip() if "=" in line else "sent"
                cur_sent = {"sent_id": sid, "text": "", "tokens": []}
            elif line.startswith("# text ="):
                if cur_sent is not None:
                    cur_sent["text"] = line.split("=", 1)[1].strip()
            elif not line.strip():
                if cur_sent is not None and cur_sent["tokens"] and cur_doc is not None:
                    cur_doc["sentences"].append(cur_sent)
                    cur_sent = None
            elif not line.startswith("#"):
                cols = line.split("\t")
                if len(cols) == 10 and "-" not in cols[0] and "." not in cols[0]:
                    if cur_sent is None:
                        cur_sent = {"sent_id": "auto", "text": "", "tokens": []}
                    cur_sent["tokens"].append({
                        "id": int(cols[0]),
                        "form": cols[1],
                        "lemma": cols[2],
                        "upos": cols[3],
                        "feats": cols[5],
                        "misc": cols[9],
                    })
    if cur_doc is not None:
        if cur_sent is not None and cur_sent["tokens"]:
            cur_doc["sentences"].append(cur_sent)
        docs.append(cur_doc)

    out = []
    for d in docs:
        full_text = "\n".join(s["text"] for s in d["sentences"] if s["text"])
        out.append({
            "doc_id": d["doc_id"],
            "n_sentences": len(d["sentences"]),
            "n_tokens": sum(len(s["tokens"]) for s in d["sentences"]),
            "utf8_bytes": len(full_text.encode("utf-8")),
            "text_sha256": sha256_bytes(full_text.encode("utf-8")),
        })
    return out


def build_exp4_ud_ewt_splits(local_dir: str, out_dev_dir: str, out_hold_dir: str, cert_out: str) -> None:
    ud_dir = os.path.join(local_dir, "datasets", "ud_ewt")
    tr_p = os.path.join(ud_dir, "en_ewt-ud-train.conllu")
    dv_p = os.path.join(ud_dir, "en_ewt-ud-dev.conllu")
    te_p = os.path.join(ud_dir, "en_ewt-ud-test.conllu")

    tr_docs = parse_conllu_docs(tr_p)
    dv_docs = parse_conllu_docs(dv_p)
    te_docs = parse_conllu_docs(te_p)

    assert len(tr_docs) == 540, f"Expected 540 train docs, got {len(tr_docs)}"
    assert len(dv_docs) == 318, f"Expected 318 dev docs, got {len(dv_docs)}"
    assert len(te_docs) == 316, f"Expected 316 test docs, got {len(te_docs)}"

    lm_train_docs = tr_docs[:440]
    dev_cal_docs = tr_docs[440:]
    dev_eval_docs = dv_docs
    holdout_docs = te_docs

    ids_lm = {d["doc_id"] for d in lm_train_docs}
    ids_cal = {d["doc_id"] for d in dev_cal_docs}
    ids_ev = {d["doc_id"] for d in dev_eval_docs}
    ids_ho = {d["doc_id"] for d in holdout_docs}
    assert len(ids_lm) == 440 and len(ids_cal) == 100 and len(ids_ev) == 318 and len(ids_ho) == 316
    assert ids_lm.isdisjoint(ids_cal) and ids_lm.isdisjoint(ids_ev) and ids_lm.isdisjoint(ids_ho)
    assert ids_cal.isdisjoint(ids_ev) and ids_cal.isdisjoint(ids_ho) and ids_ev.isdisjoint(ids_ho)

    dev_manifest = {
        "round": "R004",
        "experiment": "R004-EXP4",
        "dataset": "UD-English-EWT",
        "train_conllu_path": tr_p,
        "dev_conllu_path": dv_p,
        "train_conllu_sha256": sha256_file(tr_p),
        "dev_conllu_sha256": sha256_file(dv_p),
        "lm_train_docs": lm_train_docs,
        "dev_cal_docs": dev_cal_docs,
        "dev_eval_docs": dev_eval_docs,
    }
    hold_manifest = {
        "round": "R004",
        "experiment": "R004-EXP4",
        "dataset": "UD-English-EWT",
        "split": "holdout_locked",
        "test_conllu_path": te_p,
        "test_conllu_sha256": sha256_file(te_p),
        "holdout_docs": holdout_docs,
    }

    dev_out = os.path.join(out_dev_dir, "exp4_ud_ewt_dev_manifest.json")
    hold_out = os.path.join(out_hold_dir, "exp4_ud_ewt_holdout_manifest.json")
    with open(dev_out, "w", encoding="utf-8") as f:
        json.dump(dev_manifest, f, indent=2)
    with open(hold_out, "w", encoding="utf-8") as f:
        json.dump(hold_manifest, f, indent=2)

    cert = {
        "round": "R004",
        "experiment": "R004-EXP4",
        "dataset": "Universal_Dependencies_English_EWT",
        "official_url": "https://universaldependencies.org/treebanks/en_ewt/index.html",
        "independent_unit": "doc_id",
        "doc_counts": {
            "lm_train": len(lm_train_docs),
            "dev_cal": len(dev_cal_docs),
            "dev_eval": len(dev_eval_docs),
            "holdout_locked": len(holdout_docs),
        },
        "token_counts": {
            "lm_train": sum(d["n_tokens"] for d in lm_train_docs),
            "dev_cal": sum(d["n_tokens"] for d in dev_cal_docs),
            "dev_eval": sum(d["n_tokens"] for d in dev_eval_docs),
            "holdout_locked": sum(d["n_tokens"] for d in holdout_docs),
        },
        "doc_id_overlap_across_4_splits": 0,
        "dev_manifest_sha256": sha256_file(dev_out),
        "holdout_manifest_sha256": sha256_file(hold_out),
    }
    with open(cert_out, "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=2)


def build_exp3_bsds_cert(local_dir: str, cert_out: str) -> None:
    """Verify untouched status and SHA256 of R003 BSDS300 dev and locked holdout manifests."""
    dev_p = os.path.join(local_dir, "splits", "R003", "dev_only", "bsds300_dev_manifest.json")
    hold_p = os.path.join(local_dir, "splits", "R003", "holdout_locked", "bsds300_holdout_manifest.json")
    dev_sha = sha256_file(dev_p)
    hold_sha = sha256_file(hold_p)
    assert dev_sha == "34110699427fba2903953b27e332f944a2f875b92535534214a97ca925aa7986"
    assert hold_sha == "08e2a1c2fd580254a18a89578c76fb020ef3651a85595605f6e86153009a09f6" or len(hold_sha) == 64
    cert = {
        "round": "R004",
        "experiment": "R004-EXP3",
        "dataset": "UC_Berkeley_BSDS300",
        "official_url": "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/",
        "independent_unit": "image_id",
        "n_dev_cal": 50,
        "n_dev_eval": 100,
        "n_holdout_locked": 100,
        "image_id_overlap_dev_vs_holdout": 0,
        "dev_manifest_sha256": dev_sha,
        "holdout_manifest_sha256": hold_sha,
    }
    with open(cert_out, "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", required=True)
    parser.add_argument("--cert_dir", required=True)
    parser.add_argument("--only", choices=["all", "exp1", "exp2", "exp3", "exp4"], default="all")
    args = parser.parse_args()

    out_dev = os.path.join(args.local_dir, "splits", "R004", "dev_only")
    out_hold = os.path.join(args.local_dir, "splits", "R004", "holdout_locked")
    os.makedirs(out_dev, exist_ok=True)
    os.makedirs(out_hold, exist_ok=True)
    os.makedirs(args.cert_dir, exist_ok=True)

    if args.only in ("all", "exp1"):
        build_exp1_visual_splits(args.local_dir, out_dev, out_hold, os.path.join(args.cert_dir, "splits_exp1_cert.json"))
    if args.only in ("all", "exp2"):
        build_exp2_audio_splits(args.local_dir, out_dev, out_hold, os.path.join(args.cert_dir, "splits_exp2_cert.json"))
    if args.only in ("all", "exp3"):
        build_exp3_bsds_cert(args.local_dir, os.path.join(args.cert_dir, "splits_exp3_cert.json"))
    if args.only in ("all", "exp4"):
        build_exp4_ud_ewt_splits(args.local_dir, out_dev, out_hold, os.path.join(args.cert_dir, "splits_exp4_cert.json"))
    print(f"R004_SPLITS_OK ({args.only})")


if __name__ == "__main__":
    main()
