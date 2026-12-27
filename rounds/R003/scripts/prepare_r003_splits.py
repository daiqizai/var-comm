#!/usr/bin/env python3
"""Prepare and verify zero-overlap dev/holdout splits for Round R003."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from typing import Dict, List


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_exp1_splits(local_dir: str, out_dev_dir: str, out_hold_dir: str, cert_out: str) -> None:
    # Reuse exact R002 speaker partition for Mini-LibriSpeech so R002 holdout speakers remain 100% locked!
    r002_dev_path = os.path.join(local_dir, "splits", "R002", "dev_only", "exp1_dev_manifest.json")
    r002_hold_path = os.path.join(local_dir, "splits", "R002", "holdout_locked", "exp1_holdout_manifest.json")
    with open(r002_dev_path, "r", encoding="utf-8") as f:
        r002_dev = json.load(f)
    with open(r002_hold_path, "r", encoding="utf-8") as f:
        r002_hold = json.load(f)

    mls_root = os.path.join(local_dir, "datasets", "librispeech_mini")

    def group_by_speaker(utterances: List[dict]) -> Dict[str, List[dict]]:
        by_spk: Dict[str, List[dict]] = {}
        for u in utterances:
            spk = str(u["speaker_id"])
            item = dict(u)
            item["audio_path"] = os.path.join(mls_root, u["rel_flac"])
            assert os.path.exists(item["audio_path"]), f"Missing MLS FLAC: {item['audio_path']}"
            by_spk.setdefault(spk, []).append(item)
        for spk in by_spk:
            by_spk[spk].sort(key=lambda x: x["utterance_id"])
        return by_spk

    mls_dev_utts = r002_dev["utterances"]
    mls_hold_utts = r002_hold["utterances"]
    mls_dev_by_spk = group_by_speaker(mls_dev_utts)
    mls_hold_by_spk = group_by_speaker(mls_hold_utts)

    mls_dev_spks = sorted(mls_dev_by_spk.keys())
    mls_hold_spks = sorted(mls_hold_by_spk.keys())
    assert len(mls_dev_spks) == 16, f"Expected 16 MLS dev speakers, got {len(mls_dev_spks)}"
    assert len(mls_hold_spks) == 10, f"Expected 10 MLS holdout speakers, got {len(mls_hold_spks)}"
    assert set(mls_dev_spks).isdisjoint(set(mls_hold_spks))

    # Build 8 disjoint MLS dev pairs + 5 disjoint MLS holdout pairs (each speaker also gets a deterministic foil from a different pair)
    def make_mls_pairs(spks: List[str], by_spk: Dict[str, List[dict]], tag: str) -> List[dict]:
        pairs = []
        n_pairs = len(spks) // 2
        for i in range(n_pairs):
            s_a = spks[2 * i]
            s_b = spks[2 * i + 1]
            foil_a = spks[(2 * i + 2) % len(spks)]
            foil_b = spks[(2 * i + 3) % len(spks)]
            # Pick longest/cleanest deterministic utterance (index 0 after sorting by duration/size if >= 3s, else longest)
            ua = max(by_spk[s_a], key=lambda x: x["bytes"])
            ub = max(by_spk[s_b], key=lambda x: x["bytes"])
            ufa = min(by_spk[foil_a], key=lambda x: x["utterance_id"])
            ufb = min(by_spk[foil_b], key=lambda x: x["utterance_id"])
            pairs.append({
                "pair_id": f"MLS_{tag}_pair_{i:02d}",
                "corpus": "Mini-LibriSpeech",
                "speaker_a": f"MLS_{s_a}",
                "speaker_b": f"MLS_{s_b}",
                "audio_a_list": [ua["audio_path"]],
                "audio_b_list": [ub["audio_path"]],
                "sha256_a": [sha256_file(ua["audio_path"])],
                "sha256_b": [sha256_file(ub["audio_path"])],
                "foil_for_a_speaker": f"MLS_{foil_a}",
                "foil_for_a_audio_list": [ufa["audio_path"]],
                "foil_for_b_speaker": f"MLS_{foil_b}",
                "foil_for_b_audio_list": [ufb["audio_path"]],
            })
        return pairs

    mls_dev_pairs = make_mls_pairs(mls_dev_spks, mls_dev_by_spk, "dev")
    mls_hold_pairs = make_mls_pairs(mls_hold_spks, mls_hold_by_spk, "hold")

    # AudioMNIST 60 speakers: deterministic split -> 01..40 dev (20 disjoint pairs), 41..60 holdout (10 disjoint pairs)
    am_dir = os.path.join(local_dir, "datasets", "R003_external", "audiomnist_60spk")
    am_dev_spks = [f"{i:02d}" for i in range(1, 41)]
    am_hold_spks = [f"{i:02d}" for i in range(41, 61)]

    def make_am_pairs(spks: List[str], tag: str) -> List[dict]:
        pairs = []
        n_pairs = len(spks) // 2
        for i in range(n_pairs):
            s_a = spks[2 * i]
            s_b = spks[2 * i + 1]
            foil_a = spks[(2 * i + 2) % len(spks)]
            foil_b = spks[(2 * i + 3) % len(spks)]
            wavs_a = [os.path.join(am_dir, s_a, f"{d}_{s_a}_0.wav") for d in range(8)]
            wavs_b = [os.path.join(am_dir, s_b, f"{d}_{s_b}_0.wav") for d in range(8)]
            wavs_fa = [os.path.join(am_dir, foil_a, f"{d}_{foil_a}_0.wav") for d in range(8)]
            wavs_fb = [os.path.join(am_dir, foil_b, f"{d}_{foil_b}_0.wav") for d in range(8)]
            for p in wavs_a + wavs_b + wavs_fa + wavs_fb:
                assert os.path.exists(p), f"Missing AudioMNIST WAV: {p}"
            pairs.append({
                "pair_id": f"AM_{tag}_pair_{i:02d}",
                "corpus": "AudioMNIST_48kHz",
                "speaker_a": f"AM_{s_a}",
                "speaker_b": f"AM_{s_b}",
                "audio_a_list": wavs_a,
                "audio_b_list": wavs_b,
                "sha256_a": [sha256_file(p) for p in wavs_a],
                "sha256_b": [sha256_file(p) for p in wavs_b],
                "foil_for_a_speaker": f"AM_{foil_a}",
                "foil_for_a_audio_list": wavs_fa,
                "foil_for_b_speaker": f"AM_{foil_b}",
                "foil_for_b_audio_list": wavs_fb,
            })
        return pairs

    am_dev_pairs = make_am_pairs(am_dev_spks, "dev")
    am_hold_pairs = make_am_pairs(am_hold_spks, "hold")

    dev_pairs = mls_dev_pairs + am_dev_pairs
    hold_pairs = mls_hold_pairs + am_hold_pairs

    # Verify strict 1-to-1 speaker disjointness across ALL primary pairs!
    dev_primary_spks = [p["speaker_a"] for p in dev_pairs] + [p["speaker_b"] for p in dev_pairs]
    hold_primary_spks = [p["speaker_a"] for p in hold_pairs] + [p["speaker_b"] for p in hold_pairs]
    assert len(dev_primary_spks) == len(set(dev_primary_spks)) == 56
    assert len(hold_primary_spks) == len(set(hold_primary_spks)) == 30
    assert set(dev_primary_spks).isdisjoint(set(hold_primary_spks))

    dev_shas = {h for p in dev_pairs for h in (p["sha256_a"] + p["sha256_b"])}
    hold_shas = {h for p in hold_pairs for h in (p["sha256_a"] + p["sha256_b"])}
    assert dev_shas.isdisjoint(hold_shas)

    dev_manifest = {
        "round": "R003",
        "experiment": "R003-EXP1",
        "split": "dev_eval",
        "n_disjoint_pairs": len(dev_pairs),
        "n_unique_speakers": len(dev_primary_spks),
        "pairs": dev_pairs,
    }
    hold_manifest = {
        "round": "R003",
        "experiment": "R003-EXP1",
        "split": "holdout_locked",
        "n_disjoint_pairs": len(hold_pairs),
        "n_unique_speakers": len(hold_primary_spks),
        "pairs": hold_pairs,
    }

    dev_out = os.path.join(out_dev_dir, "exp1_dev_manifest.json")
    hold_out = os.path.join(out_hold_dir, "exp1_holdout_manifest.json")
    with open(dev_out, "w", encoding="utf-8") as f:
        json.dump(dev_manifest, f, indent=2, ensure_ascii=False)
    with open(hold_out, "w", encoding="utf-8") as f:
        json.dump(hold_manifest, f, indent=2, ensure_ascii=False)

    cert = {
        "round": "R003",
        "experiment": "R003-EXP1",
        "independent_unit": "disjoint_speaker_pair",
        "corpora": ["OpenSLR_31_Mini-LibriSpeech", "AudioMNIST_48kHz"],
        "dev_disjoint_pairs": len(dev_pairs),
        "dev_unique_speakers": len(dev_primary_spks),
        "dev_mls_pairs": len(mls_dev_pairs),
        "dev_audiomnist_pairs": len(am_dev_pairs),
        "holdout_locked_disjoint_pairs": len(hold_pairs),
        "holdout_locked_unique_speakers": len(hold_primary_spks),
        "speaker_id_overlap_dev_vs_holdout": 0,
        "audio_sha256_overlap_dev_vs_holdout": 0,
        "dev_manifest_sha256": sha256_file(dev_out),
        "holdout_manifest_sha256": sha256_file(hold_out),
    }
    with open(cert_out, "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=2, ensure_ascii=False)


def build_bsds300_splits(local_dir: str, out_dev_dir: str, out_hold_dir: str, cert_out: str) -> None:
    bsds_root = os.path.join(local_dir, "datasets", "R003_external", "bsds300", "BSDS300")
    train_jpgs = sorted(glob.glob(os.path.join(bsds_root, "images", "train", "*.jpg")))
    test_jpgs = sorted(glob.glob(os.path.join(bsds_root, "images", "test", "*.jpg")))
    assert len(train_jpgs) == 200, f"Expected 200 BSDS300 train jpgs, got {len(train_jpgs)}"
    assert len(test_jpgs) == 100, f"Expected 100 BSDS300 test jpgs, got {len(test_jpgs)}"

    # Index all human segmentations (prefer color human segmentations; fallback gray if needed)
    color_segs: Dict[str, List[str]] = {}
    for seg_p in sorted(glob.glob(os.path.join(bsds_root, "human", "color", "*", "*.seg"))):
        img_id = os.path.splitext(os.path.basename(seg_p))[0]
        color_segs.setdefault(img_id, []).append(seg_p)
    gray_segs: Dict[str, List[str]] = {}
    for seg_p in sorted(glob.glob(os.path.join(bsds_root, "human", "gray", "*", "*.seg"))):
        img_id = os.path.splitext(os.path.basename(seg_p))[0]
        gray_segs.setdefault(img_id, []).append(seg_p)

    def make_items(jpg_list: List[str]) -> List[dict]:
        items = []
        for jp in jpg_list:
            img_id = os.path.splitext(os.path.basename(jp))[0]
            segs = color_segs.get(img_id, [])
            seg_mode = "color"
            if len(segs) < 4:
                segs = segs + [s for s in gray_segs.get(img_id, []) if s not in segs]
                seg_mode = "color+gray"
            assert len(segs) >= 4, f"Image {img_id} has fewer than 4 human segmentations: {len(segs)}"
            items.append({
                "image_id": img_id,
                "image_path": jp,
                "image_sha256": sha256_file(jp),
                "n_human_annotators": len(segs),
                "seg_mode": seg_mode,
                "human_seg_paths": segs,
                "human_seg_sha256s": [sha256_file(s) for s in segs],
            })
        # Deterministic sort by sha256(image_id) so split has no semantic ordering bias
        items.sort(key=lambda x: hashlib.sha256(x["image_id"].encode("utf-8")).hexdigest())
        return items

    train_items = make_items(train_jpgs)
    holdout_items = make_items(test_jpgs)

    dev_train = train_items[:50]
    dev_cal = train_items[50:100]
    dev_eval = train_items[100:200]

    ids_tr = {x["image_id"] for x in dev_train}
    ids_cal = {x["image_id"] for x in dev_cal}
    ids_ev = {x["image_id"] for x in dev_eval}
    ids_ho = {x["image_id"] for x in holdout_items}
    assert ids_tr.isdisjoint(ids_cal) and ids_tr.isdisjoint(ids_ev) and ids_tr.isdisjoint(ids_ho)
    assert ids_cal.isdisjoint(ids_ev) and ids_cal.isdisjoint(ids_ho) and ids_ev.isdisjoint(ids_ho)

    shas_dev = {x["image_sha256"] for x in train_items}
    shas_ho = {x["image_sha256"] for x in holdout_items}
    assert len(shas_dev) == 200 and len(shas_ho) == 100
    assert shas_dev.isdisjoint(shas_ho)

    # Cross-check against all R001/R002 split manifests to guarantee zero accidental image collision
    prior_shas = set()
    for mf in glob.glob(os.path.join(local_dir, "splits", "R00[12]", "*", "*.json")):
        with open(mf, "r", encoding="utf-8") as f:
            txt = f.read()
        for tok in txt.split('"'):
            if len(tok) == 64 and all(c in "0123456789abcdef" for c in tok):
                prior_shas.add(tok)
    overlap_prior = (shas_dev | shas_ho) & prior_shas
    assert len(overlap_prior) == 0, f"Unexpected SHA256 overlap with R001/R002: {overlap_prior}"

    dev_manifest = {
        "round": "R003",
        "experiments": ["R003-EXP2", "R003-EXP3", "R003-EXP4"],
        "dataset": "BSDS300",
        "n_dev_train": len(dev_train),
        "n_dev_cal": len(dev_cal),
        "n_dev_eval": len(dev_eval),
        "dev_train": dev_train,
        "dev_cal": dev_cal,
        "dev_eval": dev_eval,
    }
    hold_manifest = {
        "round": "R003",
        "experiments": ["R003-EXP2", "R003-EXP3", "R003-EXP4"],
        "dataset": "BSDS300",
        "split": "holdout_locked",
        "n_holdout": len(holdout_items),
        "holdout": holdout_items,
    }

    dev_out = os.path.join(out_dev_dir, "bsds300_dev_manifest.json")
    hold_out = os.path.join(out_hold_dir, "bsds300_holdout_manifest.json")
    with open(dev_out, "w", encoding="utf-8") as f:
        json.dump(dev_manifest, f, indent=2, ensure_ascii=False)
    with open(hold_out, "w", encoding="utf-8") as f:
        json.dump(hold_manifest, f, indent=2, ensure_ascii=False)

    cert = {
        "round": "R003",
        "experiments": ["R003-EXP2", "R003-EXP3", "R003-EXP4"],
        "dataset": "UC_Berkeley_BSDS300",
        "official_url": "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/",
        "independent_unit": "image_id",
        "n_dev_train": len(dev_train),
        "n_dev_cal": len(dev_cal),
        "n_dev_eval": len(dev_eval),
        "n_holdout_locked": len(holdout_items),
        "min_human_annotators_per_image": min(x["n_human_annotators"] for x in (train_items + holdout_items)),
        "mean_human_annotators_per_image": round(
            sum(x["n_human_annotators"] for x in (train_items + holdout_items)) / 300.0, 3
        ),
        "image_id_overlap_across_4_splits": 0,
        "image_sha256_overlap_dev_vs_holdout": 0,
        "image_sha256_overlap_vs_R001_R002": 0,
        "dev_manifest_sha256": sha256_file(dev_out),
        "holdout_manifest_sha256": sha256_file(hold_out),
    }
    with open(cert_out, "w", encoding="utf-8") as f:
        json.dump(cert, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", required=True)
    parser.add_argument("--cert_dir", required=True)
    parser.add_argument("--only", choices=["all", "exp1", "bsds300"], default="all")
    args = parser.parse_args()

    out_dev = os.path.join(args.local_dir, "splits", "R003", "dev_only")
    out_hold = os.path.join(args.local_dir, "splits", "R003", "holdout_locked")
    os.makedirs(out_dev, exist_ok=True)
    os.makedirs(out_hold, exist_ok=True)
    os.makedirs(args.cert_dir, exist_ok=True)

    if args.only in ("all", "exp1"):
        build_exp1_splits(
            args.local_dir,
            out_dev,
            out_hold,
            os.path.join(args.cert_dir, "splits_exp1_cert.json"),
        )
    if args.only in ("all", "bsds300"):
        build_bsds300_splits(
            args.local_dir,
            out_dev,
            out_hold,
            os.path.join(args.cert_dir, "splits_exp234_cert.json"),
        )
    print("R003_SPLITS_AND_CERTS_READY=1")


if __name__ == "__main__":
    main()
