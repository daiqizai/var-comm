#!/usr/bin/env python3
"""Prepare and forensically verify Round 7 non-image external public datasets.

Creates zero-overlap, deduplicated dev (train + val) and pre-anchored confirm_holdout
manifests for Round 7 Stage 4:
1. UCI Adult / Census Microdata (#2) -> uci_adult2_dev.json & uci_adult2_confirm_holdout.json
   - Official U.S. Census Bureau CPS/PUMS extract (48,842 raw records -> 42,468 unique
     14-field demographic profiles, summing official Census weight fnlwgt across identical
     profiles so zero identical demographic records ever cross train/val/confirm_holdout).
   - Used as primary natural dataset for EXP-R7-01 (#5), since census.gov direct PUMS API
     is filtered by container proxy container-outbound-proxy (documented per RESEARCH_BRIEF Sec 4.6).
2. UCI Dry Bean (#602) -> uci_drybean602_dev.json & uci_drybean602_confirm_holdout.json
   - 13,611 raw grains -> purges 68 exact 16-feature duplicates -> 13,543 unique physical beans.
   - Used as pre-registered physical sensor cross-domain suite in EXP-R7-01.
3. MoleculeNet ESOL (Delaney) -> esol_murcko_dev.json & esol_murcko_confirm_holdout.json
   - 1,128 raw SMILES -> canonical heavy-atom Weisfeiler-Lehman molecular graph deduplication
     -> grouped strictly by Bemis-Murcko topological ring-linker scaffold (zero scaffold overlap
     across train / val / confirm_holdout).
4. ZINC250k Drug-Like Molecules (25,000 deduplicated unique molecular graphs)
   -> zinc25k_murcko_dev.json & zinc25k_murcko_confirm_holdout.json
   - Pre-registered high-statistical-power companion for EXP-R7-02 (#6) per R7_adversarial_review.md
     Section 4.1, grouped strictly by disjoint Bemis-Murcko molecular scaffolds.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.smiles_graph_features import (
    FACT_KEY_NAMES_32,
    compute_canonical_mol_and_murcko,
    extract_32_structural_facts,
    parse_smiles_heavy_graph,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def prepare_uci_adult2(manifest_dir: Path) -> dict[str, Any]:
    raw_dir = REPO_ROOT / "datasets/external/uci_adult_2"
    f_data = raw_dir / "adult.data"
    f_test = raw_dir / "adult.test"
    raw_sha_data = sha256_file(f_data)
    raw_sha_test = sha256_file(f_test)

    raw_count = 0
    prof_weights: dict[tuple[str, ...], int] = defaultdict(int)
    prof_first_id: dict[tuple[str, ...], str] = {}
    prof_dup_count: dict[tuple[str, ...], int] = defaultdict(int)

    for tag, fp in [("data", f_data), ("test", f_test)]:
        with fp.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                s = line.strip()
                if not s or s.startswith("|"):
                    continue
                parts = [p.strip() for p in s.rstrip(".").split(",")]
                if len(parts) != 15:
                    continue
                raw_count += 1
                # parts[2] is fnlwgt; remaining 14 columns form the complete demographic profile
                fnlwgt = int(parts[2])
                prof_key = tuple(parts[:2] + parts[3:])
                prof_weights[prof_key] += fnlwgt
                prof_dup_count[prof_key] += 1
                if prof_key not in prof_first_id:
                    prof_first_id[prof_key] = f"adult_{tag}_L{line_no:05d}"

    sorted_keys = sorted(prof_weights.keys())
    records: list[dict[str, Any]] = []
    for k in sorted_keys:
        # k indices: 0=age, 1=workclass, 2=education, 3=education_num, 4=marital_status,
        # 5=occupation, 6=relationship, 7=race, 8=sex, 9=capital_gain, 10=capital_loss,
        # 11=hours_per_week, 12=native_country, 13=income
        ed_num = int(k[3])
        cap_gain = int(k[9])
        cap_loss = int(k[10])
        hours = int(k[11])
        age = int(k[0])
        attr_a = 0 if ed_num <= 9 else (1 if ed_num <= 12 else 2)
        attr_b = 1 if (cap_gain > 0 or cap_loss > 0) else 0
        prof_hash = sha256_str("|".join(k))
        records.append(
            {
                "source_id": prof_first_id[k],
                "profile_sha256": prof_hash,
                "fnlwgt_sum": int(prof_weights[k]),
                "merged_raw_records": int(prof_dup_count[k]),
                "A_edu_tier3": int(attr_a),
                "B_cap_event": int(attr_b),
                # Strict target-shielded observed features for Track 2 (masking education, education_num, capital_gain, capital_loss, and income!)
                "obs_age": age,
                "obs_workclass": k[1],
                "obs_marital_status": k[4],
                "obs_occupation": k[5],
                "obs_relationship": k[6],
                "obs_race": k[7],
                "obs_sex": k[8],
                "obs_hours_per_week": hours,
                "obs_native_country": k[12],
            }
        )

    n_uniq = len(records)
    rng = np.random.Generator(np.random.PCG64(710001))
    perm = rng.permutation(n_uniq)
    n_train = int(round(0.60 * n_uniq))  # 25,481
    n_val = (n_uniq - n_train) // 2      # 8,493
    idx_tr = sorted(perm[:n_train].tolist())
    idx_va = sorted(perm[n_train : n_train + n_val].tolist())
    idx_ho = sorted(perm[n_train + n_val :].tolist())

    tr_recs = [dict(records[i], split_role="train") for i in idx_tr]
    va_recs = [dict(records[i], split_role="val") for i in idx_va]
    ho_recs = [dict(records[i], split_role="confirm_holdout") for i in idx_ho]

    # Verify zero ID and zero profile_sha256 intersection
    s_tr = {r["profile_sha256"] for r in tr_recs}
    s_va = {r["profile_sha256"] for r in va_recs}
    s_ho = {r["profile_sha256"] for r in ho_recs}
    assert len(s_tr & s_va) == 0
    assert len(s_tr & s_ho) == 0
    assert len(s_va & s_ho) == 0

    dev_path = manifest_dir / "uci_adult2_dev.json"
    ho_path = manifest_dir / "uci_adult2_confirm_holdout.json"
    dev_payload = {
        "dataset_id": "DS-EXT-UCI-ADULT-CENSUS-2",
        "split": "dev",
        "split_seed_pcg64": 710001,
        "raw_adult_data_sha256": raw_sha_data,
        "raw_adult_test_sha256": raw_sha_test,
        "n_train": len(tr_recs),
        "n_val": len(va_recs),
        "train": tr_recs,
        "val": va_recs,
    }
    ho_payload = {
        "dataset_id": "DS-EXT-UCI-ADULT-CENSUS-2",
        "split": "confirm_holdout",
        "split_seed_pcg64": 710001,
        "raw_adult_data_sha256": raw_sha_data,
        "raw_adult_test_sha256": raw_sha_test,
        "n_confirm_holdout": len(ho_recs),
        "confirm_holdout": ho_recs,
    }
    dev_path.write_text(json.dumps(dev_payload, indent=2), encoding="utf-8")
    ho_path.write_text(json.dumps(ho_payload, indent=2), encoding="utf-8")

    return {
        "dataset_id": "DS-EXT-UCI-ADULT-CENSUS-2",
        "raw_total_records": raw_count,
        "purged_profile_collisions": raw_count - n_uniq,
        "unique_physical_profiles": n_uniq,
        "n_train": len(tr_recs),
        "n_val": len(va_recs),
        "n_confirm_holdout": len(ho_recs),
        "cross_split_hash_overlap": 0,
        "raw_adult_data_sha256": raw_sha_data,
        "raw_adult_test_sha256": raw_sha_test,
        "dev_manifest_relpath": "rounds/round7/manifests/uci_adult2_dev.json",
        "dev_manifest_sha256": sha256_file(dev_path),
        "confirm_holdout_manifest_relpath": "rounds/round7/manifests/uci_adult2_confirm_holdout.json",
        "confirm_holdout_manifest_sha256": sha256_file(ho_path),
        "external_validity_note": (
            "Official UCI U.S. Census CPS/PUMS extract (census.gov direct ACS PUMS blocked by container proxy "
            "container-outbound-proxy); deduplicated across all 14 demographic fields and retains official Census fnlwgt "
            "sampling weight, without household SERIALNO or 80 PUMS replicate weights."
        ),
    }


def prepare_uci_drybean602(manifest_dir: Path) -> dict[str, Any]:
    arff_path = REPO_ROOT / "datasets/external/uci_dry_bean_602/DryBeanDataset/Dry_Bean_Dataset.arff"
    raw_arff_sha = sha256_file(arff_path)

    feat_names: list[str] = []
    seen_feat_hashes: set[str] = set()
    raw_rows = 0
    purged_dups = 0
    raw_records: list[dict[str, Any]] = []

    in_data = False
    with arff_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            up = s.upper()
            if up.startswith("@ATTRIBUTE"):
                parts = s.split()
                name = parts[1]
                if name.lower() != "class":
                    feat_names.append(name)
                continue
            if up.startswith("@DATA"):
                in_data = True
                continue
            if in_data:
                raw_rows += 1
                parts = [p.strip() for p in s.split(",")]
                assert len(parts) == 17
                feat_str = ",".join(parts[:16])
                fhash = sha256_str(feat_str)
                if fhash in seen_feat_hashes:
                    purged_dups += 1
                    continue
                seen_feat_hashes.add(fhash)
                vals = [float(x) for x in parts[:16]]
                cls_name = parts[16].upper()
                raw_records.append(
                    {
                        "source_id": f"bean_L{line_no:05d}",
                        "feature16_sha256": fhash,
                        "variety_7": cls_name,
                        "features_16": vals,
                    }
                )

    assert len(feat_names) == 16
    n_uniq = len(raw_records)
    rng = np.random.Generator(np.random.PCG64(710002))
    perm = rng.permutation(n_uniq)
    n_train = int(round(0.60 * n_uniq))  # 8,126
    n_val = (n_uniq - n_train) // 2      # 2,708
    idx_tr = sorted(perm[:n_train].tolist())
    idx_va = sorted(perm[n_train : n_train + n_val].tolist())
    idx_ho = sorted(perm[n_train + n_val :].tolist())

    # Define two physically orthogonal target attributes strictly from train quantiles / botanical grouping:
    # A_size_tier3 in {0, 1, 2}: 3 equal-frequency physical Area tertiles computed STRICTLY on train!
    # B_rare_shape_anomaly in {0, 1}: Solidity <= train 12.5th percentile (surface indentation / irregular concavity defect, natural rate ~12.5% on train, zero artificial reweighting!)
    # Note: Area is index 0, Solidity is index 9. In Track 2 cheap-sensor mode, Area/ConvexArea/EquivDiameter/Solidity are masked and only elongation/axis-ratio/extent features are observed!
    train_areas = sorted(raw_records[i]["features_16"][0] for i in idx_tr)
    area_t1 = train_areas[int(len(train_areas) // 3)]
    area_t2 = train_areas[int((2 * len(train_areas)) // 3)]
    train_solid = sorted(raw_records[i]["features_16"][9] for i in idx_tr)
    solid_q125 = train_solid[int(round(0.125 * len(train_solid)))]

    def annotate(rec: dict[str, Any], role: str) -> dict[str, Any]:
        area = rec["features_16"][0]
        solid = rec["features_16"][9]
        a_tier = 0 if area <= area_t1 else (1 if area <= area_t2 else 2)
        b_def = 1 if solid <= solid_q125 else 0
        out = dict(rec)
        out["A_area_tertile3"] = int(a_tier)
        out["B_solidity_defect"] = int(b_def)
        out["split_role"] = role
        return out

    tr_recs = [annotate(raw_records[i], "train") for i in idx_tr]
    va_recs = [annotate(raw_records[i], "val") for i in idx_va]
    ho_recs = [annotate(raw_records[i], "confirm_holdout") for i in idx_ho]

    s_tr = {r["feature16_sha256"] for r in tr_recs}
    s_va = {r["feature16_sha256"] for r in va_recs}
    s_ho = {r["feature16_sha256"] for r in ho_recs}
    assert len(s_tr & s_va) == 0
    assert len(s_tr & s_ho) == 0
    assert len(s_va & s_ho) == 0

    dev_path = manifest_dir / "uci_drybean602_dev.json"
    ho_path = manifest_dir / "uci_drybean602_confirm_holdout.json"
    meta_thresholds = {
        "train_only_area_tertile_cut1": float(area_t1),
        "train_only_area_tertile_cut2": float(area_t2),
        "train_only_solidity_p125_cut": float(solid_q125),
        "feature_names_16": feat_names,
    }
    dev_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-UCI-DRYBEAN-602",
                "split": "dev",
                "split_seed_pcg64": 710002,
                "raw_arff_sha256": raw_arff_sha,
                "train_thresholds": meta_thresholds,
                "n_train": len(tr_recs),
                "n_val": len(va_recs),
                "train": tr_recs,
                "val": va_recs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ho_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-UCI-DRYBEAN-602",
                "split": "confirm_holdout",
                "split_seed_pcg64": 710002,
                "raw_arff_sha256": raw_arff_sha,
                "train_thresholds": meta_thresholds,
                "n_confirm_holdout": len(ho_recs),
                "confirm_holdout": ho_recs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "dataset_id": "DS-EXT-UCI-DRYBEAN-602",
        "raw_total_records": raw_rows,
        "purged_exact_16feat_duplicates": purged_dups,
        "unique_physical_beans": n_uniq,
        "n_train": len(tr_recs),
        "n_val": len(va_recs),
        "n_confirm_holdout": len(ho_recs),
        "cross_split_hash_overlap": 0,
        "raw_arff_sha256": raw_arff_sha,
        "dev_manifest_relpath": "rounds/round7/manifests/uci_drybean602_dev.json",
        "dev_manifest_sha256": sha256_file(dev_path),
        "confirm_holdout_manifest_relpath": "rounds/round7/manifests/uci_drybean602_confirm_holdout.json",
        "confirm_holdout_manifest_sha256": sha256_file(ho_path),
        "external_validity_note": "13,543 unique deduplicated physical dry bean grains (purged 68 exact feature duplicates); original imaging batch IDs are not published by Koklu & Ozkan (2020).",
    }


def _split_scaffolds_balanced(
    scaff_to_mols: dict[str, list[dict[str, Any]]],
    *,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Assign entire Bemis-Murcko scaffolds to train (~60%), val (~20%), confirm_holdout (~20%) with zero scaffold overlap."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    scaff_ids = sorted(scaff_to_mols.keys())
    # Group scaffolds by size bucket, shuffle within bucket using PCG64, then greedy-balance toward 60:20:20
    # Note: keep MURCKO_ACYCLIC (if large) in train so val and confirm_holdout consist 100% of true ring-framework Murcko scaffolds, OR distribute size-sorted!
    # Wait: distributing size-sorted after random permutation within size tiers assigns every scaffold as an indivisible cluster!
    perm_ids = [scaff_ids[i] for i in rng.permutation(len(scaff_ids)).tolist()]
    # Sort descending by cluster size (tie-broken by random permutation order) so no single huge scaffold skews val vs holdout
    ordered = sorted(perm_ids, key=lambda sid: len(scaff_to_mols[sid]), reverse=True)

    total_mols = sum(len(v) for v in scaff_to_mols.values())
    targets = [0.60 * total_mols, 0.20 * total_mols, 0.20 * total_mols]
    buckets: list[list[dict[str, Any]]] = [[], [], []]
    scaff_counts = [0, 0, 0]

    for sid in ordered:
        mols = scaff_to_mols[sid]
        # Pick bucket with largest remaining deficit (targets[b] - len(buckets[b]))
        deficits = [targets[b] - len(buckets[b]) for b in range(3)]
        b_best = int(np.argmax(deficits))
        role = ("train", "val", "confirm_holdout")[b_best]
        for m in mols:
            mc = dict(m)
            mc["split_role"] = role
            buckets[b_best].append(mc)
        scaff_counts[b_best] += 1

    # Forensic assertions: zero scaffold overlap AND zero mol_graph_sha256 overlap
    sc_sets = [{m["murcko_scaffold_id"] for m in buckets[b]} for b in range(3)]
    mol_sets = [{m["mol_graph_sha256"] for m in buckets[b]} for b in range(3)]
    assert len(sc_sets[0] & sc_sets[1]) == 0
    assert len(sc_sets[0] & sc_sets[2]) == 0
    assert len(sc_sets[1] & sc_sets[2]) == 0
    assert len(mol_sets[0] & mol_sets[1]) == 0
    assert len(mol_sets[0] & mol_sets[2]) == 0
    assert len(mol_sets[1] & mol_sets[2]) == 0

    return (
        buckets[0],
        buckets[1],
        buckets[2],
        {
            "n_scaffolds_train": scaff_counts[0],
            "n_scaffolds_val": scaff_counts[1],
            "n_scaffolds_confirm_holdout": scaff_counts[2],
        },
    )


def prepare_moleculenet_esol(manifest_dir: Path) -> dict[str, Any]:
    csv_path = REPO_ROOT / "datasets/external/moleculenet_esol/delaney-processed.csv"
    raw_sha = sha256_file(csv_path)

    seen_graph_hashes: set[str] = set()
    scaff_to_mols: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_rows = 0
    purged_graph_dups = 0

    with csv_path.open("r", encoding="utf-8") as f:
        for row_idx, row in enumerate(csv.DictReader(f), start=1):
            raw_rows += 1
            smi = row["smiles"].strip()
            g = parse_smiles_heavy_graph(smi)
            mol_hash, scaff_id = compute_canonical_mol_and_murcko(g)
            if mol_hash in seen_graph_hashes:
                purged_graph_dups += 1
                continue
            seen_graph_hashes.add(mol_hash)
            facts32 = extract_32_structural_facts(g)
            scaff_to_mols[scaff_id].append(
                {
                    "source_id": f"esol_M{row_idx:04d}",
                    "compound_name": row["Compound ID"].strip(),
                    "smiles": smi,
                    "mol_graph_sha256": mol_hash,
                    "murcko_scaffold_id": scaff_id,
                    "facts32": facts32,
                }
            )

    tr, va, ho, sc_info = _split_scaffolds_balanced(scaff_to_mols, seed=720001)
    dev_path = manifest_dir / "esol_murcko_dev.json"
    ho_path = manifest_dir / "esol_murcko_confirm_holdout.json"

    dev_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-MOLECULENET-ESOL",
                "split": "dev",
                "split_seed_pcg64": 720001,
                "raw_csv_sha256": raw_sha,
                "fact_key_names_32": list(FACT_KEY_NAMES_32),
                **sc_info,
                "n_train": len(tr),
                "n_val": len(va),
                "train": tr,
                "val": va,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ho_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-MOLECULENET-ESOL",
                "split": "confirm_holdout",
                "split_seed_pcg64": 720001,
                "raw_csv_sha256": raw_sha,
                "fact_key_names_32": list(FACT_KEY_NAMES_32),
                "n_scaffolds_confirm_holdout": sc_info["n_scaffolds_confirm_holdout"],
                "n_confirm_holdout": len(ho),
                "confirm_holdout": ho,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "dataset_id": "DS-EXT-MOLECULENET-ESOL",
        "raw_total_records": raw_rows,
        "purged_canonical_graph_duplicates": purged_graph_dups,
        "unique_molecular_graphs": len(seen_graph_hashes),
        "total_unique_murcko_scaffolds": len(scaff_to_mols),
        **sc_info,
        "n_train_molecules": len(tr),
        "n_val_molecules": len(va),
        "n_confirm_holdout_molecules": len(ho),
        "cross_split_scaffold_overlap": 0,
        "cross_split_graph_hash_overlap": 0,
        "raw_csv_sha256": raw_sha,
        "dev_manifest_relpath": "rounds/round7/manifests/esol_murcko_dev.json",
        "dev_manifest_sha256": sha256_file(dev_path),
        "confirm_holdout_manifest_relpath": "rounds/round7/manifests/esol_murcko_confirm_holdout.json",
        "confirm_holdout_manifest_sha256": sha256_file(ho_path),
    }


def prepare_zinc25k(manifest_dir: Path, esol_graph_hashes: set[str]) -> dict[str, Any]:
    csv_path = REPO_ROOT / "datasets/external/zinc250k/250k_rndm_zinc_drugs_clean_3.csv"
    raw_sha = sha256_file(csv_path)

    all_rows: list[str] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            all_rows.append(row["smiles"].strip())

    rng = np.random.Generator(np.random.PCG64(720002))
    perm = rng.permutation(len(all_rows)).tolist()

    target_unique = 25000
    seen_graph_hashes: set[str] = set()
    scaff_to_mols: dict[str, list[dict[str, Any]]] = defaultdict(list)
    purged_dups = 0
    purged_esol_overlap = 0

    for raw_idx in perm:
        if len(seen_graph_hashes) >= target_unique:
            break
        smi = all_rows[raw_idx]
        g = parse_smiles_heavy_graph(smi)
        mol_hash, scaff_id = compute_canonical_mol_and_murcko(g)
        if mol_hash in esol_graph_hashes:
            purged_esol_overlap += 1
            continue
        if mol_hash in seen_graph_hashes:
            purged_dups += 1
            continue
        seen_graph_hashes.add(mol_hash)
        facts32 = extract_32_structural_facts(g)
        scaff_to_mols[scaff_id].append(
            {
                "source_id": f"zinc_R{raw_idx + 1:06d}",
                "smiles": smi,
                "mol_graph_sha256": mol_hash,
                "murcko_scaffold_id": scaff_id,
                "facts32": facts32,
            }
        )

    assert len(seen_graph_hashes) == target_unique
    tr, va, ho, sc_info = _split_scaffolds_balanced(scaff_to_mols, seed=720003)

    dev_path = manifest_dir / "zinc25k_murcko_dev.json"
    ho_path = manifest_dir / "zinc25k_murcko_confirm_holdout.json"
    dev_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-ZINC250K-MURCKO25K",
                "split": "dev",
                "subsample_seed_pcg64": 720002,
                "split_seed_pcg64": 720003,
                "raw_csv_sha256": raw_sha,
                "fact_key_names_32": list(FACT_KEY_NAMES_32),
                **sc_info,
                "n_train": len(tr),
                "n_val": len(va),
                "train": tr,
                "val": va,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ho_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-EXT-ZINC250K-MURCKO25K",
                "split": "confirm_holdout",
                "subsample_seed_pcg64": 720002,
                "split_seed_pcg64": 720003,
                "raw_csv_sha256": raw_sha,
                "fact_key_names_32": list(FACT_KEY_NAMES_32),
                "n_scaffolds_confirm_holdout": sc_info["n_scaffolds_confirm_holdout"],
                "n_confirm_holdout": len(ho),
                "confirm_holdout": ho,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "dataset_id": "DS-EXT-ZINC250K-MURCKO25K",
        "raw_archive_molecules": len(all_rows),
        "purged_within_zinc_duplicates": purged_dups,
        "purged_esol_graph_overlaps": purged_esol_overlap,
        "unique_molecular_graphs": len(seen_graph_hashes),
        "total_unique_murcko_scaffolds": len(scaff_to_mols),
        **sc_info,
        "n_train_molecules": len(tr),
        "n_val_molecules": len(va),
        "n_confirm_holdout_molecules": len(ho),
        "cross_split_scaffold_overlap": 0,
        "cross_split_graph_hash_overlap": 0,
        "overlap_with_esol": 0,
        "raw_csv_sha256": raw_sha,
        "dev_manifest_relpath": "rounds/round7/manifests/zinc25k_murcko_dev.json",
        "dev_manifest_sha256": sha256_file(dev_path),
        "confirm_holdout_manifest_relpath": "rounds/round7/manifests/zinc25k_murcko_confirm_holdout.json",
        "confirm_holdout_manifest_sha256": sha256_file(ho_path),
    }


def main() -> None:
    manifest_dir = REPO_ROOT / "rounds/round7/manifests"
    audit_dir = REPO_ROOT / "rounds/round7/audits"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    adult_cert = prepare_uci_adult2(manifest_dir)
    bean_cert = prepare_uci_drybean602(manifest_dir)
    esol_cert = prepare_moleculenet_esol(manifest_dir)

    # Collect ESOL graph hashes from dev + confirm_holdout right now at split-creation time ONLY so ZINC25k is 100% disjoint from ESOL!
    esol_dev = json.loads((manifest_dir / "esol_murcko_dev.json").read_text(encoding="utf-8"))
    esol_ho = json.loads((manifest_dir / "esol_murcko_confirm_holdout.json").read_text(encoding="utf-8"))
    esol_hashes = {
        m["mol_graph_sha256"] for m in (esol_dev["train"] + esol_dev["val"] + esol_ho["confirm_holdout"])
    }
    zinc_cert = prepare_zinc25k(manifest_dir, esol_hashes)

    report = {
        "round": 7,
        "cycle": 2,
        "verification_status": "ALL_ZERO_OVERLAP_PASSED",
        "pre_anchored_confirm_holdout_sha256": {
            "uci_adult2_confirm_holdout": adult_cert["confirm_holdout_manifest_sha256"],
            "uci_drybean602_confirm_holdout": bean_cert["confirm_holdout_manifest_sha256"],
            "esol_murcko_confirm_holdout": esol_cert["confirm_holdout_manifest_sha256"],
            "zinc25k_murcko_confirm_holdout": zinc_cert["confirm_holdout_manifest_sha256"],
        },
        "datasets": {
            "uci_adult2": adult_cert,
            "uci_drybean602": bean_cert,
            "moleculenet_esol": esol_cert,
            "zinc25k_murcko": zinc_cert,
        },
    }

    report_path = audit_dir / "R7_split_verification_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
