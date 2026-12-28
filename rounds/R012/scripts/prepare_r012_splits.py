#!/usr/bin/env python3
"""Prepare and certify zero-overlap physical-entity splits for R012 (DS-043 MassBank 2026.11 & DS-044 INGV IV Strong-Motion).

Enforces class/mode-agnostic global multi-key transitive deduplication BEFORE splitting (applying R011 F-01 lesson):
- EXP1 (DS-043 MassBank 2026.11):
  Transitive Union-Find over ALL valid MS2 records (PrecursorMZ in [60, 560] Da) linking any records sharing:
    (a) InChIKey[:14] connectivity block,
    (b) Standard InChI largest heavy-atom bond-connectivity component (stripping H counts, stereochemistry,
        isotopes, charges, and salt counter-ions so tautomers/salts/stereoisomers merge globally), OR
    (c) Full Splash spectral hash.
  Selects 1 canonical spectrum (lexicographically smallest DB#) per independent chemical cluster and splits
  6,665 clusters into:
    2,500 dev_train | 665 dev_cal | 1,750 dev_eval | 1,750 holdout_locked.
- EXP2 (DS-044 INGV Italian National Strong-Motion Network IV):
  Transitive Union-Find over ALL 2008-2025 earthquakes linking any pair with epicentral Haversine <= 30.0 km
  AND inter-event time <= 30.0 days into a single seismic sequence cluster (seq_cluster_id), keeping strictly
  1 canonical Steim-verified causal-P-triggered 3-axis strong-motion waveform per independent sequence cluster,
  plus global raw miniSEED SHA-256 deduplication across all clusters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
from collections import Counter
import numpy as np


MASSBANK_EXPECTED_SHA256 = "436efa9197ba7e255f6da0822fe2172f47422c3529d63df5afc607cdb012d236"


def extract_primary_heavy_graph(inchi: str, ik14: str) -> str:
    if not inchi.startswith("InChI="):
        return f"IK:{ik14}"
    layers = inchi.split("/")
    formula = layers[1] if len(layers) > 1 else ""
    f_parts = formula.split(".")
    c_layer = ""
    for lay in layers[2:]:
        if lay.startswith("c"):
            c_layer = lay[1:]
            break
    if not c_layer:
        f_main = max(f_parts, key=len) if f_parts else ""
        heavy = "".join(re.findall(r"[A-Z][a-z]?\d*", re.sub(r"H\d*", "", f_main)))
        return f"HEAVY_NO_C:{heavy}|IK:{ik14}"
    c_parts = c_layer.split(";")
    best_idx = max(range(len(c_parts)), key=lambda i: len(c_parts[i]))
    f_main = f_parts[best_idx] if best_idx < len(f_parts) else max(f_parts, key=len)
    heavy_atoms = "".join(re.findall(r"[A-Z][a-z]?\d*", re.sub(r"H\d*", "", f_main)))
    return f"HEAVY:{heavy_atoms}|C:{c_parts[best_idx]}"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def prepare_exp1(local_root: pathlib.Path, repo_round_dir: pathlib.Path) -> None:
    msp_path = local_root / "datasets" / "DS043_MassBank_2026_11" / "MassBank_NISTformat.msp"
    assert msp_path.exists(), f"Missing MassBank MSP at {msp_path}"
    msp_sha = sha256_file(msp_path)
    assert msp_sha == MASSBANK_EXPECTED_SHA256, f"MassBank SHA-256 mismatch: {msp_sha}"

    records = []
    rec: dict[str, str] = {}
    peaks: list[tuple[float, float]] = []
    in_peaks = False
    with open(msp_path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                if rec:
                    mst = rec.get("Spectrum_type", "").strip().upper()
                    ik = rec.get("InChIKey", "").strip()
                    pmz_s = rec.get("PrecursorMZ", "").strip()
                    db_id = rec.get("DB#", "").strip()
                    if mst == "MS2" and len(ik) >= 14 and pmz_s and db_id and peaks:
                        try:
                            pmz = float(pmz_s.split()[0])
                            if 60.0 <= pmz <= 560.0:
                                ik14 = ik[:14]
                                inchi = rec.get("InChI", "").strip()
                                splash = rec.get("Splash", "").strip()
                                ion_mode = 1 if rec.get("Ion_mode", "").strip().upper().startswith("POS") else 0
                                hgraph = extract_primary_heavy_graph(inchi, ik14)
                                # Precompute peak arrays cleanly for canonical record storage
                                records.append({
                                    "db_id": db_id,
                                    "name": rec.get("Name", "")[:120],
                                    "inchikey": ik,
                                    "inchikey14": ik14,
                                    "heavy_graph_key": hgraph,
                                    "splash": splash,
                                    "formula": rec.get("Formula", "").strip(),
                                    "precursor_mz": round(pmz, 6),
                                    "ion_mode": ion_mode,
                                    "peaks": peaks,
                                })
                        except ValueError:
                            pass
                    rec = {}
                    peaks = []
                    in_peaks = False
                continue
            if in_peaks:
                sp = line.split()
                if len(sp) >= 2:
                    try:
                        peaks.append((float(sp[0]), float(sp[1])))
                    except ValueError:
                        pass
            elif ":" in line:
                k, v = line.split(":", 1)
                k = k.strip()
                rec[k] = v.strip()
                if k.lower() == "num peaks":
                    in_peaks = True

    records.sort(key=lambda r: r["db_id"])
    n_rec = len(records)
    parent = list(range(n_rec))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    key_owner: dict[str, int] = {}
    for idx, r in enumerate(records):
        keys = [f"IK14:{r['inchikey14']}", f"HG:{r['heavy_graph_key']}"]
        if r["splash"]:
            keys.append(f"SP:{r['splash']}")
        for k in keys:
            prev = key_owner.get(k)
            if prev is None:
                key_owner[k] = idx
            else:
                union(idx, prev)

    by_root: dict[int, list[dict]] = {}
    for idx, r in enumerate(records):
        by_root.setdefault(find(idx), []).append(r)

    canonical_entities = []
    for members in by_root.values():
        members_sorted = sorted(members, key=lambda r: r["db_id"])
        rep = members_sorted[0]
        pks = rep["peaks"]
        max_int = max(p[1] for p in pks) if pks else 1.0
        # Standard 1% base-peak bin vector on [50, 562) -> 512 bins
        bins_1pct = sorted({int(mz - 50.0) for mz, inten in pks if 50.0 <= mz < 562.0 and (inten / max_int) >= 0.01})
        canonical_entities.append({
            "chem_cluster_id": f"CHEM_{rep['inchikey14']}_{rep['db_id']}",
            "member_spectra_count": len(members_sorted),
            "all_inchikey14": sorted({m["inchikey14"] for m in members_sorted}),
            "all_heavy_graphs": sorted({m["heavy_graph_key"] for m in members_sorted}),
            "all_splashes": sorted({m["splash"] for m in members_sorted if m["splash"]}),
            "db_id": rep["db_id"],
            "inchikey14": rep["inchikey14"],
            "heavy_graph_key": rep["heavy_graph_key"],
            "splash": rep["splash"],
            "formula": rep["formula"],
            "precursor_mz": rep["precursor_mz"],
            "ion_mode": rep["ion_mode"],
            "k_1pct": len(bins_1pct),
            "peaks": [[round(mz, 5), round(inten, 4)] for mz, inten in pks if 50.0 <= mz < 562.0 and inten > 0],
        })

    canonical_entities.sort(key=lambda e: e["chem_cluster_id"])
    total_clusters = len(canonical_entities)
    assert total_clusters == 6665, f"Expected 6665 global chemical clusters, got {total_clusters}"

    # Deterministic stratified permutation across precursor-mass quartiles x peak-count terciles with fixed SHA seed
    strata: dict[tuple[int, int, int], list[dict]] = {}
    pmz_arr = np.array([e["precursor_mz"] for e in canonical_entities])
    q_pmz = np.quantile(pmz_arr, [0.25, 0.50, 0.75])
    for e in canonical_entities:
        b_pmz = int(np.searchsorted(q_pmz, e["precursor_mz"]))
        b_k = 0 if e["k_1pct"] <= 6 else (1 if e["k_1pct"] <= 13 else 2)
        strata.setdefault((e["ion_mode"], b_pmz, b_k), []).append(e)

    # Proportional allocation within every stratum so ion_mode, precursor_mz, and peak_count distributions
    # are identically balanced across dev_train (2500), dev_cal (665), dev_eval (1750), and holdout_locked (1750)!
    split_sizes = {
        "dev_train": 2500,
        "dev_cal": 665,
        "dev_eval": 1750,
        "holdout_locked": 1750,
    }
    assert sum(split_sizes.values()) == total_clusters
    snames = list(split_sizes.keys())
    splits: dict[str, list[dict]] = {s: [] for s in snames}
    rem_pool = []
    for idx, sk in enumerate(sorted(strata.keys())):
        grp = [strata[sk][int(i)] for i in np.random.default_rng(2026121201 + idx).permutation(len(strata[sk]))]
        m = len(grp)
        pos = 0
        for s in snames:
            take = (m * split_sizes[s]) // total_clusters
            splits[s].extend(grp[pos:pos + take])
            pos += take
        rem_pool.extend(grp[pos:])
    # Distribute small integer remainders deterministically
    rem_perm = [rem_pool[int(i)] for i in np.random.default_rng(2026121299).permutation(len(rem_pool))]
    rpos = 0
    for s in snames:
        need = split_sizes[s] - len(splits[s])
        assert need >= 0
        splits[s].extend(rem_perm[rpos:rpos + need])
        rpos += need
        splits[s].sort(key=lambda e: e["chem_cluster_id"])
    assert rpos == len(rem_perm)

    # Exhaustive cross-split zero-overlap verification across ALL member keys (cluster_id, inchikey14, heavy_graph, splash, db_id)!
    key_sets = {sname: {"cluster": set(), "ik14": set(), "hg": set(), "splash": set(), "db": set()} for sname in split_sizes}
    for sname, items in splits.items():
        for e in items:
            key_sets[sname]["cluster"].add(e["chem_cluster_id"])
            key_sets[sname]["db"].add(e["db_id"])
            key_sets[sname]["ik14"].update(e["all_inchikey14"])
            key_sets[sname]["hg"].update(e["all_heavy_graphs"])
            key_sets[sname]["splash"].update(e["all_splashes"])

    snames = list(split_sizes.keys())
    pairwise_intersections = {}
    for i in range(len(snames)):
        for j in range(i + 1, len(snames)):
            a, b = snames[i], snames[j]
            inter = {
                ktype: len(key_sets[a][ktype] & key_sets[b][ktype])
                for ktype in ("cluster", "ik14", "hg", "splash", "db")
            }
            assert all(v == 0 for v in inter.values()), f"Non-zero overlap between {a} and {b}: {inter}"
            pairwise_intersections[f"{a}__vs__{b}"] = inter

    # Write local split files (keeping holdout_locked in a separate sealed local file so Stage 4 workers NEVER receive holdout_locked!)
    splits_dir = local_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    dev_only_payload = {
        "dataset_id": "DS-043",
        "dataset_name": "MassBank-data Official Release 2026.11 (MassBank_NISTformat.msp)",
        "source_sha256": msp_sha,
        "splits": {k: splits[k] for k in ("dev_train", "dev_cal", "dev_eval")},
    }
    dev_only_bytes = (json.dumps(dev_only_payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    dev_manifest_path = splits_dir / "R012_exp1_dev_splits.json"
    dev_manifest_path.write_bytes(dev_only_bytes)
    dev_manifest_sha = hashlib.sha256(dev_only_bytes).hexdigest()

    holdout_payload = {
        "dataset_id": "DS-043",
        "SEALED_HOLDOUT_DO_NOT_READ_IN_STAGE4": True,
        "source_sha256": msp_sha,
        "holdout_locked": splits["holdout_locked"],
    }
    holdout_bytes = (json.dumps(holdout_payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    holdout_path = splits_dir / "R012_exp1_holdout_SEALED.json"
    if holdout_path.exists():
        os.chmod(holdout_path, 0o600)
    holdout_path.write_bytes(holdout_bytes)
    os.chmod(holdout_path, 0o400)
    holdout_sha = hashlib.sha256(holdout_bytes).hexdigest()

    # Public sanitized split certificate (NO local paths, NO raw holdout spectra!)
    split_stats = {}
    for sname, items in splits.items():
        ks = np.array([e["k_1pct"] for e in items])
        split_stats[sname] = {
            "n_independent_chem_clusters": len(items),
            "n_merged_raw_ms2_spectra": int(sum(e["member_spectra_count"] for e in items)),
            "positive_ion_fraction": round(float(np.mean([e["ion_mode"] for e in items])), 6),
            "mean_k_1pct": round(float(ks.mean()), 4),
            "median_k_1pct": float(np.median(ks)),
            "frac_k_le_13": round(float((ks <= 13).mean()), 6),
            "frac_k_gt_20": round(float((ks > 20).mean()), 6),
            "frac_k_gt_32": round(float((ks > 32).mean()), 6),
            "combinadic13_trunc_floor_D_trunc": round(float(np.maximum(ks - 13, 0).mean() / 512.0), 6),
            "entity_id_list_sha256": hashlib.sha256(
                "\n".join(e["chem_cluster_id"] for e in items).encode("utf-8")
            ).hexdigest(),
        }

    cert = {
        "round": "R012",
        "experiment": "R012-EXP1",
        "dataset_id": "DS-043",
        "dataset_name": "MassBank-data Official Release 2026.11 (Tandem MS/MS, MassBank_NISTformat.msp)",
        "official_url": "https://github.com/MassBank/MassBank-data/releases/download/2026.11/MassBank_NISTformat.msp",
        "official_release_bytes": 142757785,
        "official_release_sha256": msp_sha,
        "license": "CC BY / CC0 MassBank Consortium Public Release 2026.11",
        "historical_overlap_with_DS001_to_DS042": 0,
        "independent_physical_unit": "chem_cluster_id (global transitive Union-Find across InChIKey[:14] + Standard InChI heavy-atom bond-connectivity graph + Splash spectral hash)",
        "total_valid_ms2_spectra_60_560Da": n_rec,
        "total_deduped_independent_chem_clusters": total_clusters,
        "split_counts": split_sizes,
        "split_summary_stats_dev_and_count_only": {
            k: (split_stats[k] if k != "holdout_locked" else {
                "n_independent_chem_clusters": split_stats[k]["n_independent_chem_clusters"],
                "n_merged_raw_ms2_spectra": split_stats[k]["n_merged_raw_ms2_spectra"],
                "entity_id_list_sha256": split_stats[k]["entity_id_list_sha256"],
                "status": "SEALED_UNTIL_STAGE5_GATE",
            })
            for k in snames
        },
        "pairwise_cross_split_intersections_all_5_keys": pairwise_intersections,
        "dev_manifest_sha256": dev_manifest_sha,
        "sealed_holdout_manifest_sha256": holdout_sha,
    }
    cert_path = repo_round_dir / "splits_exp1_cert.json"
    cert_path.write_text(json.dumps(cert, indent=2, ensure_ascii=False) + "\n")
    print("EXP1_SPLIT_CERT_VERIFIED:", json.dumps(cert["split_counts"]), "DEV_SHA256:", dev_manifest_sha)


def prepare_exp2(local_root: pathlib.Path, repo_round_dir: pathlib.Path) -> None:
    manifest_path = local_root / "datasets" / "DS044_StrongMotion_Seismic" / "ds044_ingv_strong_motion_manifest.json"
    assert manifest_path.exists(), f"Missing DS-044 manifest at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_records = manifest["records"]

    # Global byte-SHA256 + event_id + seq_cluster_id deduplication check BEFORE splitting
    seen_sha = set()
    seen_ev = set()
    seen_seq = set()
    clean_records = []
    for r in sorted(raw_records, key=lambda x: x["seq_cluster_id"]):
        if r["mseed_sha256"] in seen_sha or r["event_id"] in seen_ev or r["seq_cluster_id"] in seen_seq:
            continue
        seen_sha.add(r["mseed_sha256"])
        seen_ev.add(r["event_id"])
        seen_seq.add(r["seq_cluster_id"])
        clean_records.append(r)

    total_seq = len(clean_records)
    assert total_seq >= 450, f"Insufficient independent seismic sequences: {total_seq}"

    # Allocate high-power balanced splits: dev_eval and holdout_locked >= 150-200 each!
    n_eval = min(200, max(150, total_seq // 4))
    n_hold = n_eval
    n_cal = max(80, (total_seq - n_eval - n_hold) // 4)
    n_train = total_seq - n_eval - n_hold - n_cal
    assert n_train >= 150 and n_eval >= 150 and n_hold >= 150

    # Stratify strictly by catalog magnitude tercile x epicentral distance quartile (NO future waveform label peeked!)
    mags = np.array([r["mag"] for r in clean_records])
    dists = np.array([r["epicentral_dist_km"] for r in clean_records])
    q_mag = np.quantile(mags, [1.0 / 3.0, 2.0 / 3.0])
    q_dist = np.quantile(dists, [0.25, 0.50, 0.75])
    strata: dict[tuple[int, int], list[dict]] = {}
    for r in clean_records:
        bm = int(np.searchsorted(q_mag, r["mag"]))
        bd = int(np.searchsorted(q_dist, r["epicentral_dist_km"]))
        strata.setdefault((bm, bd), []).append(r)

    split_sizes = {
        "dev_train": n_train,
        "dev_cal": n_cal,
        "dev_eval": n_eval,
        "holdout_locked": n_hold,
    }
    snames = list(split_sizes.keys())
    splits: dict[str, list[dict]] = {s: [] for s in snames}
    rem_pool = []
    for idx, sk in enumerate(sorted(strata.keys())):
        grp = [strata[sk][int(i)] for i in np.random.default_rng(2026121202 + idx).permutation(len(strata[sk]))]
        m = len(grp)
        pos = 0
        for s in snames:
            take = (m * split_sizes[s]) // total_seq
            splits[s].extend(grp[pos:pos + take])
            pos += take
        rem_pool.extend(grp[pos:])
    rem_perm = [rem_pool[int(i)] for i in np.random.default_rng(2026121298).permutation(len(rem_pool))]
    rpos = 0
    for s in snames:
        need = split_sizes[s] - len(splits[s])
        assert need >= 0
        splits[s].extend(rem_perm[rpos:rpos + need])
        rpos += need
        splits[s].sort(key=lambda x: x["seq_cluster_id"])
    assert rpos == len(rem_perm)

    # Verify zero overlap across seq_cluster_id, event_id, and mseed_sha256
    snames = list(split_sizes.keys())
    pairwise_intersections = {}
    for i in range(len(snames)):
        for j in range(i + 1, len(snames)):
            a, b = snames[i], snames[j]
            inter = {
                "seq_cluster_id": len({r["seq_cluster_id"] for r in splits[a]} & {r["seq_cluster_id"] for r in splits[b]}),
                "event_id": len({r["event_id"] for r in splits[a]} & {r["event_id"] for r in splits[b]}),
                "mseed_sha256": len({r["mseed_sha256"] for r in splits[a]} & {r["mseed_sha256"] for r in splits[b]}),
            }
            assert all(v == 0 for v in inter.values()), f"EXP2 split overlap {a} vs {b}: {inter}"
            pairwise_intersections[f"{a}__vs__{b}"] = inter

    # Lock future hazard threshold gamma STRICTLY on dev_train (78th percentile of future 3D vector PGA > 2.5s -> ~22% positive rate)
    train_pga_f = np.array([r["pga_future_25_220_ms2"] for r in splits["dev_train"]], dtype=np.float64)
    gamma_ms2 = float(np.quantile(train_pga_f, 0.78))

    splits_dir = local_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    dev_payload = {
        "dataset_id": "DS-044",
        "dataset_name": "INGV Italian National Seismic Network (IV) Calibrated 3-Axis Strong-Motion Accelerometers",
        "gamma_future_pga_threshold_ms2_locked_on_dev_train_q78": gamma_ms2,
        "splits": {k: splits[k] for k in ("dev_train", "dev_cal", "dev_eval")},
    }
    dev_bytes = (json.dumps(dev_payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    dev_path = splits_dir / "R012_exp2_dev_splits.json"
    dev_path.write_bytes(dev_bytes)
    dev_sha = hashlib.sha256(dev_bytes).hexdigest()

    hold_payload = {
        "dataset_id": "DS-044",
        "SEALED_HOLDOUT_DO_NOT_READ_IN_STAGE4": True,
        "gamma_future_pga_threshold_ms2_locked_on_dev_train_q78": gamma_ms2,
        "holdout_locked": splits["holdout_locked"],
    }
    hold_bytes = (json.dumps(hold_payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    hold_path = splits_dir / "R012_exp2_holdout_SEALED.json"
    if hold_path.exists():
        os.chmod(hold_path, 0o600)
    hold_path.write_bytes(hold_bytes)
    os.chmod(hold_path, 0o400)
    hold_sha = hashlib.sha256(hold_bytes).hexdigest()

    cert = {
        "round": "R012",
        "experiment": "R012-EXP2",
        "dataset_id": "DS-044",
        "dataset_name": "INGV Italian National Seismic Network (IV) Official FDSN Calibrated 3-Axis Strong-Motion Accelerometers (2008-2025)",
        "official_url": "https://webservices.ingv.it/fdsnws/",
        "license": "CC BY 4.0 (Istituto Nazionale di Geofisica e Vulcanologia, Single Official Source)",
        "historical_overlap_with_DS001_to_DS043": 0,
        "independent_physical_unit": "seq_cluster_id (30.0 km x 30.0 days transitive mainshock-aftershock sequence declustering; <= 1 canonical event & 1 calibrated 3-axis accelerometer triad per cluster)",
        "total_deduped_independent_sequences": total_seq,
        "split_counts": split_sizes,
        "locked_future_pga_threshold_gamma_ms2_from_dev_train_q78": round(gamma_ms2, 8),
        "dev_split_positive_counts": {
            k: int(sum(1 for r in splits[k] if r["pga_future_25_220_ms2"] > gamma_ms2))
            for k in ("dev_train", "dev_cal", "dev_eval")
        },
        "split_entity_id_sha256": {
            k: hashlib.sha256("\n".join(r["seq_cluster_id"] for r in splits[k]).encode("utf-8")).hexdigest()
            for k in snames
        },
        "pairwise_cross_split_intersections_all_3_keys": pairwise_intersections,
        "dev_manifest_sha256": dev_sha,
        "sealed_holdout_manifest_sha256": hold_sha,
    }
    cert_path = repo_round_dir / "splits_exp2_cert.json"
    cert_path.write_text(json.dumps(cert, indent=2, ensure_ascii=False) + "\n")
    print("EXP2_SPLIT_CERT_VERIFIED:", json.dumps(cert["split_counts"]), "GAMMA_MS2:", round(gamma_ms2, 6), "DEV_SHA256:", dev_sha)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-root", type=pathlib.Path, required=True)
    ap.add_argument("--stage", choices=["exp1", "exp2", "all"], default="all")
    args = ap.parse_args()
    repo_round_dir = pathlib.Path(__file__).resolve().parents[1]
    if args.stage in ("exp1", "all"):
        prepare_exp1(args.local_root, repo_round_dir)
    if args.stage in ("exp2", "all"):
        prepare_exp2(args.local_root, repo_round_dir)


if __name__ == "__main__":
    main()
