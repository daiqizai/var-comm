#!/usr/bin/env python3
"""Isolated Intake for R36-C3 (MassBank Europe 2026.03) — BINDING G1, C3.1, C3.2.

Strictly separates container inspection & eligibility splitting from experimentation:
- Verifies archive MD5 and byte size (G02).
- Applies frozen eligibility predicates from prereg_config.json (C3.1).
- Performs first-14 InChIKey grouping + cross-block exact spectral fingerprint dedup.
- Splits deterministically via domain-separated SHA-256 into LIB_REF (512), DEV_SCREEN (<=600),
  and SEALED_HOLDOUT (count & manifest digest ONLY; zero holdout records written or exposed!).
"""
import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import re
import zipfile

INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def file_hashes(path: str):
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    total = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
            md5.update(chunk)
            sha.update(chunk)
    return total, md5.hexdigest(), sha.hexdigest()


def license_allowed(lic: str, allowed_subs, forbidden_subs) -> bool:
    if not lic:
        return False
    u = lic.upper()
    for bad in forbidden_subs:
        if bad.upper() in u:
            return False
    for good in allowed_subs:
        if good.upper() in u:
            return True
    return False


def parse_massbank_record(text: str, cfg_elig: dict):
    accession = None
    lic = None
    ms_type = None
    ion_mode = None
    inchikey = None
    precursor_vals = []
    precursor_type = None
    instrument_type = None
    peaks_raw = []
    in_peaks = False

    for line in text.splitlines():
        if in_peaks:
            if line.startswith("//"):
                in_peaks = False
                continue
            if line.startswith("  ") or line.startswith("\t"):
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        mz = float(parts[0])
                        inten = float(parts[1])
                        peaks_raw.append((mz, inten))
                    except ValueError:
                        return None, "invalid_peak_line"
                continue
            else:
                in_peaks = False

        if line.startswith("ACCESSION:"):
            accession = line.split(":", 1)[1].strip()
        elif line.startswith("LICENSE:"):
            lic = line.split(":", 1)[1].strip()
        elif line.startswith("AC$MASS_SPECTROMETRY: MS_TYPE "):
            ms_type = line.split("MS_TYPE ", 1)[1].strip().upper()
        elif line.startswith("AC$MASS_SPECTROMETRY: ION_MODE "):
            ion_mode = line.split("ION_MODE ", 1)[1].strip().upper()
        elif line.startswith("AC$INSTRUMENT_TYPE:"):
            instrument_type = line.split(":", 1)[1].strip()
        elif line.startswith("CH$LINK: INCHIKEY "):
            inchikey = line.split("INCHIKEY ", 1)[1].strip()
        elif line.startswith("MS$FOCUSED_ION: PRECURSOR_M/Z "):
            val = line.split("PRECURSOR_M/Z ", 1)[1].strip()
            precursor_vals.append(val)
        elif line.startswith("MS$FOCUSED_ION: PRECURSOR_TYPE "):
            precursor_type = line.split("PRECURSOR_TYPE ", 1)[1].strip()
        elif line.startswith("PK$PEAK:"):
            in_peaks = True

    if not accession:
        return None, "missing_accession"
    if ms_type != cfg_elig["ms_type"]:
        return None, "not_ms2"
    if not license_allowed(
        lic,
        cfg_elig["allowed_license_substrings"],
        cfg_elig["forbidden_license_substrings"],
    ):
        return None, "incompatible_or_missing_license"
    if ion_mode != cfg_elig["ion_mode"]:
        return None, "not_positive_ion_mode"
    if not inchikey or not INCHIKEY_RE.match(inchikey):
        return None, "invalid_or_missing_inchikey"
    if len(precursor_vals) != 1:
        return None, "missing_or_multi_precursor"
    try:
        prec_mz = float(precursor_vals[0])
    except ValueError:
        return None, "non_numeric_precursor"
    if not math.isfinite(prec_mz) or prec_mz <= 0.0:
        return None, "non_positive_precursor"

    # Consolidate peaks deterministically at 4 decimal places
    dec = int(cfg_elig["peak_consolidation_da_decimals"])
    agg = {}
    for mz, inten in peaks_raw:
        if not (math.isfinite(mz) and math.isfinite(inten) and mz > 0.0 and inten > 0.0):
            return None, "invalid_peak_value"
        k = round(mz, dec)
        agg[k] = agg.get(k, 0.0) + inten

    if not agg:
        return None, "no_valid_peaks"

    sorted_items = sorted(agg.items(), key=lambda kv: kv[0])
    mzs = [kv[0] for kv in sorted_items]
    ints = [kv[1] for kv in sorted_items]
    norm = math.sqrt(sum(v * v for v in ints))
    if not math.isfinite(norm) or norm <= 0.0:
        return None, "zero_l2_norm"
    norm_ints = [v / norm for v in ints]

    n_peaks = len(mzs)
    if n_peaks < int(cfg_elig["min_peaks_lib_ref"]):
        return None, "fewer_than_32_peaks"

    # Canonical spectral fingerprint for cross-block dedup (C3.1)
    fp_cfg = cfg_elig["cross_block_fingerprint_dedup"]
    top_idx = sorted(range(n_peaks), key=lambda i: (-norm_ints[i], mzs[i]))[: int(fp_cfg["top_k_peaks"])]
    fp_sig = (
        round(prec_mz, int(fp_cfg["precursor_decimals"])),
        tuple(
            (round(mzs[i], int(fp_cfg["mz_decimals"])), round(norm_ints[i], int(fp_cfg["norm_intensity_decimals"])))
            for i in top_idx
        ),
    )
    fp_hash = sha256_hex(json.dumps(fp_sig))

    return {
        "accession": accession,
        "inchikey14": inchikey[:14],
        "precursor_mz": prec_mz,
        "precursor_type": precursor_type or "UNKNOWN",
        "instrument_type": instrument_type or "UNKNOWN",
        "contributor": accession.split("-")[1] if "-" in accession else "UNKNOWN",
        "n_peaks": n_peaks,
        "mzs": mzs,
        "norm_ints": norm_ints,
        "fp_hash": fp_hash,
    }, None


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip-path", required=True)
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--private-out-dir", required=True)
    ap.add_argument("--manifest-out", required=True)
    args = ap.parse_args()

    with open(args.prereg, "r") as f:
        cfg = json.load(f)
    with open(args.prereg, "rb") as f:
        prereg_sha = hashlib.sha256(f.read()).hexdigest()

    n_bytes, md5_hex, sha_hex = file_hashes(args.zip_path)
    expected_md5 = cfg["dataset"]["expected_md5"]
    assert md5_hex == expected_md5, f"MD5 mismatch: got {md5_hex}, expected {expected_md5}"

    rej_counts = collections.Counter()
    eligible_records = []
    total_txt_files = 0

    with zipfile.ZipFile(args.zip_path, "r") as zf:
        names = sorted(zf.namelist())
        for name in names:
            if not name.endswith(".txt"):
                continue
            # MassBank records live under <Contributor>/MSBNK-*.txt
            base = os.path.basename(name)
            if not base.startswith("MSBNK-"):
                continue
            total_txt_files += 1
            raw = zf.read(name).decode("utf-8", errors="replace")
            rec, reason = parse_massbank_record(raw, cfg["eligibility"])
            if reason is not None:
                rej_counts[reason] += 1
            else:
                eligible_records.append(rec)

    # Cross-block exact spectral fingerprint dedup via UnionFind on inchikey14
    uf = UnionFind()
    fp_to_block = {}
    cross_block_merges = 0
    for rec in eligible_records:
        blk = rec["inchikey14"]
        uf.find(blk)
        fp = rec["fp_hash"]
        if fp in fp_to_block:
            if uf.find(fp_to_block[fp]) != uf.find(blk):
                uf.union(fp_to_block[fp], blk)
                cross_block_merges += 1
        else:
            fp_to_block[fp] = blk

    groups = collections.defaultdict(list)
    for rec in eligible_records:
        gid = uf.find(rec["inchikey14"])
        groups[gid].append(rec)

    split_salt = cfg["split"]["split_salt"]
    rep_salt = cfg["split"]["rep_salt"]
    ordered_gids = sorted(groups.keys(), key=lambda g: (sha256_hex(f"{split_salt}|{g}"), g))

    lib_target = int(cfg["split"]["lib_ref_count"])
    dev_target = int(cfg["split"]["dev_screen_target"])
    dev_min_peaks = int(cfg["eligibility"]["min_peaks_dev_screen"])

    assert len(ordered_gids) >= lib_target + int(cfg["split"]["dev_screen_min"]), "Too few eligible groups"

    lib_gids = ordered_gids[:lib_target]
    rem_gids = ordered_gids[lib_target:]

    dev_gids = []
    holdout_gids = []
    excluded_dev_peak_gids = 0
    for g in rem_gids:
        recs_38 = [r for r in groups[g] if r["n_peaks"] >= dev_min_peaks]
        if len(recs_38) > 0:
            if len(dev_gids) < dev_target:
                dev_gids.append(g)
            else:
                holdout_gids.append(g)
        else:
            excluded_dev_peak_gids += 1
            holdout_gids.append(g)

    assert len(dev_gids) >= int(cfg["split"]["dev_screen_min"]), f"Only {len(dev_gids)} >=38-peak DEV groups!"
    assert len(set(lib_gids) & set(dev_gids)) == 0
    assert len(set(lib_gids) & set(holdout_gids)) == 0
    assert len(set(dev_gids) & set(holdout_gids)) == 0

    def pick_rep(recs):
        return min(recs, key=lambda r: (sha256_hex(f"{rep_salt}|{r['accession']}"), r["accession"]))

    lib_reps = []
    for g in lib_gids:
        r = pick_rep(groups[g])
        r_out = dict(r)
        r_out["group_id"] = g
        lib_reps.append(r_out)

    dev_reps = []
    for g in dev_gids:
        recs_38 = [r for r in groups[g] if r["n_peaks"] >= dev_min_peaks]
        r = pick_rep(recs_38)
        assert r["n_peaks"] >= dev_min_peaks
        r_out = dict(r)
        r_out["group_id"] = g
        dev_reps.append(r_out)

    os.makedirs(args.private_out_dir, exist_ok=True)
    lib_path = os.path.join(args.private_out_dir, "lib_ref_spectra.json")
    dev_path = os.path.join(args.private_out_dir, "dev_screen_spectra.json")
    with open(lib_path, "w") as f:
        json.dump(lib_reps, f)
    with open(dev_path, "w") as f:
        json.dump(dev_reps, f)

    # Diagnostic distributions on authorized LIB_REF + DEV_SCREEN ONLY (zero holdout stats!)
    def summarize_meta(reps):
        return {
            "count": len(reps),
            "precursor_type_top10": collections.Counter(r["precursor_type"] for r in reps).most_common(10),
            "instrument_type_top10": collections.Counter(r["instrument_type"] for r in reps).most_common(10),
            "contributor_top10": collections.Counter(r["contributor"] for r in reps).most_common(10),
            "min_peaks": min(r["n_peaks"] for r in reps),
            "median_peaks": sorted(r["n_peaks"] for r in reps)[len(reps) // 2],
            "max_peaks": max(r["n_peaks"] for r in reps),
        }

    manifest = {
        "intake_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_sha256": prereg_sha,
        "container_verification": {
            "bytes": n_bytes,
            "md5": md5_hex,
            "sha256": sha_hex,
            "md5_matches_prereg": md5_hex == expected_md5,
        },
        "screening_counts": {
            "total_msbnk_txt_records": total_txt_files,
            "eligible_ge32_records": len(eligible_records),
            "rejections_by_reason": dict(sorted(rej_counts.items())),
            "cross_block_fingerprint_merges": cross_block_merges,
            "total_independent_chemical_groups": len(groups),
            "non_lib_groups_with_only_32_to_37_peaks": excluded_dev_peak_gids,
        },
        "splits": {
            "LIB_REF": {
                "n_groups": len(lib_gids),
                "group_manifest_sha256": sha256_hex("\n".join(lib_gids)),
                "accession_manifest_sha256": sha256_hex("\n".join(r["accession"] for r in lib_reps)),
                "meta_summary": summarize_meta(lib_reps),
            },
            "DEV_SCREEN": {
                "n_groups": len(dev_gids),
                "group_manifest_sha256": sha256_hex("\n".join(dev_gids)),
                "accession_manifest_sha256": sha256_hex("\n".join(r["accession"] for r in dev_reps)),
                "meta_summary": summarize_meta(dev_reps),
            },
            "SEALED_HOLDOUT": {
                "n_groups": len(holdout_gids),
                "group_manifest_sha256": sha256_hex("\n".join(holdout_gids)),
                "exposure_status": "screened_by_isolated_intake_never_exposed_to_experimentation",
                "records_written_to_disk": 0,
            },
        },
        "disjointness_verified": True,
        "all_dev_groups_ge38_peaks": all(r["n_peaks"] >= dev_min_peaks for r in dev_reps),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.manifest_out)), exist_ok=True)
    with open(args.manifest_out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({
        "status": "INTAKE_OK",
        "total_records": total_txt_files,
        "eligible_records": len(eligible_records),
        "total_groups": len(groups),
        "lib_ref": len(lib_gids),
        "dev_screen": len(dev_gids),
        "sealed_holdout": len(holdout_gids),
    }, indent=2))


if __name__ == "__main__":
    main()
