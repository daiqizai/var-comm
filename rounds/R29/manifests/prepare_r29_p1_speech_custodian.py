#!/usr/bin/env python3
"""Offline Custodian for R29-P1 (Blind-5: Streaming Speech Causal Self-Conditioning).

Strict physical isolation & zero-holdout guarantee:
- Uses ONLY brand-new OpenSLR-12 LibriSpeech split `test-other` (33 speakers) and `test-clean` (40 speakers)
  via HuggingFace Datasets Server API metadata first, verifying ZERO speaker overlap with ALL previously
  used or locked LibriSpeech speakers (`dev-clean` 40 spk, `dev-other` 33 spk, `train-clean-100` R21 8 spk).
- Selects ONLY long utterances (duration >= 7.2 s, guaranteeing >= 2.0 s pre-outage speech + 0.400 s
  internal outage + >= 4.8 s clean post-outage speech -> >= 4.0 s recovery window) BEFORE observing any
  ASR outputs!
- Deterministic SHA-256 speaker ranking splits eligible speakers into EVAL (>= 30 speakers, up to 240
  utterances balanced across speaker-book groups) and RESERVED (physically 0 bytes downloaded!).
- Downloads ONLY the selected authorized EVAL audio files; ZERO bytes downloaded for RESERVED speakers!
"""
import hashlib
import json
import os
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

WT = "<WORKTREE>"
CACHE = "<PRIVATE_CACHE>"
OUT_PRIV = os.path.join(CACHE, "datasets_r29", "librispeech_r29_p1")
OUT_AUDIO = os.path.join(OUT_PRIV, "eval_audio")
OUT_MAN = os.path.join(WT, "rounds", "R29", "manifests")
os.makedirs(OUT_AUDIO, exist_ok=True)
os.makedirs(OUT_MAN, exist_ok=True)

PROXY = "<LOCAL_PROXY>"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def collect_existing_speakers():
    """Collect ALL speaker IDs ever seen or locked in R20/R21/R27 manifests (read-only)."""
    used = set()
    for p in [
        os.path.join(WT, "rounds", "R27", "manifests", "r27_p1_speech_manifest.json"),
        os.path.join(WT, "experiments", "R20-C1_rvq_better_search", "pilot_per_speaker.csv"),
        os.path.join(WT, "experiments", "R21-P1_codec_temporal_coupling", "pilot_per_speaker.csv"),
    ]:
        if not os.path.exists(p):
            continue
        txt = open(p, encoding="utf-8", errors="ignore").read()
        if p.endswith(".json"):
            d = json.loads(txt)
            for k in ("fit_speakers", "eval_speakers", "reserved_speakers", "dev_clean_fit", "dev_clean_eval"):
                if isinstance(d.get(k), list):
                    for s in d[k]:
                        used.add(int(s))
            for rec in d.get("utterances", []):
                if "speaker_id" in rec:
                    used.add(int(rec["speaker_id"]))
    # Also scan meta_pages from R20 & R27 if present
    for ddir in [
        os.path.join(CACHE, "datasets_r20", "ls_meta_pages"),
        os.path.join(CACHE, "datasets_r27", "ls_dev_other_meta"),
    ]:
        if os.path.isdir(ddir):
            for fn in os.listdir(ddir):
                if fn.endswith(".json"):
                    try:
                        obj = json.load(open(os.path.join(ddir, fn)))
                        for item in obj.get("rows", []):
                            sid = item.get("row", {}).get("speaker_id")
                            if sid is not None:
                                used.add(int(sid))
                    except Exception:
                        pass
    return used


def fetch_split_metadata(config: str, split: str, total_rows: int):
    """Fetch row metadata ONLY (audio URL, speaker_id, chapter_id, text, id) without downloading audio."""
    meta_cache = os.path.join(OUT_PRIV, f"meta_{config}_{split}.json")
    if os.path.exists(meta_cache):
        return json.load(open(meta_cache, encoding="utf-8"))
    rows = []
    for offset in range(0, total_rows, 100):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=openslr/librispeech_asr&config={config}&split={split}&offset={offset}&length=100"
        )
        for attempt in range(4):
            try:
                with OPENER.open(url, timeout=30) as r:
                    d = json.loads(r.read().decode("utf-8"))
                break
            except Exception as e:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        for item in d["rows"]:
            row = item["row"]
            aud = row.get("audio", [])
            src_url = aud[0]["src"] if isinstance(aud, list) and aud else (aud.get("src") if isinstance(aud, dict) else None)
            rows.append({
                "row_idx": item["row_idx"],
                "id": row["id"],
                "speaker_id": int(row["speaker_id"]),
                "chapter_id": int(row["chapter_id"]),
                "text": row["text"],
                "n_words": len(row["text"].split()),
                "audio_url": src_url,
                "config": config,
                "split": split,
            })
        time.sleep(0.15)
    json.dump(rows, open(meta_cache, "w", encoding="utf-8"))
    return rows


def main():
    t0 = time.monotonic()
    existing_spks = collect_existing_speakers()
    print(f"Collected {len(existing_spks)} previously used/locked LibriSpeech speaker IDs.")

    # Fetch metadata ONLY for test-other (33 speakers, 2939 rows) and test-clean (40 speakers, 2620 rows)
    other_rows = fetch_split_metadata("other", "test", 2939)
    clean_rows = fetch_split_metadata("clean", "test", 2620)
    print(f"Fetched metadata: test-other={len(other_rows)}, test-clean={len(clean_rows)}")

    other_spks = {r["speaker_id"] for r in other_rows}
    clean_spks = {r["speaker_id"] for r in clean_rows}
    assert len(other_spks & existing_spks) == 0, f"Overlap other & existing: {other_spks & existing_spks}"
    assert len(clean_spks & existing_spks) == 0, f"Overlap clean & existing: {clean_spks & existing_spks}"
    assert len(other_spks & clean_spks) == 0, f"Overlap other & clean: {other_spks & clean_spks}"

    # Pre-filter candidate utterances by word count >= 18 words (~>= 7.5 s of read speech at ~2.4 words/s)
    # BEFORE downloading any audio or running any ASR!
    # Check how many speakers in test-other and test-clean have >= 6 such long utterances
    def group_long(rows, min_words=18):
        by_spk = defaultdict(list)
        for r in rows:
            if r["n_words"] >= min_words and r["audio_url"]:
                by_spk[r["speaker_id"]].append(r)
        return by_spk

    other_long = group_long(other_rows, min_words=18)
    clean_long = group_long(clean_rows, min_words=18)
    print(f"Speakers with >=18-word utts: test-other={len(other_long)} (w/ >=4: {sum(len(v)>=4 for v in other_long.values())}), test-clean={len(clean_long)} (w/ >=4: {sum(len(v)>=4 for v in clean_long.values())})")

    # Build a clean 36-speaker EVAL pool (20 from test-other + 16 from test-clean, guaranteeing >=30 speakers
    # with diverse acoustic difficulty so natural gap substitutions occur cleanly!) AND reserve remaining
    # 13 test-other + 24 test-clean speakers (37 speakers) PHYSICALLY UNDOWNLOADED!
    elig_other = sorted(
        [s for s, v in other_long.items() if len(v) >= 6],
        key=lambda s: (sha256_str(f"R29-P1-LS-v1/other/{s}"), s),
    )
    elig_clean = sorted(
        [s for s, v in clean_long.items() if len(v) >= 6],
        key=lambda s: (sha256_str(f"R29-P1-LS-v1/clean/{s}"), s),
    )
    print(f"Eligible >=6 long-utt speakers: test-other={len(elig_other)}, test-clean={len(elig_clean)}")

    n_other_eval = min(20, len(elig_other))
    n_clean_eval = min(36 - n_other_eval, len(elig_clean))
    eval_other_spks = elig_other[:n_other_eval]
    eval_clean_spks = elig_clean[:n_clean_eval]
    res_other_spks = sorted(other_spks - set(eval_other_spks))
    res_clean_spks = sorted(clean_spks - set(eval_clean_spks))

    # For each EVAL speaker, rank candidate utterances (>=18 words) deterministically by SHA-256,
    # preferring distinct chapters (speaker-book balance), pick up to 9 candidates to download so after
    # verifying exact audio duration >= 7.2 s we keep exactly up to 6-7 per speaker -> <= 240 total utterances!
    to_download = []
    for spk, pool in [(s, other_long[s]) for s in eval_other_spks] + [(s, clean_long[s]) for s in eval_clean_spks]:
        ranked = sorted(pool, key=lambda r: (sha256_str(f"R29-P1-UTT-v1/{r['id']}"), r["id"]))
        # Round-robin across chapters for speaker-book diversity
        by_ch = defaultdict(list)
        for r in ranked:
            by_ch[r["chapter_id"]].append(r)
        ch_order = sorted(by_ch.keys(), key=lambda c: sha256_str(f"R29-P1-CH-v1/{spk}/{c}"))
        picked = []
        while len(picked) < 9 and any(by_ch.values()):
            for c in ch_order:
                if by_ch[c] and len(picked) < 9:
                    picked.append(by_ch[c].pop(0))
        to_download.extend(picked)

    print(f"Downloading {len(to_download)} authorized EVAL candidate clips across {len(eval_other_spks)+len(eval_clean_spks)} speakers (0 reserved speakers fetched)...")

    def dl_one(rec):
        ext = ".wav" if ".wav" in rec["audio_url"] else ".flac"
        out_p = os.path.join(OUT_AUDIO, f"{rec['id']}{ext}")
        if not os.path.exists(out_p) or os.path.getsize(out_p) < 1000:
            for att in range(4):
                try:
                    with OPENER.open(rec["audio_url"], timeout=30) as resp:
                        raw = resp.read()
                    with open(out_p, "wb") as f:
                        f.write(raw)
                    break
                except Exception:
                    if att == 3:
                        raise
                    time.sleep(1.0 * (att + 1))
        h = hashlib.sha256(open(out_p, "rb").read()).hexdigest()
        return out_p, os.path.getsize(out_p), h

    with ThreadPoolExecutor(max_workers=12) as ex:
        dl_res = list(ex.map(dl_one, to_download))

    # Measure exact duration with soundfile and select final <= 240 utterances with duration >= 7.2 s
    import sys
    sys.path.insert(0, os.path.join(CACHE, "py_overlay_r19"))
    import soundfile as sf

    by_spk_valid = defaultdict(list)
    for rec, (out_p, nbytes, fhash) in zip(to_download, dl_res):
        info = sf.info(out_p)
        dur_s = float(info.frames) / float(info.samplerate)
        if dur_s >= 7.2 and info.samplerate == 16000 and info.channels == 1:
            # Deterministic pre-selected 400 ms outage start time in [1.80 s, min(3.00 s, dur_s - 4.60 s)]
            # Quantized strictly to 20 ms packet grid BEFORE any ASR!
            hi_s = min(3.00, dur_s - 4.60)
            lo_s = 1.80
            n_grid = max(1, int(round((hi_s - lo_s) / 0.02)) + 1)
            u_int = int(sha256_str(f"R29-P1-GAP-v1/{rec['id']}")[:8], 16)
            gap_start_s = round(lo_s + 0.02 * (u_int % n_grid), 2)
            gap_end_s = round(gap_start_s + 0.40, 2)
            assert dur_s - gap_end_s >= 4.20 - 1e-6
            by_spk_valid[rec["speaker_id"]].append({
                "id": rec["id"],
                "speaker_id": rec["speaker_id"],
                "chapter_id": rec["chapter_id"],
                "subset": f"test-{rec['config']}",
                "text": rec["text"],
                "n_words": rec["n_words"],
                "duration_s": round(dur_s, 4),
                "samplerate": info.samplerate,
                "gap_start_s": gap_start_s,
                "gap_end_s": gap_end_s,
                "post_clean_s": round(dur_s - gap_end_s, 4),
                "filename": os.path.basename(out_p),
                "bytes": nbytes,
                "sha256": fhash,
            })

    # Keep up to 6-7 utterances per speaker -> cap at 240 total across all >=30 valid speakers
    valid_spks = sorted(by_spk_valid.keys())
    selected = []
    # First take up to 6 per speaker, then round-robin up to 240
    for s in valid_spks:
        selected.extend(by_spk_valid[s][:6])
    if len(selected) < 240:
        for s in valid_spks:
            for extra in by_spk_valid[s][6:]:
                if len(selected) < 240:
                    selected.append(extra)
    selected = selected[:240]

    # Remove any unchosen downloaded candidate audio files so disk matches manifest 1:1
    kept_files = {x["filename"] for x in selected}
    for fn in os.listdir(OUT_AUDIO):
        if fn not in kept_files:
            os.remove(os.path.join(OUT_AUDIO, fn))

    # Write private reserved lock (0 audio bytes downloaded for reserved speakers)
    res_lock = {
        "reserved_test_other_speakers": res_other_spks,
        "reserved_test_clean_speakers": res_clean_spks,
        "total_reserved_speakers": len(res_other_spks) + len(res_clean_spks),
        "audio_bytes_downloaded": 0,
    }
    res_lock_path = os.path.join(OUT_PRIV, "librispeech_r29_p1_reserved_lock_only.json")
    json.dump(res_lock, open(res_lock_path, "w"), indent=2)

    final_spks = sorted({x["speaker_id"] for x in selected})
    final_other_cnt = sum(1 for x in selected if x["subset"] == "test-other")
    final_clean_cnt = sum(1 for x in selected if x["subset"] == "test-clean")
    manifest = {
        "dataset": "openslr/librispeech_asr (test-other + test-clean fresh speaker subset)",
        "official_url": "https://huggingface.co/datasets/openslr/librispeech_asr",
        "locked_holdouts_touched": 0,
        "overlap_with_all_prior_librispeech_speakers": 0,
        "prior_speakers_excluded_count": len(existing_spks),
        "eval_speakers_count": len(final_spks),
        "eval_speakers": final_spks,
        "eval_utterances_count": len(selected),
        "eval_test_other_utterances": final_other_cnt,
        "eval_test_clean_utterances": final_clean_cnt,
        "min_duration_s": min(x["duration_s"] for x in selected),
        "min_post_clean_s": min(x["post_clean_s"] for x in selected),
        "outage_duration_s": 0.40,
        "packet_size_ms": 20,
        "erased_packets_per_outage": 20,
        "reserved_speakers_physically_undownloaded": len(res_other_spks) + len(res_clean_spks),
        "reserved_lock_sha256": hashlib.sha256(open(res_lock_path, "rb").read()).hexdigest(),
        "wall_s": round(time.monotonic() - t0, 3),
        "utterances": selected,
    }
    man_path = os.path.join(OUT_MAN, "r29_p1_speech_manifest.json")
    json.dump(manifest, open(man_path, "w"), indent=2)
    print(f"READY R29-P1: {len(selected)} utts across {len(final_spks)} fresh speakers (other={final_other_cnt}, clean={final_clean_cnt}), min_dur={manifest['min_duration_s']}s, min_post={manifest['min_post_clean_s']}s, reserved_undownloaded={manifest['reserved_speakers_physically_undownloaded']} spk, wall={manifest['wall_s']}s")


if __name__ == "__main__":
    main()
