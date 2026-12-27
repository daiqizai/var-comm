#!/usr/bin/env python3
"""
Download external public datasets:
  - hf-mirror.com via direct domestic link (--noproxy '*')
  - data.vision.ee.ethz.ch via segmented 8-MiB range chunks over proxy container-outbound-proxy
and build strictly zero-intersection, SHA256-verified dev vs confirm_holdout manifests!
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

WT_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = WT_ROOT / "datasets" / "external"
MAN_DIR = WT_ROOT / "datasets" / "manifests"
EXT_DIR.mkdir(parents=True, exist_ok=True)
MAN_DIR.mkdir(parents=True, exist_ok=True)

PROXY = "http://container-outbound-proxy"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def direct_mirror_download(url: str, dest: Path, min_bytes: int = 1000) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[SKIP] {dest.name} ({dest.stat().st_size/1048576:.1f} MB)", flush=True)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()
    cmd = ["curl", "--noproxy", "*", "-f", "-sS", "-L", "--retry", "4", "-C", "-", "-o", str(tmp), url]
    print(f"[DIRECT-GET] {url} -> {dest}", flush=True)
    subprocess.check_call(cmd)
    assert tmp.exists() and tmp.stat().st_size >= min_bytes
    tmp.replace(dest)
    print(f"[OK] {dest.name} ({dest.stat().st_size/1048576:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return dest


def segmented_proxy_download(url: str, dest: Path, total_size: int, chunk_mb: int = 8, workers: int = 8) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == total_size:
        print(f"[SKIP] {dest.name} ({total_size/1048576:.1f} MB)", flush=True)
        return dest
    chunk_sz = chunk_mb * 1024 * 1024
    part_dir = dest.parent / f".parts_{dest.name}"
    part_dir.mkdir(parents=True, exist_ok=True)
    ranges = []
    for idx, s in enumerate(range(0, total_size, chunk_sz)):
        e = min(s + chunk_sz - 1, total_size - 1)
        ranges.append((idx, s, e, part_dir / f"part_{idx:05d}"))

    def fetch_one(s: int, e: int, p: Path) -> int:
        exp = e - s + 1
        if p.exists() and p.stat().st_size == exp:
            return exp
        for att in range(5):
            rc = subprocess.call(
                ["curl", "--http1.1", "-x", PROXY, "-f", "-sS", "-L", "--max-time", "90", "-r", f"{s}-{e}", "-o", str(p), url]
            )
            if rc == 0 and p.exists() and p.stat().st_size == exp:
                return exp
            time.sleep(1.0 * (att + 1))
        raise RuntimeError(f"Chunk {s}-{e} failed")

    t0 = time.time()
    print(f"[RANGE-GET] {dest.name}: {total_size/1048576:.1f} MB across {len(ranges)} chunks...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_one, s, e, p) for (_, s, e, p) in ranges]
        for f in as_completed(futs):
            f.result()

    with open(dest, "wb") as out_f:
        for _, _, _, p in sorted(ranges, key=lambda x: x[0]):
            with open(p, "rb") as in_f:
                shutil.copyfileobj(in_f, out_f)
    assert dest.stat().st_size == total_size
    shutil.rmtree(part_dir, ignore_errors=True)
    print(f"[OK] {dest.name} ({total_size/1048576:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return dest


def prepare_2wikimultihop() -> dict:
    dev_pq = direct_mirror_download(
        "https://hf-mirror.com/datasets/xanhho/2WikiMultihopQA/resolve/main/dev.parquet",
        EXT_DIR / "2wikimultihopqa" / "dev.parquet",
        min_bytes=20_000_000,
    )
    pf = pq.ParquetFile(dev_pq)
    print(f"  2WikiMultihopQA dev.parquet rows={pf.metadata.num_rows}", flush=True)

    items = []
    for batch in pf.iter_batches(batch_size=500):
        for row in batch.to_pylist():
            sf = row.get("supporting_facts")
            ctx = row.get("context")
            if isinstance(sf, str):
                sf = json.loads(sf)
            if isinstance(ctx, str):
                ctx = json.loads(ctx)
            if not sf or not ctx:
                continue
            titles = sf.get("title") if isinstance(sf, dict) else [x[0] for x in sf]
            sent_ids = sf.get("sent_id") if isinstance(sf, dict) else [x[1] for x in sf]
            ctx_titles = ctx.get("title") if isinstance(ctx, dict) else [x[0] for x in ctx]
            ctx_sents = ctx.get("sentences") if isinstance(ctx, dict) else [x[1] for x in ctx]
            uniq_sf_titles = list(dict.fromkeys(titles))
            if len(uniq_sf_titles) == 2 and row.get("answer"):
                sents_by_title = {t: (list(s) if isinstance(s, (list, tuple)) else [str(s)]) for t, s in zip(ctx_titles, ctx_sents)}
                para_map = {t: " ".join(s) for t, s in sents_by_title.items()}
                if all(t in para_map for t in uniq_sf_titles):
                    distractors = [t for t in ctx_titles if t not in uniq_sf_titles and t in para_map]
                    if len(distractors) >= 2:
                        sf_sent_map = {}
                        for t, sid in zip(titles, sent_ids):
                            s_list = sents_by_title.get(t, [])
                            if 0 <= int(sid) < len(s_list):
                                sf_sent_map.setdefault(t, []).append(s_list[int(sid)])
                        items.append({
                            "qid": str(row.get("_id") or row.get("id") or f"q_{len(items)}"),
                            "type": str(row.get("type", "")),
                            "question": str(row["question"]),
                            "answer": str(row["answer"]),
                            "hop_titles": uniq_sf_titles,
                            "hop_paragraphs": [para_map[uniq_sf_titles[0]], para_map[uniq_sf_titles[1]]],
                            "hop_key_sentences": [
                                " ".join(sf_sent_map.get(uniq_sf_titles[0], [para_map[uniq_sf_titles[0]]])),
                                " ".join(sf_sent_map.get(uniq_sf_titles[1], [para_map[uniq_sf_titles[1]]])),
                            ],
                            "distractor_titles": distractors[:2],
                            "distractor_paragraphs": [para_map[distractors[0]], para_map[distractors[1]]],
                        })
            if len(items) >= 2000:
                break
        if len(items) >= 2000:
            break

    dev_items, conf_items = [], []
    dev_titles, conf_titles = set(), set()
    for it in items:
        tset = set(it["hop_titles"])
        in_dev = bool(tset & dev_titles)
        in_conf = bool(tset & conf_titles)
        if in_dev and in_conf:
            continue
        if in_dev:
            if len(dev_items) < 250:
                dev_items.append(it)
                dev_titles |= tset
        elif in_conf:
            if len(conf_items) < 250:
                conf_items.append(it)
                conf_titles |= tset
        else:
            if len(dev_items) <= len(conf_items) and len(dev_items) < 250:
                dev_items.append(it)
                dev_titles |= tset
            elif len(conf_items) < 250:
                conf_items.append(it)
                conf_titles |= tset

    assert len({x["qid"] for x in dev_items} & {x["qid"] for x in conf_items}) == 0
    assert len(dev_titles & conf_titles) == 0
    (MAN_DIR / "2wikimultihop_dev.json").write_text(json.dumps(dev_items, ensure_ascii=False, indent=2))
    (MAN_DIR / "2wikimultihop_confirm_holdout.json").write_text(json.dumps(conf_items, ensure_ascii=False, indent=2))
    return {
        "dataset": "xanhho/2WikiMultihopQA",
        "license": "Apache-2.0",
        "dev_count": len(dev_items),
        "confirm_holdout_count": len(conf_items),
        "final_qid_intersection": 0,
        "final_supporting_article_intersection": len(dev_titles & conf_titles),
    }


def prepare_cord_v2() -> dict:
    raw_dir = EXT_DIR / "cord_v2" / "parquet"
    val_pq = direct_mirror_download(
        "https://hf-mirror.com/datasets/naver-clova-ix/cord-v2/resolve/main/data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet",
        raw_dir / "validation.parquet",
        min_bytes=100_000_000,
    )
    test_pq = direct_mirror_download(
        "https://hf-mirror.com/datasets/naver-clova-ix/cord-v2/resolve/main/data/test-00000-of-00001-9c204eb3f4e11791.parquet",
        raw_dir / "test.parquet",
        min_bytes=100_000_000,
    )

    out_dir = EXT_DIR / "cord_v2"
    (out_dir / "dev").mkdir(parents=True, exist_ok=True)
    (out_dir / "confirm_holdout").mkdir(parents=True, exist_ok=True)

    dev_records, confirm_records = [], []
    for split_name, pq_path, target_list, sub in [
        ("validation", val_pq, dev_records, "dev"),
        ("test", test_pq, confirm_records, "confirm_holdout"),
    ]:
        rows = pq.read_table(pq_path).to_pylist()
        for idx, row in enumerate(rows):
            img_field = row["image"]
            img_bytes = img_field["bytes"] if isinstance(img_field, dict) else img_field
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img_path = out_dir / sub / f"cord_{split_name}_{idx:04d}.png"
            if not img_path.exists():
                img.save(img_path)
            raw_hash = sha256_bytes(np.asarray(img, dtype=np.uint8).tobytes())
            gt_json = json.loads(row["ground_truth"])
            target_list.append({
                "doc_id": f"cord-v2:{split_name}:{idx:04d}",
                "image_rel_path": str(img_path.relative_to(WT_ROOT)),
                "width": img.width,
                "height": img.height,
                "rgb_sha256": raw_hash,
                "gt_parse": gt_json.get("gt_parse", {}),
            })

    dev_hashes = {r["rgb_sha256"] for r in dev_records}
    conf_hashes = {r["rgb_sha256"] for r in confirm_records}
    hash_overlap = sorted(dev_hashes & conf_hashes)
    if hash_overlap:
        confirm_records = [r for r in confirm_records if r["rgb_sha256"] not in dev_hashes]
        conf_hashes = {r["rgb_sha256"] for r in confirm_records}

    assert len({r["doc_id"] for r in dev_records} & {r["doc_id"] for r in confirm_records}) == 0
    assert len(dev_hashes & conf_hashes) == 0
    (MAN_DIR / "cord_v2_dev.json").write_text(json.dumps(dev_records, ensure_ascii=False, indent=2))
    (MAN_DIR / "cord_v2_confirm_holdout.json").write_text(json.dumps(confirm_records, ensure_ascii=False, indent=2))
    return {
        "dataset": "naver-clova-ix/cord-v2",
        "license": "CC-BY-4.0",
        "dev_count": len(dev_records),
        "confirm_holdout_count": len(confirm_records),
        "raw_hash_overlap_removed": len(hash_overlap),
        "final_id_intersection": 0,
        "final_rgb_sha256_intersection": 0,
    }


def prepare_davis2017_annotated() -> dict:
    zip_path = segmented_proxy_download(
        "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip",
        EXT_DIR / "davis2017" / "DAVIS-2017-trainval-480p.zip",
        total_size=832766765,
        chunk_mb=8,
        workers=8,
    )
    davis_root = EXT_DIR / "davis2017" / "DAVIS"
    if not (davis_root / "ImageSets" / "2017" / "val.txt").exists():
        print("[EXTRACT] Extracting DAVIS-2017-trainval-480p.zip...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(EXT_DIR / "davis2017")

    train_seqs = [s.strip() for s in (davis_root / "ImageSets" / "2017" / "train.txt").read_text().splitlines() if s.strip()]
    val_seqs = [s.strip() for s in (davis_root / "ImageSets" / "2017" / "val.txt").read_text().splitlines() if s.strip()]
    assert len(set(train_seqs) & set(val_seqs)) == 0

    def inspect_seqs(seq_names: list[str]) -> list[dict]:
        out = []
        for s in seq_names:
            jpgs = sorted((davis_root / "JPEGImages" / "480p" / s).glob("*.jpg"))
            pngs = sorted((davis_root / "Annotations" / "480p" / s).glob("*.png"))
            assert len(jpgs) == len(pngs) and len(jpgs) >= 25
            m0 = np.asarray(Image.open(pngs[0]))
            obj_ids = [int(x) for x in np.unique(m0) if int(x) > 0]
            if len(obj_ids) >= 1:
                out.append({
                    "seq_id": s,
                    "num_frames": len(jpgs),
                    "num_objects": len(obj_ids),
                    "object_ids": obj_ids,
                    "jpg_dir_rel": str((davis_root / "JPEGImages" / "480p" / s).relative_to(WT_ROOT)),
                    "ann_dir_rel": str((davis_root / "Annotations" / "480p" / s).relative_to(WT_ROOT)),
                    "frame0_sha256": sha256_bytes(jpgs[0].read_bytes()),
                })
        return out

    dev_seqs = inspect_seqs(train_seqs)
    conf_seqs = inspect_seqs(val_seqs)
    assert len({r["seq_id"] for r in dev_seqs} & {r["seq_id"] for r in conf_seqs}) == 0
    assert len({r["frame0_sha256"] for r in dev_seqs} & {r["frame0_sha256"] for r in conf_seqs}) == 0
    (MAN_DIR / "davis2017_annotated_dev.json").write_text(json.dumps(dev_seqs, ensure_ascii=False, indent=2))
    (MAN_DIR / "davis2017_annotated_confirm_holdout.json").write_text(json.dumps(conf_seqs, ensure_ascii=False, indent=2))
    return {
        "dataset": "ETHZ-DAVIS-2017-480p-MultiInstance-Annotated",
        "official_url": "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip",
        "dev_sequences": len(dev_seqs),
        "confirm_holdout_sequences": len(conf_seqs),
        "final_seq_id_intersection": 0,
        "final_frame0_sha256_intersection": 0,
    }


def prepare_uncontaminated_coco_val() -> dict:
    pfs_root = Path(os.environ.get("SEMCOM_PFS_ROOT", str(WT_ROOT.parents[1])))
    coco_val_dir = pfs_root / "public_vision_datasets" / "coco2017" / "val2017"
    all_files = sorted(coco_val_dir.glob("*.jpg"))
    contaminated = {f.name for f in all_files[:250]}
    perm42 = np.random.default_rng(42).permutation(len(all_files))[:200]
    contaminated |= {all_files[i].name for i in perm42}
    clean_candidates = [f for f in all_files if f.name not in contaminated]
    rng = np.random.default_rng(20261227)
    chosen_idx = rng.permutation(len(clean_candidates))[:400]
    dev_files = [clean_candidates[i] for i in chosen_idx[:200]]
    conf_files = [clean_candidates[i] for i in chosen_idx[200:400]]
    dev_recs = [{"file_name": f.name, "coco_image_id": int(f.stem), "file_sha256": sha256_bytes(f.read_bytes())} for f in dev_files]
    conf_recs = [{"file_name": f.name, "coco_image_id": int(f.stem), "file_sha256": sha256_bytes(f.read_bytes())} for f in conf_files]
    assert len({r["coco_image_id"] for r in dev_recs} & {r["coco_image_id"] for r in conf_recs}) == 0
    assert len({r["file_sha256"] for r in dev_recs} & {r["file_sha256"] for r in conf_recs}) == 0
    (MAN_DIR / "coco_unseen_dev200.json").write_text(json.dumps(dev_recs, ensure_ascii=False, indent=2))
    (MAN_DIR / "coco_unseen_confirm_holdout200.json").write_text(json.dumps(conf_recs, ensure_ascii=False, indent=2))
    return {
        "dataset": "COCO-val2017-uncontaminated",
        "historically_excluded_count": len(contaminated),
        "dev_count": len(dev_recs),
        "confirm_holdout_count": len(conf_recs),
        "final_id_intersection": 0,
        "final_file_sha256_intersection": 0,
    }


def prefetch_hf_models() -> None:
    for repo in ["deepset/tinyroberta-squad2"]:
        safe_dir = WT_ROOT / "runtime" / "hf_models" / repo.replace("/", "__")
        safe_dir.mkdir(parents=True, exist_ok=True)
        for fn in [
            "config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
            "merges.txt", "special_tokens_map.json", "model.safetensors",
        ]:
            dest = safe_dir / fn
            if dest.exists() and dest.stat().st_size > 20:
                continue
            tmp = dest.with_suffix(dest.suffix + ".part")
            rc = subprocess.call(
                ["curl", "--noproxy", "*", "-f", "-sS", "-L", "--max-time", "300", "-C", "-", "-o", str(tmp), f"https://hf-mirror.com/{repo}/resolve/main/{fn}"]
            )
            if rc == 0 and tmp.exists() and tmp.stat().st_size > 20:
                tmp.replace(dest)
            else:
                tmp.unlink(missing_ok=True)
        assert (safe_dir / "model.safetensors").exists(), f"Missing model.safetensors in {safe_dir}"
        print(f"[MODEL-OK] {repo} -> {[p.name for p in sorted(safe_dir.iterdir())]}", flush=True)


def main() -> None:
    prefetch_hf_models()
    report = {
        "two_wiki_multihop": prepare_2wikimultihop(),
        "cord_v2": prepare_cord_v2(),
        "davis2017_annotated": prepare_davis2017_annotated(),
        "coco_unseen": prepare_uncontaminated_coco_val(),
    }
    out_p = MAN_DIR / "R1_split_verification_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("=== ALL SPLITS VERIFIED ZERO-INTERSECTION ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
