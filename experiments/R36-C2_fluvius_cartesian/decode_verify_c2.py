#!/usr/bin/env python3
"""Independent Separate-Process Decoder Verification for R36-C2 — BINDING G3, G06.

Receives ONLY:
- Serialized 19-byte frames + public calendar (start_hod, start_dow) + codec name (NO source array x!)
- Frozen TRAIN_FIT model JSON (globally shared decoder parameters)
Decodes every frame independently and writes exact SHA-256 digest of all decoded rankings for parity check.
"""
import argparse
import hashlib
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codecs_c2 as cc


def decode_one(codec_name: str, frame: bytes, start_hod: int, start_dow: int, model: dict, block_seed: int) -> np.ndarray:
    if codec_name == "PRIOR-0BIT":
        assert len(frame) == 0
        cal_w = np.array(model["cal_weights"], dtype=np.float64)
        scores = np.array(
            [cal_w[(start_hod + u) % 24] + cal_w[24 + (start_dow + (start_hod + u) // 24) % 7] for u in range(cc.N)],
            dtype=np.float64,
        )
        return cc.order_to_rank(np.lexsort((np.arange(cc.N), -scores)))

    block_idx, payload = cc.unpack_frame(frame)
    cal_w = np.array(model["cal_weights"], dtype=np.float64)
    cal_scores = np.array(
        [cal_w[(start_hod + u) % 24] + cal_w[24 + (start_dow + (start_hod + u) // 24) % 7] for u in range(cc.N)],
        dtype=np.float64,
    )

    if codec_name == "CT-UNIF-OPPPRE":
        rt, lf, rg, pa, dp, ss, ls, rs = cc.decode_ct_exact(payload, cc.N)
        coin = int(block_seed & 1)
        return cc.decode_ct_opppre(rt, lf, rg, coin)

    if codec_name == "CT-UNIF-RANDLE":
        rt, lf, rg, pa, dp, ss, ls, rs = cc.decode_ct_exact(payload, cc.N)
        rng = np.random.default_rng(block_seed)
        return cc.decode_ct_randle(rt, lf, rg, ss, rng)

    if codec_name == "CT-COND":
        rt, lf, rg, pa, dp, ss, ls, rs = cc.decode_ct_exact(payload, cc.N)
        feats = cc.tree_features(cc.N, lf, rg, pa, dp, ss, start_hod, start_dow)
        w = np.array(model["ct_cond_weights"], dtype=np.float64)
        scores = feats @ w
        adj = cc.ct_to_adj(rt, lf, rg, cc.N)
        return cc.decode_dag_with_scores(cc.N, adj, scores)

    if codec_name == "CT-ADAPT":
        cumw = model["ct_adapt_cumw"]
        scale = int(model["ct_adapt_scale"])
        (rt, lf, rg, pa, dp, ss, ls, rs), rem, r_T = cc.ct_adapt_decode_interval(payload, cumw, scale, cc.PAYLOAD_SPACE, cc.N)
        k_bits = int(r_T.bit_length() - 1)
        feats = cc.tree_features(cc.N, lf, rg, pa, dp, ss, start_hod, start_dow)
        w = np.array(model["ct_cond_weights"], dtype=np.float64)
        scores = feats @ w
        base_adj = cc.ct_to_adj(rt, lf, rg, cc.N)
        if k_bits > 0:
            _, final_adj = cc.select_and_apply_refinements(cc.N, base_adj, scores, k_bits, refine_bits_int=rem)
        else:
            final_adj = base_adj
        return cc.decode_dag_with_scores(cc.N, final_adj, scores)

    if codec_name.startswith("CT-PRUNE"):
        # Format: CT-PRUNE5-24, CT-PRUNE4-20, CT-PRUNE3-15, CT-PRUNE2-8
        stop_size = int(codec_name.split("-")[1].replace("PRUNE", ""))
        k_ref = cc.PRUNE_REFINE_BITS[stop_size]
        tree_code = payload >> k_ref
        ref_bits = payload & ((1 << k_ref) - 1)
        adj_base, nd, ns, ik = cc.decode_ct_pruned_tree(tree_code, stop_size, cc.N)
        scores = cc.pruned_tree_scores(cc.N, nd, ns, ik, start_hod, start_dow, cal_w)
        _, final_adj = cc.select_and_apply_refinements(cc.N, adj_base, scores, k_ref, refine_bits_int=ref_bits)
        return cc.decode_dag_with_scores(cc.N, final_adj, scores)

    if codec_name == "4BAND-16-24-CANON":
        orient = payload & 1
        code = payload >> 1
        lbls = cc.decode_bands_enumerative(code, (16, 16, 16, 24))
        return cc.decode_bands_to_rank(lbls, scores=None, reverse_within=bool(orient))

    if codec_name == "4BAND-16-24-TRAIN":
        orient = payload & 1
        code = payload >> 1
        lbls = cc.decode_bands_enumerative(code, (16, 16, 16, 24))
        s_eff = cal_scores if orient == 0 else -cal_scores
        return cc.decode_bands_to_rank(lbls, scores=s_eff)

    if codec_name == "4BAND-OPT-CANON":
        lbls = cc.decode_bands_enumerative(payload, (15, 17, 19, 21))
        return cc.decode_bands_to_rank(lbls, scores=None, reverse_within=False)

    if codec_name == "4BAND-OPT-TRAIN":
        lbls = cc.decode_bands_enumerative(payload, (15, 17, 19, 21))
        return cc.decode_bands_to_rank(lbls, scores=cal_scores)

    if codec_name == "TOPHEAVY-7BAND-CANON":
        lbls = cc.decode_bands_enumerative(payload, (1, 1, 2, 4, 12, 24, 28))
        return cc.decode_bands_to_rank(lbls, scores=None, reverse_within=False)

    if codec_name == "TOPHEAVY-7BAND-TRAIN":
        lbls = cc.decode_bands_enumerative(payload, (1, 1, 2, 4, 12, 24, 28))
        return cc.decode_bands_to_rank(lbls, scores=cal_scores)

    if codec_name == "REPLAY-SCALAR":
        mask = np.array(model["scalar_high_prec_mask"], dtype=bool)
        return cc.decode_replay_scalar(payload, mask)

    if codec_name == "REPLAY-DCT":
        mean_v = np.array(model["dct_mean"], dtype=np.float64)
        alloc = model["dct_bit_alloc"]
        lo = model["dct_lo"]
        hi = model["dct_hi"]
        return cc.decode_linear_basis(payload, mean_v, cc.DCT72, alloc, lo, hi)

    if codec_name == "REPLAY-PCA":
        mean_v = np.array(model["pca_mean"], dtype=np.float64)
        basis = np.array(model["pca_basis"], dtype=np.float64)
        alloc = model["pca_bit_alloc"]
        lo = model["pca_lo"]
        hi = model["pca_hi"]
        return cc.decode_linear_basis(payload, mean_v, basis, alloc, lo, hi)

    raise ValueError(f"Unknown codec: {codec_name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packets-json", required=True)
    ap.add_argument("--model-json", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    with open(args.model_json, "r") as f:
        model = json.load(f)
    with open(args.packets_json, "r") as f:
        packets = json.load(f)

    verified = 0
    mismatches = 0
    h = hashlib.sha256()
    for pkt in packets:
        cname = pkt["codec"]
        frame = bytes.fromhex(pkt["frame_hex"])
        rank = decode_one(cname, frame, int(pkt["start_hod"]), int(pkt["start_dow"]), model, int(pkt["block_seed"]))
        expected = pkt["expected_rank"]
        if rank.tolist() != expected:
            mismatches += 1
        verified += 1
        h.update(rank.tobytes())

    out = {
        "separate_process_pid": os.getpid(),
        "packets_verified": verified,
        "mismatches": mismatches,
        "decoded_ranks_sha256": h.hexdigest(),
        "status": "PASS" if mismatches == 0 else "FAIL",
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out))
    if mismatches != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
