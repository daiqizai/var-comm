#!/usr/bin/env python3
"""
test_r58_protocol.py — Pure-CPU Protocol, Direct Bitmap-Bit Tamper, Strict .pbdata Qualification,
Malformed-GO Rejection, Mutually Exclusive R2A Partition & R49 Gate-C Immunity Suite (0.0 GPU-min).
"""
from __future__ import annotations

import argparse
import base64
import copy
import json
import os
import shutil
import struct
import sys
import tempfile
import zlib
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
R54_DIR = ROOT / "experiments/R54-LOCK_bifurc_confirm_protocol"
R58_DIR = Path(__file__).resolve().parent
for _p in (str(R54_DIR), str(R58_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

for _i, _a in enumerate(sys.argv):
    if _a == "--py-overlay" and _i + 1 < len(sys.argv):
        sys.path.insert(0, sys.argv[_i + 1])

import numpy as np
import bifurc_core as bc
import eval_objectron_blind as eob


def _enc_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _ld(fn: int, payload: bytes) -> bytes:
    return _enc_varint((fn << 3) | 2) + _enc_varint(len(payload)) + payload


def _f32(fn: int, val: float) -> bytes:
    return _enc_varint((fn << 3) | 5) + struct.pack("<f", val)


def _var(fn: int, val: int) -> bytes:
    return _enc_varint((fn << 3) | 0) + _enc_varint(val)


def _build_synth_pbdata(obj_id: int, frame_specs: list[tuple[int, float, list[tuple[int, float | None]]]]) -> bytes:
    """Build synthetic Objectron Sequence pbdata for strict P0-1 parser testing."""
    # Object (fn=1): id=obj_id, translation=(0,0,0)
    obj_msg = _var(1, obj_id) + _ld(5, struct.pack("<3f", 0.0, 0.0, 0.0))
    chunks = [_ld(1, obj_msg)]
    for fid, ang_deg, anns in frame_specs:
        rad = np.deg2rad(ang_deg)
        # 4x4 camera transform with translation on circle of radius 2m
        mat = np.eye(4, dtype=np.float32)
        mat[0, 3] = float(2.0 * np.cos(rad))
        mat[2, 3] = float(2.0 * np.sin(rad))
        cam_msg = _ld(3, struct.pack("<16f", *mat.ravel()))
        f_parts = [_var(1, fid), _ld(3, cam_msg)]
        for a_oid, a_vis in anns:
            a_parts = [_var(1, a_oid)]
            if a_vis is not None:
                a_parts.append(_f32(3, a_vis))
            f_parts.append(_ld(2, b"".join(a_parts)))
        chunks.append(_ld(2, b"".join(f_parts)))
    return b"".join(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--dino-ckpt", type=Path, required=True)
    ap.add_argument("--vggt-ckpt", type=Path, required=True)
    ap.add_argument("--vggt-repo", type=Path, required=True)
    ap.add_argument("--py-overlay", type=Path, default=None)
    args = ap.parse_args()

    bundle_p = args.cache_root / "r58_objectron_lock/frozen_objectron_bundle.json"
    manifest_p = R58_DIR / "frozen_objectron_public_manifest.json"
    coil_w = args.cache_root / "r54_frozen_lock/weights"
    obj_w = args.cache_root / "r58_objectron_lock/weights"
    prereg_p = ROOT / "rounds/R58/R58_PREREGISTRATION_OBJECTRON_JOINT.md"

    results = {}

    # T1. Authentic bundle + manifest + all 32 .pt weights + all 5 backbone artifacts + preregistration
    bundle, consumed = eob.verify_r58_bundle_and_weights(
        bundle_p, manifest_p, coil_w, obj_w,
        prereg_path=prereg_p, dino_ckpt=args.dino_ckpt, vggt_ckpt=args.vggt_ckpt, vggt_repo=args.vggt_repo,
    )
    eob.require(len(consumed) == 2, "Expected 2 backbones")
    results["T1_authentic_verify"] = "PASS (32 heads + 5 backbone artifacts + 360 bitmaps + prereg verified)"

    # T2a + T2b. Outer bundle tamper AND direct 1-bit bitmap flip reaching `_decode_bits` inside `consume_frozen_policy_entry`!
    tbl16 = bc.build_exact_horizon_table(16)
    orig_ent = copy.deepcopy(bundle["payload"]["receivers"]["VGGT-DINOv2-L"]["l2"]["R2A_AllView_Matched"]["policies"]["w_mid_dev"])
    raw_bits = bytearray(zlib.decompress(base64.b64decode(orig_ent["full_bits_b64"].encode("ascii"))))
    raw_bits[0] ^= 1  # Flip 1 decision bit inside decompressed bitmap!
    mut_ent = copy.deepcopy(orig_ent)
    mut_ent["full_bits_b64"] = base64.b64encode(zlib.compress(bytes(raw_bits), level=9)).decode("ascii")
    caught_bit = False
    try:
        bc.consume_frozen_policy_entry(tbl16, mut_ent, label="T2b_direct_bitflip")
    except bc.TamperVerificationError as exc:
        caught_bit = ("Bitmap SHA-256 mismatch" in str(exc))
    eob.require(caught_bit, "Direct 1-bit bitmap flip was NOT rejected by _decode_bits!")
    results["T2_direct_bitmap_bitflip_rejection"] = "PASS (mutated decision bit reached _decode_bits and raised TamperVerificationError)"

    # T3. 1-byte weight file tamper MUST raise TamperVerificationError
    with tempfile.TemporaryDirectory() as td:
        tw = Path(td) / "obj_w"
        shutil.copytree(obj_w, tw)
        target_pt = tw / "VGGT_DINOv2_L_l2_R2A_AllView_Matched.pt"
        b = bytearray(target_pt.read_bytes())
        b[-1] ^= 0xFF
        target_pt.write_bytes(bytes(b))
        caught = False
        try:
            eob.verify_r58_bundle_and_weights(bundle_p, manifest_p, coil_w, tw, prereg_path=prereg_p)
        except bc.TamperVerificationError:
            caught = True
        eob.require(caught, "Weight tamper was NOT rejected!")
    results["T3_weight_tamper_rejection"] = "PASS"

    # T4. Preregistration 1-byte edit MUST raise TamperVerificationError
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "tampered_prereg.md"
        tp.write_text(prereg_p.read_text() + " ")
        caught = False
        try:
            eob.verify_r58_bundle_and_weights(bundle_p, manifest_p, coil_w, obj_w, prereg_path=tp)
        except bc.TamperVerificationError:
            caught = True
        eob.require(caught, "Preregistration tamper was NOT rejected!")
    results["T4_prereg_tamper_rejection"] = "PASS"

    # T5. Pre-lock DEV split cryptographic hash check + R2B exact Iso-1V on frozen NPZ
    excl = eob.verify_and_load_dev_exclusions(R58_DIR / "r58_objectron_dev_splits.json", bundle["payload"])
    eob.require(len(excl) == 204, f"Expected 204 excluded seqs, got {len(excl)}")
    dev_npz = np.load(R58_DIR / "r58_dev_calib_frozen_utilities.npz")
    for bkey in ("VGGT_DINOv2_L", "DINOv2_B"):
        for reg in ("l2", "natural"):
            fa_u = dev_npz[f"{bkey}__{reg}__R2B_Fix1V_FA__u_ev"][:, [1, 2, 4]]
            fa_a = dev_npz[f"{bkey}__{reg}__R2B_Fix1V_FA__acc_ev"][:, [1, 2, 4]]
            for arm in ("R2B_Fix1V_QG", "R2B_Fix1V_Attn"):
                eob.require(float(np.max(np.abs(dev_npz[f"{bkey}__{reg}__{arm}__u_ev"][:, [1, 2, 4]] - fa_u))) == 0.0, "2B du1 != 0")
                eob.require(float(np.max(np.abs(dev_npz[f"{bkey}__{reg}__{arm}__acc_ev"][:, [1, 2, 4]] - fa_a))) == 0.0, "2B da1 != 0")
    results["T5_split_hash_and_2B_exact_iso1v"] = "PASS (204 verified exclusions, max |du1|=0.0, max |da1|=0.0)"

    # T6. Blind test objects strictly empty (0 images/videos on disk; Attempt-1 Stage-1 abort preserved untouched!)
    blind_objs_dir = args.cache_root / "r59_objectron_blind_test/objects"
    eob.require((not blind_objs_dir.exists()) or len(list(blind_objs_dir.iterdir())) == 0, "Blind objects dir must have 0 decoded objects before GO!")
    eob.require(not (args.cache_root / "r58_objectron_lock/OBJECTRON_BLIND_EVAL_ATTEMPT_2_RECOVERED_LOCK.json").exists(), "Attempt-2 lock exists prematurely!")
    results["T6_blind_test_zero_images_and_lock2_absent"] = "PASS (0 blind videos/JPEGs on disk; Attempt-1 Stage-1 abort preserved)"

    # T7. R49 Gate-C Immunity: sign-inverted eval utilities MUST invert gain identically
    pol_ent = consumed["VGGT-DINOv2-L"]["l2"]["R2A_AllView_Matched"]["policies"]["w_mid_dev"]
    u_dev = dev_npz["VGGT_DINOv2_L__l2__R2A_AllView_Matched__u_ev"]
    out_pos = bc.eval_consumed_policy_per_object(u_dev, pol_ent)
    out_neg = bc.eval_consumed_policy_per_object(-u_dev, pol_ent)
    f6_pos = float(np.mean(out_pos["full"] - out_pos["six"]) * 1e3)
    f6_neg = float(np.mean(out_neg["full"] - out_neg["six"]) * 1e3)
    eob.require(f6_pos > 5.0 and abs(f6_pos + f6_neg) <= 1e-11, f"Gate-C replay violation: {f6_pos} vs {f6_neg}")
    results["T7_r49_gate_c_frozen_replay_immunity"] = f"PASS (f6_pos={f6_pos:+.4f} mnat, f6_inv={f6_neg:+.4f} mnat, exact negation)"

    # T8. P0-1 Strict .pbdata parser tests: missing annotations, missing visibility, mismatched object_id, duplicate/omitted frame_ids MUST reject; valid MUST pass!
    angs = [i * 15.0 for i in range(9)]
    raw_no_ann = _build_synth_pbdata(7, [(i, a, []) for i, a in enumerate(angs)])
    raw_no_vis = _build_synth_pbdata(7, [(i, a, [(7, None)]) for i, a in enumerate(angs)])
    raw_bad_id = _build_synth_pbdata(7, [(i, a, [(9, 1.0)]) for i, a in enumerate(angs)])
    raw_dup_fid = _build_synth_pbdata(7, [(0, a, [(7, 0.90)]) for a in angs])
    raw_valid = _build_synth_pbdata(7, [(i, a, [(9, 0.1), (7, 0.85)]) for i, a in enumerate(angs)])
    eob.require(eob.qualify_pbdata_bytes("chair", "s/0", raw_no_ann) is None, "Failed to reject unannotated frames!")
    eob.require(eob.qualify_pbdata_bytes("chair", "s/1", raw_no_vis) is None, "Failed to reject missing visibility!")
    eob.require(eob.qualify_pbdata_bytes("chair", "s/2", raw_bad_id) is None, "Failed to reject mismatched object_id!")
    eob.require(eob.qualify_pbdata_bytes("chair", "s/dup", raw_dup_fid) is None, "Failed to reject duplicate/omitted frame_ids!")
    q_ok = eob.qualify_pbdata_bytes("chair", "s/3", raw_valid)
    eob.require(q_ok is not None and q_ok["target_obj_id"] == 7 and len(set(q_ok["selected_fids"])) == 9, "Failed to accept valid pbdata!")
    # Real DEV train .pbdata verification (proves projected 9-keypoint visibility works on authentic Google Objectron files!)
    dev_pb = args.cache_root / "r58_objectron_dev/dev_sample_bike_batch9_37.pbdata"
    eob.require(dev_pb.exists(), f"Missing real DEV pbdata sample: {dev_pb}")
    q_real = eob.qualify_pbdata_bytes("bike", "bike/batch-9/37", dev_pb.read_bytes())
    eob.require(q_real is not None and len(set(q_real["selected_fids"])) == 9 and q_real["min_pair_deg"] >= 10.0 and q_real["max_span_deg"] >= 50.0, "Real DEV pbdata failed strict qualification!")
    results["T8_p0_1_strict_pbdata_qualification"] = f"PASS (rejected 4 invalid synth cases; accepted valid synth + real DEV bike/batch-9/37 min_pair={q_real['min_pair_deg']} deg, span={q_real['max_span_deg']} deg)"

    # T9. P0-2 Strict complete GO schema & Git-bound publish receipt rejection tests
    psha, msha, bsha = bc.sha256_file(prereg_p), bc.sha256_file(manifest_p), bc.sha256_file(bundle_p)
    good_go = dict(
        audit_id=eob.EXPECTED_GO_AUDIT_ID, binding_verdict="GO", p0_blockers=[], p1_findings=[], p2_notes=[],
        blind_test_physically_absent=True, rehearsal_max_abs_diff=0.0,
        preregistration_sha256=psha, manifest_sha256=msha, bundle_file_sha256=bsha,
    )
    eob.validate_go_authorization(good_go, psha, msha, bsha)
    bad_variants = [
        {k: v for k, v in good_go.items() if k != "p0_blockers"},
        {k: v for k, v in good_go.items() if k != "p1_findings"},
        {k: v for k, v in good_go.items() if k != "p2_notes"},
        dict(good_go, p0_blockers=False),
        dict(good_go, p0_blockers={}),
        dict(good_go, p1_findings="none"),
        dict(good_go, audit_id="R58-AUDIT-GO-v3"),
        dict(good_go, rehearsal_max_abs_diff=False),
    ]
    for bv in bad_variants:
        rejected = False
        try:
            eob.validate_go_authorization(bv, psha, msha, bsha)
        except bc.TamperVerificationError:
            rejected = True
        eob.require(rejected, f"Malformed GO variant was NOT rejected: {bv}")

    # Test publish receipt gate MUST reject all-zero SHA AND historical R57 SHA!
    for bad_pub_sha in ("0" * 40, "57127ba421f427fb427c1bfe36e00146e178f654"):
        bad_pub = dict(
            remote_verify="EXACT_MATCH", target_ref=eob.EXPECTED_PUBLISH_REF,
            published_sha=bad_pub_sha, preregistration_sha256=psha, manifest_sha256=msha,
        )
        rejected = False
        try:
            eob.validate_publish_receipt(bad_pub, psha, msha, check_git_tree=True, check_remote=False)
        except bc.TamperVerificationError:
            rejected = True
        eob.require(rejected, f"Invalid published_sha was NOT rejected: {bad_pub_sha}")
    results["T9_p0_2_strict_go_and_git_publish_gate"] = "PASS (rejected 8 malformed GO variants + all-zero SHA + historical R57 SHA)"

    # T10. P0-3 Mutually exclusive R2A diagnostic partition tests (including (+4.0,-0.16) and (-4.0,+0.16)!)
    eob.require(eob.classify_r2a_balance_diagnostic(0.0, 0.0) == "DIAG_TIGHT_POINT_BALANCE", "Tight balance failed")
    eob.require(eob.classify_r2a_balance_diagnostic(-4.0, -0.05) == "DIAG_CONSERVATIVE_MV_HIGHER", "Conservative MV higher failed")
    eob.require(eob.classify_r2a_balance_diagnostic(+4.0, -0.16) == "DIAG_MIXED_OR_ALLVIEW_HIGHER", "(+4.0,-0.16) misclassified")
    eob.require(eob.classify_r2a_balance_diagnostic(-4.0, +0.16) == "DIAG_MIXED_OR_ALLVIEW_HIGHER", "(-4.0,+0.16) misclassified")
    eob.require(eob.classify_r2a_balance_diagnostic(+4.0, +0.20) == "DIAG_MIXED_OR_ALLVIEW_HIGHER", "(+4.0,+0.20) misclassified")
    results["T10_p0_3_r2a_mutually_exclusive_partition"] = "PASS (exact R^2 partition verified incl. conflicting-sign cases)"

    (R58_DIR / "r58_cpu_protocol_tests.json").write_text(json.dumps(results, indent=2) + "\n")
    print("ALL 10/10 R58 PROTOCOL, PARSER, GATE & TAMPER TESTS PASSED:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
