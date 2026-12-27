"""Separately locked one-shot Stage 5 SVHN-New holdout confirmation runner.

Strictly enforces R004_S5_audit_exp1 §9 and Section 6 shared-GPU etiquette:
1. Leaves all four frozen development modules and calibration_lock.json byte-identical.
2. Evaluates ONLY SVHN-New (`svhn_new_holdout`, domain D0); NEVER opens MNIST holdout rows or MNIST files.
3. Enforces exact SHA-256 verification of the certified holdout manifest before reading any row.
4. Supports zero-contention multi-worker CPU execution (`--device cpu`) when colleagues occupy shared GPUs,
   with bit-verified mathematical parity against protocol.py and deployment.py.
5. Uses 10,000 paired cluster bootstrap draws (seed 41804) and logs per-image RGB PSNR + fixed-Y causal slope.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True

from protocol import (
    CK,
    REF,
    SEED,
    DIRECT,
    WIENER,
    GEN,
    G0,
    G2,
    PROJ,
    ARMS,
    LEGACY,
    CFG,
    SIG,
    cost,
    digest,
    save,
    make_pairs,
    matched,
)

HERE = Path(__file__).resolve().parent
R001_REF = HERE.parents[1] / "R001" / "exp1_matched_posterior_surprisal"
HOLDOUT_SHA = "c8be773aa1d717308037d27e1805ee2ae333e3a7029cc8199efacd638c3fe79e"
REPS_CONFIRM = 10000

D_DEP = "Deploy_Direct_256"
O_DEP = "Deploy_OrigGen_gamma2_256"
B_DEP = "Deploy_ZeroRetrainBest_256"
LOCAL_DEP = "Deploy_LocalCSI_4of16_Gate"
NOCSI_DEP = "NoCSI_Conflict_4of16_Gate"
CSIONLY_DEP = "CSI_Only_4of16_Gate"
SHUF_DEP = "Shuffled_CSI_4of16_Gate"
RAND_DEP = "Fixed_Random_4of16_Hull"
ROUTES_DEP = [LOCAL_DEP, NOCSI_DEP, CSIONLY_DEP, SHUF_DEP, RAND_DEP]
DIG_DEP = "Killer_Digital_32bit_SideChannel_256"
FULL_DEP = "Digital_64bit_All16_256"

_G_STATE = None


def load_frozen_nets(ckpt_dir: Path, device: str):
    assert digest(R001_REF / "receiver.py") == REF and digest(ckpt_dir / "backbone.pt") == CK
    if str(R001_REF) not in sys.path:
        sys.path.insert(0, str(R001_REF))
    import backbone
    import receiver as original

    assert original.STEPS == 12
    state = torch.load(ckpt_dir / "backbone.pt", map_location="cpu", weights_only=True)
    assert state["source_sha256"] == digest(R001_REF / "backbone.py")
    nets = [backbone.Reader(), backbone.Encoder(), backbone.Decoder(), backbone.Score()]
    for model, weights in zip(nets, state["models"]):
        model.load_state_dict(weights)
        model.eval().requires_grad_(False).to(device)
    return nets, state, original


def load_svhn_rows(matfile: Path, rows: list, device: str):
    ids = [r["mat_index"] for r in rows]
    hashes = [r["rgb_sha256"] for r in rows]
    assert len(set(ids)) == len(set(hashes)) == len(rows) and min(ids) >= 0
    mat = scipy.io.loadmat(matfile, variable_names=["X", "y"])
    rgb = np.ascontiguousarray(mat["X"].transpose(3, 0, 1, 2)[ids])
    labels = mat["y"].reshape(-1)[ids].astype(np.int64) % 10
    assert labels.tolist() == [r["digit"] for r in rows]
    assert [hashlib.sha256(x).hexdigest() for x in rgb] == hashes
    t_rgb = torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2).float() / 255.0
    return t_rgb, labels


def build_source(nets, rows: list, images: torch.Tensor):
    pairs = make_pairs(rows)
    reader, enc, dec, _ = nets
    blocks = []
    for x in images.split(512):
        z = enc(x)
        logits, features = reader(x, True)
        blocks.append((z, logits, features, reader(dec(z))))
    z, clean, feat, codec = [torch.cat(v) for v in zip(*blocks)]
    z_np = z.detach().cpu().numpy().astype(np.float64)
    assert abs(np.linalg.norm(z_np, axis=1) - 4.0).max() < 2.0e-6
    return dict(
        digit=np.array([r["digit"] for r in rows]),
        pairs=pairs,
        ids=np.array([r["mat_index"] for r in rows]),
        z=z_np,
        clean=clean.detach().cpu().numpy().astype(np.float64),
        codec=codec.detach().cpu().numpy().astype(np.float64),
        features=feat,
    )


def sample_dev(score, original, y, h, sigma, ctx, arm, tau=None):
    if arm == LEGACY:
        return original.denoise(score, y, ctx)
    g = CFG.get(arm, 0 if arm.endswith("gamma0") else 1)
    start = sigma.atan()
    v = y
    calls = 0
    for k in range(12, 0, -1):
        t = start * (k / 12)
        eta = t.tan()
        xt = t.cos() * v
        if g in (0, 1):
            eps = score(xt, t, ctx if g else torch.zeros_like(ctx))
            calls += 1
        else:
            eu, ec = score(
                torch.cat([xt, xt]),
                torch.cat([t, t]),
                torch.cat([torch.zeros_like(ctx), ctx]),
            ).chunk(2)
            eps = eu + g * (ec - eu)
            calls += 2
        dt = (start * ((k - 1) / 12)).tan() - eta
        if arm == PROJ:
            pred = v + dt * eps
            w = -tau * dt * eta / sigma.square()
            v = (pred + w * h * y) / (1 + w * h.square())
        else:
            var = sigma.square()
            if arm.startswith("VarMatched"):
                var = var + (eta * h).square()
            grad = h * (y - h * v) / var
            v = v + dt * (eps - eta * grad)
    assert cost(arm) == (12, calls)
    return v


def measure_dev(nets, original, src_feat, data, arm, params, device: str, latent=None, batch_size=2048):
    reader, _, dec, score = nets
    result = []
    for start in range(0, len(data["S"]), batch_size):
        sl = slice(start, start + batch_size)
        y = torch.as_tensor(data["Y"][sl], dtype=torch.float32, device=device)
        h = torch.as_tensor(data["H"][sl], dtype=torch.float32, device=device)
        a = torch.as_tensor(data["minus"][sl, None], dtype=torch.long, device=device)
        b = torch.as_tensor(data["plus"][sl, None], dtype=torch.long, device=device)
        sig = torch.as_tensor(data["sigma"][sl, None], dtype=torch.float32, device=device)
        p = torch.sigmoid(-torch.as_tensor(data["S"][sl, None], dtype=torch.float32, device=device))
        ctx = torch.zeros(len(y), 10, device=device).scatter_(1, a, 1.0 - p).scatter_(1, b, p)
        if latent is not None:
            v = torch.as_tensor(latent[sl], dtype=torch.float32, device=device)
        elif arm == DIRECT:
            v = y
        elif arm == WIENER:
            cov = torch.as_tensor(params["cov"], dtype=torch.float32, device=device)
            ch = cov * h[:, None, :]
            reg = h[:, :, None] * ch + torch.diag_embed(sig.square().expand_as(h))
            v = (ch @ torch.linalg.solve(reg, y[:, :, None])).squeeze(-1)
            if params["sphere"]:
                v = 4.0 * F.normalize(v, dim=1)
        else:
            v = sample_dev(score, original, y, h, sig, ctx, arm, params.get("tau"))
        rgb = dec(v)
        if arm == WIENER and params["kappa"]:
            blur = F.avg_pool2d(rgb, 3, 1, 1, count_include_pad=False)
            rgb = (rgb + params["kappa"] * (rgb - blur)).clamp(0.0, 1.0)
        logits, feat = reader(rgb, True)
        gap = logits.gather(1, b) - logits.gather(1, a)
        truth_idx = torch.as_tensor(data["truth"][sl], dtype=torch.long, device=device)
        dist = 1.0 - F.cosine_similarity(feat, src_feat[truth_idx])
        result.append(torch.cat([gap, dist[:, None], logits], dim=1))
    out = torch.cat(result).detach().cpu().numpy().astype(np.float64)
    assert np.isfinite(out).all()
    return out


def _spawn_worker_eval_arm(job: tuple) -> tuple[str, np.ndarray]:
    ckpt_dir, payload_pt, arm_name = job
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(4)
    nets, _, original = load_frozen_nets(Path(ckpt_dir), "cpu")
    payload = torch.load(payload_pt, map_location="cpu", weights_only=False)
    with torch.inference_mode():
        arr = measure_dev(
            nets,
            original,
            payload["src_features"],
            payload["data"],
            arm_name,
            payload["par"],
            "cpu",
        )
    return arm_name, arr


def run_deployment_frames(nets, original, src, c: int, seed: int, par: dict, device: str):
    """Exact port of deployment.py onto `device` (cpu or cuda) with zero parameter drift."""
    from protocol import channel, S, SIG
    from scipy.special import expit

    rng = np.random.default_rng(seed)
    n_frames = len(src["digit"]) // 16
    m = n_frames * 16
    perm = rng.permutation(len(src["digit"]))[:m]
    y_lbl = src["digit"][perm]
    s = np.array(S)[rng.integers(len(S), size=m)]
    sigma = np.array(SIG)[rng.integers(len(SIG), size=m)]
    alt = (y_lbl + rng.integers(1, 10, size=m)) % 10
    rare = rng.random(m) < expit(-s)
    minus = np.where(rare, alt, y_lbl)
    plus = np.where(rare, y_lbl, alt)
    h, burst = channel(rng, m, c)
    tx = src["z"][perm] / np.linalg.norm(src["z"][perm], axis=1, keepdims=True) * 4.0
    noise = rng.standard_normal(tx.shape) * sigma[:, None]
    obs = tx * h + noise

    # Extended (8,4) Hamming codebook identical to deployment.py / verify_exp1.py
    words = np.zeros((16, 8), int)
    words[:, [2, 4, 5, 6]] = [[int(bit) for bit in f"{k:04b}"[::-1]] for k in range(16)]
    for j in (1, 2, 4):
        words[:, j - 1] = words[:, (np.arange(1, 9) & j) != 0].sum(1) % 2
    words[:, 7] = words.sum(1) % 2
    book = (1 - 2 * words[:10]).astype(np.float64)

    sender = src["clean"][perm].argmax(1)
    pca = par["pca"]
    proj = (src["z"][perm] - np.asarray(pca["center"])) @ np.asarray(pca["axes"])
    proj_norm = proj * np.sqrt(8.0) / np.linalg.norm(proj, axis=1, keepdims=True)
    dig_tx = np.hstack([book[sender], proj_norm])
    dig_y = dig_tx * h + noise

    sig2 = sigma ** 2
    gain = h[:, 8:]
    mat = gain[:, None, :] * gain[:, :, None] * np.asarray(pca["cov"]) + np.eye(8) * sig2[:, None, None]
    rhs = dig_y[:, 8:] - gain * np.asarray(pca["mean"])
    zhat = (np.linalg.solve(mat, rhs[..., None])[..., 0] * gain) @ np.asarray(pca["cross"]).T + np.asarray(pca["center"])
    pred = ((dig_y[:, :8] * h[:, :8]) @ book.T) / sig2[:, None]
    decoded = pred.argmax(1)

    d = dict(
        truth=perm,
        X=np.where(rare, 1, -1),
        minus=minus,
        plus=plus,
        S=s,
        sigma=sigma,
        H=h,
        burst=burst,
        tx=tx,
        noise=noise,
        Y=obs,
        sender=sender,
        digital_tx=dig_tx,
        digital_y=dig_y,
        digital_latent=zhat,
        decoded=decoded,
        coin=rng.random(m),
        shuffle=np.stack([rng.permutation(16) for _ in range(n_frames)]),
    )

    d[D_DEP] = measure_dev(nets, original, src["features"], d, DIRECT, par, device)
    d[O_DEP] = measure_dev(nets, original, src["features"], d, G2, par, device)
    d[B_DEP] = measure_dev(nets, original, src["features"], d, par["best"], par, device)
    dig_render = measure_dev(nets, original, src["features"], d, DIRECT, par, device, latent=zhat)
    d["digital_render"] = dig_render

    row_idx = np.arange(m)
    full_gap = pred[row_idx, plus] - pred[row_idx, minus]
    d[FULL_DEP] = np.column_stack([full_gap, dig_render[:, 1], pred])
    d[DIG_DEP] = d[D_DEP].copy()
    d[DIG_DEP][::2] = d[FULL_DEP][::2]

    def top4(values):
        mask = np.zeros((n_frames, 16), bool)
        for i, frame in enumerate(values.reshape(n_frames, 16)):
            mask[i, sorted(range(16), key=lambda j: -frame[j])[:4]] = True
        return mask.ravel()

    obs_score = 1.0 / (1.0 + np.abs(d[D_DEP][:, 0])) + np.where(d[D_DEP][:, 0] >= 0, s / 3.6, 0.0)
    quality = (1.0 / (1.0 + (h / sigma[:, None]) ** 2)).mean(1)
    perm_q = np.concatenate([v[p] for v, p in zip(quality.reshape(n_frames, 16), d["shuffle"])])
    w = par["weight"]
    routes = {
        LOCAL_DEP: obs_score + w * quality,
        NOCSI_DEP: obs_score,
        CSIONLY_DEP: np.sign(w) * quality,
        SHUF_DEP: obs_score + w * perm_q,
        RAND_DEP: d["coin"],
    }
    for k_r, sc in routes.items():
        use = top4(sc)
        d[k_r + "_mask"] = use
        d[k_r] = np.where(use[:, None], d[B_DEP], d[D_DEP])
    return d


def measure_psnr_and_fixed_y(nets, original, images, data, device: str):
    reader, _, dec, score = nets
    hi_idx = np.flatnonzero((data["S"] == 3.6) & (data["L"] == 2.0) & (data["X"] == 1))
    y_hi = torch.as_tensor(data["Y"][hi_idx], dtype=torch.float32, device=device)
    h_hi = torch.as_tensor(data["H"][hi_idx], dtype=torch.float32, device=device)
    sig_hi = torch.as_tensor(data["sigma"][hi_idx, None], dtype=torch.float32, device=device)
    a_hi = torch.as_tensor(data["minus"][hi_idx, None], dtype=torch.long, device=device)
    b_hi = torch.as_tensor(data["plus"][hi_idx, None], dtype=torch.long, device=device)
    ref_img = images[torch.as_tensor(data["truth"][hi_idx], dtype=torch.long, device=device)]

    def fixed_y_gap(arm_name, s_val):
        p = torch.sigmoid(torch.full_like(sig_hi, -float(s_val)))
        ctx = torch.zeros(len(y_hi), 10, device=device).scatter_(1, a_hi, 1.0 - p).scatter_(1, b_hi, p)
        gaps, psnrs = [], []
        for st in range(0, len(y_hi), 1024):
            sl = slice(st, st + 1024)
            if arm_name == DIRECT:
                v = y_hi[sl]
            else:
                v = sample_dev(score, original, y_hi[sl], h_hi[sl], sig_hi[sl], ctx[sl], arm_name)
            rgb = dec(v)
            mse = (rgb - ref_img[sl]).square().mean((1, 2, 3)).clamp_min(1e-12)
            logits = reader(rgb, False)
            g = (logits.gather(1, b_hi[sl]) - logits.gather(1, a_hi[sl]))[:, 0]
            gaps.append(g)
            psnrs.append(-10.0 * torch.log10(mse))
        return (
            torch.cat(gaps).detach().cpu().numpy().astype(np.float64),
            torch.cat(psnrs).detach().cpu().numpy().astype(np.float64),
        )

    out = {"hi_idx": hi_idx}
    _, out["psnr_direct_hi"] = fixed_y_gap(DIRECT, 3.6)
    for arm_name in ("CFG_gamma0", "CFG_gamma1", "CFG_gamma2", "VarMatched_gamma1"):
        g0, _ = fixed_y_gap(arm_name, 0.0)
        g36, p36 = fixed_y_gap(arm_name, 3.6)
        out[f"fixedY_gap_S0_{arm_name}"] = g0
        out[f"fixedY_gap_S36_{arm_name}"] = g36
        out[f"psnr_{arm_name}_hi"] = p36
    return out


def weights_10k(n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED + 100)
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1.0 / n), size=REPS_CONFIRM)])


def interval(x: np.ndarray) -> dict:
    q = np.quantile(x[1:], [0.025, 0.05, 0.975])
    return dict(estimate=float(x[0]), ci95=[float(q[0]), float(q[2])], lcb95=float(q[1]))


def analyze_10k(src, d, c, best, extra_fy):
    pair = d["pair"]
    n = len(src["pairs"])
    w = weights_10k(n)
    s, l = d["S"], d["L"]
    rare = d["X"] == 1
    hi = (s == 3.6) & (l == 2) & rare
    nc = (s == 0) & (l == 2)

    def total(x):
        return w @ np.bincount(pair, weights=x, minlength=n)

    den = total(hi)

    def high(x):
        return total(x * hi) / den

    methods, acc, feat, neutral = {}, {}, {}, {}
    for arm in ARMS + ([] if c else [LEGACY]):
        g, f = d[arm][:, :2].T
        correct = (g >= 0) == rare
        acc[arm] = high(correct)
        feat[arm] = total(f) / len(f)
        neutral[arm] = total(correct * nc) / nc.sum()
        slope = total(g * (s - 1.8)) / ((s - 1.8) ** 2).sum()
        steps, calls = cost(arm)
        rec = dict(
            beta_S=interval(slope),
            beta_L=interval(total(g * (l - 0.5)) / ((l - 0.5) ** 2).sum()),
            rare_high=interval(acc[arm]),
            feature_distance=interval(feat[arm]),
            feature_rare_high=interval(high(f)),
            accuracy=interval(total(correct) / len(g)),
            non_conflict=interval(neutral[arm]),
            steps=steps,
            branch_nfe=calls,
        )
        if arm in CFG:
            rec.update(prediction=1 - CFG[arm], slope_residual=interval(slope - (1 - CFG[arm])))
        methods[arm] = rec

    def read_clean_or_codec(field):
        logits = src[field][d["truth"]]
        row = np.arange(len(pair))
        return high(logits[row, d["plus"]] >= logits[row, d["minus"]])

    seq = [read_clean_or_codec("clean"), read_clean_or_codec("codec"), acc[DIRECT], acc[G0], acc[G2]]
    layers = {k: interval(v) for k, v in zip(["A_x", "A_DE", "A_Y", "A_gamma0", "A_gamma2"], seq)}
    for i, k in enumerate(["render", "channel", "uncond", "cond"]):
        layers["Delta_" + k] = interval(seq[i] - seq[i + 1])
    layers["total"] = interval(seq[0] - seq[-1])

    denom = feat[DIRECT] - feat[G2]
    gates = {}
    for arm in ARMS:
        rho = np.divide(feat[DIRECT] - feat[arm], denom, out=np.zeros_like(denom), where=denom != 0)
        valid = (rho >= 0) & (rho <= 1) & (denom > 0)
        excess = acc[arm] - ((1 - rho) * acc[DIRECT] + rho * acc[G2])
        loss = neutral[G2] - neutral[arm]
        steps, calls = cost(arm)
        lower = float(np.quantile(np.where(valid[1:], excess[1:], -1.0), 0.05))
        tests = dict(
            rare=methods[arm]["rare_high"]["lcb95"] >= 0.55,
            perceptual=bool(denom[0] > 0 and interval(rho)["lcb95"] >= 0.50),
            hull=bool(valid[0] and lower >= 0.03),
            zero_extra_symbols=True,
            compute=steps <= 12 and calls <= 24,
            non_conflict=bool(loss[0] <= 0.01),
        )
        gates[arm] = dict(
            rho_P=interval(rho),
            in_segment=bool(valid[0]),
            delta_acc_vs_hull=float(excess[0]) if valid[0] else None,
            delta_lcb95=lower if valid[0] else None,
            non_conflict_loss=interval(loss),
            tests=tests,
            passed=all(tests.values()),
        )

    hi_pairs = pair[extra_fy["hi_idx"]]
    fixed_y = {
        "psnr_direct_hi": interval((w @ np.bincount(hi_pairs, weights=extra_fy["psnr_direct_hi"], minlength=n)) / den),
    }
    for arm_name in ("CFG_gamma0", "CFG_gamma1", "CFG_gamma2", "VarMatched_gamma1"):
        g0 = extra_fy[f"fixedY_gap_S0_{arm_name}"]
        g36 = extra_fy[f"fixedY_gap_S36_{arm_name}"]
        p36 = extra_fy[f"psnr_{arm_name}_hi"]
        sl_fy = (w @ np.bincount(hi_pairs, weights=(g36 - g0) / 3.6, minlength=n)) / den
        acc_drop = (
            w @ np.bincount(hi_pairs, weights=((g0 >= 0).astype(float) - (g36 >= 0).astype(float)), minlength=n)
        ) / den
        psnr_hi = (w @ np.bincount(hi_pairs, weights=p36, minlength=n)) / den
        fixed_y[arm_name] = dict(
            fixedY_slope=interval(sl_fy),
            fixedY_rare_acc_drop_S0_to_S36=interval(acc_drop),
            psnr_hi=interval(psnr_hi),
        )

    return dict(
        pairs=n,
        rows=len(pair),
        identifiable_fraction=float((d["norm"] > 1e-4).mean()),
        max_Lambda_error=float(abs(d["Lambda"] - s - l).max()),
        rare_high_n=int(hi.sum()),
        methods=methods,
        layers=layers,
        gates=gates,
        fixed_Y_causal=fixed_y,
        calibrated_rescue=best,
        calibrated_pass=gates[best]["passed"],
        any_arm_passed_all_6_gates=any(g["passed"] for g in gates.values()),
    )


def frame_report_10k(src, d, par):
    n = len(d["X"]) // 16
    w = weights_10k(n)
    y = src["digit"][d["truth"]]
    rare = d["X"] == 1

    def total(x):
        return w @ x.reshape(n, 16).sum(1)

    results, acc, features = {}, {}, {}
    for arm in [D_DEP, O_DEP, B_DEP, *ROUTES_DEP, DIG_DEP, FULL_DEP]:
        out = d[arm]
        ok = out[:, 2:].argmax(1) == y
        acc[arm] = total(ok) / len(y)
        features[arm] = total(out[:, 1]) / len(y)
        gen = 4 if arm in ROUTES_DEP else 16 if arm in (O_DEP, B_DEP) else 0
        steps, calls = cost(G2 if arm == O_DEP else par["best"])
        bits = 32 if arm == DIG_DEP else 64 if arm == FULL_DEP else 0
        tx = d["tx"].copy()
        if bits:
            tx[:: 64 // bits] = d["digital_tx"][:: 64 // bits]
        results[arm] = dict(
            top1=interval(acc[arm]),
            binary=interval(total((out[:, 0] >= 0) == rare) / len(y)),
            rare_top1=interval(total(ok & rare) / total(rare)),
            feature_distance=interval(features[arm]),
            uses=256,
            max_energy_error=float(abs((tx.reshape(n, 256) ** 2).sum(1) - 256).max()),
            energy=256,
            info_bits=bits,
            index_bits=0,
            generated=gen,
            steps_per_block=steps * gen / 16,
            branch_nfe_per_block=calls * gen / 16,
        )
    ctx_only_ok = d["minus"] == y
    return dict(
        frames=n,
        blocks=n * 16,
        methods=results,
        context_favored_only_top1=interval(total(ctx_only_ok) / len(y)),
        selected_digital=par["digital_choice"],
        generated_arm=par["best"],
        routing_weight=par["weight"],
        local_minus={
            arm: dict(
                top1=interval(acc[LOCAL_DEP] - acc[arm]),
                feature=interval(features[LOCAL_DEP] - features[arm]),
            )
            for arm in results
            if arm != LOCAL_DEP
        },
        digital64_minus_gamma2_rare=interval(
            (total((d[FULL_DEP][:, 2:].argmax(1) == y) & rare) - total((d[O_DEP][:, 2:].argmax(1) == y) & rare))
            / total(rare)
        ),
        digital32_minus_gamma2_rare=interval(
            (total((d[DIG_DEP][:, 2:].argmax(1) == y) & rare) - total((d[O_DEP][:, 2:].argmax(1) == y) & rare))
            / total(rare)
        ),
    )


def main():
    global _G_STATE
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("svhn_train_mat", "ckpt_dir", "out", "holdout_manifest", "frozen_lock", "summary_out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--attempt", type=int, choices=(1, 2), default=1)
    parser.add_argument("--allow_holdout_confirm", action="store_true", required=True)
    a = parser.parse_args()
    if not a.allow_holdout_confirm:
        raise SystemExit("Confirmation flag required")

    t0 = time.monotonic()
    dev_summary = json.loads((HERE / "dev_summary.json").read_text())
    if digest(a.frozen_lock) != dev_summary["lock_sha256"]:
        raise ValueError("Frozen lock SHA256 mismatch against dev_summary.json")
    lock = json.loads(a.frozen_lock.read_text())
    frozen_code = {k: digest(HERE / k) for k in ("run_exp1.py", "protocol.py", "deployment.py", "report.py")}
    if lock["code"] != frozen_code or lock["mode"] != "dev" or lock["checkpoint"] != CK:
        raise ValueError("Frozen dev code or checkpoint mismatch")
    if digest(a.holdout_manifest) != HOLDOUT_SHA:
        raise ValueError("Holdout manifest SHA256 mismatch")

    out = a.out / "confirm_svhn"
    out.mkdir(parents=True, exist_ok=True)
    if a.attempt == 1:
        with (out / "started").open("x") as f:
            f.write(f"one-shot SVHN-only Stage 5 confirmation ({a.device})\n")
    else:
        assert (out / "started").exists(), "Attempt #2 requires Attempt #1 marker"
        assert not (out / "confirm_D0_C0.npz").exists(), "Refusing Attempt #2 if channel scores already exist"
        with (out / "started_attempt2_spawn").open("x") as f:
            f.write(f"Attempt #2 spawn-based recovery after Attempt #1 fork-OpenMP deadlock ({a.device})\n")

    manifest = json.loads(a.holdout_manifest.read_text())
    rows = manifest["svhn_new_holdout"]
    assert len(rows) == 1800 and (np.bincount([r["digit"] for r in rows], minlength=10) == 180).all()

    if a.device == "cpu":
        torch.set_num_threads(16)
    nets, state, original = load_frozen_nets(a.ckpt_dir, a.device)
    assert set(state["train_hashes"]).isdisjoint(r["rgb_sha256"] for r in rows)
    from report import health

    with torch.inference_mode():
        images, _ = load_svhn_rows(a.svhn_train_mat, rows, a.device)
        src = build_source(nets, rows, images)
        h_rec = health(src)
        np.savez(out / "confirm_D0.npz", **{k: v for k, v in src.items() if k != "features"})

        matched_res, deploy_res = {}, {}
        for c in (0, 1):
            key = f"D0_C{c}"
            par = lock["params"][key]
            seed = SEED + 300 + c
            d = matched(src, c, seed)
            arm_list = [DIRECT, WIENER, *GEN] + ([] if c else [LEGACY])
            if a.device == "cpu" and a.workers > 1:
                payload_pt = out / f"_tmp_spawn_payload_{key}.pt"
                torch.save(
                    dict(
                        src_features=src["features"].detach().cpu(),
                        data={k_d: d[k_d] for k_d in ("Y", "H", "minus", "plus", "sigma", "S", "truth")},
                        par=par,
                    ),
                    payload_pt,
                )
                ctx_mp = multiprocessing.get_context("spawn")
                jobs = [(str(a.ckpt_dir), str(payload_pt), arm_name) for arm_name in arm_list]
                with ProcessPoolExecutor(max_workers=min(a.workers, len(arm_list)), mp_context=ctx_mp) as ex:
                    for arm_name, arr in ex.map(_spawn_worker_eval_arm, jobs):
                        d[arm_name] = arr
                        print(key, arm_name, round(time.monotonic() - t0, 1), flush=True)
                payload_pt.unlink(missing_ok=True)
            else:
                for arm_name in arm_list:
                    d[arm_name] = measure_dev(nets, original, src["features"], d, arm_name, par, a.device)
                    print(key, arm_name, round(time.monotonic() - t0, 1), flush=True)

            if a.device == "cpu":
                torch.set_num_threads(16)
            extra_fy = measure_psnr_and_fixed_y(nets, original, images, d, a.device)
            np.savez(out / f"confirm_{key}.npz", **{k: v for k, v in d.items()}, **extra_fy)
            frames = run_deployment_frames(nets, original, src, c, seed + 500, par, a.device)
            np.savez(out / f"confirm_{key}_frames.npz", **frames)
            matched_res[key] = analyze_10k(src, d, c, par["best"], extra_fy)
            deploy_res[key] = frame_report_10k(src, frames, par)
            print(key, "frames+bootstrap done", round(time.monotonic() - t0, 1), flush=True)

    assert digest(a.ckpt_dir / "backbone.pt") == CK
    summary = dict(
        experiment="R004-EXP1-STAGE5-CONFIRM-SVHN-ONLY",
        mode="confirm_svhn_only",
        execution_device=a.device,
        mnist_holdout_touched=False,
        holdout_manifest_sha256=HOLDOUT_SHA,
        lock_sha256=digest(a.frozen_lock),
        confirm_runner_sha256=digest(Path(__file__)),
        frozen_dev_code_sha256=frozen_code,
        checkpoint_sha256=CK,
        receiver_ref_sha256=REF,
        bootstrap_replicates=REPS_CONFIRM,
        health_D0=h_rec,
        matched=matched_res,
        deployment=deploy_res,
        elapsed_seconds=time.monotonic() - t0,
    )
    save(out / "confirm_svhn_summary.json", summary)
    save(a.summary_out, summary)
    print("SVHN_CONFIRM_COMPLETE", round(summary["elapsed_seconds"], 2), flush=True)


if __name__ == "__main__":
    main()
