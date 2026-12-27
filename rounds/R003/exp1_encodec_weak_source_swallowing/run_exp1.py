"""R003 EXP1. Only the certified development manifest is accepted."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import scipy
from scipy import signal
import soundfile as sf
import torch
import transformers
from transformers import EncodecModel

RATE, LENGTH, HOP = 24000, 48000, 320
SEED = 20261228
DEPTHS = (2, 4, 8)
DBS = (-6, -12, -18, -24)
DEV_SHA = "ea784b7f0c1d34917daa7b122e8bb06661162fb8a1cecb23dda0481f3acff70b"
COHORTS = {"Mini-LibriSpeech": 8, "AudioMNIST_48kHz": 20}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe(name):
    path = Path(name)
    require("holdout_locked" not in path.parts, "locked path")
    path = path.resolve()
    require("holdout_locked" not in path.parts, "locked path")
    return path


def sha(path):
    return hashlib.sha256(safe(path).read_bytes()).hexdigest()


def read_dev(path):
    raw = safe(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DEV_SHA, "uncertified manifest")
    doc = json.loads(raw)
    pairs = doc["pairs"]
    require(doc["split"] == "dev_eval" and len(pairs) == 28, "wrong split")
    speakers = {p[f"speaker_{s}"]: p["corpus"] for p in pairs for s in "ab"}
    require(len(speakers) == 56 and len({p["pair_id"] for p in pairs}) == 28, "overlap")
    for p in pairs:
        for s in "ab":
            other = p[f"foil_for_{s}_speaker"]
            require(speakers[other] == p["corpus"] and
                    other not in (p["speaker_a"], p["speaker_b"]), "bad foil")
    return pairs


def utterance(paths, hashes=None):
    parts = []
    rate = None
    for i, name in enumerate(paths):
        path = safe(name)
        if hashes is not None:
            require(sha(path) == hashes[i], "audio digest mismatch")
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        require(rate in (None, sr), "mixed sample rates in one list")
        rate = sr
        x = audio.mean(axis=1, dtype=np.float64)
        peak = np.abs(x).max()
        require(peak > 0 and np.isfinite(peak), "silent or invalid segment")
        active = np.flatnonzero(np.abs(x) >= 0.015 * peak)
        margin = round(sr * 0.020)
        parts.append(x[max(0, active[0]-margin):active[-1]+1+margin])
    divisor = math.gcd(RATE, rate)
    x = signal.resample_poly(np.concatenate(parts), RATE//divisor, rate//divisor)
    x = np.resize(x, LENGTH)
    return x / np.sqrt(np.mean(x*x) + 1e-12) * 0.08


def scale_pair(waves):
    peak = sum(np.max(np.abs(x)) for x in waves[:2])
    g = min(1., .92 / max(peak, 1e-6))
    return np.asarray(waves) * g, float(g)


def prepare(p):
    sources = [utterance(p[f"audio_{s}_list"], p[f"sha256_{s}"]) for s in "ab"]
    foils = [utterance(p[f"foil_for_{s}_audio_list"]) for s in "ab"]
    return scale_pair(sources + foils)


def audit_inputs(pairs):
    records = []
    for p in pairs:
        waves, scale = prepare(p)
        rms = np.sqrt(np.mean(waves**2, axis=1))
        require(np.max(np.abs(rms-.08*scale)) < 1e-6, "RMS mismatch")
        peak = max(float(np.abs(interventions(waves[i], waves[1-i], 10**(db/20))).max())
                   for db in DBS for i in range(2))
        require(peak <= .92, "input clipping risk")
        ids = {key: p[key] for key in ("pair_id", "speaker_a", "speaker_b", "corpus")}
        records.append(dict(**ids, g_pair=scale, max_input_peak=peak, rms=rms.tolist()))
    return records


def load_model(folder):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "1", "GPU 1 required")
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = EncodecModel.from_pretrained(safe(folder), local_files_only=True)
    cfg = model.config
    require(not cfg.normalize, "dynamic normalization forbidden")
    require(cfg.sampling_rate == RATE and cfg.audio_channels == 1 and
            np.prod(cfg.upsampling_ratios) == HOP and cfg.codebook_size == 1024
            and cfg.chunk_length_s is None, "wrong EnCodec configuration")
    return model.eval().requires_grad_(False).cuda()


def encode(model, batch, k):
    encoded = model.encode(torch.as_tensor(batch, device="cuda", dtype=torch.float32)[:, None],
                           bandwidth=.75*k)
    require(encoded.audio_codes.shape == (1, len(batch), k, 150)
            and all(s is None for s in encoded.audio_scales), "unexpected RVQ layout or scale")
    return encoded.audio_codes


def decode(model, codes, delay=0):
    y = model.decode(codes, [None]).audio_values[:, 0].cpu().numpy().astype(np.float64)
    require(y.shape[1] == LENGTH and np.isfinite(y).all(), "invalid decode")
    if delay:
        y = np.roll(y, -delay, axis=1)
        if delay > 0:
            y[:, -delay:] = 0
        if delay < 0:
            y[:, :-delay] = 0
    return y


@torch.inference_mode()
def calibrate(model, pairs):
    x = np.concatenate([prepare(p)[0][:2] for p in pairs[:4]])
    codes = encode(model, x, 8)
    y = decode(model, codes)
    lags = [int(np.argmax(signal.correlate(b, a, method="fft")) - LENGTH + 1)
            for a, b in zip(x[:4], y[:4])]
    print("peak lags", lags, flush=True)
    require(len(set(lags)) == 1 and abs(lags[0]) <= 512, "inconsistent codec delay")
    y = decode(model, codes, lags[0])
    gains = (np.sum(x*y, axis=1) / np.sum(x*x, axis=1)).tolist()
    print("G_clean", gains, flush=True)
    return dict(d_codec=lags[0], peak_lags=lags, G_clean=gains,
                first_four_mean=float(np.mean(gains[:4])),
                four_pair_mean=float(np.mean(gains)),
                clean_gate_passed=bool(np.mean(gains[:4]) > .80 and min(gains) > .70))


def interventions(u, v, a):
    return np.stack((u+a*v, -u+a*v, v+a*u, v-a*u))


def gains(y, u, a):
    denom = 2 * np.dot(u, u)
    strong = float(np.dot(y[0]-y[1], u) / denom)
    weak = float(np.dot(y[2]-y[3], u) / (a*denom))
    return dict(G_strong=strong, G_weak=weak, D=strong-weak)


def spectral_vector(x):
    mag = np.abs(signal.stft(x, RATE, window="hann", nperseg=1024,
                            noverlap=768, boundary=None, padded=False)[2]).ravel()
    centered = mag - mag.mean()
    return centered / max(1e-30, np.linalg.norm(centered))


def identify(normal_decode, target, foil):
    # Only these three vectors enter either receiver. A tie is a miss.
    scores = [np.dot(normal_decode, x) / np.linalg.norm(x) for x in (target, foil)]
    spectrum = spectral_vector(normal_decode)
    spectral = [np.dot(spectrum, spectral_vector(x)) for x in (target, foil)]
    return dict(Acc=int(scores[0] > scores[1]), Acc_stft=int(spectral[0] > spectral[1]))


def distortion(x, y):
    mse = float(np.mean((y-x)**2))
    return dict(MSE_mix=mse, SNR_mix=float(10*np.log10(np.mean(x*x)/mse)))


def noisy_control(x, u, a, variance, rng):
    noise = rng.standard_normal(x.shape) * math.sqrt(variance)
    y = x + noise
    # Independent perturbations on the four signs. Var(D) = Var(Gs) + Var(Gw).
    predicted = variance * (1 + a**-2) / (2 * np.dot(u, u))
    return dict(**gains(y, u, a), **distortion(x[2], y[2]), sigma2=variance,
                predicted_D2=float(predicted))


def classical_control(x, u, a, k, dither):
    from codecs_exp1 import pack, unpack
    packets = [pack(w, k, dither) for w in x]
    y = np.stack([unpack(p, dither) for p in packets])
    return dict(**gains(y, u, a), **distortion(x[2], y[2]),
                packet_bytes=[len(p) for p in packets])


def neural_grid(model, batch, delay):
    encoded = {k: encode(model, batch, k) for k in DEPTHS}
    results, checks = {}, {}
    for k in DEPTHS:
        native = encoded[k]
        prefix = encoded[8][:, :, :k]
        y, yp = decode(model, native, delay), decode(model, prefix, delay)
        results[f"neural_{k}"] = y, native[0].cpu().numpy()
        results[f"prefix_{k}"] = yp, prefix[0].cpu().numpy()
        checks[str(k)] = dict(index_mismatches=int((native != prefix).sum()),
                              max_abs_decode_diff=float(np.max(np.abs(y-yp))))
    return results, checks


def score_pair(model, pair, index, delay):
    waves, scale = prepare(pair)
    # Batch clean references together with all interventions. The normal decode
    # is reused for distortion, index changes, and both identification scores.
    inputs = [waves[0], waves[1]]
    jobs = []
    for db in DBS:
        a = 10**(db/20)
        for i in range(2):
            x = interventions(waves[i], waves[1-i], a)
            jobs.append((db, a, i, len(inputs), x))
            inputs.extend(x)
    batch = np.stack(inputs)
    peak = float(np.max(np.abs(batch)))
    require(peak <= .92 + 1e-12, "safety scale failure")
    grid, checks = neural_grid(model, batch, delay)
    trials = []
    for db, a, i, offset, x in jobs:
        u, foil = waves[i], waves[2+i]
        metrics = {}
        for name, (audio, codes) in grid.items():
            y = audio[offset:offset+4]
            rate = np.mean(codes[offset+2] != codes[1-i])
            metrics[name] = dict(**gains(y, u, a), R_idx=float(rate),
                                 **distortion(x[2], y[2]), **identify(y[2], u, foil))
        for k in DEPTHS:
            rng = np.random.default_rng([SEED, index, -db, i, k])
            variance = metrics[f"neural_{k}"]["MSE_mix"]
            metrics[f"awgn_{k}"] = noisy_control(x, u, a, variance, rng)
        for k in (2, 8):
            for mode in ("deadzone", "dither"):
                metrics[f"{mode}_{k}"] = classical_control(x, u, a, k, mode == "dither")
        trials.append(dict(target="ab"[i], alpha_dB=db, metrics=metrics))
    ids = {key: pair[key] for key in ("pair_id", "speaker_a", "speaker_b", "corpus")}
    return dict(**ids, g_pair=scale, peak=peak, prefix_checks=checks, trials=trials)


def pair_vectors(row):
    """Collapse directions before forming contrasts or drawing clusters."""
    result = {}
    for db in DBS:
        a, b = [t["metrics"] for t in row["trials"] if t["alpha_dB"] == db]
        for name, fields in a.items():
            for field, x in fields.items():
                if field != "packet_bytes":
                    result[db, name, field] = (x + b[name][field])/2
            if name.startswith("awgn_"):
                result[db, name, "observed_D2"] = (fields["D"]**2 + b[name]["D"]**2)/2
    return result


def primary(v):
    def metric(name, field="D"):
        return v[-18, name, field]
    stats = {f"D_{k}_neural": metric(f"neural_{k}") for k in DEPTHS}
    stats["G_strong_2_neural"] = metric("neural_2", "G_strong")
    stats["I_neural"] = metric("neural_2") - metric("neural_8")
    for mode in ("deadzone", "dither"):
        stats[f"I_classical_{mode}"] = metric(mode+"_2") - metric(mode+"_8")
    stats["I_7"] = stats["I_neural"] - stats["I_classical_deadzone"]
    stats["I_7_vs_dither"] = stats["I_neural"] - stats["I_classical_dither"]
    for field in ("Acc", "Acc_stft"):
        stats["Delta_"+field] = metric("neural_8", field) - metric("neural_2", field)
    return stats


def summarize(rows):
    pairs = [pair_vectors(row) for row in rows]
    grid = {}
    for key in pairs[0]:
        db, name, field = key
        cell = grid.setdefault(str(db), {}).setdefault(name, {})
        cell[field] = float(np.mean([v[key] for v in pairs]))
    contrasts = [primary(p) for p in pairs]
    n = len(rows)
    draws = np.random.default_rng(SEED).integers(n, size=(10000, n))
    stats = {}
    for key in contrasts[0]:
        values = np.array([c[key] for c in contrasts])
        ci = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
        stats[key] = dict(mean=float(values.mean()), ci95=ci.tolist())
    return dict(n_pairs=n, trials_per_cell=2*n, primary=stats, grid_means=grid)


def gates(stats):
    return dict(I_7=stats["I_7"]["ci95"][0] > .10,
                D_2_neural=stats["D_2_neural"]["ci95"][0] > .15,
                G_strong_2_neural=.80 <= stats["G_strong_2_neural"]["mean"] <= 1.20,
                Delta_Acc=stats["Delta_Acc"]["ci95"][0] > .05)


def build_summary(rows, meta, digest):
    report = dict(**meta, per_sample_sha256=digest, primary_alpha_dB=-18,
                  bootstrap=dict(draws=10000, seed=SEED, unit="pair_id", method="percentile"),
                  pairs=[{k: r[k] for k in ("pair_id", "speaker_a", "speaker_b", "corpus")}
                         for r in rows],
                  max_input_peak=max(r["peak"] for r in rows),
                  packet_bytes={}, prefix_checks={}, overall=summarize(rows), cohorts={})
    for name in COHORTS:
        group = [r for r in rows if r["corpus"] == name]
        if group:
            report["cohorts"][name] = summarize(group)
    for k in map(str, DEPTHS):
        checks = [r["prefix_checks"][k] for r in rows]
        report["prefix_checks"][k] = dict(
            index_mismatches=sum(c["index_mismatches"] for c in checks),
            max_abs_decode_diff=max(c["max_abs_decode_diff"] for c in checks))
    for mode in ("deadzone", "dither"):
        for k in (2, 8):
            name = f"{mode}_{k}"
            sizes = [b for r in rows for t in r["trials"] for b in t["metrics"][name]["packet_bytes"]]
            report["packet_bytes"][name] = dict(count=len(sizes), min=min(sizes), max=max(sizes))
    if len(rows) == 28:
        report["mmi_checks"] = gates(report["overall"]["primary"])
        report["mmi_passed"] = all(report["mmi_checks"].values())
    return report


def write_report(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for name in ("manifest", "encodec_dir", "out_dir", "summary_out"):
        parser.add_argument("--"+name, type=safe, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    pairs = read_dev(args.manifest)
    if args.preflight:
        pairs = pairs[:4]
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    stage = "preflight" if args.preflight else "dev"
    model = load_model(args.encodec_dir)
    calibration = calibrate(model, pairs)
    meta = dict(experiment="R003-EXP1", split="dev_eval", preflight=args.preflight,
                manifest_sha256=DEV_SHA, normalize=model.config.normalize,
                calibration=calibration,
                model_sha256={f: sha(args.encodec_dir/f) for f in ("config.json", "pytorch_model.bin")},
                versions=dict(torch=str(torch.__version__), transformers=transformers.__version__,
                              numpy=np.__version__, scipy=scipy.__version__, soundfile=sf.__version__))
    write_report(out/f"{stage}_calibration.json", meta)
    if not calibration["clean_gate_passed"]:
        audit = audit_inputs(pairs)
        failure = dict(**meta, status="BLOCKED_CLEAN_GAIN", scoring="NOT_RUN",
                       mmi_passed=None, n_scored_pairs=0, input_audit=audit,
                       max_input_peak=max(r["max_input_peak"] for r in audit))
        write_report(out/f"{stage}_blocked.json", failure)
        write_report(args.summary_out, failure)
        raise SystemExit("clean K=8 gain below threshold, scoring blocked")
    path = out/f"{stage}_per_sample.jsonl"
    rows = []
    with path.open("w") as stream:
        for i, pair in enumerate(pairs):
            row = score_pair(model, pair, i, calibration["d_codec"])
            if i == 0:
                row["metadata"] = meta
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stream.flush()
            rows.append(row)
            print(stage, i+1, row["pair_id"], flush=True)
    report = build_summary(rows, meta, sha(path))
    write_report(args.summary_out, report)
    print(report["overall"]["primary"], report.get("mmi_passed", "preflight"))


if __name__ == "__main__":
    main()
