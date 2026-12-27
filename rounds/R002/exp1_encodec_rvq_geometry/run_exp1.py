"""R002-EXP1, frozen 24 kHz EnCodec. Only the supplied manifest is enumerated."""
import argparse
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf
import torch
import transformers
from scipy.signal import resample_poly
from transformers import EncodecModel

from exp1_stats import ARMS, SEED, REPS, aggregate, decision

HOP, MARGIN = 320, 120
GRID = np.linspace(0., 1., 5)
REFS = ("full", "raw")
HERE = Path(__file__).resolve().parent
CERT = HERE.parent / "splits_exp1_cert.json"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe(path):
    require("holdout_locked" not in path.parts, "locked path")
    path = path.resolve()
    require("holdout_locked" not in path.parts, "locked path")
    return path


def read_split(path, eval_only):
    cert = json.loads(CERT.read_text())
    fingerprint = sha(safe(path))
    dev = fingerprint == cert["dev_manifest_sha256"]
    require(dev or (eval_only and fingerprint == cert["holdout_manifest_sha256"]),
            "uncertified manifest or missing frozen evaluation mode")
    m = json.loads(path.read_text())
    require(m["experiment"] == "R002-EXP1" and
            m["split"] == ("dev_explore" if dev else "holdout_confirm"), "split mismatch")
    rows = m["utterances"]
    roles = ("dev_cal", "dev_eval") if dev else ("holdout_confirm",)
    require(set(r["role"] for r in rows) == set(roles), "unexpected roles")
    for key in ("speaker_id", "utterance_id", "audio_sha256"):
        groups = [{r[key] for r in rows if r["role"] == role} for role in roles]
        require(len(set.union(*groups)) == sum(map(len, groups)), "split overlap")
    require(len({r["utterance_id"] for r in rows}) == len(rows), "duplicate utterance")
    return ([r for r in rows if r["role"] == "dev_cal" and not eval_only],
            [r for r in rows if r["role"] == roles[-1]], fingerprint)


def audio(root, record):
    path = safe(root / record["rel_flac"])
    require(path.is_relative_to(root) and path.suffix == ".flac", "invalid audio path")
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == record["audio_sha256"], "audio hash")
    x, rate = sf.read(io.BytesIO(content), always_2d=True)
    gcd = math.gcd(rate, 24000)
    return resample_poly(x.mean(axis=1), 24000 // gcd, rate // gcd).astype(np.float32)


def windows(x, rng):
    n = len(x) // HOP
    rms = np.sqrt(np.mean(x[:n * HOP].reshape(n, HOP).astype(float)**2, axis=1))
    active = rms > np.median(rms)
    allowed = active.copy()
    allowed[[0, -1]] = False
    # Longer bursts first. Leave at least one intact frame between bursts.
    for j, length in zip(rng.permutation(3), (4, 2, 1)):
        starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(allowed, length).all(1))
        require(len(starts) > 0, "insufficient active frames")
        t = int(rng.choice(starts))
        allowed[t-1:t+length+1] = False
        yield int(j), t, length, float(rms[t:t+length].min()), float(np.median(rms))


def receive(masked, j, t, length):
    """Receiver API. Only outside frames and surviving layers enter any calculation."""
    stop = t + length
    before = sum(masked[:, :, :t])
    after = sum(masked[:, :, stop:])
    lo, hi = before[:, -1:], after[:, :1]
    weights = np.arange(1, length+1, dtype=np.float32) / (length+1)
    qbar = masked[j, :, t-1:t] * (1-weights) + masked[j, :, stop:stop+1] * weights
    ctx = lo * (1-weights) + hi * weights
    prefix = masked[:j, :, t:stop].sum(0)
    u = masked[j+1:, :, t:stop].sum(0)
    a = prefix + qbar
    w = ctx.astype(float) - a
    energy = float(np.sum(u.astype(float)**2))
    dot = float(np.sum(u * w))
    left, right = (np.sum(z.astype(float)**2) for z in (lo, hi))
    jump = abs(right-left) / (left+right+1e-8)
    obs = dict(u2=energy, uw=dot, jump=float(jump),
               alpha_dir=float(np.clip(dot / (energy+1e-8), 0, 1)))
    return obs, (before, after, prefix, qbar, u)


def repair(parts, alphas, zero_fill=True):
    before, after, prefix, qbar, u = parts
    fills = [prefix + u, prefix] if zero_fill else []
    fills.extend(prefix + qbar + np.float32(alpha)*u for alpha in alphas)
    return np.stack([np.concatenate((before, x, after), axis=1) for x in fills])


def metrics(y, ref):
    """Float64, one row per reconstruction. Periodic Hann, centered, zero padding."""
    x = np.vstack([ref, y]).astype(float)
    nmse = np.mean((x[1:]-x[0])**2, axis=1) / (np.mean(x[0]**2)+1e-8)
    spectral = []
    for width in (128, 256, 512):
        padded = np.pad(x, ((0, 0), (width//2, width//2)))
        frames = np.lib.stride_tricks.sliding_window_view(padded, width, axis=1)[:, ::width//4]
        mag = np.abs(np.fft.rfft(frames * np.hanning(width+1)[:-1]))
        logs = np.log(mag + 1e-5)
        spectral.append(np.abs(logs[1:] - logs[0]).mean((1, 2)))
    x -= x.mean(axis=1, keepdims=True)
    target = ((x[1:]*x[0]).sum(1)/(np.sum(x[0]**2)+1e-12))[:, None] * x[0]
    sdr = 10*np.log10(((target**2).sum(1)+1e-12) /
                      (((x[1:]-target)**2).sum(1)+1e-12))
    return np.stack((nmse + np.mean(spectral, axis=0), sdr), 1).tolist()


def encode(model, raw):
    result = model.encode(torch.from_numpy(raw)[None, None].cuda(), bandwidth=6.)
    codes = result.audio_codes
    require(codes.shape[:3] == (1, 1, 8) and result.audio_scales == [None], "RVQ interface")
    layers = [model.quantizer.layers[k].decode(codes[0, :, k]) for k in range(8)]
    return result, torch.cat(layers).cpu().numpy()


def prepare(model, records, root, preflight=False):
    rng = np.random.default_rng(SEED)
    samples, errors = [], []
    for i, record in enumerate(records):
        raw = audio(root, record)
        output, q = encode(model, raw)
        if preflight:
            official = model.decode(output.audio_codes, output.audio_scales).audio_values
            direct = model.decoder(torch.from_numpy(sum(q))[None].cuda())
            errors.append(float((official-direct).abs().max()))
            require(errors[-1] < 1e-5, "decoder mismatch")
        events = []
        for j, t, length, rms, median in windows(raw, rng):
            masked = q.copy()
            masked[j, :, t:t+length] = np.nan
            obs, parts = receive(masked, j, t, length)
            if preflight:
                masked[j, :, t:t+length] = 1e8
                other, tensors = receive(masked, j, t, length)
                require(obs == other and all(np.array_equal(a, b) for a, b in zip(parts, tensors)),
                        "receiver depends on erased data")
            # Offline audit only. Never pass error or clean latent to a policy.
            e = q[j, :, t:t+length].astype(float) - parts[3]
            eu = float(np.sum(e * parts[4]))
            event = {key: record[key] for key in ("speaker_id", "utterance_id", "role", "audio_sha256")}
            event.update(obs, j=j, t0=t, L=length, min_rms=rms, median_rms=median,
                         start=t*HOP-MARGIN, end=(t+length)*HOP+MARGIN,
                         eu=eu, T_lat=obs["u2"]+2*eu)
            events.append((event, parts))
        samples.append((raw, sum(q), events))
        if (i+1) % 100 == 0:
            print("encoded", i+1, flush=True)
    return samples, errors


def events_of(samples):
    return [e for _, _, events in samples for e, _ in events]


def bin_id(event, edges):
    i, k = [int(np.searchsorted(edges[key], event[key], side="right")) for key in ("u2", "jump")]
    return 9*event["j"] + 3*i + k


def fit(rows):
    require(all(r["role"] == "dev_cal" for r in rows), "calibration leakage")
    edges = {k: np.quantile([r[k] for r in rows], [1/3, 2/3]).tolist() for k in ("u2", "jump")}
    bins = np.array([bin_id(r, edges) for r in rows])
    losses = np.array([r["full"]["grid"] for r in rows])[:, :, 0]
    table = []
    for b in range(27):
        ix = bins == b
        if not ix.any():
            ix = bins // 9 == b // 9
        table.append(float(GRID[losses[ix].mean(0).argmin()]))
    x = np.array([r["alpha_dir"] for r in rows])
    y = GRID[losses.argmin(1)]
    centered = x - x.mean()
    slope = max(0., float(np.sum(centered*y) / max(1e-16, np.sum(centered**2))))
    return dict(edges=edges, table=table, counts=np.bincount(bins, minlength=27).tolist(),
                c0=float(y.mean()-slope*x.mean()), c1=slope)


def assign(rows, cal):
    groups = defaultdict(list)
    for r in rows:
        b = bin_id(r, cal["edges"])
        r.update(bin=b, alpha_B=cal["table"][b],
                 alpha_cal=float(np.clip(cal["c0"] + cal["c1"]*r["alpha_dir"], 0, 1)))
        groups[b].append(r)
    rng = np.random.default_rng(SEED)
    for b in sorted(groups):
        group = groups[b]
        scores = rng.permutation([r["alpha_dir"] for r in group])
        for r, score in zip(group, scores):
            r["alpha_shuffle"] = float(score)


def decode(model, samples, evaluation):
    for i, (raw, clean, events) in enumerate(samples):
        batch = [clean[None]]
        for r, parts in events:
            alphas = list(GRID)
            if evaluation:
                alphas.extend([r["alpha_dir"], r["alpha_shuffle"], r["alpha_cal"]])
            batch.append(repair(parts, alphas, zero_fill=evaluation))
        # Independent batch members keep the full recurrent context of this utterance.
        latent = torch.from_numpy(np.concatenate(batch)).cuda()
        waves = model.decoder(latent)[:, 0].cpu().numpy()
        for k, (r, _) in enumerate(events):
            sl = slice(r["start"], r["end"])
            n = len(batch[k+1])
            y = waves[1+k*n:1+(k+1)*n, sl]
            for ref, target in zip(REFS, (waves[0, sl], raw[sl])):
                scores = metrics(y, target)
                grid = scores[2:7] if evaluation else scores
                best = min(range(5), key=lambda m: grid[m][0])
                r[ref] = dict(grid=grid, alpha_oracle=float(GRID[best]),
                              delta_wave=grid[0][0]-grid[-1][0])
                if evaluation:
                    arms = [*scores[:2], grid[4], grid[0], grid[int(4*r["alpha_B"])],
                            scores[7], scores[8], grid[best], scores[9]]
                    r[ref]["arms"] = dict(zip(ARMS, arms))
        if (i+1) % 50 == 0:
            print("decoded", i+1, flush=True)


def write_log(path, rows):
    with path.open("w") as stream:
        for r in rows:
            stream.write(json.dumps(r, allow_nan=False)+"\n")


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n")


def precheck(model, records, root, out):
    from verify_exp1 import audit_rows, distance, replay
    selected = {}
    for r in records:
        selected.setdefault(r["speaker_id"], r)
    samples, errors = prepare(model, list(selected.values())[:4], root, True)
    require(len(errors) == 4, "four calibration speakers required")
    rows = events_of(samples)
    decode(model, samples, False)
    scratch = fit(rows)
    assign(rows, scratch)
    decode(model, samples, True)
    path = out / "preflight.jsonl"
    write_log(path, rows)
    readback = [json.loads(line) for line in path.read_text().splitlines()]
    error = max(distance(rows, readback), audit_rows(readback, scratch))
    for ref in REFS:
        error = max(error, distance(aggregate(rows, ref), replay(readback, ref)))
    result = dict(n=4, events=len(rows), decoder_max_abs=errors,
                  replay_max_abs=error, erased_slot_invariance=True, log_sha256=sha(path))
    print("preflight PASS", result, flush=True)
    return result


def arguments():
    p = argparse.ArgumentParser()
    for key in ("manifest", "audio_root", "encodec_dir", "out_dir", "summary_out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--preflight_only", action="store_true")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--cal_file", type=Path)
    args = p.parse_args()
    require(args.eval_only == bool(args.cal_file) and not (args.eval_only and args.preflight_only),
            "use --eval_only and --cal_file together, without --preflight_only")
    return args


@torch.inference_mode()
def main():
    args = arguments()
    records, evaluation, manifest_hash = read_split(args.manifest, args.eval_only)
    root, out, folder = map(safe, (args.audio_root, args.out_dir, args.encodec_dir))
    out.mkdir(exist_ok=True, parents=True)
    model_id = {name: sha(folder/name) for name in ("pytorch_model.bin", "config.json")}
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    model = EncodecModel.from_pretrained(folder, local_files_only=True).eval().requires_grad_(False).cuda()
    require(model.config.sampling_rate == 24000 and model.config.audio_channels == 1 and
            np.prod(model.config.upsampling_ratios) == HOP, "wrong codec")
    if args.eval_only:
        path = safe(args.cal_file)
        cal = json.loads(path.read_text())
        require(cal["model"] == model_id and cal["dev_manifest_sha256"] ==
                json.loads(CERT.read_text())["dev_manifest_sha256"] and
                cal["runner_sha256"] == sha(Path(__file__)), "frozen calibration mismatch")
        pre = cal["preflight"]
        prefix = "eval"
    else:
        pre = precheck(model, records, root, out)
        if args.preflight_only:
            return
        samples, _ = prepare(model, records, root)
        decode(model, samples, False)
        rows = events_of(samples)
        cal_log = out / "dev_cal.jsonl"
        write_log(cal_log, rows)
        cal = fit(rows)
        cal.update(model=model_id, dev_manifest_sha256=manifest_hash, log_sha256=sha(cal_log),
                   runner_sha256=sha(Path(__file__)), preflight=pre,
                   speakers=len(set(r["speaker_id"] for r in rows)), events=len(rows))
        path = out / "calibration.json"
        save(path, cal)
        del samples, rows
        prefix = "dev"
        print("calibration frozen", cal["counts"], flush=True)
    samples, _ = prepare(model, evaluation, root)
    rows = events_of(samples)
    assign(rows, cal)
    decode(model, samples, True)
    log = out / (prefix+"_per_sample.jsonl")
    write_log(log, rows)
    stats = {ref: aggregate(rows, ref) for ref in REFS}
    summary = dict(experiment="R002-EXP1", role=evaluation[0]["role"], seed=SEED,
                   bootstrap_reps=REPS, cluster="speaker_id", preflight=pre,
                   versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                                 scipy=scipy.__version__, numpy=np.__version__, soundfile=sf.__version__),
                   model=model_id, manifest_sha256=manifest_hash, cal_file_sha256=sha(path),
                   eval_only=args.eval_only, calibration={key: cal[key] for key in
                   ("speakers", "events", "log_sha256", "counts", "c0", "c1", "edges", "table")},
                   log=log.name, log_sha256=sha(log),
                   source_sha256={f: sha(HERE/f) for f in ("run_exp1.py", "exp1_stats.py")},
                   speakers=len(set(r["speaker_id"] for r in rows)), utterances=len(evaluation),
                   events=len(rows), H_count=sum(r["alpha_dir"] < .5 for r in rows),
                   cells=dict(Counter(f'j{r["j"]}_L{r["L"]}' for r in rows)),
                   bin_counts=np.bincount([r["bin"] for r in rows], minlength=27).tolist(),
                   stats=stats, MMI=decision(stats["full"]))
    save(safe(args.summary_out), summary)
    print(summary["MMI"], flush=True)


if __name__ == "__main__":
    main()
