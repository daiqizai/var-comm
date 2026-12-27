"""R004-EXP2. Dev scoring with a separate, gated Stage 5 entry point."""

# ruff: noqa: E402 -- disable bytecode before local imports
import argparse
import os
import sys

sys.dont_write_bytecode = True
from pathlib import Path
import json
import numpy as np
import scipy
from scipy import signal
import soundfile
from inputs import safe, sha, require, manifest, prepare
from metrics import (
    SEED,
    DBS,
    B1,
    DEPTHS,
    projection,
    gains,
    bands,
    Residual,
    blind,
    identify,
    recovery,
    features,
)
from mdct_codecs import mdct, imdct, pack_mdct, unpack_mdct, MODES
import narrow

PUB = Path(__file__).resolve().parent
SIGNS = (171, 318)
BUDGET = {2: 375, 4: 750, 8: 1500}


def load_model(folder):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "3", "only GPU 3 permitted")
    import torch
    import transformers
    from transformers import EncodecModel

    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.device_count() == 1, "GPU visibility")
    model = EncodecModel.from_pretrained(folder, local_files_only=True)
    c = model.config
    require(
        not c.normalize
        and c.audio_channels == 1
        and c.sampling_rate == 24000
        and np.prod(c.upsampling_ratios) == 320
        and c.codebook_size == 1024
        and c.chunk_length_s is None,
        "wrong configuration",
    )
    versions = dict(
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        soundfile=soundfile.__version__,
    )
    return model.eval().requires_grad_(False).cuda(), versions


def neural(model, x, extra, calibrate=False):
    import torch

    with torch.inference_mode():
        tensor = torch.as_tensor(x[:, None], dtype=torch.float32, device="cuda")
        z = model.encoder(tensor)
        codes = model.quantizer.encode(z, 6.0)
        require(tuple(codes.shape) == (8, len(x), 150), "RVQ layout")
        if calibrate:
            for k in (2, 4):
                require(
                    torch.equal(codes[:k], model.quantizer.encode(z, 0.75 * k)), "prefix mismatch"
                )

        def synth(h):
            y = model.decoder(h)[:, 0].cpu().numpy().astype(float)
            require(y.shape[1] == 48000 and np.isfinite(y).all(), "bad decode")
            return y

        out = {"EnCodec_Bypass_DE": synth(z)}
        for k in DEPTHS:
            out["EnCodec_" + str(k)] = synth(model.quantizer.decode(codes[:k]))
        for k in (3, 5, 6, 7):
            if extra:
                out["EnCodec_" + str(k)] = synth(model.quantizer.decode(codes[:k, extra]))
        return out


def classical(x, mode, k, sizes):
    if mode == "R003_NarrowDCT":
        packet = narrow.pack(x, k, False)
        y = narrow.unpack(packet, False)
    else:
        packet = pack_mdct(x, BUDGET[k], mode)
        y = unpack_mdct(packet)
    require(len(packet) == BUDGET[k], "ledger")
    sizes.append(len(packet))
    return y


def streams(model, waves, condition, row):
    inputs, indices, jobs = [], {}, []
    natural = condition == "natural"

    def add(key, x):
        if key not in indices:
            indices[key] = len(inputs)
            inputs.append(x)
        return indices[key]

    for i, v in enumerate(waves):
        add(("clean", i), v)
    for db in DBS if natural else B1:
        a = 10 ** (db / 20)
        for i, u in enumerate(waves):
            v = waves[1 - i]
            add((db, i), v + a * u)
            if db in B1:
                jobs.append(
                    (
                        db,
                        i,
                        [
                            add((db, 1 - i), u + a * v),
                            add((db, i, "negS"), -u + a * v),
                            indices[db, i],
                            add((db, i, "negW"), v - a * u),
                            add((db, i, "iso+"), a * u),
                            add((db, i, "iso-"), -a * u),
                        ],
                    )
                )
    x = np.stack(inputs)
    if natural:
        row["peak"] = float(abs(x).max())
        require(row["peak"] <= 0.92 + 1e-12, "unsafe gain")
    extra = (
        [0, 1, indices[-18, 0], indices[-18, 1], indices[-18, 0, "negS"], indices[-18, 1, "negS"]]
        if natural
        else []
    )
    out = neural(model, x, extra)
    for mode in (*MODES, "R003_NarrowDCT"):
        for k in (2, 8) if mode == "R003_NarrowDCT" else DEPTHS:
            name = mode + "_" + str(k)
            sizes = row["packets"].setdefault(name, [])
            out[name] = np.stack([classical(w, mode, k, sizes) for w in x])
    for db, i, idx in jobs:
        idx = idx + [indices[db, 1 - i, "iso+"], indices["clean", 1 - i]]
        ex = bands(x[idx])
        m = {
            name: gains(x[idx], y[idx], waves[i], 10 ** (db / 20), ex)
            for name, y in out.items()
            if len(y) == len(inputs)
        }
        row["b1"].append(dict(condition=condition, db=db, side=i, metrics=m))
    if natural:
        return x, indices, out, extra


def score(model, p, index, bank, g):
    row = {k: p[k] for k in ("pair_id", "speaker_a", "speaker_b", "cv_fold", "corpus")}
    row.update(
        g_pair=g,
        packets={},
        b1=[],
        b2=[],
        stream=[],
        scramble_error=0.0,
        file_count=sum(
            len(p[f"audio_{s}_list"]) + sum(map(len, p["same_spk_8afc_foils_" + s])) for s in "ab"
        ),
    )
    stems = bank[:, 0]
    co = np.stack([mdct(u) for u in stems])
    row["pr_error"] = float(np.max(abs(np.stack([imdct(z) for z in co]) - stems)))
    require(row["pr_error"] < 1e-11, "TDAC")
    for seed in SIGNS:
        sign = np.random.default_rng(seed).choice([-1, 1], size=(100, 480))
        altered = np.stack([imdct(sign * z) for z in co])
        for i in range(2):
            for db in B1:
                for a in (10 ** (db / 20), -(10 ** (db / 20))):
                    diff = (
                        mdct(altered[i] + a * altered[1 - i]) ** 2
                        - mdct(stems[i] + a * stems[1 - i]) ** 2
                    )
                    row["scramble_error"] = max(row["scramble_error"], float(abs(diff).max()))
        require(row["scramble_error"] < 1e-10, "sign invariance")
        streams(model, altered, str(seed), row)
    x, idx, out, extra = streams(model, stems, "natural", row)
    for i, u in enumerate(stems):
        v = stems[1 - i]
        recv = np.stack([blind(c) for c in bank[i]])
        residual = Residual(v)
        target = residual.orth(u)
        for db in DBS:
            a = 10 ** (db / 20)
            t = a * target
            loc = idx[db, i]
            mixture = x[loc]
            metrics = {}

            def measure(name, y, ref=t):
                metrics[name] = dict(
                    R_w=recovery(residual.orth(y), ref),
                    MSE=float(np.mean((y - mixture) ** 2)),
                    **identify(y, recv),
                )

            measure("raw", mixture)
            measure("strong", v)
            measure("silence", np.zeros_like(v))
            measure("mismatch", v + a * bank[i, 1])
            require(
                abs(metrics["raw"]["R_w"] - 1) < 1e-12
                and abs(metrics["strong"]["R_w"]) < 0.02
                and metrics["silence"]["R_w"] == 0,
                "projection control",
            )
            for name, decoded in out.items():
                if len(decoded) == len(x):
                    measure(name, decoded[loc])
            for k in DEPTHS:
                noise = np.random.default_rng([SEED, index, i, -db, k]).standard_normal(len(u))
                mse = metrics["EnCodec_" + str(k)]["MSE"]
                measure("AWGN_" + str(k), mixture + noise * np.sqrt(mse / np.mean(noise**2)))
            row["b2"].append(dict(db=db, side=i, metrics=metrics))
            if db == -18:
                utility = {}
                for k in range(2, 9):
                    y = out["EnCodec_" + str(k)]

                    def get(j):
                        return y[j if k in DEPTHS else extra.index(j)]

                    # v is now strong. The opposite intervention is indexed by v.
                    gs = projection((get(loc) - get(idx[db, 1 - i, "negS"])) / 2, v)
                    rw = (
                        metrics["EnCodec_" + str(k)]["R_w"]
                        if k in DEPTHS
                        else recovery(residual.orth(get(loc)), t)
                    )
                    utility[str(k)] = [projection(get(1 - i), v), gs, rw]
                row["stream"].append(
                    dict(side=i, features=[features(v), features(mixture)], utility=utility)
                )
    return row


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("manifest", "encodec_dir", "out_dir"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--summary_out")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--allow_holdout_confirm", action="store_true")
    parser.add_argument("--stage", type=int, choices=[4, 5], default=4)
    args = parser.parse_args()
    allow = args.allow_holdout_confirm
    require(
        allow == (args.stage == 5) and not (allow and args.preflight),
        "Stage 5 requires explicit confirmation",
    )
    if allow:
        require(
            json.loads(safe(PUB / "dev_summary.json").read_text())[
                "all_7_holdout_unlock_gates_passed"
            ]
            is True,
            "dev veto",
        )
    path = safe(args.manifest, allow)
    folder = safe(args.encodec_dir)
    raw = safe(args.out_dir)
    stage = "confirmation" if allow else ("preflight" if args.preflight else "dev")
    summary = safe(
        args.summary_out or ((raw if args.preflight else PUB) / (stage + "_summary.json"))
    )
    require(
        summary.parent in (raw, PUB) and summary.name == stage + "_summary.json",
        "summary destination",
    )
    pairs = manifest(path, allow)
    if args.preflight:
        pairs = pairs[:4]
    random = np.random.default_rng(SEED).standard_normal(48000)
    pr = float(abs(random - imdct(mdct(random))).max())
    require(pr < 1e-11, "PR failed")
    model, versions = load_model(folder)
    calibration = [prepare(p, allow) for p in pairs[:4]]
    clean = np.concatenate([b[:, 0] for b, g in calibration])
    decoded = neural(model, clean, [], True)["EnCodec_8"]
    lags = [
        int(np.argmax(signal.correlate(y, x, method="fft")) - 47999) for x, y in zip(clean, decoded)
    ]
    require(set(lags) == {0}, "nonzero delay")
    meta = dict(
        experiment="R004-EXP2",
        stage=stage,
        manifest_sha256=sha(path),
        versions=versions,
        model_sha256={f: sha(safe(folder / f)) for f in ("config.json", "pytorch_model.bin")},
        pr_random=pr,
        peak_lags=lags,
        prefix_match=True,
        gpu=3,
        scramble_seeds=list(SIGNS),
    )
    rows = []
    log = safe(raw / (stage + "_per_pair.jsonl"))
    with log.open("w") as stream:
        for i, p in enumerate(pairs):
            row = score(model, p, i, *(calibration[i] if i < 4 else prepare(p, allow)))
            if not i:
                row["metadata"] = meta
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
            print(stage, len(rows), row["pair_id"], flush=True)
    from report import summarize

    result = summarize(rows, sha(log))
    write(summary, result)
    print(result["gates"], flush=True)


if __name__ == "__main__":
    main()
