"""Manifest validation and R003-compatible preprocessing."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import signal
import soundfile as sf

DEV = "c302b4af921fbbe924c27c1fc31c95d74876df4da63d8c591f935d9271881e9d"
PARENT = "ea784b7f0c1d34917daa7b122e8bb06661162fb8a1cecb23dda0481f3acff70b"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def safe(name, allow=False):
    path = Path(name).absolute()
    if not allow:
        require("holdout_locked" not in path.parts, "sealed path")
    # Do not follow a symlink and only then discover it crossed the seal.
    cur = Path(path.anchor)
    for part in path.parts[1:]:
        cur = cur / part
        require(not cur.is_symlink(), "symlink rejected")
    return path.resolve()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidates(p, s):
    return (
        [p[f"audio_{s}_list"], *p["same_spk_8afc_foils_" + s]],
        [p["sha256_" + s], *p["same_spk_8afc_foil_sha256_" + s]],
    )


def manifest(path, allow=False):
    data = path.read_bytes()
    if not allow:
        require(hashlib.sha256(data).hexdigest() == DEV, "uncertified dev")
    doc = json.loads(data)
    pairs = doc["pairs"]
    n = len(pairs)
    if not allow:
        require(
            doc["split"] == "dev_eval" and n == 28 and doc["r003_parent_manifest_sha256"] == PARENT,
            "wrong dev split",
        )
        require(
            Counter(p["corpus"] for p in pairs) == {"Mini-LibriSpeech": 8, "AudioMNIST_48kHz": 20}
            and Counter(p["cv_fold"] for p in pairs) == {i: 7 for i in range(4)},
            "strata",
        )
    else:
        require("holdout" in doc["split"], "wrong confirmation split")
    require(
        len({p["pair_id"] for p in pairs}) == n
        and len({p["speaker_" + s] for p in pairs for s in "ab"}) == 2 * n,
        "speaker reuse",
    )
    files, digests = set(), set()
    for p in pairs:
        for side in "ab":
            groups, hashes = candidates(p, side)
            require(len(groups) == len(hashes) == 8, "8AFC size")
            who = p["speaker_" + side].split("_")[-1]
            for group, hs in zip(groups, hashes):
                require(len(group) == len(hs) > 0, "digest count")
                for name, h in zip(group, hs):
                    f = Path(name)
                    require(allow or "holdout_locked" not in f.parts, "sealed recording")
                    require(
                        who
                        == (f.stem.split("-")[0] if f.suffix == ".flac" else f.stem.split("_")[1]),
                        "speaker mismatch",
                    )
                    require(f not in files and h not in digests, "recording reuse")
                    files.add(f)
                    digests.add(h)
    return pairs


def utterance(group, hashes, allow):
    clips, rate = [], None
    for name, h in zip(group, hashes):
        f = safe(name, allow)
        require(sha(f) == h, "recording SHA mismatch")
        data, sr = sf.read(f, dtype="float32", always_2d=True)
        require(rate in (None, sr), "mixed rates")
        rate = sr
        x = data.mean(axis=1, dtype=np.float64)
        peak = np.abs(x).max()
        require(peak > 0 and np.isfinite(peak), "silent clip")
        active = np.flatnonzero(np.abs(x) >= 0.015 * peak)
        margin = round(0.020 * rate)
        clips.append(x[max(0, active[0] - margin) : active[-1] + margin + 1])
    d = math.gcd(24000, rate)
    x = np.resize(signal.resample_poly(np.concatenate(clips), 24000 // d, rate // d), 48000)
    return x / np.sqrt(np.mean(x * x) + 1e-12) * 0.08


def prepare(p, allow=False):
    bank = np.array([[utterance(g, h, allow) for g, h in zip(*candidates(p, s))] for s in "ab"])
    g = min(1.0, 0.92 / max(np.abs(bank[:, 0]).max(axis=1).sum(), 1e-6))
    require(np.max(abs(np.sqrt(np.mean(bank**2, axis=-1)) - 0.08)) < 1e-6, "bad RMS")
    return bank * g, float(g)
