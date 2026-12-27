"""Shared SD1.5 evaluation and atomic, condition-level checkpoints for A1 and A2."""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from l1l2_core.metrics import Evaluator
from l1l2_core.models import FrozenVAE, pack, unpack
from l1l2_core.wave import encode, log, references

from .common import (
    BOOTSTRAP, CACHE, METRICS, PINNED_DATASET_DIGESTS, RestoreSteps, _weights,
    add_power, checkpoint, dataset_digest, load_images, record_cell,
    score_latents, setup_gpu1, summarize_macro,
)
from .link import mimo_channel_matrices, packet_noise, transmit_and_receive
from .transforms import calibrate, fit_sd, subspaces

# Keep the shared datasets paired with Wave 3 despite A1's additional dataset.
SEED_INDEX = {"kodak512": 0, "test150": 1, "coco120": 2, "openimages512": 3}
DATASET_SIZES = {"kodak512": 24, "test150": 150, "coco120": 120, "openimages512": 100}
STANDARD = ("Wiener", "DDIM_S4")


@dataclass(frozen=True)
class Condition:
    m_ant: int
    channel: str
    snr: int
    csi: str | int = "perfect"
    seed: int = 0

    def meta(self, dataset):
        offset = 1000 * self.seed + SEED_INDEX[dataset]
        return dict(dataset=dataset, channel=self.channel, snr=self.snr, m_ant=self.m_ant,
                    csi_nmse_db=self.csi, seed=self.seed, ch_seed=600 + offset,
                    noise_seed=321 + offset)


@dataclass
class Table:
    methods: dict  # display name -> (route, policy, beta)
    targets: tuple
    receivers: tuple = STANDARD


def groups(row, prefix="", snr=True):
    labels = ["all", row["channel"]]
    if snr:
        labels.append("snr" + str(row["snr"]))
    return [row["receiver"] + "/" + prefix + k for k in labels]


def _latents(vae, images):
    n = images.shape[-1] // 8
    return unpack(encode(vae, images), n, n)


def _evaluate(models, inputs, tables, routes, meta, requests):
    """Coalesce aliases and receiver requests before simulating each unique policy."""
    vae, ddim, ev = models
    x, z, ref = inputs
    m, size = meta["m_ant"], x.shape[-1]
    bs = 8 if size == 512 else 16
    csi = meta["csi_nmse_db"]
    true, estimate, eta = mimo_channel_matrices(
        meta["channel"], len(x), m, None if csi == "perfect" else csi, meta["ch_seed"]
    )
    n0 = 10 ** (-meta["snr"] / 10)
    noise = packet_noise(z, m, meta["noise_seed"])
    codes, scores = {}, {}

    def decode(latent):
        return vae.decode(pack(latent), None, size)

    for spec, receivers in requests.items():
        name, policy, beta = spec
        route = routes[name]
        if name not in codes:
            codes[name] = route.forward_streams(z, m)
        link = transmit_and_receive(codes[name], *tables[name], true, estimate, n0, eta,
                                    noise, policy, beta)

        def inverse(u, route=route):
            return route.inverse_streams(u, *z.shape[-2:], m)

        def score(latent, p=link.p_tx):
            return add_power(score_latents(ev, x, ref, latent, decode, bs), p)

        if "Wiener" in receivers:
            scores[spec, "Wiener"] = score(inverse(link.w_matched))
        steps = sorted(int(r.removeprefix("DDIM_S")) for r in receivers if r != "Wiener")
        if steps:
            batches = []
            variance = link.v_mode[:, :, None]
            for obs, v in zip(link.obs.split(bs), variance.split(bs)):
                batches.append(ddim.run_multi_steps(obs, v, inverse, steps))
            for step in steps:
                scores[spec, f"DDIM_S{step}"] = score(torch.cat([b[step] for b in batches]))
    return scores


def _tag(study, table, ds, cond, receiver):
    return (f"{study}_{table}_{ds}_M{cond.m_ant}_{cond.channel}_{cond.snr}_"
            f"{cond.csi}_seed{cond.seed}_{receiver}")


def _valid_cached_cell(row, table, expected_rows=None):
    if not isinstance(row, dict):
        return False
    tag = row.get("tag")
    m = row.get("m_ant")
    n = row.get("n")
    if not isinstance(tag, str) or not isinstance(m, int) or not isinstance(n, int) or n <= 0:
        return False
    if expected_rows is not None:
        expected_meta = expected_rows.get(tag)
        if expected_meta is None or any(row.get(k) != v for k, v in expected_meta.items()):
            return False
    if row.get("target") != table.targets[0] or row.get("receiver") not in table.receivers:
        return False
    npz_path = CACHE / (tag + ".npz")
    if not npz_path.is_file():
        return False
    methods = list(table.methods)
    expected_keys = list(METRICS) + [f"p{i+1}" for i in range(m)] + ["active_modes"]
    try:
        with np.load(npz_path) as f:
            values = f["values"]
            cached_methods = f["methods"].tolist()
            cached_keys = f["metrics"].tolist()
        if cached_methods != methods or cached_keys != expected_keys:
            return False
        if values.dtype != np.float64 or values.shape != (n, len(methods), len(expected_keys)):
            return False
        if not np.isfinite(values).all():
            return False
        if "values_sha256" in row:
            digest = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
            if digest != row["values_sha256"]:
                return False
        means = row.get("means", {})
        mean_95 = row.get("mean_95", {})
        paired_95 = row.get("paired_95", {})
        saved = np.asarray([[means[name][k] for k in expected_keys] for name in methods],
                           dtype=np.float64)
        saved_ci = np.asarray([[mean_95[name][k] for k in expected_keys] for name in methods],
                              dtype=np.float64)
        draws = (_weights(n, 42) @ values.reshape(n, -1)).reshape(2000, len(methods), len(expected_keys))
        recomputed_ci = np.quantile(draws, [0.025, 0.975], axis=0).transpose(1, 2, 0)
        target_idx = methods.index(table.targets[0])
        others = [i for i in range(len(methods)) if i != target_idx]
        if set(paired_95) != {methods[i] for i in others}:
            return False
        if others:
            saved_paired = np.asarray(
                [[paired_95[methods[i]][k] for k in expected_keys] for i in others],
                dtype=np.float64,
            )
            recomputed_paired = np.quantile(
                draws[:, target_idx, None] - draws[:, others], [0.025, 0.975], axis=0
            ).transpose(1, 2, 0)
            if not np.allclose(recomputed_paired, saved_paired, rtol=0.0, atol=1e-11):
                return False
    except Exception:
        return False
    return bool(
        np.allclose(values.mean(0), saved, rtol=0.0, atol=1e-11)
        and np.allclose(recomputed_ci, saved_ci, rtol=0.0, atol=1e-11)
    )


@torch.inference_mode()
def run(study, path, datasets, plan, tables, group_fn, resume):
    """Plan maps each unique physical condition to all tables that use it."""
    setup_gpu1()
    vae, ddim, ev = FrozenVAE(), RestoreSteps(), Evaluator()
    cal = _latents(vae, load_images("cal"))
    assert cal.shape == (240, 4, 32, 32)
    routes = fit_sd(cal)
    priors, diagnostics = {}, {}
    for m in sorted({c.m_ant for c in plan}):
        priors[m], diagnostics[str(m)] = calibrate(routes, cal, m)
    header = dict(
        calibration=240,
        bootstrap=BOOTSTRAP,
        calibration_power=diagnostics,
        matrices={k: r.serialize() for k, r in routes.items()},
        first_stream=subspaces(routes),
        seed_indices=SEED_INDEX,
        policies={k: {n: list(v) for n, v in t.methods.items()} for k, t in tables.items()},
    )
    result = {**header, **{k + "_cells": [] for k in tables}}
    if resume and path.exists():
        result = json.loads(path.read_text())
        if any(result[k] != v for k, v in header.items()):
            raise ValueError("Calibration or policy mismatch on resume")
    done = set()
    for name, table in tables.items():
        expected_rows = {
            "trackA_" + _tag(study, name, ds, cond, receiver): {
                **cond.meta(ds),
                "n": DATASET_SIZES[ds],
                "receiver": receiver,
                "target": table.targets[0],
            }
            for ds in datasets
            for cond, names in plan.items()
            if name in names
            for receiver in table.receivers
        }
        seen_in_table = set()
        rows = result[name + "_cells"]
        kept = []
        for r in rows:
            tag = r.get("tag") if isinstance(r, dict) else None
            if tag not in seen_in_table and _valid_cached_cell(r, table, expected_rows):
                seen_in_table.add(tag)
                kept.append(r)
        rows[:] = kept
        done.update(r["tag"] for r in rows)
        result.pop(name + "_macro", None)
    if not done:
        result.pop("peak_reserved_bytes", None)

    digests = result.setdefault("dataset_digests", {})
    for ds in datasets:
        inputs = None
        cpu_images = None
        if any(r.get("dataset") == ds for t in tables for r in result[t + "_cells"]):
            cpu_images = load_images(ds)
            digest = dataset_digest(cpu_images)
            expected_digest = digests.get(ds, PINNED_DATASET_DIGESTS.get(ds))
            if expected_digest is not None and digest != expected_digest:
                raise ValueError(f"Evaluation dataset {ds} changed since checkpoint")
            digests[ds] = digest
        for cond, names in plan.items():
            pending = {}
            requests = defaultdict(set)
            for name in names:
                for receiver in tables[name].receivers:
                    tag = _tag(study, name, ds, cond, receiver)
                    if "trackA_" + tag in done:
                        continue
                    pending[tag] = (name, receiver)
                    for spec in tables[name].methods.values():
                        requests[spec].add(receiver)
            if not pending:
                continue
            if inputs is None:
                x = cpu_images if cpu_images is not None else load_images(ds)
                digest = dataset_digest(x)
                expected_digest = digests.get(ds, PINNED_DATASET_DIGESTS.get(ds))
                if expected_digest is not None and digest != expected_digest:
                    raise ValueError(f"Evaluation dataset {ds} changed since checkpoint")
                digests[ds] = digest
                x = x.cuda()
                inputs = (x, _latents(vae, x), references(ev, x))
            meta = cond.meta(ds)
            scores = _evaluate((vae, ddim, ev), inputs, priors[cond.m_ant], routes, meta, requests)
            for tag, (name, receiver) in pending.items():
                table = tables[name]
                data = {k: scores[spec, receiver] for k, spec in table.methods.items()}
                row = record_cell(tag, data, table.targets[0], receiver=receiver, **meta)
                result[name + "_cells"].append(row)
                done.add(row["tag"])
            checkpoint(path, result)
            log(study, ds, cond, len(done), "cells")

    for name, table in tables.items():
        rows = result[name + "_cells"]
        expected = len(datasets) * len(table.receivers) * sum(name in v for v in plan.values())
        assert len(rows) == expected
        result[name + "_macro"] = summarize_macro(
            rows, lambda row, name=name: group_fn(name, row), table.targets
        )
    checkpoint(path, result)
    log(path.name, len(done), "cells")
